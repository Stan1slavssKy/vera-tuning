#!/usr/bin/env python3
"""Fine-tune of Qwen3.5-0.8B on the prepared examples (train/prepare.py): the loss on each answer alone. Every parameter (the base:
the language set), or with --lora R an adapter of rank R over a model that stays as it is (train/lora.py: refine and repair).

    .venv/bin/python train/train.py --model MODEL_DIR --prep runs/language/prep --out runs/language [--epochs 3] [--lr 1e-5]
    .venv/bin/python train/train.py --model runs/language/epoch-3 --prep runs/refine/prep --out runs/refine --lora 16
    torchrun --nproc_per_node 4 train/train.py ...   # several GPUs: still --update examples an update in all
    # a smoke run on a CPU: --limit 8 --max-len 1024 --max-steps 2

Weights are kept in fp32 and computed in bf16: at a step this small, an update of a bf16 weight is mostly rounded away. Each epoch
takes --weights of each role when several are trained at once (refine half as often: its answers are over half of all that is trained on); the part of a
role taken less often changes from epoch to epoch, so every example is seen. The weights at the end of each epoch are kept in
<out>/epoch-N (bf16, with the tokenizer and the phone's chat template; an adapter's as PEFT writes it), for the one to be chosen by how it
answers, not by its loss.

The logits are computed only where the loss is (the answer): over a request of 16K tokens and a vocabulary of 248K words those of
every position would take some 16 GB. Run again with the same --out, it goes on from the last checkpoint.
"""
import argparse
import json
import math
import os
import shutil

import lora
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

ROLES = ('language', 'refine', 'repair')
# The base model's loss on the validation set is under 1; a build of the model or its kernels that is wrong gives 5 and more.
WRONG_LOSS = 2.5


class Prepared(Dataset):
    """The examples of a split; `set_epoch` says which of a role taken less often than once an epoch are in it."""

    def __init__(self, path, max_len, limit=0, longest=False, weights=None):
        z = np.load(path)
        self.tokens, self.prompts, self.starts, roles = z['tokens'], z['prompts'], z['starts'], z['roles']
        lengths = np.diff(self.starts)
        rows = np.flatnonzero(lengths <= max_len)
        if limit:
            rows = rows[np.argsort(-lengths[rows])][:limit] if longest else rows[:limit]
        self.all = {i: rows[roles[rows] == i] for i in sorted(set(roles[rows].tolist()))}
        self.weights = weights
        # A role taken w times an epoch, w at most 1: a run through all of it takes 1/w epochs, then it starts again, in another order.
        self.rng = np.random.RandomState(7)
        self.order = {i: self.rng.permutation(r) for i, r in self.all.items()}
        self.take = {i: max(1, int(round(len(r) * (weights or {}).get(i, 1.0)))) for i, r in self.all.items()}
        self.set_epoch(0)

    def set_epoch(self, epoch):
        rows = []
        for i, order in self.order.items():
            n = self.take[i]
            at = (epoch * n) % len(order)
            rows.append(np.take(order, range(at, at + n), mode='wrap') if n < len(order) else order)
        self.rows = np.concatenate(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ids = self.tokens[self.starts[r]:self.starts[r + 1]].astype(np.int64)
        labels = ids.copy()
        labels[:self.prompts[r]] = -100
        return {'input_ids': ids, 'labels': labels}


def collate(pad_id, answer_logits=True):
    """A batch padded to its longest example. With answer_logits, the model is asked for the logits only at the positions
    whose next token is trained on (in any example of the batch: `logits_to_keep`), and the loss reads the labels there
    (`shift_labels`, the next token at each kept position): the same loss as over every position, without the logits of
    the request."""
    def go(batch):
        n = max(len(b['input_ids']) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b['input_ids'])
            ids[i, :k] = torch.from_numpy(b['input_ids'])
            labels[i, :k] = torch.from_numpy(b['labels'])
            mask[i, :k] = 1
        out = {'input_ids': ids, 'labels': labels, 'attention_mask': mask}
        if answer_logits:
            following = torch.nn.functional.pad(labels[:, 1:], (0, 1), value=-100)
            keep = (following != -100).any(dim=0).nonzero().squeeze(1)
            out['logits_to_keep'] = keep
            out['shift_labels'] = following[:, keep].contiguous()
        return out
    return go


class Epochs(TrainerCallback):
    """The data of each epoch, and its weights when it ends."""

    def __init__(self, train, keep, out):
        self.train, self.keep, self.out = train, keep, out

    def on_epoch_begin(self, args, state, control, **kw):
        self.train.set_epoch(int(round(state.epoch or 0)))

    def on_epoch_end(self, args, state, control, model=None, **kw):
        if state.is_world_process_zero and state.max_steps and state.epoch is not None:
            n = int(round(state.epoch))
            if n >= 1 and abs(state.epoch - n) < 0.02:
                self.keep(model, os.path.join(self.out, f'epoch-{n}'))


def save(model, tok, template, where):
    """The weights in bf16 with the tokenizer, for the converter to GGUF."""
    # A tied weight is written once, as the base model's files have it: the output layer is the embedding, and a second copy of it
    # would be in the GGUF too (670 MB for 530).
    state, seen = {}, set()
    for k, v in model.state_dict().items():
        if v.data_ptr() in seen and k.startswith('lm_head.'):
            continue
        seen.add(v.data_ptr())
        state[k] = v.detach().to(torch.bfloat16 if v.is_floating_point() else v.dtype).cpu()
    shutil.rmtree(where, ignore_errors=True)
    model.save_pretrained(where, state_dict=state)
    if template:
        tok.chat_template = template
    tok.save_pretrained(where)
    cfg = os.path.join(where, 'config.json')
    c = json.load(open(cfg))
    c['dtype'] = 'bfloat16'
    # Where a turn ends, as the phone's runtime reads it; the base model's config says <|endoftext|>.
    c['eos_token_id'] = tok.eos_token_id
    json.dump(c, open(cfg, 'w'), indent=1)
    print('saved', where, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--prep', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--lr', type=float, default=0, help='0: 1e-5 for a full fine-tune, 1e-4 for an adapter')
    ap.add_argument('--lora', type=int, default=0, help='the rank of an adapter; 0 trains every parameter')
    ap.add_argument('--weights', default='', help='how much of a role an epoch takes, the rest 1, by the place of the role in --roles of prepare.py: refine=0.5')
    ap.add_argument('--batch', type=int, default=1, help='examples per device step')
    ap.add_argument('--update', type=int, default=16, help='examples per optimizer update, over all devices')
    ap.add_argument('--max-len', type=int, default=16384)
    ap.add_argument('--eval-steps', type=int, default=200)
    ap.add_argument('--max-steps', type=int, default=-1)
    ap.add_argument('--limit', type=int, default=0, help='examples per split, for a smoke run')
    ap.add_argument('--longest', action='store_true', help='with --limit, the longest examples: the memory a full run needs')
    ap.add_argument('--template', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qwen3.5-chat-template.jinja'))
    ap.add_argument('--all-logits', action='store_true', help='logits at every position, as the model computes by default')
    a = ap.parse_args()

    gpu = torch.cuda.is_available()
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if a.update % (a.batch * world):
        raise SystemExit(f'--update {a.update} is not a multiple of --batch {a.batch} x {world} devices')
    accum = a.update // (a.batch * world)
    first = int(os.environ.get('RANK', '0')) == 0
    lr = a.lr or (1e-4 if a.lora else 1e-5)
    alpha = 2 * a.lora
    tok = AutoTokenizer.from_pretrained(a.model)
    template = open(a.template, encoding='utf-8').read()
    # An adapter's base does not move: bf16 is enough for it.
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if a.lora and gpu else torch.float32, attn_implementation='sdpa')
    model.config.use_cache = False
    adapted = lora.add(model, a.lora, alpha) if a.lora else []
    if a.lora and len(adapted) != lora.ADAPTED:
        raise SystemExit(f'{len(adapted)} layers take the adapter, not {lora.ADAPTED}: is --model Qwen3.5-0.8B?')
    if not a.lora and any(not p.requires_grad for p in model.parameters()):
        raise SystemExit('a parameter of the model is not trained')

    def keep(m, where):
        """What there is to keep of the model: the adapter, or the weights."""
        if a.lora:
            shutil.rmtree(where, ignore_errors=True)
            lora.save(m, adapted, a.lora, alpha, os.path.realpath(a.model), where)
            print('saved', where, flush=True)
        else:
            save(m, tok, template, where)

    weights = {ROLES.index(k): float(v) for k, v in (w.split('=') for w in a.weights.split(',') if w)}
    train = Prepared(os.path.join(a.prep, 'train.npz'), a.max_len, a.limit, a.longest, weights)
    val = Prepared(os.path.join(a.prep, 'validation.npz'), a.max_len, a.limit, a.longest)
    steps = math.ceil(len(train) / a.update * a.epochs)
    if first:
        print(f'{len(train)} examples an epoch {dict(train.take)} of {sum(len(r) for r in train.all.values())}, {len(val)} validation; '
              f'about {steps} updates of {a.update} ({world} x {a.batch} x {accum}); device {"cuda" if gpu else "cpu"}; '
              f'{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M of '
              f'{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters trained, lr {lr}', flush=True)

    full = a.max_steps < 0
    args = TrainingArguments(
        output_dir=os.path.join(a.out, 'checkpoints'), num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=lr,
        lr_scheduler_type='cosine', warmup_steps=0.03, weight_decay=0.0, max_grad_norm=1.0,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch, gradient_accumulation_steps=accum,
        bf16=gpu, gradient_checkpointing=gpu, gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=10 if full else 1, eval_strategy='steps', eval_steps=a.eval_steps if full else max(1, a.max_steps),
        # An adapter's run is short, and a checkpoint of it would be the whole model: it starts again instead.
        save_strategy='no' if a.lora else 'steps', save_steps=a.eval_steps if full else max(1, a.max_steps), save_total_limit=1,
        load_best_model_at_end=False, prediction_loss_only=True, report_to=[], dataloader_num_workers=0,
        remove_unused_columns=False, seed=7, ddp_find_unused_parameters=False if world > 1 else None)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=collate(tok.pad_token_id, not a.all_logits), processing_class=tok,
                      callbacks=[Epochs(train, keep, a.out)])
    ck = os.path.join(a.out, 'checkpoints')
    # A checkpoint goes on only over the data it was trained on.
    made_of = json.load(open(os.path.join(a.prep, 'lengths.json'))).get('fingerprint')
    mark = os.path.join(a.out, 'data-fingerprint')
    if os.path.exists(mark) and open(mark).read() != made_of and os.path.isdir(ck):
        raise SystemExit(f'{a.out} has a checkpoint of other data: move or delete {a.out} and start again')
    if first:
        os.makedirs(a.out, exist_ok=True)
        open(mark, 'w').write(made_of or '')
    resume = not a.lora and os.path.isdir(ck) and any(d.startswith('checkpoint-') for d in os.listdir(ck))
    before = trainer.evaluate()['eval_loss']
    if first:
        print(f'loss before training: {before:.4f}', flush=True)
    if not resume and before > WRONG_LOSS:
        raise SystemExit(f'the loss before training is {before:.2f}: the model or a kernel of it is not computing what it should. '
                         'Remove flash-linear-attention / causal_conv1d from the environment and run again.')
    trainer.train(resume_from_checkpoint=True if resume else None)
    after = trainer.evaluate()
    if first:
        keep(trainer.accelerator.unwrap_model(trainer.model), os.path.join(a.out, 'final'))
        json.dump({'loss_before': before, 'eval': after, 'updates': trainer.state.global_step, 'log': trainer.state.log_history,
                   'args': vars(a), 'lr': lr, 'devices': world, 'accum': accum}, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
        print(f"loss on validation: {before:.4f} before, {after['eval_loss']:.4f} after", flush=True)
        if full and after['eval_loss'] >= before:
            raise SystemExit('the validation loss did not fall: do not use this model')


if __name__ == '__main__':
    main()
