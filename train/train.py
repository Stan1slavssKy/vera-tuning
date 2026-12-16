#!/usr/bin/env python3
"""Fine-tune of Qwen3.5-0.8B (or of Qwen2.5-Coder, data/v4: the chat template and the bound on the loss before training
follow the model's type) on the prepared examples (train/prepare.py): the loss on each answer alone. Every parameter (the base:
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
import hashlib
import json
import math
import os
import shutil
import types
from pathlib import Path

import lora
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from transformers.modeling_outputs import CausalLMOutputWithPast
from torch.utils.checkpoint import checkpoint

ROLES = ('language', 'refine', 'repair')
# The base model's loss on the validation set is under 1; a build of the model or its kernels that is wrong gives 5 and more.
WRONG_LOSS = 2.5
# A base that has never been trained on this format (Qwen2.5-Coder, data/v4) starts well above WRONG_LOSS, so that bound would
# refuse every first run of a new base. This one is a sanity bound and not a calibration: it lets through anything plausible and
# still catches a prompt the model is not shown as it was rendered -- another chat template, another tokenizer, an answer mask
# that slipped. Bring it down to about twice what `SMOKE=1 DATA=data/v4 train/run.sh` prints once that is measured.
UNTUNED_LOSS = 10.0


def enable_chunked_loss(model, chunk_size):
    """Opt-in bounded vocabulary projection; keep Trainer's native token normalization and DDP forward path."""
    if chunk_size <= 0:
        raise ValueError('loss chunk size must be positive')
    if model.config.model_type not in ('qwen2', 'qwen3_5_text'):
        raise ValueError('chunked loss supports Qwen2 and Qwen3.5 text causal LMs only')
    original = model.forward

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        if labels is None:
            return original(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                            use_cache=use_cache, logits_to_keep=logits_to_keep, **kwargs)
        shift_labels = kwargs.pop('shift_labels', None)
        num_items = kwargs.pop('num_items_in_batch', None)
        return_dict = kwargs.pop('return_dict', self.config.return_dict)
        if not return_dict or past_key_values is not None or use_cache or (use_cache is None and self.config.use_cache):
            raise ValueError('chunked loss requires return_dict=True and use_cache=False, without past_key_values')
        if kwargs.keys() - {'output_attentions', 'output_hidden_states'}:
            raise ValueError(f'unsupported chunked loss arguments: {sorted(kwargs)}')
        if shift_labels is None and not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
            raise ValueError('selected logits require aligned shift_labels (use the training collator)')
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                             past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                             use_cache=False, return_dict=True, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden = outputs.last_hidden_state[:, indices, :]
        if shift_labels is None:
            shift_labels = torch.nn.functional.pad(labels[:, 1:], (0, 1), value=-100)
        if shift_labels.shape != hidden.shape[:2]:
            raise ValueError('shift_labels must match the batch and selected logits positions')
        targets = shift_labels.reshape(-1).to(hidden.device)
        hidden = hidden.reshape(-1, hidden.shape[-1])
        valid = targets != -100
        hidden, targets = hidden[valid], targets[valid]

        def project(h, target):
            return torch.nn.functional.cross_entropy(self.lm_head(h).float(), target, reduction='sum')

        total = hidden.sum() * 0.0
        for start in range(0, targets.numel(), chunk_size):
            h, target = hidden[start:start + chunk_size], targets[start:start + chunk_size]
            total = total + (checkpoint(project, h, target, use_reentrant=False)
                             if torch.is_grad_enabled() else project(h, target))
        # Trainer supplies the token count for the entire accumulated batch (and gathered DDP batch).
        # With no supplied count, mirror the stock per-batch mean, including NaN for all-masked inputs.
        denominator = num_items.to(total.device) if isinstance(num_items, torch.Tensor) else num_items
        loss = total / (denominator if denominator is not None else targets.numel())
        return CausalLMOutputWithPast(loss=loss, past_key_values=outputs.past_key_values,
                                     hidden_states=outputs.hidden_states, attentions=outputs.attentions)

    model.forward = types.MethodType(forward, model)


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


class AdapterCheckpoints(TrainerCallback):
    """Commit a full adapter checkpoint only after Trainer has saved every rank's state."""

    marker = 'adapter-training-state.json'

    def __init__(self, base, settings):
        base = Path(base).resolve()
        weights = sorted([*base.glob('*.safetensors'), *base.glob('pytorch_model*.bin')])
        if not weights or not (base / 'config.json').is_file():
            raise ValueError('resumable adapters require --model to be a local base with weights and config.json')
        digest = hashlib.sha256()
        for path in [base / 'config.json', *weights]:
            digest.update(path.name.encode())
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
        self.identity = dict(version=1, base=str(base), base_sha256=digest.hexdigest(), settings=settings)

    def complete(self, root):
        found = []
        for path in Path(root).glob('checkpoint-*'):
            if not path.name.removeprefix('checkpoint-').isdigit():
                continue
            try:
                record = json.loads((path / self.marker).read_text())
                if not isinstance(record.get('identity'), dict):
                    continue
                if not record['files'] or any(not (path / name).is_file() or (path / name).stat().st_size != size
                                              for name, size in record['files'].items()):
                    continue
                found.append((int(path.name.split('-')[-1]), path, record))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(found)

    def latest(self, root):
        complete = self.complete(root)
        if not complete:
            if any(Path(root).glob('checkpoint-*')):
                raise ValueError('no complete adapter training checkpoint; move this output aside to start again')
            return None
        _, path, record = complete[-1]
        if record['identity'] != self.identity:
            raise ValueError(f'{path} has incompatible adapter base or training settings; use the original settings or a new --out')
        return str(path)

    def on_save(self, args, state, control, **kw):
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        if not state.is_world_process_zero:
            return
        path = Path(args.output_dir) / f'checkpoint-{state.global_step}'
        files = {p.name: p.stat().st_size for p in path.iterdir() if p.is_file() and p.name not in (self.marker, self.marker + '.tmp')}
        if not {'optimizer.pt', 'scheduler.pt', 'trainer_state.json'} <= files.keys() or not any(n.startswith('rng_state') for n in files):
            raise ValueError(f'{path} is missing resumable Trainer state')
        temporary = path / (self.marker + '.tmp')
        with temporary.open('w') as stream:
            json.dump(dict(identity=self.identity, files=files), stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path / self.marker)
        # Rotate only committed saves, so an interrupted newer save cannot evict the fallback.
        for _, old, _ in self.complete(args.output_dir)[:-2]:
            shutil.rmtree(old)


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
    ap.add_argument('--weight-decay', type=float, default=0.0, help='AdamW weight decay (biases and normalization weights are excluded)')
    ap.add_argument('--lora', type=int, default=0, help='the rank of an adapter; 0 trains every parameter')
    ap.add_argument('--weights', default='', help='how much of a role an epoch takes, the rest 1, by the place of the role in --roles of prepare.py: refine=0.5')
    ap.add_argument('--batch', type=int, default=1, help='examples per device step')
    ap.add_argument('--update', type=int, default=16, help='examples per optimizer update, over all devices')
    ap.add_argument('--max-len', type=int, default=16384)
    ap.add_argument('--eval-steps', type=int, default=200)
    ap.add_argument('--max-steps', type=int, default=-1)
    ap.add_argument('--limit', type=int, default=0, help='examples per split, for a smoke run')
    ap.add_argument('--longest', action='store_true', help='with --limit, the longest examples: the memory a full run needs')
    ap.add_argument('--template')
    ap.add_argument('--all-logits', action='store_true', help='logits at every position, as the model computes by default')
    ap.add_argument('--loss-chunk-size', type=int, default=int(os.environ.get('LOSS_CHUNK_SIZE', '0')),
                    help='opt-in answer projection chunks (128 recommended); 0 keeps the native loss')
    ap.add_argument('--save-adapter-training-state', action='store_true',
                    default=os.environ.get('SAVE_ADAPTER_TRAINING_STATE') == '1',
                    help='save/resume full Trainer checkpoints for LoRA too (includes the frozen base)')
    a = ap.parse_args()
    if not math.isfinite(a.weight_decay) or a.weight_decay < 0:
        ap.error('--weight-decay must be a finite nonnegative number')
    if a.loss_chunk_size < 0:
        ap.error('--loss-chunk-size must be nonnegative')
    if a.lora < 0:
        ap.error('--lora must be nonnegative')

    gpu = torch.cuda.is_available()
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if a.update % (a.batch * world):
        raise SystemExit(f'--update {a.update} is not a multiple of --batch {a.batch} x {world} devices')
    accum = a.update // (a.batch * world)
    first = int(os.environ.get('RANK', '0')) == 0
    lr = a.lr or (1e-4 if a.lora else 1e-5)
    alpha = 2 * a.lora
    tok = AutoTokenizer.from_pretrained(a.model)
    # An adapter's base does not move: bf16 is enough for it.
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if a.lora and gpu else torch.float32, attn_implementation='sdpa')
    qwen2 = model.config.model_type == 'qwen2'
    if a.template is None:
        name = 'qwen2.5-chat-template.jinja' if qwen2 else 'qwen3.5-chat-template.jinja'
        a.template = str(Path(__file__).resolve().with_name(name))
    template = Path(a.template).read_text(encoding='utf-8')
    tok.chat_template = template
    model.config.use_cache = False
    adapted = lora.add(model, a.lora, alpha) if a.lora else []
    if a.loss_chunk_size:
        enable_chunked_loss(model, a.loss_chunk_size)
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
              f'{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters trained, lr {lr}, weight decay {a.weight_decay}', flush=True)

    full = a.max_steps < 0
    save_checkpoints = not a.lora or a.save_adapter_training_state
    args = TrainingArguments(
        output_dir=os.path.join(a.out, 'checkpoints'), num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=lr,
        lr_scheduler_type='cosine', warmup_steps=0.03, weight_decay=a.weight_decay, max_grad_norm=1.0,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch, gradient_accumulation_steps=accum,
        bf16=gpu, gradient_checkpointing=gpu, gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=10 if full else 1, eval_strategy='steps', eval_steps=a.eval_steps if full else max(1, a.max_steps),
        # A resumable adapter checkpoint also contains the frozen base and optimizer state.
        save_strategy='steps' if save_checkpoints else 'no', save_steps=a.eval_steps if full else max(1, a.max_steps),
        save_total_limit=None if a.lora and save_checkpoints else 1,
        load_best_model_at_end=False, prediction_loss_only=True, report_to=[], dataloader_num_workers=0,
        remove_unused_columns=False, seed=7, ddp_find_unused_parameters=False if world > 1 else None)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=collate(tok.pad_token_id, not a.all_logits), processing_class=tok,
                      callbacks=[Epochs(train, keep, a.out)])
    ck = os.path.join(a.out, 'checkpoints')
    # A checkpoint goes on only over the data it was trained on.
    made_of = json.load(open(os.path.join(a.prep, 'lengths.json'))).get('fingerprint')
    adapter_checkpoints = None
    if a.lora and save_checkpoints:
        settings = {k: vars(a)[k] for k in ('lora', 'epochs', 'max_steps', 'batch', 'update', 'max_len',
                                            'weights', 'limit', 'longest', 'loss_chunk_size', 'all_logits')}
        settings.update(lr=lr, world=world, data=made_of, bf16=gpu, seed=args.seed,
                        optimizer=args.optim.value, scheduler=args.lr_scheduler_type.value,
                        warmup=args.warmup_steps, weight_decay=args.weight_decay, max_grad_norm=args.max_grad_norm)
        adapter_checkpoints = AdapterCheckpoints(a.model, settings)
        trainer.add_callback(adapter_checkpoints)
    mark = os.path.join(a.out, 'data-fingerprint')
    if os.path.exists(mark) and open(mark).read() != made_of and os.path.isdir(ck):
        raise SystemExit(f'{a.out} has a checkpoint of other data: move or delete {a.out} and start again')
    if first:
        os.makedirs(a.out, exist_ok=True)
        open(mark, 'w').write(made_of or '')
    resume = save_checkpoints and os.path.isdir(ck) and any(d.startswith('checkpoint-') for d in os.listdir(ck))
    if adapter_checkpoints:
        resume = adapter_checkpoints.latest(ck)
    before = trainer.evaluate()['eval_loss']
    if first:
        print(f'loss before training: {before:.4f}', flush=True)
    if not math.isfinite(before):
        raise SystemExit(f'the loss before training is not finite: {before}')
    ceiling = UNTUNED_LOSS if qwen2 else WRONG_LOSS
    if not resume and before > ceiling:
        raise SystemExit(f'the loss before training is {before:.2f}, over {ceiling}: the model is not being shown what it should. '
                         'Check --model, --template and the tokenizer that prepared the data'
                         + ('.' if qwen2 else ', and remove flash-linear-attention / causal_conv1d from the environment.'))
    trainer.train(resume_from_checkpoint=resume if adapter_checkpoints else (True if resume else None))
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
