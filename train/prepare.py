#!/usr/bin/env python3
"""The exported examples (tools/export.js) as the model is trained on them: each rendered with the phone's chat template
(train/qwen3.5-chat-template.jinja, tools included; not the model's own, which refuses a chat with a system message later
in it), tokenized, with the loss on the answer alone -- the last assistant message; every token before it (system, request,
history, tool results) is masked with -100.

    .venv/bin/python train/prepare.py --model MODEL_DIR --data data/v2 --out runs/prep [--max-len 16384]
        [--template FILE|model] [--roles language,refine,repair]

--data is a set in roles (data/v2: language/, refine/, repair/; --roles takes some of them) or flat (data/v1). Splits are read
from .jsonl, or from .jsonl.gz when there is no .jsonl beside it.

Does nothing when <out> was made of the same data, template, tokenizer and length; makes it again when one of them changed.

Writes <out>/<split>.npz (tokens, how many of them are the prompt, where each example starts, its role) and <out>/lengths.json; an
example longer than --max-len is left out and counted, never cut: a cut answer teaches an answer that stops in the middle.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os

import numpy as np
from transformers import AutoTokenizer

ROLES = ('language', 'refine', 'repair')


def tool_calls_as_objects(messages):
    """Tool calls as Qwen writes them: arguments an object, not the JSON string the OpenAI-style API carries."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get('tool_calls'):
            calls = []
            for c in m['tool_calls']:
                f = dict(c['function'])
                if isinstance(f.get('arguments'), str):
                    f['arguments'] = json.loads(f['arguments'])
                calls.append({'type': 'function', 'function': f})
            m['tool_calls'] = calls
            m['content'] = m.get('content') or ''
        out.append(m)
    return out


def render(tok, row):
    """(prompt, answer) as text. The answer ends with the token that ends a turn."""
    messages = tool_calls_as_objects(row['messages'])
    tools = row.get('tools') or None
    prompt = tok.apply_chat_template(messages[:-1], tools=tools, add_generation_prompt=True, tokenize=False)
    full = tok.apply_chat_template(messages, tools=tools, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError('the template does not render the history the same with and without the answer')
    # The answer ends at its <|im_end|>; what the template adds after it (a newline) is not trained on.
    answer = full[len(prompt):]
    end = answer.rfind(tok.eos_token)
    return prompt, answer[:end + len(tok.eos_token)] if end >= 0 else answer + tok.eos_token


def rows_of(data, role, split):
    path = os.path.join(data, role, split + '.jsonl') if role else os.path.join(data, split + '.jsonl')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            yield from (json.loads(line) for line in f)
    elif os.path.exists(path + '.gz'):
        with gzip.open(path + '.gz', 'rt', encoding='utf-8') as f:
            yield from (json.loads(line) for line in f)


def fingerprint(a, roles):
    """What the prepared examples depend on: the data as read, the template, the length and the tokenizer."""
    h = hashlib.sha256()
    files = [os.path.join(a.data, r, s + '.jsonl') if r else os.path.join(a.data, s + '.jsonl') for r in roles for s in ('train', 'validation')]
    for f in files:
        raw = f if os.path.exists(f) else f + '.gz'
        with (gzip.open(raw, 'rb') if raw.endswith('.gz') else open(raw, 'rb')) as fh:
            for block in iter(lambda: fh.read(1 << 20), b''):
                h.update(block)
    for f in ([a.template] if a.template != 'model' else []) + [os.path.join(a.model, x) for x in ('tokenizer.json', 'tokenizer_config.json')]:
        if os.path.exists(f):
            h.update(open(f, 'rb').read())
    h.update(json.dumps([a.max_len, roles, a.template]).encode() if a.template == 'model' else json.dumps([a.max_len, roles]).encode())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-len', type=int, default=16384)
    ap.add_argument('--roles', default=','.join(ROLES))
    ap.add_argument('--template', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qwen3.5-chat-template.jinja'))
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.template != 'model':
        tok.chat_template = open(a.template, encoding='utf-8').read()
    if tok.eos_token != '<|im_end|>':
        raise SystemExit(f'the tokenizer ends a turn with {tok.eos_token}, the phone waits for <|im_end|>')
    in_roles = os.path.isdir(os.path.join(a.data, 'language'))
    roles = [r for r in a.roles.split(',')] if in_roles else ['']
    made_of = fingerprint(a, roles)
    lengths = os.path.join(a.out, 'lengths.json')
    if os.path.exists(lengths) and json.load(open(lengths)).get('fingerprint') == made_of and all(os.path.exists(os.path.join(a.out, s + '.npz')) for s in ('train', 'validation')):
        print(f'{a.out}: up to date')
        return
    os.makedirs(a.out, exist_ok=True)
    report = {'fingerprint': made_of, 'max_len': a.max_len, 'data': a.data, 'roles': roles, 'splits': {}}
    for split in ('train', 'validation'):
        tokens, prompts, starts, role_of = [], [], [0], []
        kept, too_long, by_task = 0, collections.Counter(), collections.defaultdict(list)
        answer_tokens = collections.Counter()
        for ri, role in enumerate(roles):
            for row in rows_of(a.data, role, split):
                task = row['metadata']['task'] + ' / ' + row['metadata']['turn']
                prompt, answer = render(tok, row)
                p = tok(prompt, add_special_tokens=False)['input_ids']
                q = tok(answer, add_special_tokens=False)['input_ids']
                if q[-1] != tok.eos_token_id:
                    raise SystemExit(f'an answer does not end with {tok.eos_token}: {task}')
                by_task[(role + ' ' if role else '') + task].append(len(p) + len(q))
                if len(p) + len(q) > a.max_len:
                    too_long[task] += 1
                    continue
                kept += 1
                answer_tokens[role] += len(q)
                tokens.append(np.array(p + q, dtype=np.int32))
                prompts.append(len(p))
                starts.append(starts[-1] + len(p) + len(q))
                role_of.append(ri)
        if not kept:
            raise SystemExit(f'no {split} examples under {a.data}')
        np.savez(os.path.join(a.out, split + '.npz'), tokens=np.concatenate(tokens), prompts=np.array(prompts, dtype=np.int32),
                 starts=np.array(starts, dtype=np.int64), roles=np.array(role_of, dtype=np.int8))
        report['splits'][split] = {
            'kept': kept, 'too_long': dict(too_long), 'tokens': int(starts[-1]), 'answer_tokens': dict(answer_tokens),
            'by_task': {t: {'n': len(v), 'p50': sorted(v)[len(v) // 2], 'p95': sorted(v)[int(len(v) * .95)], 'max': max(v)}
                        for t, v in sorted(by_task.items())}}
        print(f"{split}: {kept} kept, {sum(too_long.values())} over {a.max_len} tokens, {starts[-1] / 1e6:.1f}M tokens, "
              f"trained on (answers): {dict(answer_tokens)}")
    json.dump(report, open(os.path.join(a.out, 'lengths.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
