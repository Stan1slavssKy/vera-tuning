import argparse
import collections
from contextlib import nullcontext
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
import tokenizers
from tokenizers import Tokenizer

CONTEXTS = (8192, 16384)
ROLES = ('language', 'refine', 'repair')
RUNNER_BUDGETS = {'section': 6000, 'section-edit': 6000, 'program-edit': 8000,
                  'program-rewrite': 8000, 'program-repair': 2000, 'widget': 3000}
DEFAULT_BUDGET = 2000
MODEL = 'Qwen/Qwen2.5-Coder-1.5B-Instruct'
REVISION = '2e1fd397ee46e1388853d2af2c993145b0f1098a'
TOKENIZER_SHA256 = 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
TEMPLATE = Path(__file__).with_name('qwen2.5-chat-template.jinja')
IM_END = '<|im_end|>'
SPECIAL_IDS = {'<|endoftext|>': 151643, '<|im_start|>': 151644, IM_END: 151645}


def load_tokenizer(model_dir):
    if model_dir is not None:
        raw = (model_dir / 'tokenizer.json').read_bytes()
        source = {'directory': str(model_dir)}
    else:
        url = f'https://huggingface.co/{MODEL}/resolve/{REVISION}/tokenizer.json'
        with urlopen(url, timeout=30) as response:
            raw = response.read(8 * 1024 * 1024)
        source = {'model': MODEL, 'revision': REVISION}
    digest = sha256(raw).hexdigest()
    if model_dir is None and digest != TOKENIZER_SHA256:
        raise ValueError('public tokenizer.json failed its SHA-256 check')
    try:
        tokenizer = Tokenizer.from_str(raw.decode('utf-8'))
    except Exception as e:
        raise ValueError('could not load tokenizer.json') from e
    tokenizer.no_truncation()
    tokenizer.no_padding()
    for token, expected in SPECIAL_IDS.items():
        if tokenizer.encode(token, add_special_tokens=False).ids != [expected]:
            raise ValueError(f'not a Qwen2.5 tokenizer: expected {token} to encode as [{expected}]')
    return tokenizer, dict(source, sha256=digest, tokenizers=tokenizers.__version__)


def normalize_message(message, index):
    if not isinstance(message, dict) or message.get('role') not in ('system', 'user', 'assistant', 'tool'):
        raise ValueError(f'message {index}: expected a system, user, assistant or tool message')
    content = message.get('content')
    if content is not None and not isinstance(content, str):
        raise ValueError(f'message {index}: content must be text or null')
    calls = message.get('tool_calls')
    if calls is not None and (not isinstance(calls, list) or (calls and message['role'] != 'assistant')):
        raise ValueError(f'message {index}: tool_calls must be a list on the assistant')
    normalized = []
    for call in calls or []:
        fn = call.get('function', call) if isinstance(call, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get('name'), str) or not fn['name']:
            raise ValueError(f'message {index}: tool call has no function name')
        arguments = fn.get('arguments')
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as e:
                raise ValueError(f'message {index}: tool call arguments are not valid JSON') from e
        normalized.append({'name': fn['name'], 'arguments': arguments})
    return {'role': message['role'], 'content': content or '', 'tool_calls': normalized}


def render(template, row):
    messages = row.get('messages')
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError('expected messages with a prompt and a final assistant answer')
    messages = [normalize_message(m, i) for i, m in enumerate(messages, 1)]
    last = messages[-1]
    if last['role'] != 'assistant' or not (last['content'].strip() or last['tool_calls']):
        raise ValueError('final message must be a nonempty assistant answer')
    tools = row.get('tools')
    if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
        raise ValueError('tools must be a list of objects or null')
    prompt = template.render(messages=messages[:-1], tools=tools, add_generation_prompt=True)
    full = template.render(messages=messages, tools=tools, add_generation_prompt=False)
    if not (full.startswith(prompt) and full.endswith(IM_END + '\n')):
        raise ValueError('chat template does not yield a prompt prefix and an answer ending in <|im_end|>')
    return prompt, full[len(prompt):-1]


def read_object(line):
    row = json.loads(line.decode('utf-8'))
    if not isinstance(row, dict):
        raise ValueError('expected a JSON object')
    return row


def input_stream(path):
    if str(path) == '-':
        return nullcontext(sys.stdin.buffer)
    return gzip.open(path, 'rb') if path.suffix == '.gz' else path.open('rb')


def count_prompts(tokenizer, path):
    failed = False
    with input_stream(path) as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            result = {}
            try:
                row = read_object(line)
                if 'id' in row:
                    result['id'] = row['id']
                if not isinstance(row.get('prompt'), str):
                    raise ValueError('prompt must be a string')
                result['prompt_tokens'] = len(tokenizer.encode(row['prompt'], add_special_tokens=False).ids)
            except (ValueError, TypeError) as e:
                result.update(line=number, error=str(e))
                failed = True
            print(json.dumps(result), flush=True)
    return int(failed)


def jsonl(base):
    return next((p for p in (base, base.with_suffix('.jsonl.gz')) if p.is_file()), None)


def inputs(data):
    bases = [(role, data / role) for role in ROLES if (data / role).is_dir()] or [('', data)]
    for split in ('train', 'validation', 'test'):
        for role, base in bases:
            yield f'{split}/{role}' if role else split, base / (split + '.jsonl')
    for role in (*ROLES, 'phone'):
        base = data / 'eval' / (role + '.jsonl')
        if jsonl(base):
            yield f'eval/{role}', base


def stats(values):
    values = sorted(values)
    n = len(values)
    if not n:
        return None
    return {'min': values[0], 'p50': values[n // 2], 'p95': values[n * 95 // 100],
            'max': values[-1], 'tokens': sum(values)}


def summarize(lengths):
    windows = {}
    for limit in CONTEXTS:
        available = [max(0, limit - p) for p, _, _ in lengths]
        effective = [min(b, room) for (_, _, b), room in zip(lengths, available)]
        windows[limit] = {
            'prompt_over_context': sum(p > limit for p, _, _ in lengths),
            'prompt_at_context': sum(p == limit for p, _, _ in lengths),
            'reference_over_context': sum(p + a > limit for p, a, _ in lengths),
            'budget_clipped': sum(b > room for (_, _, b), room in zip(lengths, available)),
            'reference_over_effective_budget': sum(a > cap for (_, a, _), cap in zip(lengths, effective)),
            'available_answer_tokens': stats(available),
            'effective_answer_budget': stats(effective),
        }
    return {'rows': len(lengths), 'prompt_tokens': stats(p for p, _, _ in lengths),
            'answer_tokens': stats(a for _, a, _ in lengths), 'total_tokens': stats(p + a for p, a, _ in lengths),
            'requested_answer_budget': stats(b for _, _, b in lengths),
            'reference_over_requested_budget': sum(a > b for _, a, b in lengths), 'contexts': windows}


def runner_budget(task, role):
    return DEFAULT_BUDGET if role == 'repair' and task != 'widget' else RUNNER_BUDGETS.get(task, DEFAULT_BUDGET)


def audit_file(tokenizer, template, path, issues):
    lengths, by_task, by_phone = [], collections.defaultdict(list), collections.defaultdict(list)
    digest = sha256()
    with input_stream(path) as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                row = read_object(line)
                metadata = row.get('metadata')
                if not isinstance(metadata, dict) or not all(isinstance(metadata.get(k), str) and metadata[k] for k in ('task', 'turn')):
                    raise ValueError('expected metadata.task and metadata.turn strings')
                if metadata.get('role') is not None and not isinstance(metadata['role'], str):
                    raise ValueError('metadata.role must be a string')
                prompt, answer = render(template, row)
                p = tokenizer.encode(prompt, add_special_tokens=False).ids
                a = tokenizer.encode(answer, add_special_tokens=False).ids
                if not a or a[-1] != SPECIAL_IDS[IM_END]:
                    raise ValueError('answer does not tokenize with <|im_end|> at the end')
                size = (len(p), len(a), runner_budget(metadata['task'], metadata.get('role')))
            except (ValueError, TypeError, jinja2.TemplateError) as e:
                issues.append({'file': str(path), 'line': number, 'error': str(e)})
                continue
            lengths.append(size)
            by_task[metadata['task'] + ' / ' + metadata['turn']].append(size)
            if isinstance(metadata.get('phone'), str):
                by_phone[metadata['phone']].append(size)
    if not lengths:
        issues.append({'file': str(path), 'error': 'no countable rows'})
    report = dict(summarize(lengths), file=str(path), jsonl_sha256=digest.hexdigest(),
                  by_task={key: summarize(rows) for key, rows in sorted(by_task.items())})
    if by_phone:
        report['by_phone'] = {key: summarize(rows) for key, rows in sorted(by_phone.items())}
    return report


def audit(tokenizer, source, data):
    raw_template = TEMPLATE.read_bytes()
    env = ImmutableSandboxedEnvironment(autoescape=False)
    env.filters['tojson'] = lambda value: json.dumps(value, ensure_ascii=False)
    template = env.from_string(raw_template.decode('utf-8'))
    report = {'tokenizer': source, 'template': {'name': TEMPLATE.name, 'sha256': sha256(raw_template).hexdigest(),
                                               'jinja2': jinja2.__version__},
              'budget_policy': {'source': 'eval/run.js', 'by_task': RUNNER_BUDGETS, 'default': DEFAULT_BUDGET,
                                'repair_except_widget': DEFAULT_BUDGET},
              'splits': {}, 'input_issues': []}
    splits, issues = report['splits'], report['input_issues']
    for name, base in inputs(data):
        path = jsonl(base)
        if path is None:
            issues.append({'file': str(base), 'error': 'missing .jsonl or .jsonl.gz'})
            continue
        try:
            splits[name] = audit_file(tokenizer, template, path, issues)
        except (OSError, EOFError) as e:
            issues.append({'file': str(path), 'error': str(e)})
    if not any(name.startswith('eval/') for name in splits):
        issues.append({'file': str(data / 'eval'), 'error': 'no readable eval sets'})
    print(json.dumps(report, indent=2))
    return int(bool(issues))


def main():
    parser = argparse.ArgumentParser(description='Count Qwen2.5 context with the phone template. Requires tokenizers and Jinja2.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--model', type=Path, metavar='DIR', help='local model directory with tokenizer.json; no network')
    source.add_argument('--public-tokenizer', action='store_true', help='fetch only the pinned public tokenizer.json into RAM')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--data', type=Path, metavar='DIR', help='audit dataset splits and eval sets; print a JSON report')
    mode.add_argument('--prompts-jsonl', type=Path, metavar='FILE',
                      help='count exact rendered prompts from JSONL (or - for stdin); {id?, prompt} -> {id?, prompt_tokens}')
    args = parser.parse_args()
    try:
        tokenizer, info = load_tokenizer(args.model)
        if args.prompts_jsonl is not None:
            return count_prompts(tokenizer, args.prompts_jsonl)
        return audit(tokenizer, info, args.data)
    except (OSError, EOFError, ValueError) as e:
        parser.exit(1, f'{parser.prog}: {e}\n')


if __name__ == '__main__':
    sys.exit(main())
