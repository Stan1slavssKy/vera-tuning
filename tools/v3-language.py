#!/usr/bin/env python3
"""data/v3: the language set alone, for a model that writes apps and answers in chat on the phone and does not change or mend a
program there (no refine, no repair, no adapters). Read from an export made with --app and --phone-files (tools/export.js),
its eval rerendered (tools/make-eval.py OUT --rerender):

    .venv/bin/python tools/v3-language.py EXPORT data/v3 [--max-len 8192] [--copies 2] [--per-function 60] [--generated-per-app 2]

What it leaves out or changes, each counted in OUT/stats.json:
- home-screen widgets (task widget): not in this release;
- a section answer from tools/templates.js that train already has, in validation and test (it would be measured as recall),
  and in train more than --copies of one answer to one need (the program around it differs, the answer does not);
- sections whose phone call nobody asked for (DECORATIVE: read one by one), a teacher's extra the model should not learn;
- the catalogue's whenFinished holes: three, with a system of their own, two of them wrong;
- declines of tools/new-sections.js --decline that tools/refusal-check.js did not accept (review/auto-verdicts.tsv);
- sections tools/behaviour.js found not to do their need (review/behaviour-sections*.jsonl: wrong, not made), except partial
  declines, whose declined need is not done by design (the judge of refusals reads those);
- answers a person or a reviewer corrected (review/answer-fixes.jsonl, role language): found by their run, app, task, turn and needs,
  since the request is written again for this set and the exact one export.js's applyReviewedAnswers matches is v2's;
- in chat, ** and * emphasis, which the phone shows as asterisks (the system says: plain text, without markdown); lists stay;
- in train, sections of tools/new-sections.js beyond --generated-per-app for one app (by hash): the program around them is the same;
- in train, sections calling one phone function beyond --per-function (by the first one they call): generated ones
  (new-sections.js) go first, by hash, so a few kinds of call do not drown the rest;
- examples longer than --max-len tokens, counted as train/prepare.py counts them (rendered with its chat template, tools
  included, by the model's tokenizer), which training at that length would leave out anyway.
The answers are otherwise the teacher's, as exported. The same input gives the same files.

eval/phone.jsonl: the sections of validation and test that the phone's functions are found for, each marked metadata.phone:
decline (it says this phone cannot do a need, a partial decline first), call (the answer calls one) and no-call (it calls none: as many as call, chosen by
hash), so eval/run.js can say whether a model calls when it should, the function it should, and only then.
"""
import argparse, collections, gzip, hashlib, json, os, re, shutil, sys

MODEL = os.path.expanduser('~/work/vera/models/Qwen3.5-0.8B')
SPLITS = ('train', 'validation', 'test')

# (label, words of the need, the call): read one by one; nothing in the request or the need asks for what the call does.
DECORATIVE = [
    ('generators-006', 'picks a random compliment', 'SensorServiceKit.vibrator.vibrate'),
    ('generators-012', 'picks one dare at random', 'SensorServiceKit.vibrator.vibrate'),
    ('language-drill-015', 'common German nouns', 'SensorServiceKit.vibrator.vibrate'),
    ('language-drill-017', 'Italian sentences with a blank', 'SensorServiceKit.vibrator.vibrate'),
    ('guess-game-014', 'letter-tile picker', 'SensorServiceKit.vibrator.vibrate'),
    ('since-last-007', 'small counter where the person taps', 'SensorServiceKit.vibrator.vibrate'),
    ('shift-plan-015', 'tip box that shows a message', 'SensorServiceKit.vibrator.vibrate'),
    ('seed-start-001', 'Start seeds on', 'com.huawei.hmos.calendar/phone/MainAbility'),
]

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'train'))
PHONE_CALL = re.compile(r'sdk\.call\(\s*"(?!Vera\.Ask\.)|intent\.call\(')
FOUND = '\n\nPhone functions found'


def new_declines_accepted():
    """Keys of declines of new-sections.js --decline that are accepted: tools/refusal-check.js's verdict (review/auto-verdicts.tsv),
    unless a person's (review/verdicts.tsv) says otherwise."""
    verdict = {}
    for name in ('auto-verdicts.tsv', 'verdicts.tsv'):
        path = os.path.join(ROOT, 'review', name)
        if not os.path.exists(path):
            continue
        for line in open(path, encoding='utf-8'):
            f = line.rstrip('\n').split('\t')
            if len(f) >= 2 and f[0].startswith('ns|'):
                verdict[f[0]] = f[1]
    return {k for k, v in verdict.items() if v == 'accept'}


def new_section_key(m):
    return 'ns|' + hashlib.sha256((m['run'] + '|' + m['label'] + '|' + '\n'.join(m['needs'])).encode()).hexdigest()[:16]


def answer_fixes():
    """Corrected answers of review/answer-fixes.jsonl for the language set, by (run, label, task, turn, needs)."""
    out = {}
    for line in open(os.path.join(ROOT, 'review', 'answer-fixes.jsonl'), encoding='utf-8'):
        f = json.loads(line)
        if f.get('role') == 'language' and f.get('needs'):
            out[json.dumps([f['run'], f['label'], f['task'], f['turn'], f['needs']])] = f['answer']
    return out


def not_done():
    """run|label|change of the sections tools/behaviour.js found not to do their need."""
    out = set()
    review = os.path.join(ROOT, 'review')
    for f in sorted(os.listdir(review)):
        if re.match(r'behaviour-sections.*\.jsonl$', f):
            for x in read(os.path.join(review, f)):
                if x.get('verdict') in ('wrong', 'not made'):
                    out.add('|'.join([x['run'], x['label'], x['change']]))
    return out


def phone_kind(r):
    m = r['metadata']
    if m['task'] != 'section' or FOUND not in r['messages'][1]['content']:
        return None
    if m['turn'] == 'decline':
        return 'decline'
    if PHONE_CALL.search(answer(r)):
        return 'call'
    if '<cannot' in answer(r):
        return 'decline'
    return 'no-call'


BOLD = re.compile(r'\*\*([^*\n]+)\*\*')
ITALIC = re.compile(r'(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])')


def read(path):
    """A .jsonl, or the .jsonl.gz beside it when it is not unpacked (git has only those)."""
    if not os.path.exists(path) and os.path.exists(path + '.gz'):
        with gzip.open(path + '.gz', 'rt', encoding='utf-8') as f:
            return [json.loads(l) for l in f if l.strip()]
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(path, 'rb') as f, gzip.GzipFile(path + '.gz', 'wb', 9, mtime=0) as g:
        g.write(f.read())


def answer(r):
    return r['messages'][-1].get('content') or ''


def template_key(r):
    """One need and one answer of tools/templates.js, whatever the program around them."""
    m = r['metadata']
    if m['task'] != 'section' or m.get('source') != 'template':
        return None
    return json.dumps([m.get('needs') or [], re.sub(r'\s+', ' ', answer(r))])


def decorative(r):
    m = r['metadata']
    if m['task'] != 'section':
        return False
    needs = ' '.join(m.get('needs') or [])
    return any(m['label'] == label and words in needs and '"' + call + '"' in answer(r) for label, words, call in DECORATIVE)


def plain_chat(r):
    """The chat with emphasis taken out of what the assistant says; the number of spans taken out."""
    if r['metadata']['task'] != 'chat':
        return r, 0
    taken = 0
    messages = []
    for m in r['messages']:
        if m['role'] == 'assistant' and m.get('content'):
            text, a = BOLD.subn(r'\1', m['content'])
            text, b = ITALIC.subn(r'\1', text)
            taken += a + b
            m = dict(m, content=text)
        messages.append(m)
    return dict(r, messages=messages), taken


CALLED = re.compile(r'(?:sdk|intent)\.call\(\s*"(?!Vera\.Ask\.)([^"]+)"')


def cap_generated(rows, limit, dropped, gone, ident):
    """At most `limit` sections of tools/new-sections.js on one app's program: those that call the phone or decline first, then by hash."""
    order = sorted((i for i, r in enumerate(rows) if r['metadata'].get('source') == 'new-section'),
                   key=lambda i: (not (rows[i]['metadata']['turn'] == 'decline' or CALLED.search(answer(rows[i]))),
                                  hashlib.sha256(rows[i]['messages'][1]['content'].encode()).hexdigest()))
    seen, out_ = collections.Counter(), set()
    for i in order:
        app = (rows[i]['metadata'].get('run'), rows[i]['metadata']['label'])
        seen[app] += 1
        if seen[app] > limit:
            out_.add(i)
    for i in out_:
        dropped['over %d generated sections for one app / train' % limit] += 1
        gone.add(ident(rows[i]))
    return [r for i, r in enumerate(rows) if i not in out_]


def cap_functions(rows, limit, dropped, gone, ident):
    """At most `limit` sections whose first phone call is one function; generated ones are let go first, by hash."""
    def first_call(r):
        m = CALLED.search(answer(r)) if r['metadata']['task'] == 'section' and r['metadata']['turn'] != 'decline' else None
        return m.group(1) if m else None
    order = sorted((i for i, r in enumerate(rows) if first_call(r)),
                   key=lambda i: (rows[i]['metadata'].get('source') == 'new-section',
                                  hashlib.sha256(rows[i]['messages'][1]['content'].encode()).hexdigest()))
    seen, out_ = collections.Counter(), set()
    for i in order:
        f = first_call(rows[i])
        seen[f] += 1
        if seen[f] > limit:
            out_.add(i)
    for i in out_:
        dropped['over %d sections calling one function / train' % limit] += 1
        gone.add(ident(rows[i]))
    return [r for i, r in enumerate(rows) if i not in out_]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('export')
    ap.add_argument('out')
    ap.add_argument('--max-len', type=int, default=8192)
    ap.add_argument('--copies', type=int, default=2)
    ap.add_argument('--generated-per-app', type=int, default=2, help='train sections of tools/new-sections.js for one app at most (0: no limit)')
    ap.add_argument('--per-function', type=int, default=60, help='train sections calling one phone function at most (0: no limit)')
    ap.add_argument('--eval-from', default=os.path.join(ROOT, 'data', 'v2', 'eval', 'language.jsonl'), help='the eval the export started from')
    ap.add_argument('--model', default=MODEL, help='the model whose tokenizer counts the length')
    a = ap.parse_args()
    from transformers import AutoTokenizer
    import prepare
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.chat_template = open(os.path.join(ROOT, 'train', 'qwen3.5-chat-template.jinja'), encoding='utf-8').read()

    def tokens(r):
        """The length train/prepare.py gives the example: its prompt and answer as the chat template renders them, tools included."""
        prompt, reply = prepare.render(tok, r)
        return len(tok(prompt, add_special_tokens=False)['input_ids']) + len(tok(reply, add_special_tokens=False)['input_ids'])

    rows = {s: read(os.path.join(a.export, 'language', s + '.jsonl')) for s in SPLITS}
    dropped = collections.Counter()
    changed = collections.Counter()
    gone = set()  # (split, label, task, turn, index) of what is left out, for eval

    def ident(r):
        """An example by its whole request (chat emphasis taken out, as in what is kept): the first user message alone is shared by
        several turns of one chat."""
        m = r['metadata']
        return json.dumps([m.get('run'), m['label'], m['task'], m['turn'], (m.get('usage') or {}).get('completion_tokens'),
                           plain_chat(r)[0]['messages'][:-1]], ensure_ascii=False)

    in_train = set()  # template answers of the train that is kept, filled once train is done (SPLITS has it first)
    wrong = not_done()
    declines_ok = new_declines_accepted()
    fixes = answer_fixes()
    out = {}
    for split in SPLITS:
        copies = collections.Counter()
        kept = []
        for r in rows[split]:
            m = r['metadata']
            key = template_key(r)
            why = None
            if m['task'] == 'widget':
                why = 'widget'
            elif key and split != 'train' and key in in_train:
                why = 'template answer train has'
            elif key and split == 'train' and copies[key] >= a.copies:
                why = 'template answer copied more than %d times' % a.copies
            elif m['task'] == 'section' and m['turn'] != 'decline' and '|'.join([m.get('run') or '', m['label'], 'Add to the screen: ' + '; '.join(m.get('needs') or [])]) in wrong:
                why = 'section not doing its need (tools/behaviour.js)'
            elif m['task'] == 'section' and m['turn'] == 'decline' and m.get('source') == 'new-section' and new_section_key(m) not in declines_ok:
                why = 'generated decline not accepted (tools/refusal-check.js)'
            elif decorative(r):
                why = 'a phone call nobody asked for'
            elif m['task'] == 'catalogue-hole' and '"whenFinished' in answer(r):
                # The timer's end action, asked with a system of its own: 3 examples (b15), two of them wrong (return 0 for an alarm,
                # a check of whether notifications are on instead of one): too few and too bad to teach that system.
                why = 'whenFinished hole'
            fix = fixes.get(json.dumps([m.get('run'), m['label'], m['task'], m['turn'], m.get('needs')]))
            if why is None and fix is not None and answer(r).strip() != fix.strip():
                r = dict(r, messages=r['messages'][:-1] + [dict(r['messages'][-1], content=fix)])
                changed['answers corrected (review/answer-fixes.jsonl)'] += 1
            if why is None:
                r, taken = plain_chat(r)
                if taken:
                    changed['chat emphasis taken out (spans)'] += taken
                    changed['chat examples with emphasis'] += 1
                if tokens(r) > a.max_len:
                    why = 'over %d tokens' % a.max_len
            if why:
                dropped[why + ' / ' + split] += 1
                gone.add(ident(r))
                continue
            if key:
                copies[key] += 1
            kept.append(r)
        if split == 'train' and a.generated_per_app:
            kept = cap_generated(kept, a.generated_per_app, dropped, gone, ident)
        if split == 'train' and a.per_function:
            kept = cap_functions(kept, a.per_function, dropped, gone, ident)
        out[split] = kept
        if split == 'train':
            in_train = {k for k in map(template_key, kept) if k}
        write(os.path.join(a.out, 'language', split + '.jsonl'), kept)

    # The frozen held-out set: the export's, without what is left out above (and plain chat the same way). make-eval.py knows a
    # chat by its whole history, which the export wrote again (its phone searches), so a chat of --eval-from that the rerendered
    # eval lost is found in test by what the person and the assistant said.
    ev = []
    rerendered = read(os.path.join(a.export, 'eval', 'language.jsonl'))
    said = lambda r: json.dumps([r['metadata'].get('run'), r['metadata']['label'], r['metadata']['turn'],
                                 [m.get('content') for m in r['messages'] if m['role'] in ('user', 'assistant')]], ensure_ascii=False)
    have = {said(r) for r in rerendered if r['metadata']['task'] == 'chat'}
    test_chat = {said(r): r for r in rows['test'] if r['metadata']['task'] == 'chat'}
    for r in read(a.eval_from):
        if r['metadata']['task'] == 'chat' and said(r) not in have:
            if said(r) in test_chat:
                rerendered.append(test_chat[said(r)])
                changed['eval: chat found again in test'] += 1
            else:
                dropped['eval: chat not in test'] += 1
    for r in rerendered:
        if ident(r) in gone or r['metadata']['task'] == 'widget':
            dropped['eval: left out'] += 1
            continue
        ev.append(plain_chat(r)[0])
    write(os.path.join(a.out, 'eval', 'language.jsonl'), ev)
    phone = {k: [] for k in ('call', 'decline', 'no-call')}
    for split in ('validation', 'test'):
        for r in out[split]:
            k = phone_kind(r)
            if k:
                phone[k].append(dict(r, metadata=dict(r['metadata'], phone=k)))
    by_hash = lambda r: hashlib.sha256(r['messages'][1]['content'].encode()).hexdigest()
    phone['no-call'] = sorted(phone['no-call'], key=by_hash)[:len(phone['call'])]
    phone_ev = phone['call'] + phone['decline'] + phone['no-call']
    write(os.path.join(a.out, 'eval', 'phone.jsonl'), phone_ev)
    for f in ('splits.json', 'request-index.json'):
        shutil.copy(os.path.join(a.export, f), os.path.join(a.out, f))

    by_task = collections.defaultdict(dict)
    for split in SPLITS:
        for r in out[split]:
            k = r['metadata']['task'] + ' ' + r['metadata']['turn']
            by_task[k][split] = by_task[k].get(split, 0) + 1
    ev_task = collections.Counter(r['metadata']['task'] + ' ' + r['metadata']['turn'] for r in ev)
    source = json.load(open(os.path.join(a.export, 'stats.json'), encoding='utf-8'))
    stats = {'examples': {s: len(out[s]) for s in SPLITS}, 'byTask': by_task, 'eval': {'examples': len(ev), 'byTask': ev_task}, 'eval_phone': {k: len(v) for k, v in phone.items()},
             'phone_calling_sections': {s: sum(1 for r in out[s] if phone_kind(r) == 'call') for s in SPLITS},
             'phone_functions_train': dict(collections.Counter(m.group(1) for r in out['train'] if r['metadata']['task'] == 'section'
                                                               for m in [CALLED.search(answer(r))] if m).most_common()),
             'dropped': dict(sorted(dropped.items())), 'changed': dict(changed), 'max_len': a.max_len, 'copies': a.copies,
             'app_commit': source.get('app_commit'), 'rag_version': source.get('rag_version'), 'runs': source.get('runs')}
    with open(os.path.join(a.out, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
