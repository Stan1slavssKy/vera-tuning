import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = 'c10f853185664063b2546019de18e491db9ba3cc'
TRAIN = 'language/train.jsonl.gz'
FROZEN = (
    'language/validation.jsonl.gz', 'language/test.jsonl.gz',
    'eval/language.jsonl.gz', 'eval/phone.jsonl.gz', 'request-index.json',
)
SPLITS = 'splits.json'
PILOT = 'tools/v4-synthetic.js'
BEHAVIOR = 'eval/one-shot-behavior.js'
# The template v4 is trained with (train/run.sh): the length of a new example is measured as training will render it.
TEMPLATE = 'train/qwen2.5-chat-template.jinja'
REVIEW_FIXES = 'review/answer-fixes.jsonl'
# whenFinished rows, asked of the teacher once by HOLES_TOOL and kept where the screen proved to do the thing; the build
# re-verifies every one of them, so the committed file is data, not a cache.
HOLES = 'review/whenfinished-holes.jsonl'
HOLES_TOOL = 'tools/v4-holes.js'
# rowMatches rows, the other hole of the same task: the eight bodies the set had are close to all the hole's own
# vocabulary can say, so these are the behaviours it was missing, each proved against the screen and against the
# hole's default body.
ROWMATCHES = 'review/rowmatches-holes.jsonl'
ROWMATCHES_TOOL = 'tools/v4-rows.js'
# The same arrangement for the text of a screen's blocks: written once, verified at every build.
PARTS = 'review/parts-sections.jsonl'
PARTS_TOOL = 'tools/v4-parts.js'
CONTENT = 'review/screen-content.jsonl'
CONTENT_TOOL = 'tools/v4-content.js'
CONTENT_TASK = 'catalogue-content'
PROGRAM = '\n\nThe program so far, which the section joins (do not repeat it):\n'
REQUEST = '\n\nRequest: '
FOUND = '\n\nPhone functions found'
VIEW = re.compile(r'<view>(.*?)</view>', re.S)
CANNOT = re.compile(r'<cannot\s+need="(.*?)"\s*>(.*?)</cannot>', re.S)
PHONE = re.compile(r'(?:sdk|intent)\.call\(\s*"(?!Vera\.Ask\.)([^"]+)"')
RARE = 10
FIRST_CALL_CAP = 54
# How many rows of the whole set may carry one filter body, counting the ones data/v3 brought. The same number as
# tools/v4-rows.js's --per-body, and checked here so the file cannot be grown past it by hand.
BODY_CAP = 6
VERIFIED_CONTEXT = {
    '34f2df133d1606b1d4deeaeca4e7c50317aa6412967fa3139552a1f09c0ba612':
        'Interest saved is already computed and displayed by the base plan comparison.',
    'ac10c84f99f5846815152a55cd82dd532f6d860b723eafc450df1839e5cdff72':
        'The base settings already edit the same hourly rate, overtime threshold, and multiplier.',
    '5d4dad2dabeaf0e78f4b12ab68d4e3d8cd917564b56e6aa697ca27a42309da06':
        'Current run already displays the same c_currentRun count requested as Current streak.',
    '0fffc38fcdae4f08dd734318445bf3bd63c48863ddcfd2dce89731b49e85e088':
        'The same Still to cook construct already renders the same c_stillToCook result.',
    '32fb5162b41f4036a994b1d6e05595ba80fc42a3004dc02a3f1ad04fe7b769ac':
        'The base Split by Nights section already renders the requested Your share, with the same calculation.',
}
Data = dict


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def json_file(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')


def committed(path):
    return subprocess.check_output(['git', 'show', f'{BASE}:{path}'], cwd=ROOT)


@dataclass
class Row:
    line: int
    raw: bytes
    data: Data

    @property
    def m(self):
        return self.data['metadata']

    @property
    def answer(self):
        return self.data['messages'][-1].get('content') or ''

    @property
    def user(self):
        return self.data['messages'][1].get('content') or ''

    @property
    def program(self):
        return self.user.partition(PROGRAM)[2]

    @property
    def first_section(self):
        return self.m['task'] == 'section' and self.m['turn'] == 'first'

    @property
    def generated(self):
        return self.m.get('source') == 'new-section'

    @property
    def repaired(self):
        return self.m.get('repaired', False)

    @property
    def calls(self):
        return tuple(dict.fromkeys(PHONE.findall(self.answer)))

    @property
    def digest(self):
        return sha(self.raw)

    @property
    def task_turn(self):
        return f"{self.m['task']} {self.m['turn']}"


def read_rows(data):
    return [Row(i, line, json.loads(line)) for i, line in enumerate(gzip.decompress(data).splitlines(keepends=True), 1)]


def normalize(text):
    return ' '.join(text.split())


def flat_body(body):
    """One filter body as tools/v4-rows.js counts it: two bodies that differ only in their whitespace, or in which of
    the two equivalent tests for an empty box they use, are one body. `query.length() < 2` says something else and is
    left to stand on its own."""
    return re.sub(r'query\.length\(\) === 0|query === ""', 'EMPTY', normalize(body))


def copied_view(row):
    view = VIEW.search(row.answer)
    if view and len(view[1].strip()) >= 80 and normalize(view[1]) in normalize(row.program):
        return len(view[1].strip())
    return None


def review_key(m):
    return (m.get('run'), m['label'], m['task'], m['turn'], tuple(m.get('needs') or ()))


def duplicate_cannot(row):
    tags = list(CANNOT.finditer(row.answer))
    require(set(t[1] for t in tags) == set(row.m['declined']), f'Declined needs mismatch: train line {row.line}')
    kept = {tag[1]: tag.start() for tag in tags}
    repeated = [tag for tag in tags if kept[tag[1]] != tag.start()]
    if not repeated:
        return row.answer, 0
    answer = row.answer
    for tag in reversed(repeated):
        end = tag.end()
        if answer[end:end + 1] == '\n':
            end += 1
        answer = answer[:tag.start()] + answer[end:]
    require([t[1] for t in CANNOT.finditer(answer)] == row.m['declined'], f'Decline order mismatch: train line {row.line}')
    return answer, len(repeated)


def replace_answer(row, answer):
    messages = row.data['messages']
    data = dict(row.data, messages=messages[:-1] + [dict(messages[-1], content=answer)])
    return Row(row.line, (json.dumps(data, ensure_ascii=False) + '\n').encode(), data)


class Overlay:
    def __init__(self, rows, reviewed):
        self.rows = {r.line: r for r in rows}
        self.reviewed = reviewed
        self.actions = []

    def record(self, row, action, reason, evidence, output=None):
        self.actions.append(dict(
            baseline_line=row.line, baseline_sha256=row.digest, run=row.m.get('run'), label=row.m['label'],
            family=row.m['family'], task_turn=row.task_turn, repaired=row.repaired, action=action, reason=reason,
            evidence=evidence, **({'output_sha256': output.digest} if output is not None else {}),
        ))
        if output is None:
            del self.rows[row.line]
        else:
            self.rows[row.line] = output

    def fix_defects(self):
        matched = set()
        for row in list(self.rows.values()):
            if row.generated and row.first_section:
                require(bool(row.program), f'No program boundary: train line {row.line}')
                copied = copied_view(row)
                if copied:
                    self.record(row, 'drop', 'complete_view_in_context', {'view_characters': copied})
                    continue
                if row.digest in VERIFIED_CONTEXT:
                    matched.add(row.digest)
                    self.record(row, 'drop', 'requested_feature_already_in_context', VERIFIED_CONTEXT[row.digest])
                    continue
            if row.first_section and row.repaired and re.search(r'<cannot\b', row.answer):
                require('refusal read' not in row.m['checks'], f'Reviewed first-turn refusal: train line {row.line}')
                self.record(row, 'drop', 'unreviewed_refusal_in_repaired_first',
                            'Contains a refusal despite turn=first; no accepted refusal verdict is carried for this row.')
            elif row.m['task'] == 'section' and row.m['turn'] == 'decline':
                answer, removed = duplicate_cannot(row)
                if removed:
                    self.record(row, 'edit', 'duplicate_cannot', {'tags_removed': removed, 'kept': 'last per need'},
                                replace_answer(row, answer))
        require(matched == set(VERIFIED_CONTEXT), 'Missing manually verified contaminated rows')

    def recheck_content(self, verdicts):
        """Hold the baseline's own catalogue-content rows to the checks the new ones are written under.

        data/v3 kept those 550 rows on "json read" and "lists in shape": whether the answer parsed and whether its lists
        had the right number of columns. Two things get through that. A field longer than the template allows is cut at
        a word and the app's note still calls it "filled", so the row teaches writing past the limit and is dropped. A
        list filled right up to the template's maximum may be a list the request wanted more of -- the Beaufort scale
        asked for thirteen bands into a field that holds eight -- which is the template's limit and not a wrong answer,
        so the row is kept and marked rather than left looking complete.
        """
        for line, verdict in sorted(verdicts.items()):
            row = self.rows.get(line)
            if row is None or verdict['verdict'] == 'unreconstructed':
                continue
            if verdict['verdict'] == 'drop':
                self.record(row, 'drop', 'content_below_its_checks',
                            {'kinds': verdict['kinds'], 'reasons': verdict['reasons']})
            elif verdict['capped'] and 'capped' not in row.m:
                data = dict(row.data, metadata={**row.m, 'capped': verdict['capped']})
                self.record(row, 'edit', 'content_list_at_template_maximum',
                            {'kinds': verdict['kinds'], 'capped': verdict['capped']},
                            Row(row.line, (json.dumps(data, ensure_ascii=False) + '\n').encode(), data))

    def regularize(self):
        rows = list(self.rows.values())
        phone = phone_targets(rows)
        families = Counter(r.m['family'] for r in rows)
        topics = Counter(r.m['topic'] for r in rows if r.m.get('topic'))
        no_call = Counter(r.m['family'] for r in rows if r.first_section and not r.calls)
        first = first_targets(rows)

        def can_trim(row):
            m = row.m
            return (row.first_section and families[m['family']] > RARE and review_key(m) not in self.reviewed
                    and (not m.get('topic') or topics[m['topic']] > RARE)
                    and (all(phone[t] > RARE for t in row.calls) if row.calls else no_call[m['family']] > RARE))

        def trim(row, reason, evidence):
            require(can_trim(row), f'Regularization would trim a protected row: {row.line}')
            self.record(row, 'drop', reason, evidence)
            families[row.m['family']] -= 1
            if row.m.get('topic'):
                topics[row.m['topic']] -= 1
            phone.subtract(row.calls)
            if row.calls:
                first[row.calls[0]] -= 1
            else:
                no_call[row.m['family']] -= 1

        by_context = defaultdict(list)
        by_template = defaultdict(list)
        for row in rows:
            if not row.first_section or row.calls:
                continue
            m = row.m
            if row.generated and row.repaired:
                by_context[(m['run'], m['label'], sha(row.program.encode()))].append(row)
            elif m.get('source') == 'template':
                by_template[(m['family'], tuple(m.get('needs') or []), normalize(row.answer))].append(row)
        for groups, reason in ((by_context, 'reconstructed_no_call_on_same_program'),
                               (by_template, 'duplicate_template_in_family')):
            for group in groups.values():
                if len(group) < 2:
                    continue
                order = sorted(group, key=lambda row: (can_trim(row), row.digest, row.line))
                for row in order[1:]:
                    if can_trim(row):
                        trim(row, reason, {'kept_baseline_line': order[0].line})

        candidates = sorted((r for r in rows if r.first_section and r.repaired and r.calls),
                            key=lambda r: (not r.generated, r.digest, r.line))
        for row in candidates:
            target = row.calls[0]
            if first[target] > FIRST_CALL_CAP and can_trim(row):
                trim(row, 'common_reconstructed_first_call', {'target': target, 'cap': FIRST_CALL_CAP})


def first_targets(rows):
    return Counter(r.calls[0] for r in rows if r.first_section and r.calls)


def phone_targets(rows):
    return Counter(target for r in rows if r.m['task'] == 'section' for target in r.calls)


def summary(rows):
    return dict(
        examples=len(rows), families=len({r.m['family'] for r in rows}), task_turn=Counter(r.task_turn for r in rows),
        first_sections=sum(r.first_section for r in rows),
        reconstructed_first_sections=sum(r.first_section and r.repaired for r in rows),
        generated_sections=sum(r.generated for r in rows),
        phone_calling_first_sections=sum(r.first_section and bool(r.calls) for r in rows),
        phone_calling_sections_with_lookup=sum(r.first_section and bool(r.calls) and FOUND in r.user for r in rows),
        first_phone_targets=first_targets(rows), all_section_phone_targets=phone_targets(rows),
        synthetic_added=sum(r.m.get('source') == 'synthetic-runtime' for r in rows),
    )


def audit_content(args, env, rows):
    """What the baseline's catalogue-content rows do when the app reads them again (tools/v4-content.js --audit).

    Asks nothing and reads no key: each answer is replayed through the app's own reader, so a verdict is a fact about
    the row and is the same at every build. A row the audit cannot place -- a screen whose second block put nothing in
    the answer leaves no key to place it by -- is reported and left alone, never guessed at.
    """
    content = [r for r in rows if r.m['task'] == CONTENT_TASK]
    require(bool(content), 'Baseline carries no catalogue-content rows to audit')
    node = shutil.which('node')
    require(node is not None, 'Node.js is required to audit catalogue-content rows')
    with tempfile.TemporaryDirectory(prefix='.v4-audit-') as temp:
        path = Path(temp) / 'content.jsonl'
        path.write_bytes(b''.join(r.raw for r in content))
        report = json.loads(subprocess.check_output(
            [node, str(ROOT / CONTENT_TOOL), '--audit', str(path), '--app', str(args.harness.resolve())],
            cwd=ROOT, env=env))
    require(len(report) == len(content), 'Content audit did not cover every row')
    verdicts = {}
    for row, verdict in zip(content, report, strict=True):
        require(row.m['label'] == verdict['label'] and row.m['family'] == verdict['family'],
                f"Content audit out of step: {row.m['label']}")
        require(verdict['verdict'] in ('keep', 'drop', 'unreconstructed'), f"Unknown verdict: {row.m['label']}")
        verdicts[row.line] = verdict
    return verdicts


def validate_overlay(before, after, fixes, verdicts):
    require({r.m['family'] for r in before} == {r.m['family'] for r in after}, 'Lost a training family')
    for subset in (lambda r: not r.first_section and r.m['turn'] != 'decline' and r.m['task'] != CONTENT_TASK,
                   lambda r: r.first_section and not r.repaired and not r.generated and r.m.get('source') != 'template'):
        require([r.raw for r in before if subset(r)] == [r.raw for r in after if subset(r)], 'Unexpected row change')
    # A content row may lose its place in the set or gain `capped`, and nothing else: the answer trained on is the one
    # the baseline published.
    kept = {r.line: r for r in after if r.m['task'] == CONTENT_TASK}
    for row in (r for r in before if r.m['task'] == CONTENT_TASK):
        verdict = verdicts[row.line]
        require((row.line in kept) == (verdict['verdict'] != 'drop'), f"Content verdict not acted on: {row.m['label']}")
        if row.line not in kept:
            continue
        now = kept[row.line]
        require(now.data['messages'] == row.data['messages'], f"Changed a content answer: {row.m['label']}")
        require({k: v for k, v in now.m.items() if k != 'capped'} == {k: v for k, v in row.m.items() if k != 'capped'},
                f"Changed content metadata: {row.m['label']}")
        require(now.m.get('capped', {}) == verdict['capped'], f"Capped lists not recorded: {row.m['label']}")
    require([r.data['messages'][:-1] for r in before if r.m['turn'] == 'decline']
            == [r.data['messages'][:-1] for r in after if r.m['turn'] == 'decline'], 'Changed a decline prompt or count')
    calls_before, calls_after = phone_targets(before), phone_targets(after)
    require(all(calls_after[t] >= min(n, RARE) for t, n in calls_before.items()), 'Lost rare phone target support')
    require({review_key(r.m): r.raw for r in before if review_key(r.m) in fixes}
            == {review_key(r.m): r.raw for r in after if review_key(r.m) in fixes}, 'Changed a reviewed answer fix')
    require(all(not (r.generated and r.first_section and copied_view(r)) for r in after), 'Copied view still in train')
    require(all(not (r.first_section and re.search(r'<cannot\b', r.answer)) for r in after), 'Unlabelled refusal still in train')
    require(all(duplicate_cannot(r)[1] == 0 for r in after if r.m['turn'] == 'decline'), 'Duplicate refusal still in train')


def stats_for(new, held, baseline):
    splits = {'train': new, 'validation': held[FROZEN[0]], 'test': held[FROZEN[1]]}
    by_task = defaultdict(dict)
    for split, rows in splits.items():
        for key, count in Counter(r.task_turn for r in rows).items():
            by_task[key][split] = count
    phone_by_split = {split: summary(rows)['phone_calling_sections_with_lookup'] for split, rows in splits.items()}
    return dict(
        examples={split: len(rows) for split, rows in splits.items()}, byTask=by_task,
        eval=baseline['eval'], eval_phone=baseline['eval_phone'],
        phone_calling_sections=phone_by_split, phone_functions_train=first_targets(new),
        max_len=baseline['max_len'], app_commit=baseline['app_commit'], rag_version=baseline['rag_version'],
        runs=baseline['runs'],
    )


def train_bucket(family):
    return int(sha(family.encode())[:8], 16) % 1000


def token_lengths(args, env, rows):
    """(prompt, answer) tokens of each row, rendered as train/prepare.py renders it, with v4's own tokenizer."""
    code = '''
import json, sys
from pathlib import Path
from transformers import AutoTokenizer
sys.path.insert(0, str(Path.cwd() / 'train'))
from prepare import render
model, template = sys.argv[1:]
tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
tok.chat_template = Path(template).read_text(encoding='utf-8')
assert tok.eos_token == '<|im_end|>'
print(json.dumps([[len(tok(s, add_special_tokens=False)['input_ids']) for s in render(tok, row)] for row in json.load(sys.stdin)]))
'''
    return json.loads(subprocess.check_output(
        [str(args.tokenizer_python.absolute()), '-B', '-c', code, str(args.model.resolve()), TEMPLATE],
        input=json.dumps(rows).encode(), cwd=ROOT, env=env))


def add_pilot(args, env, index, overlay, original, held, assignment, baseline):
    node = shutil.which('node')
    require(node is not None, 'Node.js is required to verify synthetic sections')
    payload = json.loads(subprocess.check_output([node, str(ROOT / PILOT), str(args.harness.resolve())],
                                                input=index, cwd=ROOT, env=env))
    require(0 < len(payload) <= 8, 'Expected a modest synthetic pilot')
    seen_rows = [*original, *(r for rows in held.values() for r in rows)]

    def norm(text):
        return normalize(text).casefold()

    prompts = {norm(r.user.splitlines()[0]) for r in seen_rows if r.user}
    needs = {norm(n) for r in seen_rows for n in r.m.get('needs') or []}
    answers = {normalize(r.answer) for r in seen_rows}
    programs = {normalize(r.program) for r in seen_rows if r.program}
    labels = {r.m['label'] for r in seen_rows}
    signatures = {r.data['messages'][0]['content'] for r in original if r.first_section}
    additions = {}
    result = []
    records = []
    for i, item in enumerate(payload, len(original) + 1):
        data = item['row']
        row = Row(i, (json.dumps(data, ensure_ascii=False) + '\n').encode(), data)
        family = row.m['family']
        bucket = train_bucket(family)
        require(re.fullmatch(r'[a-z]+(?:-[a-z]+)+', family) and family not in assignment and family not in additions
                and bucket < 800, f'Not a new train family: {family}')
        require(row.m['label'] not in labels and row.m['split'] == 'train' and row.m['role'] == 'language' and row.first_section
                and row.m['source'] == 'synthetic-runtime' and not row.repaired, f'Unexpected pilot row: {family}')
        require(row.data['messages'][0]['content'] in signatures and row.m['rag_version'] == baseline['rag_version']
                and row.m['app_commit'] == baseline['app_commit'] and not row.m['signatures_missed'], f'Prompt contract mismatch: {family}')
        require(row.program and sha(row.program.encode()) == item['verification']['base_sha256'] and not copied_view(row)
                and not row.calls and '<cannot' not in row.answer, f'Unverified section behavior: {family}')
        prompt = norm(row.user.splitlines()[0])
        row_needs = {norm(n) for n in row.m['needs']}
        require(prompt not in prompts and not row_needs.intersection(needs) and normalize(row.answer) not in answers
                and normalize(row.program) not in programs, f'Duplicate synthetic content: {family}')
        prompts.add(prompt)
        needs.update(row_needs)
        answers.add(normalize(row.answer))
        programs.add(normalize(row.program))
        additions[family] = 'train'
        result.append(row)
        records.append(dict(item['verification'], row_sha256=row.digest, output_line=len(overlay) + len(result), split_bucket=bucket))
    lengths = token_lengths(args, env, [r.data for r in result])
    for record, (prompt_tokens, answer_tokens) in zip(records, lengths, strict=True):
        require(prompt_tokens + answer_tokens <= baseline['max_len'], 'Synthetic example exceeds Qwen length limit')
        record.update(prompt_tokens=prompt_tokens, answer_tokens=answer_tokens)
    return result, records, additions


def add_holes(args, env, seen_rows, assignment, taken, baseline, first_line):
    """whenFinished rows: the hole data/v3 dropped for want of good examples (tools/v3-language.py's reason).

    The rows are committed, not generated here -- tools/v4-holes.js asked the teacher once and kept what passed. What
    happens at every build is the verification: the app composes the same countdown again, the fixture drives it to
    zero, and the call has to appear there and to vanish when the body is replaced by the hole's own default. A row
    whose screen no longer behaves, or whose request is not the one the app builds, stops the build.
    """
    text = (ROOT / HOLES).read_text(encoding='utf-8')
    items = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not items:
        return [], [], {}
    node = shutil.which('node')
    require(node is not None, 'Node.js is required to verify whenFinished holes')
    report = json.loads(subprocess.check_output(
        [node, str(ROOT / HOLES_TOOL), '--verify', str(ROOT / HOLES), '--app', str(args.harness.resolve())],
        cwd=ROOT, env=env))
    require(len(report) == len(items), 'Hole verification did not cover every row')

    # A hole's request opens with the system's own preamble and ends with the person's prompt, so what is compared is
    # that tail and the need, not the first line.
    prompts = {normalize(r.user.rpartition(REQUEST)[2] or r.user.splitlines()[0]).casefold() for r in seen_rows if r.user}
    labels = {r.m['label'] for r in seen_rows}
    systems = set()
    additions = {}
    result = []
    records = []
    for i, (item, proof) in enumerate(zip(items, report, strict=True), first_line):
        # The file keeps the row and, beside it, what was proved about it; only the row is trained on.
        require(set(item) == {'messages', 'metadata', 'verification'}, f'Unexpected keys in hole row {i}')
        data = {'messages': item['messages'], 'metadata': item['metadata']}
        row = Row(i, (json.dumps(data, ensure_ascii=False) + '\n').encode(), data)
        family = row.m['family']
        bucket = train_bucket(family)
        require(family == proof['family'], f'Hole verification out of step: {family}')
        require(re.fullmatch(r'[a-z]+(?:-[a-z]+)+', family) and family not in assignment and family not in taken
                and family not in additions and bucket < 800, f'Not a new train family: {family}')
        require(row.m['label'] not in labels and row.m['split'] == 'train' and row.m['role'] == 'language'
                and row.task_turn == 'catalogue-hole first' and row.m['source'] == 'whenFinished-teacher',
                f'Unexpected hole row: {family}')
        require(all(proof[k] for k in ('fires', 'base_sha256_matches', 'control_fails', 'system_matches',
                                       'targets_shown', 'asks_this_prompt')), f'Unverified hole behavior: {family}')
        filled = json.loads(row.answer).get('holes')
        require(isinstance(filled, dict) and list(filled) == ['whenFinished1'] and filled['whenFinished1'].strip(),
                f'Not one whenFinished body: {family}')
        # The answer is JSON, so the body's own quotes are escaped: the calls are read from the decoded body.
        require(set(PHONE.findall(filled['whenFinished1'])) == set(proof['targets']) and proof['targets'],
                f'Body calls targets the verification did not see: {family}')
        prompt = normalize(row.user.rpartition(REQUEST)[2]).casefold()
        # What has to be new is the request the model is shown. The answer is not: two apps may need the same function,
        # and which function a request needs is the whole of what the hole teaches. Nor is the need, which says what Jev
        # was asked about this screen -- the rows are spread deliberately over the endings a countdown can have, so many
        # of them share one, and 148 rows carry 74 needs between them.
        require(prompt and prompt not in prompts, f'Duplicate hole request: {family}')
        prompts.add(prompt)
        labels.add(row.m['label'])
        systems.add(row.data['messages'][0]['content'])
        additions[family] = 'train'
        result.append(row)
        records.append(dict(family=family, targets=proof['targets'], repairs=proof['repairs'], jev=proof['jev'],
                            base_sha256=proof['base_sha256'], row_sha256=row.digest, split_bucket=bucket))
    require(len(systems) == 1, f'{len(systems)} system prompts among the hole rows')
    lengths = token_lengths(args, env, [r.data for r in result])
    for record, (prompt_tokens, answer_tokens) in zip(records, lengths, strict=True):
        require(prompt_tokens + answer_tokens <= baseline['max_len'], 'Hole example exceeds Qwen length limit')
        record.update(prompt_tokens=prompt_tokens, answer_tokens=answer_tokens)
    return result, records, additions


def add_rowmatches(args, env, seen_rows, assignment, taken, baseline, first_line):
    """rowMatches rows: the behaviours the set's eight bodies did not have.

    This hole was not untaught, like whenFinished; it was narrow. Its prompt allows only the operators, length(),
    contains and toLowerCase, so the answer space is small, and 43 rows spent it on eight bodies saying three things.
    What is added is a behaviour at a time -- which of the row's two texts is searched, whether case is ignored, how
    much must be typed before anything is hidden, and the aliases a request names -- with a cap on how many rows may
    carry one body, counting the ones the set already had.

    The verification runs at every build and asks nothing: the screen is composed again, the person's text is typed
    into the real filter box, and the names that should survive it are read off the screen. The same screen with the
    hole's own default body must fail at least one of those, or the row teaches what the host does anyway.
    """
    text = (ROOT / ROWMATCHES).read_text(encoding='utf-8')
    items = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not items:
        return [], [], {}
    node = shutil.which('node')
    require(node is not None, 'Node.js is required to verify rowMatches holes')
    report = json.loads(subprocess.check_output(
        [node, str(ROOT / ROWMATCHES_TOOL), '--verify', str(ROOT / ROWMATCHES), '--app', str(args.harness.resolve())],
        cwd=ROOT, env=env))
    require(len(report) == len(items), 'rowMatches verification did not cover every row')

    prompts = {normalize(r.user.rpartition(REQUEST)[2] or r.user.splitlines()[0]).casefold() for r in seen_rows if r.user}
    labels = {r.m['label'] for r in seen_rows}
    bodies = Counter()
    for row in seen_rows:
        if row.m['task'] != 'catalogue-hole':
            continue
        try:
            filled = json.loads(row.answer).get('holes') or {}
        except json.JSONDecodeError:
            continue
        for key, body in filled.items():
            if key.startswith('rowMatches'):
                bodies[flat_body(body)] += 1
    additions = {}
    result = []
    records = []
    for i, (item, proof) in enumerate(zip(items, report, strict=True), first_line):
        require(set(item) == {'messages', 'metadata', 'verification'}, f'Unexpected keys in rowMatches row {i}')
        data = {'messages': item['messages'], 'metadata': item['metadata']}
        row = Row(i, (json.dumps(data, ensure_ascii=False) + '\n').encode(), data)
        family = row.m['family']
        bucket = train_bucket(family)
        require(family == proof['family'], f'rowMatches verification out of step: {family}')
        require(re.fullmatch(r'[a-z]+(?:-[a-z]+)+', family) and family not in assignment and family not in taken
                and family not in additions and bucket < 800, f'Not a new train family: {family}')
        require(row.m['label'] not in labels and row.m['split'] == 'train' and row.m['role'] == 'language'
                and row.task_turn == 'catalogue-hole first' and row.m['source'] == 'rowMatches-teacher',
                f'Unexpected rowMatches row: {family}')
        require(all(proof[k] for k in ('filters', 'base_sha256_matches', 'control_fails', 'system_matches',
                                       'user_matches', 'every_length')), f'Unverified rowMatches behavior: {family}')
        filled = json.loads(row.answer).get('holes')
        require(isinstance(filled, dict) and list(filled) == ['rowMatches2'] and filled['rowMatches2'].strip(),
                f'Not one rowMatches body: {family}')
        # This hole never acts on the phone: its prompt offers no sdk.call and its answer is a yes or no about one row.
        require(not PHONE.search(filled['rowMatches2']) and not row.calls, f'A filter that calls the phone: {family}')
        body = flat_body(filled['rowMatches2'])
        bodies[body] += 1
        require(bodies[body] <= BODY_CAP, f'More than {BODY_CAP} rows on one filter body: {family}')
        prompt = normalize(row.user.rpartition(REQUEST)[2]).casefold()
        require(prompt and prompt not in prompts, f'Duplicate rowMatches request: {family}')
        prompts.add(prompt)
        labels.add(row.m['label'])
        additions[family] = 'train'
        result.append(row)
        records.append(dict(family=family, rule=item['verification']['rule'], cases=proof['cases'],
                            beats=item['verification']['beats'], body_sha256=sha(body.encode()),
                            base_sha256=proof['base_sha256'], row_sha256=row.digest, split_bucket=bucket))
    lengths = token_lengths(args, env, [r.data for r in result])
    for record, (prompt_tokens, answer_tokens) in zip(records, lengths, strict=True):
        require(prompt_tokens + answer_tokens <= baseline['max_len'], 'rowMatches example exceeds Qwen length limit')
        record.update(prompt_tokens=prompt_tokens, answer_tokens=answer_tokens)
    return result, records, additions


def add_parts(args, env, seen_rows, assignment, taken, baseline, first_line):
    """section rows that reach for the parts of the language the set had barely shown.

    The coverage report points twice at the same hole. A dozen of the app's 66 components are written by fewer than 20
    train rows -- Skeleton by 2, Camera by 3, Scroll by 4 -- and std/gfx, the whole of what a ui.Surface draws, is
    written by 14 rows with 12 of its 24 functions in none. gfx is the worse half because of what the model is shown:
    a section that draws is asked for with the signature of ui.Surface and no gfx at all (the request index holds no
    gfx name), so the model must produce gfx.roundRect from its weights, on fourteen rows' worth of evidence.

    These are written as the phone writes a section -- the app's own writeSection, its own prompt, the on-device form
    -- and kept only when the finished screen does what was asked. The verification runs at every build and asks
    nothing: the base is composed again from its block, the section is joined to it both ways, the teacher's fixtures
    are driven over the result, and each must fail on the base alone. For a section that draws there is one more, and
    it is the one that matters: the behaviour scorer skips a surface's contents when it reads the screen, so the
    picture is played for 120 frames by the phone's own painter instead, and a drawing that paints nothing, traps, or
    never changes under a frame handler is refused.

    Unlike the pilot's rows these may call a signature they were not shown, and the metadata says which. The index
    picks twenty signatures by the request and for a screen that draws it rarely picks ui.Surface; the capture's own
    rows carry the same field, so requiring it empty would hold these to a bar no real row meets.
    """
    text = (ROOT / PARTS).read_text(encoding='utf-8')
    items = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not items:
        return [], [], {}
    node = shutil.which('node')
    require(node is not None, 'Node.js is required to verify part sections')
    report = json.loads(subprocess.check_output(
        [node, str(ROOT / PARTS_TOOL), '--verify', str(ROOT / PARTS), '--app', str(args.harness.resolve())],
        cwd=ROOT, env=env))
    require(len(report) == len(items), 'Part verification did not cover every row')

    prompts = {normalize(r.user.splitlines()[0]).casefold() for r in seen_rows if r.user}
    answers = {normalize(r.answer) for r in seen_rows}
    labels = {r.m['label'] for r in seen_rows}
    signatures = {r.data['messages'][0]['content'] for r in seen_rows if r.first_section}
    additions = {}
    result = []
    records = []
    for i, (item, proof) in enumerate(zip(items, report, strict=True), first_line):
        require(set(item) == {'messages', 'metadata', 'verification'}, f'Unexpected keys in part row {i}')
        data = {'messages': item['messages'], 'metadata': item['metadata']}
        row = Row(i, (json.dumps(data, ensure_ascii=False) + '\n').encode(), data)
        family = row.m['family']
        bucket = train_bucket(family)
        require(family == proof['family'], f'Part verification out of step: {family}')
        require(re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)+', family) and family not in assignment and family not in taken
                and family not in additions and bucket < 800, f'Not a new train family: {family}')
        require(row.m['label'] not in labels and row.m['split'] == 'train' and row.m['role'] == 'language'
                and row.first_section and row.m['source'] == 'parts-teacher' and not row.repaired,
                f'Unexpected part row: {family}')
        require(row.data['messages'][0]['content'] in signatures and row.m['rag_version'] == baseline['rag_version']
                and row.m['app_commit'] == baseline['app_commit'], f'Prompt contract mismatch: {family}')
        require(all(proof[k] for k in ('base_runs', 'base_sha256_matches', 'joined_matches', 'composed_matches',
                                       'does_it', 'base_fails', 'prompt_joins', 'system_matches')),
                f'Unverified section behavior: {family}')
        # None means the section draws nothing, which is allowed; False means it draws and the picture is no good.
        require(proof['draws'] is not False, f'A drawing that does not paint: {family}')
        require(row.program and not copied_view(row) and '<cannot' not in row.answer, f'Not a written section: {family}')
        prompt = normalize(row.user.splitlines()[0]).casefold()
        require(prompt and prompt not in prompts, f'Duplicate part request: {family}')
        require(normalize(row.answer) not in answers, f'Duplicate part answer: {family}')
        prompts.add(prompt)
        answers.add(normalize(row.answer))
        labels.add(row.m['label'])
        additions[family] = 'train'
        result.append(row)
        records.append(dict(family=family, want=item['verification']['want'], gfx=proof['gfx'], ui=proof['ui'],
                            draws=bool(proof['draws']), fixtures=len(item['verification']['fixtures']),
                            base_sha256=item['verification']['base_sha256'], row_sha256=row.digest,
                            split_bucket=bucket))
    lengths = token_lengths(args, env, [r.data for r in result])
    for record, (prompt_tokens, answer_tokens) in zip(records, lengths, strict=True):
        require(prompt_tokens + answer_tokens <= baseline['max_len'], 'Part example exceeds Qwen length limit')
        record.update(prompt_tokens=prompt_tokens, answer_tokens=answer_tokens)
    return result, records, additions


def add_content(args, env, seen_rows, assignment, taken, baseline, first_line):
    """catalogue-content rows: the display text of a screen's blocks, where the set had almost none of its blocks.

    Of the 85 text fields the app asks a model for, 23 were never filled by any row and 95% of the rows asked for one
    block although the app fills a whole screen in one call. These rows are aimed there (tools/v4-content.js). As with
    the holes, the rows are committed and the verification runs at every build: the app's own reader turns each answer
    into values again, the screen is composed from them, and a row is refused if a list fell back to the template's own
    rows, if a field was cut to fit, or if the screen does not carry the title that was written.
    """
    text = (ROOT / CONTENT).read_text(encoding='utf-8')
    items = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not items:
        return [], [], {}
    node = shutil.which('node')
    require(node is not None, 'Node.js is required to verify catalogue-content rows')
    report = json.loads(subprocess.check_output(
        [node, str(ROOT / CONTENT_TOOL), '--verify', str(ROOT / CONTENT), '--app', str(args.harness.resolve())],
        cwd=ROOT, env=env))
    require(len(report) == len(items), 'Content verification did not cover every row')

    prompts = {normalize(r.user).casefold() for r in seen_rows if r.user}
    labels = {r.m['label'] for r in seen_rows}
    additions = {}
    result = []
    records = []
    for i, (item, proof) in enumerate(zip(items, report, strict=True), first_line):
        require(set(item) == {'messages', 'metadata', 'verification'}, f'Unexpected keys in content row {i}')
        data = {'messages': item['messages'], 'metadata': item['metadata']}
        row = Row(i, (json.dumps(data, ensure_ascii=False) + '\n').encode(), data)
        family = row.m['family']
        bucket = train_bucket(family)
        require(family == proof['family'], f'Content verification out of step: {family}')
        require(re.fullmatch(r'[a-z]+(?:-[a-z]+)+', family) and family not in assignment and family not in taken
                and family not in additions and bucket < 800, f'Not a new train family: {family}')
        require(row.m['label'] not in labels and row.m['split'] == 'train' and row.m['role'] == 'language'
                and row.task_turn == 'catalogue-content first' and row.m['source'] == 'content-teacher',
                f'Unexpected content row: {family}')
        require(all(proof[k] for k in ('on_screen', 'base_sha256_matches', 'note_matches', 'read', 'not_cut',
                                       'capped_matches')), f'Unverified content row: {family}')
        require(not proof['fell_back'], f'A list fell back to the template rows: {family}')
        filled = json.loads(row.answer)
        require(isinstance(filled, dict) and 'title' in filled, f'Not a screen\'s text: {family}')
        prompt = normalize(row.user).casefold()
        require(prompt not in prompts, f'Duplicate content request: {family}')
        prompts.add(prompt)
        labels.add(row.m['label'])
        additions[family] = 'train'
        result.append(row)
        records.append(dict(family=family, kinds=item['verification']['kinds'], note=item['verification']['note'],
                            capped=item['verification']['capped'], row_sha256=row.digest, split_bucket=bucket))
    lengths = token_lengths(args, env, [r.data for r in result])
    for record, (prompt_tokens, answer_tokens) in zip(records, lengths, strict=True):
        require(prompt_tokens + answer_tokens <= baseline['max_len'], 'Content example exceeds Qwen length limit')
        record.update(prompt_tokens=prompt_tokens, answer_tokens=answer_tokens)
    return result, records, additions


def build(stage, args):
    paths = (TRAIN, *FROZEN, SPLITS, 'stats.json')
    inputs = {path: committed(f'data/v3/{path}') for path in paths}
    fixes = committed(REVIEW_FIXES)
    reviewed = {review_key(m) for m in map(json.loads, fixes.splitlines()) if m.get('role') == 'language' and m.get('needs')}
    baseline = json.loads(inputs['stats.json'])
    original = read_rows(inputs[TRAIN])
    held = {path: read_rows(inputs[path]) for path in FROZEN if path.endswith('.gz')}
    require(len(original) == baseline['examples']['train'], 'Baseline train count mismatch')
    for path, rows in held.items():
        split = Path(path).name.split('.')[0]
        expected = (baseline['examples'][split] if path.startswith('language/') else
                    baseline['eval']['examples'] if split == 'language' else sum(baseline['eval_phone'].values()))
        require(len(rows) == expected, f'Baseline count mismatch: {path}')
    require(all(r.m['task'] != 'widget' for rows in [original, *held.values()] for r in rows), 'Unexpected widget task')
    assignment = json.loads(inputs[SPLITS])
    require(all(assignment[r.m['family']] == r.m['split'] == 'train' for r in original), 'Invalid train ownership')
    phone_pool = {canonical(r.data) for path in FROZEN[:2] for r in held[path]}
    require(all(canonical(dict(r.data, metadata={k: v for k, v in r.m.items() if k != 'phone'})) in phone_pool
                for r in held['eval/phone.jsonl.gz']), 'Phone eval row not in frozen validation or test')

    env = dict(PATH=os.defpath, TZ='UTC', LC_ALL='C.UTF-8', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               VERA_TYPESCRIPT_PATH=str(args.typescript.resolve()))
    verdicts = audit_content(args, env, original)
    overlay = Overlay(original, reviewed)
    overlay.fix_defects()
    overlay.recheck_content(verdicts)
    overlay.regularize()
    filtered = list(overlay.rows.values())
    validate_overlay(original, filtered, reviewed, verdicts)
    pilot, verification, additions = add_pilot(args, env, inputs['request-index.json'], filtered, original, held,
                                                assignment, baseline)
    seen_rows = [*original, *(r for rows in held.values() for r in rows), *pilot]
    holes, hole_records, hole_additions = add_holes(args, env, seen_rows, assignment, additions, baseline,
                                                    len(filtered) + len(pilot) + 1)
    additions = {**additions, **hole_additions}
    matches, match_records, match_additions = add_rowmatches(
        args, env, [*seen_rows, *holes], assignment, additions, baseline, len(filtered) + len(pilot) + len(holes) + 1)
    additions = {**additions, **match_additions}
    parts, part_records, part_additions = add_parts(
        args, env, [*seen_rows, *holes, *matches], assignment, additions, baseline,
        len(filtered) + len(pilot) + len(holes) + len(matches) + 1)
    additions = {**additions, **part_additions}
    content, content_records, content_additions = add_content(
        args, env, [*seen_rows, *holes, *matches, *parts], assignment, additions, baseline,
        len(filtered) + len(pilot) + len(holes) + len(matches) + len(parts) + 1)
    additions = {**additions, **content_additions}
    final = filtered + pilot + holes + matches + parts + content
    for path in FROZEN:
        dst = stage / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(inputs[path])
    with (stage / TRAIN).open('wb') as out, gzip.GzipFile(filename='', mode='wb', fileobj=out, mtime=0) as archive:
        for row in final:
            archive.write(row.raw)
    json_file(stage / SPLITS, {**assignment, **additions})
    written_splits = json.loads((stage / SPLITS).read_bytes())
    require({k: v for k, v in written_splits.items() if k not in additions} == assignment, 'Baseline split changed')
    for path in FROZEN:
        require((stage / path).read_bytes() == inputs[path], f'Frozen artifact differs: {path}')
    require([r.raw for r in read_rows((stage / TRAIN).read_bytes())] == [r.raw for r in final], 'Train gzip round trip differs')
    before, after = summary(original), summary(final)
    actions = sorted(overlay.actions, key=lambda x: x['baseline_line'])
    require(len(original) + len(pilot) + len(holes) + len(matches) + len(parts) + len(content) - len(final)
            == sum(x['action'] == 'drop' for x in actions), 'Drop accounting mismatch')
    stats = stats_for(final, held, baseline)
    stats['dropped'] = Counter(x['reason'] for x in actions if x['action'] == 'drop')
    stats['changed'] = Counter(x['reason'] for x in actions if x['action'] == 'edit')
    stats['synthetic'] = dict(examples=len(pilot), families=len(additions),
                              positive_fixtures=sum(len(r['fixtures']) for r in verification),
                              disabled_control_checks=sum(len(r['disabled']) for r in verification),
                              teacher_approval=False)
    stats['holes'] = dict(examples=len(holes), families=len(hole_additions),
                          targets=len({t for r in hole_records for t in r['targets']}),
                          repaired=sum(1 for r in hole_records if r['repairs']),
                          jev_read=sum(1 for r in hole_records if r['jev']), teacher_approval=True)
    stats['rowmatches'] = dict(examples=len(matches), families=len(match_additions),
                               bodies=len({r['body_sha256'] for r in match_records}),
                               cases=sum(r['cases'] for r in match_records),
                               rules=len({r['rule'] for r in match_records}), teacher_approval=False)
    stats['parts'] = dict(examples=len(parts), families=len(part_additions),
                          drawings=sum(1 for r in part_records if r['draws']),
                          gfx_functions=sorted({f for r in part_records for f in r['gfx']}),
                          components=sorted({c for r in part_records for c in r['ui']}),
                          fixtures=sum(r['fixtures'] for r in part_records), teacher_approval=False)
    stats['content'] = dict(examples=len(content), families=len(content_additions),
                            blocks=len({k for r in content_records for k in r['kinds']}),
                            screens_of_one=sum(1 for r in content_records if len(r['kinds']) == 1),
                            capped_lists=sum(len(r['capped']) for r in content_records), teacher_approval=True,
                            baseline_audited=len(verdicts),
                            baseline_dropped=sum(v['verdict'] == 'drop' for v in verdicts.values()),
                            baseline_capped=sum(bool(v['capped']) for v in verdicts.values()),
                            baseline_unreconstructed=sum(v['verdict'] == 'unreconstructed' for v in verdicts.values()))
    json_file(stage / 'stats.json', stats)
    subprocess.run([sys.executable, '-B', str(ROOT / 'tools/check-data.py'), str(stage)], check=True, cwd=ROOT, env=env)
    json_file(stage / 'manifest.json', dict(
        schema=2, builder='tools/v4-language.py', builder_sha256=sha(Path(__file__).read_bytes()), baseline_commit=BASE,
        input_sha256={**{f'data/v3/{p}': sha(data) for p, data in inputs.items()}, REVIEW_FIXES: sha(fixes),
                      **{p: sha((ROOT / p).read_bytes())
                         for p in (PILOT, BEHAVIOR, TEMPLATE, HOLES, HOLES_TOOL, ROWMATCHES, ROWMATCHES_TOOL,
                                   CONTENT, CONTENT_TOOL, PARTS, PARTS_TOOL,
                                   'tools/teacher.js', 'tools/with-section.js', 'train/prepare.py')}},
        output_sha256={p: sha((stage / p).read_bytes()) for p in paths}, frozen=list(FROZEN),
        policy=dict(rare_support_floor=RARE, first_call_cap=FIRST_CALL_CAP, split_additions=additions,
                    context='No credible clean preimage for confirmed contaminated rows; exclude, do not rewrite prompts.',
                    refusal='Keep the last existing tag per need; no new verdict.'),
        synthetic=dict(authoring='new hand-written bases, requests and answers; no teacher approval',
                       verification='VERA first-attempt writer and phone renderer, app composition and exact prompt join; '
                       'all positive fixtures must fail on the empty contribution',
                       skipped='No SDK or partial-decline synthesis without a verified phone lookup context.',
                       limitation='Offline behavior coverage only; model first-shot impact not measured.',
                       tokenizer_sha256={p: sha((args.model / p).read_bytes()) for p in ('tokenizer.json', 'tokenizer_config.json')},
                       rows=verification),
        holes=dict(authoring='the teacher asked once through the app\'s own writer (tools/v4-holes.js); requests and '
                   'countdowns proposed, phone functions found by the app\'s search',
                   verification='composed again at every build and driven to zero by the behaviour fixture: the call '
                   'must appear there, and must vanish when the body is the hole\'s own default',
                   judged='Jev read whether the screen does the need, with the app\'s question and threshold',
                   limitation='One hole kind of a fragment that is rare on real screens; no model first-shot impact measured.',
                   rows=hole_records),
        rowmatches=dict(authoring='the teacher asked once through the app\'s own writer (tools/v4-rows.js), along an '
                        'axis of what the person wants the filter to do, with the screen\'s own items and the things '
                        'they would type given with it',
                        verification='composed again at every build: the text is typed into the real filter box and the '
                        'names that should survive it read off the screen; the same screen with the hole\'s own '
                        'default body must fail at least one of those, and a body that fires at one typed length and '
                        'nowhere else is refused',
                        limitation='The hole\'s vocabulary is the operators, length(), contains and toLowerCase, so '
                        'its answers are few: the eight bodies the set had were most of what can be said, and what is '
                        'added here is the rest of it, not more of the same. No model first-shot impact measured.',
                        rows=match_records),
        parts=dict(authoring='the teacher asked once through the app\'s own writeSection (tools/v4-parts.js), for the '
                   'parts of the language the coverage report shows the set had barely written: std/gfx, of which 12 '
                   'of 24 functions were in no row, and the components under 20 train rows. The request is what a '
                   'person wants in their own words and never names a component or a function: finding the part is '
                   'the model\'s job, and a request that did it for the model would teach nothing',
                   verification='composed and joined again at every build, both ways the app joins a section, and '
                   'driven by the teacher\'s fixtures, each of which must fail on the program without the section',
                   drawings='a section with a ui.Surface is played for 120 frames by the phone\'s own painter, '
                   'because the behaviour scorer skips a surface when it reads the screen: a picture that paints '
                   'nothing, traps, or never changes under a frame handler is refused',
                   limitation='The program the section joins is one of the catalogue\'s blocks rather than a real '
                   'screen, so these add to the generated share the PROVENANCE table reports. A request aimed at a '
                   'drawing that was answered with components instead is kept and recorded, not refused. 3D (ui.World) '
                   'and the home-screen card are left out of the set by decision, not reached for here. No model '
                   'first-shot impact measured.',
                   rows=part_records),
        content=dict(authoring='the teacher asked once through the app\'s own content call (tools/v4-content.js), for '
                     'the blocks the set had no rows for and for screens of more than one block',
                     verification='read again by the app at every build, composed, and refused if a list fell back to '
                     'the template\'s rows, a field was cut to fit, or the screen does not carry the written title',
                     recorded='a list filled to the template\'s maximum is marked (capped), not taken for complete',
                     baseline='the 550 rows data/v3 kept on "json read" and "lists in shape" are read again at every '
                     'build under the same checks (--audit): a row the app would cut to fit is dropped, a list at the '
                     'template\'s maximum is marked, and a row whose blocks cannot be proved from its own answer is '
                     'reported and left as it stands',
                     limitation='Nothing checks that the text answers the request. Jev judges an action well and a '
                     'screen\'s words badly, and near its middle it does not answer the same screen twice the same '
                     'way, so it was taken out rather than kept as a check that is not one.',
                     rows=content_records),
        train_before=before, train_after=after, train_actions=actions,
    ))


def compare(expected, actual):
    paths = {p.relative_to(expected) for p in expected.rglob('*') if p.is_file()}
    seen = {p.relative_to(actual) for p in actual.rglob('*') if p.is_file()}
    require(paths == seen, f'V4 output files differ: missing={sorted(paths - seen)}, extra={sorted(seen - paths)}')
    for path in sorted(paths):
        require((expected / path).read_bytes() == (actual / path).read_bytes(), f'V4 output differs: {path}')


def main():
    parser = argparse.ArgumentParser(description='Build the deterministic train-only v4 overlay from committed v3.')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true', help='rebuild and compare without publishing')
    action.add_argument('--replace', action='store_true', help='replace an existing build after validation')
    parser.add_argument('--harness', type=Path, default=ROOT.parent / 'vera-v3-data/tools/vera-harness')
    parser.add_argument('--typescript', type=Path, default=Path('/usr/share/nodejs/typescript'))
    parser.add_argument('--model', type=Path, default=ROOT.parent / 'deal-llm-grammar-benchmark/.deps/hf-qwen2.5-coder-1.5b')
    parser.add_argument('--tokenizer-python', type=Path, default=ROOT.parent / 'vera-tuning/.venv/bin/python')
    args = parser.parse_args()
    out = ROOT / 'data/v4'
    if args.check and not out.is_dir():
        parser.error('data/v4 is not materialized')
    for key in ('harness', 'typescript', 'model', 'tokenizer_python'):
        if not getattr(args, key).exists():
            parser.error(f'provide an existing --{key.replace("_", "-")}')
    with tempfile.TemporaryDirectory(prefix='.v4-build-', dir=out.parent) as temp:
        stage = Path(temp) / 'v4'
        stage.mkdir()
        build(stage, args)
        if args.check or (out.exists() and not args.replace):
            compare(stage, out)
            print('data/v4: byte-identical rebuild')
        else:
            previous = Path(temp) / 'previous'
            if out.exists():
                out.rename(previous)
            try:
                stage.rename(out)
            except OSError:
                if previous.exists():
                    previous.rename(out)
                raise
            print('data/v4: checked and published')


if __name__ == '__main__':
    main()
