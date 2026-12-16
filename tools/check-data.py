#!/usr/bin/env python3
"""Checks an exported dataset (tools/export.js) before it is trained on; exits 1 when a check that must hold fails.

    python3 tools/check-data.py data/v1        # flat: train/validation/test.jsonl
    python3 tools/check-data.py data/v2        # language/, refine/, repair/ with splits.json, and eval/ when it is there
    python3 tools/check-data.py data/v3        # language/ alone, the same way

Must hold for the roles of v2 on: an example is in one role, the one its metadata names; a repair quotes a failure and
nothing else does; every family is on the side splits.json gives it, in all roles; eval/ holds only test examples.
Must hold: every row is system/user/assistant with text (a chat row: its history, system first, the answer last); no request on two sides of the split; one system prompt per task and turn; every
SEARCH part of an answer is found exactly once in what it edits; no phone target in an answer's new code that its request does not name. Printed: examples by task, turn
and split, and their length in tokens (chars / 3.23, the teacher's ratio on v1's answers).
"""
import collections
import gzip
import json
import os
import re
import sys

EDIT = re.compile(r'<<<<<<< SEARCH\n([\s\S]*?)\n?=======\n([\s\S]*?)\n?>>>>>>> REPLACE')
TARGET = re.compile(r'sdk\.call\(\s*"([^"]+)"')
CHARS_PER_TOKEN = 3.23
SPLITS = ('train', 'validation', 'test')
ROLES = ('language', 'refine', 'repair')
BLOCK_TASKS = ('program-edit', 'program-rewrite', 'program-repair', 'section', 'section-edit', 'whole-screen')
# The signatures a request carries (LocalSignatures.ets), from data v2 rendered for the phone on.
BLOCK_HEAD = '\n\nConstructors and functions for this ('
# What a request quotes as having gone wrong (PROBLEM_MARKS in tools/export.js).
PROBLEM_MARKS = ('\n\nIt failed:\n', 'failed validation:\n', '\nCompiler errors: ', '\nIt does not work: ',
                 'The last answer could not be used: ')
# How many system prompts a task may have, where one is not the answer. None: any number. The catalogue's text is asked
# with the fields of the section it belongs to, so it has one per kind of section by design. A hole is asked with the
# prompt its kind needs: VeraHoles.ets has two, and only the one for a hole that may call the phone allows sdk.call --
# the other forbids every function but strings.contains and strings.toLowerCase. Two is therefore the bound, not a licence.
VARIED_SYSTEM = {'catalogue-content': None, 'catalogue-hole': 2}


def edited_text(user, task):
    """What a reply's SEARCH parts are copied from, as tools/export.js's editedText reads it."""
    if task in ('program-edit', 'program-repair', 'program-rewrite'):
        m = re.match(r'The program:\n([\s\S]*?)\n\nIt was made for:', user)
        if m:
            return m.group(1)
        at = user.find('\n\nRequest: ')
        block = user.find(BLOCK_HEAD)
        if 0 < block < at:
            at = block
        return user[:at] if at > 0 else None
    if '\n\nIt failed:\n' in user:
        m = re.search(r'(?:Your section was:\n|Your section:\n)([\s\S]*?)\n\nIt failed:', user)
        return m.group(1) if m else None
    m = re.search(r'The section as it is now[^\n]*\n([\s\S]*?)\n\nThe program so far', user)
    return m.group(1) if m else None


def check_roles(root, roles, role_rows, users, must):
    # data/v2 has all three; data/v3 is language alone (no adapters).
    must('language' in roles, f'role folders without language: {roles}')
    where = collections.defaultdict(set)
    wrong_role = wrong_mark = wrong_side = unknown = 0
    sides = json.load(open(os.path.join(root, 'splits.json'), encoding='utf-8'))
    for (role, split), found in role_rows.items():
        for r in found:
            m = r['metadata']
            where[json.dumps(r['messages'][:-1])].add(role)
            wrong_role += m.get('role') != role
            if m['task'] != 'chat':
                wrong_mark += any(k in r['messages'][1]['content'] for k in PROBLEM_MARKS) != (role == 'repair')
            unknown += m['family'] not in sides
            wrong_side += sides.get(m['family']) not in (None, split) or m['split'] != split
    must(all(len(v) == 1 for v in where.values()), 'a request in more than one role')
    must(not wrong_role, f'{wrong_role} rows in a folder their metadata does not name')
    must(not wrong_mark, f'{wrong_mark} rows quote a failure outside repair, or a repair that quotes none')
    must(not unknown, f'{unknown} rows of a family not in splits.json')
    must(not wrong_side, f'{wrong_side} rows not on the side splits.json gives their family')
    # Rendered for the phone (tools/render-local.js): every code request carries its signatures, all made with one index.
    if os.path.exists(os.path.join(root, 'request-index.json')):
        version = json.load(open(os.path.join(root, 'request-index.json'), encoding='utf-8'))['version']
        code = [r for found in role_rows.values() for r in found if r['metadata']['task'] in BLOCK_TASKS]
        bare = sum(BLOCK_HEAD not in r['messages'][1]['content'] and r['metadata'].get('signatures_shown', 0) > 0 or
                   'rag_version' not in r['metadata'] for r in code)
        other = sum(r['metadata'].get('rag_version') != version for r in code)
        must(not bare, f'{bare} code requests without their signatures')
        must(not other, f'{other} code requests made with another index than {version}')
        whole = sum('__PASSTHROUGH__' not in r['messages'][1]['content'] for r in code if r['metadata']['task'] == 'program-edit')
        print(f'program edits whose request has no __PASSTHROUGH__ (nothing to collapse): {whole}')
    for role in roles:
        path = os.path.join(root, 'eval', role + '.jsonl')
        if os.path.exists(path) or os.path.exists(path + '.gz'):
            held = {json.dumps(r['messages'][:-1]) for r in role_rows[(role, 'test')]}
            chosen = read(path)
            must(all(json.dumps(r['messages'][:-1]) in held for r in chosen), f'eval/{role}: a row not in test')
            must(not any(json.dumps(r['messages'][:-1]) in users['train'] for r in chosen), f'eval/{role}: a row in train')


def read(path):
    """The rows of a split: from .jsonl, or from .jsonl.gz (what a fresh clone has); none when there is neither."""
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return [json.loads(line) for line in f]
    if os.path.exists(path + '.gz'):
        with gzip.open(path + '.gz', 'rt', encoding='utf-8') as f:
            return [json.loads(line) for line in f]
    return []


def main():
    root = sys.argv[1]
    roles = [r for r in ROLES if os.path.isdir(os.path.join(root, r))]
    if roles and any(os.path.exists(os.path.join(root, split + '.jsonl')) for split in SPLITS):
        sys.exit(f'{root} holds both role folders and flat splits: one of them is stale')
    rows, role_rows = {}, {}
    for split in SPLITS:
        rows[split] = []
        for role in roles or ['']:
            path = os.path.join(root, role, split + '.jsonl')
            found = read(path)
            role_rows[(role, split)] = found
            rows[split] += found
    failed = []

    def must(ok, what):
        if not ok:
            failed.append(what)

    every = [r for split in rows.values() for r in split]
    def bad_shape(r):
        roles = [m['role'] for m in r['messages']]
        if r['metadata']['task'] == 'chat':
            # The chat's whole history as the app sent it, its tool rounds included; the last is the answer.
            last = r['messages'][-1]
            return roles[0] != 'system' or roles[-1] != 'assistant' or not (last.get('content', '').strip() or last.get('tool_calls'))
        return roles != ['system', 'user', 'assistant'] or any(not m['content'].strip() for m in r['messages'])
    shape = sum(1 for r in every if bad_shape(r))
    must(shape == 0, f'{shape} rows not in their task\'s shape (system/user/assistant; a chat: system ... assistant)')

    users = {split: {json.dumps(r['messages'][:-1]) for r in rs} for split, rs in rows.items()}
    for held in ('validation', 'test'):
        both = len(users['train'] & users[held])
        must(both == 0, f'{both} requests both in train and {held}')

    if roles:
        check_roles(root, roles, role_rows, users, must)

    # One system prompt per task and turn, numbers aside (Vera.Ask.text's word limit), unless VARIED_SYSTEM says the task
    # is asked with more than one and how many.
    systems = collections.defaultdict(set)
    for r in every:
        m = r['metadata']
        if VARIED_SYSTEM.get(m['task'], 1) is None:
            continue
        systems[m['task'] + ' / ' + m['turn']].add(re.sub(r'\d+', 'N', r['messages'][0]['content']))
    for key, found in sorted(systems.items()):
        allowed = VARIED_SYSTEM.get(key.split(' / ')[0], 1)
        must(len(found) <= allowed, f'{key}: {len(found)} system prompts, over {allowed}')

    bad_edits = collections.Counter()
    invented = collections.Counter()
    for r in every:
        task = r['metadata']['task']
        if task == 'chat':
            continue
        user, reply = r['messages'][1]['content'], r['messages'][2]['content']
        blocks = EDIT.findall(reply)
        if blocks:
            text = edited_text(user, task)
            if text is not None:
                for search, _ in blocks:
                    if text.count(search) != 1:
                        bad_edits[task] += 1
            new = '\n'.join(replace for _, replace in blocks)
        else:
            new = reply
        for target in set(TARGET.findall(new)):
            if target not in user and target != 'Vera.Ask.text':
                invented[task] += 1
    must(not bad_edits, f'SEARCH parts not found exactly once: {dict(bad_edits)}')
    must(not invented, f'phone targets the request does not name: {dict(invented)}')

    print(f"{'task / turn':36s} {'train':>6s} {'val':>5s} {'test':>5s}   tokens p50 / p95 / max")
    by = collections.defaultdict(lambda: collections.Counter())
    lengths = collections.defaultdict(list)
    for split, rs in rows.items():
        for r in rs:
            m = r['metadata']
            by[m['task'] + ' / ' + m['turn']][split] += 1
            lengths[m['task'] + ' / ' + m['turn']].append(len(json.dumps(r['messages'] + r.get('tools', []), ensure_ascii=False)) / CHARS_PER_TOKEN)
    for key in sorted(by):
        c, ls = by[key], sorted(lengths[key])
        print(f"{key:36s} {c['train']:6d} {c['validation']:5d} {c['test']:5d}   "
              f"{ls[len(ls) // 2]:6.0f} / {ls[int(len(ls) * .95)]:6.0f} / {ls[-1]:6.0f}")
    total = {split: len(rs) for split, rs in rows.items()}
    print(f"{'all':36s} {total['train']:6d} {total['validation']:5d} {total['test']:5d}   = {sum(total.values())}")

    for what in failed:
        print('FAIL', what)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
