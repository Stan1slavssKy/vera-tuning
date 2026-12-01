#!/usr/bin/env python3
"""The frozen held-out set of a dataset in roles: <data>/eval/{language,refine,repair}.jsonl, taken from each role's test.

    python3 tools/make-eval.py data/v2 [--per 40]
    python3 tools/make-eval.py data/v2 --rerender

At most --per examples of a task and turn, one family after another so no family takes most of them, in a fixed order (a
hash of what was asked). Once written, keys.json is not written again: what a model is measured on stays the same while
the data grows. --rerender writes the same examples as test has them now, when the way a request is written changed (its
signatures, the collapsed program); one that test no longer has is named and left out. Taken before any model is measured,
never by how one did.
"""
import argparse
import collections
import hashlib
import json
import os
import sys

ROLES = ('language', 'refine', 'repair')


def key(r):
    m = r['metadata']
    # What the teacher spent on it tells two changes of one app with the same words apart, and no rendering changes it.
    usage = m.get('usage') or {}
    asked = [m.get('run'), m['label'], m['task'], m['turn'], m.get('change') or '', m.get('depth') or 0,
             usage.get('prompt_tokens'), usage.get('completion_tokens')]
    if m['task'] in ('chat', 'ask-text', 'catalogue-content', 'catalogue-hole'):
        asked.append(json.dumps(r['messages'][1:-1], ensure_ascii=False))
    return json.dumps(asked, ensure_ascii=False)


def order(r):
    return hashlib.sha256(key(r).encode()).hexdigest()


def pick(rows, per):
    by_family = collections.defaultdict(list)
    for r in sorted(rows, key=order):
        by_family[r['metadata']['family']].append(r)
    families = sorted(by_family)
    out = []
    for i in range(max((len(v) for v in by_family.values()), default=0)):
        for f in families:
            if i < len(by_family[f]) and len(out) < per:
                out.append(by_family[f][i])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--per', type=int, default=40)
    ap.add_argument('--rerender', action='store_true')
    a = ap.parse_args()
    target = os.path.join(a.data, 'eval')
    keys_file = os.path.join(target, 'keys.json')
    if os.path.exists(keys_file) != a.rerender:
        sys.exit(f'{keys_file} is there already: --rerender' if not a.rerender else f'no {keys_file} to render again')
    os.makedirs(target, exist_ok=True)
    frozen = json.load(open(keys_file, encoding='utf-8')) if a.rerender else {}
    stats = {'per': a.per, 'roles': {}}
    for role in ROLES:
        rows = [json.loads(line) for line in open(os.path.join(a.data, role, 'test.jsonl'), encoding='utf-8')]
        if a.rerender:
            have = {key(r): r for r in rows}
            lost = [k for k in frozen[role] if k not in have]
            for k in lost:
                print('not in test any more:', role, k[:200])
            chosen = [have[k] for k in frozen[role] if k in have]
        else:
            groups = collections.defaultdict(list)
            for r in rows:
                groups[(r['metadata']['task'], r['metadata']['turn'])].append(r)
            chosen = [r for g in sorted(groups) for r in pick(groups[g], a.per)]
            # A set taken before there were keys stays the set.
            before = os.path.join(target, role + '.jsonl')
            if os.path.exists(before):
                chosen = [json.loads(line) for line in open(before, encoding='utf-8')]
            frozen[role] = [key(r) for r in chosen]
            if len(set(frozen[role])) != len(frozen[role]):
                sys.exit(f'{role}: two examples with one key')
        with open(os.path.join(target, role + '.jsonl'), 'w', encoding='utf-8') as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in chosen)
        by = collections.Counter(r['metadata']['task'] + ' ' + r['metadata']['turn'] for r in chosen)
        # A score is comparable only with one over the same examples as they are written now.
        body = json.dumps(chosen, ensure_ascii=False, sort_keys=True)
        stats['roles'][role] = {'examples': len(chosen), 'byTask': dict(sorted(by.items())),
                                'families': len({r['metadata']['family'] for r in chosen}),
                                'keys': len(frozen[role]), 'sha256': hashlib.sha256(body.encode()).hexdigest()[:16]}
    if not a.rerender:
        with open(keys_file, 'w', encoding='utf-8') as f:
            f.write(json.dumps(frozen, indent=1, ensure_ascii=False) + '\n')
    with open(os.path.join(target, 'stats.json'), 'w', encoding='utf-8') as f:
        f.write(json.dumps(stats, indent=1) + '\n')
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
