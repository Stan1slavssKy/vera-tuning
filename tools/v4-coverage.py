#!/usr/bin/env python3
"""What a dataset covers and where it is thin, from the data itself; --check fails on a gap that must not pass silently.

    python3 tools/v4-coverage.py data/v4
    python3 tools/v4-coverage.py data/v4 --check          # exit 1 on an uncovered hole kind or a degenerate task
    python3 tools/v4-coverage.py data/v3 --harness DIR    # another app clone to read the declared holes from

check-data.py says whether a set is well formed; this says whether it teaches anything. Five readings, each one a
question that a row count alone answers wrongly:

  Tasks         How much of the loss a task really gets (answers differ in length by ten times, so rows mislead), and
                how many DISTINCT answers it has -- 43 rows that hold 8 strings are a thing to memorize, not a task.
  Provenance    Which rows came from real app runs and which a generator wrote, per split. A frozen eval made mostly
                of generated rows reports on the generator, and its headline number hides that.
  Holes         The hole kinds the app declares (VeraTemplates.ets) against the kinds any answer fills. A declared
                kind with no rows is a task surface the model has never been shown.
  Phone targets The long tail: how many sdk/intent targets have one example, and how many the eval asks for that
                train never showed. Judged by calls, not by distinct targets -- the two differ by four times here.
  Answer forms  The shapes of answer the on-device model can be sent (LocalPrompt.ets) against the shapes the set
                holds. Reported, not gated: a missing form may be one left out on purpose.
  Catalogue     The std/ui components and std/gfx functions the app declares against the ones any answer writes, and
                whether a held-out split writes one that train never did.
  Content       The key sets of catalogue-content, whose shape is decided by the section the composer picked, so one
                task name covers many differently-shaped requests; the thin shapes are what to grow.
"""
import argparse
import collections
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The holes the app asks a model to fill, as VeraTemplates.ets declares them.
DECLARED = re.compile(r"new HoleSpec\('([A-Za-z0-9_]+)'")
# A hole answer's key carries the slot number: rowMatches2 is the kind rowMatches.
SLOT = re.compile(r'\d+$')
# A content answer's keys are section1_h1, section2_items ...; the app declares them without the section.
SECTION_KEY = re.compile(r'^section(\d+)_')
FIELD_KEY = re.compile(r"new (?:Content|List)FieldSpec\('[A-Z0-9_]+',\s*'([a-z0-9_]+)'")
# The live section's call: which function, its parameters and how often. The host writes these from the source it found
# at generation (fillLive in SectionFill.ets), never a model answering a content request, so no row can hold them.
HOST_WRITES = {'target', 'args', 'every'}
# Vera.Ask is the app asking the person, not the phone (tools/v4-language.py's PHONE).
PHONE = re.compile(r'(?:sdk|intent)\.call\(\s*"(?!Vera\.Ask\.)([^"]+)"')
TEMPLATES = 'entry/src/main/ets/vera/VeraTemplates.ets'
CATALOG = 'entry/src/main/ets/vera/VeraUiCatalog.ets'
GFX = 'entry/src/main/ets/vera/VeraGfx.ets'
# The composer, which puts the frame of a program around what a model wrote: whatever it emits itself cannot appear in
# an answer, so a count of zero there says nothing. Read from the app rather than listed here, because the frame has
# changed before -- Screen was added to it for the master/detail panes.
COMPOSER = 'entry/src/main/ets/vera/VeraSectionCompose.ets'
COMPONENT = re.compile(r"new ComponentSpec\('([A-Za-z]+)'")
GFX_FN = re.compile(r"new GfxFunction\('([A-Za-z]+)'")
EMITS = re.compile(r'ui\.([A-Z][A-Za-z]+)\(')
# Below this many train rows a component is reported as thin. Not a gate: the set is already 62% generated sections
# (see PROVENANCE), and inventing screens for a component to pad its count would grow that share without evidence that
# a real request ever reaches for it. What is gated is the one thing that is certainly wrong either way -- a held-out
# split asking for something no train row has.
THIN = 40
# What this set leaves out by decision rather than by oversight, named here so a count of zero reads as the decision it
# is. Anyone reading the tables below would otherwise set about closing these, and the reason they are open is not that
# nobody noticed them.
#   ui.World  a real 3D world: std/scene things the host moves on the GPU, with Jolt behind them. Whether one is right
#             cannot be judged on the host -- a program that compiles and steps can still be an empty scene -- and the
#             apps this set is for do not draw worlds. The app still offers it; the set does not teach it.
#   a widget  the home-screen card is a narrower language of its own: card budgets, no frame loop, a still Surface, and
#             its own checks in VeraWidgetRefine. The model that writes one is asked for a widget and not a screen, so
#             it is a second set's worth of work, not a gap in this one.
OUT_OF_SCOPE = {'World': 'a 3D world, left out of this set by decision',
                'a widget': 'the home-screen card is its own language, left out of this set by decision'}
# Tasks whose answers are a closed set by design, so few distinct answers is not a defect: a tool call is one of a
# fixed list of names the app accepts, and nothing is learned by seeing a ninth way to write the same one.
CLOSED_SET = {'chat/tool-call'}
# What a task must hold, once it has at least MIN_ROWS rows: ANSWERS different answers, and no single answer over TOP of
# them. The gate is the count and not the share, because the share alone cannot tell the two cases apart: a task whose
# right answer genuinely repeats across different requests (which function this countdown needs: 148 rows, 64 answers,
# the commonest 7%) looks the same by ratio as one that holds a handful of strings to memorize (43 rows, 8 answers), and
# only the second is a defect. Both real defects found this way hold fewer than 20: rowMatches 8, chat/tool-call 14.
ANSWERS = 20
TOP = 0.5
MIN_ROWS = 20


def load_check_data():
    """check-data.py's reader and its chars-per-token ratio, so one file decides how a split is stored and measured."""
    spec = importlib.util.spec_from_file_location('check_data', ROOT / 'tools/check-data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def splits_of(root):
    """Every split of a v3/v4 layout (language/ with eval/ beside it), else the flat splits of v1."""
    found = {}
    for name in ('train', 'validation', 'test'):
        for where in (root / 'language' / f'{name}.jsonl', root / f'{name}.jsonl'):
            if where.exists() or Path(str(where) + '.gz').exists():
                found[name] = where
                break
    for name in ('language', 'phone'):
        where = root / 'eval' / f'{name}.jsonl'
        if where.exists() or Path(str(where) + '.gz').exists():
            found['eval/' + name] = where
    return found


def answer(row):
    """What the loss is on: the last thing the assistant says."""
    said = [m for m in row['messages'] if m['role'] == 'assistant']
    return said[-1].get('content') or ''


def label(row):
    m = row['metadata']
    return f"{m.get('task', '?')}/{m.get('turn', '?')}"


def normalize(text):
    return re.sub(r'\s+', ' ', text).strip()


def holes_in(text):
    """The hole kinds one answer fills, with the slot number taken off; nothing when it is not a hole answer."""
    try:
        filled = json.loads(text).get('holes')
    except (ValueError, AttributeError):
        return []
    return [SLOT.sub('', key) for key in filled] if isinstance(filled, dict) else []


def table(title, head, body, note=''):
    print(f'\n{title}')
    if note:
        print(f'  {note}')
    if not body:
        print('  (nothing)')
        return
    width = [max(len(str(r[i])) for r in [head] + body) for i in range(len(head))]
    # Numbers line up on the right; text, which can be a long list of keys, on the left.
    right = [all(isinstance(r[i], int) for r in body) for i in range(len(head))]
    for i, row in enumerate([head] + body):
        cells = [str(c).rjust(width[j]) if right[j] else str(c).ljust(width[j]) for j, c in enumerate(row)]
        print('  ' + '  '.join(cells).rstrip())
        if i == 0:
            print('  ' + '  '.join('-' * w for w in width))


def report_tasks(rows, failures):
    """Rows, share of the answer text, and how many distinct answers: the shape of what is actually taught."""
    counts = collections.defaultdict(collections.Counter)
    chars = collections.Counter()
    seen = collections.defaultdict(set)
    train_answers = collections.defaultdict(list)
    for split, split_rows in rows.items():
        for row in split_rows:
            key = label(row)
            counts[key][split] += 1
            if split == 'train':
                text = answer(row)
                chars[key] += len(text)
                seen[key].add(normalize(text))
                train_answers[key].append(normalize(text))
    total = sum(chars.values()) or 1
    body = []
    for key in sorted(counts, key=lambda k: -chars[k]):
        trained = counts[key]['train']
        distinct = len(seen[key])
        ratio = distinct / trained if trained else 0
        top = max(collections.Counter(train_answers[key]).values()) / trained if trained else 0
        flag = ''
        if trained >= MIN_ROWS and (distinct < ANSWERS or top > TOP):
            flag = 'closed set' if key in CLOSED_SET else 'DEGENERATE'
            if key not in CLOSED_SET:
                why = (f'{distinct} distinct answers, under {ANSWERS}' if distinct < ANSWERS
                       else f'one answer in {top:.0%} of them, over {TOP:.0%}')
                failures.append(f'{key}: {trained} train rows hold {why}')
        body.append([key, trained, counts[key]['validation'], counts[key]['test'],
                     counts[key]['eval/language'] + counts[key]['eval/phone'],
                     chars[key], chars[key] // trained if trained else 0, f'{100 * chars[key] / total:.1f}%',
                     distinct, f'{ratio:.0%}', f'{top:.0%}', flag])
    table('TASKS (chars and answers are of train; top is the commonest answer\'s share)',
          ['task/turn', 'train', 'val', 'test', 'eval', 'chars', 'avg', 'share', 'uniq', 'uniq%', 'top', ''], body)


def report_provenance(rows):
    """Who wrote a section: a real app run (no source), or one of the generators. Per split, because the frozen
    eval has its own mix and an aggregate number over it says nothing about real screens."""
    kinds, body = set(), []
    per = {}
    for split, split_rows in rows.items():
        counted = collections.Counter(r['metadata'].get('source') or 'real run'
                                      for r in split_rows if r['metadata'].get('task') == 'section')
        per[split] = counted
        kinds |= set(counted)
    order = ['real run'] + sorted(kinds - {'real run'})
    for split in rows:
        counted = per[split]
        total = sum(counted.values())
        if not total:
            continue
        body.append([split, total] + [f'{counted[k]} ({100 * counted[k] / total:.0f}%)' if counted[k] else '-'
                                      for k in order])
    table('PROVENANCE of section rows', ['split', 'rows'] + order, body,
          'a generated majority in a frozen split means its headline number reports on the generator')


def report_holes(rows, harness, failures):
    """Every hole kind the app declares against the kinds the data fills."""
    app = harness.resolve().parents[1] / TEMPLATES
    if not app.exists():
        print(f'\nHOLES\n  (skipped: no {app})')
        return
    declared = sorted(set(DECLARED.findall(app.read_text(encoding='utf-8'))))
    filled = collections.defaultdict(collections.Counter)
    # Per kind, because the task holds both and the thin one hides behind the other's count once they are added up.
    bodies = collections.defaultdict(set)
    for split, split_rows in rows.items():
        for row in split_rows:
            for kind in holes_in(answer(row)):
                filled[kind][split] += 1
                if split == 'train':
                    bodies[kind].update(normalize(b) for b in json.loads(answer(row))['holes'].values())
    body = []
    for kind in declared:
        counted = filled.get(kind, collections.Counter())
        trained = counted['train']
        body.append([kind, trained, counted['validation'], counted['test'],
                     counted['eval/language'] + counted['eval/phone'], len(bodies[kind]),
                     '' if trained else 'NOT COVERED'])
        if not trained:
            failures.append(f'hole {kind}: declared in {TEMPLATES}, no train row fills it')
    for kind in sorted(set(filled) - set(declared)):
        body.append([kind, filled[kind]['train'], filled[kind]['validation'], filled[kind]['test'],
                     filled[kind]['eval/language'] + filled[kind]['eval/phone'], len(bodies[kind]), 'not declared'])
    table('HOLES declared by the app', ['kind', 'train', 'val', 'test', 'eval', 'uniq', ''], body,
          f'read from {app}')


def report_targets(rows):
    """The phone's functions: the tail in train, and what the eval asks for that train never showed."""
    def targets(split_rows):
        counted = collections.Counter()
        for row in split_rows:
            counted.update(PHONE.findall(answer(row)))
        return counted

    train = targets(rows.get('train', []))
    once = sum(1 for n in train.values() if n == 1)
    print('\nPHONE TARGETS')
    print(f'  train: {len(train)} distinct in {sum(train.values())} calls; {once} seen exactly once')
    if train:
        top = ', '.join(f'{name.split("/")[-1]} x{n}' for name, n in train.most_common(3))
        print(f'  most asked: {top}')
    body = []
    for split in rows:
        if split == 'train' or not (held := targets(rows[split])):
            continue
        unseen = [t for t in held if t not in train]
        thin = [t for t in held if train.get(t) == 1]
        calls = sum(held.values())
        body.append([split, len(held), calls,
                     f'{len(unseen)} / {sum(held[t] for t in unseen)}',
                     f'{len(thin)} / {sum(held[t] for t in thin)}',
                     f'{100 * sum(held[t] for t in unseen + thin) / calls:.0f}%'])
    table('  held-out splits against train', ['split', 'targets', 'calls', 'unseen tgt/calls',
                                              'seen-once tgt/calls', 'calls at risk'], body,
          'judge by calls: a split can be half unknown by target and a tenth unknown by call')


def report_content(rows, harness, failures):
    """catalogue-content's key sets: one task name, many shapes, because the section picked decides the fields."""
    shapes = collections.Counter()
    seen_keys = collections.Counter()
    sections = collections.Counter()
    for row in rows.get('train', []):
        if row['metadata'].get('task') != 'catalogue-content':
            continue
        try:
            keys = sorted(json.loads(answer(row)))
        except ValueError:
            shapes[('<unparsed>',)] += 1
            continue
        shapes[tuple(keys)] += 1
        seen_keys.update(SECTION_KEY.sub('', k) for k in keys)
        sections[len({m.group(1) for k in keys if (m := SECTION_KEY.match(k))})] += 1
    if not shapes:
        return
    # A field the app asks for and the data never fills is this task's version of an uncovered hole: the model has not
    # once been shown what belongs in it. The keys are read from the app, so a field added there shows up here unfilled.
    app = harness.resolve().parents[1] / TEMPLATES
    if app.exists():
        declared = sorted(set(FIELD_KEY.findall(app.read_text(encoding='utf-8'))) - HOST_WRITES)
        empty = [k for k in declared if not seen_keys[k]]
        print(f'\nCONTENT fields declared by the app ({len(declared)} in {TEMPLATES})')
        print(f'  filled by some train row: {len(declared) - len(empty)}; never filled: {len(empty)}')
        if empty:
            print('  never filled: ' + ', '.join(empty))
            failures.append(f'catalogue-content: {len(empty)} of {len(declared)} fields the app asks for '
                            f'are never filled by a train row ({", ".join(empty[:6])}'
                            f'{", ..." if len(empty) > 6 else ""})')
        thin = sorted((n, k) for k, n in seen_keys.items() if 0 < n <= 10)
        if thin:
            print('  filled by ten rows or fewer: ' + ', '.join(f'{k} x{n}' for n, k in thin))
    # One call fills every section of the screen at once, so a request naming several is the ordinary case on the phone.
    one = sections[1]
    print(f'\n  sections asked for at once: ' +
          ', '.join(f'{n} section{"s" if n != 1 else ""} x{c}' for n, c in sorted(sections.items())))
    if one and sum(sections.values()) and one / sum(sections.values()) > 0.9:
        print(f'  {100 * one // sum(sections.values())}% of the rows ask for one section, though the app fills all of '
              f'a screen in one call')
    common = set.intersection(*(set(s) for s in shapes)) if len(shapes) > 1 else set()
    body = [[n, ', '.join(k for k in shape if k not in common) or '(only the shared keys)']
            for shape, n in shapes.most_common()]
    table(f'CONTENT shapes ({len(shapes)} key sets over {sum(shapes.values())} train rows)',
          ['rows', 'keys beyond ' + (', '.join(sorted(common)) or 'none')], body,
          'the thin shapes are the ones to grow; the large ones are already taught')


def report_forms(rows, harness):
    """The forms of answer the on-device model can be sent, against the forms the data holds.

    LocalPrompt.ets's localForm switches on the opening of the form it was given: one section, the whole app across its
    screens, or a widget for a program that exists. Each is a different shape of answer. This is a reading and not a
    gate: a form with no rows may be one the set deliberately leaves out, which is a decision to take knowingly.
    """
    app = harness.resolve().parents[1] / 'entry/src/main/ets/vera'
    forms = {'one section': ('agent/SectionFormat.ets', 'SECTION_FORMAT'),
             'the whole app': ('agent/AgentAppContract.ets', 'APP_FORMAT'),
             'a widget': ('LocalPrompt.ets', 'WIDGET_START')}
    body = []
    for name, (where, const) in forms.items():
        source = app / where
        if not source.exists():
            continue
        opening = re.search(r"const " + const + r": string = '((?:[^'\\]|\\.)*)'", source.read_text(encoding='utf-8'))
        if not opening:
            continue
        mark = opening[1].encode().decode('unicode_escape')
        counted = collections.Counter()
        for split, split_rows in rows.items():
            for row in split_rows:
                if any(mark in (m.get('content') or '') for m in row['messages'] if m['role'] == 'system'):
                    counted[split] += 1
        note = OUT_OF_SCOPE.get(name, '' if counted['train'] else 'NO ROWS')
        body.append([name, const, counted['train'], counted['validation'], counted['test'],
                     counted['eval/language'] + counted['eval/phone'], note])
    table('ANSWER FORMS the on-device model can be sent', ['form', 'constant', 'train', 'val', 'test', 'eval', ''],
          body, 'from LocalPrompt.ets: a form with no rows is a prompt shape the phone can send and the set never showed')


def report_catalogue(rows, harness, failures):
    """The std/ui components and std/gfx functions the app declares against the ones any answer writes.

    The same question the HOLES table asks, for the other thing the app declares by name. A component the app describes
    in every prompt and no answer ever writes is a part of the language the model has only been told about; one that a
    held-out split writes and train does not is a measurement asking for what was never taught, and that is the gate.
    """
    app = harness.resolve().parents[1]
    catalog, gfx, composer = app / CATALOG, app / GFX, app / COMPOSER
    if not catalog.exists():
        print(f'\nCATALOGUE\n  (skipped: no {catalog})')
        return
    components = sorted(set(COMPONENT.findall(catalog.read_text(encoding='utf-8'))))
    functions = sorted(set(GFX_FN.findall(gfx.read_text(encoding='utf-8')))) if gfx.exists() else []
    framed = sorted(set(EMITS.findall(composer.read_text(encoding='utf-8'))) & set(components)) if composer.exists() else []
    names = [('ui.' + c, c) for c in components] + [('gfx.' + f + '(', f) for f in functions]
    calls = collections.defaultdict(collections.Counter)
    used = collections.defaultdict(collections.Counter)
    for split, split_rows in rows.items():
        for row in split_rows:
            text = answer(row)
            for token, name in names:
                if (n := text.count(token)):
                    calls[name][split] += n
                    used[name][split] += 1
    print(f'\nCATALOGUE declared by the app ({len(components)} components in {Path(CATALOG).name}, '
          f'{len(functions)} gfx functions in {Path(GFX).name})')
    if framed:
        print('  written by the composer, never by an answer: ' + ', '.join(framed))
    for name, why in OUT_OF_SCOPE.items():
        if name in components:
            print(f'  ui.{name}: {why}')
    absent = [n for _, n in names if not sum(used[n].values()) and n not in framed and n not in OUT_OF_SCOPE]
    if absent:
        print('  declared, and in no answer of any split: ' + ', '.join(absent))
    body = []
    for _, name in names:
        if name in framed or name in OUT_OF_SCOPE:
            continue
        trained = used[name]['train']
        if trained > THIN:
            continue
        held = {s: used[name][s] for s in rows if s != 'train' and used[name][s]}
        body.append([('gfx.' if name in functions else 'ui.') + name, trained, calls[name]['train'],
                     ' '.join(f"{s.replace(chr(47), chr(45))} {n}" for s, n in held.items()) or '-',
                     'NOT IN TRAIN' if held and not trained else ''])
        if held and not trained:
            failures.append(f'{name}: written by {", ".join(held)} and by no train row')
    table(f'  thin or absent ({THIN} train rows or fewer)', ['name', 'train', 'calls', 'held-out splits', ''], body,
          'a count of zero here is a part of the language the model has only been told about, never shown')


def main():
    parser = argparse.ArgumentParser(description='What a dataset covers, and what it only appears to cover.')
    parser.add_argument('data', type=Path, help='a dataset directory, e.g. data/v4')
    parser.add_argument('--harness', type=Path, default=ROOT.parent / 'vera-v3-data/tools/vera-harness',
                        help='the app clone whose declared holes the data is held to')
    parser.add_argument('--check', action='store_true', help='exit 1 on an uncovered hole kind or a degenerate task')
    args = parser.parse_args()
    if not args.data.is_dir():
        parser.error(f'{args.data} is not a directory')
    check_data = load_check_data()
    found = splits_of(args.data)
    if not found:
        parser.error(f'{args.data} holds no split this reads')
    rows = {name: check_data.read(str(path)) for name, path in found.items()}
    print(f'{args.data}: ' + ', '.join(f'{name} {len(r)}' for name, r in rows.items()))

    failures = []
    report_tasks(rows, failures)
    report_provenance(rows)
    report_holes(rows, args.harness, failures)
    report_targets(rows)
    report_forms(rows, args.harness)
    report_catalogue(rows, args.harness, failures)
    report_content(rows, args.harness, failures)

    if failures:
        print('\nGAPS')
        for gap in failures:
            print(f'  {gap}')
    if args.check and failures:
        print(f'\n{len(failures)} gap(s); --check fails')
        sys.exit(1)
    if args.check:
        print('\nno gap this checks for')


if __name__ == '__main__':
    main()
