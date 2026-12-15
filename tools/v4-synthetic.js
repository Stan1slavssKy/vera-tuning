'use strict'
const assert = require('node:assert/strict')
const {execFileSync} = require('node:child_process')
const {createHash} = require('node:crypto')
const fs = require('node:fs')
const path = require('node:path')
const {createBehavior} = require('../eval/one-shot-behavior')

const appCommit = '46424b7e19ba279477cb358b4a19b9506e33b011'
const section = (fields, functions, view, classes = '') =>
  `<classes>\n${classes}\n</classes>\n<fields>\n${fields}\n</fields>\n<functions>\n${functions}\n</functions>\n<view>\n${view}\n</view>`
const hash = text => createHash('sha256').update(text).digest('hex')

const cases = [
  {
    family: 'letterpress-lockup', title: 'Letterpress lockup', skill: 'string input and snapshot/reset',
    prompt: 'A letterpress lockup card. I enter the chase name at the top. Below that, let me proof and lock a line of type before I send it to the press.',
    needs: ['Below the chase name, let me type a proof line, trim its edges and lock it. Keep the locked line unchanged while I edit a new draft. Give me a button that clears just the locked line, not the draft or chase name.'],
    base: section('chaseName: string = "Small chase"', `function setChase(state: AppState, value: string): AppState {
  return {chaseName: value__PASSTHROUGH__};
}`, `sections.push(ui.Section("content", "Chase", "", [ui.TextField("default", "Chase name", state.chaseName, "setChase")]));`),
    answer: section('c_draft: string = ""\nc_locked: string = ""', `function c_editProof(state: AppState, value: string): AppState {
  return {c_draft: value__PASSTHROUGH__};
}
function c_lockProof(state: AppState, ignored: number): AppState {
  return {c_locked: strings.trim(state.c_draft)__PASSTHROUGH__};
}
function c_clearLock(state: AppState, ignored: number): AppState {
  return {c_locked: ""__PASSTHROUGH__};
}`, `let c_ready: boolean = strings.trim(state.c_draft) !== "";
let c_status: string = "No line locked";
if (state.c_locked !== "") { c_status = "Locked: " + state.c_locked; }
sections.push(ui.Section("supporting", "Proof line", "", [
  ui.TextField("default", "Type proof", state.c_draft, "c_editProof"),
  ui.ActionBar("spread", [ui.Button("primary", "Lock proof", "c_lockProof", 0, c_ready),
    ui.Button("secondary", "Clear lock", "c_clearLock", 0, state.c_locked !== "")]),
  ui.Text("body", c_status)
]));`),
    fixtures: [
      {steps: [{select: 'Chase name', value: 'Brass chase'}, {select: 'Type proof', value: '  NORTH STAR  '}, {select: 'Lock proof'}, {select: 'Type proof', value: 'SOUTH STAR'}],
        see: ['Locked: NORTH STAR', 'SOUTH STAR', 'Brass chase'], notSee: ['Locked: SOUTH STAR'], effects: []},
      {steps: [{select: 'Type proof', value: 'First proof'}, {select: 'Lock proof'}, {select: 'Clear lock'}],
        see: ['No line locked', 'First proof'], notSee: ['Locked: First proof'], effects: []}
    ]
  },
  {
    family: 'cyanotype-strip', title: 'Cyanotype strip', skill: 'numeric input, boolean handler and derived view',
    prompt: 'A print strip planner for cyanotype. I set the starting exposure above and want a row of four test times underneath.',
    needs: ['Show four exposure times in seconds starting at the first exposure. Add a Gap in seconds field and a toggle to double the gap for a coarse test; changing any input updates all four lines immediately.'],
    inputs: ['First exposure is state.firstSeconds, a number of seconds.'],
    base: section('firstSeconds: number = 30', `function setFirst(state: AppState, value: number): AppState {
  return {firstSeconds: value__PASSTHROUGH__};
}`, `sections.push(ui.Section("content", "Starting exposure", "", [ui.NumberField("default", "First exposure", state.firstSeconds, 1, 180, "setFirst")]));`),
    answer: section('c_gap: number = 10\nc_coarse: boolean = false', `function c_setGap(state: AppState, value: number): AppState {
  return {c_gap: value__PASSTHROUGH__};
}
function c_setCoarse(state: AppState, value: boolean): AppState {
  return {c_coarse: value__PASSTHROUGH__};
}`, `let c_gap: number = state.c_gap;
if (state.c_coarse) { c_gap = c_gap * 2; }
let c_rows: ui.View[] = [ui.NumberField("default", "Gap in seconds", state.c_gap, 1, 60, "c_setGap"),
  ui.Toggle("default", "Double the gap", state.c_coarse, "c_setCoarse")];
let c_i: number = 0;
while (c_i < 4) {
  let c_seconds: number = state.firstSeconds + c_i * c_gap;
  c_rows.push(ui.Text("body", "Strip " + ui.numberToString(c_i + 1) + ": " + ui.numberToString(c_seconds) + " s"));
  c_i = c_i + 1;
}
sections.push(ui.Section("summary", "Exposure strip", "", c_rows));`),
    fixtures: [
      {steps: [{select: 'Gap in seconds', value: 7}, {select: 'First exposure', value: 41}, {select: 'Double the gap', value: true}],
        see: ['Strip 1: 41 s', 'Strip 2: 55 s', 'Strip 3: 69 s', 'Strip 4: 83 s'], notSee: ['Strip 5:', 'Strip 4: 62 s'], effects: []},
      {steps: [{select: 'Double the gap', value: true}, {select: 'Double the gap', value: false}, {select: 'First exposure', value: 12}],
        see: ['Strip 1: 12 s', 'Strip 4: 42 s'], notSee: ['Strip 4: 72 s'], effects: []}
    ]
  },
  {
    family: 'stained-glass-cutlist', title: 'Stained glass cutlist', skill: 'record array and indexed removal',
    prompt: 'A stained glass cutting bench card with a pattern name and a list of the glass pieces still to cut.',
    needs: ['Add a cut list below the pattern settings. Enter a pane label, then queue it with the current piece count and clear the label. Show the total number of pieces still to cut; tapping a queued row removes just that row.'],
    inputs: ['Piece count is state.pieceCount, the number of pieces to cut for the next pane.'],
    base: section('patternName: string = "Fanlight"\npieceCount: number = 1', `function setPattern(state: AppState, value: string): AppState {
  return {patternName: value__PASSTHROUGH__};
}
function setPieceCount(state: AppState, value: number): AppState {
  return {pieceCount: value__PASSTHROUGH__};
}`, `sections.push(ui.Section("content", "Pattern", "", [
  ui.TextField("default", "Pattern name", state.patternName, "setPattern"),
  ui.NumberField("default", "Piece count", state.pieceCount, 1, 99, "setPieceCount")
]));`),
    answer: section('c_pane: string = ""\nc_queue: C_Pane[] = []', `function c_setPane(state: AppState, value: string): AppState {
  return {c_pane: value__PASSTHROUGH__};
}
function c_queuePane(state: AppState, ignored: number): AppState {
  let label: string = strings.trim(state.c_pane);
  if (label === "") { return {__PASSTHROUGH__}; }
  let next: C_Pane[] = [];
  for (let item: C_Pane of state.c_queue) { next.push(item); }
  next.push({label: label, count: state.pieceCount});
  return {c_queue: next, c_pane: ""__PASSTHROUGH__};
}
function c_removePane(state: AppState, index: number): AppState {
  let next: C_Pane[] = [];
  let i: number = 0;
  for (let item: C_Pane of state.c_queue) {
    if (i !== index) { next.push(item); }
    i = i + 1;
  }
  return {c_queue: next__PASSTHROUGH__};
}`, `let c_rows: ui.View[] = [];
let c_total: number = 0;
let c_i: number = 0;
for (let item: C_Pane of state.c_queue) {
  c_total = c_total + item.count;
  c_rows.push(ui.ListItem("default", item.label, "Pieces: " + ui.numberToString(item.count), "Remove", "c_removePane", c_i, true));
  c_i = c_i + 1;
}
sections.push(ui.Section("content", "Cut queue", "", [
  ui.TextField("default", "Pane label", state.c_pane, "c_setPane"),
  ui.Button("primary", "Queue pane", "c_queuePane", 0, strings.trim(state.c_pane) !== ""),
  ui.Text("body", "Pieces still to cut: " + ui.numberToString(c_total)),
  ui.ListGroup("default", "", c_rows)
]));`, '@jsonable\nclass C_Pane {\n  label: string;\n  count: number;\n}'),
    fixtures: [
      {steps: [{select: 'Pattern name', value: 'Morning fanlight'}, {select: 'Pane label', value: 'Amber'}, {select: 'Piece count', value: 3}, {select: 'Queue pane'},
        {select: 'Pane label', value: 'Teal'}, {select: 'Piece count', value: 5}, {select: 'Queue pane'},
        {select: 'Pane label', value: 'Clear'}, {select: 'Piece count', value: 2}, {select: 'Queue pane'}, {select: {kind: 'listitem', text: 'Teal'}}],
        see: ['Amber', 'Clear', 'Pieces still to cut: 5', 'Morning fanlight'], notSee: ['Teal', 'Pieces still to cut: 10'], effects: []},
      {steps: [{select: 'Pane label', value: 'Amber'}, {select: 'Piece count', value: 4}, {select: 'Queue pane'}, {select: {kind: 'listitem', text: 'Amber'}}],
        see: ['Pieces still to cut: 0'], notSee: ['Amber'], effects: []}
    ],
    disabled: [{steps: [{select: 'Pane label', value: 'Amber'}, {select: 'Queue pane'}], control: 'Queue pane'}]
  },
  {
    family: 'shadow-puppet-cues', title: 'Shadow puppet cues', skill: 'bounded state machine and conditional controls',
    prompt: 'A shadow puppet running sheet for our little stage. Keep the existing stage note and put a cue stepper under it for the person behind the screen.',
    needs: ['Start on Lantern up, then move through Fox crosses and Curtain down. Show the current cue. Let me go back one or return to the start; disable Previous cue at the start and Next cue at the end.'],
    base: section('stageNote: string = "Keep lamp behind screen"', `function setNote(state: AppState, value: string): AppState {
  return {stageNote: value__PASSTHROUGH__};
}`, `sections.push(ui.Section("content", "Stage", "", [ui.TextField("default", "Stage note", state.stageNote, "setNote")]));`),
    answer: section('c_cue: number = 0', `function c_moveCue(state: AppState, delta: number): AppState {
  let next: number = state.c_cue + delta;
  if (next < 0 || next > 2) { return {__PASSTHROUGH__}; }
  return {c_cue: next__PASSTHROUGH__};
}
function c_restartCue(state: AppState, ignored: number): AppState {
  return {c_cue: 0__PASSTHROUGH__};
}`, `let c_current: string = "Lantern up";
if (state.c_cue === 1) { c_current = "Fox crosses"; }
if (state.c_cue === 2) { c_current = "Curtain down"; }
sections.push(ui.Section("summary", "Running cue", "", [
  ui.Text("title", c_current),
  ui.ActionBar("spread", [ui.Button("secondary", "Previous cue", "c_moveCue", -1, state.c_cue > 0),
    ui.Button("primary", "Next cue", "c_moveCue", 1, state.c_cue < 2),
    ui.Button("secondary", "First cue", "c_restartCue", 0, state.c_cue !== 0)])
]));`),
    fixtures: [
      {steps: [{select: 'Next cue'}, {select: 'Next cue'}], see: ['Curtain down'], notSee: ['Fox crosses', 'Lantern up'], effects: []},
      {steps: [{select: 'Stage note', value: 'Blue silk'}, {select: 'Next cue'}, {select: 'Next cue'}, {select: 'Previous cue'}],
        see: ['Fox crosses', 'Blue silk'], notSee: ['Curtain down'], effects: []},
      {steps: [{select: 'Next cue'}, {select: 'First cue'}], see: ['Lantern up'], notSee: ['Fox crosses'], effects: []}
    ],
    disabled: [{steps: [], control: 'Previous cue'}, {steps: [{select: 'Next cue'}, {select: 'Next cue'}], control: 'Next cue'}]
  }
]

async function run(harness, indexText) {
  const app = path.resolve(harness, '../..')
  const git = (...args) => execFileSync('git', ['--no-optional-locks', '-C', app, ...args], {encoding: 'utf8'}).trim()
  assert.equal(git('rev-parse', 'HEAD'), appCommit)
  assert.equal(git('status', '--porcelain', '--untracked-files=all', '--', 'entry/src/main/ets',
    'entry/src/main/resources/rawfile/vera-skill.txt', 'tools/vera-harness'), '', 'VERA inputs must be clean')
  const {loadVera} = require(path.join(harness, 'source-loader'))
  const {describeCatalogForPrompt} = loadVera('VeraUiCatalog')
  const {CustomRequest, parseSection, writeSection, stillWorks} = loadVera('agent/AgentCustom')
  const {ScreenPlan, PlanComponent, assemblePlan, FILL_HOLE} = loadVera('ScreenPlan')
  const {noteLocalLanguage, LOCAL_SECTION_SYSTEM} = loadVera('LocalPrompt')
  const {localRequest} = loadVera('LocalRequest')
  const {setRequestIndexText, readRequestIndex, signaturesFor, callsIn} = loadVera('LocalSignatures')
  const {make} = require('./with-section')
  const joinExact = make(loadVera)
  const score = createBehavior(loadVera)
  const index = readRequestIndex(indexText)
  setRequestIndexText(indexText)
  const language = fs.readFileSync(path.join(app, 'entry/src/main/resources/rawfile/vera-skill.txt'), 'utf8')
    .replace('{{UI_CATALOG}}', describeCatalogForPrompt()).replace('{{UI_TOOL_NOTE}}\n', '')
  noteLocalLanguage(language)
  const marker = '\n\nThe program so far, which the section joins (do not repeat it):\n'
  const out = []
  for (const example of cases) {
    const {family, title, skill, prompt, needs, answer, fixtures, disabled = []} = example
    const plan = new ScreenPlan()
    plan.globals.set('__TITLE__', title)
    plan.globals.set('__EYEBROW__', '')
    const baseSection = parseSection(example.base)
    assert.ok(baseSection, family)
    plan.components.push(new PlanComponent(FILL_HOLE, baseSection, new Map()))
    const base = assemblePlan(plan, true)
    assert.ok(stillWorks(base), `${family}: base must compile and smoke-run`)
    let assembled, messages, visible
    const request = new CustomRequest()
    Object.assign(request, {prompt, needs, inputs: example.inputs || [], compose: section => {
      if (section === null) return base
      plan.components.push(new PlanComponent(FILL_HOLE, section, new Map()))
      try { return (assembled = assemblePlan(plan, true)) } finally { plan.components.pop() }
    }})
    const written = await writeSection(request, language, async (system, user, _budget, think) => {
      assert.ok(!think && !messages, `${family}: not a first attempt`)
      messages = localRequest([{role: 'system', content: system}, {role: 'user', content: user}], true, true)
      assert.equal(messages[0].content, LOCAL_SECTION_SYSTEM)
      assert.ok(!messages[1].content.includes('It failed:'))
      assert.equal(messages[1].content.slice(messages[1].content.indexOf(marker) + marker.length), base)
      visible = signaturesFor(index, messages[0].content, user, family)
      assert.equal(visible.user, messages[1].content, 'Train-style family exclusion must agree with the phone')
      return answer
    }, undefined, () => 'stop')
    assert.ok(written.section && written.attempts === 1 && !written.failed && !written.missed.length, `${family}: ${written.failed}`)
    const exact = joinExact(base, answer)
    assert.ok(exact, `${family}: cannot join exact prompt program`)
    for (const [i, fixture] of fixtures.entries()) {
      assert.equal(score(base, fixture).pass, false, `${family}: fixture ${i + 1} also passes with no section`)
      for (const program of [assembled, exact]) {
        assert.deepEqual(score(program, fixture), {pass: true, stage: '', why: ''}, `${family}: fixture ${i + 1}`)
      }
    }
    for (const fixture of disabled) {
      for (const program of [assembled, exact]) {
        const result = score(program, {steps: [...fixture.steps, {select: fixture.control}], effects: []})
        assert.ok(!result.pass && result.stage === 'step' && result.why ===
          `step ${fixture.steps.length + 1}: no enabled rendered control ${JSON.stringify(fixture.control)}`, `${family}: ${JSON.stringify(result)}`)
      }
    }
    const mentioned = new Set(callsIn(messages.map(m => m.content).join('\n')))
    const missed = [...new Set(callsIn(answer))].filter(name => !mentioned.has(name))
    assert.deepEqual(missed, [], `${family}: constructor or function signature missing`)
    out.push({row: {messages: [...messages, {role: 'assistant', content: answer}], metadata: {
      family, split: 'train', role: 'language', source: 'synthetic-runtime', task: 'section', turn: 'first',
      label: `${family}-001`, run: 'synthetic-v4', needs, phone_found: 0, app_commit: appCommit.slice(0, 7),
      rag_version: index.version, rag_k: 20, signatures_shown: visible.shown.length, signatures_named: visible.named.length,
      signatures_missed: missed, checks: ['compiled', 'smoke run', 'exact prompt behavior']
    }}, verification: {family, skill, fixtures, disabled, base_sha256: hash(base), composed_sha256: hash(assembled), exact_join_sha256: hash(exact)}})
  }
  return out
}

const log = console.info
console.info = (...args) => console.error(...args)
run(path.resolve(process.argv[2]), fs.readFileSync(0, 'utf8')).then(out => {
  console.info = log
  process.stdout.write(JSON.stringify(out))
}).catch(error => { console.error(error); process.exitCode = 1 })
