#!/usr/bin/env node
// Sections that reach for the parts of the language the set has barely shown.
//
// Two readings of tools/v4-coverage.py point at the same hole from different sides. Of the 66 components the app
// declares, a dozen are written by fewer than 20 train rows of 7,963 -- Skeleton by 2, Camera by 3, Scroll by 4,
// Snackbar and Spacer and Timeline by 8. And of std's modules, every function of math, strings, time and the ui
// helpers appears somewhere, while **std/gfx is written by 14 rows in all and 12 of its 24 functions by none**.
//
// gfx is the worse of the two, because of what the model is shown. A section that draws is asked for with the
// signature of ui.Surface and nothing else: the gfx description goes to the cloud teacher, which is given the whole
// language, but the stored prompt is the on-device form (LOCAL_SECTION_SYSTEM plus the signatures the request index
// picked), and no gfx function is in the index. So the model has to produce gfx.roundRect from its weights, and its
// whole evidence for how is those 14 rows. That is what this grows.
//
// The rows are written the way the phone writes one: the teacher proposes the screen and the program it joins, the
// app's own writeSection asks for the section with the app's own prompt, and the answer is kept only if the screen
// does what was asked. $ARKESTR_API_KEY.
//
//   node tools/v4-parts.js -o FILE [--wanted N] [-j 3] [--app HARNESS]
//
// A run goes on where it stopped: FILE.asks.jsonl holds every section asked for with its verdict, and FILE is
// rewritten from the accepted asks each time, as rows for tools/v4-language.py.
//
// What a kept row has passed:
//   base runs     the program the section joins compiles and survives the app's own smoke run (stillWorks). It is one
//                 of the catalogue's own blocks, composed as the phone composes it and filled with the teacher's
//                 words, rather than a second program written blind: asked for a base without the catalogue in front
//                 of it the teacher wrote ui.Section with one argument of four, every time.
//   compiled      writeSection's own loop, the phone's, at its first attempt: no repair, nothing missed.
//   same joined   the section joined to the base by the composer and by tools/with-section.js give the same
//                 behaviour. The stored prompt shows the program as text, so the row teaches the text join.
//   does it       the fixtures the teacher wrote for its own screen pass on the joined program.
//   base fails    every one of those fixtures fails on the base alone, so each tests the section and not the program
//                 that was already there.
//   draws         for a section with a ui.Surface: the surface is played for 120 frames by the phone's own painter
//                 (gfx-run.js, paintGfx into an SVG recorder), no trap, and every drawn frame puts elements on the
//                 canvas. The behaviour fixture cannot see this -- one-shot-behavior.js skips a surface's contents
//                 when it reads the screen -- so without it a drawing that paints nothing would pass.
//   moves         for a surface with a frame handler: the picture at frame 0 and at frame 120 differ. A draw that
//                 ignores its state would otherwise pass everything above.
'use strict'
const assert = require('node:assert/strict')
const {execFileSync} = require('node:child_process')
const crypto = require('node:crypto')
const fs = require('node:fs')
const path = require('node:path')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const out = option('-o', '')
const wanted = Number(option('--wanted', '60'))
const jobs = Number(option('-j', '3'))
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-v3-data', 'tools', 'vera-harness')))
const verify = option('--verify', '')
if (!out && !verify) { console.error('usage: v4-parts.js -o FILE | --verify FILE'); process.exit(2) }
if (!verify && !process.env.ARKESTR_API_KEY) { console.error('set ARKESTR_API_KEY (set -a; . .env; set +a)'); process.exit(2) }

const APP_COMMIT = '46424b7e19ba279477cb358b4a19b9506e33b011'
const app = path.resolve(harness, '../..')
const git = (...a) => execFileSync('git', ['--no-optional-locks', '-C', app, ...a], {encoding: 'utf8'}).trim()
assert.equal(git('rev-parse', 'HEAD'), APP_COMMIT, 'the app clone must be at the commit the set was built from')
assert.equal(git('status', '--porcelain', '--untracked-files=all', '--', 'entry/src/main/ets',
  'entry/src/main/resources/rawfile/vera-skill.txt', 'tools/vera-harness'), '', 'VERA inputs must be clean')

const {loadVera} = require(path.join(harness, 'source-loader'))
const log = console.info
console.info = () => {}
const {describeCatalogForPrompt} = loadVera('VeraUiCatalog')
const {CustomRequest, parseSection, writeSection, stillWorks} = loadVera('agent/AgentCustom')
const {ScreenPlan, PlanComponent, assemblePlan, FILL_BLOCK, FILL_HOLE} = loadVera('ScreenPlan')
const {fragments} = loadVera('VeraTemplates')
const {expandListRows} = loadVera('VeraTemplateContent')
const {noteLocalLanguage, LOCAL_SECTION_SYSTEM} = loadVera('LocalPrompt')
const {localRequest} = loadVera('LocalRequest')
const {setRequestIndexText, readRequestIndex, signaturesFor, callsIn} = loadVera('LocalSignatures')
const {createBehavior} = require('../eval/one-shot-behavior')
const {play} = require(path.join(harness, 'gfx-run'))
const joinExact = require('./with-section').make(loadVera)
const score = createBehavior(loadVera)
const {deepseek, spent} = require('./teacher')

const indexText = fs.readFileSync(path.join(root, 'data', 'v4', 'request-index.json'), 'utf8')
const index = readRequestIndex(indexText)
setRequestIndexText(indexText)
const language = fs.readFileSync(path.join(app, 'entry/src/main/resources/rawfile/vera-skill.txt'), 'utf8')
  .replace('{{UI_CATALOG}}', describeCatalogForPrompt()).replace('{{UI_TOOL_NOTE}}\n', '')
noteLocalLanguage(language)
const PROGRAM = '\n\nThe program so far, which the section joins (do not repeat it):\n'
const hash = text => crypto.createHash('sha256').update(text).digest('hex')

// A family belongs to one side of the splits by the hash of its name; everything v4 adds is train. See tools/v4-holes.js
// for why the name is chosen here rather than the screen thrown away.
const inTrain = family => parseInt(hash(family).slice(0, 8), 16) % 1000 < 800
const splitsFile = path.join(root, 'data', 'v4', 'splits.json')
const taken = new Set(fs.existsSync(splitsFile) ? Object.keys(JSON.parse(fs.readFileSync(splitsFile, 'utf8'))) : [])
const trainName = (family, used = new Set()) => [family, family + '-panel', family + '-pane', family + '-strip',
  family + '-board', family + '-view'].find(f => inTrain(f) && !taken.has(f) && !used.has(f))

/**
 * What a person asks for, in their own words, that needs a part of the language the set has barely shown. Never the
 * name of a component or a gfx function: finding the part from the person's line is the model's job, and a row whose
 * request did that job for it would teach nothing. The drawings come first because gfx is the thinner of the two.
 */
const WANTS = [
  // Drawings: a ui.Surface and std/gfx. Each line leans on shapes the set has one example of or none.
  {draws: true, want: 'a clock face with a hand that sweeps round as the seconds pass'},
  {draws: true, want: 'a ball that falls, bounces off the floor and loses a little height each time'},
  {draws: true, want: 'a sky that fades from one colour at the top to another at the bottom as the hour changes'},
  {draws: true, want: 'a glowing dot that pulses, brighter and dimmer, to show something is still running'},
  {draws: true, want: 'a row of identical little trees across a hillside, as many as I set'},
  {draws: true, want: 'a dial where the needle moves to the number I type and the face is shaded behind it'},
  {draws: true, want: 'a pad I draw on with my finger, leaving a line behind the touch'},
  {draws: true, want: 'a card with a soft shadow under it that lifts when I tap it'},
  {draws: true, want: 'snow drifting down the screen behind the title'},
  {draws: true, want: 'a target with rings where I tap and it tells me which ring I hit'},
  {draws: true, want: 'a pie of coloured slices for how I spend the day, one slice per thing'},
  {draws: true, want: 'a blurred photo-like wash behind a sharp number'},
  {draws: true, want: 'a thermometer whose colour runs from blue through to red with the reading'},
  {draws: true, want: 'a flock of shapes that drift slowly in one direction and wrap round'},
  {draws: true, want: 'a signature box where the stroke follows my finger and I can clear it'},
  {draws: true, want: 'a bar of the week where today is marked and the whole bar breathes gently'},
  {draws: true, want: 'a moon that waxes and wanes as I slide through the month'},
  {draws: true, want: 'two colours mixed together so I can see what the blend looks like'},
  {draws: true, want: 'a map pin that drops with a little bounce when the place is found'},
  {draws: true, want: 'a lap counter where tapping inside the circle counts and tapping outside does not'},
  // The thin components, including the plain ones: a count of two means the model has almost no evidence either way.
  {draws: false, want: 'a loading placeholder while the figures are still being worked out'},
  {draws: false, want: 'a short message at the bottom confirming what I just did, which goes away'},
  {draws: false, want: 'a long list I can scroll through without the rest of the screen moving'},
  {draws: false, want: 'a line between each group so the dense parts do not run together'},
  {draws: false, want: 'a little breathing room between the two halves of the panel'},
  {draws: false, want: 'the time of day shown live, ticking, beside the heading'},
  {draws: false, want: 'a running stopwatch I can start and stop'},
  {draws: false, want: 'the steps of the job one under another with what happened at each'},
  {draws: false, want: 'two tabs so I can switch between this week and last week'},
  {draws: false, want: 'a grid of square tiles, one per room, each with its own number'},
  {draws: false, want: 'a picture at the top of the card with a caption under it'},
  {draws: false, want: 'a slider to set the amount instead of typing it'},
  {draws: false, want: 'the figures laid out as a proper table with a row per day'},
  {draws: false, want: 'the panel in two columns on a wide screen and one on a narrow one'},
  {draws: false, want: 'the badge beside the name showing how many are waiting'},
  {draws: false, want: 'a small label that turns on its side to save room'},
]

const PROPOSE = 'You plan small phone screens, one section at a time. You are given one thing a person wants on a ' +
  'screen, and the block their screen already has, with the text that block needs. Invent the person and the screen. ' +
  'Give: "prompt", the one line the person typed, in plain English, no app name, naming the real things the screen ' +
  'is about; "family", two or three lowercase words joined by hyphens naming the subject; "title", two or three ' +
  'words for the screen, at most 24 characters; "need", one sentence saying what the new section must do for the ' +
  'request to be answered, in the person\'s terms and never naming a component or a function; and "text", an object ' +
  'filling the block\'s fields, each as long as its limit allows. ' +
  'Reply with JSON only: {"prompt": "...", "family": "...", "title": "...", "need": "...", "text": {}}'

const FIXTURES = 'You are given a finished VERA-L program and what was asked of the section that was added to it. ' +
  'Write two ways to drive the screen that show the section does what was asked. Each is {"steps": [...], ' +
  '"see": [...], "notSee": [...]}: a step is {"select": "<the exact text or label of a control, copied from the ' +
  'program>", "value": <a string, a whole number or true/false; left out to tap a button>}, "see" is text that must ' +
  'be on the screen after those steps and "notSee" text that must not. Only a control the program really draws can ' +
  'be selected, and only text the program really shows to a person can be seen: never a colour code, a field name, a ' +
  'function name or anything else that is in the program as code rather than drawn as words. A ui.Ticker is selected by {"kind": "ticker"} ' +
  'with the milliseconds to deliver as its value. Each of the two must turn on what the new section added, so that ' +
  'it would fail on the program without it: drive one of the new controls, or look for text only the new part shows. ' +
  'Nothing a surface draws can be seen -- its picture is checked another way -- so for a screen that draws, assert ' +
  'on the text beside it and drive the controls that change the drawing. ' +
  'Reply with JSON only: {"fixtures": [{"steps": [], "see": [], "notSee": []}]}'

/** The blocks a base screen is built from, in the order the bases use them: a plain screen for a section to join. */
const BASES = ['note', 'checklist', 'metrics', 'key_facts', 'due_items', 'record_log', 'rating', 'number_strip']

/** A block's fields, told to the teacher so the base is about the same thing as the request. */
function blockFields(kind) {
  const spec = fragments().find(f => f.kind === kind)
  return [...(spec.contentFields || []).map(f => `"${f.key}": ${f.hint} (max ${f.maxLength} characters)`),
    ...(spec.listFields || []).map(f => `"${f.key}": a list of ${f.minRows} to ${f.maxRows} rows, each ` +
      f.columnHints.map(h => `[${h}]`).join(' then '))].join('; ')
}

/** The base screen: one catalogue block, filled with the words the teacher gave, composed as the phone composes it. */
function planFor(title, kind, text) {
  const spec = fragments().find(f => f.kind === kind)
  const values = new Map()
  spec.slots.forEach(s => values.set(s.token, s.values[0]))
  spec.contentFields.forEach(c => values.set(c.token, typeof text[c.key] === 'string' && text[c.key].trim()
    ? text[c.key].slice(0, c.maxLength) : c.fallback))
  spec.listFields.forEach(l => values.set(l.token, expandListRows(text[l.key], l).text))
  const plan = new ScreenPlan()
  plan.globals.set('__TITLE__', title)
  plan.globals.set('__EYEBROW__', '')
  plan.components.push(new PlanComponent(FILL_BLOCK, spec, values))
  return plan
}

/** Every gfx function the text calls, which is what a row covers. */
const gfxIn = text => Array.from(new Set(Array.from(text.matchAll(/gfx\.([a-zA-Z]+)\(/g), m => m[1]))).sort()
const uiIn = text => Array.from(new Set(Array.from(text.matchAll(/ui\.([A-Z][A-Za-z]+)\(/g), m => m[1]))).sort()

/**
 * A drawing, played as the phone plays it. The behaviour fixture reads the screen's text and skips a surface's
 * contents entirely (one-shot-behavior.js's screenText), so nothing above this notices a draw that paints nothing,
 * traps on frame three, or ignores the state it was given.
 */
function painted(source) {
  let result
  try { result = play(source, {frames: 120, dt: 16, every: 120}) } catch (e) { return {ok: false, why: 'does not play: ' + e.message} }
  const {summary, drawn} = result
  if (summary.trap) return {ok: false, why: 'trapped: ' + summary.trap}
  if (!summary.drawn.length) return {ok: false, why: 'no frame was drawn'}
  const empty = summary.drawn.find(f => !f.shapes || !f.elements)
  if (empty) return {ok: false, why: `frame ${empty.frame} puts nothing on the canvas`}
  // A surface with a frame handler says it changes over time; if the first and last pictures are the same it does not.
  const moves = summary.surface.frame ? drawn[0].svg !== drawn[drawn.length - 1].svg : null
  if (moves === false) return {ok: false, why: 'the picture never changes, though it asks for a frame handler'}
  return {ok: true, why: '', shapes: summary.drawn[0].shapes, moves, surface: summary.surface}
}

/**
 * A step as the scorer takes it. The teacher writes a ticker step both ways -- {"select": {"kind": "ticker"}} and a
 * bare {"kind": "ticker"} -- and the second is the same instruction, so it is read rather than refused.
 */
function stepOf(s) {
  if (!s || typeof s !== 'object') return null
  if (typeof s.select === 'string' || (s.select && typeof s.select === 'object')) return s
  if (typeof s.kind === 'string') return {...s, select: {kind: s.kind}, kind: undefined}
  return null
}

function fixtureOf(f) {
  if (!f || typeof f !== 'object' || !Array.isArray(f.steps)) return null
  const steps = f.steps.map(stepOf)
  return steps.some(s => s === null) ? null : {...f, steps}
}

function fixtureError(f) {
  if (!f || typeof f !== 'object' || !Array.isArray(f.steps)) return 'no steps'
  if (!Array.isArray(f.see) || !Array.isArray(f.notSee)) return 'no see/notSee'
  if (!f.see.length && !f.notSee.length) return 'nothing asserted'
  for (const s of f.steps) {
    const by = s && s.select
    const named = typeof by === 'string' ? by.trim() : by && typeof by === 'object' && Object.keys(by).length
    if (!named) return 'a step with no control'
  }
  return ''
}

async function ask(item) {
  const {want, draws, family, block} = item
  const reply = await deepseek(PROPOSE,
    `The person wants ${want}.\nThe block their screen already has -- ${fragments().find(f => f.kind === block).criteria}` +
    ` -- needs this text filled: ${blockFields(block)}.\nGive one screen.`,
    2200, {json: true, temperature: item.temperature || 0})
  let one = null
  try { one = JSON.parse(reply) } catch { one = null }
  if (!one || typeof one.prompt !== 'string' || typeof one.need !== 'string') return {item, outcome: 'bad proposal'}

  const title = String(one.title || one.prompt).slice(0, 24)
  const text = one.text && typeof one.text === 'object' ? one.text : {}
  let plan, base
  try { plan = planFor(title, block, text); base = assemblePlan(plan, true) }
  catch (e) { return {item, outcome: 'the base does not assemble: ' + e.message} }
  if (!stillWorks(base)) return {item, outcome: 'the base does not run'}

  const meta = {}
  let assembled = null
  let messages = null
  let visible = null
  let answer = null
  let guard = ''
  const request = new CustomRequest()
  Object.assign(request, {prompt: one.prompt, needs: [one.need], inputs: [], compose: section => {
    if (section === null) return base
    plan.components.push(new PlanComponent(FILL_HOLE, section, new Map()))
    try { return (assembled = assemblePlan(plan, true)) } finally { plan.components.pop() }
  }})
  const written = await writeSection(request, language, async (system, user, budget, think) => {
    // One attempt only: a repaired or re-thought answer is not the first answer the model would have to give, and the
    // row is about the first. Each guard is named rather than left as a silent null, so a run says what stopped it.
    if (think) { guard = guard || 'a second, thinking attempt'; return null }
    if (messages) { guard = guard || 'a repair attempt'; return null }
    messages = localRequest([{role: 'system', content: system}, {role: 'user', content: user}], true, true)
    if (messages[0].content !== LOCAL_SECTION_SYSTEM) { guard = 'the section form is not the on-device one'; return null }
    if (messages[1].content.slice(messages[1].content.indexOf(PROGRAM) + PROGRAM.length) !== base) {
      guard = 'the prompt does not carry this program'
      return null
    }
    visible = signaturesFor(index, messages[0].content, user, family)
    if (visible.user !== messages[1].content) { guard = 'the signatures shown differ from the phone\'s'; return null }
    answer = await deepseek(system, user, 2400, {}, meta)
    return answer
  }, undefined, () => 'stop')
  if (!written.section || written.attempts !== 1 || written.failed || written.missed.length) {
    return {item, outcome: 'not written at the first attempt: ' +
      (guard || written.failed || written.missed.join(' ') || 'no section'), meta, answer}
  }
  // A partial decline is not a written part. v4-language.py refuses any answer carrying <cannot, and what a decline
  // is worth is judged where declines are judged (review/verdicts.tsv), not by whether the rest of the screen passes.
  if (answer.includes('<cannot')) return {item, outcome: 'the answer declines part of the request', meta, answer}
  const exact = joinExact(base, answer)
  if (!exact) return {item, outcome: 'cannot join the section as text', meta, answer}

  // The fixtures come now, with the finished screen in front of the teacher: written before it they name controls
  // that do not exist ("Start clock", "Drop ball" -- every one of the first run's). What keeps them honest is not
  // when they are written but the control below: each has to fail on the base alone, so it tests the new section.
  const askFixtures = await deepseek(FIXTURES,
    `The request was: ${one.prompt}\nThe section had to: ${one.need}\n\nThe finished program:\n${exact}`,
    1600, {json: true, temperature: 0})
  let fixtures = []
  let why = ''
  try {
    const got = (JSON.parse(askFixtures).fixtures || []).map(fixtureOf)
    why = got.map(f => f === null ? 'a step with no control' : fixtureError(f)).filter(Boolean).join('; ')
    fixtures = got.filter(f => f && !fixtureError(f))
  } catch (e) { why = 'the reply does not parse' }
  if (fixtures.length < 2) return {item, outcome: 'no two usable fixtures: ' + (why || 'too few'), meta, answer}
  const idle = fixtures.map(f => score(base, f))
  const trivial = idle.findIndex(r => r.pass)
  if (trivial >= 0) return {item, outcome: `fixture ${trivial + 1} passes on the base alone`, meta, answer}

  for (const [i, fixture] of fixtures.entries()) {
    for (const [which, program] of [['composed', assembled], ['joined', exact]]) {
      const got = score(program, fixture)
      if (!got.pass) return {item, outcome: `fixture ${i + 1} fails ${which}: ${got.stage}: ${got.why}`, meta, answer}
    }
  }
  let draw = null
  if (answer.includes('ui.Surface(')) {
    draw = painted(exact)
    if (!draw.ok) return {item, outcome: 'the drawing ' + draw.why, meta, answer}
  }
  // A request aimed at a drawing that was answered with components instead is still a section that does what was
  // asked; it just covers no gfx. The report counts what the rows reach, so this is recorded, not refused.
  // What the answer calls that its prompt did not show, recorded and not refused. The request index picks twenty
  // signatures by the request, and for a screen that draws it rarely picks ui.Surface: the model is meant to know the
  // catalogue from its weights, which is the whole reason this gap matters. The capture's own rows carry the same
  // field, so refusing here would hold these to a bar no real row meets.
  const named = new Set(callsIn(messages.map(m => m.content).join('\n')))
  const missed = Array.from(new Set(callsIn(answer))).filter(n => !named.has(n))

  return {item, outcome: 'kept', meta, answer, messages, missed, prompt: one.prompt, need: one.need,
    title, block, text, fixtures,
    gfx: gfxIn(answer), ui: uiIn(answer), draw: draw && {shapes: draw.shapes, moves: draw.moves},
    signatures: {shown: visible.shown.length, named: visible.named.length},
    base_sha256: hash(base), composed_sha256: hash(assembled), exact_join_sha256: hash(exact)}
}

const readJsonl = file => fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)) : []
const appendJsonl = (file, rows) => fs.appendFileSync(file, rows.map(r => JSON.stringify(r) + '\n').join(''))

async function pool(items, worker) {
  const done = []
  let at = 0
  await Promise.all(Array.from({length: Math.min(jobs, items.length)}, async () => {
    while (at < items.length) {
      const mine = at++
      try { done.push(await worker(items[mine])) } catch (e) { done.push({item: items[mine], outcome: 'error: ' + e.message}) }
    }
  }))
  return done
}

/** Re-run the join, the fixtures and the painter on rows already written. Asks nothing. */
function verifyRows(file) {
  const report = []
  for (const r of readJsonl(file)) {
    const v = r.verification
    const answer = r.messages[r.messages.length - 1].content
    const plan = planFor(v.title, v.block, v.text)
    const base = assemblePlan(plan, true)
    const section = parseSection(answer)
    plan.components.push(new PlanComponent(FILL_HOLE, section, new Map()))
    const assembled = assemblePlan(plan, true)
    plan.components.pop()
    const exact = joinExact(base, answer)
    const passes = p => v.fixtures.every(f => score(p, f).pass)
    const draw = answer.includes('ui.Surface(') ? painted(exact) : null
    report.push({family: v.family, base_runs: stillWorks(base),
      base_sha256_matches: hash(base) === v.base_sha256,
      joined_matches: !!exact && hash(exact) === v.exact_join_sha256,
      composed_matches: hash(assembled) === v.composed_sha256,
      does_it: !!exact && passes(assembled) && passes(exact),
      base_fails: v.fixtures.every(f => !score(base, f).pass),
      draws: draw ? draw.ok : null, why: draw && !draw.ok ? draw.why : '',
      prompt_joins: r.messages[1].content.endsWith(PROGRAM + base),
      system_matches: r.messages[0].content === LOCAL_SECTION_SYSTEM,
      gfx: v.gfx, ui: v.ui})
  }
  return report
}

async function main() {
  if (verify) {
    const report = verifyRows(verify)
    console.info = log
    process.stdout.write(JSON.stringify(report) + '\n')
    const held = ['base_runs', 'base_sha256_matches', 'joined_matches', 'composed_matches', 'does_it', 'base_fails',
      'prompt_joins', 'system_matches']
    const bad = report.filter(r => held.some(k => !r[k]) || r.draws === false)
    if (bad.length) {
      console.error(`${bad.length} of ${report.length} rows do not verify: ` + bad.slice(0, 3)
        .map(r => r.family + ' (' + (r.why || held.filter(k => !r[k]).join(', ') || 'drawing') + ')').join('; '))
      process.exit(1)
    }
    return
  }

  const asksFile = out + '.asks.jsonl'
  const already = readJsonl(asksFile)
  const named = new Set(already.map(a => a.item.family).filter(Boolean))
  const todo = []
  for (let round = 0; todo.length + already.length < wanted && round < WANTS.length * 6; round++) {
    const w = WANTS[round % WANTS.length]
    const seed = 'part-' + round + '-' + w.want.split(' ').slice(0, 3).join('-')
      // A word of one capital letter ('a pad I draw on') leaves nothing behind, and a name may not end in a hyphen.
      .replace(/[^a-z-]/g, '').replace(/-+/g, '-').replace(/^-|-$/g, '')
    const family = trainName(seed, named)
    if (!family) continue
    named.add(family)
    todo.push({...w, family, block: BASES[round % BASES.length], temperature: round < WANTS.length ? 0 : 1})
  }
  console.error(`asking for ${todo.length} sections, ${already.length} already asked`)
  const results = await pool(todo, ask)
  if (results.length) appendJsonl(asksFile, results)

  const asks = readJsonl(asksFile)
  // The outcome was written by the run that asked; a declining answer is refused there and again here, so that an
  // older asks file cannot bring one back into the rows.
  const kept = asks.filter(a => a.outcome === 'kept' && !a.answer.includes('<cannot'))
  const rows = kept.map(a => ({
    messages: [...a.messages, {role: 'assistant', content: a.answer}],
    metadata: {family: a.item.family, split: 'train', role: 'language', task: 'section', turn: 'first',
      label: a.item.family + '-part', source: 'parts-teacher', run: 'parts-v4', needs: [a.need],
      phone_found: 0, app_commit: APP_COMMIT.slice(0, 7), rag_version: index.version, rag_k: 20,
      signatures_shown: a.signatures.shown, signatures_named: a.signatures.named, signatures_missed: a.missed,
      teacher: a.meta.model || 'deepseek-flash', usage: a.meta.usage || null,
      checks: ['compiled', 'smoke run', 'exact prompt behavior', ...(a.draw ? ['painted'] : [])]},
    verification: {family: a.item.family, want: a.item.want, prompt: a.prompt, need: a.need, title: a.title,
      block: a.block, text: a.text, fixtures: a.fixtures, gfx: a.gfx, ui: a.ui, draw: a.draw,
      base_sha256: a.base_sha256, composed_sha256: a.composed_sha256, exact_join_sha256: a.exact_join_sha256},
  }))
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r) + '\n').join(''))

  const why = {}
  for (const a of asks) why[a.outcome.split(':')[0]] = (why[a.outcome.split(':')[0]] || 0) + 1
  const gfx = new Set(kept.flatMap(a => a.gfx))
  const ui = new Set(kept.flatMap(a => a.ui))
  console.info = log
  console.error(`\n${rows.length} kept of ${asks.length} asked -> ${out}`)
  console.error(`gfx functions covered (${gfx.size}): ${Array.from(gfx).sort().join(' ')}`)
  console.error(`ui components covered (${ui.size}): ${Array.from(ui).sort().join(' ')}`)
  console.error('outcomes: ' + JSON.stringify(why))
  console.error(`DeepSeek: ${spent.calls} calls, ${spent.in} in (${spent.cached} cached), ${spent.out} out`)
}

main().catch(e => { console.info = log; console.error(e); process.exit(1) })
