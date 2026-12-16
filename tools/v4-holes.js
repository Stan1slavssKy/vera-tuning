#!/usr/bin/env node
// whenFinished: what a countdown does on the phone when it reaches zero. data/v3 dropped the three examples it had
// ("two of them wrong", tools/v3-language.py), so the hole the app declares beside rowMatches has never been taught,
// and its default body -- `return 0;` -- does nothing at all. These are made the way the phone makes them: DeepSeek
// proposes a countdown app and what should happen at its end, the app's own search finds the phone functions for that
// need, VeraHoles.fillHoles asks for the body with the app's own prompt and repairs it from the compiler as the phone
// would, and the answer is kept only if the screen, driven to zero offline, actually makes the call.
// $ARKESTR_API_KEY, $TYPESAFE_API_KEY.
//
//   node tools/v4-holes.js -o FILE [--apps N] [-j 4] [--app HARNESS] [--phone-files DIR] [--llama-embedding BIN]
//
// A run goes on where it stopped: FILE.apps.jsonl holds the proposals and FILE.asks.jsonl every body asked for, with
// its verdict. FILE itself is rewritten from the accepted asks each time, as rows for tools/v4-language.py.
//
// What a kept row has passed, in this order, and why each is needed:
//   compiled     fillHoles' own loop, the phone's: at most two repairs from the compiler, else the default stands.
//   target found the body calls a target the search actually offered. The app's system prompt forbids inventing one,
//                and the compiler rejects a target that does not exist, but a body may still call nothing at all.
//   fires at zero the composed screen is run offline, the toggle started and one tick delivered that crosses the
//                limit; the call must appear exactly then. This is what tells a working body from `return 0;`, which
//                leaves the same words on the screen -- the screen says the countdown finished either way.
//   Jev          TypeSafe reads whether the body does what the need asked. Firing *a* call is not doing the right
//                thing: of v3's three, one checked whether notifications were on instead of setting one.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const out = option('-o', '')
const appsWanted = Number(option('--apps', '40'))
const jobs = Number(option('-j', '4'))
const PER_TARGET = Number(option('--per-target', '10'))
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-v3-data', 'tools', 'vera-harness')))
// capture/ is git-ignored and lives in whichever checkout did the runs, which is not this worktree.
const phoneFiles = option('--phone-files',
  [path.join(root, 'capture', 'phone-files'), path.join(root, '..', 'vera-tuning', 'capture', 'phone-files')]
    .find(dir => fs.existsSync(dir)) || path.join(root, 'capture', 'phone-files'))
const llamaEmbedding = option('--llama-embedding',
  path.join(root, '..', 'vera-probe-dynamic', 'entry/src/main/cpp/llama.cpp/build-host/bin/llama-embedding'))
// --verify re-runs the checks on rows already written, with no teacher, no search and no network: it is what the build
// calls (tools/v4-language.py), so a committed row is held to the same screen behaviour each time it is taken in.
const verify = option('--verify', '')
if (!out && !verify) { console.error('usage: v4-holes.js -o FILE | --verify FILE'); process.exit(2) }
if (!verify && !process.env.ARKESTR_API_KEY) { console.error('set ARKESTR_API_KEY (set -a; . .env; set +a)'); process.exit(2) }

// Before source-loader, and installed before it too: the search sets up its own side of the app's module graph, and
// loading Vera first leaves VeraSdkIndex half-made (loadSdkIndex is then not a function). --verify has none of it,
// because install() wants the phone's files and the embedding model: a build must verify a row without the 7 GB capture.
const hostLookup = verify ? null : require(path.join(harness, 'host-lookup'))
if (hostLookup) hostLookup.install({phoneFiles, llamaEmbedding})
const {loadVera} = require(path.join(harness, 'source-loader'))
console.info = () => {}
const {fragments} = loadVera('VeraTemplates')
const {expandListRows} = loadVera('VeraTemplateContent')
const {composeProgram} = loadVera('VeraSectionCompose')
const {holesOf, holeValues, fillHoles, buildHolePrompt} = loadVera('VeraHoles')
// The phone shows a writer one line per found function, not the search's JSON, and cuts the window itself.
const {lookupText} = loadVera('agent/AgentHost')
// Jev's question and its threshold are the app's, not this tool's.
const {CustomRequest, verifyRequest, undone} = loadVera('agent/AgentCustom')
const {createBehavior} = require('../eval/one-shot-behavior')
const score = createBehavior(loadVera)

// A family is on one side of the splits for good, by the hash of its own name (train_bucket in tools/v4-language.py),
// and everything v4 adds is train. Four names in five fall on the held-out side, so the name is chosen here rather than
// the app thrown away: these apps are new and in no split yet, and what the rule is for -- that no family straddles the
// splits and none is moved after the fact -- is untouched by picking which plain word ends a new app's name.
const inTrain = family =>
  parseInt(require('node:crypto').createHash('sha256').update(family).digest('hex').slice(0, 8), 16) % 1000 < 800
// A name already in the splits belongs to a family that exists, which may sit in validation or test: a new app must not
// join it, whichever side it is on.
const splitsFile = path.join(root, 'data', 'v4', 'splits.json')
const taken = new Set(fs.existsSync(splitsFile) ? Object.keys(JSON.parse(fs.readFileSync(splitsFile, 'utf8'))) : [])
// `used` is what this run has already given out: two apps whose plain names both fail can otherwise be handed the same
// replacement, and one family cannot be two apps.
const trainName = (family, used = new Set()) => [family, family + '-timer', family + '-countdown', family + '-clock',
  family + '-minder', family + '-watch'].find(f => inTrain(f) && !taken.has(f) && !used.has(f))

const KIND = 'timer'
// The hole is asked only when the plan says something happens at the end; the slot's own first value is 'false'.
const FINISH = new Map([['__FINISH_ACTION_IDX__', 'true']])
const TARGET = /sdk\.call\(\s*"([^"]+)"/g
const spent = {calls: 0, jev: 0, in: 0, cached: 0, out: 0}
const pause = ms => new Promise(r => setTimeout(r, ms))

async function deepseek(system, user, maxTokens, {json = false, temperature = 0} = {}, meta = null) {
  for (let tries = 0; ; tries++) {
    const res = await fetch('https://api.deepseek.com/chat/completions', {method: 'POST',
      headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.ARKESTR_API_KEY},
      body: JSON.stringify(Object.assign({model: 'deepseek-flash', stream: false, temperature, max_tokens: maxTokens,
        thinking: {type: 'disabled'}, messages: [{role: 'system', content: system}, {role: 'user', content: user}]},
        json ? {response_format: {type: 'json_object'}} : {}))})
    if ((res.status === 429 || res.status >= 500) && tries < 4) { await pause(3000 * (tries + 1)); continue }
    const body = await res.json()
    if (!res.ok) throw Error('DeepSeek HTTP ' + res.status + ' ' + JSON.stringify(body).slice(0, 160))
    spent.calls++
    spent.in += body.usage.prompt_tokens
    spent.cached += body.usage.prompt_cache_hit_tokens || 0
    spent.out += body.usage.completion_tokens
    if (meta) Object.assign(meta, {model: body.model, finish: body.choices[0].finish_reason, usage: body.usage})
    return body.choices[0].message.content
  }
}

async function jev(body) {
  if (!process.env.TYPESAFE_API_KEY) return null
  for (let tries = 0; ; tries++) {
    const res = await fetch('https://api.typesafe.ai/v1/systemone', {method: 'POST',
      headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.TYPESAFE_API_KEY}, body})
    const text = await res.text()
    if ((res.status === 429 || res.status >= 500) && tries < 4) { await pause(3000 * (tries + 1)); continue }
    if (!res.ok) throw Error('Jev HTTP ' + res.status + ' ' + text.slice(0, 120))
    spent.jev++
    return text
  }
}

const PROPOSE = 'You plan small phone apps built around one countdown. You are given the one thing the phone must do ' +
  'when the countdown reaches zero, and you invent apps for people who would want exactly that. For each app give: ' +
  '"prompt", what the person typed to ask for it, one short line in plain English, no app name, which says both what ' +
  'is being timed and what the phone should do when the time is up -- the phone looks for its functions by this line, ' +
  'so the action has to be in it; "family", two or three ' +
  'lowercase words joined by hyphens naming the subject, not the word timer; "title", two or three words for the screen; ' +
  '"label", what the start switch says (1-2 words); "preset", a name for the duration (1-2 words); "seconds", the ' +
  'countdown in whole seconds between 30 and 3600; and "need", one sentence saying what the phone itself must do the ' +
  'moment the countdown reaches zero. The need is the given ending and nothing else: do not add a second action, and do ' +
  'not fall back on buzzing or a tone when the ending is something else. What is being timed should differ from app to ' +
  'app -- different people, different reasons. ' +
  'Reply with JSON only: {"apps": [{"prompt": "...", "family": "...", "title": "...", "label": "...", "preset": "...", "seconds": 0, "need": "..."}]}'

// What the countdown ends with, in the person's own words. This is the axis the rows have to spread along: ask for apps
// by theme instead and the teacher ends nearly all of them by buzzing, because the app differs and the ending does not
// -- the first run of 114 rows put half of them on three functions. The endings are things this phone really has a
// function for (661 intent names and the SDK kits), said as a person would say them, never as a function name: finding
// the function from the person's line is the app's own job, and the row would teach nothing if it were done here.
const ENDINGS = [
  'the phone buzzes', 'the phone plays a tone', 'the torch comes on', 'an event goes into the calendar',
  'a note is written down', 'a text message is sent to someone', 'the dialer opens', 'a settings page opens',
  'the camera takes a photo', 'music starts playing', 'music pauses', 'navigation starts to a place',
  'a task goes on the to-do list', 'an alarm is set', 'a reminder is added', 'the screen brightness changes',
  'do not disturb turns on', 'the ringer volume changes', 'wi-fi turns off', 'bluetooth turns on',
  'the screen starts reading the page aloud', 'a web page opens', 'the gallery opens', 'the translation screen opens',
  'aeroplane mode turns on', 'battery saving turns on', 'the phone starts recording sound', 'the weather screen opens',
  'the screen locks', 'the clock app shows its own timers',
]


function slotValues(app) {
  const spec = fragments().find(f => f.kind === KIND)
  const m = new Map()
  spec.slots.forEach(s => m.set(s.token, s.values[0]))
  spec.contentFields.forEach(c => m.set(c.token, c.fallback))
  spec.listFields.forEach(l => m.set(l.token, expandListRows(undefined, l).text))
  FINISH.forEach((v, k) => m.set(k, v))
  m.set('__TIMER_LABEL_IDX__', app.label)
  m.set('__PRESET_LABEL_IDX__', 'Preset')
  m.set('__PRESETS_IDX__', `{name: ${JSON.stringify(app.preset)}, seconds: ${app.seconds}}`)
  return m
}

function builder(app) {
  const globals = new Map([['__THEME__', 'clean'], ['__HEADER_STYLE__', 'default'],
    ['__BANNER_SECTION__', 'hide'], ['__TITLE__', app.title]])
  return bodies => {
    const extra = holeValues([KIND], bodies)
    const values = slotValues(app)
    extra[0].forEach((v, t) => values.set(t, v))
    return composeProgram([KIND], globals, [values])
  }
}

/** Every target the search offered, so a body that calls something else is caught even if it compiles. */
function offered(lookup) {
  return new Set(Array.from(lookup.matchAll(TARGET), m => m[1]))
}

/** What the phone would show for this request: SectionFill.ets searches with the prompt and formats with lookupText. */
async function lookupFor(prompt) {
  const sdk = await hostLookup.find('find_sdk_function', prompt, false)
  const intent = await hostLookup.find('find_intent_function', prompt, true)
  return lookupText(sdk, intent)
}

/** Drive the composed screen to zero and report the calls it made there. */
function endsWith(source, app, expected) {
  return score(source, {
    steps: [{select: app.label, value: true}, {select: {kind: 'ticker'}, value: app.seconds * 1000}],
    see: ['Time is up'],
    effects: expected,
  })
}

async function ask(app) {
  const lookup = await lookupFor(app.prompt)
  const targets = offered(lookup)
  if (targets.size === 0) return {app, outcome: 'no target found', lookup}
  const build = builder(app)
  const holes = holesOf([KIND], [FINISH])
  if (holes.length !== 1 || holes[0].key !== 'whenFinished1') return {app, outcome: 'hole not asked', lookup}
  const meta = {}
  let asked = 0
  const fill = await fillHoles(app.prompt, [KIND], async (system, user) => {
    asked++
    return deepseek(system, user, 700, {}, meta)
  }, build, [FINISH], lookup)
  const body = fill.bodies.get('whenFinished1')
  if (!body) return {app, outcome: 'default body: ' + fill.note, lookup, asked, meta}

  const called = Array.from(body.matchAll(TARGET), m => m[1])
  if (called.length === 0) return {app, outcome: 'calls nothing', lookup, asked, body, meta}
  const stranger = called.find(t => !targets.has(t))
  if (stranger) return {app, outcome: 'target not offered: ' + stranger, lookup, asked, body, meta}

  // What the body says it does, asserted against what the screen does at zero: same target, same parameters, in order.
  const source = build(fill.bodies)
  const expected = called.map(target => {
    const call = body.slice(body.indexOf('"' + target + '"'))
    const list = call.slice(call.indexOf('['), call.indexOf(']') + 1)
    const parts = Array.from(list.matchAll(/"((?:[^"\\]|\\.)*)"/g), m => JSON.parse('"' + m[1] + '"'))
    const values = {}
    for (let i = 0; i + 1 < parts.length; i += 2) values[parts[i]] = parts[i + 1]
    return Object.keys(values).length ? {target, values} : {target}
  })
  const behavior = endsWith(source, app, expected)
  if (!behavior.pass) return {app, outcome: 'does not fire at zero: ' + behavior.stage + ': ' + behavior.why, lookup, asked, body, meta}

  // Jev reads whether the screen does the need, through the app's own question (AgentCustom.verifyRequest) and its own
  // threshold (undone). Firing a call is not doing the right thing: of v3's three, one asked whether notifications were
  // on instead of setting one, and a fixture that only looks for an effect would have kept it.
  const request = new CustomRequest()
  request.prompt = app.prompt
  request.needs = [app.need]
  const verdict = await jev(verifyRequest(request, source))
  let answered = false
  try { answered = verdict !== null && !!JSON.parse(verdict).answers } catch { answered = false }
  if (verdict !== null && !answered) return {app, outcome: 'Jev: no answer', lookup, asked, body, meta}
  const missing = answered ? undone(request, verdict) : []
  if (missing.length) return {app, outcome: 'Jev: does not do the need', lookup, asked, body, meta}
  const [system, user] = buildHolePrompt(app.prompt, holes, lookup)
  return {app, outcome: 'kept', lookup, asked, body, meta, system, user, targets: called,
    jev: answered, repairs: fill.repairs, programSha: require('node:crypto').createHash('sha256').update(source).digest('hex')}
}

const readJsonl = file => fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)) : []
const appendJsonl = (file, rows) => fs.appendFileSync(file, rows.map(r => JSON.stringify(r) + '\n').join(''))

async function pool(items, worker) {
  const done = []
  let at = 0
  await Promise.all(Array.from({length: Math.min(jobs, items.length)}, async () => {
    while (at < items.length) {
      const mine = at++
      try { done.push(await worker(items[mine])) } catch (e) { done.push({app: items[mine], outcome: 'error: ' + e.message}) }
    }
  }))
  return done
}

/** Re-run compose and the fixture on rows already written, and report what each proves. Never asks anything. */
function verifyRows(file) {
  const rows = readJsonl(file)
  const out = []
  for (const r of rows) {
    const v = r.verification
    const body = JSON.parse(r.messages[2].content).holes.whenFinished1
    const app = {title: v.title, label: v.label, preset: v.preset, seconds: v.seconds}
    const source = builder(app)(new Map([['whenFinished1', body]]))
    const sha = require('node:crypto').createHash('sha256').update(source).digest('hex')
    const expected = v.targets.map(target => {
      const call = body.slice(body.indexOf('"' + target + '"'))
      const list = call.slice(call.indexOf('['), call.indexOf(']') + 1)
      const parts = Array.from(list.matchAll(/"((?:[^"\\]|\\.)*)"/g), m => JSON.parse('"' + m[1] + '"'))
      const values = {}
      for (let i = 0; i + 1 < parts.length; i += 2) values[parts[i]] = parts[i + 1]
      return Object.keys(values).length ? {target, values} : {target}
    })
    const fires = endsWith(source, app, expected)
    // The same body with the call taken out must fail the same fixture, or the fixture proves nothing about the call.
    const idle = endsWith(builder(app)(new Map([['whenFinished1', '  return 0;']])), app, expected)
    // The request must be the one the app builds. The system prompt is rebuilt here and compared exactly; the user
    // message holds the search's own lines, which cannot be reproduced offline, so what is held is that every target
    // the body calls is in them -- the row cannot teach a target it was not shown.
    const [system] = buildHolePrompt(v.prompt, holesOf([KIND], [FINISH]), 'x')
    const user = r.messages[1].content
    out.push({family: v.family, base_sha256: sha, base_sha256_matches: sha === v.base_sha256, targets: v.targets,
      fires: fires.pass, why: fires.pass ? '' : fires.stage + ': ' + fires.why,
      control_fails: !idle.pass, system_matches: r.messages[0].content === system,
      targets_shown: v.targets.every(t => user.includes('"' + t + '"')),
      asks_this_prompt: user.endsWith('\n\nRequest: ' + v.prompt), repairs: v.repairs, jev: v.jev})
  }
  return out
}

async function main() {
  if (verify) {
    const report = verifyRows(verify)
    process.stdout.write(JSON.stringify(report) + '\n')
    const held = ['fires', 'base_sha256_matches', 'control_fails', 'system_matches', 'targets_shown', 'asks_this_prompt']
    const bad = report.filter(r => held.some(k => !r[k]))
    if (bad.length) {
      console.error(`${bad.length} of ${report.length} rows do not verify: ` + bad.slice(0, 3)
        .map(r => r.family + ' (' + (r.why || held.filter(k => !r[k]).join(', ')) + ')').join('; '))
      process.exit(1)
    }
    return
  }
  await hostLookup.ready()
  const appsFile = out + '.apps.jsonl'
  const asksFile = out + '.asks.jsonl'
  let apps = readJsonl(appsFile)
  const named = new Set(apps.map(a => a.family))
  // The endings come round again until there are enough apps: each pass is told the families it has already given for
  // that ending, so the second pass has to reach further than the first.
  for (let round = 0; apps.length < appsWanted && round < ENDINGS.length * 6; round++) {
    const ending = ENDINGS[round % ENDINGS.length]
    const mine = apps.filter(a => a.ending === ending).map(a => a.family)
    const avoid = mine.length ? `\nYou have already given these, so give none of them and nothing like them: ${mine.join(', ')}.` : ''
    const reply = await deepseek(PROPOSE, `When the countdown reaches zero, ${ending}. Give four apps.${avoid}`,
      1600, {json: true, temperature: mine.length ? 1 : 0})
    let proposed = []
    try { proposed = JSON.parse(reply).apps || [] } catch { proposed = [] }
    const fresh = proposed.filter(a => a && typeof a.prompt === 'string' && /^[a-z]+(?:-[a-z]+)+$/.test(a.family || '') &&
      Number.isInteger(a.seconds) && a.seconds >= 30 && a.seconds <= 3600 && typeof a.need === 'string' &&
      typeof a.label === 'string' && a.label.trim() && !apps.some(b => b.family === a.family) && trainName(a.family, named))
      .map(a => {
        const family = trainName(a.family, named)
        named.add(family)
        return {...a, ending, family, label: a.label.trim(), title: (a.title || a.prompt).slice(0, 24)}
      })
    if (fresh.length) { appendJsonl(appsFile, fresh); apps = apps.concat(fresh) }
    console.error(`proposed ${fresh.length} ending in ${ending} (${apps.length}/${appsWanted})`)
  }

  const already = new Set(readJsonl(asksFile).map(a => a.app.family))
  const todo = apps.filter(a => !already.has(a.family)).slice(0, appsWanted)
  console.error(`asking for ${todo.length} bodies, ${already.size} already asked`)
  const results = await pool(todo, ask)
  if (results.length) appendJsonl(asksFile, results)

  const asks = readJsonl(asksFile)
  // At most PER_TARGET rows end in the same function. Without it one function takes the set over -- the first run put
  // 31 of 114 rows on the vibrator -- and the task then teaches one answer many times instead of which answer a request
  // needs. A row over the cap stays in the asks file, so raising the cap costs nothing.
  const seen = new Map()
  const kept = asks.filter(a => a.outcome === 'kept').filter(a => {
    const over = a.targets.some(t => (seen.get(t) || 0) >= PER_TARGET)
    if (!over) a.targets.forEach(t => seen.set(t, (seen.get(t) || 0) + 1))
    return !over
  })
  // The names are settled here too, in one pass, so rows asked for before this rule existed come out right.
  const given = new Set()
  const nameOf = a => { const f = trainName(a.app.family, given); given.add(f); return f }
  const rows = kept.map(a => Object.assign({family: nameOf(a)}, a)).map(a => ({
    messages: [{role: 'system', content: a.system}, {role: 'user', content: a.user},
      {role: 'assistant', content: JSON.stringify({holes: {whenFinished1: a.body}})}],
    metadata: {family: a.family, split: 'train', role: 'language', task: 'catalogue-hole', turn: 'first',
      label: a.family + '-end', hole: 'whenFinished1', source: 'whenFinished-teacher', calls: a.targets.length,
      needs: [a.app.need], teacher: a.meta.model || 'deepseek-flash', usage: a.meta.usage || null,
      repaired: a.repairs > 0 || undefined,
      checks: ['compiled', 'target found', 'fires at zero', ...(a.jev ? ['Jev'] : [])]},
    // Everything the build needs to compose this screen again and run the same fixture, without a teacher or a network:
    // tools/v4-language.py re-verifies every row it takes in, and base_sha256 pins the bytes it must get.
    verification: {family: a.family, prompt: a.app.prompt, need: a.app.need, title: a.app.title,
      label: a.app.label, preset: a.app.preset, seconds: a.app.seconds,
      targets: a.targets, base_sha256: a.programSha, repairs: a.repairs, jev: a.jev === true},
  }))
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r) + '\n').join(''))

  const why = {}
  for (const a of asks) why[a.outcome.split(':')[0]] = (why[a.outcome.split(':')[0]] || 0) + 1
  console.error(`\n${rows.length} kept of ${asks.length} asked -> ${out}` +
    ` (${asks.filter(a => a.outcome === 'kept').length - rows.length} over the cap of ${PER_TARGET} a function,` +
    ` ${seen.size} functions)`)
  console.error('outcomes: ' + JSON.stringify(why))
  console.error(`DeepSeek: ${spent.calls} calls, ${spent.in} in (${spent.cached} cached), ${spent.out} out; Jev: ${spent.jev}`)
}

main().catch(e => { console.error(e); process.exit(1) })
