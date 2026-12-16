#!/usr/bin/env node
// rowMatches: which rows of a list stay visible for the text typed into the filter box beside it. The set has 43 of
// these and eight bodies between them (tools/v4-coverage.py), and the eight say three things: show everything while the
// box is empty, then look for the typed text in the row's name, or in its description, or compare the name to it
// exactly. The hole's own default body does the first and the third of those -- and does them case-sensitively, which
// is the whole of what the 43 rows add: `strings.contains` is indexOf, so the default loses "Coffee" for "cof".
//
// So the task is not redundant; it is narrow. These rows are asked for along an axis of what the person wants the
// filter to do, the way tools/v4-holes.js asks along an axis of what a countdown ends with, and the hole's prompt
// allows only the operators, length(), contains and toLowerCase, so the axis is what those can express: which of the
// row's two texts is searched, whether case is ignored, how much must be typed before anything is hidden, and the
// aliases a particular request asks for by name.
//
// $ARKESTR_API_KEY. No judge is called: what the body does is a fact about the screen, and the fixture reads it.
//
//   node tools/v4-rows.js -o FILE [--apps N] [-j 4] [--per-body 3] [--app HARNESS]
//
// A run goes on where it stopped: FILE.apps.jsonl holds the proposals and FILE.asks.jsonl every body asked for with
// its verdict. FILE itself is rewritten from the accepted asks each time, as rows for tools/v4-language.py.
//
// What a kept row has passed, in this order:
//   default fails the hole's own default body, put in this very screen, fails at least one of the screen's cases.
//                 Without it a row can pass by doing what the host does already, which is what eight bodies over 43
//                 rows looks like. It is checked first because it needs no teacher: a screen the default already
//                 answers is dropped before a body is paid for.
//   compiled      fillHoles' own loop, the phone's: at most two repairs from the compiler, else the default stands.
//   empty shows all   with nothing typed every row is on the screen. The hole's purpose says so in as many words, and
//                 a body that filters an empty query empties the screen the moment it is drawn.
//   filters       for each thing the person would type, the rows that should stay are on the screen and the rows that
//                 should go are not. Typed into the real filter box, read off the real screen.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const zlib = require('node:zlib')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const out = option('-o', '')
const appsWanted = Number(option('--apps', '60'))
const jobs = Number(option('-j', '4'))
// How many rows may carry the same body. The defect being fixed is repetition, so this is the rule that fixes it; it is
// a cap and not a ban because one behaviour taught on a single screen is brittle and two different lists can honestly
// want the same two lines; forcing a difference past that would only buy cosmetic variety. The bodies the set already
// carries count towards it, so a body it has nine of gets no tenth.
const PER_BODY = Number(option('--per-body', '6'))
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-v3-data', 'tools', 'vera-harness')))
const verify = option('--verify', '')
if (!out && !verify) { console.error('usage: v4-rows.js -o FILE | --verify FILE'); process.exit(2) }
if (!verify && !process.env.ARKESTR_API_KEY) { console.error('set ARKESTR_API_KEY (set -a; . .env; set +a)'); process.exit(2) }

const {loadVera} = require(path.join(harness, 'source-loader'))
console.info = () => {}
const {fragments} = loadVera('VeraTemplates')
const {expandListRows} = loadVera('VeraTemplateContent')
const {composeProgram} = loadVera('VeraSectionCompose')
const {holesOf, holeValues, fillHoles, buildHolePrompt} = loadVera('VeraHoles')
const {createBehavior} = require('../eval/one-shot-behavior')
const score = createBehavior(loadVera)
const {deepseek, spent} = require('./teacher')

// A family belongs to one side of the splits by the hash of its own name and everything v4 adds is train; the name is
// chosen here for the same reason tools/v4-holes.js chooses it, and never for a family that already exists.
const inTrain = family => parseInt(crypto.createHash('sha256').update(family).digest('hex').slice(0, 8), 16) % 1000 < 800
const splitsFile = path.join(root, 'data', 'v4', 'splits.json')
const taken = new Set(fs.existsSync(splitsFile) ? Object.keys(JSON.parse(fs.readFileSync(splitsFile, 'utf8'))) : [])
const trainName = (family, used = new Set()) => [family, family + '-list', family + '-picker', family + '-chooser',
  family + '-finder', family + '-shelf'].find(f => inTrain(f) && !taken.has(f) && !used.has(f))

// The box above, the list below: the hole belongs to master_list and is asked only when a filter_box is on the screen
// with it (HoleSpec.when), which is also the only way the list has a query to read.
const KINDS = ['filter_box', 'master_list']
const HOLE = 'rowMatches2'

const PROPOSE = 'You plan small phone screens, each a list of things with a box above it to narrow the list down. You ' +
  'are given how the person wants the box to behave, and you invent screens for people who would want exactly that. ' +
  'For each screen give: "prompt", the one line the person typed, in plain English, no app name, which says both what ' +
  'the list is of and how the narrowing should behave; "family", two or three lowercase words joined by hyphens naming ' +
  'the subject, not the word list; "title", two or three words for the screen (at most 24 characters); "filter_label", ' +
  'what the box says (1-2 words, at most 16 characters); "items", five to eight things in the list, each ["name", ' +
  '"description"] where the name is at most 28 characters and the description one or two sentences; and "cases", two ' +
  'or three things the person would really type, each {"query": "...", "keep": ["name", ...]} naming exactly which of ' +
  'the items must still be on the screen for that text. Every case must keep at least one item and drop at least one. ' +
  'Make the cases decide the behaviour: if case is to be ignored, type it in a different case from the name; if only ' +
  'the name is searched, type a word that is in a description and keep nothing for it. ' +
  'The prompt itself must carry whatever only this screen can know. Where the behaviour turns on a particular word, a ' +
  'code or the name of a group, the prompt has to say that word and what typing it should bring up, in the person\'s ' +
  'own plain words -- the function is written from the prompt alone, by someone who never sees the list, so a rule ' +
  'the prompt does not state cannot be written and the screen will not do it. ' +
  'No name may contain another name, and no name may contain the title or the box label. ' +
  'Different people, different subjects, naming real things. ' +
  'Reply with JSON only: {"screens": [{"prompt": "...", "family": "...", "title": "...", "filter_label": "...", ' +
  '"items": [["...", "..."]], "cases": [{"query": "...", "keep": ["..."]}]}]}'

// What the person wants the box to do, in their own words. This is the axis, and it is bounded by what the hole's
// prompt allows -- the operators, length(), contains and toLowerCase -- so there is no splitting a typed phrase into
// words and no matching from the start of a name. An alias is the one rule here that is about this request and no
// other, and the one the default body cannot approach.
const RULES = [
  'the box searches the names and the descriptions, in any mixture of capitals and small letters',
  'the box searches only the names, not the descriptions, in any mixture of capitals and small letters',
  'the box searches only the descriptions, not the names',
  'the name has to be exactly what was typed, not merely contain it, whatever case is typed',
  'nothing is hidden until at least two letters have been typed',
  'nothing is hidden until at least three letters have been typed',
  'one particular word the person names brings up the things their descriptions call something else',
  'a short code the person names stands for one of the things in the list',
  'the box finds a thing by a word in its description when that word is not in its name',
  'typing the name of a group the person names brings up every thing in that group',
]

function slotValues(app) {
  return KINDS.map(kind => {
    const spec = fragments().find(f => f.kind === kind)
    const m = new Map()
    spec.slots.forEach(s => m.set(s.token, s.values[0]))
    spec.contentFields.forEach(c => m.set(c.token, c.fallback))
    spec.listFields.forEach(l => m.set(l.token, expandListRows(undefined, l).text))
    if (kind === 'filter_box') m.set('__FILTER_LABEL_IDX__', app.filter_label)
    if (kind === 'master_list') {
      const items = spec.listFields.find(l => l.key === 'items')
      m.set(items.token, expandListRows(app.items, items).text)
    }
    return m
  })
}

function builder(app) {
  const globals = new Map([['__THEME__', 'clean'], ['__HEADER_STYLE__', 'default'],
    ['__BANNER_SECTION__', 'hide'], ['__TITLE__', app.title]])
  // fillHoles hands its builder the whole map of bodies, which is what the phone's own composer takes.
  return bodies => {
    const extra = holeValues(KINDS, bodies)
    const values = slotValues(app)
    extra.forEach((m, i) => m.forEach((v, t) => values[i].set(t, v)))
    return composeProgram(KINDS, globals, values)
  }
}

const oneBody = body => new Map([[HOLE, body]])

const names = app => app.items.map(i => i[0])

/**
 * What the screen must do, read off the screen itself: nothing typed shows every name, and each thing the person types
 * leaves exactly the names that should survive it. `notSee` is a search for the text anywhere on the screen, which is
 * why a name that contains another name is refused at the proposal: "Tea" would be found inside "Tea cake".
 */
function cases(app) {
  const all = names(app)
  return [{steps: [], see: all, notSee: []},
    ...app.cases.map(c => ({steps: [{select: app.filter_label, value: c.query}],
      see: c.keep, notSee: all.filter(n => !c.keep.includes(n))}))]
}

function filters(source, app) {
  for (const [i, fixture] of cases(app).entries()) {
    const got = score(source, fixture)
    if (!got.pass) return {pass: false, why: (i === 0 ? 'nothing typed: ' : `"${app.cases[i - 1].query}": `) + got.stage + ': ' + got.why}
  }
  return {pass: true, why: ''}
}

/** The hole's own default body, which is what a kept row has to beat. */
function defaultBody() {
  return fragments().find(f => f.kind === 'master_list').holes.find(h => h.key === 'rowMatches').defaultBody
}

/**
 * A body with a branch that fires at one typed length and nowhere else. Two of the run's bodies did this -- one said
 * `if (query.length() === 2 ...)` and then returned, word for word, what the line below it returns anyway -- and they
 * passed because the branch changes nothing and the cases never typed a third letter. The fixture proves the cases,
 * not the rule, so this one pattern is refused on sight: a filter that behaves differently at exactly N characters is
 * not something anybody asks for. "Nothing until N letters" is `< N`, and the empty box is `=== 0`; both stay.
 */
function atOneLength(body) {
  const at = /query\.length\(\)\s*===\s*([1-9]\d*)/.exec(body)
  return at ? 'query.length() === ' + at[1] : ''
}

/** A proposal only becomes a screen if its own names let the screen be read: see cases(). */
function usable(app) {
  const all = names(app)
  const words = [app.title, app.filter_label]
  if (new Set(all.map(n => n.toLowerCase())).size !== all.length) return 'two items share a name'
  for (const a of all) {
    for (const b of all) if (a !== b && b.toLowerCase().includes(a.toLowerCase())) return `"${a}" is inside "${b}"`
    for (const w of words) if (a.toLowerCase().includes(w.toLowerCase()) || w.toLowerCase().includes(a.toLowerCase())) return `"${a}" and "${w}" overlap`
  }
  for (const c of app.cases) {
    if (!c.keep.length || c.keep.length === all.length) return 'a case keeps everything or nothing'
    if (c.keep.some(k => !all.includes(k))) return 'a case keeps a name that is not in the list'
    if (!c.query.trim()) return 'a case types nothing'
  }
  return ''
}

async function ask(app) {
  const build = builder(app)
  const holes = holesOf(KINDS, slotValues(app))
  if (holes.length !== 1 || holes[0].key !== HOLE) return {app, outcome: 'hole not asked'}
  // The control comes first, before a body is paid for: if the hole's own default already does everything the cases
  // ask, no body can earn its place in the set, and asking for one would only buy back what the host does already.
  const idle = filters(build(oneBody(defaultBody())), app)
  if (idle.pass) return {app, outcome: 'the default body passes too'}

  const meta = {}
  const fill = await fillHoles(app.prompt, KINDS, async (system, user) => deepseek(system, user, 700, {}, meta),
    build, slotValues(app))
  const body = fill.bodies.get(HOLE)
  if (!body) return {app, outcome: 'default body: ' + fill.note, meta}

  const source = build(fill.bodies)
  const behavior = filters(source, app)
  if (!behavior.pass) return {app, outcome: 'does not filter: ' + behavior.why, body, meta}
  const noise = atOneLength(body)
  if (noise) return {app, outcome: 'fires at one typed length: ' + noise, body, meta}

  const [system, user] = buildHolePrompt(app.prompt, holes)
  return {app, outcome: 'kept', body, meta, system, user, repairs: fill.repairs,
    beats: idle.why, programSha: crypto.createHash('sha256').update(source).digest('hex')}
}

const readJsonl = file => fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)) : []
const appendJsonl = (file, rows) => fs.appendFileSync(file, rows.map(r => JSON.stringify(r) + '\n').join(''))
// Two bodies count as the same when only their spelling differs. Whitespace is one such difference; the other, and the
// only other one the set actually shows, is how the empty box is tested -- `query === ""` and `query.length() === 0`
// are the same test, and six of the eight bodies in hand differ from one another by no more than that. A real
// difference, `query.length() < 2`, is left alone: it says something else about when the filter starts.
const flat = body => body.split(/\s+/).join(' ').trim()
  .replace(/query\.length\(\) === 0|query === ""/g, 'EMPTY')

/** The bodies the set already carries, so a new row is not a forty-fourth copy of one of the eight. */
function bodiesInTrain() {
  const file = path.join(root, 'data', 'v4', 'language', 'train.jsonl.gz')
  const seen = new Map()
  if (!fs.existsSync(file)) return seen
  for (const line of zlib.gunzipSync(fs.readFileSync(file)).toString().split('\n').filter(Boolean)) {
    const row = JSON.parse(line)
    if (row.metadata.task !== 'catalogue-hole') continue
    let holes = null
    try { holes = JSON.parse(row.messages[row.messages.length - 1].content).holes } catch { holes = null }
    for (const [key, body] of Object.entries(holes || {})) {
      if (key.startsWith('rowMatches')) seen.set(flat(body), (seen.get(flat(body)) || 0) + 1)
    }
  }
  return seen
}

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

/** Re-run compose and every fixture on rows already written, and report what each proves. Never asks anything. */
function verifyRows(file) {
  const out = []
  for (const r of readJsonl(file)) {
    const v = r.verification
    const body = JSON.parse(r.messages[r.messages.length - 1].content).holes[HOLE]
    const app = {title: v.title, filter_label: v.filter_label, items: v.items, cases: v.cases}
    const source = builder(app)(oneBody(body))
    const sha = crypto.createHash('sha256').update(source).digest('hex')
    const got = filters(source, app)
    const idle = filters(builder(app)(oneBody(defaultBody())), app)
    const [system, user] = buildHolePrompt(v.prompt, holesOf(KINDS, slotValues(app)))
    out.push({family: v.family, base_sha256: sha, base_sha256_matches: sha === v.base_sha256,
      filters: got.pass, why: got.pass ? '' : got.why, control_fails: !idle.pass, every_length: !atOneLength(body),
      system_matches: r.messages[0].content === system, user_matches: r.messages[1].content === user,
      cases: app.cases.length, repairs: v.repairs})
  }
  return out
}

async function main() {
  if (verify) {
    const report = verifyRows(verify)
    process.stdout.write(JSON.stringify(report) + '\n')
    const held = ['filters', 'base_sha256_matches', 'control_fails', 'system_matches', 'user_matches', 'every_length']
    const bad = report.filter(r => held.some(k => !r[k]))
    if (bad.length) {
      console.error(`${bad.length} of ${report.length} rows do not verify: ` + bad.slice(0, 3)
        .map(r => r.family + ' (' + (r.why || held.filter(k => !r[k]).join(', ')) + ')').join('; '))
      process.exit(1)
    }
    return
  }

  const appsFile = out + '.apps.jsonl'
  const asksFile = out + '.asks.jsonl'
  let apps = readJsonl(appsFile)
  const named = new Set(apps.map(a => a.family))
  for (let round = 0; apps.length < appsWanted && round < RULES.length * 8; round++) {
    const rule = RULES[round % RULES.length]
    const mine = apps.filter(a => a.rule === rule).map(a => a.family)
    const avoid = mine.length ? `\nYou have already given these, so give none of them and nothing like them: ${mine.join(', ')}.` : ''
    const reply = await deepseek(PROPOSE, `The person wants this: ${rule}. Give three screens.${avoid}`,
      2200, {json: true, temperature: mine.length ? 1 : 0})
    let proposed = []
    try { proposed = JSON.parse(reply).screens || [] } catch { proposed = [] }
    const fresh = []
    for (const one of proposed) {
      if (!one || typeof one.prompt !== 'string' || !/^[a-z]+(?:-[a-z]+)+$/.test(one.family || '')) continue
      if (!Array.isArray(one.items) || one.items.length < 3 || one.items.length > 8) continue
      if (!one.items.every(i => Array.isArray(i) && typeof i[0] === 'string' && typeof i[1] === 'string' && i[0].trim())) continue
      if (!Array.isArray(one.cases) || !one.cases.length) continue
      if (!one.cases.every(c => c && typeof c.query === 'string' && Array.isArray(c.keep) && c.keep.every(k => typeof k === 'string'))) continue
      const family = trainName(one.family, named)
      if (!family || apps.some(a => a.family === family)) continue
      const app = {...one, rule, family, title: String(one.title || one.prompt).slice(0, 24),
        filter_label: String(one.filter_label || 'Filter').slice(0, 16)}
      const why = usable(app)
      if (why) { console.error(`  dropped ${family}: ${why}`); continue }
      named.add(family)
      fresh.push(app)
    }
    if (fresh.length) { appendJsonl(appsFile, fresh); apps = apps.concat(fresh) }
    console.error(`proposed ${fresh.length} for "${rule}" (${apps.length}/${appsWanted})`)
  }

  const already = new Set(readJsonl(asksFile).map(a => a.app.family))
  const todo = apps.filter(a => !already.has(a.family)).slice(0, appsWanted)
  console.error(`asking for ${todo.length} bodies, ${already.size} already asked`)
  const results = await pool(todo, ask)
  if (results.length) appendJsonl(asksFile, results)

  const asks = readJsonl(asksFile)
  const seen = bodiesInTrain()
  // Judged again here, not only where the body arrived, so that asks made before a rule existed are held to it too.
  const kept = asks.filter(a => a.outcome === 'kept' && !atOneLength(a.body)).filter(a => {
    const n = seen.get(flat(a.body)) || 0
    if (n >= PER_BODY) return false
    seen.set(flat(a.body), n + 1)
    return true
  })
  const given = new Set()
  const nameOf = a => { const f = trainName(a.app.family, given); given.add(f); return f }
  const rows = kept.map(a => Object.assign({family: nameOf(a)}, a)).map(a => ({
    messages: [{role: 'system', content: a.system}, {role: 'user', content: a.user},
      {role: 'assistant', content: JSON.stringify({holes: {[HOLE]: a.body}})}],
    metadata: {family: a.family, split: 'train', role: 'language', task: 'catalogue-hole', turn: 'first',
      label: a.family + '-filter', hole: HOLE, source: 'rowMatches-teacher', calls: 0,
      needs: [a.app.rule], teacher: a.meta.model || 'deepseek-flash', usage: a.meta.usage || null,
      repaired: a.repairs > 0 || undefined,
      checks: ['compiled', 'empty shows all', 'filters', 'default fails', 'every typed length']},
    verification: {family: a.family, prompt: a.app.prompt, rule: a.app.rule, title: a.app.title,
      filter_label: a.app.filter_label, items: a.app.items, cases: a.app.cases,
      base_sha256: a.programSha, repairs: a.repairs, beats: a.beats},
  }))
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r) + '\n').join(''))

  const why = {}
  for (const a of asks) why[a.outcome.split(':')[0]] = (why[a.outcome.split(':')[0]] || 0) + 1
  const distinct = new Set(rows.map(r => flat(JSON.parse(r.messages[2].content).holes[HOLE])))
  console.error(`\n${rows.length} kept of ${asks.length} asked -> ${out}` +
    ` (${asks.filter(a => a.outcome === 'kept').length - rows.length} over the cap of ${PER_BODY} a body,` +
    ` ${distinct.size} distinct bodies)`)
  console.error('outcomes: ' + JSON.stringify(why))
  console.error(`DeepSeek: ${spent.calls} calls, ${spent.in} in (${spent.cached} cached), ${spent.out} out`)
}

main().catch(e => { console.error(e); process.exit(1) })
