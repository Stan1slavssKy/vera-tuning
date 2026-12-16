#!/usr/bin/env node
// catalogue-content: the display text of a screen's sections -- its title, the labels on its controls, the records in
// its tables. data/v4 has 550 such rows and every one of them carries the same two checks, "json read" and "lists in
// shape": whether the answer parsed and whether its lists had the right number of columns. Nothing checks that the text
// reaches the screen, and nothing checks that it answers the request. The first row of the set shows what that costs --
// asked for the Beaufort scale, 0 to 12, it gives eight rows and stops at "Near gale", and is kept as a right answer.
//
// This writes rows with three more checks, and aims them where the set is empty: of the 88 fields the app asks for, 23
// are never filled by any row, 24 more by ten rows or fewer, and 95% of the rows ask for one section although the app
// fills a whole screen in one call (tools/v4-coverage.py).
//
// A kept row has passed:
//   json read       the answer parsed, as before.
//   on the screen   the composed screen really shows the title and every list that was written. Not a formality: a
//                   field over its length is cut at a word (cutAtWord) and a list of the wrong shape is replaced by the
//                   template's own fallback rows, both without a word to the caller.
// Nothing checks that the text is faithful to the request -- that the screen's own words make clear what was asked
// for. Jev was tried for it and taken out: shown the composed program it refused answers that were right, and shown the
// text it answered the same screen differently either side of the middle (0.48 on one it had refused, 0.48 on one it had
// kept), so there was no verdict worth keeping. It judges an action well, which is why tools/v4-holes.js does gate on
// it, and that is a different question from whether a screen's words say the right thing. This is the gap in the set.
// A row carries, rather than hiding, `capped`: a list the model filled to the template's maximum, where the request may
// well have named more than fits. That is the Beaufort case, and it is the template's limit and not a wrong answer, so
// it is recorded and not refused.
//
// `--audit FILE` holds the rows this tool did not write to the same checks. The 550 rows data/v3 brought were kept on
// the first two alone, and they carry no record of which blocks they were written for, so the audit proves that first:
// it tries every set of blocks whose keys could account for the answer and keeps the one whose request the app rebuilds
// exactly as the row stores it. A row whose second block put nothing in the answer leaves nothing to try and is
// reported unreconstructed, not guessed at. The build runs this over the baseline's own rows and acts on the verdict.
//
// Keys: set -a; . .env; set +a  (ARKESTR_API_KEY for the teacher; no judge is called).
// Checked offline afterwards, and at every build, by `--verify FILE`.

const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const out = option('-o', '')
const wanted = Number(option('--screens', '40'))
const jobs = Number(option('-j', '4'))
// Requests per proposal call: one call per screen would take longer than asking for all the text.
const PER_CALL = Number(option('--per-call', '4'))
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-v3-data', 'tools', 'vera-harness')))
const verify = option('--verify', '')
const audit = option('--audit', '')
if (!out && !verify && !audit) { console.error('usage: v4-content.js -o FILE | --verify FILE | --audit FILE'); process.exit(2) }
if (!verify && !audit && !process.env.ARKESTR_API_KEY) { console.error('set ARKESTR_API_KEY (set -a; . .env; set +a)'); process.exit(2) }

const {loadVera} = require(path.join(harness, 'source-loader'))
console.info = () => {}
const {fragments} = loadVera('VeraTemplates')
const {fillSectionsContent, expandListRows} = loadVera('VeraTemplateContent')
const {composeProgram} = loadVera('VeraSectionCompose')
const {createBehavior} = require('../eval/one-shot-behavior')
const score = createBehavior(loadVera)
const {deepseek, spent} = require('./teacher')

// A family belongs to a split by the hash of its name and everything v4 adds is train; see tools/v4-holes.js.
const inTrain = family => parseInt(crypto.createHash('sha256').update(family).digest('hex').slice(0, 8), 16) % 1000 < 800
const splitsFile = path.join(root, 'data', 'v4', 'splits.json')
const assigned = new Set(fs.existsSync(splitsFile) ? Object.keys(JSON.parse(fs.readFileSync(splitsFile, 'utf8'))) : [])
const trainName = (family, used = new Set()) => [family, family + '-screen', family + '-view', family + '-page',
  family + '-board', family + '-card'].find(f => inTrain(f) && !assigned.has(f) && !used.has(f))

const PROPOSE = 'You are given the blocks a phone screen is built from, each with the text fields it needs filled. ' +
  'Invent the person who would ask for exactly this screen. Give: "prompt", the one line they typed, in plain English, ' +
  'no app name, naming the real things the screen is about -- the actual categories, places, people or amounts, so ' +
  'that there is something definite to write into the fields; "family", two or three lowercase words joined by ' +
  'hyphens naming the subject; and "need", one sentence saying what the screen\'s text must make clear for the ' +
  'request to be answered. The request must suit every block it is given, and must not ask for a block it was not ' +
  'given. The need is about the text of the whole screen -- its title, the line under the title and its labels ' +
  'together -- and never about one field on its own: a sixteen-character label cannot name a cuisine, a city and an ' +
  'opening time, and does not have to, because the title above it already says them. Ask of the screen only what it ' +
  'has the fields to say. ' +
  'Different people, different reasons, each naming different real things. ' +
  'Reply with JSON only: {"requests": [{"prompt": "...", "family": "...", "need": "..."}]}'

/** Every text field the app asks for, by block: its key, what it is for, and how long it may be. */
function textFields() {
  const by = new Map()
  for (const spec of fragments()) {
    const fields = [
      ...(spec.contentFields || []).map(f => ({key: f.key, hint: f.hint, max: f.maxLength})),
      ...(spec.listFields || []).map(f => ({key: f.key, max: 0,
        hint: `a list of ${f.minRows} to ${f.maxRows} rows, ` + f.columnHints.join(' | ')})),
    ]
    if (fields.length) by.set(spec.kind, fields)
  }
  return by
}

/** The slots and defaults a composed screen needs, before the written text is put over them. */
function baseValues(kinds) {
  return kinds.map(kind => {
    const spec = fragments().find(f => f.kind === kind)
    const m = new Map()
    spec.slots.forEach(s => m.set(s.token, s.values[0]))
    spec.contentFields.forEach(c => m.set(c.token, c.fallback))
    spec.listFields.forEach(l => m.set(l.token, expandListRows(undefined, l).text))
    return m
  })
}

/** The screen as the app would compose it from what was written. */
function compose(kinds, filled) {
  const globals = new Map([['__THEME__', 'clean'], ['__HEADER_STYLE__', 'default'], ['__BANNER_SECTION__', 'hide']])
  for (const [token, value] of filled.globalValues) globals.set(token, value)
  const values = baseValues(kinds)
  filled.instanceValues.forEach((m, i) => m.forEach((v, t) => values[i].set(t, v)))
  return composeProgram(kinds, globals, values)
}

const cellsOf = text => Array.from(text.matchAll(/"((?:[^"\\]|\\.)*)"/g), m => JSON.parse('"' + m[1] + '"'))
  .filter(c => c.trim())

/**
 * The text fields the app shortened to make them fit (cutAtWord), which its own note does not say: the note calls a
 * field "filled" whether or not what was written survived. A row where the answer overshot the length and was cut would
 * teach overshooting, so it is refused rather than kept with the stump.
 */
function cutFields(kinds, filled, raw) {
  const cut = []
  const check = (token, key, max, value) => {
    const written = raw[key]
    if (typeof written !== 'string' || !written.trim()) return
    if (value !== undefined && value !== written.trim() && written.trim().length > max) cut.push(key)
  }
  for (const [key, token] of [['title', '__TITLE__'], ['eyebrow', '__EYEBROW__'], ['supporting', '__SUPPORTING__']]) {
    check(token, key, SHARED_MAX[key], filled.globalValues.get(token))
  }
  kinds.forEach((kind, i) => {
    const spec = fragments().find(f => f.kind === kind)
    for (const field of spec.contentFields || []) {
      if (field.numeric) continue
      check(field.token, `section${i + 1}_${field.key}`, field.maxLength, filled.instanceValues[i].get(field.token))
    }
  })
  return cut
}
const SHARED_MAX = {title: 24, eyebrow: 24, supporting: 60}

/** Lists the model filled right up to the template's maximum, where the request may have named more. */
function cappedLists(kinds, raw) {
  const at = {}
  kinds.forEach((kind, i) => {
    const spec = fragments().find(f => f.kind === kind)
    for (const list of spec.listFields || []) {
      const given = raw[`section${i + 1}_${list.key}`]
      if (Array.isArray(given) && given.length >= list.maxRows) at[`section${i + 1}_${list.key}`] = list.maxRows
    }
  })
  return at
}

/**
 * The sets of blocks to ask about, in order. First every block on its own, rarest field first, so a field no row has
 * ever filled is reached before anything else; then pairs and triples, because the app fills a whole screen in one call
 * and 95% of the rows in hand ask for one block. A pair puts a rare block beside a common one, which is what a real
 * screen looks like.
 */
function askOrder(byKind) {
  const kinds = Array.from(byKind.keys())
  const seen = new Map()
  const file = path.join(root, 'data', 'v4', 'language', 'train.jsonl.gz')
  if (fs.existsSync(file)) {
    const rows = require('node:zlib').gunzipSync(fs.readFileSync(file)).toString().split('\n').filter(Boolean)
    for (const line of rows) {
      const row = JSON.parse(line)
      if (row.metadata.task !== 'catalogue-content') continue
      try {
        for (const key of Object.keys(JSON.parse(row.messages[2].content))) {
          const bare = key.replace(/^section\d+_/, '')
          seen.set(bare, (seen.get(bare) || 0) + 1)
        }
      } catch { /* a row whose answer does not parse teaches no field */ }
    }
  }
  // A block is as thin as its thinnest field: one field never filled is a block the model has not been shown.
  const thinness = kind => Math.min(...byKind.get(kind).map(f => seen.get(f.key) || 0))
  const byThinness = kinds.slice().sort((a, b) => thinness(a) - thinness(b) || a.localeCompare(b))
  const order = byThinness.map(k => [k])
  const common = byThinness.slice().reverse()
  byThinness.forEach((kind, i) => order.push([kind, common[i % common.length]].filter((v, j, all) => all.indexOf(v) === j)))
  byThinness.forEach((kind, i) => {
    const set = [kind, common[i % common.length], common[(i + 7) % common.length]].filter((v, j, all) => all.indexOf(v) === j)
    if (set.length === 3) order.push(set)
  })
  return order
}

async function ask(screen) {
  const {kinds} = screen
  const meta = {}
  let askedSystem = null
  let askedUser = null
  let answer = null
  const filled = await fillSectionsContent(kinds, screen.prompt, 'deepseek', '', async (system, user, budget) => {
    askedSystem = system
    askedUser = user
    answer = await deepseek(system, user, budget, {}, meta)
    return answer
  })
  if (answer === null) return {screen, outcome: 'no answer', meta}
  let raw = null
  try { raw = JSON.parse(answer.slice(answer.indexOf('{'), answer.lastIndexOf('}') + 1)) } catch { raw = null }
  if (raw === null) return {screen, outcome: 'bad json', meta, answer}
  // The app's own note says, field by field, what it took and what it fell back on.
  if (/=default\(/.test(filled.note)) return {screen, outcome: 'a list fell back: ' + filled.note, meta, answer}
  if (/\(short\)/.test(filled.note)) return {screen, outcome: 'a list came up short: ' + filled.note, meta, answer}

  const cut = cutFields(kinds, filled, raw)
  if (cut.length) return {screen, outcome: 'cut to fit: ' + cut.join(' '), meta, answer, note: filled.note}

  // The screen is composed and its heading looked for: a row whose screen does not build, or does not carry the title
  // that was written, is no use whatever its fields say.
  const source = compose(kinds, filled)
  const title = filled.globalValues.get('__TITLE__')
  const shown = score(source, {steps: [], see: title ? [title] : []})
  if (!shown.pass) return {screen, outcome: 'not on the screen: ' + shown.why, meta, answer, note: filled.note}

  return {screen, outcome: 'kept', meta, answer, system: askedSystem, user: askedUser, note: filled.note,
    capped: cappedLists(kinds, raw),
    programSha: crypto.createHash('sha256').update(source).digest('hex')}
}

const readJsonl = file => fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)) : []
const appendJsonl = (file, rows) => fs.appendFileSync(file, rows.map(r => JSON.stringify(r) + '\n').join(''))

async function pool(items, worker) {
  const done = []
  let at = 0
  await Promise.all(Array.from({length: Math.min(jobs, items.length)}, async () => {
    while (at < items.length) {
      const mine = at++
      try { done.push(await worker(items[mine])) } catch (e) { done.push({screen: items[mine], outcome: 'error: ' + e.message}) }
    }
  }))
  return done
}

/** Re-run the app's reader, the composition and the screen check on rows already written. Asks nothing. */
async function verifyRows(file) {
  const out = []
  for (const r of readJsonl(file)) {
    const v = r.verification
    const answer = r.messages[2].content
    let raw = null
    try { raw = JSON.parse(answer) } catch { raw = null }
    // The answer goes through the app's own reader again, so what is checked is the values the app would really use.
    const filled = await fillSectionsContent(v.kinds, v.prompt, 'deepseek', '', async () => answer)
    const source = compose(v.kinds, filled)
    const sha = crypto.createHash('sha256').update(source).digest('hex')
    const title = filled.globalValues.get('__TITLE__')
    const shown = score(source, {steps: [], see: title ? [title] : []})
    out.push({family: v.family, base_sha256_matches: sha === v.base_sha256,
      not_cut: raw !== null && cutFields(v.kinds, filled, raw).length === 0,
      on_screen: shown.pass, why: shown.pass ? '' : shown.why,
      note_matches: filled.note === v.note, fell_back: /=default\(|\(short\)/.test(filled.note),
      read: raw !== null && Object.keys(raw).length > 0,
      capped_matches: JSON.stringify(cappedLists(v.kinds, raw || {})) === JSON.stringify(v.capped),
      capped: v.capped})
  }
  return out
}

/** The text keys each block asks for, used to narrow which blocks a row that carries no record of them was written for. */
function blockKeys() {
  const by = new Map()
  for (const spec of fragments()) {
    const keys = new Set([...(spec.contentFields || []).map(c => c.key), ...(spec.listFields || []).map(l => l.key)])
    if (keys.size) by.set(spec.kind, keys)
  }
  return by
}

/**
 * Which blocks a row was written for, proved rather than guessed. The 550 rows data/v3 brought carry no record of it,
 * and the key alone does not say: `items` belongs to checklist, master_list and due_items alike. So every set of blocks
 * whose keys could account for the answer is tried, and the one kept is the set whose request the app rebuilds exactly
 * as the row stores it. A screen whose second block put nothing in the answer leaves no trace to try, and such a row is
 * reported unreconstructed rather than guessed at.
 */
async function kindsOf(row, answer, raw) {
  const perSection = new Map()
  for (const key of Object.keys(raw)) {
    const at = /^section(\d+)_(.+)$/.exec(key)
    if (!at) continue
    if (!perSection.has(Number(at[1]))) perSection.set(Number(at[1]), new Set())
    perSection.get(Number(at[1])).add(at[2])
  }
  const keys = blockKeys()
  const candidates = Array.from(perSection.keys()).sort((a, b) => a - b)
    .map(i => Array.from(keys).filter(([, has]) => Array.from(perSection.get(i)).every(k => has.has(k))).map(([kind]) => kind))
  if (candidates.some(c => !c.length)) return null
  let tuples = [[]]
  for (const choice of candidates) tuples = tuples.flatMap(t => choice.map(k => [...t, k]))
  if (tuples.length > 256) return null
  for (const kinds of tuples) {
    let asked = null
    await fillSectionsContent(kinds, 'probe', 'deepseek', '', async system => { asked = system; return answer })
    if (asked === row.messages[0].content) return kinds
  }
  return null
}

/**
 * Hold rows this tool did not write to the checks it writes under. data/v3's 550 catalogue-content rows were kept on
 * "json read" and "lists in shape" alone, so a row whose field the app cut to fit is in the set as a right answer, and
 * so is a list stopped at the template's maximum with no mark on it. Asks nothing and reads no key: the answer is
 * replayed through the app's own reader, so the verdict is a fact about the row and the same at every build.
 */
async function auditRows(file) {
  const out = []
  for (const row of readJsonl(file)) {
    const m = row.metadata
    const answer = row.messages[row.messages.length - 1].content
    const seen = {label: m.label, family: m.family, capped: {}, kinds: [], reasons: []}
    let raw = null
    try { raw = JSON.parse(answer) } catch { raw = null }
    if (raw === null || typeof raw !== 'object') { out.push({...seen, verdict: 'drop', reasons: ['the answer does not parse']}); continue }
    const kinds = await kindsOf(row, answer, raw)
    if (kinds === null) { out.push({...seen, verdict: 'unreconstructed'}); continue }
    seen.kinds = kinds
    const filled = await fillSectionsContent(kinds, 'probe', 'deepseek', '', async () => answer)
    if (/=default\(/.test(filled.note)) seen.reasons.push('a list fell back: ' + filled.note)
    if (/\(short\)/.test(filled.note)) seen.reasons.push('a list came up short: ' + filled.note)
    const cut = cutFields(kinds, filled, raw)
    if (cut.length) seen.reasons.push('cut to fit: ' + cut.join(' '))
    try {
      const title = filled.globalValues.get('__TITLE__')
      const shown = score(compose(kinds, filled), {steps: [], see: title ? [title] : []})
      if (!shown.pass) seen.reasons.push('not on the screen: ' + shown.why)
    } catch (e) { seen.reasons.push('the screen does not build: ' + e.message) }
    seen.capped = cappedLists(kinds, raw)
    out.push({...seen, verdict: seen.reasons.length ? 'drop' : 'keep'})
  }
  return out
}

async function main() {
  if (audit) {
    const report = await auditRows(audit)
    process.stdout.write(JSON.stringify(report) + '\n')
    const by = {}
    for (const r of report) by[r.verdict] = (by[r.verdict] || 0) + 1
    console.error('audited ' + report.length + ': ' + JSON.stringify(by) +
      ', capped ' + report.filter(r => Object.keys(r.capped).length).length)
    return
  }
  if (verify) {
    const report = await verifyRows(verify)
    process.stdout.write(JSON.stringify(report) + '\n')
    const held = ['base_sha256_matches', 'on_screen', 'note_matches', 'read', 'capped_matches', 'not_cut']
    const bad = report.filter(r => held.some(k => !r[k]) || r.fell_back)
    if (bad.length) {
      console.error(`${bad.length} of ${report.length} rows do not verify: ` + bad.slice(0, 3)
        .map(r => r.family + ' (' + (r.why || held.filter(k => !r[k]).join(', ') || 'fell back') + ')').join('; '))
      process.exit(1)
    }
    return
  }

  const screensFile = out + '.screens.jsonl'
  const asksFile = out + '.asks.jsonl'
  let screens = readJsonl(screensFile)
  const named = new Set(screens.map(s => s.family))
  const byKind = textFields()
  const order = askOrder(byKind)
  for (let round = 0; screens.length < wanted && round < order.length * 4; round++) {
    const kinds = order[round % order.length]
    const shown = kinds.map(k => `${k} -- ` + byKind.get(k)
      .map(f => `"${f.key}": ${f.hint}${f.max ? ` (max ${f.max} characters)` : ''}`).join('; ')).join('\n')
    const mine = screens.filter(s => s.kinds.join('+') === kinds.join('+')).map(s => s.family)
    const avoid = mine.length ? `\nYou have already given these, so give none of them and nothing like them: ${mine.join(', ')}.` : ''
    const reply = await deepseek(PROPOSE,
      `The screen is built from these blocks --\n${shown}\n\nGive ${PER_CALL} requests.${avoid}`,
      350 * PER_CALL, {json: true, temperature: mine.length ? 1 : 0})
    let got = []
    try { got = JSON.parse(reply).requests || [] } catch { got = [] }
    const fresh = []
    for (const one of got) {
      const family = one && /^[a-z]+(?:-[a-z]+)+$/.test(one.family || '') ? trainName(one.family, named) : null
      if (!family || typeof one.prompt !== 'string' || typeof one.need !== 'string') continue
      named.add(family)
      fresh.push({kinds, family, prompt: one.prompt, need: one.need})
    }
    if (fresh.length) { appendJsonl(screensFile, fresh); screens = screens.concat(fresh) }
    console.error(`proposed ${fresh.length} for ${kinds.join('+')} (${screens.length}/${wanted})`)
  }

  const already = new Set(readJsonl(asksFile).map(a => a.screen.family))
  const todo = screens.filter(s => !already.has(s.family)).slice(0, wanted)
  console.error(`asking for ${todo.length} screens, ${already.size} already asked`)
  const results = await pool(todo, ask)
  if (results.length) appendJsonl(asksFile, results)

  const asks = readJsonl(asksFile)
  const kept = asks.filter(a => a.outcome === 'kept')
  const rows = kept.map(a => ({
    messages: [{role: 'system', content: a.system}, {role: 'user', content: a.user},
      {role: 'assistant', content: a.answer}],
    metadata: {family: a.screen.family, split: 'train', role: 'language', task: 'catalogue-content', turn: 'first',
      label: a.screen.family + '-text', source: 'content-teacher', searched: false, calls: 1,
      fields: a.note.replace(/^content: /, ''), needs: [a.screen.need],
      teacher: a.meta.model || 'deepseek-flash', usage: a.meta.usage || null,
      capped: Object.keys(a.capped).length ? a.capped : undefined,
      checks: ['json read', 'lists in shape', 'within the lengths', 'on the screen']},
    verification: {family: a.screen.family, prompt: a.screen.prompt, need: a.screen.need, kinds: a.screen.kinds,
      note: a.note, capped: a.capped, base_sha256: a.programSha},
  }))
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r) + '\n').join(''))

  const why = {}
  for (const a of asks) why[a.outcome.split(':')[0]] = (why[a.outcome.split(':')[0]] || 0) + 1
  console.error(`\n${rows.length} kept of ${asks.length} asked -> ${out}`)
  console.error('outcomes: ' + JSON.stringify(why))
  console.error(`DeepSeek: ${spent.calls} calls, ${spent.in} in (${spent.cached} cached), ${spent.out} out`)
}

main().catch(e => { console.error(e); process.exit(1) })
