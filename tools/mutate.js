#!/usr/bin/env node
// Repair examples made of answers that work: an answer is broken the way the on-device model breaks its own
// (review/local-errors), the app's own check says what is wrong with it, and the answer is the edits that put it back.
// Nothing is asked of a model: the fix is known, and checked as the app checks it.
//
//   node tools/mutate.js RAW_EXPORT -o FILE [--train N] [--held N] [--app HARNESS]
//
// RAW_EXPORT is tools/export.js's output without --app (the answers as the teacher gave them). Broken are: the program a
// program edit makes (a program-edit refine-repair, as repairProgram asks it, collapsed), and the section a section answer
// is (a section repair / section-edit refine-repair, as writeSection asks it). FILE holds rows with their split and family,
// the signatures not yet in them; export.js --extra FILE adds them to the repair set. The same input gives the same file.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const out = option('-o', '')
const trainWanted = Number(option('--train', '1000'))
const heldWanted = Number(option('--held', '80'))
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-probe-rag', 'tools', 'vera-harness')))
const data = args[0]
if (!out || !data) { console.error('usage: mutate.js RAW_EXPORT -o FILE [--train N] [--held N] [--app HARNESS]'); process.exit(2) }
/** At most this part of the examples may have one code first among its diagnostics. */
const CODE_SHARE = 0.12
/** How many of an app's answers of a task are broken. */
const PER_APP = 2
/** A declaration taken out is at most this many characters. */
const DROPPED_AT_MOST = 300
/** The part of the examples broken in more than one place. */
const SEVERAL = 0.2

const {loadVera} = require(path.join(harness, 'source-loader'))
console.info = () => {}
const {applyRepair, repairPrompt} = loadVera('VeraRepair')
const {collapseState, fillState} = loadVera('LocalPassthrough')
const {compileVeraSource} = loadVera('VeraCompiler')
const {checkPlainProgram} = loadVera('agent/AgentSurfaceEdit')
const {CustomRequest, writeSection, parseSection, stillWorks} = loadVera('agent/AgentCustom')
const {compositionFromJson, composeFrom} = loadVera('VeraComposition')
const {writtenSectionAt} = loadVera('agent/AgentSectionEdit')
const {editsBetween} = require('./render-local').load(harness)

// ---- breaking code ----

/** A stream of numbers in [0, 1) from a text: the same example is broken the same way each time. */
function randomOf(text) {
  let seed = crypto.createHash('sha256').update(text).digest().readUInt32LE(0)
  return () => { seed = (seed + 0x6D2B79F5) >>> 0; let t = seed; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
}

const lineOf = (text, at) => text.slice(0, at).split('\n').length - 1
/** One match of `re`, rather on a line the answer wrote than on one it was given. */
function site(text, re, rand, fresh) {
  const all = [...text.matchAll(re)]
  if (!all.length) return null
  const own = all.filter(m => fresh.has(lineOf(text, m.index)))
  const from = own.length && rand() < 0.75 ? own : all
  return from[Math.floor(rand() * from.length)]
}
const put = (text, at, length, by) => text.slice(0, at) + by + text.slice(at + length)

/** The arguments of the call whose `(` is at `open`: [[from, to], ...] and where it closes; null when it does not. */
function callArgs(text, open) {
  const list = []
  let depth = 0, from = open + 1
  for (let i = open; i < text.length; i++) {
    const c = text[i]
    if (c === '"') { i++; while (i < text.length && text[i] !== '"') i += text[i] === '\\' ? 2 : 1; continue }
    if (c === '(' || c === '[' || c === '{') depth++
    else if (c === ')' || c === ']' || c === '}') {
      depth--
      if (depth === 0) { if (text.slice(from, i).trim()) list.push([from, i]); return {list, close: i} }
    } else if (c === ',' && depth === 1) { list.push([from, i]); from = i + 1 }
  }
  return null
}

/** Each top-level function and class: name, kind, from, to (the line after its closing brace). */
function declarations(text) {
  const found = []
  const re = /^(?:(@jsonable\n)?class (\w+) \{|function (\w+)\()/gm
  for (const m of text.matchAll(re)) {
    const end = text.indexOf('\n}', m.index)
    const oneLine = /\}\s*$/.test(text.slice(m.index, text.indexOf('\n', m.index)))
    const to = oneLine ? text.indexOf('\n', m.index) + 1 : end + 3
    found.push({name: m[2] || m[3], kind: m[2] ? 'class' : 'function', from: m.index, to})
  }
  return found
}
const KEPT = new Set(['init', 'view', 'expect', 'widget', 'widgetRefresh'])
const isHandler = (text, d) => new RegExp('"' + d.name + '"').test(text)
const usedElsewhere = (text, d) => new RegExp('\\b' + d.name + '\\b').test(text.slice(0, d.from) + text.slice(d.to))

function dropDeclaration(pick) {
  return (text, rand, fresh) => {
    // What a longer one did cannot be told from how it is called: the model could only make it up.
    const list = declarations(text).filter(d => pick(text, d) && usedElsewhere(text, d) && d.to - d.from <= DROPPED_AT_MOST)
    if (!list.length) return null
    const own = list.filter(d => fresh.has(lineOf(text, d.from)))
    const from = own.length && rand() < 0.5 ? own : list
    const d = from[Math.floor(rand() * from.length)]
    return text.slice(0, d.from) + text.slice(d.to).replace(/^\n/, '')
  }
}

function dropArgument(re, which) {
  return (text, rand, fresh) => {
    const m = site(text, re, rand, fresh)
    if (!m) return null
    const call = callArgs(text, m.index + m[0].length - 1)
    if (!call || call.list.length < 2) return null
    const n = which(call.list, rand)
    if (n < 0 || n >= call.list.length) return null
    const [from, to] = call.list[n]
    return n === 0 ? put(text, from, to - from + 1, '').replace(/\( /, '(') : put(text, from - 1, to - from + 1, '')
  }
}

const rewriteAt = (re, by) => (text, rand, fresh) => {
  const m = site(text, re, rand, fresh)
  return m ? put(text, m.index, m[0].length, by(m, rand)) : null
}

/** What each way of breaking is, the codes it must be seen as, and how often it is taken. */
const WAYS = [
  // a declaration the answer calls and does not have: the helper, the record class, a local
  ['drop-helper', /^E2012$/, 5, dropDeclaration((t, d) => d.kind === 'function' && !KEPT.has(d.name) && !isHandler(t, d))],
  ['drop-let', /^E2012$/, 4, (text, rand, fresh) => {
    const m = site(text, /^[ \t]*let (\w+): [^=\n]+ = [^\n]*;\n/gm, rand, fresh)
    return m && new RegExp('\\b' + m[1] + '\\b').test(text.slice(m.index + m[0].length)) ? put(text, m.index, m[0].length, '') : null
  }],
  ['misnamed', /^E2012$/, 2, (text, rand, fresh) => {
    const m = site(text, /\blet (\w{4,}): /g, rand, fresh)
    if (!m) return null
    const later = [...text.slice(m.index + m[0].length).matchAll(new RegExp('\\b' + m[1] + '\\b', 'g'))]
    if (!later.length) return null
    const at = m.index + m[0].length + later[Math.floor(rand() * later.length)].index
    return put(text, at, m[1].length, m[1] + (rand() < 0.5 ? 'Value' : 'Text'))
  }],
  ['drop-class', /^E20(38|21|33|19|22)$/, 8, dropDeclaration((_t, d) => d.kind === 'class' && d.name !== 'AppState')],
  // a call with the wrong number of arguments
  ['drop-argument', /^E2036$/, 7, dropArgument(/\bui\.(?:NumberStat|Button|Stat|ListItem|NumberListItem|Section|SectionHeader|EmptyState|InsetBanner|Progress|NumberField|TextField|Hero|Header)\(/g,
    (list, rand) => 1 + Math.floor(rand() * (list.length - 1)))],
  ['seedless-random', /^E2036$/, 6, dropArgument(/\bmath\.randomBelow\(/g, () => 0)],
  ['one-argument-std', /^E2036$/, 3, dropArgument(/\b(?:strings\.(?:toNumber|contains|startsWith|split)|math\.(?:max|min)|ui\.formatNumber)\(/g, list => list.length - 1)],
  // what a handler takes, and handlers that are not there
  ['handler-signature', /^E2106$/, 6, rewriteAt(/^function (\w+)\(state: AppState, (\w+): (number|string|boolean)\)/gm, (m, rand) =>
    rand() < 0.5 ? 'function ' + m[1] + '(state: AppState)' : 'function ' + m[1] + '(state: AppState, ' + m[2] + ': ' + (m[3] === 'number' ? 'string' : 'number') + ')')],
  ['drop-handler', /^E2106$/, 4, dropDeclaration((t, d) => d.kind === 'function' && !KEPT.has(d.name) && isHandler(t, d))],
  // text where a number is due and the other way round
  ['number-as-text', /^E2019$/, 4, (text, rand, fresh) => {
    const m = site(text, /\bui\.(?:NumberStat|NumberText|NumberField|Progress)\(/g, rand, fresh)
    const call = m && callArgs(text, m.index + m[0].length - 1)
    const n = m && /NumberStat|NumberField|Progress/.test(m[0]) ? 2 : 1
    if (!call || call.list.length <= n) return null
    const [from, to] = call.list[n]
    return put(text, from, to - from, ' ui.numberToString(' + text.slice(from, to).trim() + ')')
  }],
  ['text-as-number', /^E20(19|28)$/, 4, rewriteAt(/\bui\.(?:numberToString|clockToString|dateToString)\(([\w.]+)\)/g, m => m[1])],
  ['text-in-arithmetic', /^E20(19|26|28|29)$/, 5, rewriteAt(/\bstrings\.toNumber\((state\.\w+), [\w.]+\)/g, m => m[1])],
  ['length-property', /^E20(19|26|27|28|29|34)$/, 4, rewriteAt(/\.length\(\)/g, () => '.length')],
  ['length-of-number', /^E20(33|27|34)$/, 6, (text, rand, fresh) => {
    const m = site(text, /^([ \t]*)let (\w+): number = [^\n]*;\n/gm, rand, fresh)
    return m ? put(text, m.index + m[0].length, 0, m[1] + 'if (' + m[2] + '.length() === 0) { ' + m[2] + ' = 0; }\n') : null
  }],
  ['index-of-number', /^E2013$/, 3, rewriteAt(/\blet (\w+): number = ([\w.]+)\.length\(\);/g, m => 'let ' + m[1] + ': number = ' + m[2] + '.length()[0];')],
  // fields of the state
  ['drop-init-field', /^E2024$/, 5, (text, rand, fresh) => {
    const init = text.match(/^function init\(\): AppState \{[\s\S]*?^\}/m)
    if (!init) return null
    const open = init[0].lastIndexOf('return {')
    const call = open < 0 ? null : callArgs(text, init.index + open + 'return '.length)
    if (!call || call.list.length < 2) return null
    const n = Math.floor(rand() * call.list.length)
    const [from, to] = call.list[n]
    return n === 0 ? put(text, from, to - from + 1, '').replace('return { ', 'return {') : put(text, from - 1, to - from + 1, '')
  }],
  ['drop-class-field', /^E20(22|31|25|23)$/, 4, (text, rand, fresh) => {
    const c = text.match(/class AppState \{\n[\s\S]*?^\}/m)
    if (!c) return null
    const lines = [...c[0].matchAll(/^  \w+: [^\n]+;\n/gm)]
    if (lines.length < 2) return null
    const own = lines.filter(l => fresh.has(lineOf(text, c.index + l.index)))
    const from = own.length ? own : lines
    const l = from[Math.floor(rand() * from.length)]
    return put(text, c.index + l.index, l[0].length, '')
  }],
  ['wrong-field', /^E2031$/, 3, rewriteAt(/\bstate\.(\w{4,})\b(?!\()/g, (m, rand) => 'state.' + m[1] + (rand() < 0.5 ? 'Text' : 'Values'))],
  // written twice
  ['twice-let', /^E2004$/, 4, (text, rand, fresh) => {
    const m = site(text, /^[ \t]*let \w+: [^=\n]+ = [^\n]*;\n/gm, rand, fresh)
    return m ? put(text, m.index + m[0].length, 0, m[0]) : null
  }],
  ['twice-function', /^E2001$/, 2, (text, rand, fresh) => {
    const list = declarations(text).filter(d => d.kind === 'function' && d.name !== 'view' && d.to - d.from < 600)
    const own = list.filter(d => fresh.has(lineOf(text, d.from)))
    const from = own.length ? own : list
    if (!from.length) return null
    const d = from[Math.floor(rand() * from.length)]
    return put(text, d.to, 0, '\n' + text.slice(d.from, d.to))
  }],
  // TypeScript that VERA does not have, and code that is not closed
  ['plus-equals', /^E1001$/, 1.2, rewriteAt(/\b(\w+) = \1 \+ ([^;\n]+);/g, (m, rand) => m[2] === '1' && rand() < 0.5 ? m[1] + '++;' : m[1] + ' += ' + m[2] + ';')],
  ['const', /^E1001$/, 0.8, rewriteAt(/\blet (\w+): /g, m => 'const ' + m[1] + ': ')],
  ['untyped-let', /^E1001$/, 0.8, rewriteAt(/\blet (\w+): [\w.[\]]+ = /g, m => 'let ' + m[1] + ' = ')],
  ['untyped-for', /^E1001$/, 0.8, rewriteAt(/\bfor \(let (\w+): [\w.[\]]+ of /g, m => 'for (let ' + m[1] + ' of ')],
  ['two-equals', /^E1001$/, 0.6, rewriteAt(/ === /g, () => ' == ')],
  ['ternary', /^E1001$/, 1.4, rewriteAt(/^([ \t]*)let (\w+): (\w+) = ("[^"\n]*"|[\d.]+);\n[ \t]*if \(([^\n{}]+)\) \{ \2 = ("[^"\n]*"|[\d.]+); \}\n/gm,
    m => m[1] + 'let ' + m[2] + ': ' + m[3] + ' = ' + m[5] + ' ? ' + m[6] + ' : ' + m[4] + ';\n')],
  ['spread', /^E1001$/, 1.2, rewriteAt(/\breturn \{([^{}\n]+?)__PASSTHROUGH__\};/g, m => 'return {...state, ' + m[1].replace(/,\s*$/, '') + '};')],
  ['quoted-key', /^E1001$/, 1, rewriteAt(/([{,] ?)(\w+): (?=[^;{}\n]*\};)/g, m => m[1] + '"' + m[2] + '": ')],
  ['unclosed', /^E1001$/, 1.6, rewriteAt(/\]\)\)?;(?=\n)/g, m => m[0].replace(/\]/, ''))],
  ['stray-brace', /^E1001$/, 1.2, (text, rand) => {
    const list = declarations(text).filter(d => d.kind === 'function')
    return list.length ? put(text, list[Math.floor(rand() * list.length)].to, 0, '}\n') : null
  }],
  ['js-math', /^E2012$/, 1.5, rewriteAt(/\bmath\.(floor|round|max|min|abs)\(/g, m => 'Math.' + m[1] + '(')],
  ['wrong-module', /^E2030$/, 2, rewriteAt(/\bstrings\.(trim|toUpperCase|toLowerCase|contains)\(/g, m => 'ui.' + m[1] + '(')],
  // a loop that does not end
  ['endless-loop', /^R00(17|22)$/, 2.5, (text, rand, fresh) => {
    const m = site(text, /^[ \t]*(i|j|k|n|\w{1,12}) = \1 \+ 1;\n/gm, rand, fresh)
    return m && new RegExp('while \\([^\\n]*\\b' + m[1] + '\\b').test(text) ? put(text, m.index, m[0].length, '') : null
  }],
]

const firstCode = problem => (problem.match(/\b([ER]\d{4})\b/) || [])[1] || ''

/** `good` broken, one way or several: {text, ways} or null. `see` says what the app sees of a text, '' when nothing. */
function broken(good, fresh, rand, share, see) {
  const many = rand() < SEVERAL ? 2 + Math.floor(rand() * 2) : 1
  let text = good
  const ways = []
  for (let tries = 0; tries < 14 && ways.length < many; tries++) {
    const open = WAYS.filter(w => !ways.includes(w[0]))
    const weights = open.map(w => w[2] * share(w))
    let at = rand() * weights.reduce((a, b) => a + b, 0)
    const w = open.find((_, i) => (at -= weights[i]) < 0) || open[0]
    const next = w[3](text, rand, fresh)
    if (next === null || next === text) continue
    if (ways.length === 0) {
      const problem = see(next)
      if (!problem || !w[1].test(firstCode(problem))) continue
    }
    text = next
    ways.push(w[0])
  }
  if (!ways.length) return null
  const problem = see(text)
  return problem ? {text, ways, problem} : null
}

const freshLines = (text, before) => {
  const had = new Set(before.split('\n').map(l => l.trim()))
  return new Set(text.split('\n').map((l, i) => had.has(l.trim()) ? -1 : i).filter(i => i >= 0))
}
const codesIn = problem => [...new Set(problem.match(/\b[ER]\d{4}\b/g) || [])]
const EDIT_SYSTEM = 'You change a VERA-L program as the person asks.'

// ---- program edits ----

function programExample(row, rand, share) {
  const user = row.messages[1].content
  const m = user.match(/^The program:\n([\s\S]*?)\n\nIt was made for: ([\s\S]*?)\n\nThe change asked for now: ([\s\S]*?)\n\nMake the change/)
  if (!m) return null
  const applied = applyRepair(m[1], row.messages[2].content)
  if (!applied.source) return null
  const good = collapseState(applied.source)
  if (checkPlainProgram(fillState(good)) !== '') return null
  const b = broken(good, freshLines(good, collapseState(m[1])), rand, share, text => checkPlainProgram(fillState(text)))
  if (!b) return null
  const shown = b.text.trim()
  const edits = editsBetween(shown, good)
  if (!edits) return null
  const again = applyRepair(shown, edits)
  if (!again.source || checkPlainProgram(fillState(again.source)) !== '') return null
  // What it was is what it must be again: the same program, not one that only passes.
  if (compileVeraSource(fillState(again.source)).vbc2 !== compileVeraSource(fillState(good)).vbc2) return null
  const problem = checkPlainProgram(fillState(shown))
  if (!problem) return null
  return {task: 'program-edit', turn: 'refine-repair', ways: b.ways, problem, reply: edits, system: EDIT_SYSTEM,
    user: 'The program:\n' + shown + '\n\n' + repairPrompt('Request: ' + m[2] + '\n\nThe change: ' + m[3], problem, true, shown)}
}

// ---- sections ----

const compositions = new Map()
function compositionOf(meta) {
  const file = path.join(root, 'capture', meta.run, meta.label, 'composition.json')
  if (!compositions.has(file)) compositions.set(file, fs.existsSync(file) ? compositionFromJson(fs.readFileSync(file, 'utf8')) : null)
  return compositions.get(file)
}

/** What writeSection asks after `text` as its first answer: [first request, next request or null]. */
async function afterSection(row, c, at, text) {
  const asked = []
  const request = new CustomRequest()
  request.prompt = 'x'
  request.needs = ['x']
  const phone = row.messages[1].content.match(/\n\nPhone functions found \(the only targets the section may call\):\n([\s\S]*?)\n\nThe (?:section as it is now|program so far)/)
  request.phone = phone ? phone[1] : ''
  request.compose = spec => {
    if (spec === null) return ''
    const copy = c.copy()
    spec.criteria = c.blocks[at].literal.criteria
    copy.blocks[at].literal = spec
    return composeFrom(copy)
  }
  await writeSection(request, 'LANGUAGE', async (_s, user) => { asked.push(user); return asked.length === 1 ? text : null })
  return [asked[0], asked.length > 1 ? asked[1] : null]
}

async function sectionExample(row, rand, share) {
  const good = row.messages[2].content.trim()
  if (good.includes('<<<<<<< SEARCH') || /<cannot/.test(good) || !parseSection(good)) return null
  const c = compositionOf(row.metadata)
  const at = c ? writtenSectionAt(c) : -1
  if (at < 0) return null
  const compose = text => {
    const spec = parseSection(text)
    if (!spec) return null
    const copy = c.copy()
    spec.criteria = c.blocks[at].literal.criteria
    copy.blocks[at].literal = spec
    return composeFrom(copy)
  }
  const whole = compose(good)
  if (whole === null || !stillWorks(whole)) return null
  const see = text => { const p = compose(text); return p === null ? '' : checkPlainProgram(p) }
  const before = row.messages[1].content.match(/The section as it is now[^\n]*\n([\s\S]*?)\n\nThe program so far/)
  const b = broken(good, freshLines(good, before ? before[1] : ''), rand, share, see)
  if (!b) return null
  const text = b.text.trim()
  const edits = editsBetween(text, good)
  if (!edits) return null
  const again = applyRepair(text, edits)
  const fixed = again.source ? compose(again.source) : null
  if (fixed === null || !stillWorks(fixed)) return null
  if (compileVeraSource(fixed).vbc2 !== compileVeraSource(whole).vbc2) return null
  const [first, next] = await afterSection(row, c, at, text)
  if (next === null || !next.startsWith(first) || !next.includes('\n\nMend your section by edits')) return null
  const suffix = next.slice(first.length)
  return {task: row.metadata.task, turn: row.metadata.task === 'section' ? 'repair' : 'refine-repair', ways: b.ways, problem: b.problem, reply: edits,
    system: row.messages[0].content, user: row.messages[1].content + suffix}
}

// ---- which, and how many ----

async function main() {
  const rd = (role, split) => fs.readFileSync(path.join(data, role, split + '.jsonl'), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
  const lines = [], report = {}
  for (const split of ['train', 'validation', 'test']) {
    const wanted = split === 'train' ? trainWanted : heldWanted
    const hash = r => crypto.createHash('sha256').update('mutate' + JSON.stringify(r.messages)).digest('hex')
    const order = list => list.map(r => [hash(r), r]).sort((a, b) => a[0] < b[0] ? -1 : 1).map(x => x[1])
    const programs = order(rd('refine', split).filter(r => r.metadata.task === 'program-edit' && r.metadata.turn === 'refine'))
    const sections = order(rd('language', split).filter(r => r.metadata.task === 'section' && r.metadata.turn === 'first')
      .concat(rd('refine', split).filter(r => r.metadata.task === 'section-edit' && r.metadata.turn === 'refine')))
    const codes = {}, ways = {}, perApp = new Map()
    let made = 0, tried = 0
    const share = w => {
      // A way whose code is full is taken less, and not at all once it is: the first diagnostic's code is what is counted.
      const full = Object.entries(codes).some(([code, n]) => w[1].test(code) && n >= Math.ceil(CODE_SHARE * wanted) && w[1].source === '^' + code + '$')
      return full ? 0.0001 : 1 / (1 + (ways[w[0]] || 0) * 10 / wanted)
    }
    const take = (row, e) => {
      const code = firstCode(e.problem)
      if (codes[code] >= Math.ceil(CODE_SHARE * wanted)) return false
      codes[code] = (codes[code] || 0) + 1
      for (const w of e.ways) ways[w] = (ways[w] || 0) + 1
      const m = row.metadata
      lines.push(JSON.stringify({messages: [{role: 'system', content: e.system}, {role: 'user', content: e.user}, {role: 'assistant', content: e.reply}],
        metadata: {family: m.family, split, role: 'repair', error_source: 'mutation', task: e.task, turn: e.turn, label: m.label, run: m.run, change: m.change,
          depth: m.depth || 0, ways: e.ways, error_codes: codesIn(e.problem), usage: m.usage, checks: ['broken on purpose', 'the app\'s check', 'mended: the same bytecode']}}))
      made++
      return true
    }
    // Two thirds programs, a third sections; two broken examples of an app and task at most (of two of its changes), so an
    // app's prompt is not seen again and again.
    for (const [list, make, quota] of [[programs, programExample, Math.round(wanted * 0.62)], [sections, sectionExample, wanted]]) {
      for (const row of list) {
        if (made >= quota) break
        const app = [row.metadata.task, row.metadata.run, row.metadata.label].join('|')
        if ((perApp.get(app) || 0) >= PER_APP) continue
        tried++
        let e = null
        try { e = await make(row, randomOf(hash(row)), share) } catch (err) { report[split + ' threw: ' + String(err.message).slice(0, 80)] = (report[split + ' threw: ' + String(err.message).slice(0, 80)] || 0) + 1 }
        // A phone call taken out whole cannot be put back: its target is named nowhere else.
        if (e && [...e.reply.matchAll(/sdk\.call\(\s*"([^"]+)"/g)].some(m => !e.user.includes(m[1]))) e = null
        if (e && take(row, e)) perApp.set(app, (perApp.get(app) || 0) + 1)
      }
    }
    report[split] = {made, tried, codes: Object.fromEntries(Object.entries(codes).sort((a, b) => b[1] - a[1])), ways: Object.fromEntries(Object.entries(ways).sort((a, b) => b[1] - a[1]))}
  }
  fs.writeFileSync(out, lines.join('\n') + '\n')
  console.log(JSON.stringify(report, null, 1))
}
main().catch(e => { console.error(e); process.exit(1) })
