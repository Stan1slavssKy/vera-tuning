#!/usr/bin/env node
// A model on the frozen held-out set (data/v2/eval), each answer held to the app's own checks.
//
//   set VERA_TYPESCRIPT_PATH (see vera-probe-dynamic's CLAUDE.md)
//   node eval/run.js --reference -o eval/results/reference          the teacher's answers: what the checks let through
//   node eval/run.js --local http://127.0.0.1:8091 -o eval/results/NAME [-j 3] [--seed 1] [--role refine] [--task a,b]
//
// --reference scores the dataset's own answers: a check that fails those fails no model, so it says how far a score can go.
// --local asks llama-server as the phone does (eval/local.js): Qwen3.5's template, temperature 0.2, top_p 0.95, context 16384 (a
// longer request is an error, as on the phone), and the adapter the phone would put on when the server was started with them. The requests are the dataset's, whose system prompt is already cut.
// Reads DATA/eval/<role>.jsonl, or the .jsonl.gz git has when it is not unpacked; no eval file at all is an error.
// Writes OUT/answers.jsonl (a run goes on where it stopped) and OUT/summary.json. Not measured by it: whether the
// change is the one asked for (tools/behaviour.js), chat and display text beyond their form.
// A set without refine or repair (data/v3) is read as it is. eval/phone.jsonl, when there, is a set of its own (--role phone): its
// sections are also held to the reference's phone calls (metadata.phone call, decline or no-call): whether the answer calls the
// phone, the same function, and declines; summary.json's "phone" counts them.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const root = path.join(__dirname, '..')
const harness = path.resolve(process.env.VERA_HARNESS || path.join(root, '..', 'vera-probe-rag', 'tools', 'vera-harness'))
const {loadVera} = require(path.join(harness, 'source-loader'))
const {applyRepair} = loadVera('VeraRepair')
const {compileVeraSource, spliceWidget} = loadVera('VeraCompiler')
const {checkPlainProgram} = loadVera('agent/AgentSurfaceEdit')
const {parseSection, stillWorks, foundTargets} = loadVera('agent/AgentCustom')
const {compositionFromJson, composeFrom} = loadVera('VeraComposition')
const {writtenSectionAt} = loadVera('agent/AgentSectionEdit')
const {checkWidgetProgram} = loadVera('agent/AgentWidget')
const withSection = require('../tools/with-section').make(loadVera)
// Not in an app before the on-device model edited collapsed programs.
const fill = fs.existsSync(path.join(harness, '../../entry/src/main/ets/vera/LocalPassthrough.ets')) ? loadVera('LocalPassthrough').fillState : null
// The programs of data/v2 are collapsed: without it every program edit would count as one that does not compile.
if (!fill) { console.error(harness + ': this copy of the app has no LocalPassthrough.ets; set VERA_HARNESS to one that has'); process.exit(2) }

// A repair is answered by edits within 2000 tokens (EDIT_TOKENS in AgentRepair.ets and AgentCustom.ets), a widget's within its own.
const BUDGET = {section: 6000, 'section-edit': 6000, 'program-edit': 8000, 'program-rewrite': 8000, 'program-repair': 2000, widget: 3000}

// A set's eval file as it is in git (.jsonl.gz) or unpacked beside it (.jsonl); null when it has neither.
const evalFile = (data, role) => [role + '.jsonl', role + '.jsonl.gz'].map(f => path.join(data, 'eval', f)).find(f => fs.existsSync(f)) || null
const readEval = file => file.endsWith('.gz') ? require('node:zlib').gunzipSync(fs.readFileSync(file)).toString('utf8') : fs.readFileSync(file, 'utf8')
// A phone row is asked again for its own set: the same request may be in language too.
const load = (data, role) => readEval(evalFile(data, role)).split('\n').filter(Boolean).map(l => JSON.parse(l))
  .map(r => role === 'phone' ? Object.assign(r, {set: 'phone'}) : r)
const keyOf = r => (r.set ? r.set + ':' : '') + crypto.createHash('sha256').update(JSON.stringify(r.messages.slice(0, -1))).digest('hex').slice(0, 16)
const PHONE_CALL = /sdk\.call\(\s*"(?!Vera\.Ask\.)|intent\.call\(/
const phoneTargets = text => [...text.matchAll(/(?:sdk|intent)\.call\(\s*"([^"]+)"/g)].map(m => m[1]).filter(t => t !== ASK_TARGET)
/** What a phone row's answer did with the phone, beside the reference's: {kind, calls, same, declines}. */
function phoneOf(row, reply) {
  const want = phoneTargets(content(row.messages[row.messages.length - 1]))
  const made = phoneTargets(reply)
  return {kind: row.metadata.phone, calls: PHONE_CALL.test(reply), same: want.length > 0 && want.every(t => made.includes(t)), declines: /<cannot\b/.test(reply)}
}
const content = m => typeof m.content === 'string' ? m.content : ''
const ASK_TARGET = 'Vera.Ask.text'
const targetsIn = text => [...text.matchAll(/sdk\.call\(\s*"([^"]+)"/g)].map(m => m[1])

/** Compile and run: ['', ''] when the program passes, else [stage, why]. */
function program(source) {
  try { compileVeraSource(source) } catch (e) { return ['compile', String(e.diagnostics ? e.diagnostics[0].code + ' ' + e.diagnostics[0].message : e.message)] }
  const problem = checkPlainProgram(source)
  return problem ? ['run', problem.split('\n')[0]] : ['', '']
}

/** What a program task's edits are made to: the program the request shows. */
function baseOf(user) {
  const m = user.match(/^The program:\n([\s\S]*?)\n\n(?:It was made for:|Request: |Constructors and functions for this \()/)
  return m ? m[1] : null
}
/** A program as the phone has it: one shown collapsed (LocalPassthrough.ets) is filled out; any other is itself. */
const whole = source => fill ? fill(source) : source

const ok = () => ({pass: true, stage: '', why: ''})
const no = (stage, why) => ({pass: false, stage, why: String(why || '').slice(0, 200)})
const REFUSED = /^\s*<cannot>[\s\S]*<\/cannot>\s*$/

/** The edits (or a whole program) as a change of the program the request shows. */
function programEdit(row, reply, expectRefusal) {
  const user = row.messages[1].content
  const refused = REFUSED.test(reply)
  if (expectRefusal) return refused ? ok() : no('not refused', 'made the change it should have refused')
  if (refused) return no('false refusal', reply)
  const base = baseOf(user)
  if (base === null) return no('harness', 'no program in the request')
  const applied = applyRepair(base, reply)
  if (!applied.source) return no('apply', applied.error)
  if (applied.source === base) return no('no change', 'the program is as it was')
  const [stage, why] = program(whole(applied.source))
  if (stage) return no(stage, why)
  const before = new Set(targetsIn(base))
  const made = targetsIn(applied.source).filter(t => !before.has(t) && t !== ASK_TARGET && !user.includes(t))
  return made.length ? no('made-up target', made[0]) : ok()
}

function rewrite(row, reply) {
  const user = row.messages[1].content
  const source = reply.includes('```') ? loadVera('DeepSeekEngine').extractVeraSource(reply) : reply.trim()
  const [stage, why] = program(source)
  if (stage) return no(stage, why)
  const made = targetsIn(source).filter(t => t !== ASK_TARGET && !user.includes(t))
  return made.length ? no('made-up target', made[0]) : ok()
}

/** A section in place of the screen's written one, as the app holds it; a repair's edits are applied to the one it quotes. */
function section(row, reply, declineExpected, options = {}) {
  const user = row.messages[1].content
  const m = row.metadata
  if (/^\s*<cannot>/.test(reply)) return declineExpected ? ok() : no('false refusal', reply)
  let text = reply
  if (reply.includes('<<<<<<< SEARCH')) {
    const quoted = user.match(/(?:Your section was:\n|Your section:\n)([\s\S]*?)\n\nIt failed:/) || user.match(/The section as it is now[^\n]*\n([\s\S]*?)\n\nThe program so far/)
    if (!quoted) return no('harness', 'edits with no section quoted')
    const applied = applyRepair(quoted[1], reply)
    if (!applied.source) return no('apply', applied.error)
    text = applied.source
  }
  const spec = parseSection(text)
  if (!spec) return no('form', 'not a section')
  // A section tools/new-sections.js asked for joins the program its request shows, beside the section that program already has.
  if (options.base !== undefined || (m.source === 'new-section' && options.composition === undefined)) {
    const so = user.match(/\n\nThe program so far, which the section joins \(do not repeat it\):\n([\s\S]*)$/)
    const base = options.base ?? so?.[1]
    const joined = base ? withSection(base, text) : null
    if (joined === null) return no('harness', 'no program to join')
    options.onProgram?.(joined)
    return checked(joined, text, user, reply, declineExpected)
  }
  const file = path.join(options.capture || path.join(root, 'capture'), m.run, m.label, 'composition.json')
  const raw = options.composition ?? (fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : null)
  const c = raw === null ? null : compositionFromJson(raw)
  const at = c ? writtenSectionAt(c) : -1
  if (at < 0) return {pass: null, stage: 'not measured', why: 'no screen with one written section'}
  spec.criteria = c.blocks[at].literal.criteria
  const copy = c.copy()
  copy.blocks[at].literal = spec
  const source = composeFrom(copy)
  options.onProgram?.(source)
  return checked(source, text, user, reply, declineExpected)
}

/** The checks on a screen with the section in it: it compiles and runs, what it sets is read, it calls only what was found. */
function checked(source, text, user, reply, declineExpected) {
  const [stage, why] = program(source)
  if (stage) return no(stage, why)
  if (!stillWorks(source)) return no('unread', 'a field it sets is never read')
  const allowed = new Set(foundTargets(user).concat([ASK_TARGET]))
  const made = targetsIn(text).filter(t => !allowed.has(t) && !user.includes(t))
  if (made.length) return no('made-up target', made[0])
  if (declineExpected && !/<cannot\b/.test(reply)) return no('not refused', 'declines none of its needs')
  return ok()
}

function widget(row, reply) {
  const base = baseOf(row.messages[1].content)
  if (base === null) return no('harness', 'no program in the request')
  const written = (reply.includes('```') ? loadVera('DeepSeekEngine').extractVeraSource(reply) : reply.trim()).replace(/^(\s*import\s[^\n;]*);[ \t]*$/gm, '$1')
  const source = spliceWidget(base, written)
  if (source === written) return no('form', 'no function widget')
  const problem = checkWidgetProgram(base, source, '')
  return problem ? no('card', problem.split('\n')[0]) : ok()
}

const json = reply => { try { return JSON.parse(reply) } catch (_e) { return null } }

/** The app's checks on one reply: {pass: true | false | null (not measured), stage, why}. */
function score(row, reply, calls, options) {
  const {task, turn} = row.metadata
  const decline = /decline/.test(turn)
  if (task === 'program-edit') return programEdit(row, reply, decline)
  if (task === 'program-repair' || (task === 'program-rewrite' && turn !== 'refine')) return programEdit(row, reply, false)
  if (task === 'program-rewrite') return rewrite(row, reply)
  if (task === 'section' || task === 'section-edit') return section(row, reply, decline, options)
  if (task === 'widget') return widget(row, reply)
  if (task === 'catalogue-hole') {
    const answer = json(reply), want = json(content(row.messages[row.messages.length - 1]))
    return answer && answer.holes && want && Object.keys(want.holes).every(k => typeof answer.holes[k] === 'string') ? ok() : no('form', 'not the JSON asked for')
  }
  if (task === 'catalogue-content') {
    const answer = json(reply), want = json(content(row.messages[row.messages.length - 1]))
    return answer && want && Object.keys(want).every(k => k in answer) ? ok() : no('form', 'keys missing')
  }
  if (task === 'chat') {
    const called = (calls || []).length > 0
    if (turn === 'tool-call') return called ? ok() : no('form', 'no tool call')
    return !called && reply.trim() ? ok() : no('form', called ? 'a tool call where an answer was due' : 'empty')
  }
  if (task === 'ask-text') {
    const limit = Number((content(row.messages[0]).match(/Keep to (\d+) words/) || [])[1] || 0)
    const words = reply.trim().split(/\s+/).length
    return !reply.trim() ? no('form', 'empty') : limit && words > limit * 1.1 ? no('long', words + ' words of ' + limit) : ok()
  }
  return {pass: null, stage: 'not measured', why: 'no check for ' + task}
}

function requestOf(row) {
  const messages = row.messages.slice(0, -1).map(m => {
    const c = Object.assign({}, m)
    if (c.tool_calls) c.tool_calls = c.tool_calls.map(t => ({type: 'function', id: t.id, function: t.function}))
    return c
  })
  const tools = row.tools && row.tools.length ? row.tools : null
  const {task, role} = row.metadata
  const budget = role === 'repair' && task !== 'widget' ? 2000 : BUDGET[task] || 2000
  // The dataset's requests carry their signatures and call arguments already. The adapter is the one the phone would put on.
  return {messages, tools, budget}
}

async function main() {
  const args = process.argv.slice(2)
  const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
  const flag = name => { const i = args.indexOf(name); if (i < 0) return false; args.splice(i, 1); return true }
  const out = option('-o', '')
  const data = option('--data', path.join(root, 'data', 'v2'))
  const url = option('--local', '')
  const jobs = Number(option('-j', '3'))
  const seed = Number(option('--seed', '1'))
  const onlyRole = option('--role', '')
  const onlyTasks = option('--task', '')
  const reference = flag('--reference')
  if (!out || (!url && !reference) || args.length) { console.error('usage: run.js (--reference | --local URL) -o OUT [-j N] [--seed N] [--role R] [--task a,b] [--data DIR]'); process.exit(2) }
  const model = url ? require('./local').load(harness, url) : null
  const ask = row => {
    const {messages, tools, budget} = requestOf(row)
    return model.complete(messages, tools, budget, seed)
  }
  fs.mkdirSync(out, {recursive: true})
  const file = path.join(out, 'answers.jsonl')
  const done = new Map(fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).map(a => [a.key, a]) : [])
  const roles = ['refine', 'repair', 'language', 'phone'].filter(r => (!onlyRole || r === onlyRole) && evalFile(data, r))
  if (!roles.length) { console.error(path.join(data, 'eval') + ': no eval file' + (onlyRole ? ' for ' + onlyRole : '')); process.exit(2) }
  const LAST = ['chat', 'catalogue-content', 'ask-text']
  const rows = roles.flatMap(r => load(data, r)).filter(r => !onlyTasks || onlyTasks.split(',').includes(r.metadata.task))
    .sort((a, b) => LAST.includes(a.metadata.task) - LAST.includes(b.metadata.task))
  const queue = rows.filter(r => !done.has(keyOf(r)))
  console.log(rows.length + ' examples, ' + queue.length + ' to ask')
  const total = queue.length
  await Promise.all(Array.from({length: reference ? 1 : jobs}, async () => {
    while (queue.length) {
      const row = queue.shift()
      const last = row.messages[row.messages.length - 1]
      let got
      if (reference) got = {reply: content(last), calls: last.tool_calls || [], finish: 'stop', tokens: {}}
      else {
        try { got = await ask(row) } catch (e) { console.log('FAILED', row.metadata.label, e.message); continue }
      }
      let verdict
      if (got.error) verdict = no('too long', got.error)
      else if (got.finish === 'length') verdict = no('cut off', 'the token limit')
      else try { verdict = score(row, got.reply, got.calls) } catch (e) { verdict = no('harness', 'check threw: ' + e.message) }
      const a = Object.assign({key: keyOf(row), role: row.metadata.role, task: row.metadata.task, turn: row.metadata.turn, family: row.metadata.family,
        label: row.metadata.label, change: row.metadata.change}, got, verdict, row.set === 'phone' ? {role: 'phone', phone: phoneOf(row, got.reply || '')} : {})
      done.set(a.key, a)
      fs.appendFileSync(file, JSON.stringify(a) + '\n')
      const n = total - queue.length
      if (!reference && n % 10 === 0) console.log(n + '/' + total, new Date().toISOString().slice(11, 19))
    }
  }))
  // Only what this run's rows hold: a file from other rows (--role) is not counted.
  const answers = rows.map(r => done.get(keyOf(r))).filter(Boolean)
  const by = {}
  for (const a of answers) {
    const k = a.role + ' | ' + a.task + ' ' + a.turn
    const t = by[k] = by[k] || {n: 0, measured: 0, pass: 0, stages: {}, outTokens: 0}
    t.n++
    if (a.pass === null) { t.stages['not measured'] = (t.stages['not measured'] || 0) + 1; continue }
    t.measured++
    if (a.pass) t.pass++
    else t.stages[a.stage] = (t.stages[a.stage] || 0) + 1
    t.outTokens += (a.tokens && a.tokens.out) || 0
  }
  // The phone set: of the rows of each kind, how many answers called the phone, called the reference's functions, declined, passed.
  const phone = {}
  for (const a of answers.filter(x => x.phone)) {
    const t = phone[a.phone.kind] = phone[a.phone.kind] || {n: 0, calls: 0, same: 0, declines: 0, pass: 0}
    t.n++
    if (a.phone.calls) t.calls++
    if (a.phone.same) t.same++
    if (a.phone.declines) t.declines++
    if (a.pass) t.pass++
  }
  fs.writeFileSync(path.join(out, 'summary.json'), JSON.stringify({data, seed: reference ? null : seed, asked: answers.length, of: rows.length, by, phone}, null, 1) + '\n')
  for (const [k, t] of Object.entries(phone)) console.log(('phone ' + k).padEnd(44), JSON.stringify(t))
  for (const [k, t] of Object.entries(by)) console.log(k.padEnd(44), (t.pass + '/' + t.measured).padStart(8), JSON.stringify(t.stages))
}
if (require.main === module) main().catch(e => { console.error(e); process.exit(1) })
// harness: the one place a copy of the app is looked for, VERA_HARNESS or the sibling clone; eval/one-shot.js takes it from here.
module.exports = {score, phoneOf, requestOf, evalFile, load, harness}
