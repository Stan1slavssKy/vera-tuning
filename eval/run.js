#!/usr/bin/env node
// A model on the frozen held-out set (data/v2/eval), each answer held to the app's own checks.
//
//   set VERA_TYPESCRIPT_PATH (see vera-probe-dynamic's CLAUDE.md)
//   node eval/run.js --reference -o eval/results/reference          the teacher's answers: what the checks let through
//   node eval/run.js --local http://127.0.0.1:8091 -o eval/results/NAME [-j 3] [--seed 1] [--role refine] [--task a,b]
//
// --reference scores the dataset's own answers: a check that fails those fails no model, so it says how far a score can go.
// --local asks llama-server as the phone does (LocalModel.ets): Qwen3.5's template, temperature 0.2, top_p 0.95, context
// 16384 (a longer request is an error, as on the phone). The requests are the dataset's, whose system prompt is already cut.
// Writes OUT/answers.jsonl (a run goes on where it stopped) and OUT/summary.json. Not measured by it: whether the
// change is the one asked for (tools/behaviour.js), chat and display text beyond their form.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const http = require('node:http')
const root = path.join(__dirname, '..')
const harness = path.resolve(process.env.VERA_HARNESS || path.join(root, '..', 'vera-probe-dynamic', 'tools', 'vera-harness'))
const {loadVera} = require(path.join(harness, 'source-loader'))
const {applyRepair} = loadVera('VeraRepair')
const {compileVeraSource, spliceWidget} = loadVera('VeraCompiler')
const {checkPlainProgram} = loadVera('agent/AgentSurfaceEdit')
const {parseSection, stillWorks, foundTargets} = loadVera('agent/AgentCustom')
const {compositionFromJson, composeFrom} = loadVera('VeraComposition')
const {writtenSectionAt} = loadVera('agent/AgentSectionEdit')
const {checkWidgetProgram} = loadVera('agent/AgentWidget')
const qwen = loadVera('QwenTemplate')
// Not in an app before the on-device model edited collapsed programs.
const fill = fs.existsSync(path.join(harness, '../../entry/src/main/ets/vera/LocalPassthrough.ets')) ? loadVera('LocalPassthrough').fillState : null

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
const CONTEXT = 16384
// A repair is answered by edits within 2000 tokens (EDIT_TOKENS in AgentRepair.ets and AgentCustom.ets), a widget's within its own.
const BUDGET = {section: 6000, 'section-edit': 6000, 'program-edit': 8000, 'program-rewrite': 8000, 'program-repair': 2000, widget: 3000}

const load = role => fs.readFileSync(path.join(data, 'eval', role + '.jsonl'), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
const keyOf = r => crypto.createHash('sha256').update(JSON.stringify(r.messages.slice(0, -1))).digest('hex').slice(0, 16)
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
function section(row, reply, declineExpected) {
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
  const file = path.join(root, 'capture', m.run, m.label, 'composition.json')
  const c = fs.existsSync(file) ? compositionFromJson(fs.readFileSync(file, 'utf8')) : null
  const at = c ? writtenSectionAt(c) : -1
  if (at < 0) return {pass: null, stage: 'not measured', why: 'no screen with one written section'}
  spec.criteria = c.blocks[at].literal.criteria
  const copy = c.copy()
  copy.blocks[at].literal = spec
  const source = composeFrom(copy)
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
function score(row, reply, calls) {
  const {task, turn} = row.metadata
  const decline = /decline/.test(turn)
  if (task === 'program-edit') return programEdit(row, reply, decline)
  if (task === 'program-repair' || (task === 'program-rewrite' && turn !== 'refine')) return programEdit(row, reply, false)
  if (task === 'program-rewrite') return rewrite(row, reply)
  if (task === 'section' || task === 'section-edit') return section(row, reply, decline)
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

async function ask(row) {
  const messages = row.messages.slice(0, -1).map(m => {
    const c = Object.assign({}, m)
    if (c.tool_calls) c.tool_calls = c.tool_calls.map(t => ({type: 'function', id: t.id, function: t.function}))
    return c
  })
  const tools = row.tools && row.tools.length ? row.tools : null
  const prompt = qwen.renderQwen35Prompt(messages, tools)
  // node:http and not fetch: fetch gives up when the answer's first byte takes over five minutes.
  const post = (where, body) => new Promise((resolve, reject) => {
    const req = http.request(url + where, {method: 'POST', headers: {'Content-Type': 'application/json'}}, res => {
      const parts = []
      res.on('data', d => parts.push(d))
      res.on('end', () => {
        const text = Buffer.concat(parts).toString('utf8')
        if (res.statusCode !== 200) reject(Error('llama-server HTTP ' + res.statusCode + ' ' + text.slice(0, 200)))
        else try { resolve(JSON.parse(text)) } catch (e) { reject(e) }
      })
      res.on('error', reject)
    })
    req.on('error', reject)
    req.end(JSON.stringify(body))
  })
  const n = (await post('/tokenize', {content: prompt, add_special: false, parse_special: true})).tokens.length
  if (n > CONTEXT) return {reply: '', calls: [], finish: 'error', tokens: {prompt: n, out: 0}, error: 'longer than the context'}
  const {task, role} = row.metadata
  const budget = role === 'repair' && task !== 'widget' ? 2000 : BUDGET[task] || 2000
  const body = await post('/completion', {prompt, n_predict: Math.min(budget, CONTEXT - n), temperature: 0.2, top_p: 0.95,
    seed, cache_prompt: true, special: false})
  const parsed = qwen.parseQwen35Reply(body.content, tools)
  return {reply: parsed.toolCalls.length ? parsed.content : body.content, calls: parsed.toolCalls, finish: body.stop_type === 'limit' ? 'length' : 'stop',
    tokens: {prompt: n, out: body.tokens_predicted}, ms: body.timings ? Math.round(body.timings.prompt_ms + body.timings.predicted_ms) : 0}
}

async function main() {
  fs.mkdirSync(out, {recursive: true})
  const file = path.join(out, 'answers.jsonl')
  const done = new Map(fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).map(a => [a.key, a]) : [])
  const roles = ['refine', 'repair', 'language'].filter(r => !onlyRole || r === onlyRole)
  const LAST = ['chat', 'catalogue-content', 'ask-text']
  const rows = roles.flatMap(load).filter(r => !onlyTasks || onlyTasks.split(',').includes(r.metadata.task))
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
        label: row.metadata.label, change: row.metadata.change}, got, verdict)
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
  fs.writeFileSync(path.join(out, 'summary.json'), JSON.stringify({data, seed: reference ? null : seed, asked: answers.length, of: rows.length, by}, null, 1) + '\n')
  for (const [k, t] of Object.entries(by)) console.log(k.padEnd(44), (t.pass + '/' + t.measured).padStart(8), JSON.stringify(t.stages))
}
main().catch(e => { console.error(e); process.exit(1) })
