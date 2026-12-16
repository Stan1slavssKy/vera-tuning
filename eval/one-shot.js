// One frozen request, one generation, no second chance: what the model answers at the first attempt, as the phone asks it.
//
//   node eval/one-shot.js --list
//   node eval/one-shot.js --case phone:44 --local http://127.0.0.1:8091 --tokenizer DIR -o eval/results/NAME
//   node eval/one-shot.js --suite all --local http://127.0.0.1:8091 --tokenizer DIR --ctx 16384 -o eval/results/NAME
//
// Unlike eval/run.js it never retries, never repairs, and writes a manifest of exactly what was asked (prompt hash, token
// count, the budget after the context clamp) beside the answers, so a run can be told apart from another. Each answer is
// scored twice: `structural` is eval/run.js's own check (does it compile, run, call only what was found), `behavior` is
// eval/one-shot-behavior.js stepping through the screen for the cases eval/one-shot-fixtures.json covers. --ctx must match
// the llama-server slot; at 8192 the generation budget of most frozen cases is clamped (train/context-audit.py counts how
// many). A section the app composes from a capture/ run (anything but metadata.source=new-section) cannot be built offline:
// without --capture pointing at that capture, or a fixture carrying the composition, it comes out "not covered", not failed.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const http = require('node:http')
const https = require('node:https')
const {createHash} = require('node:crypto')
const {spawnSync} = require('node:child_process')
const {parseArgs, isDeepStrictEqual} = require('node:util')

const ROOT = path.resolve(__dirname, '..')
const VERSION = 1
const ROLES = ['language', 'phone', 'refine', 'repair']
const SAMPLING = {temperature: 0.2, top_p: 0.95}
const USAGE = 'node eval/one-shot.js (--case ROLE:N | --suite all|ROLE) --local URL --tokenizer DIR -o NEW_DIR [--data DIR] [--ctx 8192|16384] [--harness DIR] [--capture DIR] [--fixtures FILE] [--lora-id N] [--seed N] [--timeout-ms N]\nnode eval/one-shot.js --list [--data DIR]'
const hash = value => createHash('sha256').update(value).digest('hex')
const hashJson = value => hash(JSON.stringify(value))
const isRecord = value => value !== null && typeof value === 'object' && !Array.isArray(value)
const loadJson = file => JSON.parse(fs.readFileSync(file, 'utf8'))
const no = (stage, why) => ({pass: false, stage, why})
const uncovered = why => ({pass: null, stage: 'not covered', why})

function postCompletion(endpoint, body, timeout) {
  return new Promise((resolve, reject) => {
    const client = endpoint.protocol === 'https:' ? https : http
    const bytes = JSON.stringify(body)
    let timer
    const req = client.request(endpoint, {method: 'POST', agent: false, headers: {'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(bytes)}}, res => {
      const chunks = []
      let size = 0
      res.on('data', chunk => {
        size += chunk.length
        if (size > 8 * 1024 * 1024) req.destroy(Error('response exceeds 8 MiB'))
        else chunks.push(chunk)
      })
      res.on('error', reject)
      res.on('end', () => {
        if (res.statusCode !== 200) { reject(Error('HTTP ' + res.statusCode)); return }
        try { resolve(JSON.parse(Buffer.concat(chunks).toString('utf8'))) } catch { reject(Error('invalid JSON response')) }
      })
    })
    req.on('error', reject)
    req.on('close', () => clearTimeout(timer))
    timer = setTimeout(() => req.destroy(Error('generation timed out')), timeout)
    req.end(bytes)
  })
}

function countedPrompts(cases, tokenizer) {
  const input = cases.map(({id, prompt}) => JSON.stringify({id, prompt})).join('\n') + '\n'
  const run = spawnSync(process.env.PYTHON || 'python3', [path.join(ROOT, 'train', 'context-audit.py'), '--model', tokenizer, '--prompts-jsonl', '-'], {
    input, encoding: 'utf8', maxBuffer: 8 * 1024 * 1024, timeout: 120000
  })
  if (run.error || run.status !== 0) throw Error('tokenizer preflight failed: ' + (run.error?.message || run.stderr.trim() || run.stdout.slice(0, 400)))
  const records = run.stdout.trim().split('\n').map(l => JSON.parse(l))
  if (records.length !== cases.length || records.some((r, i) => r.id !== cases[i].id || !Number.isSafeInteger(r.prompt_tokens) || r.prompt_tokens <= 0)) {
    throw Error('tokenizer returned invalid counts')
  }
  return records.map(r => r.prompt_tokens)
}

function structuredCalls(calls) {
  if (!Array.isArray(calls)) throw Error('not a list of tool calls')
  return calls.map(call => {
    const fn = call.function || call
    const args = typeof fn.arguments === 'string' ? JSON.parse(fn.arguments) : fn.arguments
    if (typeof fn.name !== 'string' || !isRecord(args)) throw Error('invalid tool name or arguments object')
    return {name: fn.name, args}
  })
}

function chatDecision(row, reply, calls) {
  if (/<\/?tool_call\b/.test(reply)) return no('tool format', 'unparsed tool-call markup')
  if (row.metadata.turn !== 'tool-call') return calls.length ? no('routing', 'called a tool instead of answering') :
    reply.trim() ? {pass: true, stage: '', why: ''} : no('form', 'empty reply')
  if (!calls.length) return no('routing', 'answered instead of calling a tool')
  let actual
  try { actual = structuredCalls(calls) } catch { return no('tool arguments', 'invalid arguments object') }
  const names = new Set((row.tools || []).map(t => (t.function || t).name))
  if (actual.some(c => !names.has(c.name))) return no('tool name', 'tool not offered in prompt')
  const expected = structuredCalls(row.messages.at(-1).tool_calls)
  if (!isDeepStrictEqual(actual.map(c => c.name), expected.map(c => c.name))) return no('tool name', 'call sequence differs from reference')
  if (!isDeepStrictEqual(actual, expected)) return no('tool arguments', 'arguments differ from reference')
  return {pass: true, stage: '', why: ''}
}

function outcomeFor(item, result, qwen, legacy, behavior, capture) {
  const {row, fixture} = item
  const out = {raw: result.content, stopType: result.stop_type, generatedTokens: result.tokens_predicted, serverPromptTokens: result.tokens_evaluated, timings: result.timings}
  if (result.truncated === true) return {...out, status: 'context-truncation'}
  if (['limit', 'length'].includes(result.stop_type)) return {...out, status: 'output-truncation'}
  if (!['word', 'eos', 'stop'].includes(result.stop_type)) return {...out, status: 'transport-error', error: 'unrecognized generation stop_type'}
  const completeCalls = (result.content.match(/<tool_call>/g) || []).length === (result.content.match(/<\/tool_call>/g) || []).length
  const parsed = row.metadata.task === 'chat' && completeCalls ? qwen.parseQwenReply(result.content) : {content: result.content, toolCalls: []}
  const reply = parsed.content, calls = parsed.toolCalls
  let source
  const structural = legacy.score(row, reply, calls, {capture, base: fixture?.base, composition: fixture?.composition, onProgram: s => { source = s }})
  const legacyPhone = row.set === 'phone' ? legacy.phoneOf(row, reply) : undefined
  const record = {...out, reply, calls, structural, legacyPhone}
  if (structural.stage === 'harness') return {...record, status: 'harness-error'}
  if (row.metadata.task === 'chat') {
    const chat = chatDecision(row, reply, calls)
    return {...record, chat, behavior: uncovered('chat answer correctness is not scored'), status: chat.pass ? 'structure-only' : 'model-failure'}
  }
  // A check the harness could not run -- a section the app composes from a capture/ run that is not here, without --capture
  // or a fixture of its own -- is not measured, and not the model's failure either.
  if (structural.pass === null) return {...record, behavior: uncovered(structural.why), status: 'not-covered'}
  if (!fixture?.behavior) return {...record, behavior: uncovered('no behavioral fixture'),
    status: structural.pass === true ? 'structure-only' : 'model-failure'}
  if (structural.pass !== true || !source) return {...record, behavior: no('structure', 'no structurally valid composed program'), status: 'model-failure'}
  const witness = behavior(source, fixture.behavior)
  return {...record, behavior: witness, status: witness.stage === 'fixture' ? 'harness-error' : witness.pass ? 'pass' : 'model-failure'}
}

function summaryOf(answers) {
  const totals = () => ({selected: 0, attempted: 0, received: 0, budgetClamped: 0, staleFixtures: 0,
    structural: {measured: 0, passed: 0}, behavior: {measured: 0, passed: 0}, chat: {measured: 0, passed: 0}, statuses: {}})
  const total = totals(), by = {}
  for (const a of answers) {
    const key = [a.set, a.task, a.turn].join(' / ')
    for (const t of [total, by[key] ||= totals()]) {
      t.selected++
      t.attempted += a.attempts
      t.received += Number(a.raw !== undefined)
      t.budgetClamped += Number(a.effectiveBudget < a.requestedBudget)
      t.staleFixtures += Number(a.fixtureStale === true)
      t.statuses[a.status] = (t.statuses[a.status] || 0) + 1
      if (a.status === 'harness-error') continue
      for (const field of ['structural', 'behavior', 'chat']) {
        if (typeof a[field]?.pass !== 'boolean') continue
        t[field].measured++
        t[field].passed += Number(a[field].pass)
      }
    }
  }
  return {schemaVersion: VERSION, total, by}
}

function positiveInt(value, name, min = 1) {
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(Number(value)) || Number(value) < min) throw Error('invalid ' + name)
  return Number(value)
}

async function main(args) {
  const opts = {help: {type: 'boolean'}, list: {type: 'boolean'}}
  for (const key of ['case', 'suite', 'local', 'tokenizer', 'data', 'ctx', 'harness', 'capture', 'fixtures', 'lora-id', 'seed', 'timeout-ms', 'out']) opts[key] = {type: 'string'}
  opts.out.short = 'o'
  const {values: v} = parseArgs({args, options: opts})
  if (v.help) { console.log(USAGE); return }
  if (!v.list && (Boolean(v.case) === Boolean(v.suite) || !v.local || !v.tokenizer || !v.out)) throw Error(USAGE)
  const data = path.resolve(v.data || path.join(ROOT, 'data/v4'))
  if (v.harness) process.env.VERA_HARNESS = path.resolve(v.harness)
  // The two doors a scored program has to the network (source-loader.js); llama-server itself is reached over plain http,
  // so the process cannot be cut off from the network altogether (tools/vera-harness/runtime-baseline.js does that).
  const offline = async () => { throw Error('a scored program may not reach the network') }
  globalThis.__veraResolve = offline
  globalThis.__veraHttp = offline
  // eval/run.js resolves the copy of the app, from VERA_HARNESS or its own sibling default: one place, not two.
  const legacy = require('./run')
  const harness = legacy.harness
  const cases = ROLES.flatMap(set => legacy.evalFile(data, set) ? legacy.load(data, set).map((row, i) => ({row, set, id: `${set}:${i + 1}`})) : [])
  if (!cases.length) throw Error('no frozen eval cases in ' + data)
  if (v.list) {
    for (const {id, row} of cases) console.log([id, row.metadata.task, row.metadata.turn, row.metadata.label].join('\t'))
    return
  }
  const selected = cases.filter(c => v.case ? c.id === v.case : v.suite === 'all' || c.set === v.suite)
  if (!selected.length) throw Error('no cases match selector')
  const ctx = positiveInt(v.ctx || '16384', '--ctx')
  if (![8192, 16384].includes(ctx)) throw Error('--ctx must be 8192 or 16384 and match the llama-server slot')
  const seed = positiveInt(v.seed || '1', '--seed', 0)
  const timeout = positiveInt(v['timeout-ms'] || '600000', '--timeout-ms')
  if (timeout > 2147483647) throw Error('--timeout-ms exceeds the timer limit')
  const lora = v['lora-id'] === undefined ? [] : [{id: positiveInt(v['lora-id'], '--lora-id', 0), scale: 1}]
  const endpoint = new URL(v.local)
  if (!['http:', 'https:'].includes(endpoint.protocol) || endpoint.username || endpoint.password || endpoint.search || endpoint.hash) throw Error('expected a plain llama-server URL')
  endpoint.pathname = endpoint.pathname.replace(/\/$/, '') + '/completion'
  const fixturesFile = v.fixtures ? path.resolve(v.fixtures) : path.join(__dirname, 'one-shot-fixtures.json')
  const fixtures = loadJson(fixturesFile)
  if (fixtures.schemaVersion !== VERSION || !isRecord(fixtures.cases)) throw Error('invalid fixture manifest')
  const {loadVera} = require(path.join(harness, 'source-loader'))
  const qwen = loadVera('QwenTemplate')
  const behavior = require('./one-shot-behavior').createBehavior(loadVera)
  const capture = v.capture ? path.resolve(v.capture) : undefined
  const defaultFixtures = !v.fixtures
  for (const item of selected) {
    const {row, id} = item
    item.fixture = fixtures.cases[id]
    const {messages, tools, budget} = legacy.requestOf(row)
    item.requestHash = hashJson({messages, tools, budget})
    item.prompt = qwen.renderQwenPrompt(messages, tools)
    item.requestedBudget = budget
    if (item.fixture && (!isRecord(item.fixture) || item.fixture.requestHash !== item.requestHash)) {
      // A fixture of the frozen set that no longer names this request covers nothing. It is dropped rather than failing a
      // run against another dataset, and said out loud: manifest.json, the answer and summary.total.staleFixtures.
      if (!defaultFixtures) throw Error(id + ': fixture request hash does not match frozen request')
      item.fixture = undefined
      item.fixtureStale = true
    }
    if (item.fixture?.behavior) {
      let source
      const verdict = legacy.score(row, row.messages.at(-1).content || '', [], {capture, base: item.fixture.base, composition: item.fixture.composition, onProgram: s => { source = s }})
      const witness = verdict.pass && source ? behavior(source, item.fixture.behavior) : verdict
      if (!witness.pass) throw Error(id + ': fixture fails on reference: ' + witness.stage + ' ' + witness.why)
    }
  }
  const tokenizer = path.resolve(v.tokenizer)
  const counts = countedPrompts(selected, tokenizer)
  selected.forEach((item, i) => {
    item.promptTokens = counts[i]
    item.effectiveBudget = Math.min(item.requestedBudget, ctx - item.promptTokens)
    if (item.effectiveBudget <= 0) throw Error(`${item.id}: ${item.promptTokens} prompt tokens leave no generation room in ${ctx}`)
  })
  const out = path.resolve(v.out)
  fs.mkdirSync(out)
  const manifest = {schemaVersion: VERSION, data, endpoint: endpoint.href, harness, capture, ctx, seed, timeout, lora, sampling: SAMPLING,
    tokenizerSha256: hash(fs.readFileSync(path.join(tokenizer, 'tokenizer.json'))), fixtureSha256: hash(fs.readFileSync(fixturesFile)),
    cases: selected.map(c => ({id: c.id, requestHash: c.requestHash, promptSha256: hash(c.prompt), promptTokens: c.promptTokens,
      requestedBudget: c.requestedBudget, effectiveBudget: c.effectiveBudget, behaviorCovered: Boolean(c.fixture?.behavior),
      ...(c.fixtureStale ? {fixtureStale: true} : {})}))}
  fs.writeFileSync(path.join(out, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
  const answersFile = path.join(out, 'answers.jsonl'), attemptsFile = path.join(out, 'attempts.jsonl')
  const answers = []
  for (const item of selected) {
    const {id, set, row, prompt, promptTokens, effectiveBudget, requestedBudget, requestHash} = item
    const base = {id, set, task: row.metadata.task, turn: row.metadata.turn, label: row.metadata.label,
      attempts: 1, promptTokens, requestedBudget, effectiveBudget, requestHash,
      ...(item.fixtureStale ? {fixtureStale: true} : {})}
    fs.appendFileSync(attemptsFile, JSON.stringify({id, requestHash, dispatch: new Date().toISOString()}) + '\n')
    const started = Date.now()
    let result, outcome
    try {
      result = await postCompletion(endpoint, {prompt, n_predict: effectiveBudget, seed, ...SAMPLING,
        stream: false, special: false, cache_prompt: false, lora}, timeout)
      if (!isRecord(result) || typeof result.content !== 'string') throw Error('unexpected completion response')
    } catch (e) { outcome = {status: 'transport-error', error: e.message} }
    if (!outcome) {
      try { outcome = outcomeFor(item, result, qwen, legacy, behavior, capture) }
      catch (e) { outcome = {status: 'harness-error', raw: result.content, error: e.message} }
    }
    const record = {...base, ms: Date.now() - started, ...outcome}
    fs.appendFileSync(answersFile, JSON.stringify(record) + '\n')
    answers.push(record)
  }
  const summary = summaryOf(answers)
  if (summary.total.attempted !== selected.length || answers.length !== selected.length) throw Error('one-shot dispatch invariant violated')
  fs.writeFileSync(path.join(out, 'summary.json'), JSON.stringify(summary, null, 2) + '\n')
  console.log(JSON.stringify(summary.total))
  if (answers.some(a => ['transport-error', 'harness-error'].includes(a.status))) process.exitCode = 1
}

if (require.main === module) main(process.argv.slice(2)).catch(e => { console.error(e.message); process.exitCode = 1 })
module.exports = {postCompletion, chatDecision, outcomeFor, summaryOf}
