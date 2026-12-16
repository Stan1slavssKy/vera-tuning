'use strict'
const assert = require('node:assert/strict')
const {execFile} = require('node:child_process')
const {createHash} = require('node:crypto')
const {once} = require('node:events')
const fs = require('node:fs')
const http = require('node:http')
const os = require('node:os')
const path = require('node:path')
const {test} = require('node:test')
const {promisify} = require('node:util')
const {gunzipSync} = require('node:zlib')

const exec = promisify(execFile)
const root = path.resolve(__dirname, '..')
const sibling = name => path.resolve(root, '..', name)
const firstExisting = paths => paths.find(file => fs.existsSync(file))
const commandPath = name => name.includes('/') ? path.resolve(name) : name
const harness = path.resolve(process.env.VERA_HARNESS ||
  firstExisting(['vera-v3-data', 'vera-probe-rag', 'vera-probe-dynamic'].map(name => sibling(name + '/tools/vera-harness'))) ||
  sibling('vera-probe-rag/tools/vera-harness'))
const localTokenizer = sibling('deal-llm-grammar-benchmark/.deps/hf-qwen2.5-coder-1.5b')
const tokenizer = process.env.VERA_TOKENIZER ? path.resolve(process.env.VERA_TOKENIZER) :
  fs.existsSync(path.join(localTokenizer, 'tokenizer.json')) ? localTokenizer : undefined
const python = commandPath(process.env.PYTHON || firstExisting([
  path.join(root, '.venv/bin/python'), sibling('vera-tuning/.venv/bin/python')
]) || 'python3')
const typescript = process.env.VERA_TYPESCRIPT_PATH || firstExisting(['/usr/share/nodejs/typescript'])
const integration = {skip: !tokenizer ? 'Set VERA_TOKENIZER to the Qwen2.5 model directory' :
  !process.env.VERA_HARNESS && !fs.existsSync(path.join(harness, 'source-loader.js')) ?
    'Set VERA_HARNESS to the Vera app tools/vera-harness directory' : false}
const scratch = path.join(os.tmpdir(), 'vera-one-shot-test')
const dataDir = path.join(root, 'data/v4')
const phoneFile = firstExisting(['phone.jsonl', 'phone.jsonl.gz'].map(file => path.join(dataDir, 'eval', file)))
const promptMarker = 'PRIVATE_SYNTHETIC_PROMPT_7e21'
const referenceMarker = 'HELD_OUT_SYNTHETIC_ANSWER_82cf'
const read = file => fs.readFileSync(file, 'utf8')
const json = file => JSON.parse(read(file))
const jsonl = file => read(file).trim().split('\n').map(line => JSON.parse(line))
const hash = value => createHash('sha256').update(value).digest('hex')

function chat(query) {
  return {
    metadata: {role: 'language', task: 'chat', turn: 'answer', label: 'synthetic'},
    messages: [
      {role: 'system', content: `${promptMarker} — Réponds brièvement.`},
      {role: 'user', content: query},
      {role: 'assistant', content: referenceMarker}
    ]
  }
}

const completion = (content = 'Réponse de test.', overrides = {}) => ({
  content, stop_type: 'eos', truncated: false, tokens_predicted: 6, tokens_evaluated: 123, ...overrides
})

function assertPrivate(text, where) {
  for (const marker of [promptMarker, referenceMarker]) {
    assert.ok(!text.includes(marker), `${where} contains ${marker}`)
  }
}

async function runCli(t, {rows, selection, responses = [], flags = [], model = tokenizer, exit = 0}) {
  fs.mkdirSync(scratch, {recursive: true})
  const dir = fs.mkdtempSync(path.join(scratch, 'one-shot-'))
  t.after(() => fs.rmSync(dir, {recursive: true, force: true}))
  const out = path.join(dir, 'results')
  const requests = []
  const server = http.createServer((req, res) => {
    const request = {method: req.method, url: req.url, contentType: req.headers['content-type'], bytes: ''}
    const respond = responses[requests.length] || (res => res.end(JSON.stringify(completion())))
    requests.push(request)
    req.setEncoding('utf8')
    req.on('data', chunk => { request.bytes += chunk })
    req.on('end', () => respond(res))
  })
  t.after(() => new Promise(resolve => {
    server.close(resolve)
    server.closeAllConnections()
  }))
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  const local = `http://127.0.0.1:${server.address().port}/model/`
  const data = rows ? path.join(dir, 'data') : dataDir
  const capture = path.join(dir, 'no-capture')
  const args = [...selection, '--local', local, '--data', data, '--tokenizer', model, '--capture', capture, '-o', out]
  if (rows) {
    fs.mkdirSync(path.join(data, 'eval'), {recursive: true})
    fs.writeFileSync(path.join(data, 'eval/language.jsonl'), rows.map(row => JSON.stringify(row)).join('\n') + '\n')
    const fixtures = path.join(dir, 'fixtures.json')
    fs.writeFileSync(fixtures, JSON.stringify({schemaVersion: 1, cases: {}}))
    args.push('--fixtures', fixtures)
  }
  const env = {...process.env, PYTHON: python, VERA_HARNESS: harness, TMPDIR: dir, PYTHONDONTWRITEBYTECODE: '1'}
  if (typescript) env.VERA_TYPESCRIPT_PATH = commandPath(typescript)
  const result = await exec(process.execPath, [path.join(__dirname, 'one-shot.js'), ...args, ...flags], {
    cwd: dir, env, timeout: 150000, killSignal: 'SIGKILL'
  }).catch(error => {
    if (!Number.isInteger(error.code)) throw error
    return error
  })
  assertPrivate(result.stdout, 'stdout')
  assertPrivate(result.stderr, 'stderr')
  assert.equal(result.code ?? 0, exit, result.stderr || result.stdout)
  if (!fs.existsSync(out)) return {requests, stderr: result.stderr}
  for (const file of fs.readdirSync(out)) assertPrivate(read(path.join(out, file)), file)
  const manifest = json(path.join(out, 'manifest.json'))
  const summary = json(path.join(out, 'summary.json'))
  assert.equal(result.stderr, '')
  assert.deepEqual(JSON.parse(result.stdout), summary.total)
  assert.equal(manifest.endpoint, local + 'completion')
  return {requests, manifest, summary, answers: jsonl(path.join(out, 'answers.jsonl')),
    attempts: jsonl(path.join(out, 'attempts.jsonl'))}
}

function checkDispatches({requests, manifest, answers, attempts, summary}, ids, statuses) {
  assert.deepEqual(requests.map(({method, url}) => [method, url]), ids.map(() => ['POST', '/model/completion']))
  for (const records of [manifest.cases, attempts, answers]) assert.deepEqual(records.map(r => r.id), ids)
  assert.deepEqual(answers.map(answer => answer.status), statuses)
  assert.equal(summary.total.selected, ids.length)
  assert.equal(summary.total.attempted, ids.length)
  assert.equal(summary.total.received, statuses.filter(status => status !== 'transport-error').length)
  const tally = {}
  for (const status of statuses) tally[status] = (tally[status] || 0) + 1
  assert.deepEqual(summary.total.statuses, tally)
  return requests.map(({contentType, bytes}, i) => {
    assert.equal(contentType, 'application/json')
    const body = JSON.parse(bytes)
    const item = manifest.cases[i]
    assert.equal(hash(body.prompt), item.promptSha256)
    assert.ok(!bytes.includes(referenceMarker), 'completion request contains the held-out answer')
    assert.match(item.requestHash, /^[a-f0-9]{64}$/)
    assert.equal(attempts[i].requestHash, item.requestHash)
    assert.equal(answers[i].requestHash, item.requestHash)
    assert.equal(answers[i].attempts, 1)
    assert.equal(answers[i].promptTokens, item.promptTokens)
    assert.equal(answers[i].effectiveBudget, item.effectiveBudget)
    assert.equal(body.n_predict, item.effectiveBudget)
    return body
  })
}

async function referencePrompt(row) {
  const code = `
import json, sys
from pathlib import Path
from jinja2 import Environment
from tokenizers import Tokenizer
row = json.loads(sys.argv[1])
env = Environment()
env.filters['tojson'] = lambda value: json.dumps(value, ensure_ascii=False)
template = env.from_string(Path(sys.argv[2]).read_text(encoding='utf-8'))
prompt = template.render(messages=row['messages'][:-1], tools=row.get('tools'), add_generation_prompt=True)
tok = Tokenizer.from_file(sys.argv[3])
tok.no_truncation()
tok.no_padding()
print(json.dumps({'prompt': prompt, 'tokens': len(tok.encode(prompt, add_special_tokens=False).ids)}))
`
  const {stdout} = await exec(python, ['-B', '-c', code, JSON.stringify(row),
    path.join(root, 'train/qwen2.5-chat-template.jinja'), path.join(tokenizer, 'tokenizer.json')], {timeout: 30000})
  return JSON.parse(stdout)
}

test('--case makes exactly one completion POST with the held-out answer omitted and the Qwen budget clamped', integration, async t => {
  const row = chat('Selected long example.\n' + ' lap'.repeat(6500))
  const expected = await referencePrompt(row)
  const run = await runCli(t, {
    rows: [chat('Unselected canary.'), row], selection: ['--case', 'language:2'],
    flags: ['--ctx', '8192', '--seed', '0', '--lora-id', '2']
  })
  const [body] = checkDispatches(run, ['language:2'], ['structure-only'])
  const expectedBudget = 8192 - expected.tokens
  assert.ok(expectedBudget > 0 && expectedBudget < 2000)
  assert.equal(run.manifest.tokenizerSha256, hash(fs.readFileSync(path.join(tokenizer, 'tokenizer.json'))))
  assert.equal(run.manifest.cases[0].promptTokens, expected.tokens)
  assert.equal(run.manifest.cases[0].requestedBudget, 2000)
  assert.equal(run.summary.total.budgetClamped, 1)
  assert.deepEqual({...body, prompt: hash(body.prompt)}, {
    prompt: hash(expected.prompt), n_predict: expectedBudget, seed: 0, temperature: 0.2, top_p: 0.95,
    stream: false, special: false, cache_prompt: false, lora: [{id: 2, scale: 1}]
  })
  const [answer] = run.answers
  assert.equal(answer.reply, completion().content)
  assert.equal(answer.structural.pass, true)
  assert.equal(answer.behavior.pass, null)
  assert.equal(answer.serverPromptTokens, completion().tokens_evaluated)
})

test('--suite makes one POST per selected case and never retries malformed, timeout or truncated responses', integration, async t => {
  const queries = ['Malformed JSON.', 'Invalid response shape.', 'Never finishes.', 'Context cut.', 'Output cut.', 'Still runs.']
  const send = body => res => res.end(JSON.stringify(body))
  const run = await runCli(t, {
    rows: queries.map(chat), selection: ['--suite', 'language'], flags: ['--timeout-ms', '500'], exit: 1,
    responses: [res => res.end('{oops'), send({content: 42}), res => res.write('{"content":'),
      send(completion('Cut mid-context', {truncated: true})), send(completion('Cut mid-answer', {stop_type: 'limit'}))]
  })
  const bodies = checkDispatches(run, queries.map((_, i) => `language:${i + 1}`),
    ['transport-error', 'transport-error', 'transport-error', 'context-truncation', 'output-truncation', 'structure-only'])
  bodies.forEach(({prompt}, i) => assert.ok(prompt.includes(`\n${queries[i]}<|im_end|>`)))
  for (const [i, error] of ['invalid JSON response', 'unexpected completion response', 'generation timed out'].entries()) {
    assert.equal(run.answers[i].error, error)
    assert.equal(run.answers[i].raw, undefined)
  }
  assert.deepEqual(run.summary.total.structural, {measured: 1, passed: 1})
})

test('context preflight rejects the entire suite before any HTTP request when one prompt leaves no room', integration, async t => {
  const run = await runCli(t, {
    rows: [chat('Fits.'), chat(' lap'.repeat(9000))], selection: ['--suite', 'language'], flags: ['--ctx', '8192'], exit: 1
  })
  assert.match(run.stderr, /language:2: \d+ prompt tokens leave no generation room in 8192/)
  assert.deepEqual(run.requests, [])
  assert.equal(run.manifest, undefined)
})

test('tokenizer preflight failure sends no HTTP request and creates no results', integration, async t => {
  const run = await runCli(t, {
    rows: [chat('Fits.')], selection: ['--case', 'language:1'], model: 'missing-tokenizer', exit: 1
  })
  assert.match(run.stderr, /tokenizer preflight failed:/)
  assert.deepEqual(run.requests, [])
  assert.equal(run.manifest, undefined)
})

for (const mutate of [false, true]) {
  test(`frozen phone:44 ${mutate ? 'rejects a structurally valid reply with the wrong buzz duration' : 'passes structure and the offline behavior fixture'}`,
    {skip: integration.skip || (!phoneFile && 'Frozen data/v4/eval/phone.jsonl[.gz] is unavailable')}, async t => {
      const bytes = fs.readFileSync(phoneFile)
      const lines = (phoneFile.endsWith('.gz') ? gunzipSync(bytes) : bytes).toString('utf8').split('\n').filter(Boolean)
      const reference = JSON.parse(lines[43]).messages.at(-1).content
      assert.ok(reference.includes('["duration", "120"]'))
      const reply = mutate ? reference.replace('["duration", "120"]', '["duration", "121"]') : reference
      const run = await runCli(t, {selection: ['--case', 'phone:44'], responses: [res => res.end(JSON.stringify(completion(reply)))]})
      const [body] = checkDispatches(run, ['phone:44'], [mutate ? 'model-failure' : 'pass'])
      assert.ok(!body.prompt.includes(reference))
      assert.equal(run.manifest.cases[0].behaviorCovered, true)
      const [answer] = run.answers
      assert.equal(answer.structural.pass, true)
      assert.equal(answer.legacyPhone.same, true)
      assert.equal(answer.behavior.pass, !mutate)
      if (mutate) assert.equal(answer.behavior.stage, 'effects')
      assert.deepEqual(run.summary.total.behavior, {measured: 1, passed: Number(!mutate)})
    })
}

// A countdown's end is the one thing a fixture could not reach: whenFinished runs from the ticker's handler, which
// accumulates the milliseconds each tick carries, so the fixed clock was never what stood in the way -- a tick was.
test('a behaviour fixture drives a countdown to its end and sees what the timer does there',
  {skip: !typescript ? 'Set VERA_TYPESCRIPT_PATH to the TypeScript library directory' :
    !fs.existsSync(path.join(harness, 'source-loader.js')) ? 'Set VERA_HARNESS to the Vera app tools/vera-harness directory' : false},
  () => {
    process.env.VERA_TYPESCRIPT_PATH = commandPath(typescript)
    const {loadVera} = require(path.join(harness, 'source-loader'))
    const score = require('./one-shot-behavior').createBehavior(loadVera)
    // The timer of VeraTemplates.ets's countdown fragment, cut to what whenFinished needs: a tick accumulates into
    // state, and crossing the limit calls the hole once and stops the clock.
    const program = body => `import * as ui from "std/ui"
import * as sdk from "std/sdk"

@jsonable
class AppState {
  elapsedMs: number;
  running: boolean;
  note: string;
}

function init(): AppState {
  return {elapsedMs: 0, running: false, note: ""};
}

function limitMs(state: AppState): number {
  return 5000;
}

function whenFinished(pick: number): number {
${body}
}

function onFinishedAnswer(state: AppState, value: string): AppState {
  return {elapsedMs: state.elapsedMs, running: state.running, note: value};
}

function toggleRunning(state: AppState, value: boolean): AppState {
  return {elapsedMs: state.elapsedMs, running: value, note: state.note};
}

function onTick(state: AppState, elapsedMs: number): AppState {
  if (!state.running) { return state; }
  let limit: number = limitMs(state);
  let next: number = state.elapsedMs + elapsedMs;
  if (next >= limit) {
    let ignored: number = whenFinished(0);
    return {elapsedMs: limit, running: false, note: state.note};
  }
  return {elapsedMs: next, running: true, note: state.note};
}

function view(state: AppState): ui.View {
  let sections: ui.View[] = [];
  let remainingSec: number = limitMs(state) / 1000 - state.elapsedMs / 1000;
  if (remainingSec < 0) { remainingSec = 0; }
  let clock: ui.View[] = [];
  clock.push(ui.Ticker("default", "timer", 1000, state.running, "onTick"));
  clock.push(ui.NumberText("display", remainingSec, "", "s left", 1));
  clock.push(ui.Toggle("default", "Start the timer", state.running, "toggleRunning"));
  clock.push(ui.When(remainingSec <= 0, ui.InsetBanner("success", "Time is up", "The countdown has finished.", "", "", "check")));
  sections.push(ui.Section("content", "Countdown", "", clock));
  return ui.Screen("default", sections);
}
`
    const buzz = '  sdk.call("SensorServiceKit.vibrator.vibrate", ["duration", "400"], "onFinishedAnswer");\n  return 0;'
    const effects = [{target: 'SensorServiceKit.vibrator.vibrate', values: {duration: '400'}}]
    const run = (body, steps) => score(program(body), {steps, see: ['Time is up'], effects})
    const start = {select: 'Start the timer', value: true}
    const tick = {select: {kind: 'ticker'}, value: 5000}

    const done = run(buzz, [start, tick])
    assert.equal(done.why, '')
    assert.equal(done.pass, true)

    // The hole's own default body, which is what the host leaves when the model gives nothing usable. The screen still
    // says the countdown finished, so only the effect tells the two apart: a fixture that asserted the text alone
    // would call doing nothing a pass.
    const idle = run('  return 0;', [start, tick])
    assert.equal(idle.pass, false)
    assert.equal(idle.stage, 'effects')
    assert.match(idle.why, /missing effect 0: SensorServiceKit\.vibrator\.vibrate/)

    // A stopped countdown ticks on no phone, and its handler returns the state untouched.
    const stopped = run(buzz, [tick])
    assert.equal(stopped.pass, false)
    assert.equal(stopped.stage, 'step')
    assert.match(stopped.why, /no enabled rendered control/)

    // The handler reads milliseconds; five of them is less than one interval, so it is a fixture written in seconds.
    const seconds = run(buzz, [start, {select: {kind: 'ticker'}, value: 5}])
    assert.equal(seconds.pass, false)
    assert.match(seconds.why, /ticker needs whole milliseconds above zero, at least its 1000 ms interval/)
  })
