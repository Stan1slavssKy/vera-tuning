#!/usr/bin/env node
// Whether a change does what it was asked for: DeepSeek writes checks from the change and the screen alone (never the code),
// each is run on the program before and after in the app's own VM, and one that the program before already passes says nothing.
// A change whose check fails is read by a thinking judge shown both programs. $ARKESTR_API_KEY.
//
//   node tools/behaviour.js RAW_EXPORT -o OUT.jsonl [-n 200] [--split train] [-j 8] [--app HARNESS]
//   node tools/behaviour.js RAW_EXPORT -o OUT.jsonl --task section-edit -n 5000   every change of one kind
//   node tools/behaviour.js --rows FILE -o OUT.jsonl [-n 100]      first sections (tools/new-sections.js): does it do its need
//
// OUT: one line a change {key, label, task, change, verdict, checks, judge}; a run goes on where it stopped. Verdicts: ok (its
// checks pass), wrong (a check fails and the judge agrees), check-wrong (the judge does not), unseen (no check told the two apart;
// judged too), asked (the model gave no usable checks; judged too), not made (judged and the change is not there).
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const out = option('-o', '')
const wanted = Number(option('-n', '200'))
const split = option('--split', 'train')
const jobs = Number(option('-j', '8'))
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-probe-rag', 'tools', 'vera-harness')))
const rowsFile = option('--rows', '')
/** Asks no more once this many tokens were spent. */
const mostTokens = Number(option('--max-tokens', 'Infinity'))
const onlyTask = option('--task', '')
const data = args[0] || ''
if (!out || (!data && !rowsFile)) { console.error('usage: behaviour.js RAW_EXPORT -o OUT.jsonl'); process.exit(2) }
const {loadVera} = require(path.join(harness, 'source-loader'))
console.info = () => {}
const {applyRepair} = loadVera('VeraRepair')
const {compileVeraSource} = loadVera('VeraCompiler')
const {parseSection} = loadVera('agent/AgentCustom')
const {compositionFromJson, composeFrom} = loadVera('VeraComposition')
const {writtenSectionAt} = loadVera('agent/AgentSectionEdit')
const {collapseState, fillState} = loadVera('LocalPassthrough')
// The program with a section put in, as new-sections.js makes it.
const withSection = eval('(' + fs.readFileSync(path.join(__dirname, 'new-sections.js'), 'utf8').match(/function withSection[\s\S]*?\n}\n/)[0].trim() + ')')
const I = loadVera('VeraInterpreter')
const U = loadVera('VeraUi')

// ---- a screen as text, and a check on it ----

function lines(node, out) {
  const n = node, parts = []
  if (n.kind === 'empty') return out
  for (const k of ['text', 'label', 'value', 'alt']) if (typeof n[k] === 'string' && n[k]) parts.push(n[k])
  if (/number|progress|ticker|clock|date|time/.test(n.kind) && n.kind !== 'ticker' && n.kind !== 'timer') {
    if (/numberstat|numbertext|numberlistitem/.test(n.kind)) parts.push(n.prefix + U.formatVeraNumber(n.numberValue, n.decimals, n.minimumDigits) + n.suffix)
    else if (n.kind === 'clocktext') parts.push(n.prefix + U.formatVeraClock(n.numberValue) + n.suffix)
    else parts.push(String(n.numberValue))
  }
  if (n.options && n.options.length) parts.push('options: ' + n.options.join(' | '))
  if (n.series && n.series.length) parts.push('series: ' + n.series.join(', '))
  if (/toggle|checkbox/.test(n.kind)) parts.push(n.checked ? 'on' : 'off')
  if (parts.length || n.action) out.push(n.kind + (n.style && n.style !== 'default' ? '(' + n.style + ')' : '') + ': ' + parts.join(' · ') + (n.action ? '  -> ' + n.action + '(' + n.eventValue + ')' + (n.enabled ? '' : ' [disabled]') : ''))
  for (const c of n.children) lines(c, out)
  return out
}

class Play {
  constructor(source) {
    const c = compileVeraSource(source)
    this.handlers = c.handlers
    this.host = new U.UiHostEnvironment()
    this.vm = new I.VirtualMachine(I.deserializeVbc2(c.vbc2), this.host)
    this.state = this.vm.execute('init')
  }
  screen() { const o = []; for (const r of U.decodeVeraUi(this.vm.execute('view', [this.state]))) lines(r, o); return o }
  step(s) {
    const kind = this.handlers.get(s.handler)
    if (kind === undefined) throw Error('no handler ' + s.handler)
    const v = kind === 'number' ? new I.VeraNumberValue(Number(s.value) || 0) : kind === 'boolean' ? new I.VeraBooleanValue(s.value === true || s.value === 'true') : new I.VeraStringValue(String(s.value === undefined ? '' : s.value))
    this.host.effectsAllowed = true
    try { this.state = this.vm.execute(s.handler, [this.state, v]) } finally { this.host.effectsAllowed = false; this.host.pendingEffects = [] }
  }
}
const norm = s => String(s).toLowerCase().replace(/[, ]/g, '').replace(/\s+/g, ' ').trim()
/** '' when the check passes on the program, else what it did not find. */
function run(source, check) {
  try {
    const play = new Play(source)
    for (const s of check.steps || []) play.step(s)
    const text = norm(play.screen().join('\n'))
    for (const s of check.see || []) if (!text.includes(norm(s))) return 'does not show "' + s + '"'
    for (const s of check.notSee || []) if (text.includes(norm(s))) return 'shows "' + s + '"'
    return ''
  } catch (e) { return String(e.trapCode || e.message).slice(0, 120) }
}

// ---- the two programs of an example ----

function programsOf(r) {
  const m = r.metadata, user = r.messages[1].content, reply = r.messages[2].content
  if (m.task === 'section') {
    const p = user.match(/\n\nThe program so far, which the section joins \(do not repeat it\):\n([\s\S]*)$/)
    const after = p && parseSection(reply) ? withSection(p[1], reply) : null
    return after ? [p[1], after] : null
  }
  if (m.task === 'program-edit') {
    const base = user.match(/^The program:\n([\s\S]*?)\n\nIt was made for:/)
    const applied = base && applyRepair(base[1], reply)
    return applied && applied.source ? [base[1], applied.source] : null
  }
  const file = path.join(root, 'capture', m.run, m.label, 'composition.json')
  const c = fs.existsSync(file) ? compositionFromJson(fs.readFileSync(file, 'utf8')) : null
  const at = c ? writtenSectionAt(c) : -1
  const before = user.match(/The section as it is now[^\n]*\n([\s\S]*?)\n\nThe program so far/)
  if (at < 0 || !before || !parseSection(reply) || !parseSection(before[1])) return null
  const compose = text => { const copy = c.copy(); const spec = parseSection(text); spec.criteria = c.blocks[at].literal.criteria; copy.blocks[at].literal = spec; return composeFrom(copy) }
  return [compose(before[1]), compose(reply)]
}

// ---- asking ----

let calls = 0, tokens = 0
/** The lines two programs differ in: whole, and no line of either left out but those they share. */
function differs(a, b) {
  const f = ['a', 'b'].map((n, i) => { const p = path.join(require('node:os').tmpdir(), 'behaviour-' + process.pid + '-' + n + crypto.randomUUID()); fs.writeFileSync(p, [a, b][i]); return p })
  const r = require('node:child_process').spawnSync('diff', ['-U1', f[0], f[1]], {encoding: 'utf8'})
  f.forEach(p => fs.unlinkSync(p))
  return r.stdout.split('\n').slice(2).filter(l => !/^@@/.test(l)).join('\n')
}
async function ask(system, user, think) {
  const res = await fetch('https://api.deepseek.com/chat/completions', {method: 'POST',
    headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.ARKESTR_API_KEY},
    body: JSON.stringify(Object.assign({model: 'deepseek-flash', stream: false, temperature: 0, max_tokens: think ? 9000 : 2500, thinking: {type: think ? 'enabled' : 'disabled'},
      response_format: {type: 'json_object'}, messages: [{role: 'system', content: system}, {role: 'user', content: user}]}, think ? {reasoning_effort: 'low'} : {}))})
  const body = await res.json()
  if (!res.ok) throw Error('DeepSeek HTTP ' + res.status + ' ' + JSON.stringify(body).slice(0, 160))
  calls++
  tokens += body.usage.total_tokens
  return JSON.parse(body.choices[0].message.content)
}

const CHECKS = 'You test a change made to a small phone app. You are shown the change a person asked for, the screen before it and the screen after it ' +
  'as each is drawn when the app starts (one line an element: kind(style): its texts  -> the handler a tap or an input calls, with its value), the handlers ' +
  'of the changed app and what each takes. You do not see the code. Write 1 to 3 checks that the change does what was asked. A check runs steps (handlers ' +
  'called in order on a fresh app, each with a value of its type; type into the fields an Add button needs before calling it) and then looks at the screen: ' +
  '"see" are texts that must be somewhere on it, "notSee" texts that must not. Look only for what follows from the request and your steps: numbers worked out ' +
  'from what you typed, texts you typed, words of a label you can read on the screen after. Never guess a wording you were not shown. Each check should fail ' +
  'on the app before the change. Numbers are shown without thousands separators when compared. Reply with JSON only: ' +
  '{"checks": [{"why": "...", "steps": [{"handler": "name", "value": 1}], "see": ["..."], "notSee": ["..."]}]}'
const JUDGE = 'You check whether a change asked for an app was made. You are shown the change, the program after it (VERA, a TypeScript-like language whose view() ' +
  'builds the screen; it compiles and runs), the lines in which it differs from the program before, and what an automatic check said. The check may itself be wrong. Answer done only when ' +
  'a person using the app would see the whole change working as asked: not half of it, not in a place it never shows, not something else instead. Reply with JSON only: ' +
  '{"done": true|false, "why": "one sentence"}'

async function examine(r) {
  const m = r.metadata
  const pair = programsOf(r)
  if (!pair) return {verdict: 'skipped'}
  const [before, after] = pair
  let a, b
  try { a = new Play(before); b = new Play(after) } catch (e) { return {verdict: 'skipped', why: String(e.message).slice(0, 80)} }
  const handlers = [...b.handlers].map(([n, k]) => n + '(' + k + ')').join(', ')
  let checks = []
  try {
    const got = await ask(CHECKS, 'The app: ' + (m.prompt || m.label) + '\nThe change: ' + m.change + '\n\nThe screen before:\n' + a.screen().join('\n').slice(0, 5000) +
      '\n\nThe screen after:\n' + b.screen().join('\n').slice(0, 6000) + '\n\nHandlers of the changed app: ' + handlers, false)
    checks = (got.checks || []).slice(0, 3).map(c => ({why: String(c.why || '').slice(0, 200), steps: (c.steps || []).slice(0, 12), see: (c.see || []).map(String), notSee: (c.notSee || []).map(String)}))
      .filter(c => c.see.length + c.notSee.length > 0)
  } catch (e) { if (/HTTP/.test(e.message)) throw e }
  const run1 = checks.map(c => Object.assign({}, c, {before: run(before, c), after: run(after, c)}))
  const telling = run1.filter(c => c.before !== '')
  let verdict = !run1.length ? 'asked' : !telling.length ? 'unseen' : telling.every(c => c.after === '') ? 'ok' : 'failed'
  if (verdict === 'ok') return {verdict, checks: run1}
  const said = telling.filter(c => c.after !== '').map(c => '- after ' + JSON.stringify(c.steps) + ' the screen ' + c.after + ' (' + c.why + ')').join('\n') || '- no check told the two programs apart'
  const judge = await ask(JUDGE, 'The change: ' + m.change + '\n\nThe program after:\n' + after + '\n\nWhat differs from the program before (- a line it had, + a line of the program after):\n' + differs(before, after) + '\n\nThe automatic check:\n' + said, true)
  if (judge.done === true) verdict = verdict === 'failed' ? 'check-wrong' : verdict
  else verdict = verdict === 'failed' ? 'wrong' : 'not made'
  return {verdict, checks: run1, judge: {done: judge.done === true, why: String(judge.why || '').slice(0, 300)}}
}

async function main() {
  const hash = r => crypto.createHash('sha256').update('behaviour' + JSON.stringify(r.messages)).digest('hex')
  const all = rowsFile ? fs.readFileSync(rowsFile, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
    .filter(r => r.metadata.task === 'section' && r.metadata.role === 'language').map(r => { r.metadata.change = 'Add to the screen: ' + r.metadata.needs.join('; '); return [hash(r), r] }).sort((a, b) => a[0] < b[0] ? -1 : 1) :
    fs.readFileSync(path.join(data, 'refine', split + '.jsonl'), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
    .filter(r => r.metadata.turn === 'refine' && (r.metadata.task === 'program-edit' || r.metadata.task === 'section-edit')).map(r => [hash(r), r]).sort((a, b) => a[0] < b[0] ? -1 : 1)
  // Three program edits to a section edit, as the data has them, one an app.
  const apps = new Set()
  const take = (task, n) => { const o = []; for (const [h, r] of all) { const k = task + r.metadata.run + r.metadata.label; if (r.metadata.task === task && !apps.has(k) && o.length < n) { apps.add(k); o.push([h, r]) } } return o }
  const chosen = onlyTask ? all.filter(([, r]) => r.metadata.task === onlyTask).slice(0, wanted) : rowsFile ? take('section', wanted) : take('program-edit', Math.round(wanted * 0.75)).concat(take('section-edit', Math.round(wanted * 0.25)))
  const done = new Map(fs.existsSync(out) ? fs.readFileSync(out, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).map(x => [x.key, x]) : [])
  const queue = chosen.filter(([h]) => !done.has(h))
  console.log(chosen.length + ' changes, ' + queue.length + ' to examine')
  await Promise.all(Array.from({length: jobs}, async () => {
    while (queue.length && tokens < mostTokens) {
      const [key, r] = queue.shift()
      try {
        const x = Object.assign({key, label: r.metadata.label, run: r.metadata.run, family: r.metadata.family, task: r.metadata.task, depth: r.metadata.depth || 0, change: r.metadata.change}, await examine(r))
        done.set(key, x)
        fs.appendFileSync(out, JSON.stringify(x) + '\n')
      } catch (e) { console.log('FAILED', r.metadata.label, e.message.slice(0, 120)) }
    }
  }))
  const tally = {}
  for (const [h, r] of chosen) { const x = done.get(h); if (x) { const t = tally[r.metadata.task] = tally[r.metadata.task] || {}; t[x.verdict] = (t[x.verdict] || 0) + 1 } }
  console.log(JSON.stringify({calls, tokens, tally}, null, 1))
}
main().catch(e => { console.error(e); process.exit(1) })
