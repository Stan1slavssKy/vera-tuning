#!/usr/bin/env node
// The on-device model's own errors, mended by the teacher: every repair request a run with --local made, asked of DeepSeek
// with the whole language, and kept when the app's check passes what it makes. $ARKESTR_API_KEY.
//
//   node tools/fix-errors.js capture/l01 -o FILE --model vera-qwen3.5-0.8b-epoch2 [--app HARNESS] [--splits data/v2/splits.json] [--dry] [-j 6]
//
// Only families on the train side. A wrong answer is never a target. FILE gets rows for export.js --extra; FILE.calls.jsonl
// has every reply, so a run goes on where it stopped and asks nothing twice. --dry only counts.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const flag = name => { const i = args.indexOf(name); if (i < 0) return false; args.splice(i, 1); return true }
const out = option('-o', '')
const model = option('--model', '')
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-probe-rag', 'tools', 'vera-harness')))
const splits = JSON.parse(fs.readFileSync(option('--splits', path.join(root, 'data/v2/splits.json')), 'utf8'))
const jobs = Number(option('-j', '6'))
const dry = flag('--dry')
const run = args[0]
if (!run || !out || !model) { console.error('usage: fix-errors.js RUN -o FILE --model NAME'); process.exit(2) }
const TRIES = 3
/** What is mended must still be most of what was there: a repair by leaving out the feature is none. */
const KEPT_AT_LEAST = 0.85

const {loadVera} = require(path.join(harness, 'source-loader'))
console.info = () => {}
const {applyRepair} = loadVera('VeraRepair')
const {collapseState, fillState} = loadVera('LocalPassthrough')
const {localSystem} = loadVera('LocalPrompt')
const {checkPlainProgram} = loadVera('agent/AgentSurfaceEdit')
const {parseSection, stillWorks, foundTargets} = loadVera('agent/AgentCustom')
const language = fs.readFileSync(path.join(run, 'language.txt'), 'utf8')
const MARKS = ['\n\nIt failed:\n', 'failed validation:\n']
const TURN = {section: 'repair', 'section-edit': 'refine-repair', 'program-edit': 'refine-repair', 'program-rewrite': 'refine-repair', 'program-repair': 'repair'}
const targetsIn = text => [...text.matchAll(/sdk\.call\(\s*"([^"]+)"/g)].map(m => m[1])

/** The program with a section put in, from the program the request shows: what compose does, as text. */
function withSection(program, text) {
  const tag = name => { const m = text.match(new RegExp('<' + name + '>([\\s\\S]*?)</' + name + '>')); return m ? m[1].trim() : '' }
  const fields = tag('fields').split('\n').map(l => l.trim().replace(/;$/, '')).filter(l => l && l !== 'nothing')
    .map(l => { const c = l.indexOf(':'), e = l.indexOf('=', c); return {name: l.slice(0, c).trim(), type: l.slice(c + 1, e).trim(), init: l.slice(e + 1).trim()} })
  // A handler that sets every field the program had keeps the section's new ones too.
  let p = collapseState(program).split(/(?=^function )/m).map(f => /^function init\(/.test(f) || !/\): AppState \{/.test(f) ? f :
    f.replace(/return \{([^{}\n]*)\};/g, (m, inner) => inner.includes('__PASSTHROUGH__') ? m : 'return {' + inner + '__PASSTHROUGH__};')).join('')
  const cls = p.match(/class AppState \{\n[\s\S]*?^\}/m)
  const init = p.match(/^function init\(\): AppState \{[\s\S]*?^\}/m)
  if (!cls || !init) return null
  const initNew = init[0].replace(/\};(?=[^}]*\}$)/, () => fields.map(f => ', ' + f.name + ': ' + f.init).join('') + '};').replace(/return \{\s*,\s*/, 'return {')
  p = p.replace(init[0], () => initNew)
  p = p.replace(cls[0], () => cls[0].replace(/\}$/, () => fields.map(f => '  ' + f.name + ': ' + f.type + ';\n').join('') + '}'))
  const classes = tag('classes').replace(/^nothing$/, '')
  p = p.replace(/(@jsonable\n)?class AppState \{/, m => (classes ? classes + '\n\n' : '') + m)
  const at = p.indexOf('function view(state: AppState)')
  const end = p.lastIndexOf('  return ui.AppTheme(')
  if (at < 0 || end < at) return null
  p = p.slice(0, end) + '  {\n' + tag('view') + '\n  }\n' + p.slice(end)
  p = p.slice(0, at) + tag('functions') + '\n\n' + p.slice(at)
  return fillState(p)
}

/** '' when the reply mends what the request shows; else why not. */
function problemOf(c, reply) {
  if (/<cannot\b/.test(reply)) return 'refuses'
  if (!reply.includes('<<<<<<< SEARCH')) return 'not edits'
  const user = c.user
  if (c.task.startsWith('section')) {
    const quoted = user.match(/\n\nYour section:\n([\s\S]*?)\n\nIt failed:/)
    if (!quoted) return 'no section quoted'
    const applied = applyRepair(quoted[1], reply)
    if (!applied.source) return 'the edits do not apply'
    const program = user.match(/\n\nThe program so far, which the section joins \(do not repeat it\):\n([\s\S]*?)\n\nYour section:\n/)
    if (!program || !parseSection(applied.source)) return 'not a section'
    if (applied.source.length < quoted[1].length * KEPT_AT_LEAST) return 'left out'
    const whole = withSection(program[1], applied.source)
    if (whole === null) return 'harness: not composed'
    if (!stillWorks(whole)) return 'check: ' + (checkPlainProgram(whole).split('\n')[0] || 'a field nothing reads')
    const allowed = new Set(foundTargets(user).concat(['Vera.Ask.text']))
    const made = targetsIn(applied.source).find(t => !allowed.has(t) && !user.includes(t))
    return made ? 'made-up target ' + made : ''
  }
  const m = user.match(/^The program:\n([\s\S]*?)\n\nRequest: /)
  if (!m) return 'no program quoted'
  const applied = applyRepair(m[1], reply)
  if (!applied.source) return 'the edits do not apply'
  if (applied.source.length < m[1].length * KEPT_AT_LEAST) return 'left out'
  const problem = checkPlainProgram(applied.source)
  if (problem) return 'check: ' + problem.split('\n')[0]
  const made = targetsIn(applied.source).find(t => !user.includes(t) && t !== 'Vera.Ask.text')
  return made ? 'made-up target ' + made : ''
}

async function ask(c, tries) {
  const think = tries > 0
  const res = await fetch('https://api.deepseek.com/chat/completions', {method: 'POST',
    headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.ARKESTR_API_KEY},
    body: JSON.stringify(Object.assign({model: 'deepseek-flash', stream: false, temperature: tries === 2 ? 0.4 : 0, max_tokens: think ? 12000 : 4000,
      thinking: {type: think ? 'enabled' : 'disabled'}, messages: [{role: 'system', content: c.system}, {role: 'user', content: c.user}]},
      think ? {reasoning_effort: 'low'} : {}))})
  const body = await res.json()
  if (!res.ok) throw Error('DeepSeek HTTP ' + res.status + ' ' + JSON.stringify(body).slice(0, 200))
  return {reply: String(body.choices[0].message.content || '').trim(), finish: body.choices[0].finish_reason, usage: body.usage, model: body.model}
}

function cases() {
  const list = [], seen = new Set(), skipped = {}
  const skip = why => { skipped[why] = (skipped[why] || 0) + 1 }
  const families = new Map()
  for (const f of fs.readdirSync(path.join(root, 'prompts/batches')).filter(f => f.endsWith('.tsv')))
    for (const l of fs.readFileSync(path.join(root, 'prompts/batches', f), 'utf8').split('\n')) if (l.trim() && !l.startsWith('#')) { const c = l.split('\t'); families.set(c.length > 2 ? c[1] : c[0], c[0]) }
  for (const label of fs.readdirSync(run).sort()) {
    const dir = path.join(run, label)
    if (!fs.statSync(dir).isDirectory()) continue
    const files = [path.join(dir, 'asks.jsonl')]
    if (fs.existsSync(path.join(dir, 'refine'))) for (const k of fs.readdirSync(path.join(dir, 'refine')).sort()) files.push(path.join(dir, 'refine', k, 'asks.jsonl'))
    const family = families.get(label) || label
    for (const file of files.filter(f => fs.existsSync(f))) for (const line of fs.readFileSync(file, 'utf8').split('\n').filter(Boolean)) {
      const e = JSON.parse(line)
      if (e.kind !== 'ask' || !TURN[e.task] || !MARKS.some(m => e.user.includes(m))) continue
      if (splits[family] !== 'train') { skip('family on the ' + splits[family] + ' side'); continue }
      if (!e.user.includes('Mend your section by edits') && !e.user.includes('failed validation:\n')) { skip('not asked for edits'); continue }
      const key = crypto.createHash('sha256').update(e.user).digest('hex')
      if (seen.has(key)) { skip('asked before'); continue }
      seen.add(key)
      list.push({key, task: e.task, label, family, change: e.change, system: e.system, user: e.user, seq: e.seq})
    }
  }
  return {list, skipped}
}

async function main() {
  const {list, skipped} = cases()
  const by = {}
  for (const c of list) by[c.task] = (by[c.task] || 0) + 1
  console.log(list.length + ' repair requests', JSON.stringify(by), 'skipped', JSON.stringify(skipped), '-- at most ' + list.length * TRIES + ' calls')
  if (dry) return
  const callsFile = out + '.calls.jsonl'
  const made = new Map()
  if (fs.existsSync(callsFile)) for (const l of fs.readFileSync(callsFile, 'utf8').split('\n').filter(Boolean)) { const r = JSON.parse(l); made.set(r.key + r.tries, r) }
  const rows = [], why = {}
  let calls = 0, tokensIn = 0, tokensCached = 0, tokensOut = 0
  const queue = list.slice()
  await Promise.all(Array.from({length: jobs}, async () => {
    while (queue.length) {
      const c = queue.shift()
      let problem = '', kept = null
      for (let tries = 0; tries < TRIES && !kept; tries++) {
        let r = made.get(c.key + tries)
        if (!r) {
          try { r = Object.assign({key: c.key, tries}, await ask(c, tries)) } catch (e) { problem = e.message; break }
          fs.appendFileSync(callsFile, JSON.stringify(r) + '\n')
          calls++
          tokensIn += r.usage.prompt_tokens; tokensCached += r.usage.prompt_cache_hit_tokens || 0; tokensOut += r.usage.completion_tokens
        }
        if (r.finish !== 'stop') { problem = 'cut off'; continue }
        try { problem = problemOf(c, r.reply) } catch (e) { problem = 'harness: ' + e.message.slice(0, 80) }
        if (!problem) kept = r
      }
      if (!kept) { const k = problem.replace(/^check: \d+:\d+ /, 'check: ').slice(0, 40); why[k] = (why[k] || 0) + 1; continue }
      rows.push({messages: [{role: 'system', content: localSystem(c.system, c.user, [language])}, {role: 'user', content: c.user}, {role: 'assistant', content: kept.reply}],
        metadata: {family: c.family, split: 'train', role: 'repair', error_source: model, task: c.task, turn: TURN[c.task], label: c.label, run: path.basename(run),
          change: c.change, error_codes: [...new Set(c.user.slice(c.user.lastIndexOf(c.user.includes(MARKS[1]) ? MARKS[1] : MARKS[0])).match(/\b[ER]\d{4}\b/g) || [])],
          tries: kept.tries + 1, teacher: kept.model, usage: kept.usage, checks: ['the app\'s check', 'most of it kept']}})
    }
  }))
  rows.sort((a, b) => JSON.stringify(a.metadata) < JSON.stringify(b.metadata) ? -1 : 1)
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r) + '\n').join(''))
  const kept = {}
  for (const r of rows) kept[r.metadata.task] = (kept[r.metadata.task] || 0) + 1
  console.log(JSON.stringify({kept: rows.length, byTask: kept, calls, tokensIn, tokensCached, tokensOut, notKept: why}, null, 1))
}
main().catch(e => { console.error(e); process.exit(1) })
