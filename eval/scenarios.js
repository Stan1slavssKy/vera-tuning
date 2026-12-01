#!/usr/bin/env node
// A model on data/v2/eval/scenarios.jsonl (tools/make-scenarios.js): the app's own loop over each -- a change, the check of it, the
// repairs, the second attempt -- and what is on the screens afterwards. eval/run.js says whether an answer compiles; this says whether
// the change asked for was made.
//
//   set VERA_TYPESCRIPT_PATH (see vera-probe-dynamic's CLAUDE.md)
//   node eval/scenarios.js --reference -o OUT                   the reference programs: what the judge lets through (all of them)
//   node eval/scenarios.js --unchanged -o OUT                   the programs as they were: what it refuses (all of them)
//   node eval/scenarios.js --local http://127.0.0.1:8091 -o OUT [-j 3] [--seed 1] [--kind edit,chain]
//
// llama-server as for eval/run.js; with --lora refine-lora.gguf,repair-lora.gguf --lora-init-without-apply the adapters are
// switched as on the phone. A section's change is asked once, without the app's repair of it. No cloud and no judge model.
// Writes OUT/scenarios.jsonl (a run goes on where it stopped) and OUT/scenarios-summary.json.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const zlib = require('node:zlib')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const flag = name => { const i = args.indexOf(name); if (i < 0) return false; args.splice(i, 1); return true }
const out = option('-o', ''), url = option('--local', ''), jobs = Number(option('-j', '3')), seed = Number(option('--seed', '1'))
const data = option('--data', path.join(root, 'data', 'v2')), only = option('--kind', ''), limit = Number(option('--limit', '0'))
const reference = flag('--reference'), unchanged = flag('--unchanged')
const harness = path.resolve(process.env.VERA_HARNESS || path.join(root, '..', 'vera-probe-rag', 'tools', 'vera-harness'))
if (!out || Boolean(url) + reference + unchanged !== 1 || args.length) { console.error('usage: scenarios.js (--reference | --unchanged | --local URL) -o OUT [-j N] [--seed N] [--kind k,k]'); process.exit(2) }
console.info = () => {}
const screens = require('./screens').load(harness)
const {loadVera} = require(path.join(harness, 'source-loader'))
const {editProgram} = loadVera('agent/AgentSurfaceEdit')
const {repairProgram} = loadVera('agent/AgentRepair')
const {checkPlainProgram} = loadVera('agent/AgentSurfaceEdit')
const {AgentHost} = loadVera('agent/AgentHost')
const {parseSection, stillWorks} = loadVera('agent/AgentCustom')
const {compositionFromJson, composeFrom} = loadVera('VeraComposition')
const {writtenSectionAt} = loadVera('agent/AgentSectionEdit')
const model = url ? require('./local').load(harness, url) : null
const LANGUAGE = 'LANGUAGE'
const file = path.join(data, 'eval', 'scenarios.jsonl')
const text = fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : zlib.gunzipSync(fs.readFileSync(file + '.gz')).toString('utf8')
const all = text.split('\n').filter(Boolean).map(l => JSON.parse(l)).filter(s => !only || only.split(',').includes(s.kind))
// --limit N: the first N of each kind, for a smoke run.
if (limit) { const seen = {}; all.splice(0, all.length, ...all.filter(s => (seen[s.kind] = (seen[s.kind] || 0) + 1) <= limit)) }
const ok = () => ({pass: true, stage: '', why: ''})
const no = (stage, why) => ({pass: false, stage, why: String(why || '').slice(0, 200)})
const norm = t => String(t).toLowerCase().replace(/[, ]/g, '')

/** The app's loop for the change of a program: its result's program, or why there is none. */
async function changed(source, change, prompt, notes) {
  const host = new AgentHost()
  host.language = LANGUAGE
  host.collapse = true
  host.askCode = model.askCode(LANGUAGE, seed, got => { notes.asks++; notes.ms += got.ms || 0; notes.out += (got.tokens && got.tokens.out) || 0; if (got.adapter) notes.adapters[got.adapter] = (notes.adapters[got.adapter] || 0) + 1; if (got.error) notes.tooLong = true })
  const edit = await editProgram(source, change, prompt, host)
  notes.rounds += edit.rounds
  return edit.source ? {source: edit.source} : {why: edit.cannot ? ['refused', edit.cannot] : ['no program', edit.failed]}
}

/** What the program `s` ends with shows, against what it must. */
function judge(s, source) {
  if (checkPlainProgram(source) !== '') return no('compile', checkPlainProgram(source).split('\n')[0])
  const handlers = screens.handlersOf(s.program && s.kind !== 'repair' ? s.program : s.reference)
  const got = screens.screensOf(source, handlers), want = screens.screensOf(s.reference, handlers)
  if (s.kind === 'compute') {
    for (let i = 0; i < s.see.length; i++) {
      const shown = screens.texts(got[i])
      for (const t of s.see[i]) if (!screens.shows(shown, t)) return no('figure', 'scene ' + i + ' does not show ' + t)
    }
    return ok()
  }
  for (let i = 0; i < want.length; i++) if (JSON.stringify(got[i]) !== JSON.stringify(want[i])) return no(JSON.stringify(got) === JSON.stringify(screens.screensOf(s.program, handlers)) ? 'nothing changed' : 'another screen', 'scene ' + i)
  return ok()
}
function judgeSection(s, reply) {
  if (reply === null) return no('no program', 'no answer')
  if (/^\s*<cannot/.test(reply) && !/<view>/.test(reply)) return no('refused', reply.trim().slice(0, 100))
  const c = compositionFromJson(s.composition), at = writtenSectionAt(c), spec = parseSection(reply)
  if (!spec) return no('form', 'no section')
  const copy = c.copy()
  spec.criteria = c.blocks[at].literal.criteria
  copy.blocks[at].literal = spec
  let source
  try { source = composeFrom(copy) } catch (e) { return no('compose', e.message) }
  if (!stillWorks(source)) return no('compile', 'the section does not work')
  for (const check of s.checks) {
    try {
      const p = new screens.Play(source)
      for (const step of check.steps || []) p.step(step.handler, step.value)
      const shown = norm(p.screen().flatMap(n => screens.lines(n)).join('\n'))
      for (const t of check.see || []) if (!shown.includes(norm(t))) return no('does not do it', 'does not show "' + t + '"')
      for (const t of check.notSee || []) if (shown.includes(norm(t))) return no('does not do it', 'shows "' + t + '"')
    } catch (e) { return no('does not do it', String(e.trapCode || e.message)) }
  }
  return ok()
}

async function play(s) {
  const notes = {asks: 0, rounds: 0, ms: 0, out: 0, adapters: {}}
  let verdict
  if (s.kind === 'section') {
    if (reference) verdict = judgeSection(s, s.reference)
    else if (unchanged) verdict = judgeSection(s, (s.messages[1].content.match(/The section as it is now[^\n]*\n([\s\S]*?)\n\nThe program so far/) || ['', ''])[1].replace(/^[\s\S]*?(?=<classes>)/, ''))
    else {
      const got = await model.complete(s.messages, null, 6000, seed)
      notes.asks = 1; notes.ms = got.ms || 0; notes.out = (got.tokens && got.tokens.out) || 0; notes.adapters = got.adapter ? {[got.adapter]: 1} : {}
      verdict = got.error ? no('too long', got.error) : got.finish === 'length' ? no('cut off', 'the token limit') : judgeSection(s, got.reply)
    }
    return Object.assign(verdict, notes)
  }
  let source = s.program
  if (reference) source = s.reference
  else if (s.kind === 'repair' && !unchanged) {
    const problem = checkPlainProgram(s.program)
    const mended = await repairProgram(s.program, problem, s.prompt + '\n\nThe change: ' + s.changes[0], LANGUAGE, model.askCode(LANGUAGE, seed, got => { notes.asks++; notes.ms += got.ms || 0; if (got.adapter) notes.adapters[got.adapter] = (notes.adapters[got.adapter] || 0) + 1 }), checkPlainProgram, undefined, true)
    notes.rounds = mended.rounds
    if (!mended.source) return Object.assign(no('no program', mended.failed), notes)
    source = mended.source
  } else if (!unchanged) {
    for (let i = 0; i < s.changes.length; i++) {
      const made = await changed(source, s.changes[i], s.prompt, notes)
      if (!made.source) return Object.assign(no(made.why[0], (s.changes.length > 1 ? 'change ' + (i + 1) + ': ' : '') + made.why[1]), notes)
      source = made.source
    }
  }
  return Object.assign(judge(s, source), notes)
}

async function main() {
  fs.mkdirSync(out, {recursive: true})
  const answers = path.join(out, 'scenarios.jsonl')
  const done = new Map(fs.existsSync(answers) ? fs.readFileSync(answers, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).map(a => [a.id, a]) : [])
  const queue = all.filter(s => !done.has(s.id))
  if (model) console.log('adapters: ' + JSON.stringify(await model.adapters()))
  console.log(all.length + ' scenarios, ' + queue.length + ' to play')
  const total = queue.length
  await Promise.all(Array.from({length: model ? jobs : 1}, async () => {
    while (queue.length) {
      const s = queue.shift()
      let verdict
      try { verdict = await play(s) } catch (e) { console.log('FAILED', s.label, e.message); continue }
      const a = Object.assign({id: s.id, kind: s.kind, family: s.family, label: s.label, template: s.template, changes: s.changes}, verdict)
      done.set(a.id, a)
      fs.appendFileSync(answers, JSON.stringify(a) + '\n')
      const n = total - queue.length
      if (model && n % 10 === 0) console.log(n + '/' + total, new Date(performance.timeOrigin + performance.now()).toISOString().slice(11, 19))
    }
  }))
  const by = {}
  for (const s of all) {
    const a = done.get(s.id)
    if (!a) continue
    const t = by[a.kind] = by[a.kind] || {n: 0, pass: 0, stages: {}, rounds: 0, asks: 0, seconds: 0}
    t.n++
    if (a.pass) t.pass++
    else t.stages[a.stage] = (t.stages[a.stage] || 0) + 1
    t.rounds += a.rounds || 0; t.asks += a.asks || 0; t.seconds += (a.ms || 0) / 1000
  }
  for (const t of Object.values(by)) t.seconds = Math.round(t.seconds)
  fs.writeFileSync(path.join(out, 'scenarios-summary.json'), JSON.stringify({data, seed: model ? seed : null, of: all.length, by}, null, 1) + '\n')
  for (const [k, t] of Object.entries(by)) console.log(k.padEnd(10), (t.pass + '/' + t.n).padStart(7), JSON.stringify(t.stages), model ? t.asks + ' asks, ' + t.rounds + ' repair rounds, ' + t.seconds + ' s' : '')
}
main().catch(e => { console.error(e); process.exit(1) })
