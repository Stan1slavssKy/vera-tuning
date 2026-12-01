#!/usr/bin/env node
// What a model is asked to get right end to end, on held-out topics: data/v2/eval/scenarios.jsonl. Each has its program, what is
// asked of it, and what must be seen afterwards; eval/scenarios.js plays the app's own loop over it and looks at the screens.
//
//   node tools/make-scenarios.js data/v2 [--small 60] [--chains 40] [--section 60]
//
//   edit      one small change (capture/mutations/se1.jsonl, test): the screens must be the reference's
//   chain     two small changes of one program, the second asked of what the first left: the screens must be the reference's
//   compute   a figure to work out (capture/mutations/t2.jsonl, test): every number the reference shows and the program before does not
//   repair    a program broken on purpose (m2.jsonl, test): mended, its screens are the unbroken one's
//   section   a section changed (review/behaviour/section-edit-test.jsonl): the checks the reference passed and the program before failed
//
// Frozen: a file that is there is not written again (delete it to make it anew, before any model is measured on it).
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const small = Number(option('--small', '60')), chains = Number(option('--chains', '40')), sections = Number(option('--section', '60'))
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-probe-rag', 'tools', 'vera-harness')))
const data = args[0]
if (!data) { console.error('usage: make-scenarios.js data/v2'); process.exit(2) }
const out = path.join(data, 'eval', 'scenarios.jsonl')
if (fs.existsSync(out) || fs.existsSync(out + '.gz')) { console.error(out + ' is there already: it is frozen'); process.exit(1) }
console.info = () => {}
const screens = require('../eval/screens').load(harness)
const {loadVera} = require(path.join(harness, 'source-loader'))
const {applyRepair} = loadVera('VeraRepair')
const {fillState, collapseState} = loadVera('LocalPassthrough')
const {checkPlainProgram} = loadVera('agent/AgentSurfaceEdit')
const {parseSection} = loadVera('agent/AgentCustom')
const {compositionFromJson, composeFrom} = loadVera('VeraComposition')
const {writtenSectionAt} = loadVera('agent/AgentSectionEdit')
const read = f => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
const hash = r => crypto.createHash('sha256').update('scenario' + JSON.stringify(r)).digest('hex')
const order = list => list.map(r => [hash(r), r]).sort((a, b) => a[0] < b[0] ? -1 : 1).map(x => x[1])
const splits = JSON.parse(fs.readFileSync(path.join(data, 'splits.json'), 'utf8'))
const testOnly = r => { if (splits[r.metadata.family] !== 'test') throw Error('not a held-out topic: ' + r.metadata.family); return true }
const mutations = f => read(path.join(root, 'capture', 'mutations', f + '.jsonl')).filter(r => r.metadata.split === 'test' && testOnly(r))
const made = []
const base = r => ({family: r.metadata.family, label: r.metadata.label, run: r.metadata.run})
const parts = r => { const m = r.messages[1].content.match(/^The program:\n([\s\S]*?)\n\nIt was made for: ([\s\S]*?)\n\nThe change asked for now: ([\s\S]*?)\n\nMake the change/); return m && {program: m[1], prompt: m[2], change: m[3]} }
const after = r => { const p = parts(r); const a = p && applyRepair(p.program, r.messages[2].content); return a && a.source ? a.source : null }

// edit
const smalls = order(mutations('se1').filter(r => r.metadata.task === 'program-edit'))
for (const r of smalls) {
  if (made.length >= small) break
  const p = parts(r), end = after(r)
  if (!p || !end) continue
  made.push(Object.assign(base(r), {kind: 'edit', program: p.program, prompt: p.prompt, changes: [p.change], reference: end, template: r.metadata.template}))
}
// chain: a change made of what another left; the same app with another kind of change, applied by its own edits where they fit.
let n = 0
for (let i = 0; i < smalls.length && n < chains; i++) for (let j = 0; j < smalls.length && n < chains; j++) {
  const a = smalls[i], b = smalls[j]
  if (i === j || a.metadata.run + a.metadata.label !== b.metadata.run + b.metadata.label || a.metadata.template === b.metadata.template) continue
  const pa = parts(a), pb = parts(b), one = after(a)
  if (!pa || !pb || pa.program !== pb.program || !one) continue
  const two = applyRepair(one, b.messages[2].content)
  if (!two.source || checkPlainProgram(two.source) !== '') continue
  made.push(Object.assign(base(a), {kind: 'chain', program: pa.program, prompt: pa.prompt, changes: [pa.change, pb.change], reference: two.source, template: a.metadata.template + '>' + b.metadata.template}))
  n++
}
// compute: a number the reference shows and the program before does not
for (const r of order(mutations('t2').filter(r => r.metadata.task === 'program-edit' && r.metadata.checks.some(c => /computation/.test(c))))) {
  const p = parts(r), end = after(r)
  if (!p || !end) continue
  const handlers = screens.handlersOf(p.program)
  const was = screens.screensOf(p.program, handlers), is = screens.screensOf(end, handlers)
  const want = is.map((s, i) => { const had = new Set(screens.texts(was[i])); return [...new Set(screens.texts(s).filter(t => !had.has(t) && /\d/.test(t)))] })
  // Only a scene in which the figure is no 0 and nothing else says it.
  const telling = want.map((list, i) => list.filter(t => /[1-9]/.test(t) && !screens.shows(screens.texts(was[i]), t)))
  if (!telling.some(l => l.length)) continue
  made.push(Object.assign(base(r), {kind: 'compute', program: p.program, prompt: p.prompt, changes: [p.change], reference: end, template: r.metadata.template, see: telling}))
}
// repair
for (const r of order(mutations('m2').filter(r => r.metadata.task === 'program-edit'))) {
  const m = r.messages[1].content.match(/^The program:\n([\s\S]*?)\n\nRequest: ([\s\S]*?)\n\nThe change: ([\s\S]*?)\n\nThe program above/)
  const mended = m && applyRepair(m[1], r.messages[2].content)
  if (!mended || !mended.source) continue
  const broken = fillState(m[1]), whole = fillState(mended.source)
  if (checkPlainProgram(whole) !== '' || checkPlainProgram(broken) === '') continue
  made.push(Object.assign(base(r), {kind: 'repair', program: broken, prompt: m[2], changes: [m[3]], reference: whole, template: r.metadata.ways.join('+')}))
}
// section: checks that told the two apart
const judged = new Map(read(path.join(root, 'review', 'behaviour', 'section-edit-test.jsonl')).filter(x => x.verdict === 'ok').map(x => [[x.run, x.label, x.task, x.change].join('\u0000'), x]))
let s = 0
for (const r of order(read(path.join(data, 'refine', 'test.jsonl')).filter(r => r.metadata.task === 'section-edit' && r.metadata.turn === 'refine' && r.metadata.source !== 'small-edit'))) {
  if (s >= sections) break
  const x = judged.get([r.metadata.run, r.metadata.label, r.metadata.task, r.metadata.change].join('\u0000'))
  const file = path.join(root, 'capture', r.metadata.run, r.metadata.label, 'composition.json')
  if (!x || !fs.existsSync(file)) continue
  const text = fs.readFileSync(file, 'utf8'), c = compositionFromJson(text), at = c ? writtenSectionAt(c) : -1
  if (at < 0 || !parseSection(r.messages[2].content)) continue
  const checks = x.checks.filter(k => k.before !== '' && k.after === '').map(({why, steps, see, notSee}) => ({why, steps, see, notSee}))
  if (!checks.length) continue
  made.push(Object.assign(base(r), {kind: 'section', changes: [r.metadata.change], composition: text, messages: r.messages.slice(0, -1), reference: r.messages[2].content, checks}))
  s++
}
const ids = new Set()
for (const m of made) { m.id = crypto.createHash('sha256').update(m.kind + JSON.stringify([m.label, m.run, m.changes, m.program || ''])).digest('hex').slice(0, 12); if (ids.has(m.id)) throw Error('twice: ' + m.id); ids.add(m.id) }
fs.writeFileSync(out, made.map(m => JSON.stringify(m)).join('\n') + '\n')
// One the judge refuses the reference of, or lets the program as it was through, measures nothing: it is left out.
const verdicts = mode => {
  const dir = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'scenarios-'))
  const run = require('node:child_process').spawnSync(process.execPath, [path.join(root, 'eval', 'scenarios.js'), mode, '-o', dir, '--data', data], {encoding: 'utf8', env: Object.assign({}, process.env, {VERA_HARNESS: harness})})
  if (run.status !== 0) { fs.unlinkSync(out); throw Error(mode + ': ' + run.stderr.slice(0, 400)) }
  const list = read(path.join(dir, 'scenarios.jsonl'))
  fs.rmSync(dir, {recursive: true})
  return new Map(list.map(x => [x.id, x.pass]))
}
const good = verdicts('--reference'), bad = verdicts('--unchanged')
const kept = made.filter(m => good.get(m.id) === true && bad.get(m.id) === false)
fs.writeFileSync(out, kept.map(m => JSON.stringify(m)).join('\n') + '\n')
const tally = {}
for (const m of kept) tally[m.kind] = (tally[m.kind] || 0) + 1
console.log(JSON.stringify(tally), new Set(kept.map(m => m.family)).size + ' topics, ' + (made.length - kept.length) + ' left out')
