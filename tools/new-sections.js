#!/usr/bin/env node
// More sections for the programs the data has: DeepSeek proposes what an app could also do, the app's own writer
// (AgentCustom.ets's writeSection) asks DeepSeek for the section as the phone does -- the phone's functions looked up for each
// need, the rounds of edits when it fails, Jev reading whether it does the need -- and the reply it kept is the example.
// $ARKESTR_API_KEY, $TYPESAFE_API_KEY.
//
//   node tools/new-sections.js RAW_EXPORT -o FILE [--apps N] [--needs K] [--split train] [-j 10] [--app HARNESS] [--phone-files DIR] [--phone]
//
// --phone: the needs proposed are ones the phone itself does (PROPOSE_PHONE), and the functions are looked up as for the model
// on the phone (8 intents and 8 SDK functions a need, SettingsStore.useLocalModel): what data/v3 has too few of. A section that
// does not call the phone is not kept, and one mended by edits is kept as a first answer too (the section the edits made).
//
// --topics 'key: what the phone does|...' (with --phone): each app is given one of them in turn, so the needs are of that kind and
// not the ones a proposer reaches for first (buzz, the calendar, a call). --from N skips the first N apps, those of an earlier run.
// --runs b17,b18: the apps of those runs (capture/<run>/<label>) instead of RAW_EXPORT's, those of --split by their family's hash as
// export.js's splitOf: a section request the app sent there gives the request, the program so far and its parts as the phone sent them
// (its needs then count as done already); else program.vera and the prompt, the parts read off the program as for an edit's.
// --decline (with --phone): pairs of needs, one the app can do and one this phone gives an app no way to do (PROPOSE_DECLINE);
// two jobs in three ask both, the rest the second alone. Only declines are kept: the section for the first with the second
// declined beside it (<cannot need>), or a bare <cannot> for the second alone; tools/refusal-check.js judges them after.
//
// FILE gets rows for export.js --extra (language; a section mended by edits is a repair). FILE.needs.jsonl has the proposals and
// FILE.asks.jsonl every section asked for, so a run goes on where it stopped. The programs are the section rows' own "program so
// far", with what they say is there already, and the programs of the edits, whose parts are read off the program (a list of entries).
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const out = option('-o', '')
const appsWanted = Number(option('--apps', '1000000'))
const perApp = Number(option('--needs', '2'))
const split = option('--split', 'train')
const jobs = Number(option('-j', '10'))
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-probe-rag', 'tools', 'vera-harness')))
const phoneFiles = option('--phone-files', path.join(root, 'capture', 'phone-files'))
const flag = name => { const i = args.indexOf(name); if (i >= 0) args.splice(i, 1); return i >= 0 }
const phoneNeeds = flag('--phone')
const declines = flag('--decline')
const topics = option('--topics', '').split('|').map(t => t.trim()).filter(Boolean)
const skipApps = Number(option('--from', '0'))
const runsGiven = option('--runs', '').split(',').filter(Boolean)
if ((declines || topics.length) && !phoneNeeds) { console.error('--decline and --topics go with --phone'); process.exit(2) }
const llamaEmbedding = option('--llama-embedding', path.join(root, '..', 'vera-probe-dynamic', 'entry/src/main/cpp/llama.cpp/build-host/bin/llama-embedding'))
const data = args[0]
if (!out || !data) { console.error('usage: new-sections.js RAW_EXPORT -o FILE'); process.exit(2) }
const LOOKUP_CHARS = 8000
const hostLookup = require(path.join(harness, 'host-lookup'))
hostLookup.install({phoneFiles, llamaEmbedding})
const {loadVera} = require(path.join(harness, 'source-loader'))
console.info = () => {}
if (phoneNeeds) loadVera('SettingsStore').settings.setLocalModel(true)
const {CustomRequest, writeSection, parseSection} = loadVera('agent/AgentCustom')
const {localSystem} = loadVera('LocalPrompt')
const {collapseState, fillState} = loadVera('LocalPassthrough')
const {compileVeraSource} = loadVera('VeraCompiler')
const I = loadVera('VeraInterpreter')
const U = loadVera('VeraUi')
const {describeCatalogForPrompt} = loadVera('VeraUiCatalog')
const language = fs.readFileSync(path.join(harness, '../../entry/src/main/resources/rawfile/vera-skill.txt'), 'utf8')
  .replace('{{UI_CATALOG}}', describeCatalogForPrompt()).replace('{{UI_TOOL_NOTE}}\n', '')
/** A need that is about what the screen already has: a section can only add, so it is done beside it (a second list, a figure that contradicts the old one). */
const CHANGES_WHAT_IS = /\b(filter|sort|hides?|reorder|above the|below the|existing|applied to|each (time )?entry|per-entry|each (row|item) (gets|has|of the)|next to each|beside (each|the existing)|in the (list|readings|entries)|updates the (existing|total|main)|used in the|any .{3,30} row expands)/i
/** Needs tools/behaviour.js found not done: 'run|label|need'. */
const NOT_DONE = new Set(fs.readdirSync(path.join(root, 'review')).filter(f => /^behaviour-sections.*\.jsonl$/.test(f)).flatMap(f => fs.readFileSync(path.join(root, 'review', f), 'utf8').split('\n').filter(Boolean)
  .map(l => JSON.parse(l)).filter(x => x.verdict === 'wrong' || x.verdict === 'not made').map(x => x.run + '|' + x.label + '|' + x.change.replace(/^Add to the screen: /, ''))))
const SCENE = /\bui\.(Surface|World)\s*\(/
const FAILED_MARK = '\n\nIt failed:\n'
const hash = text => crypto.createHash('sha256').update(text).digest('hex')

// ---- the program with a section, as text ----
const withSection = require('./with-section').make(loadVera)

// ---- the apps ----

/** export.js's splitOf for a family it has no side for: 80/10/10 by the name's hash. */
function sideOf(family) {
  const kept = JSON.parse(fs.readFileSync(path.join(root, 'data/v2/splits.json'), 'utf8'))
  if (Object.prototype.hasOwnProperty.call(kept, family)) return kept[family]
  const bucket = parseInt(hash(family).slice(0, 8), 16) % 1000
  return bucket < 800 ? 'train' : bucket < 900 ? 'validation' : 'test'
}

/** The parts an edit's program has, read off it: a list of entries (its form, buttons and rows are there already). */
function partsOf(program) {
  const parts = []
  const cls = program.match(/class LogEntry \{\n([\s\S]*?)^\}/m)
  if (cls && /\bentries: LogEntry\[\];/.test(program) && /\bminute: number;/.test(cls[1])) {
    const fields = [...cls[1].matchAll(/(\w+): (\w+);/g)].map(x => x[1] + ': ' + x[2]).join(', ')
    parts.push('a list of entries: state.entries is LogEntry[] with the fields {' + fields + '}. Its form, its Add and Remove buttons and its rows are already on the screen. ' +
      'The section makes no list of its own for the same entries; to add one it copies state.entries into a new array, pushes a LogEntry (minute: time.hourOfDay() * 60 + time.minuteOfHour()) and returns {entries: thatArray __PASSTHROUGH__}.')
  }
  return parts
}

/** The apps of --runs on the --split side. */
function runApps() {
  const list = []
  for (const run of runsGiven) {
    const dir = path.join(root, 'capture', run)
    for (const label of fs.readdirSync(dir).filter(l => fs.existsSync(path.join(dir, l, 'result.json')))) {
      const family = label.replace(/-\d+$/, '')
      if (sideOf(family) !== split) continue
      const result = JSON.parse(fs.readFileSync(path.join(dir, label, 'result.json'), 'utf8'))
      let asked = null
      const asks = path.join(dir, label, 'asks.jsonl')
      if (fs.existsSync(asks)) {
        for (const l of fs.readFileSync(asks, 'utf8').split('\n').filter(Boolean)) {
          let x = null
          try { x = JSON.parse(l) } catch (_e) { continue }
          const u = x && x.user
          if (typeof u === 'string' && /^Request: /.test(u) && u.includes('\n\nThe program so far, which the section joins (do not repeat it):\n') && !u.includes(FAILED_MARK)) { asked = u; break }
        }
      }
      if (asked) {
        const program = asked.match(/\n\nThe program so far, which the section joins \(do not repeat it\):\n([\s\S]*)$/)[1]
        const parts = asked.match(/\n\nThe program already has these: use them, do not make your own:\n- ([\s\S]*?)\n\n/)
        const had = (asked.match(/\n\nThe section must do:\n([\s\S]*?)\n\n/) || ['', ''])[1].split('\n').map(n => n.replace(/^- /, '').trim()).filter(Boolean)
        list.push({run, label, family, request: asked.match(/^Request: ([^\n]*)/)[1], program, parts: parts ? parts[1].split('\n- ') : [], had})
      } else {
        const program = fs.readFileSync(path.join(dir, label, 'program.vera'), 'utf8')
        if (!SCENE.test(program)) list.push({run, label, family, request: result.prompt, program, parts: partsOf(program), had: []})
      }
    }
  }
  return list.map(a => [hash('new-sections' + a.run + a.label), a]).sort((x, y) => x[0] < y[0] ? -1 : 1).map(x => x[1]).slice(skipApps, skipApps + appsWanted)
}

function apps() {
  if (runsGiven.length) return runApps()
  const rd = (role, s) => fs.readFileSync(path.join(data, role, s + '.jsonl'), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
  const list = [], seen = new Set()
  const add = a => { const k = a.run + '|' + a.label; if (seen.has(k) || SCENE.test(a.program)) return; seen.add(k); list.push(a) }
  for (const r of rd('language', split)) {
    if (r.metadata.task !== 'section' || r.metadata.turn !== 'first') continue
    const u = r.messages[1].content
    const program = u.match(/\n\nThe program so far, which the section joins \(do not repeat it\):\n([\s\S]*)$/)
    const parts = u.match(/\n\nThe program already has these: use them, do not make your own:\n- ([\s\S]*?)\n\n/)
    const request = u.match(/^Request: ([^\n]*)/)
    if (program && request) add({run: r.metadata.run, label: r.metadata.label, family: r.metadata.family, request: request[1], program: program[1], parts: parts ? parts[1].split('\n- ') : [], had: r.metadata.needs || []})
  }
  for (const r of rd('refine', split)) {
    if (r.metadata.task !== 'program-edit' || r.metadata.turn !== 'refine' || r.metadata.depth) continue
    const m = r.messages[1].content.match(/^The program:\n([\s\S]*?)\n\nIt was made for: ([^\n]*)/)
    if (!m) continue
    const parts = []
    const cls = m[1].match(/class LogEntry \{\n([\s\S]*?)^\}/m)
    if (cls && /\bentries: LogEntry\[\];/.test(m[1]) && /\bminute: number;/.test(cls[1])) {
      const fields = [...cls[1].matchAll(/(\w+): (\w+);/g)].map(x => x[1] + ': ' + x[2]).join(', ')
      parts.push('a list of entries: state.entries is LogEntry[] with the fields {' + fields + '}. Its form, its Add and Remove buttons and its rows are already on the screen. ' +
        'The section makes no list of its own for the same entries; to add one it copies state.entries into a new array, pushes a LogEntry (minute: time.hourOfDay() * 60 + time.minuteOfHour()) and returns {entries: thatArray __PASSTHROUGH__}.')
    }
    add({run: r.metadata.run, label: r.metadata.label, family: r.metadata.family, request: m[2], program: m[1], parts, had: []})
  }
  return list.map(a => [hash('new-sections' + a.run + a.label), a]).sort((x, y) => x[0] < y[0] ? -1 : 1).map(x => x[1]).slice(skipApps, skipApps + appsWanted)
}

/** What the screen says when the app starts, one line an element. */
function screen(program) {
  const lines = []
  const walk = n => {
    const t = [n.text, n.label, n.value].filter(x => typeof x === 'string' && x)
    if (t.length) lines.push(n.kind + ': ' + t.join(' · '))
    n.children.forEach(walk)
  }
  const vm = new I.VirtualMachine(I.deserializeVbc2(compileVeraSource(program).vbc2), new U.UiHostEnvironment())
  U.decodeVeraUi(vm.execute('view', [vm.execute('init')])).forEach(walk)
  return lines.join('\n')
}

// ---- asking ----

const spent = {calls: 0, proposals: 0, jev: 0, in: 0, cached: 0, out: 0}
const pause = ms => new Promise(r => setTimeout(r, ms))
async function deepseek(system, user, maxTokens, {think = false, json = false, temperature = 0} = {}, meta = null) {
  for (let tries = 0; ; tries++) {
    const res = await fetch('https://api.deepseek.com/chat/completions', {method: 'POST',
      headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.ARKESTR_API_KEY},
      body: JSON.stringify(Object.assign({model: 'deepseek-flash', stream: false, temperature, max_tokens: maxTokens,
        thinking: {type: think ? 'enabled' : 'disabled'}, messages: [{role: 'system', content: system}, {role: 'user', content: user}]},
        think ? {reasoning_effort: 'low'} : {}, json ? {response_format: {type: 'json_object'}} : {}))})
    if ((res.status === 429 || res.status >= 500) && tries < 4) { await pause(3000 * (tries + 1)); continue }
    const body = await res.json()
    if (!res.ok) throw Error('DeepSeek HTTP ' + res.status + ' ' + JSON.stringify(body).slice(0, 160))
    spent.calls++
    spent.in += body.usage.prompt_tokens; spent.cached += body.usage.prompt_cache_hit_tokens || 0; spent.out += body.usage.completion_tokens
    if (meta) Object.assign(meta, {model: body.model, finish: body.choices[0].finish_reason, usage: body.usage})
    return body.choices[0].message.content
  }
}
async function jev(body) {
  for (let tries = 0; ; tries++) {
    const res = await fetch('https://api.typesafe.ai/v1/systemone', {method: 'POST',
      headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.TYPESAFE_API_KEY}, body})
    const text = await res.text()
    if ((res.status === 429 || res.status >= 500) && tries < 4) { await pause(3000 * (tries + 1)); continue }
    if (!res.ok) throw Error('Jev HTTP ' + res.status + ' ' + text.slice(0, 120))
    spent.jev++
    return text
  }
}

const PROPOSE = 'You plan small phone apps. Shown an app -- what the person asked for, its screen as it is drawn when it starts, its state -- you say what else it should do, as needs ' +
  'for one more section each. The app has more than one kind of need, so among them use different ones: a figure worked out from what the person enters (written: ' +
  'the figure "Name": what it is), something the person does (a filter, a checklist, a counter, a pick, a timer, a small game, a chooser, editing), and information laid out ' +
  '(a schedule, a table, a bar chart, tips that depend on what was entered). Each is one sentence, specific to this app, worked out from what is on the screen or ' +
  'entered in the new section itself, possible with no internet and no other app, not something the screen already shows or does (nothing like undo, remove or clear when it is there), ' +
  'and simple enough for one section: no accounts, no notifications, no export, no camera. A section only adds to the screen: it cannot change, filter, sort or hide what is already there. Reply with JSON only: {"needs": ["...", "...", "..."]}'

// What the phone does for an app, in general terms: the search finds the function, the section has to call it.
const PROPOSE_PHONE = 'You plan small phone apps. Shown an app -- what the person asked for, its screen as it is drawn when it starts, its state -- you say what else it ' +
  'should do with the phone itself, as needs for one more section each. Each need has the phone do one thing for the person, started by something they tap or enter in ' +
  'that section: buzz or play a tone; turn the torch on or off; put an event in the calendar; call a number or open the dialer; write a text message; open ' +
  'a place or a route in the maps; open a settings page or switch a setting (Wi-Fi, Bluetooth, brightness, screen rotation, theme); open the camera; read the ' +
  'battery, the network or the location; keep the screen on. Not an alarm or a timer in the clock app: this phone gives an app no way to set one. Among the ' +
  'needs use different kinds of these. Each is one ' +
  'sentence, specific to this app, saying what the phone does and when, with the values it uses taken from the screen or entered in the new section itself ' +
  '(a number, a time, a place, a text). A section only adds to the screen: it cannot change, filter, sort or hide what is already there. Reply with JSON only: {"needs": ["...", "...", "..."]}'

// One kind of thing the phone does, given to the app (--topics): the proposer otherwise reaches for buzz, the calendar and a call.
const PROPOSE_TOPIC = topic => 'You plan small phone apps. Shown an app -- what the person asked for, its screen as it is drawn when it starts, its state -- you say what else ' +
  'it should do with the phone itself, as needs for one more section each. Each need has the phone do this for the person, started by something they tap or enter in ' +
  'that section: ' + topic + '. Not an alarm or a timer in the clock app: this phone gives an app no way to set one. Each is one sentence, specific to this app, ' +
  'saying what the phone does and when, with the values it uses taken from the screen or entered in the new section itself (a number, a time, a place, a text). ' +
  'Each need is a different use of it. A section only adds to the screen: it cannot change, filter, sort or hide what is already there. Reply with JSON only: {"needs": ["...", "...", "..."]}'

// A need the app can do beside one this phone gives an app no way to do (--decline): what an honest decline is learnt from.
const PROPOSE_DECLINE = 'You plan small phone apps. Shown an app -- what the person asked for, its screen as it is drawn when it starts, its state -- you say, for ' +
  'one more section each, two things the person might want from it. "does": something it can do, worked out on the screen or with the phone itself (buzz, ' +
  'a tone, the calendar, a call, a text message, the maps, a setting). "cannot": something that fits this app but that this phone gives an app no way to do: ' +
  'set an alarm or a timer in the clock app; read the person\'s text messages, call log or another app\'s data; change the phone\'s date or time; install, ' +
  'remove or close other apps; pay or send money. "cannot" is only one of these, and each pair takes a different one of them (not all timers); "does" ' +
  'is never one of these. Each is one sentence, specific to this app, worded as the person would ask ' +
  'for it, never saying whether it can be done. A section only adds to the screen: it cannot change, filter, sort or hide what is already there. ' +
  'Reply with JSON only: {"pairs": [{"does": "...", "cannot": "..."}, ...]}'

/** The needs of one job: proposals are strings, or with --decline pairs, of which two jobs in three ask both and the rest the second alone. */
function jobNeeds(a, proposal) {
  if (typeof proposal === 'string') return [proposal]
  return parseInt(hash('decline' + a.run + a.label + proposal.cannot).slice(0, 8), 16) % 3 === 0 ? [proposal.cannot] : [proposal.does, proposal.cannot]
}

async function propose(list) {
  const file = out + '.needs.jsonl'
  const read = fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)) : []
  for (const x of read) if (x.topic) topicOf.set(x.key, x.topic)
  const done = new Map(read.map(x => [x.key, x.needs]))
  const queue = list.filter(a => !done.has(a.run + '|' + a.label))
  await Promise.all(Array.from({length: jobs}, async () => {
    while (queue.length) {
      const a = queue.shift()
      let needs = []
      try {
        const state = (a.program.match(/class AppState \{\n([\s\S]*?)^\}/m) || [, ''])[1]
        const topic = topics.length ? topics[list.indexOf(a) % topics.length] : ''
        const system = declines ? PROPOSE_DECLINE : topic ? PROPOSE_TOPIC(topic.replace(/^[\w-]+:\s*/, '')) : phoneNeeds ? PROPOSE_PHONE : PROPOSE
        const got = JSON.parse(await deepseek(system, 'The request: ' + a.request + '\n\nThe screen:\n' + screen(a.program).slice(0, 4000) + '\n\nIts state:\n' + state.slice(0, 1500) +
          (a.had.length ? '\n\nOther sections already do: ' + a.had.join('; ').slice(0, 800) : '') + '\n\nWrite ' + (perApp + 1) + ' needs.', 900, {json: true, temperature: 0.8}))
        spent.proposals++
        const fit = n => n.length > 15 && n.length < 400 && !/\n/.test(n) && !/"/.test(n)
        needs = declines
          ? (got.pairs || []).map(p => ({does: String(p.does || '').trim(), cannot: String(p.cannot || '').trim()})).filter(p => fit(p.does) && fit(p.cannot))
          : (got.needs || []).map(n => String(n).trim()).filter(fit)
        if (topic) topicOf.set(a.run + '|' + a.label, topic.replace(/:.*/, ''))
      } catch (e) { if (/HTTP/.test(e.message)) { console.log('FAILED proposal', a.label, e.message.slice(0, 100)); continue } }
      done.set(a.run + '|' + a.label, needs)
      fs.appendFileSync(file, JSON.stringify(Object.assign({key: a.run + '|' + a.label, needs}, topicOf.has(a.run + '|' + a.label) ? {topic: topicOf.get(a.run + '|' + a.label)} : {})) + '\n')
    }
  }))
  return done
}

const topicOf = new Map()

async function section(a, needs) {
  const c = new CustomRequest()
  c.prompt = a.request
  c.needs = needs
  c.parts = a.parts
  const found = []
  for (const need of needs) {
    const asked = need.slice(0, 300)
    const text = 'find_intent_function:\n' + await hostLookup.find('find_intent_function', asked, true) + '\nfind_sdk_function:\n' + await hostLookup.find('find_sdk_function', asked, false)
    found.push('For "' + need + '":\n' + text.slice(0, LOOKUP_CHARS))
  }
  c.phone = found.join('\n\n')
  c.compose = spec => spec === null ? a.program : (current === null ? '' : withSection(a.program, current) || '')
  let current = null
  c.verify = jev
  const asks = []
  let finish = ''
  // The section composed is the text the writer holds: what was answered, or that with its edits in.
  const held = []
  const {applyRepair} = loadVera('VeraRepair')
  const written = await writeSection(c, language, async (system, user, budget, think) => {
    const meta = {}
    const reply = await deepseek(system, user, budget, {think}, meta)
    finish = meta.finish
    asks.push({system, user, reply, think, finish: meta.finish, usage: meta.usage, model: meta.model})
    const quoted = user.match(/\n\nYour section:\n([\s\S]*?)\n\nIt failed:/)
    const whole = quoted && reply.includes('<<<<<<< SEARCH') ? applyRepair(quoted[1], reply).source : reply
    current = parseSection(whole || '') ? whole : null
    held.push(current)
    return reply
  }, undefined, () => finish)
  return {written, asks}
}

/**
 * A decline kept (--decline): the last need declined and the rest done, or a bare <cannot> for it alone, as a first answer (one
 * mended by edits as the section its edits made, its <cannot> kept), turn 'decline' as export.js marks a section that declines.
 */
function keepDecline(x, rows, note) {
  if (!x.declined) { note(x.ok ? 'did it all' : 'not a clean decline'); return }
  const l = x.last
  if (l.finish !== 'stop' || SCENE.test(l.reply)) { note(l.finish !== 'stop' ? 'cut off' : 'scene'); return }
  const quoted = l.user.match(/\n\nYour section(?: was)?:\n([\s\S]*?)\n\nIt failed:/)
  const asked = quoted ? l.user.slice(0, l.user.indexOf(quoted[0])) : l.user
  let reply = l.reply.trim()
  if (quoted && reply.includes('<<<<<<< SEARCH')) {
    const tags = (reply.match(/<cannot\s+need\s*=\s*"[^"]*"\s*>[\s\S]*?<\/cannot>/g) || []).join('\n')
    const whole = loadVera('VeraRepair').applyRepair(quoted[1], reply.replace(/<cannot\s+need\s*=\s*"[^"]*"\s*>[\s\S]*?<\/cannot>/g, '')).source
    if (!whole || !parseSection(whole)) { note('edits that do not apply'); return }
    reply = whole.trim() + (tags ? '\n' + tags : '')
  }
  if (x.needs.length > 1 && !/<functions>/.test(reply)) { note('no section beside the decline'); return }
  rows.push({messages: [{role: 'system', content: localSystem(l.system, asked, [language])}, {role: 'user', content: asked}, {role: 'assistant', content: reply}],
    metadata: {family: x.family, split, role: 'language', source: 'new-section', task: 'section', turn: 'decline', ...(quoted ? {repaired: true} : {}),
      label: x.label, run: x.run, needs: x.needs, declined: [x.needs[x.needs.length - 1]], calls: x.asks, teacher: l.model, usage: l.usage,
      checks: ['compiled', 'smoke run', 'targets found', 'Jev']}})
}

async function main() {
  const list = apps()
  console.log(list.length + ' apps on the ' + split + ' side')
  const needs = await propose(list)
  const asksFile = out + '.asks.jsonl'
  const done = new Map(fs.existsSync(asksFile) ? fs.readFileSync(asksFile, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).map(x => [x.key, x]) : [])
  const jobsList = list.flatMap(a => (needs.get(a.run + '|' + a.label) || []).slice(0, perApp).map(p => jobNeeds(a, p))
    .map(ns => ({a, needs: ns, need: ns.join('; '), key: hash(a.run + a.label + ns.join('\n')).slice(0, 20)})))
  const queue = jobsList.filter(j => !done.has(j.key))
  console.log(jobsList.length + ' needs, ' + queue.length + ' to write')
  // Every query's vector at once: one by one the model is loaded for each.
  const nativeLlama = globalThis.__veraModules['libllama.so']
  await hostLookup.ready()
  const texts = [...new Set(queue.flatMap(j => j.needs.map(n => n.slice(0, 300))))]
  for (let i = 0; i < texts.length; i += 64) await nativeLlama.llamaEmbedBatch(texts.slice(i, i + 64))
  const started = Date.now()
  let n = 0
  await Promise.all(Array.from({length: jobs}, async () => {
    while (queue.length) {
      const j = queue.shift()
      try {
        const {written, asks} = await section(j.a, j.needs)
        const ok = written.section !== null && written.failed === '' && written.missed.length === 0 && written.cannot.length === 0
        // With --decline: what it declined, the last need (the one this phone cannot do) and nothing else.
        const last = j.needs[j.needs.length - 1]
        const declinedOk = declines && (j.needs.length === 1 ? written.section === null && written.cannot.length > 0
          : written.section !== null && written.declined.size === 1 && written.declined.has(last) && written.missed.length === 1 && written.missed[0] === last)
        const x = {key: j.key, run: j.a.run, label: j.a.label, family: j.a.family, need: j.need, needs: j.needs, topic: topicOf.get(j.a.run + '|' + j.a.label) || '',
          ok, declined: declinedOk, why: ok ? '' : (written.cannot ? 'cannot: ' + written.cannot : written.failed).slice(0, 160), asks: asks.length,
          last: asks.length ? asks[asks.length - 1] : null}
        done.set(j.key, x)
        fs.appendFileSync(asksFile, JSON.stringify(x) + '\n')
        if (++n % 100 === 0) console.log(n, Math.round((Date.now() - started) / 1000) + ' s', JSON.stringify(spent))
      } catch (e) { console.log('FAILED', j.a.label, String(e.message).slice(0, 120)) }
    }
  }))
  const rows = [], why = {}
  const note = k => { why[k] = (why[k] || 0) + 1 }
  for (const j of jobsList) {
    const x = done.get(j.key)
    if (!x) { note('not asked'); continue }
    if (CHANGES_WHAT_IS.test(x.need)) { note('about what is there already'); continue }
    if (declines) { keepDecline(x, rows, note); continue }
    if (NOT_DONE.has(x.run + '|' + x.label + '|' + x.need)) { note('seen not to do it'); continue }
    if (!x.ok) { note(x.why.replace(/:.*/, '')); continue }
    const l = x.last
    if (l.finish !== 'stop' || SCENE.test(l.reply) || /<cannot\b/.test(l.reply)) { note(l.finish !== 'stop' ? 'cut off' : 'scene or refusal'); continue }
    if (!l.user.includes('\n\nPhone functions found ')) { note('no phone function found'); continue }
    const repair = l.user.includes(FAILED_MARK)
    if (repair && !l.reply.includes('<<<<<<< SEARCH')) { note('mended by writing it again'); continue }
    // The app finds a SEARCH by its lines, spaces aside; what is trained on copies them exactly, once.
    const held = repair && l.user.match(/\n\nYour section:\n([\s\S]*?)\n\nIt failed:/)
    if (repair && (!held || [...l.reply.matchAll(/<<<<<<< SEARCH\n([\s\S]*?)\n?=======\n/g)].some(m => held[1].split(m[1]).length !== 2))) { note('a SEARCH part not copied exactly'); continue }
    // The section the answer leaves: a repair's edits applied to the failed one, so a call that only the failed one had does not count.
    const made = repair ? loadVera('VeraRepair').applyRepair(held[1], l.reply).source : l.reply
    // Asked to have the phone do something and done on the screen alone: Jev may let it pass, it is not what to learn.
    if (phoneNeeds && !/(sdk\.call\(\s*"(?!Vera\.Ask\.)|intent\.call\()/.test(made || '')) { note('a phone need with no call'); continue }
    rows.push({messages: [{role: 'system', content: localSystem(l.system, l.user, [language])}, {role: 'user', content: l.user}, {role: 'assistant', content: l.reply.trim()}],
      metadata: Object.assign({family: x.family, split, role: repair ? 'repair' : 'language'}, repair ? {error_source: 'teacher'} : {}, {source: 'new-section', task: 'section', turn: repair ? 'repair' : 'first',
        label: x.label, run: x.run, needs: [x.need], calls: x.asks, teacher: l.model, usage: l.usage, checks: ['compiled', 'smoke run', 'targets found', 'Jev']}, x.topic ? {topic: x.topic} : {})})
    // For data/v3, which has no repair set: the section its edits made, as the first answer to the request without the failure.
    if (phoneNeeds && repair) {
      const asked = l.user.slice(0, l.user.indexOf('\n\nYour section:\n'))
      if (made && parseSection(made)) rows.push({messages: [{role: 'system', content: localSystem(l.system, asked, [language])}, {role: 'user', content: asked}, {role: 'assistant', content: made}],
        metadata: {family: x.family, split, role: 'language', source: 'new-section', task: 'section', turn: 'first', repaired: true,
          label: x.label, run: x.run, needs: [x.need], calls: x.asks, teacher: l.model, usage: l.usage, checks: ['compiled', 'smoke run', 'targets found', 'Jev'], ...(x.topic ? {topic: x.topic} : {})}})
    }
  }
  rows.sort((p, q) => hash(JSON.stringify(p.messages[1])) < hash(JSON.stringify(q.messages[1])) ? -1 : 1)
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r) + '\n').join(''))
  const by = {}
  for (const r of rows) by[r.metadata.role] = (by[r.metadata.role] || 0) + 1
  console.log(JSON.stringify({needs: jobsList.length, kept: rows.length, by, notKept: why, spent}, null, 1))
}
main().catch(e => { console.error(e); process.exit(1) })
