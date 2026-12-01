#!/usr/bin/env node
// Small changes people ask for most and the teacher's requests hold least of: rename, remove, recolour, reorder, another
// default, other decimals... Written on programs the data has, nothing asked of a model. Each is proven on the screens: both
// programs are played through the same steps (as built, every switch flipped, entries added) and every screen after must be
// the screen before with exactly what was asked done to it.
//
//   node tools/small-edits.js RAW_EXPORT -o FILE [--app HARNESS] [--per 60] [--held 6]
//
// RAW_EXPORT is tools/export.js's output without --app; FILE holds rows for export.js --extra. --per: examples of a kind in
// train (--held in validation and test). The same input gives the same file.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const out = option('-o', '')
const per = Number(option('--per', '60'))
const held = Number(option('--held', '6'))
const perSection = Number(option('--per-section', '24'))
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-probe-rag', 'tools', 'vera-harness')))
const data = args[0]
if (!out || !data) { console.error('usage: small-edits.js RAW_EXPORT -o FILE'); process.exit(2) }
// The same clock and the same dice for both programs.
const NOW = Date.UTC(2026, 4, 12, 9, 30)
Date.now = () => NOW
let dice = 1
Math.random = () => { dice = (dice * 16807) % 2147483647; return dice / 2147483647 }
const {loadVera} = require(path.join(harness, 'source-loader'))
console.info = () => {}
const {compileVeraSource} = loadVera('VeraCompiler')
const {checkPlainProgram} = loadVera('agent/AgentSurfaceEdit')
const {applyRepair} = loadVera('VeraRepair')
const I = loadVera('VeraInterpreter')
const U = loadVera('VeraUi')
const {parseSection, stillWorks} = loadVera('agent/AgentCustom')
const {compositionFromJson, composeFrom} = loadVera('VeraComposition')
const {writtenSectionAt} = loadVera('agent/AgentSectionEdit')
const {editsBetween} = require('./render-local').load(harness)

const hash = text => crypto.createHash('sha256').update(text).digest('hex')
function randomOf(text) {
  let seed = parseInt(hash(text).slice(0, 8), 16)
  return () => { seed = (seed + 0x6D2B79F5) >>> 0; let t = seed; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
}
const one = (list, rand) => list[Math.floor(rand() * list.length)]
const esc = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

// ---- calls in a program's text ----

/** The end of what opens at `at` (a bracket), past its closing one; -1 when it never closes. */
function closeOf(s, at) {
  let depth = 0
  for (let i = at; i < s.length; i++) {
    const c = s[i]
    if (c === '"') { for (i++; i < s.length && s[i] !== '"'; i++) if (s[i] === '\\') i++; continue }
    if ('([{'.includes(c)) depth++
    if (')]}'.includes(c) && --depth === 0) return i + 1
  }
  return -1
}
/** What is inside the brackets that open at `at`, as [from, to] of each item. */
function itemsOf(s, at) {
  const end = closeOf(s, at), items = []
  if (end < 0) return null
  let depth = 0, from = at + 1
  for (let i = at + 1; i < end - 1; i++) {
    const c = s[i]
    if (c === '"') { for (i++; i < end && s[i] !== '"'; i++) if (s[i] === '\\') i++; continue }
    if ('([{'.includes(c)) depth++
    else if (')]}'.includes(c)) depth--
    else if (c === ',' && depth === 0) { items.push([from, i]); from = i + 1 }
  }
  if (s.slice(from, end - 1).trim()) items.push([from, end - 1])
  return items.map(([a, b]) => { while (/\s/.test(s[a])) a++; while (/\s/.test(s[b - 1])) b--; return [a, b] })
}
/** Every ui.NAME(...) as {at, end, args: [from, to][], text(i)}. */
function callsOf(s, name) {
  const found = []
  for (const m of s.matchAll(new RegExp('\\bui\\.' + name + '\\(', 'g'))) {
    const open = m.index + m[0].length - 1, args = itemsOf(s, open)
    if (args) found.push({name, at: m.index, end: closeOf(s, open), args, text: i => i < args.length ? s.slice(args[i][0], args[i][1]) : ''})
  }
  return found
}
const literal = t => /^"[^"\\]*"$/.test(t) ? t.slice(1, -1) : null
const put = (s, [from, to], text) => s.slice(0, from) + text + s.slice(to)
/** Calls of the names whose argument `i` is a literal that no other of them has. */
function named(s, names, i) {
  const all = names.flatMap(n => callsOf(s, n)).map(c => Object.assign(c, {label: literal(c.text(i))})).filter(c => c.label)
  return all.filter(c => all.filter(o => o.label.toLowerCase() === c.label.toLowerCase()).length === 1 && c.label.length < 40)
}
/** The program without list item [from, to]: with the comma and the space that went with it. */
function withoutItem(s, [from, to]) {
  let a = from, b = to
  const after = s.slice(b).match(/^\s*,\s*/)
  if (after) b += after[0].length
  else { const before = s.slice(0, a).match(/,\s*$/); if (before) a -= before[0].length }
  return s.slice(0, a) + s.slice(b)
}
/** The list [..] a call is directly an item of: {open, items}, or null. */
function listOf(s, call) {
  for (let open = s.lastIndexOf('[', call.at); open >= 0; open = s.lastIndexOf('[', open - 1)) {
    const items = itemsOf(s, open)
    if (items && items.some(([a, b]) => a === call.at && b === call.end)) return {open, items}
    if (call.at - open > 4000) return null
  }
  return null
}
/** The view's blocks between its header and its return: each `  {` ... `  }` on lines of their own, {from, to, text}. */
function blocksOf(s) {
  const at = s.indexOf('function view(state: AppState)')
  const lines = s.split('\n'), starts = []
  let pos = 0
  for (const l of lines) { if (pos > at && l === '  {') { const open = pos + 2, end = closeOf(s, open); if (end > 0 && s[end] === '\n') starts.push({from: pos, to: end + 1, text: s.slice(pos, end + 1)}) } pos += l.length + 1 }
  return starts
}

// ---- screens ----

const KEEP = n => { const o = {}; for (const k of Object.keys(n)) if (k !== 'id' && k !== 'children') o[k] = n[k]; o.children = n.children.map(KEEP); return o }
class Play {
  constructor(source) {
    const c = compileVeraSource(source)
    this.handlers = c.handlers
    this.host = new U.UiHostEnvironment()
    this.vm = new I.VirtualMachine(I.deserializeVbc2(c.vbc2), this.host)
    this.state = this.vm.execute('init')
  }
  screen() { return U.decodeVeraUi(this.vm.execute('view', [this.state])).map(KEEP) }
  step(name, value) {
    const kind = this.handlers.get(name)
    const v = kind === 'number' ? new I.VeraNumberValue(Number(value) || 0) : kind === 'boolean' ? new I.VeraBooleanValue(true) : new I.VeraStringValue(String(value))
    this.host.effectsAllowed = true
    try { this.state = this.vm.execute(name, [this.state, v]) } finally { this.host.effectsAllowed = false; this.host.pendingEffects = [] }
  }
}
/** The screens of a program through fixed steps: as built, after each handler that shows or sets something, with entries. */
function screensOf(source, handlers) {
  const shots = []
  const play = steps => {
    dice = 7
    try { const p = new Play(source); for (const [h, v] of steps) p.step(h, v); shots.push(p.screen()) } catch (e) { shots.push('trap ' + (e.trapCode || e.message)) }
  }
  play([])
  for (const h of handlers.slice(0, 24)) play([[h, '3']])
  const drafts = handlers.filter(h => /^set_draft/.test(h)), adds = handlers.filter(h => /^add/i.test(h))
  for (const add of adds.slice(0, 2)) {
    play([1, 2, 3].flatMap(n => drafts.map(d => [d, String(n)]).concat([[add, '0']])))
    play(Array.from({length: 60}, (_x, n) => n + 1).flatMap(n => drafts.map(d => [d, String(n)]).concat([[add, '0']])))
  }
  return shots
}
const walk = (n, f) => { f(n); n.children.forEach(c => walk(c, f)) }
const all = (shot, f) => { if (typeof shot !== 'string') shot.forEach(n => walk(n, f)) }
const copy = x => JSON.parse(JSON.stringify(x))
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b)
/** A node's text `from`, in the kinds, made `to`: what a rename does to a screen. */
const retext = (kinds, from, to) => shot => { all(shot, n => { if (!kinds.includes(n.kind)) return; for (const k of Object.keys(n)) if (n[k] === from) n[k] = to }); return shot }
/** The nodes `which` says are gone from a screen. */
const prune = which => shot => { if (typeof shot === 'string') return shot; const cut = n => { n.children = n.children.filter(c => !which(c)); n.children.forEach(cut) }; shot.forEach(cut); return shot }

// ---- the kinds: (program, rand, label of the app) -> {say, after, want: screen before -> screen after} or null ----

const q = s => '"' + s + '"'
const pickOne = (list, rand) => list.length ? one(list, rand) : null
const BUTTONS = {'Add': ['Save', 'Log it', 'Add entry', 'Save entry'], 'Remove': ['Delete', 'Erase', 'Take off'], 'Reset': ['Clear', 'Start again', 'Clear all'], 'Start': ['Begin', 'Go'], 'Stop': ['Pause', 'End'],
  'Done': ['Finished', 'Mark done', 'Complete'], 'Remove last': ['Undo last', 'Delete last'], 'Start over': ['New game', 'Restart', 'Begin again'], 'Play again': ['One more round', 'New game'], 'Check': ['Check answer', 'Submit'],
  'Add task': ['New task', 'Save task'], 'Undo last': ['Take back', 'Undo'], 'Skip': ['Next one', 'Pass'], 'Next question': ['Continue', 'Next'], 'Start quiz': ['Begin quiz', 'Quiz me'], 'Next': ['Continue', 'Forward'],
  'Previous': ['Back', 'Earlier'], 'Cancel': ['Never mind', 'Close'], 'Save': ['Keep', 'Store'], 'Clear': ['Empty', 'Wipe'], 'Clear history': ['Delete history', 'Erase history'], 'Flip': ['Turn over', 'Flip it'], 'Another': ['One more', 'New one'],
  'Add dose': ['Log dose', 'Took a dose'], 'Next round': ['Go on', 'Round done'], 'Flip card': ['Show the other side', 'Turn card'], 'Start round': ['Begin round', 'Go']}
const FIELDS = {'Note': ['Comment', 'Remark'], 'Notes': ['Comments', 'Remarks'], 'Amount': ['How much', 'Quantity'], 'Minutes': ['Duration in minutes', 'Time spent'], 'Item': ['Thing', 'Product'], 'Hours': ['Hours spent', 'Time in hours'],
  'Price': ['Cost', 'Price paid'], 'Name': ['Full name', 'Who'], 'Weight': ['Body weight', 'Weight lifted'], 'Distance': ['How far', 'Length of route'], 'Player': ['Player name', 'Who played'], 'Number': ['Value', 'Your number'], 'Task': ['To do', 'What to do'],
  'Reps': ['Repetitions', 'Times'], 'Service': ['Work done', 'Job'], 'Drink': ['Beverage', 'What you drank'], 'Owner': ['Person', 'Belongs to'], 'Category': ['Type', 'Group'], 'Servings': ['Portions', 'People eating'], 'Score': ['Points', 'Result'],
  'Plant': ['Plant name', 'Which plant'], 'Meal': ['Dish', 'What you ate'], 'Goal hours': ['Target hours', 'Hours I want'], 'Hourly rate ($)': ['Pay per hour ($)', 'Rate ($)'], 'Height (cm)': ['Height in cm', 'How tall (cm)'], 'Weight (kg)': ['Weight in kg', 'Body weight (kg)'],
  'Interest rate (%)': ['Yearly rate (%)', 'Rate (%)'], 'Daily goal (minutes)': ['Minutes a day', 'Daily target (minutes)'], 'Monthly payment ($)': ['Payment each month ($)', 'Paid monthly ($)'], 'Weekly goal (minutes)': ['Minutes a week', 'Weekly target (minutes)'],
  'Title': ['Name', 'Heading'], 'City': ['Town', 'Place'], 'Description': ['Details', 'What it is'], 'Bill': ['Total bill', 'Check'], 'Date': ['Day', 'When'], 'Location': ['Place', 'Where'], 'Person': ['Name', 'Who'], 'Book': ['Book title', 'Which book'], 'Word': ['New word', 'Your word']}
const restat = (label, rand) => {
  let m
  if ((m = label.match(/^Total (.+)$/))) return one([m[1][0].toUpperCase() + m[1].slice(1) + ' in all', 'All ' + m[1], 'Overall ' + m[1]], rand)
  if ((m = label.match(/^(.+) left$/))) return one(['Remaining ' + m[1].toLowerCase(), m[1] + ' to go', m[1] + ' still left'], rand)
  if ((m = label.match(/^Current (.+)$/))) return one([m[1][0].toUpperCase() + m[1].slice(1) + ' now', 'My ' + m[1]], rand)
  if ((m = label.match(/^Average (.+)$/))) return one(['Mean ' + m[1], 'Usual ' + m[1], m[1][0].toUpperCase() + m[1].slice(1) + ' on average'], rand)
  const known = {'Score': ['Points', 'My score'], 'Remaining': ['Left', 'Still to go'], 'Accuracy': ['Hit rate', 'Percent right'], 'Correct': ['Right answers', 'Got right'], 'Subtotal': ['Before tax', 'Sum'], 'Tax': ['Sales tax', 'Tax added'], 'Streak': ['Days in a row', 'Run'],
    'This week': ['Last 7 days', 'Week so far'], 'Monthly payment': ['Paid each month', 'Each month'], 'Goal progress': ['Progress', 'How far along'], 'Words per minute': ['Speed', 'WPM'], 'Answered': ['Questions done', 'Done'], 'Caffeine today': ['Today in all', 'Caffeine so far'], 'Level': ['Stage', 'Rank'], 'Entries': ['Logged', 'How many']}
  return known[label] ? one(known[label], rand) : null
}
const COLORS = {green: '#2e7d32', blue: '#1565c0', purple: '#6a1b9a', orange: '#ef6c00', red: '#c62828', teal: '#00796b', pink: '#c2185b', brown: '#5d4037'}
const EMPTY = ['Nothing yet, add your first one', 'No entries so far', 'It is empty here', 'Start by adding one', 'Your list is empty']
const STAT = ['NumberStat', 'Stat']
const STATS = ['numberstat', 'stat']
/** Where a figure's own number is written next to a unit. */
const UNITS = [[/\bminutes?\b/i, ' min'], [/\bhours?\b/i, ' h'], [/\bdistance\b/i, ' km'], [/\bweight\b/i, ' kg'], [/\bcalories\b/i, ' kcal']]
/** The state field a program starts with, shown in a field of the screen. */
function defaults(s) {
  const init = s.match(/^function init\(\): AppState \{[\s\S]*?^\}/m)
  if (!init) return []
  return ['TextField', 'NumberField'].flatMap(n => named(s, [n], 1)).map(c => {
    const f = c.text(2).match(/^state\.(\w+)$/)
    const m = f && init[0].match(new RegExp('\\b' + f[1] + ': ("?)(\\d+)("?)(?=[,}])'))
    if (!m || f[1].startsWith('draft_')) return null
    return {label: c.label, field: f[1], text: m[0], now: Number(m[2]), make: v => f[1] + ': ' + m[1] + v + m[3], min: c.name === 'NumberField' ? Number(c.text(3)) : 0, max: c.name === 'NumberField' ? Number(c.text(4)) : Infinity, init: init[0]}
  }).filter(d => d && d.now > 0 && Number.isFinite(d.min) && !Number.isNaN(d.max))
}
/** Whether the handler itself holds the number to its limit: raising the field's alone would not be enough. */
const clamps = (s, handler, max) => { const f = handler && s.match(new RegExp('^function ' + handler + '\\([\\s\\S]*?^\\}', 'm')); return !f || new RegExp('\\b' + max + '\\b').test(f[0]) }
const nice = v => v >= 1000 ? v + 500 : v >= 100 ? v + 50 : v >= 20 ? v + 10 : v >= 10 ? v + 5 : v + 1
const ROWS = /( *)let i: number = (\w+) - 1;\n\s*while \(i >= 0 && i > \2 - 21\) \{/

const KINDS = {
  title(s, rand) {
    const c = callsOf(s, 'Header')[0], t = c && literal(c.text(1))
    if (!t || t.length > 24 || /^My /.test(t)) return null
    const to = one(['My ' + t, t + ' Plus', 'Our ' + t, 'Daily ' + t, t + ' Helper', 'Simple ' + t], rand)
    return {say: one([`Rename the app to ${q(to)}`, `Change the title to ${to}`, `Call it ${q(to)} instead of ${q(t)}`, `The title should say ${to}`], rand), after: put(s, c.args[1], q(to)), want: retext(['header'], t, to)}
  },
  subtitle(s, rand) {
    const c = callsOf(s, 'Header')[0], t = c && literal(c.text(3))
    if (!t) return null
    return {say: one(['Remove the line under the title', 'Take away the subtitle in the header', `Delete the text ${q(t)} at the top`, 'I do not need the description under the title'], rand), after: put(s, c.args[3], '""'), want: retext(['header'], t, '')}
  },
  eyebrow(s, rand) {
    const c = callsOf(s, 'Header')[0], t = c && literal(c.text(2)), title = c && literal(c.text(1))
    if (!t || t === literal(c.text(3)) || t === title) return null
    return {say: one([`Remove the small ${q(t)} above the title`, `Get rid of ${q(t)} at the top`, 'Drop the little caption over the title', `Take ${q(t)} out of the header`], rand), after: put(s, c.args[2], '""'), want: retext(['header'], t, '')}
  },
  buttonLabel(s, rand) {
    const c = pickOne(named(s, ['Button'], 1).filter(c => BUTTONS[c.label]), rand)
    if (!c) return null
    const to = one(BUTTONS[c.label], rand)
    if (s.includes(q(to))) return null
    // What says to tap it names it as it is called now.
    const hint = new RegExp('\\b([Tt]ap|[Pp]ress) ' + esc(c.label) + '(?=[ .,"])', 'g')
    const after = put(s, c.args[1], q(to)).replace(hint, (_x, v) => v + ' ' + to)
    return {say: one([`Rename the ${c.label} button to ${to}`, `Change the ${q(c.label)} button to say ${q(to)}`, `The ${c.label} button should read ${to}`, `Call the ${c.label} button ${q(to)}`, `${to} instead of ${c.label} on the button`], rand), after,
      want: shot => { retext(['button'], c.label, to)(shot); all(shot, n => { for (const k of Object.keys(n)) if (typeof n[k] === 'string') n[k] = n[k].replace(hint, (_x, v) => v + ' ' + to) }); return shot }}
  },
  fieldLabel(s, rand) {
    const c = pickOne(named(s, ['TextField', 'NumberField'], 1).filter(c => FIELDS[c.label]), rand)
    if (!c) return null
    const to = one(FIELDS[c.label], rand)
    if (s.includes(q(to))) return null
    return {say: one([`Rename the ${c.label} field to ${q(to)}`, `Change the label ${q(c.label)} to ${q(to)}`, `The ${c.label} box should be called ${to}`, `Label the ${c.label} input ${q(to)}`], rand), after: put(s, c.args[1], q(to)), want: retext(['field', 'numberfield'], c.label, to)}
  },
  figureLabel(s, rand) {
    const c = pickOne(named(s, STAT, 1), rand), to = c && restat(c.label, rand)
    if (!to || s.includes(q(to))) return null
    return {say: one([`Rename ${q(c.label)} to ${q(to)}`, `Change the ${c.label} label to ${to}`, `Call the ${c.label} figure ${q(to)}`, `${q(c.label)} should say ${q(to)}`], rand), after: put(s, c.args[1], q(to)), want: retext(STATS, c.label, to)}
  },
  removeFigure(s, rand) {
    const c = pickOne(named(s, STAT, 1), rand), list = c && listOf(s, c)
    if (!list || list.items.length < 2) return null
    const group = callsOf(s, 'MetricGroup').find(g => g.args[2] && g.args[2][0] === list.open)
    if (!group || !/^\d$/.test(group.text(1))) return null
    const columns = Math.min(Number(group.text(1)), list.items.length - 1)
    const after = put(withoutItem(s, [c.at, c.end]), group.args[1], String(columns)), label = c.label
    const rest = list.items.map(([a, b]) => s.slice(a, b)).filter(t => t !== s.slice(c.at, c.end)).map(t => (t.match(/"[^"]*", "([^"]*)"/) || [])[1])
    return {say: one([`Remove the ${label} figure`, `Take ${q(label)} off the screen`, `I do not need ${label}, remove it`, `Get rid of the ${label} number`, `Hide ${q(label)}`], rand), after,
      want: shot => { prune(n => STATS.includes(n.kind) && n.label === label)(shot); all(shot, n => { if (n.kind === 'metricgroup' && rest.some(r => n.children.some(x => x.label === r))) n.columns = columns }); return shot }}
  },
  removeBanner(s, rand) {
    const block = pickOne(blocksOf(s).filter(b => b.text.split('\n').length === 4 && /^ *sections\.push\(ui\.Section\("\w+", "", "", \[ui\.InsetBanner\("\w+", "[^"]+"/m.test(b.text)), rand)
    if (!block) return null
    const title = block.text.match(/ui\.InsetBanner\("\w+", "([^"]+)"/)[1]
    if (s.split(q(title)).length !== 2) return null
    const empty = n => n.kind === 'section' && n.children.length === 1 && n.children[0].kind === 'banner' && JSON.stringify(n.children[0]).includes(q(title))
    return {say: one([`Remove the ${q(title)} banner`, `Get rid of the note saying ${q(title)}`, `Delete the ${q(title)} message`, `Take away the banner ${q(title)}`], rand), after: s.slice(0, block.from) + s.slice(block.to), want: prune(empty)}
  },
  move(s, rand) {
    const blocks = blocksOf(s)
    const name = b => { const t = [...b.text.matchAll(/ui\.Section\("\w+", "([^"]+)"|ui\.SectionHeader\("\w+", "([^"]+)"|ui\.ListItem\("\w+", "(Settings)"/g)].map(m => m[1] || m[2] || m[3]); return t.length && s.split(q(t[0])).length === 2 ? t[0] : null }
    const known = blocks.map(name), from = Math.floor(rand() * blocks.length)
    if (blocks.length < 2 || !known[from] || blocks.some((b, i) => i && b.from !== blocks[i - 1].to)) return null
    const way = one(['top', 'bottom', 'above'], rand), t = known[from]
    const others = blocks.map((_b, i) => i).filter(i => i !== from)
    let to
    let say
    if (way === 'top') { if (from === 0) return null; to = 0; say = one([`Move ${q(t)} to the top`, `Put the ${t} part first, right under the title`, `${t} should come first on the screen`], rand) }
    else if (way === 'bottom') { if (from === blocks.length - 1) return null; to = others.length; say = one([`Move ${q(t)} to the bottom`, `Put the ${t} part last`, `${t} should be at the end of the screen`], rand) }
    else { const k = others.filter(i => i < from && known[i])[0]; if (k === undefined) return null; to = others.indexOf(k); say = one([`Put ${q(t)} above ${q(known[k])}`, `Move ${t} before ${known[k]}`, `Show ${t} above ${known[k]}`], rand) }
    const order = others.slice(); order.splice(to, 0, from)
    const after = s.slice(0, blocks[0].from) + order.map(i => blocks[i].text).join('') + s.slice(blocks[blocks.length - 1].to)
    // The same parts, another order: every block has its own names, so nothing else can change.
    return {say, after, check: (a, b) => typeof a === 'string' ? a === b : typeof b !== 'string' && a.length === b.length && a.every((n, i) => { const x = n.children.map(c => JSON.stringify(c)), y = b[i].children.map(c => JSON.stringify(c)); return x[0] === y[0] && same(x.slice().sort(), y.slice().sort()) })}
  },
  theme(s, rand) {
    const c = callsOf(s, 'AppTheme')[0], t = c && literal(c.text(0))
    if (!t) return null
    const to = one(['clean', 'soft', 'expressive', 'editorial', 'technical', 'playful'].filter(x => x !== t), rand)
    const words = {clean: 'clean', soft: 'soft', expressive: 'bold and expressive', editorial: 'magazine-like, editorial', technical: 'technical', playful: 'playful'}
    return {say: one([`Make it look more ${words[to]}`, `Use the ${to} theme`, `Give the app a ${words[to]} look`, `Change the style to ${to}`], rand), after: put(s, c.args[0], q(to)), want: shot => { all(shot, n => { if (n.kind === 'apptheme') n.style = to }); return shot }}
  },
  color(s, rand) {
    const c = callsOf(s, 'AppTheme')[0], t = c && literal(c.text(1))
    if (t !== '') return null
    const name = one(Object.keys(COLORS), rand), to = COLORS[name]
    return {say: one([`Make the app ${name}`, `Use ${name} as the main color`, `Change the accent color to ${name}`, `I want it ${name}`, `${name[0].toUpperCase() + name.slice(1)} instead of this color please`], rand), after: put(s, c.args[1], q(to)), shape: n => n.kind === 'apptheme', field: to}
  },
  buttonStyle(s, rand) {
    const c = pickOne(named(s, ['Button'], 1).filter(c => literal(c.text(0))), rand)
    if (!c) return null
    const t = literal(c.text(0)), to = one(['danger', 'success', 'primary', 'secondary'].filter(x => x !== t), rand), label = c.label
    const say = {danger: [`Make the ${label} button red`, `${label} button in red`, `Color the ${label} button red`], success: [`Make the ${label} button green`, `The ${label} button should be green`, `Turn the ${label} button green`],
      primary: [`Make ${label} the main button`, `Make the ${label} button stand out`, `Fill the ${label} button with the main color`], secondary: [`Make the ${label} button less prominent`, `The ${label} button should not stand out so much`, `Make ${label} a plain button`]}[to]
    return {say: one(say, rand), after: put(s, c.args[0], q(to)), want: shot => { all(shot, n => { if (n.kind === 'button' && n.text === label) n.style = to }); return shot }}
  },
  figureStyle(s, rand) {
    const c = pickOne(named(s, STAT, 1).filter(c => literal(c.text(0))), rand)
    if (!c) return null
    const t = literal(c.text(0)), to = one(['accent', 'success', 'warning', 'danger', 'default'].filter(x => x !== t), rand), label = c.label
    const say = {accent: [`Highlight ${label}`, `Make the ${label} figure stand out`, `Emphasize ${q(label)}`], success: [`Show ${label} in green`, `Make ${q(label)} green`], warning: [`Show ${label} in the warning color`, `Make ${q(label)} orange, like a warning`], danger: [`Show ${label} in red`, `Make ${q(label)} red`],
      default: [`Do not highlight ${label}`, `Make ${q(label)} look like a normal figure`]}[to]
    return {say: one(say, rand), after: put(s, c.args[0], q(to)), want: shot => { all(shot, n => { if (STATS.includes(n.kind) && n.label === label) n.style = to }); return shot }}
  },
  decimals(s, rand) {
    const c = pickOne(named(s, ['NumberStat'], 1).filter(c => c.args.length >= 8 && (c.args.length === 8 || /^\d$/.test(c.text(8)))), rand)
    if (!c) return null
    const now = c.args.length > 8 ? Number(c.text(8)) : -1, to = one([0, 1, 2].filter(x => x !== now), rand), label = c.label
    const say = {0: [`Round ${label} to a whole number`, `No decimals on ${label}`, `Show ${q(label)} without decimals`], 1: [`Show ${label} with one decimal`, `One digit after the point for ${label}`], 2: [`Show ${label} with two decimals`, `Two digits after the point for ${q(label)}`]}[to]
    const after = now < 0 ? s.slice(0, c.args[7][1]) + ', ' + to + s.slice(c.args[7][1]) : put(s, c.args[8], String(to))
    return {say: one(say, rand), after, want: shot => { all(shot, n => { if (n.kind === 'numberstat' && n.label === label) n.decimals = to }); return shot }}
  },
  unit(s, rand) {
    // A program that counts in miles or pounds is not given kilometres.
    const other = /\b(miles?|mi|lbs?|pounds?|ounces?|oz)\b/i.test(s)
    const c = pickOne(named(s, ['NumberStat'], 1).filter(c => literal(c.text(4)) !== null && (literal(c.text(4)).trim() || (!other && !c.label.includes('(') && literal(c.text(3)) === '' && UNITS.some(u => u[0].test(c.label))))), rand)
    if (!c) return null
    const now = literal(c.text(4)), label = c.label
    const to = now.trim() ? '' : UNITS.find(u => u[0].test(label))[1]
    const say = to ? [`Show ${to.trim()} after ${label}`, `Add ${q(to.trim())} after the ${label} number`, `Put the unit ${to.trim()} next to ${label}`] : [`Remove ${q(now.trim())} after ${label}`, `Drop the ${q(now.trim())} from the ${label} figure`, `Show ${label} as just the number, without ${q(now.trim())}`]
    return {say: one(say, rand), after: put(s, c.args[4], q(to)), want: shot => { all(shot, n => { if (n.kind === 'numberstat' && n.label === label) n.suffix = to }); return shot }}
  },
  startAt(s, rand) {
    const d = pickOne(defaults(s).filter(d => nice(d.now) <= d.max), rand)
    if (!d) return null
    const to = nice(d.now), next = d.init.replace(d.text, () => d.make(to))
    return {say: one([`Start ${d.label} at ${to}`, `Set the default ${d.label} to ${to}`, `${d.label} should be ${to} from the start, not ${d.now}`, `Change the starting ${d.label} from ${d.now} to ${to}`], rand), after: s.replace(d.init, () => next),
      init: [d.field, d.now, to]}
  },
  limit(s, rand) {
    const c = pickOne(named(s, ['NumberField'], 1).filter(c => /^\d+$/.test(c.text(4)) && Number(c.text(4)) > 1 && !clamps(s, literal(c.text(5)), c.text(4))), rand)
    if (!c) return null
    const now = Number(c.text(4)), to = now * one([2, 3, 5], rand), label = c.label
    return {say: one([`Let ${label} go up to ${to}`, `Allow ${label} up to ${to} instead of ${now}`, `The most for ${label} should be ${to}`, `Raise the limit of ${label} to ${to}`], rand), after: put(s, c.args[4], String(to)), want: shot => { all(shot, n => { if (n.kind === 'numberfield' && n.label === label) n.maximum = to }); return shot }}
  },
  rowsShown(s, rand) {
    const m = s.match(ROWS)
    if (!m || s.split(' - 21)').length !== 2) return null
    const to = one([5, 10, 30, 50], rand)
    return {say: one([`Show the last ${to} entries instead of 20`, `List only the latest ${to}`, `Keep the list to ${to} rows`, `Show up to ${to} entries in the list`], rand), after: s.replace(' - 21)', ` - ${to + 1})`), rows: to}
  },
  oldestFirst(s, rand) {
    const m = s.match(ROWS)
    if (!m || s.split('Newest first').length !== 2) return null
    const head = s.indexOf(m[0]), open = head + m[0].length - 1, end = closeOf(s, open), body = s.slice(open, end)
    if (body.split('i = i - 1;').length !== 2) return null
    const ind = m[1], n = m[2]
    const after = (s.slice(0, head) + `${ind}let i: number = math.max(0, ${n} - 20);\n${ind}while (i < ${n}) ` + body.replace('i = i - 1;', 'i = i + 1;') + s.slice(end)).replace('"Newest first"', '"Oldest first"')
    return {say: one(['Show the oldest entries first', 'Sort the list oldest first', 'Reverse the list so the newest is at the bottom', 'Put new entries at the end of the list'], rand), after, reversed: true}
  },
  emptyText(s, rand) {
    const c = pickOne(named(s, ['EmptyState'], 1), rand)
    if (!c) return null
    const to = one(EMPTY.filter(x => x !== c.label), rand)
    return {say: one([`Change ${q(c.label)} to ${q(to)}`, `When the list is empty say ${q(to)}`, `The empty message should be ${q(to)}`, `Instead of ${q(c.label)} write ${q(to)}`], rand), after: put(s, c.args[1], q(to)), want: retext(['emptystate'], c.label, to)}
  },
  sectionTitle(s, rand) {
    const c = pickOne(named(s, ['Section'], 1).concat(named(s, ['SectionHeader'], 1)), rand)
    if (!c || s.split(q(c.label)).length !== 2) return null
    const t = c.label, to = one(['Your ' + t.toLowerCase(), 'My ' + t.toLowerCase(), t + ' overview', t + ' for you'], rand)
    return {say: one([`Rename the ${q(t)} heading to ${q(to)}`, `Change the heading ${t} to ${to}`, `The ${t} section should be titled ${q(to)}`], rand), after: put(s, c.args[1], q(to)), want: retext(['section', 'sectionheader'], t, to)}
  },
  removeButton(s, rand) {
    const c = pickOne(named(s, ['Button'], 1).filter(c => /^(Reset|Clear|Skip|Previous|Back|Undo|Cancel|Copy|Share|Another|Start over|Remove last|Delete last)\b|\b(last|all|history)$/i.test(c.label) && literal(c.text(2))), rand), list = c && listOf(s, c)
    if (!list || list.items.length < 2) return null
    const label = c.label, handler = literal(c.text(2))
    let after = withoutItem(s, [c.at, c.end])
    // The handler nothing calls any more goes with it.
    const fn = after.match(new RegExp('^function ' + handler + '\\(state: AppState, \\w+: number\\): AppState \\{[\\s\\S]*?^\\}\\n+', 'm'))
    if (fn && after.split(new RegExp('\\b' + handler + '\\b')).length === 2) after = after.replace(fn[0], () => '')
    return {say: one([`Remove the ${label} button`, `Take away the ${q(label)} button`, `I do not need the ${label} button`, `Get rid of ${q(label)}`], rand), after, want: prune(n => n.kind === 'button' && n.text === label)}
  },
}

/** Whether the program after is the one before with what was asked done, on every screen; '' or why not. */
function proven(before, after, made) {
  const error = checkPlainProgram(after)
  if (error !== '') return 'does not pass: ' + error.slice(0, 60)
  const handlers = [...compileVeraSource(before).handlers.keys()].sort()
  const kept = handlers.filter(h => compileVeraSource(after).handlers.has(h))
  const a = screensOf(before, kept), b = screensOf(after, kept)
  if (a.some((x, i) => (typeof x === 'string') !== (typeof b[i] === 'string'))) return 'traps otherwise'
  const changed = a.some((x, i) => !same(x, b[i]))
  if (!changed) return 'shows nothing new'
  for (let i = 0; i < a.length; i++) {
    if (typeof a[i] === 'string') continue
    if (made.want) { if (!same(made.want(copy(a[i])), b[i])) return 'another screen' }
    else if (made.check) { if (!made.check(a[i], b[i])) return 'another screen' }
    else if (made.shape) { const x = copy(a[i]), y = copy(b[i]); if (!JSON.stringify(y).includes(q(made.field))) return 'not there'; for (const t of [x, y]) all(t, n => { if (made.shape(n)) for (const k of Object.keys(n)) if (k !== 'children' && typeof n[k] === 'string') n[k] = '' }); if (!same(x, y)) return 'another screen' }
  }
  const rowsOf = x => { const list = []; all(x, n => { if (n.kind === 'listgroup' && n.children.some(c => c.kind === 'listitem')) list.push(n.children.filter(c => c.kind === 'listitem')) }); return list.sort((p, r) => r.length - p.length)[0] || [] }
  if (made.rows) {
    const long = a.map((x, i) => [rowsOf(x), rowsOf(b[i])]).filter(p => p[0].length === 20)
    if (!long.length || !long.every(p => p[1].length === made.rows)) return 'not so many rows'
  }
  if (made.reversed) {
    const sets = a.map((x, i) => [rowsOf(x), rowsOf(b[i])]).filter(p => p[0].length > 1)
    const bare = list => list.map(n => JSON.stringify(n, (k, v) => k === 'id' ? undefined : v))
    if (!sets.length || !sets.every(p => same(bare(p[0]).reverse(), bare(p[1])))) return 'not the other way round'
  }
  if (made.init) {
    const [field, was, now] = made.init
    const start = src => { const p = new Play(src); return JSON.stringify(p.screen()) }
    if (start(before) === start(after)) return 'starts the same'
    void field; void was; void now
  }
  return ''
}

// ---- which, on which programs ----

const rd = (role, split) => fs.readFileSync(path.join(data, role, split + '.jsonl'), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
const EDIT_SYSTEM = 'You change a VERA-L program as the person asks.'
const report = {}, why = {}, lines = []
const note = k => { report[k] = (report[k] || 0) + 1 }
/** How people write: most plainly, some all in small letters, some politely. */
function spoken(say, rand) {
  const x = rand()
  const low = /^[A-Z][a-z]/.test(say) ? say[0].toLowerCase() + say.slice(1) : say
  const asks = /^(remove|rename|change|move|put|show|make|use|add|call|take|set|start|let|allow|hide|round|highlight|delete|drop|give|color|turn|list|keep|sort|reverse|raise|label|get|emphasize|fill)\b/.test(low)
  if (x < 0.1) return asks ? 'Please ' + low : say
  if (x < 0.18) return asks ? 'Can you ' + low + '?' : say
  if (x < 0.33) return low
  if (x < 0.5) return say + '.'
  return say
}
for (const split of ['train', 'validation', 'test']) {
  const want = split === 'train' ? per : held
  const bases = [], programs = new Set()
  for (const r of rd('refine', split).map(r => [hash('small' + JSON.stringify(r.messages)), r]).sort((a, b) => a[0] < b[0] ? -1 : 1).map(x => x[1])) {
    if (r.metadata.task !== 'program-edit' || r.metadata.turn !== 'refine') continue
    const m = r.messages[1].content.match(/^The program:\n([\s\S]*?)\n\nIt was made for: ([\s\S]*?)\n\nThe change asked for now: [\s\S]*?(\n\nMake the change[\s\S]*)$/)
    if (!m || programs.has(m[1])) continue
    programs.add(m[1])
    bases.push({row: r, program: m[1], made: m[2], rules: m[3]})
  }
  const uses = new Map(), appOf = b => b.row.metadata.run + b.row.metadata.label
  // Two changes in one request, for one in six.
  const names = Object.keys(KINDS)
  names.forEach((kind, at) => {
    let got = 0
    for (let k = 0; k < bases.length && got < want; k++) {
      const b = bases[(at * 173 + k) % bases.length]
      if ((uses.get(appOf(b)) || 0) >= 2) continue
      const rand = randomOf('small' + kind + appOf(b) + b.program.length + split)
      const first = KINDS[kind](b.program, rand)
      if (!first) continue
      let made = first, kinds = [kind], failed = proven(b.program, first.after, first)
      if (!failed && rand() < 1 / 6) {
        const other = one(names.filter(n => n !== kind), rand), second = KINDS[other](first.after, rand)
        if (second && checkPlainProgram(second.after) === '' && proven(first.after, second.after, second) === '') {
          const say = second.say
          made = {say: first.say + one([' and ', ', and ', '. Also '], rand), after: second.after}
          made.say = /\. Also $/.test(made.say) ? made.say + say[0].toLowerCase() + say.slice(1) : made.say + say[0].toLowerCase() + say.slice(1)
          kinds = [kind, other]
        }
      }
      if (failed) { const w = kind + ': ' + failed; why[w] = (why[w] || 0) + 1; continue }
      const edits = editsBetween(b.program, made.after)
      if (!edits || applyRepair(b.program, edits).source !== made.after) { note('edits do not apply'); continue }
      const meta = b.row.metadata, say = spoken(made.say, rand)
      lines.push(JSON.stringify({messages: [{role: 'system', content: EDIT_SYSTEM},
        {role: 'user', content: 'The program:\n' + b.program + '\n\nIt was made for: ' + b.made + '\n\nThe change asked for now: ' + say + b.rules}, {role: 'assistant', content: edits}],
      metadata: {family: meta.family, split, role: 'refine', source: 'small-edit', template: kinds.join('+'), task: 'program-edit', turn: 'refine', label: meta.label, run: meta.run, change: say, depth: meta.depth || 0,
        checks: ['compiled', 'smoke run', 'every screen is the one before with the change and nothing else']}}))
      uses.set(appOf(b), (uses.get(appOf(b)) || 0) + 1)
      got++
      note(split + ' ' + kind)
    }
  })
}

// ---- the same inside a section the model wrote: the answer is that section, whole ----

const IN_SECTION = ['figureLabel', 'removeFigure', 'figureStyle', 'decimals', 'unit', 'buttonLabel', 'fieldLabel', 'buttonStyle', 'sectionTitle', 'emptyText', 'limit', 'removeButton']
for (const split of ['train', 'validation', 'test']) {
  const want = split === 'train' ? perSection : Math.max(1, Math.floor(held / 2))
  const bases = [], seen = new Set()
  for (const r of rd('refine', split).map(r => [hash('small' + JSON.stringify(r.messages)), r]).sort((a, b) => a[0] < b[0] ? -1 : 1).map(x => x[1])) {
    const m = r.metadata
    if (m.task !== 'section-edit' || m.turn !== 'refine' || seen.has(m.run + m.label)) continue
    const file = path.join(root, 'capture', m.run, m.label, 'composition.json')
    const now = r.messages[1].content.match(/The section as it is now[^\n]*\n([\s\S]*?)\n\nThe program so far/)
    const section = now && now[1].slice(Math.max(0, now[1].indexOf('<classes>')))
    if (!section || !fs.existsSync(file) || !parseSection(section)) continue
    const c = compositionFromJson(fs.readFileSync(file, 'utf8')), at = c ? writtenSectionAt(c) : -1
    if (at < 0) continue
    seen.add(m.run + m.label)
    const compose = text => { const copied = c.copy(), spec = parseSection(text); spec.criteria = c.blocks[at].literal.criteria; copied.blocks[at].literal = spec; return composeFrom(copied) }
    bases.push({row: r, section, compose})
  }
  const uses = new Map()
  IN_SECTION.forEach((kind, at) => {
    let got = 0
    for (let k = 0; k < bases.length && got < want; k++) {
      const b = bases[(at * 97 + k) % bases.length]
      if ((uses.get(b) || 0) >= 2) continue
      const rand = randomOf('section' + kind + b.row.metadata.run + b.row.metadata.label + split)
      const made = KINDS[kind](b.section, rand)
      if (!made || !parseSection(made.after)) continue
      let before, after
      try { before = b.compose(b.section); after = b.compose(made.after) } catch (e) { continue }
      const failed = proven(before, after, made) || (stillWorks(after) ? '' : 'does not still work')
      if (failed) { const w = 'section ' + kind + ': ' + failed; why[w] = (why[w] || 0) + 1; continue }
      const meta = b.row.metadata, say = spoken(made.say, rand)
      // What the phone found for the change before stands for what it would find for this one (as in tools/templates.js).
      const was = meta.change.trim(), user = b.row.messages[1].content.split('- ' + was + '\n').join('- ' + say + '\n').split('For "' + was + '"').join('For "' + say + '"')
      if (!user.includes('The section must do:\n- ' + say + '\n') || user.includes(was)) { note('section: the change is named elsewhere'); continue }
      lines.push(JSON.stringify({messages: [b.row.messages[0], {role: 'user', content: user}, {role: 'assistant', content: made.after}],
        metadata: {family: meta.family, split, role: 'refine', source: 'small-edit', template: kind, task: 'section-edit', turn: 'refine', label: meta.label, run: meta.run, change: say, depth: 0,
          checks: ['compiled', 'smoke run', 'every screen is the one before with the change and nothing else']}}))
      uses.set(b, (uses.get(b) || 0) + 1)
      got++
      note(split + ' section ' + kind)
    }
  })
}
fs.writeFileSync(out, lines.join('\n') + '\n')
console.log(JSON.stringify({report, why}, null, 1))
console.log(lines.length + ' examples')
