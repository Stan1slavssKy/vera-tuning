#!/usr/bin/env node
// Examples written from templates, for what the teacher's answers hold least of: the components used in a handful of
// answers, and computations over what a program keeps. Nothing is asked of a model. Each is a request the phone sends -- a new
// section (language) or a program edit (refine) -- on a program the data has, and is checked as the app checks it; a
// computation is also run on made-up entries against the same thing written in JS.
//
//   node tools/templates.js RAW_EXPORT -o FILE [--app HARNESS] [--per 8] [--held 1]
//
// RAW_EXPORT is tools/export.js's output without --app; FILE holds rows for export.js --extra. --per: examples of a template
// and kind in train (--held in validation and test). The same input gives the same file.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const out = option('-o', '')
const per = Number(option('--per', '8'))
const held = Number(option('--held', '1'))
const harness = path.resolve(option('--app', path.join(root, '..', 'vera-probe-rag', 'tools', 'vera-harness')))
const data = args[0]
if (!out || !data) { console.error('usage: templates.js RAW_EXPORT -o FILE'); process.exit(2) }
const {loadVera} = require(path.join(harness, 'source-loader'))
console.info = () => {}
const {collapseState, fillState, stateFields} = loadVera('LocalPassthrough')
const {compileVeraSource} = loadVera('VeraCompiler')
const {checkPlainProgram} = loadVera('agent/AgentSurfaceEdit')
const {stillWorks, parseSection} = loadVera('agent/AgentCustom')
const I = loadVera('VeraInterpreter')
const U = loadVera('VeraUi')
const {editsBetween} = require('./render-local').load(harness)

const hash = text => crypto.createHash('sha256').update(text).digest('hex')
function randomOf(text) {
  let seed = parseInt(hash(text).slice(0, 8), 16)
  return () => { seed = (seed + 0x6D2B79F5) >>> 0; let t = seed; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
}
const one = (list, rand) => list[Math.floor(rand() * list.length)]
const words = name => name.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/_/g, ' ').toLowerCase()
const upper = text => text.charAt(0).toUpperCase() + text.slice(1)
const camel = text => text.toLowerCase().replace(/[^a-z0-9]+(.)/g, (_m, c) => c.toUpperCase()).replace(/[^a-z0-9]/gi, '')

// ---- computations over the entries: VERA and the same thing in JS ----
// F is the number field, T the text field; body is the function's, `state.entries` what it reads.

const N = (name, title, body, js, say, extra = {}) => Object.assign({name, kind: 'number', title, body, js, say}, extra)
const S = (name, title, body, js, say, extra = {}) => Object.assign({name, kind: 'text', title, body, js, say}, extra)
const nums = xs => xs.map(x => x.n)
const COMPUTE = [
  N('average', 'Average {f}', `  let total: number = 0;
  for (let e: LogEntry of state.entries) { total = total + e.F; }
  if (state.entries.length() === 0) { return 0; }
  return total / state.entries.length();`, xs => xs.length ? nums(xs).reduce((a, b) => a + b, 0) / xs.length : 0,
  ['Show the average {f}', 'What is my average {f}? Put it on the screen', 'Display the mean {f} of everything logged'], {need: 'the average of every logged {f}, 0 while there are none', decimals: 1}),
  N('highest', 'Highest {f}', `  if (state.entries.length() === 0) { return 0; }
  let best: number = state.entries[0].F;
  for (let e: LogEntry of state.entries) { best = math.max(best, e.F); }
  return best;`, xs => xs.length ? Math.max(...nums(xs)) : 0,
  ['Show the highest {f} so far', 'Put my biggest {f} at the bottom', 'Keep a record of the largest {f}'], {need: 'the largest {f} logged, 0 while there are none'}),
  N('lowest', 'Lowest {f}', `  if (state.entries.length() === 0) { return 0; }
  let least: number = state.entries[0].F;
  for (let e: LogEntry of state.entries) {
    if (e.F < least) { least = e.F; }
  }
  return least;`, xs => xs.length ? Math.min(...nums(xs)) : 0,
  ['Show the smallest {f}', 'Tell me the lowest {f} I logged', 'Include the minimum {f}'], {need: 'the smallest {f} logged, 0 while there are none'}),
  N('range', '{F} range', `  if (state.entries.length() === 0) { return 0; }
  let low: number = state.entries[0].F;
  let high: number = low;
  for (let e: LogEntry of state.entries) {
    low = math.min(low, e.F);
    high = math.max(high, e.F);
  }
  return high - low;`, xs => xs.length ? Math.max(...nums(xs)) - Math.min(...nums(xs)) : 0,
  ['Show the gap between the biggest and smallest {f}', 'Show how much {f} varies, highest minus lowest'], {need: 'the highest {f} less the lowest'}),
  N('median', 'Median {f}', `  let sorted: number[] = [];
  for (let e: LogEntry of state.entries) {
    let at: number = sorted.length();
    sorted.push(e.F);
    while (at > 0 && sorted[at - 1] > e.F) {
      sorted[at] = sorted[at - 1];
      at = at - 1;
    }
    sorted[at] = e.F;
  }
  let n: number = sorted.length();
  if (n === 0) { return 0; }
  let middle: number = math.floor(n / 2);
  if (n % 2 === 1) { return sorted[middle]; }
  return (sorted[middle - 1] + sorted[middle]) / 2;`, xs => { const s = nums(xs).sort((a, b) => a - b), n = s.length, m = Math.floor(n / 2); return n ? n % 2 ? s[m] : (s[m - 1] + s[m]) / 2 : 0 },
  ['Show the median {f}', 'Show the middle {f}, not the average', 'Use the median for {f} too'], {need: 'the middle value of the logged {f}, of two middle ones their average', decimals: 1}),
  N('spread', '{F} deviation', `  let n: number = state.entries.length();
  if (n === 0) { return 0; }
  let total: number = 0;
  for (let e: LogEntry of state.entries) { total = total + e.F; }
  let mean: number = total / n;
  let squares: number = 0;
  for (let e: LogEntry of state.entries) { squares = squares + math.pow(e.F - mean, 2); }
  return math.sqrt(squares / n);`, xs => { const v = nums(xs), m = v.reduce((a, b) => a + b, 0) / v.length; return v.length ? Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length) : 0 },
  ['Show the standard deviation of {f}', 'Show how spread out the {f} is'], {need: 'the standard deviation of the logged {f}', decimals: 2}),
  N('lastThree', 'Last 3 {f}', `  let total: number = 0;
  let i: number = math.max(0, state.entries.length() - 3);
  while (i < state.entries.length()) {
    total = total + state.entries[i].F;
    i = i + 1;
  }
  return total;`, xs => nums(xs).slice(-3).reduce((a, b) => a + b, 0),
  ['Show the total {f} of the last three entries', 'Sum only my latest 3 {f}'], {need: 'the {f} of the last three entries added together'}),
  N('above', '{F} over {k}', `  let count: number = 0;
  for (let e: LogEntry of state.entries) {
    if (e.F > K) { count = count + 1; }
  }
  return count;`, (xs, k) => nums(xs).filter(x => x > k).length,
  ['Count how many entries have more than {k} {f}', 'Show how often {f} went over {k}'], {need: 'how many entries have a {f} over {k}', ks: [5, 10, 20, 30, 50, 100]}),
  N('shareAbove', '{F} over {k}', `  let count: number = 0;
  for (let e: LogEntry of state.entries) {
    if (e.F > K) { count = count + 1; }
  }
  if (state.entries.length() === 0) { return 0; }
  return math.round(count * 100 / state.entries.length());`, (xs, k) => xs.length ? Math.round(nums(xs).filter(x => x > k).length * 100 / xs.length) : 0,
  ['Show what percent of entries are over {k} {f}', 'What share of my entries has more than {k} {f}? Show it as a percentage'], {need: 'the percent of entries with a {f} over {k}, rounded', suffix: '%', ks: [5, 10, 25, 50]}),
  N('change', '{F} change', `  let n: number = state.entries.length();
  if (n < 2) { return 0; }
  return math.abs(state.entries[n - 1].F - state.entries[0].F);`, xs => xs.length < 2 ? 0 : Math.abs(xs[xs.length - 1].n - xs[0].n),
  ['Show how far the latest {f} is from the first one', 'Show the difference between my first and last {f}'], {need: 'how far the last {f} is from the first, never below 0'}),
  N('rise', 'Longest rise', `  let best: number = 0;
  let run: number = 0;
  let i: number = 0;
  while (i < state.entries.length()) {
    if (i > 0 && state.entries[i].F > state.entries[i - 1].F) { run = run + 1; } else { run = 1; }
    best = math.max(best, run);
    i = i + 1;
  }
  return best;`, xs => { let b = 0, r = 0; nums(xs).forEach((x, i, a) => { r = i && x > a[i - 1] ? r + 1 : 1; b = Math.max(b, r) }); return b },
  ['Show the longest run of entries where {f} kept going up', 'Show my longest streak of rising {f}'], {need: 'the most entries in a row whose {f} each rose on the one before'}),
  N('records', '{F} records', `  let count: number = 0;
  let best: number = 0;
  let first: boolean = true;
  for (let e: LogEntry of state.entries) {
    if (first || e.F > best) {
      best = e.F;
      count = count + 1;
    }
    first = false;
  }
  return count;`, xs => { let b = 0, c = 0; nums(xs).forEach((x, i) => { if (!i || x > b) { b = x; c++ } }); return c },
  ['Count how many times I set a new {f} record', 'Show the number of personal bests in {f}'], {need: 'how many entries beat every {f} before them, the first included'}),
  N('second', 'Second highest {f}', `  let best: number = 0;
  let next: number = 0;
  for (let e: LogEntry of state.entries) {
    if (e.F > best) {
      next = best;
      best = e.F;
    } else if (e.F > next) {
      next = e.F;
    }
  }
  return next;`, xs => { let b = 0, n = 0; nums(xs).forEach(x => { if (x > b) { n = b; b = x } else if (x > n) n = x }); return n },
  ['Show the second highest {f}', 'Show my runner-up {f}, the one just below the top'], {need: 'the second largest {f}, 0 with fewer than two above 0'}),
  N('withoutTop', 'Without the top', `  let total: number = 0;
  let best: number = 0;
  for (let e: LogEntry of state.entries) {
    total = total + e.F;
    if (e.F > best) { best = e.F; }
  }
  return total - best;`, xs => { const v = nums(xs); return v.reduce((a, b) => a + b, 0) - Math.max(0, ...v) },
  ['Show the total {f} without the biggest one', 'Leave the highest {f} out of a second total'], {need: 'every {f} added together but the largest'}),
  N('projected', 'In {k} periods', `  let total: number = 0;
  for (let e: LogEntry of state.entries) { total = total + e.F; }
  return total * math.pow(1.05, K);`, (xs, k) => nums(xs).reduce((a, b) => a + b, 0) * 1.05 ** k,
  ['Show what the total {f} becomes after growing 5 percent {k} times', 'Project the total {f}: 5% growth, {k} times over'], {need: 'the total {f} grown by 5 percent {k} times, compounded', decimals: 2, ks: [2, 3, 5, 10]}),
  N('rounded', 'Rounded up', `  let total: number = 0;
  for (let e: LogEntry of state.entries) { total = total + math.ceil(e.F / 5) * 5; }
  return total;`, xs => nums(xs).reduce((a, x) => a + Math.ceil(x / 5) * 5, 0),
  ['Show the total with every {f} rounded up to the next 5', 'Round each {f} up to a multiple of five and total them'], {need: 'the total with each {f} rounded up to a multiple of 5'}),
  N('morning', 'Before noon', `  let count: number = 0;
  for (let e: LogEntry of state.entries) {
    if (e.minute < 12 * 60) { count = count + 1; }
  }
  return count;`, xs => xs.filter(x => x.m < 720).length,
  ['Show how many entries I added before noon', 'Count the morning entries'], {need: 'how many entries were added before noon', minute: true}),
  N('distinct', 'Different {t}', `  let seen: string[] = [];
  for (let e: LogEntry of state.entries) {
    let known: boolean = false;
    for (let s: string of seen) {
      if (s === strings.toLowerCase(e.T)) { known = true; }
    }
    if (!known) { seen.push(strings.toLowerCase(e.T)); }
  }
  return seen.length();`, xs => new Set(xs.map(x => x.t.toLowerCase())).size,
  ['Show how many different {t} there are, ignoring upper and lower case', 'Count distinct {t}'], {need: 'how many different {t} were logged, ignoring case', text: true}),
  N('starts', 'Starting with {c}', `  let count: number = 0;
  for (let e: LogEntry of state.entries) {
    if (strings.startsWith(strings.toUpperCase(strings.trim(e.T)), "C")) { count = count + 1; }
  }
  return count;`, (xs, _k, c) => xs.filter(x => x.t.trim().toUpperCase().startsWith(c)).length,
  ['Count the entries whose {t} starts with {c}', 'Show how many {t} begin with the letter {c}'], {need: 'how many entries have a {t} starting with {c}, either case', text: true, letters: ['A', 'B', 'M', 'S', 'T']}),
  N('words', 'Words in {t}', `  let count: number = 0;
  for (let e: LogEntry of state.entries) {
    for (let w: string of strings.split(strings.trim(e.T), " ")) {
      if (strings.length(w) > 0) { count = count + 1; }
    }
  }
  return count;`, xs => xs.reduce((a, x) => a + x.t.trim().split(' ').filter(Boolean).length, 0),
  ['Show the number of words in all {t}', 'Count words across every {t}'], {need: 'how many words all the {t} have together', text: true}),
  S('longest', 'Longest {t}', `  let best: string = "";
  for (let e: LogEntry of state.entries) {
    if (strings.length(e.T) > strings.length(best)) { best = e.T; }
  }
  if (best === "") { return "None yet"; }
  return best;`, xs => xs.reduce((b, x) => [...x.t].length > [...b].length ? x.t : b, '') || 'None yet',
  ['Show the longest {t}', 'Show which {t} has the most letters'], {need: 'the {t} with the most letters, "None yet" while there are none', text: true}),
  S('common', 'Most common {t}', `  let best: string = "None yet";
  let bestCount: number = 0;
  for (let e: LogEntry of state.entries) {
    let count: number = 0;
    for (let other: LogEntry of state.entries) {
      if (other.T === e.T) { count = count + 1; }
    }
    if (count > bestCount) {
      bestCount = count;
      best = e.T;
    }
  }
  return best;`, xs => { let b = 'None yet', n = 0; for (const x of xs) { const c = xs.filter(y => y.t === x.t).length; if (c > n) { n = c; b = x.t } } return b },
  ['Show the most common {t}', 'Which {t} comes up most often? Show it'], {need: 'the {t} logged most often, the earliest of equals', text: true}),
  S('first', 'First by name', `  if (state.entries.length() === 0) { return "None yet"; }
  let best: string = state.entries[0].T;
  for (let e: LogEntry of state.entries) {
    if (strings.toLowerCase(e.T) < strings.toLowerCase(best)) { best = e.T; }
  }
  return best;`, xs => xs.length ? xs.reduce((b, x) => x.t.toLowerCase() < b.toLowerCase() ? x.t : b, xs[0].t) : 'None yet',
  ['Show which {t} comes first alphabetically', 'Show the {t} that is first in the alphabet'], {need: 'the {t} first in the alphabet, ignoring case', text: true}),
  S('joined', 'All {t}', `  let line: string = "";
  for (let e: LogEntry of state.entries) {
    if (line !== "") { line = line + ", "; }
    line = line + strings.replace(e.T, ",", " ");
  }
  if (line === "") { return "Nothing yet"; }
  return line;`, xs => xs.map(x => x.t.split(',').join(' ')).join(', ') || 'Nothing yet',
  ['Show all {t} on one line separated by commas', 'List every {t} in one sentence'], {need: 'every {t} on one line, separated by commas', text: true}),
  S('initials', 'Initials', `  let line: string = "";
  for (let e: LogEntry of state.entries) {
    let name: string = strings.trim(e.T);
    if (strings.length(name) > 0) { line = line + strings.toUpperCase(strings.substring(name, 0, 1)); }
  }
  if (line === "") { return "-"; }
  return line;`, xs => xs.map(x => x.t.trim().slice(0, 1).toUpperCase()).join('') || '-',
  ['Show the first letter of each {t}, as capitals', 'Show the initials of all {t}'], {need: 'the first letter of each {t} in capitals, one after another', text: true}),
  S('latestTime', 'Latest time', `  let latest: number = -1;
  for (let e: LogEntry of state.entries) { latest = math.max(latest, e.minute); }
  if (latest < 0) { return "--:--"; }
  return ui.clockToString(latest);`, xs => { const m = Math.max(-1, ...xs.map(x => x.m)); return m < 0 ? '--:--' : String(Math.floor(m / 60)).padStart(2, '0') + ':' + String(m % 60).padStart(2, '0') },
  ['Show the latest time of day I added something', 'Show the clock time of my latest-in-the-day entry'], {need: 'the latest time of day an entry was added, as HH:MM', minute: true}),
]

// ---- components: fields, handlers and view, each with its own names ----
// `c` is the prefix every new name takes: 'c_' in a section, '' in a program edit.

const C = (name, say, need, make) => ({name, component: true, say, need, make})
const COMPONENTS = [
  C('divider', ['Put a thin line before the settings', 'Separate the last part of the screen with a line', 'Add a divider at the bottom'], null,
    () => ({fields: [], functions: '', view: `sections.push(ui.Divider("default"));`, bare: true})),
  C('spacer', ['Leave more room at the bottom of the screen', 'Add a large gap after the last card'], null,
    () => ({fields: [], functions: '', view: `sections.push(ui.Spacer("large"));`, bare: true})),
  C('icon', ['Put a {i} icon at the bottom of the screen', 'Show a small {i} icon under everything'], null,
    (p, r) => { const i = one(['star', 'heart', 'check', 'clock', 'chart'], r); return {vars: {i}, fields: [], functions: '', view: `sections.push(ui.Section("supporting", "", "", [ui.Icon("${one(['accent', 'muted', 'success'], r)}", "${i}")]));`, bare: true} }),
  C('checkbox', ['Add a checkbox "{l}"', 'Let me tick "{l}" and say so under it', 'Put a tick box for {l} at the bottom'], 'a tick box "{l}" that says under it when it is ticked', (p, r, c) => {
    const l = one(['Done for today', 'Checked twice', 'Reminder sent', 'Reviewed', 'Shared with family'], r), n = c + camel(l)
    return {vars: {l}, fields: [{name: n, type: 'boolean', init: 'false'}], functions: `function ${c}set${upper(camel(l))}(state: AppState, value: boolean): AppState {\n  return {${n}: value__PASSTHROUGH__};\n}`,
      view: `sections.push(ui.Section("content", "", "", [\n  ui.Checkbox("default", "${l}", state.${n}, "${c}set${upper(camel(l))}"),\n  ui.When(state.${n}, ui.Text("success", "${l}"))\n]));`}
  }),
  C('toggleNote', ['Let me switch a note on and off', 'Add a switch that shows a "{l}" note'], 'a switch that shows the note "{l}" when it is on', (p, r, c) => {
    const l = one(['Take a break', 'Busy day', 'Holiday', 'Travelling'], r), n = c + 'noteOn'
    return {vars: {l}, fields: [{name: n, type: 'boolean', init: 'false'}], functions: `function ${c}setNote(state: AppState, value: boolean): AppState {\n  return {${n}: value__PASSTHROUGH__};\n}`,
      view: `sections.push(ui.Section("content", "", "", [\n  ui.Toggle("default", "Show the note", state.${n}, "${c}setNote"),\n  ui.When(state.${n}, ui.InsetBanner("accent", "${l}", "", "", "", "star"))\n]));`}
  }),
  C('ring', ['Show a ring for how many entries I have out of {k}', 'Turn the entry count into a progress ring with a goal of {k}'], 'a ring of how many entries there are out of {k}', (p, r) => {
    const k = one([5, 10, 12, 20, 30], r)
    return {vars: {k}, entries: true, fields: [], functions: '', view: `sections.push(ui.Section("summary", "", "", [ui.ProgressRing("accent", "Entries", math.min(state.entries.length(), ${k}), ${k}, ui.numberToString(state.entries.length()) + " of ${k}")]));`}
  }),
  C('tiles', ['Show the totals as tiles, the {f} one across the whole row', 'Make a small dashboard of tiles with the {f} total and the entry count'], 'the {f} total, the number of entries and the latest {f}, as tiles', (p, r, c) => ({
    entries: true, number: true, fields: [], functions: `function ${c}tileTotal(state: AppState): number {\n  let total: number = 0;\n  for (let e: LogEntry of state.entries) { total = total + e.${p.f}; }\n  return total;\n}\n\nfunction ${c}tileLast(state: AppState): string {\n  let n: number = state.entries.length();\n  if (n === 0) { return "-"; }\n  return ui.formatNumber(state.entries[n - 1].${p.f}, 0);\n}`,
    view: `sections.push(ui.Section("summary", "", "", [ui.TileGrid("default", [\n  ui.Tile("accent", 2, "Total ${p.fl}", ui.formatNumber(${c}tileTotal(state), 0), "", "chart"),\n  ui.Tile("default", 1, "Entries", ui.numberToString(state.entries.length()), "", "list"),\n  ui.Tile("default", 1, "Latest ${p.fl}", ${c}tileLast(state), "", "clock")\n])]));`})),
  C('timeline', ['Show the entries as a timeline', 'Lay out what I logged in order on a timeline with the times on the right'], null, (p, r, c) => ({
    entries: true, text: true, fields: [], functions: '', list: true,
    view: `let ${c}moments: ui.View[] = [];\nfor (let e: LogEntry of state.entries) {\n  ${c}moments.push(ui.TimelineItem("default", e.${p.t}, "", ui.clockToString(e.minute), "", 0, false, "${one(['clock', 'check', 'pin'], r)}"));\n}\nsections.push(ui.Section("content", "", "", [\n  ui.When(state.entries.length() > 0, ui.Timeline("default", "In order", ${c}moments)),\n  ui.When(state.entries.length() === 0, ui.Text("muted", "The timeline starts with your first entry."))\n]));`})),
  C('lastClock', ['Show the time the last entry was added', 'Put the clock time of my latest entry on the screen'], 'the time of day the latest entry was added', (p, r, c) => ({
    entries: true, fields: [], functions: `function ${c}lastMinute(state: AppState): number {\n  let n: number = state.entries.length();\n  if (n === 0) { return 0; }\n  return state.entries[n - 1].minute;\n}`,
    view: `sections.push(ui.Section("supporting", "", "", [\n  ui.When(state.entries.length() > 0, ui.ClockText("body", ${c}lastMinute(state), "Last added at ", "")),\n  ui.When(state.entries.length() === 0, ui.Text("muted", "Nothing added yet"))\n]));`})),
  C('stopwatch', ['Add a stopwatch I can start and stop', 'Put a running timer with Start and Stop at the bottom'], 'a stopwatch that runs from Start until Stop', (p, r, c) => ({
    fields: [{name: c + 'startedAt', type: 'number', init: '0'}], functions: `function ${c}startWatch(state: AppState, ignored: number): AppState {\n  return {${c}startedAt: time.nowMillis()__PASSTHROUGH__};\n}\n\nfunction ${c}stopWatch(state: AppState, ignored: number): AppState {\n  return {${c}startedAt: 0__PASSTHROUGH__};\n}`,
    view: `sections.push(ui.Section("content", "Stopwatch", "", [\n  ui.When(state.${c}startedAt > 0, ui.Timer("metric", state.${c}startedAt, false)),\n  ui.When(state.${c}startedAt === 0, ui.Text("muted", "Not running")),\n  ui.ActionBar("end", [\n    ui.Button("primary", "Start", "${c}startWatch", 0, state.${c}startedAt === 0),\n    ui.Button("secondary", "Stop", "${c}stopWatch", 0, state.${c}startedAt > 0)\n  ])\n]));`, clock: true})),
  C('countdown', ['Add a {k} minute countdown', 'Let me start a timer that counts down from {k} minutes'], 'a countdown of {k} minutes started by a button', (p, r, c) => {
    const k = one([1, 3, 5, 10, 15, 25], r)
    return {vars: {k}, fields: [{name: c + 'endsAt', type: 'number', init: '0'}], functions: `function ${c}startCountdown(state: AppState, minutes: number): AppState {\n  return {${c}endsAt: time.nowMillis() + minutes * 60000__PASSTHROUGH__};\n}\n\nfunction ${c}clearCountdown(state: AppState, ignored: number): AppState {\n  return {${c}endsAt: 0__PASSTHROUGH__};\n}`,
      view: `sections.push(ui.Section("content", "Countdown", "", [\n  ui.When(state.${c}endsAt > 0, ui.Timer("metric", state.${c}endsAt, true)),\n  ui.ActionBar("end", [\n    ui.Button("primary", "Start ${k} min", "${c}startCountdown", ${k}, state.${c}endsAt === 0),\n    ui.Button("secondary", "Clear", "${c}clearCountdown", 0, state.${c}endsAt > 0)\n  ])\n]));`, clock: true}
  }),
  C('spinner', ['Show a spinner while I mark it as in progress', 'Add an "in progress" button that shows something spinning'], 'a button that marks it as in progress, with a spinner while it is', (p, r, c) => ({
    fields: [{name: c + 'working', type: 'boolean', init: 'false'}], functions: `function ${c}toggleWorking(state: AppState, ignored: number): AppState {\n  return {${c}working: !state.${c}working__PASSTHROUGH__};\n}`,
    view: `let ${c}workWord: string = "Mark in progress";\nif (state.${c}working) { ${c}workWord = "Mark finished"; }\nsections.push(ui.Section("content", "", "", [\n  ui.When(state.${c}working, ui.Spinner("accent", "In progress")),\n  ui.ActionBar("end", [ui.Button("secondary", ${c}workWord, "${c}toggleWorking", 0, true)])\n]));`})),
  C('skeleton', ['Show a grey placeholder box until there is an entry', 'Put a placeholder where the summary will be while nothing is logged'], 'a placeholder box until there is an entry, then how many there are', () => ({
    entries: true, fields: [], functions: '', view: `sections.push(ui.Section("summary", "", "", [\n  ui.When(state.entries.length() === 0, ui.Skeleton("default", 280, 48, true)),\n  ui.When(state.entries.length() > 0, ui.NumberStat("default", "Entries so far", state.entries.length(), "", "", 1, "", "list"))\n]));`})),
  C('columns', ['Put the entry count and a tip side by side when there is room', 'Use two columns for the count and a short tip'], 'the number of entries and a short tip, in two columns when there is room', (p, r) => ({
    entries: true, fields: [], functions: '', view: `sections.push(ui.AdaptiveColumns("default", 240, [\n  ui.Section("summary", "", "", [ui.NumberStat("accent", "Entries", state.entries.length(), "", "", 1, "", "list")]),\n  ui.Section("supporting", "", "", [ui.Text("body", "${one(['Add one a day to see a pattern.', 'Small steps add up.', 'Check back at the end of the week.'], r)}")])\n]));`})),
  C('tabs', ['Put a summary and the latest entry in two tabs', 'Add tabs: one with the count, one with the last thing I logged'], 'two tabs, the number of entries and the latest one', (p, r, c) => ({
    entries: true, text: true, fields: [{name: c + 'pane', type: 'number', init: '0'}], functions: `function ${c}setPane(state: AppState, index: number): AppState {\n  return {${c}pane: index__PASSTHROUGH__};\n}\n\nfunction ${c}latestName(state: AppState): string {\n  let n: number = state.entries.length();\n  if (n === 0) { return "Nothing yet"; }\n  return state.entries[n - 1].${p.t};\n}`,
    view: `sections.push(ui.Section("content", "", "", [\n  ui.Tabs("default", ["Summary", "Latest"], state.${c}pane, "${c}setPane", [\n    ui.NumberStat("default", "Entries", state.entries.length(), "", "", 1, "", "list"),\n    ui.Text("heading", ${c}latestName(state))\n  ])\n]));`})),
  C('flip', ['Add a card that flips over when I tap a button', 'Make a tip card that turns to show its back'], 'a card that turns over at a tap', (p, r, c) => {
    const [a, b] = one([['Tip of the day', 'Write it down straight away'], ['Why log?', 'You notice patterns sooner'], ['Goal', 'A little every day']], r)
    return {fields: [{name: c + 'flipped', type: 'boolean', init: 'false'}], functions: `function ${c}flipCard(state: AppState, ignored: number): AppState {\n  return {${c}flipped: !state.${c}flipped__PASSTHROUGH__};\n}`,
      view: `let ${c}face: string = "${a}";\nlet ${c}turn: number = 0;\nif (state.${c}flipped) {\n  ${c}face = "${b}";\n  ${c}turn = 360;\n}\nsections.push(ui.Section("content", "", "", [\n  ui.Transform("default", [0, ${c}turn], 500, 160, [ui.Card("accent", [ui.Text("heading", ${c}face)])]),\n  ui.ActionBar("center", [ui.Button("secondary", "Flip", "${c}flipCard", 0, true)])\n]));`}
  }),
  C('camera', ['Let me take a photo here', 'Add a camera so I can take a picture and keep it', 'Put a camera preview at the bottom that says when a photo was taken'], 'a camera that takes a photo and says it was taken', (p, r, c) => ({
    fields: [{name: c + 'photo', type: 'string', init: '""'}], functions: `function ${c}onPhoto(state: AppState, value: string): AppState {\n  return {${c}photo: value__PASSTHROUGH__};\n}\n\nfunction ${c}retake(state: AppState, ignored: number): AppState {\n  return {${c}photo: ""__PASSTHROUGH__};\n}`, sectionOnly: true,
    view: `let ${c}body: ui.View[] = [];\nif (state.${c}photo === "") {\n  ${c}body.push(ui.Camera("default", "${c}onPhoto"));\n} else {\n  ${c}body.push(ui.Image("default", state.${c}photo, "The photo you took"));\n  ${c}body.push(ui.ActionBar("end", [ui.Button("secondary", "Retake", "${c}retake", 0, true)]));\n}\nsections.push(ui.Section("content", "Photo", "", ${c}body));`})),
  C('weekday', ['Show what day of the week it is', 'Put the name of today\'s weekday on the screen'], 'the name of today\'s weekday, read when the app starts', (p, r, c) => ({
    fields: [{name: c + 'weekday', type: 'number', init: 'time.weekday()'}], functions: `function ${c}dayName(day: number): string {\n  let names: string[] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];\n  if (day < 0 || day > 6) { return ""; }\n  return names[day];\n}`,
    view: `sections.push(ui.Section("supporting", "", "", [ui.Stat("default", "Today", ${c}dayName(state.${c}weekday), "", "calendar")]));`, icon: 'calendar'})),
  C('dayOfMonth', ['Show the day of the month', 'Show today\'s date as a number, with the month and year'], 'today\'s day, month and year, read when the app starts', (p, r, c) => ({
    fields: [{name: c + 'day', type: 'number', init: 'time.dayOfMonth()'}, {name: c + 'month', type: 'number', init: 'time.monthOfYear()'}, {name: c + 'year', type: 'number', init: 'time.year()'}], functions: '',
    view: `sections.push(ui.Section("supporting", "", "", [ui.Text("muted", ui.numberToString(state.${c}day) + "/" + ui.numberToString(state.${c}month) + "/" + ui.numberToString(state.${c}year))]));`})),
  C('untilTime', ['Show how many minutes are left until {h}:00 today', 'Count the minutes to {h} o\'clock when I tap a button'], 'the minutes left until {h}:00 today, worked out at a tap', (p, r, c) => {
    const h = one([12, 17, 18, 20, 22], r)
    return {vars: {h}, fields: [{name: c + 'minutesLeft', type: 'number', init: '-1'}], functions: `function ${c}checkTime(state: AppState, ignored: number): AppState {\n  let end: number = time.atLocalTime(time.daysSinceEpoch(), ${h} * 60);\n  return {${c}minutesLeft: math.max(0, math.ceil((end - time.nowMillis()) / 60000))__PASSTHROUGH__};\n}`,
      view: `sections.push(ui.Section("content", "", "", [\n  ui.When(state.${c}minutesLeft >= 0, ui.NumberStat("accent", "Minutes until ${h}:00", state.${c}minutesLeft, "", " min", 1, "", "clock")),\n  ui.ActionBar("end", [ui.Button("secondary", "Check the time", "${c}checkTime", 0, true)])\n]));`}
  }),
  C('dice', ['Add a button that rolls a {k}-sided die', 'Let me roll a die with {k} sides at the bottom'], 'a button that rolls a die with {k} sides and shows the result', (p, r, c) => {
    const k = one([4, 6, 8, 12, 20], r)
    return {vars: {k}, fields: [{name: c + 'seed', type: 'number', init: 'time.nowMillis()'}, {name: c + 'roll', type: 'number', init: '0'}], functions: `function ${c}rollDie(state: AppState, ignored: number): AppState {\n  let seed: number = math.randomStep(state.${c}seed);\n  return {${c}seed: seed, ${c}roll: math.randomBelow(seed, ${k}) + 1__PASSTHROUGH__};\n}`,
      view: `sections.push(ui.Section("content", "", "", [\n  ui.When(state.${c}roll > 0, ui.NumberStat("accent", "You rolled", state.${c}roll, "", "", 1, "out of ${k}", "star")),\n  ui.ActionBar("end", [ui.Button("primary", "Roll", "${c}rollDie", 0, true)])\n]));`}
  }),
  C('coin', ['Add a coin flip', 'Let me toss a coin and see heads or tails'], 'a coin to toss that shows heads or tails', (p, r, c) => ({
    fields: [{name: c + 'seed', type: 'number', init: 'time.nowMillis()'}, {name: c + 'side', type: 'string', init: '""'}], functions: `function ${c}toss(state: AppState, ignored: number): AppState {\n  let seed: number = math.randomStep(state.${c}seed);\n  let side: string = "Heads";\n  if (math.randomBelow(seed, 2) === 1) { side = "Tails"; }\n  return {${c}seed: seed, ${c}side: side__PASSTHROUGH__};\n}`,
    view: `sections.push(ui.Section("content", "", "", [\n  ui.When(state.${c}side !== "", ui.Text("title", state.${c}side)),\n  ui.ActionBar("end", [ui.Button("primary", "Toss a coin", "${c}toss", 0, true)])\n]));`})),
  C('pick', ['Pick one of my entries at random', 'Add a "surprise me" button that chooses an entry'], 'a button that picks one of the entries at random', (p, r, c) => ({
    entries: true, text: true, fields: [{name: c + 'seed', type: 'number', init: 'time.nowMillis()'}, {name: c + 'picked', type: 'string', init: '""'}], functions: `function ${c}pickOne(state: AppState, ignored: number): AppState {\n  let n: number = state.entries.length();\n  if (n === 0) { return state; }\n  let seed: number = math.randomStep(state.${c}seed);\n  return {${c}seed: seed, ${c}picked: state.entries[math.randomBelow(seed, n)].${p.t}__PASSTHROUGH__};\n}`,
    view: `sections.push(ui.Section("content", "", "", [\n  ui.When(state.${c}picked !== "", ui.Text("heading", state.${c}picked)),\n  ui.ActionBar("end", [ui.Button("primary", "Surprise me", "${c}pickOne", 0, state.entries.length() > 0)])\n]));`})),
]

// ---- a program, and what it offers ----

function read(program) {
  const p = {program, names: new Set([...program.matchAll(/\b(?:function|class|let) (\w+)/g)].map(m => m[1]).concat(stateFields(program)))}
  const cls = program.match(/class LogEntry \{\n([\s\S]*?)^\}/m)
  if (cls && /\bentries: LogEntry\[\];/.test(program)) {
    p.entries = true
    const label = f => { const m = program.match(new RegExp('ui\\.TextField\\("default", "([^"]+)", state\\.draft_' + f + '\\b')); return m ? m[1] : upper(words(f)) }
    for (const m of cls[1].matchAll(/(\w+): (number|string);/g)) {
      if (m[2] === 'number' && !p.f && !/minute|date|day|time|hour/i.test(m[1])) { p.f = m[1]; p.fl = label(m[1]).replace(/\s*\(.*\)$/, '').toLowerCase() }
      if (m[2] === 'string' && !p.t) { p.t = m[1]; p.tl = label(m[1]).replace(/\s*\(.*\)$/, '').toLowerCase() }
    }
    p.minute = /\bminute: number;/.test(cls[1])
  }
  return p
}

const fillText = (text, v) => text.replace(/\{(\w+)\}/g, (m, k) => k in v ? String(v[k]) : m)

/** A template on a program: the section's parts, what it is called and asked by; null when the program has not what it needs. */
function make(t, p, rand, c) {
  const v = {f: p.fl, F: p.fl ? upper(p.fl) : '', t: p.tl, T: p.tl ? upper(p.tl) : ''}
  if (t.component) {
    const m = t.make(p, rand, c)
    if ((m.entries && !p.entries) || (m.number && !p.f) || (m.text && !p.t) || (m.entries && !p.minute)) return null
    Object.assign(v, m.vars || {})
    return Object.assign({say: fillText(one(t.say, rand), v), need: t.need ? fillText(t.need, v) : null}, m)
  }
  if (!p.entries || (t.text ? !p.t : t.minute ? !p.minute : !p.f)) return null
  if (t.ks) v.k = one(t.ks, rand)
  if (t.letters) v.c = one(t.letters, rand)
  const title = upper(fillText(t.title, v)).slice(0, 34)
  const fn = c + camel(t.name + ' ' + (t.text ? p.t : p.f || ''))
  const body = t.body.replace(/\be\.F\b/g, 'e.' + p.f).replace(/\.F\b/g, '.' + p.f).replace(/\.T\b/g, '.' + p.t).replace(/\bK\b/g, String(v.k)).replace(/"C"/g, '"' + v.c + '"')
  const shown = t.kind === 'number' ?
    `ui.MetricGroup("default", 1, [ui.NumberStat("${one(['default', 'accent'], rand)}", "${title}", ${fn}(state), "", "${t.suffix || ''}", 1, "", "${one(['chart', 'star', 'list'], rand)}"${t.decimals ? ', ' + t.decimals : ''})])` :
    `ui.Stat("default", "${title}", ${fn}(state), "", "${one(['star', 'list', 'check'], rand)}")`
  return {say: fillText(one(t.say, rand), v), need: 'the figure "' + title + '": ' + fillText(t.need, v), fields: [],
    functions: `function ${fn}(state: AppState): ${t.kind === 'number' ? 'number' : 'string'} {\n${body}\n}`,
    view: `sections.push(ui.Section("summary", "", "", [${shown}]));`}
}

const indent = (text, by) => text.split('\n').map(l => l ? by + l : l).join('\n')

/** `program` with the parts put in: the class, init, the functions before view, the view before its return. */
function withParts(program, m) {
  let p = collapseState(program).split(/(?=^function )/m).map(f => /^function init\(/.test(f) || !/\): AppState \{/.test(f) || !m.fields.length ? f :
    f.replace(/return \{([^{}\n]*)\};/g, (x, inner) => inner.includes('__PASSTHROUGH__') ? x : 'return {' + inner + '__PASSTHROUGH__};')).join('')
  if (m.fields.length) {
    const cls = p.match(/class AppState \{\n[\s\S]*?^\}/m), init = p.match(/^function init\(\): AppState \{[\s\S]*?^\}/m)
    if (!cls || !init) return null
    const at = init[0].lastIndexOf('};')
    if (at < 0) return null
    const initNew = (init[0].slice(0, at) + m.fields.map(f => ', ' + f.name + ': ' + f.init).join('') + init[0].slice(at)).replace(/return \{\s*,\s*/, 'return {')
    p = p.replace(init[0], () => initNew).replace(cls[0], () => cls[0].replace(/\}$/, () => m.fields.map(f => '  ' + f.name + ': ' + f.type + ';\n').join('') + '}'))
  }
  const end = p.lastIndexOf('  return ui.AppTheme(')
  const at = p.indexOf('function view(state: AppState)')
  if (at < 0 || end < at) return null
  const view = m.view.includes('\nlet ') || m.view.startsWith('let ') ? '  {\n' + indent(m.view, '    ') + '\n  }\n' : indent(m.view, '  ') + '\n'
  p = p.slice(0, end) + view + p.slice(end)
  if (m.functions) p = p.slice(0, at) + m.functions + '\n\n' + p.slice(at)
  return fillState(p)
}

const sectionOf = m => '<classes>\n</classes>\n<fields>\n' + m.fields.map(f => f.name + ': ' + f.type + ' = ' + f.init + '\n').join('') + '</fields>\n<functions>\n' +
  (m.functions ? m.functions + '\n' : '') + '</functions>\n<view>\n' + (/(^|\n)let /.test(m.view) ? '{\n' + indent(m.view, '  ') + '\n}' : m.view) + '\n</view>'

// ---- a computation against the same in JS ----

function proven(t) {
  const sets = [[], [{n: 4, t: 'Milk', m: 500}], [{n: 3, t: 'Beans', m: 800}, {n: 9, t: 'apple pie', m: 100}, {n: 9, t: 'Beans', m: 1300}, {n: 2, t: 'milk', m: 719}],
    [{n: 1, t: 'a', m: 0}, {n: 2, t: 'bb', m: 720}, {n: 3, t: 'ccc', m: 1439}, {n: 60, t: 'Sam, Max', m: 5}, {n: 5, t: 'A', m: 6}], [{n: 12.5, t: 'Tea', m: 60}, {n: 12.5, t: 'Tea', m: 61}]]
  const k = t.ks ? t.ks[0] : 0, c = t.letters ? t.letters[0] : ''
  for (const xs of sets) {
    const body = t.body.replace(/\.F\b/g, '.n').replace(/\.T\b/g, '.t').replace(/\bK\b/g, String(k)).replace(/"C"/g, '"' + c + '"')
    const src = `@jsonable\nclass LogEntry {\n  n: number;\n  t: string;\n  minute: number;\n}\n\n@jsonable\nclass AppState {\n  entries: LogEntry[];\n}\n\nfunction init(): AppState {\n  let all: LogEntry[] = [${xs.map(x => `{n: ${x.n}, t: "${x.t}", minute: ${x.m}}`).join(', ')}];\n  return {entries: all};\n}\n\nfunction f(state: AppState): ${t.kind === 'number' ? 'number' : 'string'} {\n${body}\n}\n\nfunction view(state: AppState): ui.View {\n  return ui.AppTheme("clean", "", [ui.Text("body", ${t.kind === 'number' ? 'ui.formatNumber(f(state), 3)' : 'f(state)'})]);\n}\n`
    const vm = new I.VirtualMachine(I.deserializeVbc2(compileVeraSource(src).vbc2), new U.UiHostEnvironment())
    const text = U.decodeVeraUi(vm.execute('view', [vm.execute('init')]))[0].children[0].text
    const want = t.js(xs, k, c)
    const same = t.kind === 'number' ? Math.abs(Number(text.replace(/,/g, '')) - want) < 0.0006 : text === want
    if (!same) return JSON.stringify(xs) + ' gave ' + text + ', not ' + want
  }
  return ''
}

// ---- which, on which programs ----

const rd = (role, split) => fs.readFileSync(path.join(data, role, split + '.jsonl'), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
const EDIT_SYSTEM = 'You change a VERA-L program as the person asks.'
const report = {}, lines = []
const note = k => { report[k] = (report[k] || 0) + 1 }
const wrong = COMPUTE.map(t => [t.name, proven(t)]).filter(x => x[1])
if (wrong.length) { console.error('computations that are not what they say', wrong); process.exit(1) }

for (const split of ['train', 'validation', 'test']) {
  const order = list => list.map(r => [hash('templates' + JSON.stringify(r.messages)), r]).sort((a, b) => a[0] < b[0] ? -1 : 1).map(x => x[1])
  const bases = [], apps = new Set()
  for (const r of order(rd('refine', split))) {
    const key = r.metadata.run + r.metadata.label
    if (r.metadata.task !== 'program-edit' || r.metadata.turn !== 'refine' || r.metadata.depth || apps.has(key)) continue
    const m = r.messages[1].content.match(/^The program:\n([\s\S]*?)\n\nIt was made for: ([\s\S]*?)\n\nThe change asked for now: [\s\S]*?(\n\nMake the change[\s\S]*)$/)
    if (!m) continue
    apps.add(key)
    bases.push({row: r, p: read(m[1]), made: m[2], rules: m[3]})
  }
  const sections = []
  for (const r of order(rd('language', split))) {
    if (r.metadata.task !== 'section' || r.metadata.turn !== 'first') continue
    const m = r.messages[1].content.match(/\n\nThe program so far, which the section joins \(do not repeat it\):\n([\s\S]*)$/)
    if (m && /\n\nPhone functions found /.test(r.messages[1].content)) sections.push({row: r, p: read(m[1])})
  }
  // A program is used for one template of a kind, then goes to the end of the line: no program is seen again and again.
  let nextBase = 0, nextSection = 0
  const usedBase = new Map(), usedSection = new Map()
  for (const t of COMPUTE.concat(COMPONENTS)) {
    // A component is what the answers hold least of: twice as many of it.
    const want = (split === 'train' ? per : held) * (t.component ? 2 : 1)
    let got = 0
    for (let k = 0; k < bases.length && got < want; k++) {
      const b = bases[(nextBase + k) % bases.length]
      const uses = usedBase.get(b) || 0
      if (uses > Math.floor(got / 4) + 1) continue
      const rand = randomOf(t.name + b.row.metadata.label + split)
      const m = make(t, b.p, rand, '')
      // The rules of a program edit say a live camera picture cannot be had; a section's say to use ui.Camera.
      if (!m || m.sectionOnly) continue
      const named = [...m.functions.matchAll(/function (\w+)/g)].map(x => x[1]).concat(m.fields.map(f => f.name), [...m.view.matchAll(/^\s*let (\w+)/gm)].map(x => x[1]))
      if (named.some(n => b.p.names.has(n))) continue
      if (m.clock && /ui\.(Timer|Ticker)\(/.test(b.p.program.replace(/ui\.Ticker\("default", "undoClock"/g, ''))) continue
      const after = withParts(b.p.program, m)
      if (after === null || checkPlainProgram(after) !== '') { note(split + ' edit ' + t.name + ' does not pass'); continue }
      const edits = editsBetween(b.p.program, after)
      if (!edits) continue
      const meta = b.row.metadata
      lines.push(JSON.stringify({messages: [{role: 'system', content: EDIT_SYSTEM},
        {role: 'user', content: 'The program:\n' + b.p.program + '\n\nIt was made for: ' + b.made + '\n\nThe change asked for now: ' + m.say + b.rules}, {role: 'assistant', content: edits}],
      metadata: {family: meta.family, split, role: 'refine', source: 'template', template: t.name, task: 'program-edit', turn: 'refine', label: meta.label, run: meta.run, change: m.say, depth: 0,
        checks: ['compiled', 'smoke run'].concat(t.component ? [] : ['the computation, against the same in JS'])}}))
      usedBase.set(b, uses + 1)
      got++
      note(split + ' edit')
    }
    nextBase = (nextBase + 37) % Math.max(1, bases.length)
    if (t.component && !t.need) continue
    let made = 0
    for (let k = 0; k < sections.length && made < want; k++) {
      const s = sections[(nextSection + k) % sections.length]
      const uses = usedSection.get(s) || 0
      if (uses > Math.floor(made / 3) + 1) continue
      const rand = randomOf('s' + t.name + s.row.metadata.label + split)
      const m = make(t, s.p, rand, 'c_')
      if (!m || m.bare || m.list) continue
      if (m.clock && /ui\.(Timer|Ticker)\(/.test(s.p.program.replace(/ui\.Ticker\("default", "undoClock"/g, ''))) continue
      const answer = sectionOf(m)
      const whole = parseSection(answer) ? withParts(s.p.program, m) : null
      if (whole === null || !stillWorks(whole)) { note(split + ' section ' + t.name + ' does not pass'); continue }
      // The request with this need in place of its own; what was looked up for its own first one stands for what this would find
      // (the rules of a section differ when nothing is found, and the phone nearly always finds something).
      const user = s.row.messages[1].content
        .replace(/(\n\nThe section must do:\n)[\s\S]*?\n\n/, (_x, head) => head + '- ' + m.need + '\n\n')
        .replace(/(\n\nPhone functions found \(the only targets the section may call\):\n)([\s\S]*?)(?=\n\nThe program so far)/, (_x, head, found) => head + 'For "' + m.need + '":\n' + found.split(/\n(?=For ")/)[0].replace(/^For "[\s\S]*?":\n/, ''))
        .replace(/The person sets these on the screen and nothing else uses them yet; the section uses them:\n[\s\S]*?\n\n/, '')
      const meta = s.row.metadata
      lines.push(JSON.stringify({messages: [s.row.messages[0], {role: 'user', content: user}, {role: 'assistant', content: answer}],
        metadata: {family: meta.family, split, role: 'language', source: 'template', template: t.name, task: 'section', turn: 'first', label: meta.label, run: meta.run, needs: [m.need],
          checks: ['compiled', 'smoke run', 'every field read'].concat(t.component ? [] : ['the computation, against the same in JS'])}}))
      usedSection.set(s, uses + 1)
      made++
      note(split + ' section')
    }
    nextSection = (nextSection + 23) % Math.max(1, sections.length)
  }
}
fs.writeFileSync(out, lines.join('\n') + '\n')
console.log(JSON.stringify(report, null, 1), COMPUTE.length + ' computations proven, ' + COMPONENTS.length + ' components')
