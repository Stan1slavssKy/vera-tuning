// What the on-device model got wrong: every failure quoted back to it (compiler errors, checks, edits that did not apply),
// every reply cut off or looping, every request too long for it, from agent-run.js --local runs and the phone's live file.
//
//   node tools/local-errors.js review/local-errors/errors.jsonl RUNDIR... [--phone local-live.txt]
//
// RUNDIR is an agent-run.js --local output (vera-probe-dynamic: tools/vera-harness/agent-run.js -r --local http://127.0.0.1:PORT
// against llama-server serving the GGUF); local-live.txt is the phone's live file ({filesDir}/vera/local-live.txt, ./local-live.sh).
//
// One line per failure: where (run, label, task), the category, the compiler code and message, the offending line, the reply
// that failed (whole) and the next attempt at it (whole), and whether that attempt cleared the error.
'use strict'
const fs = require('node:fs')
const path = require('node:path')

const args = process.argv.slice(2)
const out = args.shift()
const phoneAt = args.indexOf('--phone')
const phoneFile = phoneAt >= 0 ? args.splice(phoneAt, 2)[1] : ''
const runs = args

const COMPILE = /^(\d+):(\d+) (E\d{4}) (.*)$/

/** The compiler lines of a problem text, each with the source line it points at. */
function compileErrors(problem) {
  const lines = problem.split('\n')
  const found = []
  for (let i = 0; i < lines.length; i++) {
    const m = COMPILE.exec(lines[i].trim())
    if (!m) continue
    const e = {line: Number(m[1]), col: Number(m[2]), code: m[3], message: m[4], source: '', fix: ''}
    for (let j = i + 1; j < lines.length && j < i + 6 && !COMPILE.test(lines[j].trim()); j++) {
      const at = /^\s+line \d+: (.*)$/.exec(lines[j]) || new RegExp('^\\s+' + e.line + ' \\| (.*)$').exec(lines[j])
      if (at && !e.source) e.source = at[1]
      const fix = /^\s+fix: (.*)$/.exec(lines[j])
      if (fix) e.fix = fix[1]
    }
    found.push(e)
  }
  return found
}

/** The call or name the column points at: the name whose span covers it, else the first name after it. */
function nameAt(source, col) {
  const at = col - 1
  let after = ''
  for (const m of source.matchAll(/[A-Za-z_][\w.]*/g)) {
    if (m.index <= at && at < m.index + m[0].length) return m[0]
    if (m.index > at && !after) after = m[0]
  }
  return after
}

function category(e) {
  const name = nameAt(e.source, e.col)
  if (e.code === 'E1001' && /found \?/.test(e.message)) return ['ternary', '']
  if (e.code === 'E1001' || e.code.startsWith('E1')) return ['syntax', e.message]
  if (e.code === 'E2033' && /\.length\(\)/.test(e.source.slice(e.col - 1))) return ['length-of-non-collection', name]
  if (e.code === 'E2033') return ['field-of-non-record', name]
  if (e.code === 'E2027' || e.code === 'E2028') return ['operand-types', '']
  if (e.code === 'E2036') return ['call-arity', name.replace(/\.length$/, '')]
  if (e.code === 'E2019') return ['type-mismatch', e.message.replace(/^expected /, '')]
  if (e.code === 'E2012') {
    const unknown = e.message.replace(/^unknown name /, '')
    const called = new RegExp('\\b' + unknown.replace(/[.$]/g, '\\$&') + '\\s*\\(').test(e.source)
    return [called ? 'unknown-function' : 'unknown-name', unknown]
  }
  if (e.code === 'E2004') return ['redeclared', '']
  if (e.code === 'E2001') return ['duplicate-global', e.message.replace(/^duplicate global /, '')]
  if (e.code === 'E2034') return ['not-callable', name]
  return ['compile-' + e.code, e.message]
}

/** Non-compiler failures a problem text names. */
function otherProblems(problem) {
  const found = []
  if (/the edits did not apply|SEARCH text is not in the program/.test(problem)) {
    found.push({category: 'search-mismatch', message: (/(Edit \d+ of \d+.*?)(\n|$)/.exec(problem) || [, problem.split('\n')[0]])[1].slice(0, 300)})
  }
  const miss = /Read against the request, it does not do: ([^\n]*)/.exec(problem)
  if (miss) found.push({category: 'does-not-do-need', message: miss[1].slice(0, 400)})
  if (/is not (a )?(known|offered) (target|phone function)|not one of the phone functions|may not call/.test(problem)) {
    found.push({category: 'unoffered-target', message: problem.split('\n').find(l => /target|phone function/.test(l)).slice(0, 300)})
  }
  if (!found.length && !COMPILE.test(problem.split('\n').map(l => l.trim()).find(l => l) || '')) {
    const first = problem.split('\n').map(l => l.trim()).filter(Boolean)[0] || ''
    if (first) found.push({category: 'check-' + first.replace(/[^a-z ]/gi, '').trim().split(/\s+/).slice(0, 4).join('-').toLowerCase(), message: first.slice(0, 300)})
  }
  return found
}

/** The longest run of one line repeated back to back. */
function repeatRun(text) {
  const lines = text.split('\n')
  let best = 0, run = 1
  for (let i = 1; i < lines.length; i++) {
    if (lines[i].trim() && lines[i] === lines[i - 1]) { run++; best = Math.max(best, run) } else run = 1
  }
  return best
}

// The problem a repair quotes, between its marker and the instruction after it.
function quotedProblem(user) {
  for (const mark of ['It failed:\n', 'and it failed validation:\n']) {
    const at = user.lastIndexOf(mark)
    if (at >= 0) {
      const rest = user.slice(at + mark.length)
      const end = rest.search(/\n\n(Mend|Write|Repair|Fix|Each|Answer)/)
      return end >= 0 ? rest.slice(0, end) : rest.slice(0, 4000)
    }
  }
  const m = /\n((\d+:\d+ E\d{4}[^\n]*\n(?:[^\n]*\n){0,4})+)/.exec(user)
  if (m) return m[1]
  const checks = /(Read against the request, it does not do:[^\n]*|the edits did not apply:[^\n]*)/.exec(user)
  return checks ? checks[1] : ''
}

const records = []
const keyOf = e => e.category + '|' + e.code + '|' + e.message

function push(base, problem, failed, next) {
  const compile = compileErrors(problem)
  const items = compile.map(e => { const [c, detail] = category(e); return {category: c, detail, code: e.code, message: e.message, line: e.source, fix: e.fix} })
  for (const o of otherProblems(problem)) items.push(Object.assign({detail: '', code: '', line: '', fix: ''}, o))
  const nextProblems = next && next.problem !== undefined ? new Set([...compileErrors(next.problem).map(e => category(e)[0] + '|' + e.code + '|' + e.message),
    ...otherProblems(next.problem).map(o => o.category + '||' + o.message)]) : null
  // A secondary error, raised by another on the same line, is kept but marked.
  const FOLLOW = new Set(['not-callable', 'operand-types', 'type-mismatch'])
  const primaryLines = new Set(items.filter(i => !FOLLOW.has(i.category)).map(i => i.line))
  for (const it of items) {
    records.push(Object.assign({}, base, it, {
      secondary: FOLLOW.has(it.category) && primaryLines.has(it.line),
      problem: problem.slice(0, 3000),
      reply: failed,
      next_reply: next ? next.reply : null,
      next_same_reply: next ? next.reply === failed : null,
      // null when there was no next attempt, or it is not known how it ended.
      cleared: nextProblems === null ? (next && next.ok !== undefined ? next.ok : null) : !nextProblems.has(keyOf(Object.assign({}, it, {message: it.message}))),
    }))
  }
}

// --- agent-run.js --local runs -----------------------------------------------------------------------------------------
function readJsonl(file) { return fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)) }

function walk(dir, found = []) {
  for (const e of fs.readdirSync(dir, {withFileTypes: true})) {
    const p = path.join(dir, e.name)
    if (e.isDirectory()) walk(p, found)
    else if (e.name === 'asks.jsonl') found.push(p)
  }
  return found
}

const totals = {asks: 0, overflow: 0, length: 0, loops: 0, runs: 0}
for (const run of runs) {
  for (const file of walk(run)) {
    totals.runs++
    const rows = readJsonl(file)
    const asks = rows.filter(r => r.kind === 'ask')
    const label = path.relative(run, file).split(path.sep)[0]
    const where = path.relative(run, path.dirname(file))
    for (let i = 0; i < asks.length; i++) {
      const a = asks[i]
      totals.asks++
      const base = {source: 'host', run: path.basename(run), file: path.resolve(file), label, where, task: a.task, seq: a.seq, prompt: rows[0] && rows[0].prompt,
        change: rows[0] && rows[0].change, prompt_tokens: a.usage ? a.usage.prompt_tokens : null}
      if (a.localError) {
        totals.overflow++
        records.push(Object.assign({}, base, {category: 'context-overflow', detail: '', code: '', message: a.localError, line: '', fix: '',
          problem: '', reply: null, next_reply: null, next_same_reply: null, cleared: null, user_chars: a.user.length}))
        continue
      }
      const reply = a.reply || ''
      if (a.finish === 'length') {
        totals.length++
        const rep = repeatRun(reply)
        if (rep >= 6) totals.loops++
        records.push(Object.assign({}, base, {category: rep >= 6 ? 'repetition-loop' : 'cut-off', detail: rep >= 6 ? 'one line ' + rep + ' times' : '',
          code: '', message: 'hit its token limit (' + a.budget + ') ' + (rep >= 6 ? 'repeating a line' : ''), line: '', fix: '',
          problem: '', reply, next_reply: null, next_same_reply: null, cleared: null}))
      }
      // The next ask of the same task that quotes a problem is the repair of this reply.
      const b = asks[i + 1]
      if (!b || b.task !== a.task) continue
      const problem = quotedProblem(b.user)
      if (!problem) continue
      const c = asks[i + 2]
      const nextProblem = c && c.task === b.task ? quotedProblem(c.user) : undefined
      push(Object.assign({}, base, {repair_seq: b.seq}), problem, reply, {reply: b.reply || '', problem: nextProblem})
    }
  }
}

// --- the phone's live file -----------------------------------------------------------------------------------------------
if (phoneFile) {
  const text = fs.readFileSync(phoneFile, 'utf8').replace(/\r\n/g, '\n')
  const reqs = []
  // Before the first plan asked of the cloud the phone ran Qwen2.5-Coder-0.5B, which wrote the plan too: left out.
  let qwen35 = false
  for (const block of text.split(/\n(?=={8} )/)) {
    const head = /^======== (.*)/.exec(block)
    if (head && /cloud/.test(head[1])) qwen35 = true
    if (!head || /cloud/.test(head[1]) || !qwen35) continue
    const parts = head[1].split('·').map(s => s.trim())
    const pm = /\n--- problem:\n([\s\S]*?)\n--- reply:/.exec(block)
    const rm = /\n--- reply:\n([\s\S]*?)\n--- end: (.*)/.exec(block)
    const um = /\n--- user: ([\s\S]*?)\n--- (problem|reply):/.exec(block)
    reqs.push({kind: parts[1] || '', turn: parts[2] || '', head: head[1], problem: pm ? pm[1] : '', reply: rm ? rm[1] : '', end: rm ? rm[2] : '', user: um ? um[1] : ''})
  }
  for (let i = 0; i < reqs.length; i++) {
    const r = reqs[i]
    const base = {source: 'phone', run: path.basename(phoneFile), label: (/Request: ([^\n]*)/.exec(r.user) || [, ''])[1].slice(0, 120), where: r.head,
      task: r.kind, seq: i, prompt: (/Request: ([^\n]*)/.exec(r.user) || [, ''])[1], change: '', prompt_tokens: Number((/^\w+, (\d+) tokens in/.exec(r.end) || [, 0])[1]) || null}
    if (/^error/.test(r.end) && /context/.test(r.end)) {
      records.push(Object.assign({}, base, {category: 'context-overflow', detail: '', code: '', message: r.end.replace(/^error, /, ''), line: '', fix: '',
        problem: '', reply: null, next_reply: null, next_same_reply: null, cleared: null}))
    }
    if (/^(length|cancelled)/.test(r.end) && repeatRun(r.reply) >= 6) {
      records.push(Object.assign({}, base, {category: 'repetition-loop', detail: 'one line ' + repeatRun(r.reply) + ' times', code: '',
        message: r.end, line: '', fix: '', problem: '', reply: r.reply, next_reply: null, next_same_reply: null, cleared: null}))
    }
    const b = reqs[i + 1]
    if (!b || !b.problem || b.turn !== 'repair') continue
    const c = reqs[i + 2]
    push(base, b.problem, r.reply, {reply: b.reply, problem: c && c.turn === 'repair' ? c.problem : undefined})
  }
}

fs.writeFileSync(out, records.map(r => JSON.stringify(r) + '\n').join(''))
const by = {}
for (const r of records) {
  if (r.secondary) continue
  const k = r.category
  by[k] = by[k] || {n: 0, cleared: 0, judged: 0, same: 0, host: 0, phone: 0, distinct: new Set()}
  by[k].n++
  by[k].distinct.add(r.run + r.label + r.where + r.task + r.code + r.line)
  by[k][r.source]++
  if (r.cleared !== null) { by[k].judged++; if (r.cleared) by[k].cleared++ }
  if (r.next_same_reply) by[k].same++
}
console.log('asks', totals.asks, 'files', totals.runs, 'records', records.length)
for (const [k, v] of Object.entries(by).sort((a, b) => b[1].n - a[1].n)) {
  console.log(k.padEnd(28), String(v.n).padStart(4), 'distinct', String(v.distinct.size).padStart(4), 'host', String(v.host).padStart(4), 'phone', String(v.phone).padStart(3),
    ' cleared next try', v.judged ? v.cleared + '/' + v.judged : '-', v.same ? ' same reply again ' + v.same : '')
}
