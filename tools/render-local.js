// An exported example as the on-device model is asked it and answers: the program collapsed and its edits written again for
// it (LocalPassthrough.ets), the signatures its request carries on the phone (LocalSignatures.ets), the required parameters of
// the intents found for it in their call lines, as the phone's search writes them now (call-hints.js). The app's own code, so an
// example is what the phone would send; the answers stay the teacher's, only how they are written changes.
//
//   const local = require('./render-local').load(HARNESS_DIR)     // vera-probe-dynamic's tools/vera-harness; VERA_TYPESCRIPT_PATH
//   const index = local.readRequestIndex(json)
//   const {row, why} = local.render(row, index)                   // why: '' or what the example was let go for
'use strict'
const path = require('node:path')

const COLLAPSED = new Set(['program-edit', 'program-repair'])
const EDIT_CONTEXT = 1

function load(harness) {
  const {loadVera} = require(path.join(path.resolve(harness), 'source-loader'))
  const {collapseState, fillState} = loadVera('LocalPassthrough')
  const {signaturesFor, readRequestIndex, callsIn, SHOWN} = loadVera('LocalSignatures')
  const {withCallHints} = require('./call-hints')
  const {applyRepair, quoteDiagnostics} = loadVera('VeraRepair')
  const {EDIT_SYSTEM} = loadVera('LocalPrompt')
  const {compileVeraSource} = loadVera('VeraCompiler')
  const {checkPlainProgram} = loadVera('agent/AgentSurfaceEdit')

  /** The rules a change is asked with on the phone (CHANGE_RULES in AgentSurfaceEdit.ets), read off a request the app makes. */
  let rules = ''
  function changeRules() {
    if (rules) return rules
    const {AgentHost} = loadVera('agent/AgentHost')
    const host = new AgentHost()
    host.language = 'LANGUAGE'
    host.collapse = true
    // editProgram makes its request before it first waits for anything.
    host.askCode = async (_system, user) => { rules = user.split('\n\nThe change asked for now: X\n\n')[1]; return '<cannot>x</cannot>' }
    loadVera('agent/AgentSurfaceEdit').editProgram('@jsonable\nclass AppState {\n  a: number;\n}\n', 'X', 'P', host)
    if (!rules) throw Error('the app made no request to read its rules off')
    return rules
  }

  const bytecode = source => { try { return compileVeraSource(source).vbc2 } catch (_e) { return null } }
  const trimmed = text => text.split('\n').map(l => l.trim())

  /** How many places of `lines` (trimmed) the run `search` (trimmed) stands in: what applyRepair matches by. */
  function places(lines, search) {
    let n = 0
    for (let i = 0; i + search.length <= lines.length; i++) if (search.every((s, k) => lines[i + k] === s)) n++
    return n
  }

  /** The lines of a and b as a list of [kind, aFrom, aTo, bFrom, bTo] hunks, from their longest common subsequence. */
  function hunks(a, b) {
    let head = 0
    while (head < a.length && head < b.length && a[head] === b[head]) head++
    let tail = 0
    while (tail < a.length - head && tail < b.length - head && a[a.length - 1 - tail] === b[b.length - 1 - tail]) tail++
    const x = a.slice(head, a.length - tail), y = b.slice(head, b.length - tail)
    const w = y.length + 1
    const t = new Uint32Array((x.length + 1) * w)
    for (let i = x.length - 1; i >= 0; i--) for (let j = y.length - 1; j >= 0; j--) {
      t[i * w + j] = x[i] === y[j] ? t[(i + 1) * w + j + 1] + 1 : Math.max(t[(i + 1) * w + j], t[i * w + j + 1])
    }
    const out = []
    let i = 0, j = 0
    while (i < x.length || j < y.length) {
      if (i < x.length && j < y.length && x[i] === y[j]) { i++; j++; continue }
      const fromA = i, fromB = j
      while (i < x.length || j < y.length) {
        if (i < x.length && j < y.length && x[i] === y[j]) break
        if (j >= y.length || (i < x.length && t[(i + 1) * w + j] >= t[i * w + j + 1])) i++
        else j++
      }
      out.push([head + fromA, head + i, head + fromB, head + j])
    }
    return out
  }

  /**
   * SEARCH/REPLACE blocks that make `after` of `before`, each SEARCH found once where it is applied: they go in one after
   * another, so what an earlier one put in counts too. null when they cannot be written.
   */
  function editsBetween(before, after) {
    const a = before.split('\n'), b = after.split('\n'), at = trimmed(before)
    let list = hunks(a, b).map(([a0, a1, b0, b1]) => ({a0, a1, b0, b1, pad: EDIT_CONTEXT}))
    const unique = (from, to) => from < to && a.slice(from, to).some(l => l.trim()) && places(at, at.slice(from, to)) === 1 &&
      before.split(a.slice(from, to).join('\n').trim()).length === 2
    const grow = h => {
      for (let pad = h.pad; pad < 60; pad++) {
        let from = Math.max(0, h.a0 - pad), to = Math.min(a.length, h.a1 + pad)
        if (!unique(from, to)) continue
        // A blank line at either end says nothing: taken off while what is left is still found once.
        while (from < h.a0 && !a[from].trim() && unique(from + 1, to)) from++
        while (to > h.a1 && !a[to - 1].trim() && unique(from, to - 1)) to--
        return {from, to}
      }
      return null
    }
    for (let round = 0; round < 80; round++) {
      const spans = list.map(h => Object.assign({}, h, grow(h) || {from: -1, to: -1}))
      if (spans.some(s => s.from < 0)) return null
      const merged = []
      for (const s of spans) {
        const last = merged[merged.length - 1]
        // Blocks that touch are one, and so are ones nearer than a line: the model reads them as one change.
        if (last && s.from <= last.to + 1) {
          last.a1 = s.a1; last.b1 = s.b1; last.to = s.to; last.pad = Math.min(last.pad, s.pad)
          last.touched = true
        } else merged.push(Object.assign({}, s))
      }
      list = merged.map(({a0, a1, b0, b1, pad}) => ({a0, a1, b0, b1, pad}))
      if (merged.some(m => m.touched)) continue
      const text = merged.map(m => '<<<<<<< SEARCH\n' + a.slice(m.from, m.to).join('\n') + '\n=======\n' +
        b.slice(m.b0 - (m.a0 - m.from), m.b1 + (m.to - m.a1)).join('\n') + '\n>>>>>>> REPLACE').join('\n')
      if (!text) return ''
      const refused = (applyRepair(before, text).error || '').match(/^Edit (\d+) of/)
      if (!refused) return text
      list[Number(refused[1]) - 1].pad++
    }
    return null
  }

  const between = (text, open, close) => {
    const at = text.indexOf(open)
    if (at < 0) return null
    const end = text.indexOf(close, at + open.length)
    return end < 0 ? null : {from: at + open.length, to: end}
  }

  /** A program task's request and answer with the program collapsed. */
  function collapse(row) {
    const user = row.messages[1].content
    const reply = row.messages[2].content
    const m = user.match(/^The program:\n([\s\S]*?)\n\n(?:It was made for:|Request: )/)
    if (!m) return {why: 'no program in the request'}
    const base = m[1]
    const shown = collapseState(base)
    let asked = 'The program:\n' + shown + user.slice('The program:\n'.length + base.length)
    const failed = between(asked, 'failed validation:\n', '\n\nRepair the failed source')
    if (failed) {
      // What the check says of the program as the phone has it (filled out), quoted from what the model is shown.
      const problem = checkPlainProgram(fillState(shown))
      if (problem === '') return {why: 'the failure is not seen any more'}
      asked = asked.slice(0, failed.from) + quoteDiagnostics(shown, problem) + asked.slice(failed.to)
    } else {
      // The rules as the phone sends them now: the first runs were asked without what to do about a change no phone can make.
      const at = asked.indexOf('\n\nMake the change asked for, and nothing else')
      if (at < 0) return {why: 'the rules are not the ones the phone sends'}
      asked = asked.slice(0, at) + '\n\n' + changeRules()
    }
    if (/^\s*<cannot>/.test(reply)) return {user: asked, reply, after: null}
    const applied = applyRepair(base, reply)
    if (!applied.source) return {why: 'its edits do not apply'}
    const after = collapseState(applied.source)
    const edits = editsBetween(shown, after)
    if (edits === null || edits === '') return {why: edits === '' ? 'it changes nothing' : 'no SEARCH found once'}
    const again = applyRepair(shown, edits)
    if (!again.source) return {why: 'written again, its edits do not apply'}
    const want = bytecode(fillState(after)), got = bytecode(fillState(again.source))
    if (want === null || got !== want) return {why: 'written again, it makes another program'}
    const problem = checkPlainProgram(fillState(again.source))
    if (problem) return {why: 'it does not pass the app\'s check'}
    return {user: asked, reply: edits, after: again.source}
  }

  /** The row as the phone would ask and the model should answer; `why` when it cannot be. Rows that carry nothing new come back as they are. */
  function render(row, index, appCommit = '') {
    const meta = row.metadata
    let out = row
    // The phone cannot tell a rewrite's repair from any program's: it goes out as an edit (LocalPrompt.ets's localSystem).
    if (meta.task === 'program-rewrite' && /repair/.test(meta.turn)) {
      out = Object.assign({}, row, {messages: [{role: 'system', content: EDIT_SYSTEM}].concat(row.messages.slice(1))})
    }
    // A mutation (tools/mutate.js) is written collapsed from the start.
    if (COLLAPSED.has(meta.task) && meta.error_source !== 'mutation') {
      const made = collapse(row)
      if (made.why) return {row: null, why: meta.task + ': ' + made.why}
      out = Object.assign({}, row, {messages: [row.messages[0], {role: 'user', content: made.user}, {role: 'assistant', content: made.reply}],
        metadata: Object.assign({}, meta, {edits: (made.reply.match(/<<<<<<< SEARCH/g) || []).length || meta.edits})})
    }
    const made = out.messages.length === 3 && typeof out.messages[1].content === 'string' ?
      signaturesFor(index, out.messages[0].content, out.messages[1].content, meta.family) : null
    if (made === null) return {row: out, why: ''}
    const reply = out.messages[2].content
    const added = reply.includes('<<<<<<< SEARCH') ? [...reply.matchAll(/=======\n([\s\S]*?)>>>>>>> REPLACE/g)].map(x => x[1]).join('\n') : reply
    const visible = new Set(callsIn(out.messages[0].content + '\n' + out.messages[1].content))
    const told = new Set(made.shown.concat(made.named))
    const missed = /decline/.test(meta.turn) ? [] : callsIn(added).filter(c => !visible.has(c) && !told.has(c))
    return {why: '', row: Object.assign({}, out, {messages: [out.messages[0], {role: 'user', content: made.user}, out.messages[2]],
      metadata: Object.assign({}, out.metadata, {rag_version: index.version, rag_k: SHOWN, signatures_shown: made.shown.length,
        signatures_named: made.named.length, signatures_missed: missed, app_commit: appCommit})})}
  }

  /** With the intents found for it written as the phone's search writes them (call-hints.js); the answer is left as it is. */
  function renderHints(row, index, appCommit = '') {
    const made = render(row, index, appCommit)
    if (!made.row) return made
    const asked = made.row.messages.slice(0, -1), told = withCallHints(asked)
    return told === asked ? made : {why: '', row: Object.assign({}, made.row, {messages: told.concat(made.row.messages.slice(-1))})}
  }

  return {render: renderHints, readRequestIndex, editsBetween, callsIn}
}

module.exports = {load}
