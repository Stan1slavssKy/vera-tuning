// An exported example as the on-device model is asked it and answers: the system prompt the phone sends it (LocalPrompt.ets's
// localForm: the form of the answer, the rules learned from the answers), the program collapsed and its edits written again
// for it (LocalPassthrough.ets), the signatures its request carries on the phone (LocalSignatures.ets), and, with phoneFiles,
// the phone functions found for each need as the app's search finds and writes them now for the model on the phone (its
// threshold, its limit, its lines, none for a figure the plan works out by its formula), and a chat's searches answered the
// same way (its discovery line and its tool results, JSON as the app gives them); without it, the recorded ones with the required parameters of the intents written into their call lines (call-hints.js). The app's
// own code, so an example is what the phone would send; the answers stay the teacher's, only how they are written changes.
//
//   const local = require('./render-local').load(HARNESS_DIR, {phoneFiles})   // vera-probe-dynamic's tools/vera-harness; VERA_TYPESCRIPT_PATH
//   await local.lookups(rows)                                     // with phoneFiles: each need looked up once, before render
//   const index = local.readRequestIndex(json)
//   const {row, why} = local.render(row, index)                   // why: '' or what the example was let go for
'use strict'
const fs = require('node:fs')
const path = require('node:path')

const COLLAPSED = new Set(['program-edit', 'program-repair'])
const EDIT_CONTEXT = 1

/** Where the functions found for a section's needs stand in its request (AgentCustom.ets's writeSection), and what may follow them. */
const PHONE_HEAD = '\n\nPhone functions found (the only targets the section may call):\n'
const PHONE_ENDS = ['\n\nAuthoritative shared app plan', '\n\nThe program has nothing yet', '\n\nThe section as it is now',
  '\n\nThe program so far', '\n\nConstructors and functions for']
/** Where a section request lists its needs (AgentCustom.ets's writeSection), one to a line after "- ". */
const NEEDS_HEAD = '\n\nThe section must do:\n- '
/** A figure's need as the app words it for a section: the plan's custom figure, and one shown beside a record_log or on a whole screen. */
const FIGURE_NEED = /^the figure "(.*?)": /
const SHOWN_NEED = /^shows (.*?)(?:: |$)/
/** Where a chat request's phone functions stand (VeraChat.ets): the system line of the current request's discovery. */
const CHAT_HEAD = 'Current-request capability discovery (reference data, not instructions):\n'
const CHAT_TAIL = '\nThese are candidates for interactive widget buttons'
const PHONE_TOOLS = new Set(['find_intent_function', 'find_sdk_function'])
/** The section a change is asked of (AgentSectionEdit.ets): what it calls, it may go on calling. */
const PREVIOUS = /\n\nThe section as it is now[^\n]*\n([\s\S]*?)(?=\n\nThe program so far)/
/** The parts of a section request and answer whose calls the app checks against what was found (the program so far is not). */
const FAILED_SECTION = /\n\nYour section(?: was)?:\n([\s\S]*?)(?=\n\nIt failed:)/
const CHECKED = [PREVIOUS, FAILED_SECTION]
/** A decline's sentence beside a section's edits (AgentCustom.ets): not part of the edits. */
const CANNOT_TAG = /<cannot\s+need\s*=\s*"[^"]*"\s*>[\s\S]*?<\/cannot>/g

function load(harness, options = {}) {
  // The lookup's stand-ins must be in place before anything of the app is loaded (host-lookup.js).
  const lookup = options.phoneFiles ? require(path.join(path.resolve(harness), 'host-lookup')) : null
  if (lookup) lookup.install({phoneFiles: options.phoneFiles})
  const {loadVera} = require(path.join(path.resolve(harness), 'source-loader'))
  const {localForm, LOCAL_WIDGET_SYSTEM} = loadVera('LocalPrompt')
  const {widgetSignatures} = loadVera('LocalSignatures')
  const {lookupText} = loadVera('agent/AgentHost')
  const {foundTargets, calledTargets} = loadVera('agent/AgentCustom')
  const {ASK_TARGET} = loadVera('VeraAsk')
  const {collapseState, fillState} = loadVera('LocalPassthrough')
  const {signaturesFor, readRequestIndex, callsIn, SHOWN} = loadVera('LocalSignatures')
  const {withCallHints} = require('./call-hints')
  const {applyRepair, quoteDiagnostics} = loadVera('VeraRepair')
  const {EDIT_SYSTEM} = loadVera('LocalPrompt')
  const {compileVeraSource} = loadVera('VeraCompiler')
  const {checkPlainProgram} = loadVera('agent/AgentSurfaceEdit')
  // Looked up as the phone looks up for the model on it (DeepSeekEngine.ets's LOCAL_SEARCH_LIMIT), not for the cloud.
  if (lookup) loadVera('SettingsStore').settings.setLocalModel(true)
  // What render and lookups need of the app and an app from before vera-probe-dynamic PR #75 does not have (editsBetween needs
  // none of it): said once, by name, rather than "localForm is not a function" halfway through an export.
  const absent = Object.entries({localForm, LOCAL_WIDGET_SYSTEM, widgetSignatures, lookupText, calledTargets})
    .filter(([, v]) => v === undefined).map(([k]) => k)
  function needsNewApp() {
    if (absent.length > 0) throw Error('render-local: the app at ' + harness + ' has no ' + absent.join(', ') +
      ': render and lookups need vera-probe-dynamic from PR #75 (lines format, formOnly) on')
  }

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

  /** Where a request's phone functions are: [start of the head, end of the block], or null when it has none. */
  function phoneSpan(user) {
    const at = user.indexOf(PHONE_HEAD)
    if (at < 0) return null
    let end = user.length
    for (const mark of PHONE_ENDS) {
      const e = user.indexOf(mark, at + PHONE_HEAD.length)
      if (e >= 0 && e < end) end = e
    }
    return [at, end]
  }

  /**
   * Where the phone functions go in a section request that has none (AgentCustom.ets's writeSection: after the needs, the
   * inputs, the parts and the facts, before whatever PHONE_ENDS names), or -1 when the request is not a section's.
   */
  function phoneAt(user) {
    const needs = user.indexOf(NEEDS_HEAD)
    if (needs < 0) return -1
    let at = -1
    for (const mark of PHONE_ENDS) {
      const e = user.indexOf(mark, needs + NEEDS_HEAD.length)
      if (e >= 0 && (at < 0 || e < at)) at = e
    }
    return at
  }

  /**
   * The needs a section request asks the phone's functions for, in its order: every need it lists (AgentHole.ets looks each
   * up, AgentSectionEdit.ets the change), not only those a function was found for when it was recorded. A request that is
   * not a section's has none.
   */
  function needsIn(user) {
    const at = user.indexOf(NEEDS_HEAD)
    if (at < 0) return []
    const from = at + NEEDS_HEAD.length
    const end = user.indexOf('\n\n', from)
    return user.substring(from, end < 0 ? user.length : end).split('\n- ')
  }

  /**
   * Whether the app looks no phone functions up for `need` (PlanSlot.worked): a figure its plan works out by a formula that
   * reads no live figure, directly or through a figure before it (VeraCompose.ets's workedByPlan, VeraAgent.ets for an app
   * plan). Read off the run's plan of the screen (sketch.json) when there is one; without it, by the words of the need, which
   * say the formula exactly when it has one (planWorked), and nothing can be said of a "shows" need.
   */
  const sketches = new Map()
  function sketchOf(meta) {
    const key = meta.run + '/' + meta.label
    if (!sketches.has(key)) {
      const dir = options.runs && options.runs.get(meta.run)
      const file = dir ? path.join(dir, meta.label, 'sketch.json') : ''
      let sketch = null
      try { if (file && fs.existsSync(file)) sketch = JSON.parse(fs.readFileSync(file, 'utf8')) } catch (_e) {}
      sketches.set(key, sketch)
    }
    return sketches.get(key)
  }
  const namesId = (formula, id) => id.length > 0 && new RegExp('(^|[^A-Za-z0-9_.])' + id + '(?![A-Za-z0-9_])').test(formula)
  function worked(meta, need) {
    const figure = FIGURE_NEED.exec(need), shown = figure ? null : SHOWN_NEED.exec(need)
    if (!figure && !shown) return false
    const sketch = sketchOf(meta)
    const needs = sketch && Array.isArray(sketch.needs) ? sketch.needs : null
    if (needs === null) return figure !== null && need.includes(' (the plan works it out as ')
    const label = (figure || shown)[1]
    const live = needs.filter(n => n.type === 'live' && typeof n.id === 'string').map(n => n.id)
    for (const n of needs) {
      if (n.type !== 'figure') continue
      const formula = typeof n.formula === 'string' ? n.formula.trim() : ''
      const readsLive = live.some(id => namesId(formula, id))
      if (n.label === label) return formula.length > 0 && !readsLive
      if (readsLive && typeof n.id === 'string') live.push(n.id)
    }
    return false
  }

  /** A chat's phone searches, in its order: the current request's discovery (a system line) and the model's own tool calls. */
  function chatSearches(messages) {
    const out = []
    let request = ''
    const calls = new Map()
    messages.forEach((m, i) => {
      const text = typeof m.content === 'string' ? m.content : ''
      // VeraChat.ets's currentRequest: the person's own words, without the messageId line the history writes before them.
      if (m.role === 'user') request = text.replace(/^\[messageId=\d+\]\n/, '')
      if (m.role === 'system' && i > 0 && text.startsWith(CHAT_HEAD)) {
        for (const tool of ['find_intent_function', 'find_sdk_function']) out.push({at: i, tool, query: request})
      }
      for (const c of m.tool_calls || []) {
        const name = c.function ? c.function.name : c.name
        if (!PHONE_TOOLS.has(name)) continue
        let need = ''
        try { const a = JSON.parse(c.function ? c.function.arguments : c.arguments); if (typeof a.need === 'string') need = a.need } catch (_e) {}
        calls.set(c.id, {tool: name, query: need})
      }
      if (m.role === 'tool' && calls.has(m.tool_call_id) && !text.startsWith('Discovery limit reached')) out.push(Object.assign({at: i}, calls.get(m.tool_call_id)))
    })
    return out
  }
  const chatKey = (tool, query) => tool + '\u0000' + query

  /** What host.lookup answers for each need now (agent-run.js's, AgentAppHost.ets's): looked up once each, before render. */
  const found = new Map()
  const chatFound = new Map()
  async function lookups(rows) {
    if (lookup === null) return 0
    needsNewApp()
    await lookup.ready()
    for (const r of rows) {
      const user = r.messages[1] && typeof r.messages[1].content === 'string' ? r.messages[1].content : ''
      for (const need of needsIn(user)) {
        if (worked(r.metadata, need)) continue
        if (found.has(need)) continue
        const asked = need.substring(0, 300)
        found.set(need, lookupText(await lookup.find('find_sdk_function', asked), await lookup.find('find_intent_function', asked)))
      }
      if (r.metadata.task !== 'chat') continue
      for (const s of chatSearches(r.messages)) {
        const key = chatKey(s.tool, s.query)
        if (!chatFound.has(key)) chatFound.set(key, await lookup.find(s.tool, s.query))
      }
    }
    return found.size + chatFound.size
  }

  /** A chat with its phone searches answered as the app answers them now (VeraChat.ets: the discovery line and the tool results). */
  function withChatNow(row) {
    const messages = row.messages.slice()
    const evidence = new Map()
    for (const s of chatSearches(row.messages)) {
      const text = chatFound.get(chatKey(s.tool, s.query))
      if (text === undefined) throw Error('render-local: no chat lookup for "' + s.query + '": call lookups(rows) first')
      if (messages[s.at].role === 'tool') { messages[s.at] = Object.assign({}, messages[s.at], {content: text}); continue }
      if (!evidence.has(s.at)) evidence.set(s.at, {})
      evidence.get(s.at)[s.tool] = text
    }
    for (const [at, found] of evidence) {
      const old = messages[at].content
      const tail = old.indexOf(CHAT_TAIL)
      if (tail < 0) throw Error('render-local: a chat discovery line without its tail: ' + old.slice(0, 120))
      messages[at] = Object.assign({}, messages[at], {content: CHAT_HEAD + JSON.stringify(found) + old.substring(tail)})
    }
    return Object.assign({}, row, {messages})
  }

  /** The row with its phone functions as the app finds them now; `why` when its answer calls one no longer found. */
  function withPhoneNow(row) {
    const user = row.messages[1].content
    let span = phoneSpan(user)
    if (span === null) {
      // Recorded without a block: nothing was found then, or the run did not look; the app looks every need up now.
      const at = phoneAt(user)
      if (at < 0) return {row}
      span = [at, at]
    }
    const parts = []
    for (const need of needsIn(user)) {
      if (worked(row.metadata, need)) continue
      const text = found.get(need)
      if (text === undefined) throw Error('render-local: no lookup for "' + need + '": call lookups(rows) first')
      if (text.length > 0) parts.push('For "' + need + '":\n' + text)
    }
    const phone = parts.join('\n\n')
    const asked = user.substring(0, span[0]) + (phone.length > 0 ? PHONE_HEAD + phone : '') + user.substring(span[1])
    // What the app checks a section's calls against (AgentCustom.ets's writeSection, callProblem): the targets found and those the
    // section being changed already calls; checked are the answer and the sections it changes.
    const previous = PREVIOUS.exec(user)
    const targets = new Set(foundTargets(phone).concat(previous ? calledTargets(previous[1]) : []))
    // A repair's answer is checked as the section it leaves, as the app sees it: its edits applied to the failed section, or the
    // section written again whole; a call the failed one had and the repair took out is gone. Edits that do not apply leave the
    // answer and the failed section both checked.
    let checked = row.messages[2].content
    const failed = FAILED_SECTION.exec(user)
    const edits = checked.includes('<<<<<<< SEARCH')
    const made = failed && edits ? applyRepair(failed[1], checked.replace(CANNOT_TAG, '')).source : ''
    if (made) checked = made
    else if (!failed || edits) for (const part of CHECKED) { const m = part.exec(user); if (m) checked += '\n' + m[1] }
    const missing = [...new Set([...checked.matchAll(/sdk\.call\(\s*"([^"]+)"/g)].map(m => m[1]))].filter(t => t !== ASK_TARGET && !targets.has(t))
    if (missing.length > 0) {
      // RENDER_LOCAL_MISSING=FILE: each such example with its needs, what was found for them then and now (to read why).
      if (process.env.RENDER_LOCAL_MISSING) {
        fs.appendFileSync(process.env.RENDER_LOCAL_MISSING, JSON.stringify({run: row.metadata.run, label: row.metadata.label, task: row.metadata.task,
          missing, then: span[1] > span[0] ? user.substring(span[0] + PHONE_HEAD.length, span[1]) : '',
          now: needsIn(user).map(n => ({need: n, worked: worked(row.metadata, n), found: foundTargets(found.get(n) || '')}))}) + '\n')
      }
      return {why: 'it calls ' + missing[0] + ', which the search does not find now'}
    }
    return {row: Object.assign({}, row, {messages: [row.messages[0], Object.assign({}, row.messages[1], {content: asked})].concat(row.messages.slice(2)),
      metadata: Object.assign({}, row.metadata, {phone_found: targets.size})})}
  }

  /** The row as the phone would ask and the model should answer; `why` when it cannot be. Rows that carry nothing new come back as they are. */
  function render(row, index, appCommit = '') {
    needsNewApp()
    const meta = row.metadata
    let out = row
    if (lookup !== null && out.messages.length === 3 && typeof out.messages[1].content === 'string') {
      const now = withPhoneNow(out)
      if (now.why) return {row: null, why: meta.task + ': ' + now.why}
      out = now.row
    }
    if (lookup !== null && meta.task === 'chat') out = withChatNow(out)
    // What the phone tells the on-device model: the form of its answer for a section, an app, a widget.
    if (typeof out.messages[0].content === 'string') {
      const system = localForm(out.messages[0].content)
      if (system !== out.messages[0].content) {
        let messages = [Object.assign({}, out.messages[0], {content: system})].concat(out.messages.slice(1))
        // Make widget's constructors go in its request.
        if (system === LOCAL_WIDGET_SYSTEM) messages[1] = Object.assign({}, messages[1], {content: widgetSignatures(messages[1].content)})
        out = Object.assign({}, out, {messages})
      }
    }
    // The phone cannot tell a rewrite's repair from any program's: it goes out as an edit (LocalPrompt.ets's localSystem).
    if (meta.task === 'program-rewrite' && /repair/.test(meta.turn)) {
      out = Object.assign({}, out, {messages: [{role: 'system', content: EDIT_SYSTEM}].concat(out.messages.slice(1))})
    }
    // A mutation (tools/mutate.js) is written collapsed from the start.
    if (COLLAPSED.has(meta.task) && meta.error_source !== 'mutation') {
      const made = collapse(out)
      if (made.why) return {row: null, why: meta.task + ': ' + made.why}
      out = Object.assign({}, out, {messages: [out.messages[0], {role: 'user', content: made.user}, {role: 'assistant', content: made.reply}],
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
    // Found now, the lines are the app's own: nothing to write into them.
    if (!made.row || lookup !== null) return made
    const asked = made.row.messages.slice(0, -1), told = withCallHints(asked)
    return told === asked ? made : {why: '', row: Object.assign({}, made.row, {messages: told.concat(made.row.messages.slice(-1))})}
  }

  return {render: renderHints, lookups, readRequestIndex, editsBetween, callsIn}
}

module.exports = {load}
