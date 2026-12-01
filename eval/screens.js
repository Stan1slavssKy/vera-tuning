// A program's screens through fixed steps, as tools/small-edits.js proves its changes by: as built, each handler called once,
// entries added. The same clock and the same dice for every program, so two programs that do the same show the same.
'use strict'
const path = require('node:path')

function load(harness) {
  const NOW = Date.UTC(2026, 4, 12, 9, 30)
  const RealDate = Date
  class FixedDate extends RealDate { constructor(...a) { a.length ? super(...a) : super(NOW) } static now() { return NOW } }
  globalThis.Date = FixedDate
  let dice = 1
  Math.random = () => { dice = (dice * 16807) % 2147483647; return dice / 2147483647 }
  const {loadVera} = require(path.join(path.resolve(harness), 'source-loader'))
  const {compileVeraSource} = loadVera('VeraCompiler')
  const I = loadVera('VeraInterpreter')
  const U = loadVera('VeraUi')
  const keep = n => { const o = {}; for (const k of Object.keys(n)) if (k !== 'id' && k !== 'children') o[k] = n[k]; o.children = n.children.map(keep); return o }

  class Play {
    constructor(source) {
      const c = compileVeraSource(source)
      this.handlers = c.handlers
      this.host = new U.UiHostEnvironment()
      this.vm = new I.VirtualMachine(I.deserializeVbc2(c.vbc2), this.host)
      this.state = this.vm.execute('init')
    }
    screen() { return U.decodeVeraUi(this.vm.execute('view', [this.state])).map(keep) }
    step(name, value) {
      const kind = this.handlers.get(name)
      if (kind === undefined) throw Error('no handler ' + name)
      const v = kind === 'number' ? new I.VeraNumberValue(Number(value) || 0) : kind === 'boolean' ? new I.VeraBooleanValue(value === true || value === 'true') : new I.VeraStringValue(String(value === undefined ? '' : value))
      this.host.effectsAllowed = true
      try { this.state = this.vm.execute(name, [this.state, v]) } finally { this.host.effectsAllowed = false; this.host.pendingEffects = [] }
    }
  }
  const handlersOf = source => [...compileVeraSource(source).handlers.keys()].sort()
  /** Each scene's screens, or 'trap ...'. `handlers` of the program the change was made to, so every program plays the same. */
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
  /** Every text and figure of a screen, as a person reads it. */
  function texts(shot) {
    const out = []
    if (typeof shot === 'string') return out
    for (const root of shot) walk(root, n => {
      for (const k of ['text', 'label', 'value', 'alt']) if (typeof n[k] === 'string' && n[k]) out.push(n[k])
      if (/numberstat|numbertext|numberlistitem/.test(n.kind)) out.push(n.prefix + U.formatVeraNumber(n.numberValue, n.decimals, n.minimumDigits) + n.suffix, U.formatVeraNumber(n.numberValue, n.decimals, n.minimumDigits))
    })
    return out
  }
  /** A screen as the checks of tools/behaviour.js read it: one line an element, its style, texts, figures and what a tap calls. */
  function lines(node, out = []) {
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
  const norm = t => String(t).toLowerCase().replace(/[, ]/g, '')
  /** Whether a shown text is or holds `t` as a figure of its own: 5 is not in 15. */
  const shows = (list, t) => { const want = norm(t).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), re = new RegExp('(?<![\\d.])' + want + '(?![\\d]|\\.\\d)'); return list.some(x => re.test(norm(x))) }
  return {Play, handlersOf, screensOf, texts, lines, shows}
}

module.exports = {load}
