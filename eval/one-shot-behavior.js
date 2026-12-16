'use strict'
const {isDeepStrictEqual} = require('node:util')

const own = (o, k) => Object.hasOwn(o, k)
const record = o => o !== null && typeof o === 'object' && [Object.prototype, null].includes(Object.getPrototypeOf(o))
const only = (o, keys) => record(o) && Object.keys(o).every(k => keys.includes(k))
const text = s => typeof s === 'string' && s.trim().length > 0
const index = n => Number.isSafeInteger(n) && n >= 0
const scalar = v => typeof v === 'string' || typeof v === 'boolean' || Number.isFinite(v)
const normalize = s => s.toLowerCase().replace(/\s+/g, ' ').trim()
const ok = () => ({pass: true, stage: '', why: ''})
const no = (stage, why) => ({pass: false, stage, why: String(why).split('\n')[0].slice(0, 200)})
const errorText = e => [e?.trapCode, e?.message].filter(Boolean).join(' ') || String(e)

function fixtureError(f) {
  if (!only(f, ['steps', 'see', 'notSee', 'effects'])) return 'expected a fixture with steps, see, notSee or effects'
  for (const key of ['steps', 'see', 'notSee', 'effects']) {
    if (own(f, key) && !Array.isArray(f[key])) return key + ' must be an array'
  }
  for (const key of ['see', 'notSee']) {
    for (const s of f[key] || []) if (!text(s)) return key + ' must contain nonempty strings'
  }
  if (!own(f, 'effects') && !f.see?.length && !f.notSee?.length) return 'expected at least one screen or effects assertion'
  for (const [i, effect] of (f.effects || []).entries()) {
    if (!only(effect, ['target', 'mode', 'values']) || !text(effect.target)) return `effects[${i}] requires a target`
    if (own(effect, 'mode') && !['foreground', 'background'].includes(effect.mode)) return `effects[${i}].mode must be foreground or background`
    if (own(effect, 'values') && (!record(effect.values) || Object.values(effect.values).some(v => typeof v !== 'string'))) {
      return `effects[${i}].values must map parameter names to strings`
    }
  }
  const resolved = new Set()
  for (const [i, step] of (f.steps || []).entries()) {
    if (only(step, ['select', 'value']) && own(step, 'select')) {
      const s = step.select
      if (!text(s) && (!only(s, ['kind', 'text', 'label', 'index']) || !Object.keys(s).length ||
          Object.entries(s).some(([k, v]) => k === 'index' ? !index(v) : !text(v)))) return `steps[${i}].select is not a valid control selector`
      if (own(step, 'value') && !scalar(step.value)) return `steps[${i}].value must be a string, boolean or finite number`
    } else if (only(step, ['resolve', 'result']) && index(step.resolve) && typeof step.result === 'string') {
      if (step.resolve >= (f.effects || []).length || resolved.has(step.resolve)) return `steps[${i}].resolve must name an expected effect index not already resolved`
      resolved.add(step.resolve)
    } else return `steps[${i}] requires select or resolve with a string result`
  }
  return ''
}

const tapKinds = new Set(['button', 'cell', 'listitem', 'numberlistitem', 'iconbutton', 'timelineitem', 'path', 'backhandler', 'banner', 'emptystate', 'snackbar'])
const actionTextKinds = new Set(['banner', 'emptystate', 'snackbar'])
// A ticker's value is the milliseconds since the last tick, as the runtime hands them to its handler: it is how a
// countdown is driven to its end offline. The clock (std/time, below) is fixed and has nothing to do with it --
// a timer accumulates what its ticks carry, so what has to be delivered is a tick, not a later hour.
const inputTypes = new Map([['field', 'string'], ['toggle', 'boolean'], ['checkbox', 'boolean'], ['numberfield', 'number'],
  ['slider', 'number'], ['timefield', 'number'], ['datefield', 'number'], ['select', 'number'], ['tabs', 'number'],
  ['ticker', 'number']])

function visible(roots) {
  const nodes = []
  const visit = n => {
    nodes.push(n)
    const children = n.kind === 'tabs' ? [n.children[Math.max(0, Math.min(n.children.length - 1, Math.floor(n.eventValue)))]] : n.children
    for (const child of children) if (child) visit(child)
  }
  roots.forEach(visit)
  return nodes
}

function control(nodes, selector) {
  // A ticker carries no `enabled`, which defaults to true, so its running flag is what says whether it fires: a stopped
  // countdown ticks on no phone, and its handler returns the state untouched, so firing one would quietly assert nothing.
  const controls = nodes.filter(n => n.enabled && n.action && (tapKinds.has(n.kind) || inputTypes.has(n.kind)) &&
    (!actionTextKinds.has(n.kind) || n.value) && (n.kind !== 'ticker' || n.checked))
  const matches = text(selector) ? controls.filter(n => (actionTextKinds.has(n.kind) ? [n.value] : [n.text, n.label]).some(s => normalize(s) === normalize(selector))) :
    controls.filter(n => ['kind', 'text', 'label'].every(k => !own(selector, k) || normalize(n[k]) === normalize(selector[k])))
  if (own(selector, 'index')) {
    if (matches[selector.index]) return matches[selector.index]
  } else {
    if (matches.length === 1) return matches[0]
    if (matches.length > 1) throw Error('ambiguous control ' + JSON.stringify(selector))
  }
  throw Error('no enabled rendered control ' + JSON.stringify(selector))
}

function payload(node, step) {
  const type = inputTypes.get(node.kind)
  const supplied = own(step, 'value')
  if (!type) {
    if (supplied) throw Error(node.kind + ' uses its rendered tap value')
    return node.eventValue
  }
  if (!supplied && type === 'boolean') return !node.checked
  const v = step.value
  if (typeof v !== type) throw Error(node.kind + ' needs a ' + type + ' value')
  if (node.kind === 'select' || node.kind === 'tabs') {
    if (!index(v) || v >= node.options.length) throw Error(node.kind + ' option index is out of range')
  } else if (node.kind === 'numberfield' || node.kind === 'slider') {
    if (!Number.isInteger(v) || v < node.minimum || v > node.maximum) throw Error(node.kind + ' needs a whole number within its bounds')
  } else if ((node.kind === 'datefield' && !Number.isInteger(v)) || (node.kind === 'timefield' && (!index(v) || v >= 1440))) {
    throw Error(node.kind + ' needs a calendar day or valid minute of day')
  } else if (node.kind === 'ticker' && (!Number.isInteger(v) || v <= 0 || v < node.minimum)) {
    // node.minimum is the interval the program asked for; no tick ever carries less than one of them. Refusing a
    // smaller number is what catches a fixture that wrote seconds where the handler reads milliseconds. The interval
    // itself defaults to 0, so a tick of no time at all is refused on its own account.
    throw Error(`ticker needs whole milliseconds above zero, at least its ${node.minimum} ms interval`)
  }
  return v
}

function screenText(nodes, U) {
  const shown = []
  for (const n of nodes) {
    if (['empty', 'apptheme', 'surface', 'world', 'camera'].includes(n.kind)) continue
    shown.push(n.text, n.label, n.value, n.alt)
    if (['numbertext', 'numberstat', 'numberlistitem', 'numberfield', 'clocktext'].includes(n.kind)) {
      if (n.kind !== 'clocktext' && n.minimumDigits > 4096) throw Error('display precision exceeds 4096 digits')
      const formatted = n.kind === 'clocktext' ? U.formatVeraClock(n.numberValue) : U.formatVeraNumber(n.numberValue, n.decimals, n.minimumDigits)
      shown.push(n.prefix + formatted + (U.unitAfter ? U.unitAfter(n.numberValue, n.suffix) : n.suffix))
    } else if (n.kind === 'timefield') shown.push(U.formatVeraClock(n.numberValue))
    else if (n.kind === 'datefield') shown.push(U.formatVeraDate(n.numberValue))
    else if (n.kind === 'slider') shown.push(String(n.eventValue))
    else if (n.kind === 'progress' || (n.kind === 'progressring' && !n.text)) shown.push(Math.round(100 * n.eventValue / (n.maximum > 0 ? n.maximum : 100)) + '%')
    else if (n.kind === 'tabs') shown.push(...n.options)
    else if (n.kind === 'select' && n.options.length) shown.push(n.options[n.eventValue] ?? n.options[0])
  }
  return shown.filter(text).map(normalize)
}

function shows(shown, want) {
  const t = normalize(want)
  const needle = t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const re = new RegExp((/^\d/.test(t) ? '(?<![\\d.,+-])' : '') + needle + (/\d$/.test(t) ? '(?!\\d|[.,]\\d)' : ''))
  return shown.some(s => re.test(s))
}

const now = Date.UTC(2026, 4, 12, 9, 30)
const timeValues = new Map(Object.entries({nowMillis: now, nowSeconds: now / 1000, daysSinceEpoch: Math.floor(now / 86400000),
  millisOfDay: 34200000, hourOfDay: 9, minuteOfHour: 30, weekday: 2, dayOfMonth: 12, monthOfYear: 5, year: 2026}))

function createBehavior(loadVera) {
  const {compileVeraSource} = loadVera('VeraCompiler')
  const I = loadVera('VeraInterpreter')
  const U = loadVera('VeraUi')
  const args = {string: I.VeraStringValue, number: I.VeraNumberValue, boolean: I.VeraBooleanValue}
  class OfflineHost extends U.UiHostEnvironment {
    invoke(module, name, args, awaited) {
      if (module === 'std/time') {
        if (timeValues.has(name)) return new I.VeraNumberValue(timeValues.get(name))
        if (name === 'atLocalTime') {
          const [day, minute] = args.map(v => v instanceof I.VeraNumberValue ? v.value : NaN)
          if (!Number.isInteger(day) || Math.abs(day) > 1000000 || !index(minute) || minute >= 1440) {
            throw new I.RuntimeTrap('R0009', 'atLocalTime expects a day in -1000000..1000000 and minutes in 0..1439')
          }
          return new I.VeraNumberValue(day * 86400000 + minute * 60000)
        }
        throw new I.RuntimeTrap('R0015', 'unknown std/time function: ' + name)
      }
      return super.invoke(module, name, args, awaited)
    }
  }

  return function scoreBehavior(programSource, fixture) {
    const invalid = fixtureError(fixture)
    if (invalid) return no('fixture', invalid)
    if (!text(programSource)) return no('compile', 'expected nonempty program source')
    let compiled
    try { compiled = compileVeraSource(programSource) } catch (e) {
      const d = e?.diagnostics?.[0]
      return no('compile', d ? d.code + ' ' + d.message : errorText(e))
    }
    let stage = 'run', where = 'init'
    try {
      const host = new OfflineHost()
      const vm = new I.VirtualMachine(I.deserializeVbc2(compiled.vbc2), host)
      const expected = fixture.effects || []
      const effects = []
      const turn = (name, args) => {
        host.effectsAllowed = true
        try {
          const next = vm.execute(name, args)
          for (const effect of host.pendingEffects) effects.push(effect)
          return next
        } finally {
          host.effectsAllowed = false
          host.pendingEffects = []
        }
      }
      const checkEffects = start => {
        for (let i = start; i < effects.length; i++) {
          const got = effects[i], want = expected[i]
          if (!want) return `unexpected effect ${i}: ${got.rawTarget}`
          if (got.rawTarget !== want.target) return `effect ${i}: expected ${want.target}, got ${got.rawTarget}`
          if (own(want, 'mode') && got.rawMode !== want.mode) return `effect ${i} (${want.target}): expected mode ${want.mode}, got ${got.rawMode}`
          if (own(want, 'values') && !isDeepStrictEqual(Object.fromEntries(got.values), {...want.values})) return `effect ${i} (${want.target}): parameters differ`
        }
        return ''
      }
      let state = turn('init', [])
      let mismatch = checkEffects(0)
      if (mismatch) return no('effects', mismatch)
      const draw = () => visible(U.decodeVeraUi(vm.execute('view', [state])))
      where = 'initial view'
      let nodes = draw()
      for (const [i, step] of (fixture.steps || []).entries()) {
        let name, value
        where = 'step ' + (i + 1)
        if (own(step, 'resolve')) {
          stage = 'effects'
          const effect = effects[step.resolve]
          if (!effect) return no(stage, `${where}: effect ${step.resolve} has not been queued`)
          name = effect.resultHandler
          value = step.result
        } else {
          stage = 'step'
          const node = control(nodes, step.select)
          name = node.action
          value = payload(node, step)
        }
        if (compiled.handlers.get(name) !== typeof value) return no(stage, `${where}: ${name || '(missing callback)'} is not a ${typeof value} handler`)
        const start = effects.length
        stage = 'run'
        where += ' (' + name + ')'
        state = turn(name, [state, new args[typeof value](value)])
        mismatch = checkEffects(start)
        if (mismatch) return no('effects', mismatch)
        where += ' view'
        nodes = draw()
      }
      if (effects.length !== expected.length) return no('effects', `missing effect ${effects.length}: ${expected[effects.length].target}`)
      stage = 'screen'
      where = 'final view'
      const shown = screenText(nodes, U)
      for (const s of fixture.see || []) if (!shows(shown, s)) return no(stage, `does not show ${JSON.stringify(s)}`)
      for (const s of fixture.notSee || []) if (shows(shown, s)) return no(stage, `shows ${JSON.stringify(s)}`)
      return ok()
    } catch (e) { return no(stage, where + ': ' + errorText(e)) }
  }
}

module.exports = {createBehavior}
