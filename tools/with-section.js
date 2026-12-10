// A section joined to a program given as text, the way tools/new-sections.js joins the sections it asks for to the programs
// they are asked on (the composer's own record is not kept for every program): its fields in AppState and init, its classes
// before AppState, its functions before view, its view at the end of the screen. eval/run.js checks such sections the same way.
//
//   const withSection = require('./with-section').make(loadVera)
//   const source = withSection(programSoFar, sectionText)   // null when the program has not the shape it needs
'use strict'

function make(loadVera) {
  const {collapseState, fillState} = loadVera('LocalPassthrough')
  return withSection

  function withSection(program, text) {
    const tag = name => { const m = text.match(new RegExp('<' + name + '>([\\s\\S]*?)</' + name + '>')); return m ? m[1].trim() : '' }
    const fields = tag('fields').split('\n').map(l => l.trim().replace(/;$/, '')).filter(l => l && l !== 'nothing')
      .map(l => { const c = l.indexOf(':'), e = l.indexOf('=', c); return {name: l.slice(0, c).trim(), type: l.slice(c + 1, e).trim(), init: l.slice(e + 1).trim()} })
    let p = collapseState(program).split(/(?=^function )/m).map(f => /^function init\(/.test(f) || !/\): AppState \{/.test(f) ? f :
      f.replace(/return \{([^{}\n]*)\};/g, (m, inner) => inner.includes('__PASSTHROUGH__') ? m : 'return {' + inner + '__PASSTHROUGH__};')).join('')
    const cls = p.match(/class AppState \{\n[\s\S]*?^\}/m), init = p.match(/^function init\(\): AppState \{[\s\S]*?^\}/m)
    if (!cls || !init) return null
    const at0 = init[0].lastIndexOf('};')
    if (at0 < 0) return null
    const initNew = (init[0].slice(0, at0) + fields.map(f => ', ' + f.name + ': ' + f.init).join('') + init[0].slice(at0)).replace(/return \{\s*,\s*/, 'return {')
    p = p.replace(init[0], () => initNew).replace(cls[0], () => cls[0].replace(/\}$/, () => fields.map(f => '  ' + f.name + ': ' + f.type + ';\n').join('') + '}'))
    const classes = tag('classes').replace(/^nothing$/, '')
    p = p.replace(/(@jsonable\n)?class AppState \{/, m => (classes ? classes + '\n\n' : '') + m)
    const at = p.indexOf('function view(state: AppState)'), end = p.lastIndexOf('  return ui.AppTheme(')
    if (at < 0 || end < at) return null
    p = p.slice(0, end) + '  {\n' + tag('view') + '\n  }\n' + p.slice(end)
    p = p.slice(0, at) + tag('functions') + '\n\n' + p.slice(at)
    return fillState(p)
  }
}

module.exports = {make}
