#!/usr/bin/env node
// What the on-device model's signatures are picked by (vera-probe-dynamic's LocalSignatures.ets): every request of the train
// splits of language and refine, and the names its accepted answer called in its new code. Never validation or test.
//
//   node tools/build-request-index.js data/v2 --phone RAWFILE/local-requests.json     the phone's copy, without families
//
// export.js --app builds it (buildIndex) and writes data/v2/request-index.json, with each request's family: an example's own
// family is left out of its block. The version is a hash of the names and requests: an example says which it was made with.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')

const TASKS = new Set(['program-edit', 'section', 'section-edit', 'program-rewrite', 'whole-screen'])
/** A request is matched by its words: the beginning of a long one says what it is. */
const TEXT_AT_MOST = 400
const CALL = /\b(?:ui|math|strings|time)\.[A-Za-z0-9]+(?=\s*\()/g

function queryOf(user, meta) {
  if (meta.task === 'section' || meta.task === 'whole-screen') {
    const m = user.match(/\n\nThe section must do:\n([\s\S]*?)\n\n/)
    return m ? m[1] : ''
  }
  return meta.change || ''
}

/** {version, names, requests: [[text, [name index, ...], family], ...]} of exported rows (train alone, as the teacher wrote them). */
function buildIndex(rows) {
  const names = [], at = new Map(), requests = [], seen = new Set()
  for (const r of rows) {
    const m = r.metadata
    if (!TASKS.has(m.task) || /decline|repair/.test(m.turn)) continue
    const user = r.messages[1].content
    const text = queryOf(user, m).trim().replace(/\s+/g, ' ').slice(0, TEXT_AT_MOST)
    if (!text) continue
    const answer = r.messages[r.messages.length - 1].content
    const added = answer.includes('<<<<<<< SEARCH') ? [...answer.matchAll(/=======\n([\s\S]*?)>>>>>>> REPLACE/g)].map(x => x[1]).join('\n') : answer
    const calls = [...new Set(added.match(CALL) || [])]
    if (!calls.length) continue
    const key = [m.family, m.task, m.run, m.label, text].join('\u0000')
    if (seen.has(key)) continue
    seen.add(key)
    const idx = calls.map(n => { if (!at.has(n)) { at.set(n, names.length); names.push(n) } return at.get(n) }).sort((a, b) => a - b)
    requests.push([text, idx, m.family])
  }
  const version = crypto.createHash('sha256').update(JSON.stringify([names, requests])).digest('hex').slice(0, 12)
  return {version, names, requests}
}

module.exports = {buildIndex}

if (require.main === module) {
  const [data, flag, phone] = process.argv.slice(2)
  if (!data || flag !== '--phone' || !phone) { console.error('usage: build-request-index.js DATA --phone FILE'); process.exit(2) }
  const raw = JSON.parse(fs.readFileSync(path.join(data, 'request-index.json'), 'utf8'))
  fs.writeFileSync(phone, JSON.stringify({version: raw.version, names: raw.names, requests: raw.requests.map(r => r.slice(0, 2))}) + '\n')
  console.log(JSON.stringify({version: raw.version, names: raw.names.length, requests: raw.requests.length}))
}
