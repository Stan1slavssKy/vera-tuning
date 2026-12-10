'use strict'

const crypto = require('node:crypto')
const fs = require('node:fs')

/** Apply reviewed replacements to exact rendered training examples. */
function applyReviewedAnswers(rows, manifest) {
  if (!fs.existsSync(manifest)) return []
  const fixes = new Map()
  for (const line of fs.readFileSync(manifest, 'utf8').split('\n').filter(Boolean)) {
    const fix = JSON.parse(line)
    if (!/^[0-9a-f]{64}$/.test(fix.messages_sha256) || typeof fix.answer !== 'string' || !fix.answer.trim() ||
        fixes.has(fix.messages_sha256)) {
      throw Error('Invalid or duplicate reviewed answer in ' + manifest)
    }
    fixes.set(fix.messages_sha256, fix)
  }
  const applied = []
  for (const row of rows) {
    if (row.metadata.split !== 'train') continue
    const hash = crypto.createHash('sha256').update(JSON.stringify(row.messages)).digest('hex')
    const fix = fixes.get(hash)
    if (!fix) continue
    row.messages[row.messages.length - 1].content = fix.answer
    applied.push(hash)
  }
  return applied
}

module.exports = {applyReviewedAnswers}
