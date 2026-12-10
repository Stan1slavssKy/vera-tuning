#!/usr/bin/env node
// New kinds of small app, to widen what the data covers: DeepSeek proposes them in batches, shown every topic there is
// (prompts/topics.tsv and every family a run or splits.json has), and those whose name or examples repeat one are dropped.
// They are appended to prompts/topics.tsv with STATUS, for tools/gen-prompts.js to write requests from. $ARKESTR_API_KEY.
//
//   node tools/new-topics.js -n 250 --status b17-new
//
// A new family goes to train, validation or test by its name's hash (export.js's splitOf: 80/10/10), as every family not in
// splits.json does.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const root = path.join(__dirname, '..')
const args = process.argv.slice(2)
const option = (flag, fallback) => { const i = args.indexOf(flag); if (i < 0) return fallback; const v = args[i + 1]; args.splice(i, 2); return v }
const wanted = Number(option('-n', '250'))
const status = option('--status', '')
if (!status) { console.error('usage: new-topics.js -n N --status bNN-new'); process.exit(2) }

const file = path.join(root, 'prompts/topics.tsv')
const rows = fs.readFileSync(file, 'utf8').split('\n').filter(l => l.trim() && !l.startsWith('#')).map(l => l.split('\t'))
const families = new Set(rows.map(r => r[0]))
for (const f of Object.keys(JSON.parse(fs.readFileSync(path.join(root, 'data/v2/splits.json'), 'utf8')))) families.add(f)
for (const f of fs.readdirSync(path.join(root, 'prompts/batches')).filter(f => f.endsWith('.tsv'))) {
  for (const l of fs.readFileSync(path.join(root, 'prompts/batches', f), 'utf8').split('\n')) {
    const c = l.split('\t')
    if (c.length >= 3 && !l.startsWith('#')) families.add(c[0])
  }
}
const norm = p => p.toLowerCase().replace(/[^a-z0-9 ]/g, ' ').split(/\s+/).filter(Boolean).sort().join(' ')
const seenExamples = new Set(rows.flatMap(r => [r[3], r[4]]).filter(Boolean).map(norm))

const SYSTEM = 'You list kinds of small app a person could have made on their phone by typing a short request: each works only from what the ' +
  'person enters and what the phone itself does (buzz, a tone, the torch, the calendar, a call, a text message, the maps, settings), with no ' +
  'account, no live data from the internet and no other person\'s device. Each kind is a thing to work out, track, decide, practise, plan ' +
  'or play: a name of 1 to 3 lower-case words joined by hyphens (like "tip-split" or "plant-care"), what it does in a few words, and two ' +
  'requests as people type them (3 to 7 words, lower case). Never a kind already listed, nor the same thing under another name. Spread ' +
  'them over everyday life: home, work, money, health, food, travel, learning, hobbies, sport, games, family, pets, making things. ' +
  'Reply with JSON only: {"topics": [{"name": "...", "what": "...", "examples": ["...", "..."]}]}'

async function ask(n) {
  const res = await fetch('https://api.deepseek.com/chat/completions', {method: 'POST',
    headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.ARKESTR_API_KEY},
    body: JSON.stringify({model: 'deepseek-flash', temperature: 1.0, max_tokens: 8000, thinking: {type: 'disabled'},
      response_format: {type: 'json_object'}, messages: [{role: 'system', content: SYSTEM},
        {role: 'user', content: 'Kinds already listed: ' + [...families].sort().join(', ') + '\n\nWrite ' + n + ' new kinds.'}]})})
  const body = await res.json()
  if (!res.ok) throw Error('DeepSeek HTTP ' + res.status)
  return JSON.parse(body.choices[0].message.content).topics || []
}

;(async () => {
  const added = []
  for (let round = 0; added.length < wanted && round < 20; round++) {
    let got = []
    try { got = await ask(Math.min(60, wanted - added.length + 10)) } catch (e) { console.log('round', round, e.message); continue }
    for (const t of got) {
      const name = String(t.name || '').trim().toLowerCase()
      const examples = (t.examples || []).map(e => String(e).trim().toLowerCase().replace(/[.!?]+$/, ''))
      const what = String(t.what || '').trim().replace(/\t/g, ' ')
      if (!/^[a-z]+(-[a-z]+){0,2}$/.test(name) || families.has(name) || examples.length < 2 || !what) continue
      if (examples.some(e => /\t/.test(e) || e.split(/\s+/).length > 9 || seenExamples.has(norm(e)))) continue
      families.add(name)
      examples.forEach(e => seenExamples.add(norm(e)))
      added.push([name, status, what, examples[0], examples[1]])
      if (added.length >= wanted) break
    }
    console.log('round', round, 'topics', added.length)
  }
  fs.appendFileSync(file, added.map(r => r.join('\t') + '\n').join(''))
  console.log(JSON.stringify({added: added.length, names: added.map(r => r[0])}))
})()
