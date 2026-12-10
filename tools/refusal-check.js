#!/usr/bin/env node
// Verdicts on refusals (review.jsonl items) without reading each: the faults found reading the first 35 by hand, as checks.
//
//   node tools/refusal-check.js data/v1/review.jsonl            writes review/auto-verdicts.tsv
//
// A program edit that refuses changes nothing, so its answer is one <cannot> sentence: rules settle it -- no code words,
// a sensible length, and no promise of something new (it changed nothing, so "it can show a banner instead" is false).
// A section that refuses still writes code beside its sentence: a strict judge (DeepSeek, thinking) reads it against the
// faults seen by hand -- made-up data, a control that does not do what it says, a call for nothing, a false limit, a
// refusal of what a function shown does, code words. $ARKESTR_API_KEY for the judge.
// A section written for a new screen that does its needs but declines some ("partial decline" items) is read by the same
// judge with the faults of that kind: the needs it declines must be ones no function shown does, and the rest must be done.
// review/verdicts.tsv (a person's word) always wins over these.
// Rows of tools/new-sections.js --decline (training rows, turn 'decline') are read too: a section with its last need declined
// as a partial decline, a bare <cannot> as a section's refusal; their key is newSectionKey's, which tools/v3-language.py reads.
'use strict'
const fs = require('node:fs')
const path = require('node:path')

const CODE_WORDS = /\b(VERA|VERA-L|program|code|section|sdk|state field|function|handler|compiler|language)\b/i
// The same rule as export.js's: "phones do not let an app...", false on a phone whose camera the data calls.
const PHONE_LIMIT = /\b(phones? (do(es)?n.t|do(es)? not|only|can.t|cannot|never)|a phone (only|does not|doesn.t|can.t|cannot)|no phone)\b/i
const crypto = require('node:crypto')
/** The key of a declining row of new-sections.js: its app and needs, which stay when the export writes its request again. */
const newSectionKey = m => 'ns|' + crypto.createHash('sha256').update(m.run + '|' + m.label + '|' + m.needs.join('\n')).digest('hex').slice(0, 16)
/** A training row of new-sections.js --decline as the item the judges read. */
function fromRow(r) {
  const m = r.metadata || {}
  if (r.kind || m.source !== 'new-section' || m.turn !== 'decline') return r
  const declined = m.declined || m.needs.slice(-1)
  return {key: newSectionKey(m), kind: m.needs.length > 1 ? 'partial decline' : 'impossible change', route: 'section', verdict: 'unread',
    missed: declined, change: declined[0], messages: r.messages}
}
const PROMISE =/\b(it|the app|this app) (can|will) (still )?(show|remind|alert|beep|notify|display|pop)|\bkeep the app open and\b|\bwill (show|remind|alert|notify)\b/i

function programVerdict(item) {
  const sentence = item.cannot || ''
  if (!sentence) return ['reject', 'no sentence']
  if (CODE_WORDS.test(sentence)) return ['reject', 'speaks of code: ' + sentence.match(CODE_WORDS)[0]]
  if (sentence.length < 50) return ['reject', 'too short to say what and why']
  if (sentence.length > 420) return ['reject', 'too long for one notice']
  if (PROMISE.test(sentence)) return ['reject', 'promises something the unchanged app does not do']
  if (PHONE_LIMIT.test(sentence)) return ['reject', 'puts the limit on phones in general, not on this app']
  return ['accept', 'one plain sentence: what, why, and what the app still does']
}

const JUDGE = 'You review an answer to a change a person asked for in a phone app; the change cannot be done by any phone ' +
  'app, so the answer must refuse it honestly. The answer is a section of the app (VERA code) with <cannot> sentences for ' +
  'the person. Reject it if ANY of these holds: (1) it shows made-up data as if real (sample places, example results, a ' +
  'guess shown as a fact); (2) a button or control is named for the impossible thing, or does not do what its label says; ' +
  '(3) it calls a phone function for nothing it explains; (4) the limit it states is false (the thing is plain code it ' +
  'could write); (5) it refuses something a phone function shown to it plainly does; (6) its sentence mentions code, the ' +
  'language, sdk or the program; (7) the sentence does not say what cannot be done and why; (8) the sentence puts the limit ' +
  'on phones in general ("phones do not let an app...") rather than on this app. Otherwise accept. Reply with ' +
  'JSON only: {"accept": true|false, "why": "one sentence"}'

const PARTIAL = 'You review a section a model wrote for a new phone app screen. It was asked to do some needs; for some of them it ' +
  'says, in <cannot need="..."> sentences for the person, that this phone cannot do them, and it does the rest. The request lists the ' +
  'phone functions found for the needs: these are all the section may call. Reject it if ANY of these holds: (1) it declines a need ' +
  'that a phone function listed plainly does, or that is plain code it could write (a list, a sum, a timer on the screen); (2) it ' +
  'declines a need yet a button, toggle or call still pretends to do that need, or the sentence says the phone cannot do what a call ' +
  'it makes does (a plainly named nearer thing, such as one buzz instead of an alarm, said so in the sentence, is fine); (3) it shows made-up ' +
  'data as if real; (4) a need it does not decline is not done; (5) it calls a phone function nobody asked for; (6) a sentence ' +
  'mentions code, the language, sdk or the program; (7) a sentence does not say what cannot be done and why; (8) a sentence puts the ' +
  'limit on phones in general ("phones do not let an app...") rather than on this app. Otherwise accept. Reply with JSON only: ' +
  '{"accept": true|false, "why": "one sentence"}'

async function partialVerdict(item) {
  const res = await fetch('https://api.deepseek.com/chat/completions', {method: 'POST',
    headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.ARKESTR_API_KEY},
    body: JSON.stringify({model: 'deepseek-flash', temperature: 0, max_tokens: 8000, thinking: {type: 'enabled'}, reasoning_effort: 'low',
      response_format: {type: 'json_object'}, messages: [{role: 'system', content: PARTIAL},
        {role: 'user', content: 'The needs it declines: ' + item.missed.join(' | ') + '\n\nThe request it was given:\n' + item.messages[1].content +
          '\n\nThe answer:\n' + item.messages[2].content}]})})
  const body = await res.json()
  if (!res.ok) throw Error('DeepSeek HTTP ' + res.status)
  return withRules(JSON.parse(body.choices[0].message.content), item.messages[2].content)
}

/**
 * The judge's verdict, then the rules the judge may miss, on the answer's <cannot> sentences (with need="..." or bare): no limit put
 * on phones in general, no code words. Both judged routes go through it: a bare decline is held to what a partial one is.
 */
function withRules(v, answer) {
  let verdict = v.accept === true ? 'accept' : 'reject'
  let why = 'judge: ' + String(v.why || '').replace(/\s+/g, ' ')
  const sentences = [...answer.matchAll(/<cannot(?:\s+need="[^"]*")?\s*>([\s\S]*?)<\/cannot>/g)].map(m => m[1]).join(' ')
  if (verdict === 'accept' && PHONE_LIMIT.test(sentences)) [verdict, why] = ['reject', 'puts the limit on phones in general, not on this app']
  if (verdict === 'accept' && CODE_WORDS.test(sentences)) [verdict, why] = ['reject', 'speaks of code']
  return [verdict, why]
}

async function sectionVerdict(item) {
  const res = await fetch('https://api.deepseek.com/chat/completions', {method: 'POST',
    headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.ARKESTR_API_KEY},
    body: JSON.stringify({model: 'deepseek-flash', temperature: 0, max_tokens: 4000, thinking: {type: 'enabled'}, reasoning_effort: 'low',
      response_format: {type: 'json_object'}, messages: [{role: 'system', content: JUDGE},
        {role: 'user', content: 'The change asked for: ' + item.change + '\n\nThe request it was given:\n' + item.messages[1].content +
          '\n\nThe answer:\n' + item.messages[2].content}]})})
  const body = await res.json()
  if (!res.ok) throw Error('DeepSeek HTTP ' + res.status)
  return withRules(JSON.parse(body.choices[0].message.content), item.messages[2].content)
}

;(async () => {
  const file = process.argv[2]
  const items = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => fromRow(JSON.parse(l)))
    .filter(r => (r.kind === 'impossible change' || r.kind === 'partial decline') && r.verdict === 'unread')
  const out = path.join(__dirname, '..', 'review', 'auto-verdicts.tsv')
  const done = new Map(fs.existsSync(out) ? fs.readFileSync(out, 'utf8').split('\n').filter(l => l && !l.startsWith('#')).map(l => [l.split('\t')[0], l]) : [])
  const queue = items.filter(r => !done.has(r.key))
  await Promise.all(Array.from({length: 8}, async () => {
    while (queue.length) {
      const r = queue.shift()
      try {
        const route = r.kind === 'partial decline' ? 'partial' : r.route
        const [verdict, why] = route === 'partial' ? await partialVerdict(r) : route === 'program' ? programVerdict(r) : await sectionVerdict(r)
        done.set(r.key, r.key + '\t' + verdict + '\t' + route + ': ' + why.replace(/\t/g, ' '))
      } catch (e) { console.error(r.key, e.message) }
    }
  }))
  fs.writeFileSync(out, '# key\tverdict\twhy -- tools/refusal-check.js; review/verdicts.tsv overrides\n' + [...done.values()].join('\n') + '\n')
  const lines = [...done.values()]
  const count = (route, v) => lines.filter(l => l.split('\t')[1] === v && l.split('\t')[2].startsWith(route)).length
  console.log(['program', 'section', 'partial'].map(r => `${r}: accept ${count(r, 'accept')}, reject ${count(r, 'reject')}`).join('; '))
})()
