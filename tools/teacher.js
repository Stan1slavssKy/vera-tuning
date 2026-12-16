#!/usr/bin/env node
// The teacher and the judge, shared by the tools that write rows: tools/v4-holes.js and tools/v4-content.js. Keys come
// from the environment and are never written anywhere (set -a; . .env; set +a).

const spent = {calls: 0, jev: 0, in: 0, cached: 0, out: 0}
const pause = ms => new Promise(r => setTimeout(r, ms))

async function deepseek(system, user, maxTokens, {json = false, temperature = 0} = {}, meta = null) {
  for (let tries = 0; ; tries++) {
    const res = await fetch('https://api.deepseek.com/chat/completions', {method: 'POST',
      headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.ARKESTR_API_KEY},
      body: JSON.stringify(Object.assign({model: 'deepseek-flash', stream: false, temperature, max_tokens: maxTokens,
        thinking: {type: 'disabled'}, messages: [{role: 'system', content: system}, {role: 'user', content: user}]},
        json ? {response_format: {type: 'json_object'}} : {}))})
    if ((res.status === 429 || res.status >= 500) && tries < 4) { await pause(3000 * (tries + 1)); continue }
    const body = await res.json()
    if (!res.ok) throw Error('DeepSeek HTTP ' + res.status + ' ' + JSON.stringify(body).slice(0, 160))
    spent.calls++
    spent.in += body.usage.prompt_tokens
    spent.cached += body.usage.prompt_cache_hit_tokens || 0
    spent.out += body.usage.completion_tokens
    if (meta) Object.assign(meta, {model: body.model, finish: body.choices[0].finish_reason, usage: body.usage})
    return body.choices[0].message.content
  }
}

async function jev(body) {
  if (!process.env.TYPESAFE_API_KEY) return null
  for (let tries = 0; ; tries++) {
    const res = await fetch('https://api.typesafe.ai/v1/systemone', {method: 'POST',
      headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.TYPESAFE_API_KEY}, body})
    const text = await res.text()
    if ((res.status === 429 || res.status >= 500) && tries < 4) { await pause(3000 * (tries + 1)); continue }
    if (!res.ok) throw Error('Jev HTTP ' + res.status + ' ' + text.slice(0, 120))
    spent.jev++
    return text
  }
}

module.exports = {deepseek, jev, spent}
