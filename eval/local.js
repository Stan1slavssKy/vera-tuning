// The model as the phone asks it: LocalModel.ets's request (the language cut out, the signatures and the call arguments put in, the
// template), sent to llama-server's /completion. With adapters (llama-server --lora refine-lora.gguf --lora repair-lora.gguf
// --lora-init-without-apply) the one the phone would put on is put on for the request, and none for the rest. The system prompt is
// cut as the app's local-model.json says its release was trained (formOnly: the answer's form alone), or as options.formOnly says.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const http = require('node:http')
const CONTEXT = 16384

function load(harness, url, options = {}) {
  const {loadVera} = require(path.join(path.resolve(harness), 'source-loader'))
  const prompts = loadVera('LocalPrompt')
  const release = loadVera('LocalModelConfig').parseLocalModelConfig(fs.readFileSync(path.join(path.resolve(harness), '../../entry/src/main/resources/rawfile/local-model.json'), 'utf8'))
  const formOnly = options.formOnly !== undefined ? options.formOnly : release.formOnly
  const signatures = loadVera('LocalSignatures')
  const {withCallHints} = require('../tools/call-hints')
  const qwen = loadVera('QwenTemplate')
  signatures.setRequestIndexText(fs.readFileSync(path.join(path.resolve(harness), '../../entry/src/main/resources/rawfile/local-requests.json'), 'utf8'))
  // node:http and not fetch: fetch gives up when the answer's first byte takes over five minutes.
  const call = (method, where, body) => new Promise((resolve, reject) => {
    const req = http.request(url + where, {method, headers: {'Content-Type': 'application/json'}}, res => {
      const parts = []
      res.on('data', d => parts.push(d))
      res.on('end', () => {
        const text = Buffer.concat(parts).toString('utf8')
        if (res.statusCode !== 200) reject(Error('llama-server HTTP ' + res.statusCode + ' ' + text.slice(0, 200)))
        else try { resolve(JSON.parse(text)) } catch (e) { reject(e) }
      })
      res.on('error', reject)
    })
    req.on('error', reject)
    req.end(body ? JSON.stringify(body) : undefined)
  })
  let loras = null
  /** {refine: id, repair: id} of the adapters the server was started with; none of them is an empty object. */
  async function adapters() {
    if (loras) return loras
    const found = await call('GET', '/lora-adapters')
    loras = {}
    for (const a of found) for (const name of ['refine', 'repair']) if (path.basename(a.path).includes(name)) loras[name] = a.id
    const count = Object.keys(loras).length
    if (count && count !== found.length) throw Error('llama-server has an adapter that is neither refine nor repair: ' + found.map(a => a.path).join(', '))
    if (count === 1) throw Error('llama-server has only one of the two adapters')
    return loras
  }
  /** What the phone would put on for these messages (adapterFor in LocalModel.ets). */
  const turnOf = messages => {
    let user = ''
    for (const m of messages) if (m.role === 'user' && typeof m.content === 'string') user = m.content
    return prompts.describeRequest(messages[0].role === 'system' ? messages[0].content : '', user).turn
  }
  /** `messages` already in the phone's form. {reply, finish, tokens, ms, adapter} or {error}. */
  async function complete(messages, tools, budget, seed) {
    const prompt = qwen.renderQwen35Prompt(messages, tools)
    const n = (await call('POST', '/tokenize', {content: prompt, add_special: false, parse_special: true})).tokens.length
    if (n > CONTEXT) return {reply: '', calls: [], finish: 'error', tokens: {prompt: n, out: 0}, error: 'longer than the context'}
    const have = await adapters(), turn = turnOf(messages), on = Object.keys(have).length && have[turn] !== undefined ? turn : ''
    const body = {prompt, n_predict: Math.min(budget, CONTEXT - n), temperature: 0.2, top_p: 0.95, seed, cache_prompt: true, special: false}
    // Every adapter named, or the server leaves the last request's on.
    if (Object.keys(have).length) body.lora = Object.entries(have).map(([name, id]) => ({id, scale: name === on ? 1 : 0}))
    const got = await call('POST', '/completion', body)
    const parsed = qwen.parseQwen35Reply(got.content, tools)
    return {reply: parsed.toolCalls.length ? parsed.content : got.content, calls: parsed.toolCalls, finish: got.stop_type === 'limit' ? 'length' : 'stop',
      tokens: {prompt: n, out: got.tokens_predicted}, ms: got.timings ? Math.round(got.timings.prompt_ms + got.timings.predicted_ms) : 0, adapter: on}
  }
  /** An AgentHost's askCode: a system prompt with the language and a request, as the app's hole writers make them. */
  const askCode = (language, seed, onAsk = () => {}) => async (system, user, budget) => {
    const messages = withCallHints(signatures.withSignatures(prompts.localMessages([{role: 'system', content: system}, {role: 'user', content: user}], [language], formOnly)))
    const got = await complete(messages, null, budget, seed)
    onAsk(got)
    return got.error || got.finish === 'length' ? null : got.reply
  }
  return {complete, askCode, adapters, turnOf, withCallHints}
}

module.exports = {load, CONTEXT}
