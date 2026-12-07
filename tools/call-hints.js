// An intent's call line as the phone writes it now, for examples recorded before it did. find_intent_function used to give every
// intent the line sdk.call("target", [], ...); the app now writes the required parameters in as "name", "<kind>" pairs
// (vera-probe-dynamic's VeraIntentIndex.ets, intentCallHint), for the cloud and the on-device model alike, and no longer
// rewrites the line on the way to the model (LocalCallHints.ets, removed). A recorded result still has the empty list, and its
// description the parameters in prose ("parameters -- name: type ... (required); ..."), written from the same schema the
// phone's line is (VeraIntentRegistry.ets, describeParamHint): this writes the line from the prose, so an example is what the
// phone sends. A line that already has its parameters is left as it is.
'use strict'

const CALL = 'sdk.call('
const DESCRIPTION = 'description'
const PARAMETERS = 'parameters -- '
const REQUIRED = '(required)'
/** A line is one search result's: its description is this near before it at most. */
const REACH = 6000
/** The types describeParamHint writes ('any' when the schema gives none). */
const TYPES = 'string|int|integer|long|float|double|number|boolean|bool|object|array|enum|any'

/** The parameters a description says are required, in its order, each with the type it is written with. */
function requiredParameters(description) {
  const at = description.indexOf(PARAMETERS)
  if (at < 0) return []
  const text = description.substring(at + PARAMETERS.length)
  // "name: type, one of: a b -- words (required); name: ..."; words may hold a semicolon, so a parameter starts where a name
  // and one of the types do.
  const start = new RegExp('(^|; )([A-Za-z_][A-Za-z0-9_.]*): (' + TYPES + ')\\b', 'g')
  const found = []
  for (let m = start.exec(text); m !== null; m = start.exec(text)) found.push({name: m[2], kind: m[3], from: m.index})
  const out = []
  for (let i = 0; i < found.length; i++) {
    const end = i + 1 < found.length ? found[i + 1].from : text.length
    if (text.substring(found[i].from, end).includes(REQUIRED)) out.push(found[i])
  }
  return out
}

/** `text` with the required parameters written into each call line that leaves them out. */
function withCallArguments(text) {
  let out = ''
  let from = 0
  for (;;) {
    const at = text.indexOf(CALL, from)
    if (at < 0) return out + text.substring(from)
    let i = at + CALL.length
    // A result is JSON inside the request, escaped as often as it was nested: the backslashes before a quote.
    const quoteStart = i
    while (i < text.length && text.charAt(i) === '\\') i++
    const quote = text.substring(quoteStart, i + 1)
    const targetEnd = text.charAt(i) === '"' ? text.indexOf(quote + ', []', i + 1) : -1
    if (targetEnd < 0 || targetEnd - i > 300 || text.substring(i + 1, targetEnd).includes('"')) {
      out += text.substring(from, at + CALL.length)
      from = at + CALL.length
      continue
    }
    // The result's own "description" key, with the quotes of its depth: a parameter may be called description too. No escaping
    // at all and the call is in a program, not in a result.
    const depth = quoteStart < i ? (i - quoteStart - 1) / 2 : -1
    const keyQuote = depth >= 0 && Number.isInteger(depth) ? '\\'.repeat(depth) + '"' : ''
    const before = keyQuote.length > 0 ? text.lastIndexOf(keyQuote + DESCRIPTION + keyQuote + ':', at) : -1
    const params = before >= 0 && before >= at - REACH && before >= from - 1 ? requiredParameters(text.substring(before, at)) : []
    const list = targetEnd + quote.length + 2
    out += text.substring(from, list)
    out += '[' + params.map(p => quote + p.name + quote + ', ' + quote + '<' + p.kind + '>' + quote).join(', ') + ']'
    from = list + 2
  }
}

/** The messages with every line in them written out; the same array when none changes. */
function withCallHints(messages) {
  let changed = false
  const out = messages.map(m => {
    if (typeof m.content !== 'string') return m
    const made = withCallArguments(m.content)
    if (made === m.content) return m
    changed = true
    return Object.assign({}, m, {content: made})
  })
  return changed ? out : messages
}

module.exports = {requiredParameters, withCallArguments, withCallHints}
