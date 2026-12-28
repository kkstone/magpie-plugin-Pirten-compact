import test from 'node:test'
import assert from 'node:assert/strict'
import { PirtenCompact, _internal } from '../index.mjs'

test('Magpie conversation headers reach the local handoff worker', () => {
  for (const name of ['x-magpie-session', 'x-magpie-subagent', 'x-magpie-parent-subagent']) {
    assert.equal(_internal.cleanHeaders.has(name), true, name)
  }
})

test('chat.headers gives direct OpenCode clients a stable session header', async () => {
  const hooks = await PirtenCompact({}, {})
  const output = { headers: {} }
  await hooks['chat.headers']({
    sessionID: 'session-123',
    model: { providerID: 'pirten-compact' },
  }, output)
  assert.equal(output.headers['x-session-id'], 'session-123')

  const other = { headers: {} }
  await hooks['chat.headers']({
    sessionID: 'session-other',
    model: { providerID: 'other-provider' },
  }, other)
  assert.deepEqual(other.headers, {})
})
