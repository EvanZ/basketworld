import test from 'node:test'
import assert from 'node:assert/strict'
import { api } from '../src/api.js'

test('restart sends an idempotent request and returns the new linked run', async () => {
  const previous = globalThis.fetch
  const calls = []
  globalThis.fetch = async (url, options) => {
    calls.push({ url, ...options })
    return { ok: true, json: async () => ({ run: { id: 'new-run', provenance: { restart_of: { run_id: 'old-run' } } } }) }
  }
  try {
    const response = await api.restartRun('old-run', 'request-token')
    assert.equal(calls[0].url, '/api/v1/runs/old-run/restart')
    assert.equal(calls[0].method, 'POST')
    assert.deepEqual(JSON.parse(calls[0].body), { idempotency_key: 'request-token' })
    assert.equal(response.run.id, 'new-run')
    assert.equal(response.run.provenance.restart_of.run_id, 'old-run')
  } finally { globalThis.fetch = previous }
})
