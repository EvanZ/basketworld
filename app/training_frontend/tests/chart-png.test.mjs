import test from 'node:test'
import assert from 'node:assert/strict'
import { downloadChartPng } from '../src/chartPng.js'

test('exports a styled chart with title, context and safe filename', async () => {
  const calls = [], urls = [], revoked = [], style = { setProperty(k, v) { calls.push(['style', k, v]) } }
  const clone = { style, setAttribute(k, v) { calls.push(['attribute', k, v]) }, querySelectorAll() { return [] } }
  const svg = { getBoundingClientRect: () => ({ width: 300, height: 82 }), cloneNode: () => clone, querySelectorAll: () => [] }
  const ctx = { fillRect() {}, fillText(...args) { calls.push(['text', ...args]) }, drawImage() { calls.push(['image']) }, measureText: () => ({ width: 40 }) }
  let downloaded
  globalThis.getComputedStyle = () => ({ getPropertyValue: key => key === 'stroke' ? '#43d5ff' : '' })
  globalThis.XMLSerializer = class { serializeToString() { return '<svg />' } }
  globalThis.Image = class { set src(value) { this.onload() } }
  const oldURL = globalThis.URL
  globalThis.URL = { createObjectURL(blob) { urls.push(blob); return `blob:${urls.length}` }, revokeObjectURL(url) { revoked.push(url) } }
  globalThis.document = { body: { appendChild() {} }, createElement(type) {
    if (type === 'canvas') return { getContext: () => ctx, toBlob: callback => callback(new Blob(['png'], { type: 'image/png' })) }
    return { click() { downloaded = this.download }, remove() {} }
  } }
  const oldTimeout = globalThis.setTimeout
  globalThis.setTimeout = fn => fn()
  try {
    await downloadChartPng(svg, { title: 'Points per possession', subtitle: 'Test run', footer: 'Min 1 · Max 2', filename: 'test/jax metric' })
    assert.equal(downloaded, 'test-jax-metric.png')
    assert.ok(calls.some(c => c[0] === 'style' && c[1] === 'stroke' && c[2] === '#43d5ff'))
    assert.ok(calls.some(c => c[0] === 'text' && c[1] === 'Points per possession'))
    assert.ok(calls.some(c => c[0] === 'text' && c[1] === 'Min 1 · Max 2'))
    assert.ok(calls.some(c => c[0] === 'image'))
    assert.equal(urls[1].type, 'image/png')
    assert.deepEqual(revoked.sort(), ['blob:1', 'blob:2'])
    await assert.rejects(downloadChartPng(null), /No graph/)
  } finally { globalThis.URL = oldURL; globalThis.setTimeout = oldTimeout }
})
