import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const origin = 'http://127.0.0.1:5182';
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || '/opt/google/chrome/chrome',
  headless: true, args: ['--no-sandbox', '--enable-webgl', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
try {
  const page = await browser.newPage({ viewport: { width: 1400, height: 1100 } });
  page.setDefaultTimeout(60000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/api/**', async route => {
    const url = new URL(route.request().url());
    if (['/api/situation', '/api/step', '/api/start_self_play'].includes(url.pathname)) {
      // Never allow a test request to reach the default/live dev server.
      const response = await route.fetch({ url: `${origin}${url.pathname}`, timeout: 180000 });
      await route.fulfill({ response });
    } else await route.fulfill({ json: {} });
  });
  await page.request.post(`${origin}/test/reset`);
  await page.goto(origin);
  await page.waitForFunction(() => window.situationTest);
  const panel = page.getByRole('region', { name: 'Situation mode' });
  const before = await page.evaluate(() => window.situationTest.state());
  await panel.getByRole('button', { name: 'Situation', exact: true }).click();
  await page.waitForFunction(() => window.situationTest.draft());
  await page.waitForFunction(() => window.situationTest.snapshot());
  await page.getByRole('button', { name: 'Overhead', exact: true }).click();
  await page.getByLabel('Jumbotron', { exact: true }).uncheck();
  const physique = await page.evaluate(() => window.situationTest.snapshot().physiques);
  const court = page.locator('.three-court-canvas');
  async function clickPlayer(id) {
    const position = await page.evaluate(async id => {
      const { Vector3 } = await import('/node_modules/three/build/three.module.js');
      const scene = window.situationTestScene, player = scene.players[id];
      const v = player.body.localToWorld(new Vector3(0, player.dimensions.hipHeight + player.dimensions.torsoHeight / 2, 0)).project(scene.camera);
      const rect = scene.canvas.getBoundingClientRect();
      return { x: (v.x + 1) * rect.width / 2, y: (1 - v.y) * rect.height / 2 };
    }, id);
    await court.click({ position });
    assert.equal(await panel.getByLabel('Selected player').inputValue(), String(id), 'Avatar click selects the player');
    const indicator = await page.evaluate(id => {
      const scene = window.situationTestScene, player = scene.players[id], arrow = scene.situationArrow;
      const head = player.head.getWorldPosition(arrow.position.clone());
      return { visible: arrow.visible, id: arrow.userData.playerId, aboveHead: arrow.position.y > head.y,
        followsHead: Math.abs(arrow.position.x - head.x) < 1e-8 && Math.abs(arrow.position.z - head.z) < 1e-8 };
    }, id);
    assert.deepEqual(indicator, { visible: true, id, aboveHead: true, followsHead: true });
  }
  await clickPlayer(1);
  await clickPlayer(2);
  await page.getByRole('button', { name: 'Pan', exact: true }).click();
  await clickPlayer(3);
  const beforeHotUpdate = await page.evaluate(() => window.situationTestScene.camera.position.toArray());
  await page.evaluate(async () => {
    const { CourtScene } = await import('/src/three/courtScene.js');
    const scene = window.situationTestScene;
    // Exercise the same live-scene upgrade path used by Vite, twice to check
    // that old listeners are removed instead of accumulating callbacks.
    window.situationTestHotUpdate(CourtScene);
    window.situationTestHotUpdate(CourtScene);
    if (window.situationTestScene !== scene) throw new Error('Hot update replaced the court');
  });
  assert.deepEqual(await page.evaluate(() => window.situationTestScene.camera.position.toArray()), beforeHotUpdate);
  await clickPlayer(4);
  await panel.getByLabel('Selected player').selectOption('0');
  const point = await page.evaluate(async () => {
    const { Vector3 } = await import('/node_modules/three/build/three.module.js');
    const { axial, courtCells } = await import('/src/three/presentation.js');
    const state = window.situationTest.state(), scene = window.situationTestScene;
    const cell = courtCells(state).map(({q, r}) => [q, r]).find(([q, r]) => q > 1 && r > 1 && !state.positions.some(p => Math.hypot(p[0] - q, p[1] - r) < 2));
    if (!cell) throw new Error('No empty test destination');
    const v = new Vector3(...axial(cell)).project(scene.camera), rect = scene.canvas.getBoundingClientRect();
    return { cell, x: (v.x + 1) * rect.width / 2, y: (1 - v.y) * rect.height / 2 };
  });
  await court.click({ position: { x: point.x, y: point.y } });
  await page.waitForFunction(cell => JSON.stringify(window.situationTest.draft().positions[0]) === JSON.stringify(cell), point.cell);
  const moved = await page.evaluate(() => window.situationTest.draft().positions);
  assert.notDeepEqual(moved, before.positions);
  // A camera drag must never place a player.
  const rect = await court.boundingBox();
  await page.mouse.move(rect.x + 100, rect.y + 100); await page.mouse.down();
  await page.mouse.move(rect.x + 180, rect.y + 130, { steps: 5 }); await page.mouse.up();
  assert.deepEqual(await page.evaluate(() => window.situationTest.draft().positions), moved);
  // Returning a drag to its start is still a camera gesture, not a click.
  const selectedBeforeDrag = await panel.getByLabel('Selected player').inputValue();
  await page.mouse.move(rect.x + 100, rect.y + 100); await page.mouse.down();
  await page.mouse.move(rect.x + 180, rect.y + 130, { steps: 5 });
  await page.mouse.move(rect.x + 100, rect.y + 100, { steps: 5 }); await page.mouse.up();
  assert.deepEqual(await page.evaluate(() => window.situationTest.draft().positions), moved);
  assert.equal(await panel.getByLabel('Selected player').inputValue(), selectedBeforeDrag);
  await page.getByRole('button', { name: 'Orbit', exact: true }).click();
  // Navigation keeps the very same canvas, camera, physique and draft alive.
  await court.evaluate(canvas => { canvas.dataset.testIdentity = 'retained'; });
  const camera = await page.evaluate(() => window.situationTestScene.camera.position.toArray());
  await page.locator('#dev-bottom-tabs').getByRole('button', { name: 'Observation', exact: true }).click();
  await page.locator('#dev-bottom-tabs').getByRole('button', { name: 'Environment', exact: true }).click();
  assert.equal(await court.getAttribute('data-test-identity'), 'retained');
  assert.deepEqual(await page.evaluate(() => window.situationTestScene.camera.position.toArray()), camera);
  assert.deepEqual(await page.evaluate(() => window.situationTest.snapshot().physiques), physique);
  assert.deepEqual(await page.evaluate(() => window.situationTest.draft().positions), moved);
  await panel.getByLabel('Shot clock', { exact: true }).fill('9');
  await panel.getByLabel('Game clock (seconds)', { exact: true }).fill('127');
  await page.screenshot({ path: '/tmp/bw-situation-editor.png' });
  await panel.getByRole('button', { name: 'Apply', exact: true }).click();
  await page.waitForFunction(() => window.situationTest.state().situation.active && !window.situationTest.draft());
  assert.equal(await page.evaluate(() => window.situationTestScene.situationArrow.visible), false, 'Selection arrow clears after Apply');
  const applied = await page.evaluate(() => window.situationTest.state());
  assert.equal(applied.shot_clock, 9); assert.equal(applied.game_clock_remaining, 127);
  assert.deepEqual(applied.positions, moved);
  assert.deepEqual(applied.player_episode_skills, before.player_episode_skills);
  assert.ok(applied.policy_probabilities && applied.action_mask);
  await panel.getByRole('button', { name: 'Step', exact: true }).click();
  await page.waitForFunction(() => window.situationTest.history().length === 2, null, { timeout: 180000 });
  const png = await page.evaluate(() => window.situationTest.capture());
  assert.ok(png.startsWith('data:image/png;base64,'));
  await writeFile('/tmp/bw-situation-export.png', Buffer.from(png.split(',')[1], 'base64'));
  await panel.getByRole('button', { name: 'Reset situation', exact: true }).click();
  await page.waitForFunction(() => window.situationTest.history().length === 1);
  const reset = await page.evaluate(() => window.situationTest.state());
  for (const key of ['positions', 'shot_clock', 'game_clock_remaining', 'ball_holder', 'player_episode_skills', 'box_score']) {
    assert.deepEqual(reset[key], applied[key], key);
  }
  assert.deepEqual(await page.evaluate(() => window.situationTest.snapshot().physiques), physique);
  await panel.getByRole('button', { name: 'Edit', exact: true }).click();
  await page.waitForFunction(() => window.situationTest.draft());
  await panel.getByLabel('Shot clock', { exact: true }).fill('4');
  await panel.getByRole('button', { name: 'Cancel', exact: true }).click();
  await page.waitForFunction(() => !window.situationTest.draft());
  assert.equal(await page.evaluate(() => window.situationTest.state().shot_clock), 9);
  // The re-edit rotated the session token. Inspecting an older recorded frame
  // must not replace that token or lose the current reset point.
  await page.evaluate(state => window.situationTest.replay([state]), applied);
  await panel.getByRole('button', { name: 'Reset situation', exact: true }).click();
  await page.waitForFunction(token => window.situationTest.state().situation.token !== token, applied.situation.token);
  assert.equal(await page.evaluate(() => window.situationTest.state().shot_clock), 9);
  await panel.getByRole('button', { name: 'Play', exact: true }).click();
  await page.waitForFunction(() => window.situationTest.history().length >= 2, null, { timeout: 180000 });
  await panel.getByRole('button', { name: 'Pause', exact: true }).click();
  await panel.getByRole('button', { name: 'Reset situation', exact: true }).click();
  await page.waitForFunction(() => window.situationTest.history().length === 1);
  assert.equal(await page.evaluate(() => window.situationTest.state().shot_clock), 9);
  await panel.getByRole('button', { name: 'Exit', exact: true }).click();
  await page.waitForFunction(() => !window.situationTest.state().situation.active);
  assert.deepEqual(errors, []);
  console.log('PASS: actual App + JAX API; placement, camera gestures, tab persistence, apply, step/play/pause, reset, cancel, exit and 3D export frame');
} finally { await browser.close(); }
