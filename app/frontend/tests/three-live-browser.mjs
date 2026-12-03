// Run against the isolated /tests/three-court.html Vite fixture. Never steps a game.
// PLAYWRIGHT_MODULE may be an absolute path to an existing Playwright install.
import assert from 'node:assert/strict';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({
  ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {}),
  headless: true,
  args: ['--no-sandbox', '--enable-webgl', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});
try {
  const page = await browser.newPage({ viewport: { width: 1250, height: 1000 } });
  const errors = []; page.on('pageerror', error => errors.push(error.message));
  await page.goto(`${process.env.THREE_TEST_URL || 'http://127.0.0.1:5181'}/tests/three-court.html`);
  await page.getByRole('combobox', { name: 'Court view' }).selectOption('3d');
  await page.waitForFunction(() => window.threeTest.state().snapshot);
  // Warm the renderer so shader compilation is not part of the clock assertion.
  await page.evaluate(async () => { await window.threeTest.set('move'); await window.threeTest.advance(.5); });
  await page.evaluate(() => window.threeTest.live());
  await page.waitForFunction(() => { const t = window.threeTest.state().snapshot.progress; return t > 0 && t < 1; });
  const middle = await page.evaluate(async () => { await window.threeTest.pause(true); return window.threeTest.state().snapshot; });
  assert.ok(middle.progress > 0 && middle.progress < 1, 'Roster updates must not skip the animation');
  await page.waitForTimeout(200);
  assert.deepEqual(await page.evaluate(() => window.threeTest.state().snapshot), middle, 'Paused pose must stay still');
  const interrupted = await page.evaluate(async () => { await window.threeTest.appendMove(); return window.threeTest.state().snapshot; });
  interrupted.poses.forEach((pose, i) => pose.position.forEach((v, k) => assert.ok(Math.abs(v - middle.poses[i].position[k]) < 1e-10, 'An early next step must not teleport the displayed pose')));
  interrupted.ball.forEach((v, k) => assert.ok(Math.abs(v - middle.ball[k]) < 1e-10, 'Dribble phase must not reset at a new step'));
  await page.evaluate(() => window.threeTest.pause(false));
  await page.waitForFunction(() => window.threeTest.state().snapshot.progress === 1);
  const endpoint = await page.evaluate(() => window.threeTest.state().snapshot);
  assert.notDeepEqual(middle.poses[0].position, endpoint.poses[0].position);
  await page.waitForFunction(height => Math.abs(window.threeTest.state().snapshot.ball[1] - height) > .15, endpoint.ball[1]);
  const dribbling = await page.evaluate(() => window.threeTest.state().snapshot);
  assert.equal(dribbling.progress, 1, 'Dribble continues even after the movement finishes');
  assert.deepEqual(dribbling.poses.map(p => p.position), endpoint.poses.map(p => p.position));
  // Capture must ignore live wall time and be deterministic after live playback.
  const captured = await page.evaluate(async () => { await window.threeTest.advance(.4); return window.threeTest.state().snapshot; });
  const repeated = await page.evaluate(async () => { await window.threeTest.advance(.8); await window.threeTest.advance(.4); return window.threeTest.state().snapshot; });
  assert.deepEqual(captured, repeated);
  await page.evaluate(async () => { await window.threeTest.duration(250); await window.threeTest.live(); });
  await page.waitForFunction(() => window.threeTest.state().snapshot.progress === 1);
  for (const action of ['pass', 'shot']) {
    await page.evaluate(action => window.threeTest.set(action), action);
    await page.waitForTimeout(600);
    const beat = await page.evaluate(() => window.threeTest.state().snapshot);
    assert.ok(beat.progress < 1, `${action} must not be compressed into a 250 ms movement step`);
    await page.waitForFunction(() => window.threeTest.state().snapshot.progress === 1);
  }
  assert.deepEqual(errors, []);
  console.log('PASS: live interpolation, pause/resume, continuous dribble, deterministic capture and slower pass/shot beats');
} finally { await browser.close(); }
