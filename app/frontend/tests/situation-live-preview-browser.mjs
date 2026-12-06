import assert from 'node:assert/strict';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const origin = 'http://127.0.0.1:5182';
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || '/opt/google/chrome/chrome',
  headless: true, args: ['--no-sandbox', '--enable-webgl', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
try {
  const page = await browser.newPage({ viewport: { width: 1400, height: 1100 } });
  page.setDefaultTimeout(60000);
  const errors = [], commands = [];
  let held = null, holdNext = false, active = 0, maxActive = 0;
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/api/**', async route => {
    const url = new URL(route.request().url());
    if (url.pathname !== '/api/situation') return route.fulfill({ json: {} });
    const body = route.request().postDataJSON(); commands.push(body.command);
    if (body.command === 'preview') { active++; maxActive = Math.max(maxActive, active); }
    const response = await route.fetch({ url: `${origin}${url.pathname}`, timeout: 180000 });
    if (body.command === 'preview' && holdNext) {
      holdNext = false;
      await new Promise(resolve => { held = resolve; });
      held = null;
    }
    await route.fulfill({ response });
    if (body.command === 'preview') active--;
  });
  await page.request.post(`${origin}/test/reset`);
  await page.goto(origin);
  await page.waitForFunction(() => window.situationTest);
  const original = await page.evaluate(() => window.situationTest.state());
  const panel = page.getByRole('region', { name: 'Situation mode' });
  await panel.getByRole('button', { name: 'Situation', exact: true }).click();
  await page.waitForFunction(() => window.situationTest.diagnostics());
  await page.waitForFunction(() => window.situationTest.snapshot()?.policyLabels.some(label => label.rows.some(row => /Shoot/.test(row.text))));
  assert.equal(await page.evaluate(() => window.situationTest.diagnostics().situation.editing), true);
  // Hold an older response while the user makes a second edit.
  holdNext = true;
  await panel.getByLabel('Shot clock', { exact: true }).fill('7');
  await assertEventually(() => held !== null);
  await panel.getByLabel('Shot clock', { exact: true }).fill('8');
  assert.equal(await page.evaluate(() => window.situationTest.diagnostics()), null);
  assert.match(await panel.getByRole('status').innerText(), /Updating policies/);
  held();
  await page.waitForFunction(() => window.situationTest.diagnostics()?.shot_clock === 8);
  assert.equal(maxActive, 1, 'Only one preview may be in flight');
  assert.equal(await page.evaluate(() => window.situationTest.state().shot_clock), original.shot_clock);
  assert.equal(await page.evaluate(() => window.situationTest.history().length), 1);
  // All relevant diagnostics use the edited state before Apply.
  await page.locator('#dev-bottom-tabs').getByRole('button', { name: 'Observation', exact: true }).click();
  await page.waitForFunction(() => window.situationTest.diagnostics()?.obs_tokens);
  assert.ok(await page.getByText('Current Observation Features', { exact: true }).isVisible());
  await panel.getByLabel('Offense').selectOption('1');
  await page.waitForFunction(() => window.situationTest.diagnostics()?.offense_team === 'team_b');
  assert.equal(await page.evaluate(() => window.situationTest.diagnostics().ball_holder), 3);
  await panel.getByLabel('Ball handler').selectOption('4');
  await page.waitForFunction(() => window.situationTest.diagnostics()?.ball_holder === 4);
  // Invalid partial input never commits; correcting it recovers automatically.
  await panel.getByLabel('Shot clock', { exact: true }).fill('0');
  await page.waitForFunction(() => !window.situationTest.updating() && !window.situationTest.diagnostics());
  assert.match(await panel.getByRole('alert').innerText(), /Shot clock/);
  await panel.getByLabel('Shot clock', { exact: true }).fill('9');
  await page.waitForFunction(() => window.situationTest.diagnostics()?.shot_clock === 9);
  // Cancel drains an outstanding preview; its response cannot resurrect a draft.
  holdNext = true;
  await panel.getByLabel('Shot clock', { exact: true }).fill('10');
  await assertEventually(() => held !== null);
  await panel.getByRole('button', { name: 'Cancel', exact: true }).click();
  held();
  await page.waitForFunction(() => !window.situationTest.draft());
  assert.equal(await page.evaluate(() => window.situationTest.diagnostics()), null);
  const restored = await page.evaluate(() => window.situationTest.state());
  for (const key of ['positions', 'shot_clock', 'ball_holder', 'game_clock_remaining', 'player_episode_skills']) assert.deepEqual(restored[key], original[key]);
  assert.ok(!commands.includes('apply'), 'No Apply/Evaluate click is needed for live diagnostics');
  assert.deepEqual(errors, []);
  console.log('PASS: automatic policy overlays and diagnostics, latest-edit response fencing, single-flight previews, invalid-input recovery, role/holder changes, cancel during preview');
} finally { await browser.close(); }
async function assertEventually(predicate) {
  const deadline = Date.now() + 60000;
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error('Timed out waiting for held preview');
    await new Promise(resolve => setTimeout(resolve, 50));
  }
}
