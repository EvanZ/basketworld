import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const util = await readFile(new URL('../src/utils/outcomeBanners.js', import.meta.url), 'utf8');
const utilUrl = `data:text/javascript;base64,${Buffer.from(util).toString('base64')}`;
const source = (await readFile(new URL('../src/three/viewportOutcome.js', import.meta.url), 'utf8'))
  .replace('../utils/outcomeBanners.js', utilUrl);
const { viewportOutcomeBanner } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);

test('shot banners name the animated finish for both makes and misses', () => {
  for (const [kind, is_three, label] of [
    ['dunk', false, 'Dunk'], ['layup', false, 'Layup'], ['jump', false, '2PT'], ['jump', true, '3PT'],
  ]) {
    for (const success of [true, false]) {
      const plan = { shot: { kind, is_three, success, shooter: 0 } };
      assert.equal(viewportOutcomeBanner(plan, .52).text, `${success ? 'Made' : 'Missed'} ${label}`);
    }
  }
});

test('shot result appears at contact, then rebound appears at possession', () => {
  const plan = { shot: { shooter: 1, is_three: true, success: false }, rebound: { winner: 3 },
    state: { last_action_results: { rebound: { winner: 3, defensive: true } } } };
  assert.equal(viewportOutcomeBanner(plan, .51), null);
  assert.deepEqual(viewportOutcomeBanner(plan, .52), { kind: 'missed', text: 'Missed 3PT', playerId: 1 });
  assert.equal(viewportOutcomeBanner(plan, .75).kind, 'missed');
  assert.equal(viewportOutcomeBanner(plan, .76).kind, 'rebound');
  assert.equal(viewportOutcomeBanner(plan, .76).playerId, 3);
});

test('made shots, blocks, steals and standalone rebounds wait for their event', () => {
  const made = { shot: { shooter: 0, success: true }, state: {} };
  assert.equal(viewportOutcomeBanner(made, .51), null);
  assert.equal(viewportOutcomeBanner(made, .52).kind, 'made');
  const blocked = { shot: { shooter: 0, blocked: true, blocker: 4 }, state: {} };
  assert.equal(viewportOutcomeBanner(blocked, .52).playerId, 4);
  const steal = { pass: { stolen: true }, state: { last_action_results: { turnovers: [{ reason: 'steal', stolen_by: 4 }] } } };
  assert.equal(viewportOutcomeBanner(steal, .69), null);
  assert.equal(viewportOutcomeBanner(steal, .7).kind, 'steal');
  const rebound = { rebound: { winner: 4 }, state: { last_action_results: { rebound: { winner: 4 } } } };
  assert.equal(viewportOutcomeBanner(rebound, .59), null);
  assert.equal(viewportOutcomeBanner(rebound, .6).kind, 'rebound');
});

test('successful checks and clearances wait until the relevant movement finishes', () => {
  const check = { checkStart: {}, state: { last_action_results: { checks: [{ completed: true, pickup_player: 2 }] } } };
  assert.equal(viewportOutcomeBanner(check, .69), null);
  assert.deepEqual(viewportOutcomeBanner(check, .7), { kind: 'check', text: 'Ball checked', playerId: 2 });
  const failed = { checkStart: {}, state: { last_action_results: { checks: [{ completed: false, violation: true }] } } };
  assert.equal(viewportOutcomeBanner(failed, 1), null);
  const clear = { state: { last_action_results: { clearance: { achieved: true } } } };
  assert.equal(viewportOutcomeBanner(clear, .84), null);
  assert.equal(viewportOutcomeBanner(clear, .85).text, 'Ball cleared');
});
