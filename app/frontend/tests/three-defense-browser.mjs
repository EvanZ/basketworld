// Isolated renderer checks; never loads or advances the user's game.
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || '/opt/google/chrome/chrome', headless: true,
  args: ['--no-sandbox','--enable-webgl','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'] });
try {
  const page = await browser.newPage({ viewport: { width: 1250, height: 1200 } }), errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`${process.env.THREE_TEST_URL || 'http://127.0.0.1:5181'}/tests/three-court.html`);
  await page.getByRole('combobox', { name: 'Court view' }).selectOption('3d');
  await page.waitForFunction(() => window.threeTest.state().snapshot);
  const result = await page.evaluate(async () => {
    const { CourtScene } = await import('/src/three/courtScene.js');
    const { buildTransition } = await import('/src/three/presentation.js');
    const states = window.threeTest.fixture('shot');
    for (const state of states) {
      state.positions[4] = [0,4]; state.positions[5] = [-1,4]; state.shot_pressure_enabled = true;
      state.box_score={ai:{players:[4,5,6,7].map(player_id=>({player_id,perimeter_contests:0,rim_contests:0}))}};
    }
    states[1].box_score.ai.players[0].perimeter_contests=1;
    states[1].last_action_results.pre_action_positions = structuredClone(states[0].positions);
    const canvas = document.createElement('canvas'); canvas.style.cssText = 'width:900px;height:700px'; document.body.append(canvas);
    const scene = new CourtScene(canvas);
    try {
      scene.setState(buildTransition(states[1],states[0]),{},{});
      scene.draw(.25);
      const defender = scene.players[4], d = defender.dimensions;
      const raised = defender.arms.map(arm => arm.hand.position.y - d.shoulderHeight);
      const other = scene.players[5];
      const unrelated = other.arms.map(arm => arm.hand.position.y - other.dimensions.shoulderHeight);
      scene.setState(buildTransition(states[0],states[0]),{},{});
      let rest, swipe;
      for(let ms=0;ms<7000;ms+=100) {
        const frame=scene.draw(1,{timeMs:ms});
        const sample={ms,amount:frame.poses[4].swipe,hands:defender.arms.map(arm=>arm.hand.position.toArray())};
        if(frame.poses[4].guard>.95 && sample.amount===0) rest=sample;
        if(!swipe || sample.amount>swipe.amount) swipe=sample;
      }
      scene.draw(1,{timeMs:swipe.ms}); const first=defender.arms.map(arm=>arm.hand.position.toArray());
      scene.draw(1,{timeMs:rest.ms});scene.draw(1,{timeMs:swipe.ms});
      const repeat=defender.arms.map(arm=>arm.hand.position.toArray());
      await window.threeTest.load(states);await window.threeTest.advance(.25,1000);
      return {raised,unrelated,rest,swipe,first,repeat,shoulder:d.shoulderHeight,reach:d.palmReach,width:d.shoulderWidth};
    } finally { scene.dispose();canvas.remove(); }
  });
  assert.ok(result.raised.every(y=>y>result.reach*.8),'Both contesting hands must be visibly above shoulders');
  assert.ok(result.unrelated.every(y=>y<0),'Another defender in the eligibility arc must not raise hands without contest credit');
  assert.ok(result.rest.hands.every(p=>Math.abs(p[0])>result.width/2+result.reach*.8),'Guarding arms must extend sideways');
  assert.ok(result.swipe.amount>.7,'A nearby guard must occasionally reach');
  const changes=result.rest.hands.map((p,i)=>Math.hypot(...p.map((v,k)=>v-result.swipe.hands[i][k])));
  assert.ok(changes.filter(x=>x>.1).length===1,'Only one arm swipes; the other stays spread');
  assert.deepEqual(result.first,result.repeat,'Replay/capture time must produce identical arm geometry');
  const capture=await page.evaluate(()=>window.threeTest.capture(.25,1000,960));
  await writeFile('/tmp/bw-defense-contest.png',Buffer.from(capture.split(',')[1],'base64'));
  const guard=await page.evaluate(async()=>{
    const s=JSON.parse(window.threeTest.state().history)[0];await window.threeTest.load([s]);
    return window.threeTest.capture(1,0,960);
  });
  await writeFile('/tmp/bw-defense-guard.png',Buffer.from(guard.split(',')[1],'base64'));
  assert.deepEqual(errors,[]);
  console.log('PASS: raised contest hands, lateral guarding arms, one-arm swipe, deterministic geometry and PNG export');
} finally { await browser.close(); }
