import assert from 'node:assert/strict';
import {writeFile} from 'node:fs/promises';
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||'/opt/google/chrome/chrome',headless:true,
  args:['--no-sandbox','--enable-webgl','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
try{
  const page=await browser.newPage({viewport:{width:1250,height:1200}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(`${process.env.THREE_TEST_URL||'http://127.0.0.1:5181'}/tests/three-court.html`);
  await page.getByRole('combobox',{name:'Court view'}).selectOption('3d');
  await page.waitForFunction(()=>window.threeTest.state().snapshot?.basketClock);
  await page.evaluate(()=>window.threeTest.pause(true));
  const clock=()=>page.evaluate(()=>window.threeTest.state().snapshot.basketClock);
  assert.deepEqual(await clock(),{game:'2:04',shot:'18',period:'REGULATION',running:true});
  assert.equal(await page.locator('.game-clock-digits').first().textContent(),'2:04');
  await page.evaluate(()=>window.threeTest.set('shot'));
  assert.equal((await clock()).game,'2:03');assert.equal((await clock()).shot,'17');
  await page.evaluate(()=>window.threeTest.advance(.1,200));const before=await clock();
  await page.evaluate(()=>window.threeTest.advance(.9,9000));
  assert.deepEqual(await clock(),before,'Animation time must not invent independent clock ticks');
  await page.evaluate(async()=>{
    const s=window.threeTest.fixture('move')[0];s.game_clock_remaining=59;s.shot_clock=4;s.overtime_round=2;s.game_phase='awaiting_inbound';
    await window.threeTest.load([s]);await window.threeTest.advance(1,0);
  });
  assert.deepEqual(await clock(),{game:'0:59',shot:'4',period:'OT 2',running:false});
  assert.equal(await page.locator('.game-clock-digits').first().textContent(),'0:59');
  const png=await page.evaluate(()=>window.threeTest.capture(1,0,960));
  await writeFile('/tmp/bw-basket-clocks.png',Buffer.from(png.split(',')[1],'base64'));
  await page.evaluate(async()=>{
    const s=window.threeTest.fixture('move')[0];s.episode_end_mode='possessions';s.shot_clock=0;
    await window.threeTest.load([s]);await window.threeTest.advance(1,0);
  });
  assert.deepEqual(await clock(),{game:'--:--',shot:'0',period:'GAME',running:false});
  await page.evaluate(async()=>{
    const s=window.threeTest.fixture('move')[0];s.game_clock_remaining=0;s.shot_clock=0;s.done=true;
    await window.threeTest.load([s]);await window.threeTest.advance(1,0);
  });
  assert.deepEqual(await clock(),{game:'0:00',shot:'0',period:'REGULATION',running:false});
  await page.evaluate(()=>window.threeTest.set('move'));
  assert.equal((await clock()).game,'2:03','Seeking back must restore recorded time');
  assert.deepEqual(errors,[]);
  console.log('PASS: basket clocks match scoreboard, remain fixed during animation/pause, replay correctly, handle overtime/zero/possession mode and export');
}finally{await browser.close();}
