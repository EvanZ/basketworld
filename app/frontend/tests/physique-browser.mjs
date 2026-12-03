import assert from 'node:assert/strict';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || '/opt/google/chrome/chrome', headless: true,
  args: ['--no-sandbox','--enable-webgl','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'] });
try {
  const page = await browser.newPage({viewport:{width:1250,height:1200}}), errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  await page.goto(`${process.env.THREE_TEST_URL || 'http://127.0.0.1:5181'}/tests/three-court.html`);
  await page.getByRole('combobox',{name:'Court view'}).selectOption('3d');
  await page.waitForFunction(()=>window.threeTest.state().snapshot?.physiques?.length===8);
  await page.locator('.physical-appearance > summary').click();
  const before = await page.evaluate(()=>window.threeTest.state());
  await page.getByRole('button',{name:'Sample both rosters',exact:true}).click();
  const after = await page.evaluate(()=>window.threeTest.state());
  assert.deepEqual(before.history,after.history,'Sampling must not change players, skills, game state or history');
  before.snapshot.physiques.forEach((p,i)=>assert.notDeepEqual(p,after.snapshot.physiques[i],'Both teams must resample'));
  await page.evaluate(()=>window.threeTest.appendMove());
  assert.deepEqual((await page.evaluate(()=>window.threeTest.state().snapshot)).physiques,after.snapshot.physiques,'Movement must not resample');
  for(const [label,value] of [['Average height (in)','82'],['Height SD (in)','0'],['Build SD (lb)','0'],['Extra reach SD (in)','0']]) await page.getByRole('spinbutton',{name:label,exact:true}).fill(value);
  await page.getByRole('button',{name:'Sample both rosters',exact:true}).click();
  const fixed=await page.evaluate(()=>window.threeTest.state().snapshot.physiques);
  assert.ok(fixed.every(p=>p.height===82 && p.weight===220 && p.wingspan===86));
  assert.equal(await page.evaluate(()=>JSON.parse(localStorage.getItem('basketworld.3d.physique.v1')).heightMean),82);
  await page.locator('.body-proportions summary').click();
  await page.getByRole('spinbutton',{name:'Minimum hip-to-shoulder height (in)',exact:true}).fill('30');
  await page.getByRole('button',{name:'Sample both rosters',exact:true}).click();
  assert.match(await page.getByRole('alert').innerText(),/Could not sample valid proportions/);
  assert.deepEqual(await page.evaluate(()=>window.threeTest.state().snapshot.physiques),fixed,'Failed sampling keeps every existing body');
  await page.getByRole('spinbutton',{name:'Minimum hip-to-shoulder height (in)',exact:true}).fill('18');
  await page.getByRole('spinbutton',{name:'Rebounding: Height correlation',exact:true}).fill('1');
  assert.equal(await page.getByRole('button',{name:'Sample both rosters',exact:true}).isDisabled(),true);
  await page.getByRole('button',{name:'Reset settings',exact:true}).click();
  await page.getByRole('button',{name:'Sample both rosters',exact:true}).click();
  const sampled = await page.evaluate(()=>window.threeTest.state().snapshot.physiques);
  await page.evaluate(async()=>{const states=window.threeTest.fixture('pass');for(const s of states){s.player_episode_skills={0:{rebound:3},1:{rebound:-1}};}await window.threeTest.load(states);});
  const fresh = await page.evaluate(()=>window.threeTest.state().snapshot.physiques);
  assert.notDeepEqual(fresh,sampled,'New random skills must sample automatically');
  await page.evaluate(async()=>{const states=window.threeTest.fixture('move');for(const s of states){s.league_rosters={league_id:'league',player_roster_id:'a',opponent_roster_id:'b',teams:{team_a:{id:'a',name:'Harbor Bay Knights'},team_b:{id:'b',name:'Vista Gold'}},players:Object.fromEntries(s.positions.map((_,i)=>[i,{id:`league-player-${i}`,name:`Player ${i}`}]))};}await window.threeTest.load(states);});
  const league = await page.evaluate(()=>window.threeTest.state().snapshot.physiques);
  assert.notDeepEqual(league,fresh,'Loading league rosters must sample automatically');
  // Check actual meshes and articulated bones, not just the measurement labels.
  const geometry = await page.evaluate(async()=>{
    const {CourtScene}=await import('/src/three/courtScene.js');
    const {BODY_UNIT,bodyMeasurements}=await import('/src/three/physique.js');
    const {Group,Vector3}=await import('/node_modules/three/build/three.module.js');
    const rig=Object.create(CourtScene.prototype);rig.avatars=new Group();rig.geometry=new Map();rig.materials=new Map();rig.softwareGraphics=true;
    const result=[];
    try {
      for(const [height,weight,wingspan] of [[75,190,79],[78,220,82],[78,220,88],[83,260,89]]){
        const sample=bodyMeasurements(height,weight,wingspan);
        const p=rig.createPlayer(0,0,'Test',7,'Harbor',sample),d=p.dimensions;
        const tips=[];let maxBoneError=0;
        for(let side=0;side<2;side++){
          const sign=side?1:-1,arm=p.arms[side];
          for(const offset of [[0,-d.palmReach,0],[0,.7*d.palmReach,.2],[sign*d.palmReach,0,0]]){
            rig.handTo(p,side,arm.shoulder.clone().add(new Vector3(...offset)));
            maxBoneError=Math.max(maxBoneError,Math.abs(arm.upper.scale.y-d.upperArm),Math.abs(arm.fore.scale.y-d.forearm));
          }
          tips.push(arm.hand.position.clone().add(new Vector3(0,d.handLength/2,0).applyQuaternion(arm.hand.quaternion)));
        }
        for(const leg of p.legs) for(const offset of [0,.1,.2]){
          const {joint,end}=rig.solveLimb(leg.hip,new Vector3(leg.hip.x,d.ankleHeight+.05,offset),d.upperLeg,d.lowerLeg,new Vector3(0,0,1));
          maxBoneError=Math.max(maxBoneError,Math.abs(leg.hip.distanceTo(joint)-d.upperLeg),Math.abs(joint.distanceTo(end)-d.lowerLeg));
        }
        result.push({height: p.head.position.y+p.head.children[0].scale.y,expectedHeight:height*BODY_UNIT,
          span:tips[0].distanceTo(tips[1]),expectedSpan:wingspan*BODY_UNIT,maxBoneError,
          scale:p.body.scale.toArray(),head:p.head.children[0].scale.toArray(),torso:p.body.children[0].scale.toArray()});
      }
      return result;
    } finally {rig.clearGroup(rig.avatars);for(const g of rig.geometry.values())g.dispose();for(const m of rig.materials.values())m.dispose();}
  });
  geometry.forEach(p=>{
    assert.ok(Math.abs(p.height-p.expectedHeight)<1e-10,'Mesh crown height matches sampled height');
    assert.ok(Math.abs(p.span-p.expectedSpan)<1e-4,'Extended fingertip span matches sampled wingspan');
    assert.ok(p.maxBoneError<1e-10,'Bending must not stretch bones');
    assert.deepEqual(p.scale,[1,1,1],'No uniform avatar scaling');
    assert.deepEqual(p.head,geometry[0].head,'Head size remains fixed');
  });
  assert.ok(geometry[2].torso[1]<geometry[1].torso[1],'More reach at the same height shortens the actual torso mesh');
  assert.equal(geometry[2].torso[2],geometry[1].torso[2],'Torso depth remains fixed');
  assert.ok(geometry[3].torso[0]>geometry[1].torso[0],'Heavier build widens the actual torso mesh');
  const actions=await page.evaluate(async()=>{
    const saved=JSON.parse(window.threeTest.state().history),frames=[];
    for(const kind of ['move','pass','shot','layup','dunk','block','rebound','steal']){
      await window.threeTest.set(kind);
      for(const t of [.15,.4,.75,1]){
        await window.threeTest.advance(t,t*3000);
        const frame=window.threeTest.state().snapshot;
        frames.push({kind,ball:frame.ball,physiques:frame.physiques});
      }
    }
    await window.threeTest.load(saved);
    return frames;
  });
  for(const frame of actions){assert.ok(frame.ball.every(Number.isFinite),`${frame.kind} ball coordinates`);assert.equal(frame.physiques.length,8);}
  const capture=await page.evaluate(async()=>{await window.threeTest.advance(.4,500);return window.threeTest.state().snapshot;});
  const repeat=await page.evaluate(async()=>{await window.threeTest.advance(.8,900);await window.threeTest.advance(.4,500);return window.threeTest.state().snapshot;});
  assert.deepEqual(capture,repeat,'Capture must preserve physiques and deterministic animation');
  assert.deepEqual(capture.physiques,league);
  assert.equal(await page.getByRole('button',{name:'Sample both rosters',exact:true}).isDisabled(),true);
  const png=await page.evaluate(()=>window.threeTest.capture(.4,500,720));
  assert.ok(png.startsWith('data:image/png;base64,'));
  const fs=await import('node:fs/promises');await fs.writeFile('/tmp/bw-physique-court.png',Buffer.from(png.split(',')[1],'base64'));
  await page.locator('.physical-appearance').screenshot({path:'/tmp/bw-physique-panel.png'});
  await page.locator('.physical-appearance').evaluate(node=>{node.open=false;});
  const collapsed=await page.evaluate(()=>window.threeTest.capture(.4,500,720));
  assert.equal(Buffer.from(png.split(',')[1],'base64').readUInt32BE(20),Buffer.from(collapsed.split(',')[1],'base64').readUInt32BE(20),'Expanded settings must not change video dimensions');
  assert.deepEqual(errors,[]);
  console.log('PASS: physique settings, both-team sampling, state preservation, automatic random/league sampling, and deterministic capture');
} finally { await browser.close(); }
