import assert from 'node:assert/strict';
import {writeFile} from 'node:fs/promises';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||'/opt/google/chrome/chrome',headless:true,
  args:['--no-sandbox','--enable-webgl','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
try {
  const page=await browser.newPage({viewport:{width:1250,height:1200}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(`${process.env.THREE_TEST_URL||'http://127.0.0.1:5181'}/tests/three-court.html`);
  await page.getByRole('combobox',{name:'Court view'}).selectOption('3d');
  await page.waitForFunction(()=>window.threeTest.state().snapshot);
  await page.evaluate(async()=>{
    await window.threeTest.pause(true);
    const live=Object.fromEntries(Array.from({length:8},(_,i)=>[i,[.04,.11,.12,.13,.14,.15,.16,.123,.01,.02,.03,.04,.05,.06]]));
    const recorded=structuredClone(live);recorded[0][7]=.789;
    const mask=Object.fromEntries(Array.from({length:8},(_,i)=>[i,Array.from({length:14},(_,a)=>a<7||i===0?1:0)]));
    mask[0][1]=0;mask[0][8]=0;
    window.policyInputs={live,recorded,make:.437,mask};
    await window.threeTest.diagnostics(window.policyInputs);
  });
  const toggle=page.getByRole('button',{name:'Show Policies',exact:true});
  const beforeToggle=await page.evaluate(()=>window.threeTest.state().snapshot.policyLabels);
  assert.equal(beforeToggle.length,1);assert.equal(beforeToggle[0].title,'44%');assert.equal(beforeToggle[0].floor,true);
  await toggle.click();
  const labels=await page.evaluate(()=>window.threeTest.state().snapshot.policyLabels);
  const text=labels.flatMap(l=>l.rows.map(r=>r.text));
  assert.equal(labels.find(l=>l.shoot).title,'Shoot 12.3%');assert.equal(labels.find(l=>l.floor).title,'44%');
  assert.ok(!labels.some(l=>l.key==='direction-0-0'),'Illegal move/pass must be hidden');
  assert.equal(new Set(labels.map(l=>l.playerId)).size,8);
  const overlay=page.locator('.three-policy-canvas');
  assert.match(await overlay.getAttribute('aria-label'),/44%/);
  const hasPixels=()=>overlay.evaluate(canvas=>canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data.some((v,i)=>i%4===3&&v>0));
  assert.equal(await hasPixels(),true);
  await page.locator('.three-court-viewport').screenshot({path:'/tmp/bw-three-policies.png'});
  const body=await page.evaluate(()=>window.threeTest.state().snapshot.physiques[0].body);
  const clickPoint=await overlay.evaluate((canvas,body)=>{
    const labels=canvas._policyLayout,head=labels.find(l=>l.key==='player-0').anchor;
    const a=labels.find(l=>l.key==='direction-0-1').anchor,b=labels.find(l=>l.key==='direction-0-4').anchor;
    const ground=a.map((v,i)=>(v+b[i])/2);
    const fraction=(body.height+.25-body.hipHeight-body.torsoHeight/2)/(body.height+.25-.12);
    return {x:head[0]+(ground[0]-head[0])*fraction,y:head[1]+(ground[1]-head[1])*fraction};
  },body);
  await page.locator('.three-court-canvas').click({position:clickPoint});
  const hiddenPlayer=await page.evaluate(()=>window.threeTest.state().snapshot.policyLabels);
  assert.ok(!hiddenPlayer.some(l=>l.playerId===0&&!l.floor),'Clicking a 3D avatar hides its policies');
  assert.ok(hiddenPlayer.some(l=>l.playerId===0&&l.floor),'Clicking an avatar must preserve its floor FG%');
  await page.locator('.three-court-canvas').click({position:clickPoint});
  assert.ok((await page.evaluate(()=>window.threeTest.state().snapshot.policyLabels)).some(l=>l.playerId===0&&!l.floor),'Clicking again restores its policies');
  const beforeOrbit=await overlay.evaluate(c=>c.toDataURL());
  const box=await page.locator('.three-court-canvas').boundingBox();
  await page.mouse.move(box.x+box.width*.7,box.y+box.height*.7);await page.mouse.down();
  await page.mouse.move(box.x+box.width*.8,box.y+box.height*.65,{steps:8});await page.mouse.up();
  assert.notEqual(await overlay.evaluate(c=>c.toDataURL()),beforeOrbit,'Policy labels must follow camera changes while paused');
  await page.evaluate(()=>window.threeTest.diagnostics({...window.policyInputs,replay:true}));
  assert.ok((await page.evaluate(()=>window.threeTest.state().snapshot.policyLabels)).some(l=>l.shoot&&l.title==='Shoot 78.9%'),'Replay must use recorded policy values');
  const png=await page.evaluate(()=>window.threeTest.capture(.5,500,960));
  await writeFile('/tmp/bw-three-policies-export.png',Buffer.from(png.split(',')[1],'base64'));
  const first=await page.evaluate(()=>window.threeTest.state().snapshot);
  await page.evaluate(async()=>{await window.threeTest.advance(.8,900);await window.threeTest.advance(.5,500);});
  assert.deepEqual(await page.evaluate(()=>window.threeTest.state().snapshot),first);
  await toggle.click();assert.equal(await hasPixels(),false,'FG% is drawn on the 3D court, not the screen overlay');
  const floorOnly=await page.evaluate(()=>window.threeTest.state().snapshot.policyLabels);
  assert.equal(floorOnly.length,1);assert.equal(floorOnly[0].floor,true);
  const decal=await page.evaluate(async()=>{
    const {CourtScene}=await import('/src/three/courtScene.js');
    const {buildTransition}=await import('/src/three/presentation.js');
    const {Vector3}=await import('/node_modules/three/build/three.module.js');
    const canvas=document.createElement('canvas');canvas.style.cssText='width:700px;height:600px';document.body.append(canvas);
    const scene=new CourtScene(canvas);
    try{
      const states=window.threeTest.fixture('shot');scene.setState(buildTransition(states[1],states[0]),{},{});
      scene.policyLabels=[{floor:true,playerId:0,title:'44%'}];const frame=scene.draw(.2);
      const mesh=scene.floorFg;mesh.updateMatrixWorld(true);
      const position=mesh.position.toArray(),rotation=mesh.quaternion.toArray();
      const vertices=mesh.geometry.attributes.position;
      const heights=Array.from({length:vertices.count},(_,i)=>new Vector3().fromBufferAttribute(vertices,i).applyMatrix4(mesh.matrixWorld).y);
      scene.resetCamera(true);
      const sameRotation=JSON.stringify(mesh.quaternion.toArray())===JSON.stringify(rotation);
      const dx=position[0]-frame.poses[0].position[0],dz=position[2]-frame.poses[0].position[2];
      const forward=dx*Math.sin(frame.poses[0].facing)+dz*Math.cos(frame.poses[0].facing);
      // A style update must repaint even if the displayed percentage is unchanged.
      const ctx=mesh.material.map.image.getContext('2d');
      ctx.fillStyle='#153c50';ctx.fillRect(0,0,512,192);mesh.userData.paintKey='previous-style';
      scene.draw(.2);
      const pixels=ctx.getImageData(0,0,512,192).data;let white=0,black=0,oldColor=0;
      for(let i=0;i<pixels.length;i+=4){
        if(pixels[i+3]!==255)continue;
        if(pixels[i]===255&&pixels[i+1]===255&&pixels[i+2]===255)white++;
        if(pixels[i]===0&&pixels[i+1]===0&&pixels[i+2]===0)black++;
        if(pixels[i]===21&&pixels[i+1]===60&&pixels[i+2]===80)oldColor++;
      }
      const visible=mesh.visible;scene.policyLabels=[];scene.draw(.2);
      return {white,black,oldColor,heights,sameRotation,forward,visible,hidden:!mesh.visible,jump:frame.poses[0].jump,depthTest:mesh.material.depthTest,isSprite:!!mesh.isSprite};
    }finally{scene.dispose();canvas.remove();}
  });
  assert.ok(decal.heights.every(y=>Math.abs(y-.058)<1e-8),'All text vertices must lie on the court even while the player jumps');
  assert.ok(decal.jump>0 && decal.forward>.6 && decal.forward<.7);
  assert.ok(decal.sameRotation && decal.depthTest && !decal.isSprite,'Court text must keep world orientation and normal occlusion');
  assert.ok(decal.visible && decal.hidden,'Unavailable FG% must clear the actual court text');
  assert.ok(decal.white>1000&&decal.black>100&&decal.oldColor===0,'Unchanged percentage must repaint white with a black outline after a style change');
  const floorPng=await page.evaluate(()=>window.threeTest.capture(1,600,960));
  await writeFile('/tmp/bw-three-fg-floor.png',Buffer.from(floorPng.split(',')[1],'base64'));
  await page.evaluate(()=>window.threeTest.diagnostics());await toggle.click();
  assert.equal((await page.evaluate(()=>window.threeTest.state().snapshot.policyLabels)).length,0,'Missing diagnostics must not show stale labels or invent zero values');
  assert.equal(await hasPixels(),false);
  assert.deepEqual(errors,[]);
  console.log('PASS: live/replay policy data, make percentage, masks, toggling, paused camera orbit and deterministic capture');
}finally{await browser.close();}
