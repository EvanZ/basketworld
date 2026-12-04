// Isolated fixture only: hand poses must remain deterministic for replay/export.
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || '/opt/google/chrome/chrome', headless: true,
  args: ['--no-sandbox', '--enable-webgl', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
try {
  const page = await browser.newPage(), errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`${process.env.THREE_TEST_URL || 'http://127.0.0.1:5181'}/tests/three-court.html`);
  await page.waitForFunction(() => window.threeTest);
  const result = await page.evaluate(async () => {
    const { CourtScene } = await import('/src/three/courtScene.js');
    const { buildTransition } = await import('/src/three/presentation.js');
    const { createHand, poseHand } = await import('/src/three/handRig.js');
    const { Group } = await import('/node_modules/three/build/three.module.js');
    const canvas = document.createElement('canvas'); canvas.style.cssText = 'width:900px;height:700px'; document.body.append(canvas);
    const scene = new CourtScene(canvas);
    try {
      const styles = new Set(); let finite = true;
      const matrices = () => scene.players.flatMap(p => p.arms.flatMap(a => {
        const result = []; a.hand.traverse(n => { if (n.isMesh) result.push([...n.matrixWorld.elements]); }); return result;
      }));
      for (const kind of ['move', 'pass', 'shot', 'block', 'rebound']) {
        const states = window.threeTest.fixture(kind);
        scene.setState(buildTransition(states[1], states[0]));
        for (const t of [.08, .3, .6, .8, 1]) {
          scene.draw(t, { timeMs: t * 3000 });
          for (const p of scene.players) for (const arm of p.arms) styles.add(arm.hand.userData.style);
          finite &&= matrices().flat().every(Number.isFinite);
        }
      }
      const hands = scene.players[0].arms.map(a => a.hand.userData.rig);
      const mirror = hands[0].thumb.base.position.x === -hands[1].thumb.base.position.x;
      const counts = hands.map(h => h.fingers.length);
      scene.draw(.8, { timeMs: 2400 }); const first = matrices();
      scene.draw(.1, { timeMs: 300 }); scene.draw(.8, { timeMs: 2400 }); const repeat = matrices();
      const batches = scene.batches.length, triangles = scene.renderer.info.render.triangles;
      scene.court.visible = scene.avatars.visible = scene.instances.visible = scene.ball.visible = scene.floorFg.visible = false;
      const gallery = new Group(); scene.scene.add(gallery);
      ['relaxed', 'open', 'grip'].forEach((style, i) => {
        const hand = createHand(scene.mesh.bind(scene), gallery, scene.mat('#d8a079'), .2, 0);
        hand.position.x = (i - 1) * .25; poseHand(hand, style);
      });
      Object.assign(scene.camera, { left: -.4, right: .4, top: .15, bottom: -.15, zoom: 1 });
      scene.camera.position.set(.1, .14, 1); scene.camera.lookAt(0, 0, 0); scene.camera.updateProjectionMatrix();
      scene.sun.position.set(-1, 2, 3); scene.sun.target.position.set(0, 0, 0);
      scene.renderer.setPixelRatio(1); scene.renderer.setSize(1000, 375, false); scene.render();
      return { styles: [...styles], finite, mirror, counts, first, repeat, batches, triangles, png: canvas.toDataURL() };
    } finally { scene.dispose(); canvas.remove(); }
  });
  assert.deepEqual(result.styles.sort(), ['grip', 'open', 'relaxed']);
  assert.ok(result.finite); assert.ok(result.mirror); assert.deepEqual(result.counts, [4, 4]);
  assert.deepEqual(result.first, result.repeat, 'Scrubbing back must reproduce every finger transform');
  assert.deepEqual(errors, []);
  await writeFile('/tmp/bw-hand-poses.png', Buffer.from(result.png.split(',')[1], 'base64'));
  console.log('PASS: mirrored thumbs, four fingers, event-driven poses, finite transforms and deterministic capture.',
    { batches: result.batches, triangles: result.triangles });
} finally { await browser.close(); }
