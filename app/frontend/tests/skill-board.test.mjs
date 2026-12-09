import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import * as THREE from 'three';
const source = (await readFile(new URL('../src/three/skillBoard.js', import.meta.url), 'utf8'))
  .replace("import * as THREE from 'three';", '')
  .replace("import { betaPercentile } from './physique.js';", '').replaceAll('export function ', 'function ');
const physique = await readFile(new URL('../src/three/physique.js', import.meta.url), 'utf8');
const { betaPercentile } = await import(`data:text/javascript;base64,${Buffer.from(physique).toString('base64')}`);
const context = vm.createContext({ betaPercentile }); vm.runInContext(source, context);
const state = { team_a_ids: [0], player_episode_skills: { 0: { layup: .7, rebound: 2, rim_protection: 1, passing: 0 } },
  player_skill_distributions: { layup: { type: 'normal', mean: .6, std: .05 }, rebound: { type: 'normal', mean: 0, std: 1 }, passing: { type: 'normal', mean: 0, std: 0 }, rim_protection: { type: 'rim_beta', enabled: true, alpha: 1, beta: 3, maximum: .1, reference: .02 } } };
const groups = context.skillBoardValues(state, 0, { 0: 'Jones' }, { 0: 7 }).groups;
const rows = groups.flatMap(g => g.rows);
assert.ok(Math.abs(rows.find(r => r.key === 'layup').z - 2) < 1e-10);
assert.equal(rows.find(r => r.key === 'rebound').z, 2);
assert.equal(rows.find(r => r.key === 'passing').fixed, true);
assert.equal(rows.find(r => r.key === 'passing').z, null);
assert.equal(rows.find(r => r.key === 'rim_protection').z, null);
assert.equal(rows.find(r => r.key === 'rim_protection').value, 1);
assert.ok(rows.find(r => r.key === 'rim_protection').percentile > .48);
state.player_episode_skills[0].rim_protection = 0;
assert.ok(Math.abs(context.skillBoardValues(state, 0).groups.flatMap(g => g.rows).find(r => r.key === 'rim_protection').percentile - .488) < 1e-6);
state.player_skill_distributions.rim_protection.enabled = false;
assert.equal(context.skillBoardValues(state, 0).groups.flatMap(g => g.rows).find(r => r.key === 'rim_protection').value, null);
assert.equal(context.skillBoardValues(state, 0).groups.flatMap(g => g.rows).find(r => r.key === 'rim_protection').percentile, null);
const text = [];
const canvasContext = { clearRect() {}, fillRect() {}, fillText(value) { text.push(value); } };
const board = { canvas: { getContext: () => canvasContext }, texture: {}, key: null };
state.positions = [[0, 0]];
context.updateSkillBoard(board, state, 0, { 0: 'Jones' }, { 0: 7 });
assert.ok(text.includes('#7 Jones'));
assert.ok(text.includes('70.0%'));
assert.ok(text.includes('2.00'));
assert.equal(board.texture.needsUpdate, true);
context.THREE = THREE;
context.document = { createElement: () => ({ width: 0, height: 0 }) };
const twoSided = context.createSkillBoard(0, 0);
assert.equal(twoSided.mesh.material.side, THREE.FrontSide);
assert.equal(twoSided.mesh.children[0].material.side, THREE.BackSide);
assert.equal(twoSided.backTexture.repeat.x, -1);
assert.equal(twoSided.backTexture.offset.x, 1);
twoSided.mesh.updateMatrixWorld(true);
for (const z of [-5, 5]) {
  const ray = new THREE.Raycaster(new THREE.Vector3(0, 1.75, z), new THREE.Vector3(0, 0, -Math.sign(z)));
  assert.equal(ray.intersectObject(twoSided.mesh, true).length > 0, true, 'Board is clickable from both sides');
}
