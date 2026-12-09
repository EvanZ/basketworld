import * as THREE from 'three';
import { jumbotronValues } from './jumbotron.js';

export function createCourtScoreboard(x, z) {
  const canvas = document.createElement('canvas'); canvas.width = 1024; canvas.height = 256;
  const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(4.2, 1.05),
    new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false, toneMapped: false }));
  mesh.position.set(x, .075, z); mesh.rotation.set(-Math.PI / 2, Math.PI / 2, 0, 'YXZ');
  mesh.renderOrder = 4; mesh.raycast = () => {};
  return { mesh, texture, key: null };
}

export function updateCourtScoreboard(board, state) {
  const value = jumbotronValues(state);
  const key = JSON.stringify([value.blue, value.red, value.blueScore, value.redScore,
    value.game, value.shot, value.shotLabel, value.period]);
  if (board.key === key) return;
  board.key = key;
  const ctx = board.texture.image.getContext('2d');
  ctx.clearRect(0, 0, 1024, 256);
  ctx.fillStyle = 'rgba(5, 18, 30, .88)'; ctx.fillRect(0, 0, 1024, 256);
  ctx.strokeStyle = '#7896a7'; ctx.lineWidth = 5; ctx.strokeRect(3, 3, 1018, 250);
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  for (const [x, name, score, color] of [[175, value.blue, value.blueScore, '#50a9ff'], [849, value.red, value.redScore, '#ff737b']]) {
    ctx.fillStyle = color; ctx.font = 'bold 42px sans-serif'; ctx.fillText(name.toUpperCase(), x, 55, 300);
    ctx.fillStyle = '#fff'; ctx.font = 'bold 112px sans-serif'; ctx.fillText(score, x, 162, 280);
  }
  ctx.fillStyle = '#d6e4ec'; ctx.font = 'bold 26px sans-serif'; ctx.fillText(value.period, 512, 37, 300);
  ctx.fillStyle = '#ffd36b'; ctx.font = 'bold 80px sans-serif'; ctx.fillText(value.game, 512, 105, 310);
  ctx.fillStyle = '#c9d7df'; ctx.font = 'bold 24px sans-serif'; ctx.fillText(value.shotLabel, 476, 202);
  ctx.fillStyle = '#ff675e'; ctx.font = 'bold 58px sans-serif'; ctx.fillText(value.shot, 573, 202, 100);
  board.texture.needsUpdate = true;
}
