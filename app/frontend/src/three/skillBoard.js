import * as THREE from 'three';
import { betaPercentile } from './physique.js';

const GROUPS = [
  ['SCORING', [['layup', 'Layup'], ['dunk', 'Dunk'], ['three_pt', 'Three'], ['contested_shooting', 'Contested']]],
  ['BALL HANDLING', [['ball_handling', 'Handling'], ['passing', 'Passing']]],
  ['DEFENSE', [['shot_contest', 'Contest'], ['rim_protection', 'Rim protection'], ['steal', 'Steal'], ['pressure', 'Pressure']]],
  ['REBOUNDING', [['rebound', 'Rebound']]],
];
const finite = value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value));
export function skillBoardValues(state, id, names = {}, numbers = {}) {
  const skills = { ...state?.player_shooting_skills?.[id], ...state?.player_episode_skills?.[id] };
  if (!finite(skills.rebound)) skills.rebound = state?.player_rebound_skills?.[id];
  const team = (state?.team_a_ids || []).includes(id) ? 'team_a' : (state?.team_b_ids || []).includes(id) ? 'team_b' : null;
  const name = names[id] || state?.league_rosters?.players?.[id]?.name || `Player ${id}`;
  return { name, number: numbers[id] ?? state?.league_rosters?.players?.[id]?.jersey_number ?? id,
    team: state?.league_rosters?.teams?.[team]?.name || (team === 'team_a' ? 'Team A' : 'Team B'),
    groups: GROUPS.map(([title, entries]) => ({ title, rows: entries.map(([key, label]) => {
      const value = skills[key], dist = state?.player_skill_distributions?.[key];
      const enabled = dist?.enabled !== false;
      const z = enabled && finite(value) && dist?.type === 'normal' && finite(dist.mean) && finite(dist.std) && Number(dist.std) > 0
        ? (Number(value) - Number(dist.mean)) / Number(dist.std) : null;
      let percentile = null;
      if (enabled && finite(value) && dist?.type === 'rim_beta'
          && finite(dist.alpha) && Number(dist.alpha) > 0 && finite(dist.beta) && Number(dist.beta) > 0
          && finite(dist.maximum) && Number(dist.maximum) > 0 && Number(dist.maximum) <= 1
          && finite(dist.reference) && Number(dist.reference) > 0 && Number(dist.reference) < 1) {
        const reference = Number(dist.reference);
        const logit = Number(value) + Math.log(reference / (1 - reference));
        const probability = 1 / (1 + Math.exp(-logit));
        percentile = betaPercentile(probability / Number(dist.maximum), Number(dist.alpha), Number(dist.beta));
      }
      return { key, label, value: finite(value) && enabled ? Number(value) : null, z,
        percentile,
        fixed: dist?.type === 'normal' && finite(dist.std) && Number(dist.std) === 0,
        pct: ['layup', 'dunk', 'three_pt'].includes(key), mean: dist?.type === 'normal' && finite(dist.mean) ? Number(dist.mean) : null };
    }) })) };
}

export function createSkillBoard(x, z) {
  const canvas = document.createElement('canvas'); canvas.width = 1024; canvas.height = 1024;
  const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
  const geometry = new THREE.PlaneGeometry(3.2, 3.2);
  const material = new THREE.MeshBasicMaterial({ map: texture, side: THREE.FrontSide, transparent: true, depthWrite: false, toneMapped: false });
  const mesh = new THREE.Mesh(geometry, material);
  // Use a separate back-facing material with its texture flipped. A transparent
  // double-sided material otherwise exposes mirrored text through the screen.
  const backTexture = texture.clone();
  backTexture.repeat.x = -1; backTexture.offset.x = 1;
  const back = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ map: backTexture, side: THREE.BackSide, transparent: true, depthWrite: false, toneMapped: false }));
  mesh.add(back);
  mesh.position.set(x, 1.75, z);
  const roll = new THREE.Mesh(new THREE.CylinderGeometry(.035, .035, 3.2, 16), new THREE.MeshBasicMaterial({ color: '#59717e' }));
  roll.rotation.z = Math.PI / 2;
  roll.position.set(x, 3.38, z);
  return { mesh, roll, canvas, texture, backTexture, key: null, openness: 1, target: 1, baseY: .15, height: 3.2 };
}
export function updateSkillBoard(board, state, id, names, numbers) {
  if (!board) return;
  const v = !Number.isInteger(id) || id < 0 || id >= (state?.positions?.length || 0)
    ? null : skillBoardValues(state, id, names, numbers), key = JSON.stringify(v);
  if (board.key === key) return;
  board.key = key;
  const c = board.canvas.getContext('2d'); c.clearRect(0, 0, 1024, 1024); c.fillStyle = 'rgba(9, 22, 34, 0.2)'; c.fillRect(0, 0, 1024, 1024);
  c.fillStyle = '#9ed4ea'; c.textAlign = 'left'; c.textBaseline = 'middle'; c.font = 'bold 35px sans-serif'; c.fillText('PLAYER SKILLS', 32, 30);
  c.fillStyle = '#fff'; c.font = 'bold 44px sans-serif'; c.fillText(v ? `#${v.number} ${v.name}` : 'Awaiting ball handler', 32, 78, 950);
  c.font = '29px sans-serif'; c.fillStyle = '#9bb3c1'; c.fillText(v?.team || '', 32, 119, 950);
  let y = 160;
  for (const group of v?.groups || []) {
    c.fillStyle = '#71c3dc'; c.font = 'bold 29px sans-serif'; c.fillText(group.title, 32, y); y += 33;
    for (const row of group.rows) {
      c.font = '30px sans-serif'; c.fillStyle = '#e4edf1'; c.fillText(row.label, 40, y, 350);
      if (row.z !== null || row.percentile !== null) {
        c.fillStyle = '#273c48'; c.fillRect(405, y - 7, 370, 14);
        const relative = row.percentile !== null ? 2 * row.percentile - 1 : row.z / 3;
        const end = 590 + Math.max(-1, Math.min(1, relative)) * 185; c.fillStyle = '#4bbce7'; c.fillRect(Math.min(590, end), y - 7, Math.abs(end - 590), 14);
        c.fillStyle = '#d8e4e9'; c.fillRect(588, y - 12, 3, 24);
      } else if (row.fixed && row.mean !== null) {
        c.fillStyle = '#9bb3c1'; c.font = '24px sans-serif';
        c.fillText(`Mean ${row.pct ? `${(row.mean * 100).toFixed(1)}%` : row.mean.toFixed(2)} · no spread`, 405, y, 365);
        c.font = '30px sans-serif';
      }
      c.textAlign = 'right'; c.fillStyle = '#fff'; c.fillText(row.value === null ? '—' : row.pct ? `${(row.value * 100).toFixed(1)}%` : row.value.toFixed(2), 985, y); c.textAlign = 'left'; y += 40;
    }
    y += 9;
  }
  c.fillStyle = '#9bb3c1'; c.font = '22px sans-serif'; c.fillText('Center: mean, ends: ±3 SD · Rim: percentile (center = median)', 32, 990, 960);
  board.texture.needsUpdate = true;
  if (board.backTexture) board.backTexture.needsUpdate = true;
}
