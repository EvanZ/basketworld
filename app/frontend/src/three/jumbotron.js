import * as THREE from 'three';
import { basketClockValues, digits } from './basketClock.js';
import { teamDisplayNames } from '../utils/teamIdentity.js';
import { playerSurnameForId } from '../utils/playerIdentity.js';

export function jumbotronValues(state, playerNames = {}) {
  const names = teamDisplayNames(state, { nicknameOnly: true });
  const score = value => Number.isFinite(Number(value)) ? String(Math.max(0, Math.floor(Number(value)))) : '0';
  // Match the scoreboard: the largest active lane counter for each role,
  // assigned to the owning team when possession changes.
  const laneLights = role => {
    const counters = state?.[role === 'offense' ? 'offensive_lane_steps' : 'defensive_lane_steps'];
    const steps = Math.max(0, ...(state?.[`${role}_ids`] || []).map(id => {
      const value = Number(counters?.[id]);
      return Number.isFinite(value) ? Math.trunc(value) : 0;
    }));
    const limit = Math.max(1, Math.trunc(Number(state?.three_second_max_steps)) || 3);
    return Array.from({ length: 3 }, (_, index) => ({
      lit: index < Math.min(steps, 3), violation: steps > limit && index === 2,
    }));
  };
  const userOnOffense = state?.offense_label === 'user';
  const players = (team, ids) => {
    const recorded = state?.box_score?.[team]?.players;
    const rows = Array.isArray(recorded) ? recorded : (ids || []).map(player_id => ({ player_id }));
    const stat = value => value != null && Number.isFinite(Number(value)) ? score(value) : '—';
    return rows.slice().sort((a, b) => Number(a.player_id) - Number(b.player_id)).map(row => {
      const id = row.player_id;
      const name = playerNames[id] || state?.league_rosters?.players?.[id]?.name || playerSurnameForId(id);
      return { id, surname: String(name).trim().split(/\s+/).at(-1),
        pts: stat(row.pts), reb: stat(row.reb), ast: stat(row.ast) };
    });
  };
  return { ...basketClockValues(state), blue: names.player, red: names.ai,
    blueScore: score(state?.user_score), redScore: score(state?.ai_score),
    blueLane: laneLights(userOnOffense ? 'offense' : 'defense'),
    redLane: laneLights(userOnOffense ? 'defense' : 'offense'),
    bluePlayers: players('player', state?.user_player_ids), redPlayers: players('ai', state?.ai_player_ids) };
}

function paintPlayers(canvas, value) {
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#080f1b'; ctx.fillRect(0, 0, 1024, 512);
  ctx.textBaseline = 'middle';
  const maxRows = Math.max(value.bluePlayers.length, value.redPlayers.length, 1);
  const rowHeight = Math.min(82, 350 / maxRows);
  for (const [offset, name, rows, color] of [[0, value.blue, value.bluePlayers, '#007bff'], [512, value.red, value.redPlayers, '#dc3545']]) {
    ctx.fillStyle = color; ctx.fillRect(offset, 0, 512, 80);
    ctx.textAlign = 'center'; ctx.fillStyle = '#ffffff'; ctx.font = 'bold 42px sans-serif';
    ctx.fillText(name.toUpperCase(), offset + 256, 42, 470);
    ctx.fillStyle = '#a8bac9'; ctx.font = 'bold 27px sans-serif';
    ctx.textAlign = 'left'; ctx.fillText('PLAYER', offset + 20, 118);
    ctx.textAlign = 'center';
    for (const [label, x] of [['PTS', 300], ['REB', 380], ['AST', 460]]) ctx.fillText(label, offset + x, 118);
    if (!rows.length) {
      ctx.fillText('Stats unavailable', offset + 256, 300, 460); continue;
    }
    ctx.font = `bold ${Math.min(42, rowHeight * .65)}px sans-serif`;
    rows.forEach((row, i) => {
      const top = 150 + i * rowHeight, y = top + rowHeight / 2;
      ctx.fillStyle = i % 2 ? '#102236' : '#0b192a'; ctx.fillRect(offset + 10, top, 492, rowHeight - 3);
      ctx.fillStyle = '#ffffff'; ctx.textAlign = 'left';
      ctx.fillText(row.surname.toUpperCase(), offset + 20, y, 232);
      ctx.textAlign = 'center';
      for (const [stat, x] of [[row.pts, 300], [row.reb, 380], [row.ast, 460]]) ctx.fillText(stat, offset + x, y, 70);
    });
  }
  ctx.fillStyle = '#274052'; ctx.fillRect(510, 0, 4, 512);
}

function paint(canvas, value) {
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#080f1b'; ctx.fillRect(0, 0, 1024, 512);
  ctx.fillStyle = '#14283c'; ctx.fillRect(0, 0, 1024, 68);
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.font = 'bold 30px sans-serif'; ctx.fillStyle = '#b6d8e9';
  ctx.fillText('B A S K E T W O R L D', 512, 36);
  for (const [x, name, score, color, lights] of [[220, value.blue, value.blueScore, '#007bff', value.blueLane], [804, value.red, value.redScore, '#dc3545', value.redLane]]) {
    ctx.fillStyle = color; ctx.fillRect(x - 190, 84, 380, 9);
    ctx.fillStyle = '#ffffff'; ctx.font = 'bold 47px sans-serif';
    ctx.fillText(name.toUpperCase(), x, 132, 380);
    digits(ctx, score, x - 30, 185, 180, '#ffffff', 292);
    lights.forEach((light, index) => {
      ctx.beginPath(); ctx.arc(x + 160, 218 + index * 56, 15, 0, Math.PI * 2);
      ctx.fillStyle = light.lit ? '#ffffff' : '#152235';
      ctx.strokeStyle = light.lit ? '#ffffff' : '#94a3b8'; ctx.lineWidth = 2;
      ctx.shadowColor = '#ffffff'; ctx.shadowBlur = light.violation ? 18 : light.lit ? 10 : 0;
      ctx.fill(); ctx.stroke(); ctx.shadowBlur = 0;
    });
  }
  ctx.fillStyle = '#274052'; ctx.fillRect(510, 100, 4, 280);
  ctx.fillRect(28, 399, 968, 2);
  ctx.font = 'bold 22px sans-serif'; ctx.fillStyle = '#a8bac9';
  ctx.fillText(value.period, 182, 452, 250);
  digits(ctx, value.game, 500, 419, 64, '#ffd36b', 260);
  ctx.fillStyle = '#a8bac9'; ctx.fillText('SHOT', 746, 452);
  digits(ctx, value.shot, 864, 419, 64, '#ff493b', 130);
}

export function createJumbotron(center) {
  const height = 5, scale = .5;
  const group = new THREE.Group();
  group.position.set(center[0], height, center[2]);
  group.scale.setScalar(scale);
  const metal = new THREE.MeshLambertMaterial({ color: '#182632' });
  const box = (x, y, z, width, height, depth, material = metal) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(width, height, depth), material);
    mesh.position.set(x, y, z); group.add(mesh); return mesh;
  };
  box(0, 0, 0, 5.1, 2.75, 5.1);
  const trim = new THREE.MeshBasicMaterial({ color: '#54859b' });
  box(0, -1.4, 0, 5.3, .12, 5.3, trim);
  box(0, 1.4, 0, 5.3, .12, 5.3, trim);
  // Four cables and a crossbeam give the display a suspended arena fixture.
  for (const x of [-1.8, 1.8]) for (const z of [-1.8, 1.8]) box(x, 2.35, z, .055, 1.9, .055);
  box(0, 3.3, 0, 4, .16, .16); box(0, 3.3, 0, .16, .16, 4);
  const panels = [];
  for (let side = 0; side < 4; side++) {
    const canvas = document.createElement('canvas'); canvas.width = 1024; canvas.height = 512;
    const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
    const material = new THREE.MeshBasicMaterial({ map: texture, toneMapped: false });
    const angle = side * Math.PI / 2;
    const panel = new THREE.Mesh(new THREE.PlaneGeometry(4.9, 2.45), material);
    panel.rotation.y = angle; panel.position.set(Math.sin(angle) * 2.56, 0, Math.cos(angle) * 2.56);
    group.add(panel);
    // Both front/rear (+/-x) faces show both teams; the side faces retain scores.
    panels.push({ texture, kind: side % 2 ? 'players' : 'score', key: null });
  }
  const bounds = [];
  for (const x of [-2.7, 2.7]) for (const z of [-2.7, 2.7]) for (const y of [-1.5, 3.4]) {
    bounds.push(new THREE.Vector3(center[0] + x * scale, height + y * scale, center[2] + z * scale));
  }
  return { group, panels, bounds, values: null };
}

export function updateJumbotron(display, state, playerNames) {
  const values = jumbotronValues(state, playerNames);
  for (const panel of display.panels) {
    const { kind, texture } = panel;
    const { bluePlayers, redPlayers, ...scoreboard } = values;
    const content = kind === 'score' ? scoreboard : [values.blue, values.red, bluePlayers, redPlayers];
    const key = JSON.stringify(content);
    if (key === panel.key) continue;
    if (kind === 'score') paint(texture.image, values);
    else paintPlayers(texture.image, values);
    texture.needsUpdate = true; panel.key = key;
  }
  display.values = values;
}
