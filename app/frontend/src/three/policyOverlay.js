// Read-only labels shared by the live 3D view and exported frames.
import { formatPolicyPercent } from '../utils/probabilityFormat.mjs';
const DIRECTIONS = [['E', 1, 0], ['NE', 1, -1], ['NW', 0, -1], ['W', -1, 0], ['SW', -1, 1], ['SE', 0, 1]];
const PASS_COLOR = '#ff70ed';
const SHOOT_COLOR = '#7fffe3';
const probability = value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value))
  ? Math.max(0, Math.min(1, Number(value))) : null;

// Pointer pass slots follow sorted teammate IDs, not compass directions.
// Keep the directional fallback for older recordings, using their saved rules.
export function policyPassReceiver(state, playerId, slot) {
  const team = [state.offense_ids, state.defense_ids, state.team_a_ids, state.team_b_ids]
    .find(ids => ids?.includes(Number(playerId))) || [];
  const teammates = team.filter(id => Number(id) !== Number(playerId)).map(Number).sort((a, b) => a - b).slice(0, 6);
  if (state.pass_mode === 'pointer_targeted') return teammates[slot] ?? null;
  const origin = state.positions[playerId], [, dq, dr] = DIRECTIONS[slot];
  const cart = (q, r) => [Math.sqrt(3) * (q + r / 2), 1.5 * r];
  const direction = cart(dq, dr);
  const threshold = Math.cos(Math.max(1, Math.min(360, state.pass_arc_degrees ?? 60)) * Math.PI / 360) - 1e-9;
  const candidates = teammates.flatMap(id => {
    const pos = state.positions[id];
    if (!pos) return [];
    const q = pos[0] - origin[0], r = pos[1] - origin[1], v = cart(q, r);
    const length = Math.hypot(...v);
    if (!length || (v[0] * direction[0] + v[1] * direction[1]) / (length * Math.hypot(...direction)) < threshold) return [];
    const distance = Math.max(Math.abs(q), Math.abs(r), Math.abs(q + r));
    const value = (1 - (state.pass_steal_probabilities?.[id] ?? 0)) * (state.ep_by_player?.[id] ?? 0);
    return [{ id, distance, value }];
  });
  candidates.sort((a, b) => (state.pass_target_strategy === 'best_ev' && Math.abs(b.value - a.value) > 1e-9 ? b.value - a.value : 0)
    || a.distance - b.distance || a.id - b.id);
  return candidates[0]?.id ?? null;
}

export function buildPolicyLabels({ state, probabilities, visibleIds = [], makeProbability = null, showShotValues = true, names = {}, numbers = {} }) {
  const labels = [], blue = new Set(state?.team_a_ids || state?.user_player_ids || state?.offense_ids || []);
  const holder = state?.ball_holder, make = probability(makeProbability);
  const rebounds = state?.situation_rebounds;
  if (rebounds) {
    const teamName = team => String(state.league_rosters?.teams?.[team]?.name || (team === 'team_a' ? 'Blue' : 'Red')).trim().split(/\s+/).at(-1);
    const offenseTeam = rebounds.offense_team, defenseTeam = offenseTeam === 'team_a' ? 'team_b' : 'team_a';
    labels.push({ key: 'rebound-summary', summary: true, title: '', color: '#ffffff',
      rows: rebounds.available ? [
        { text: `${teamName(offenseTeam)} ORB ${(rebounds.orb_probability * 100).toFixed(1)}%`, color: offenseTeam === 'team_a' ? '#64b6ff' : '#ff8888' },
        { text: `${teamName(defenseTeam)} DRB ${(rebounds.drb_probability * 100).toFixed(1)}%`, color: defenseTeam === 'team_a' ? '#64b6ff' : '#ff8888' },
      ] : [{ text: rebounds.reason, color: '#c5d2de' }], direction: null });
    if (rebounds.available) for (const [id, value] of Object.entries(rebounds.player_probs)) {
      const playerId = Number(id), chance = probability(value);
      if (!state.positions?.[playerId] || chance === null) continue;
      const surname = String(names[playerId] || '').trim().split(/\s+/).at(-1) || `Player ${playerId}`;
      labels.push({ key: `rebound-${playerId}`, rebound: true, playerId,
        title: `#${numbers[playerId] ?? playerId} ${surname}`, color: blue.has(playerId) ? '#64b6ff' : '#ff8888',
        rows: [{ text: `REB ${(chance * 100).toFixed(1)}%`, color: '#ffffff' }], direction: null });
    }
  }
  // FG% belongs to the court, independent of action-policy visibility.
  if (holder !== null && holder !== undefined && state?.positions?.[holder] && make !== null && showShotValues) {
    labels.push({ key: `fg-${holder}`, playerId: Number(holder), title: `${Math.round(make * 100)}%`,
      color: '#ffffff', rows: [], direction: null, floor: true });
  }
  for (const playerId of visibleIds) {
    if (!state?.positions?.[playerId]) continue;
    const probs = probabilities?.[playerId], mask = state.action_mask?.[playerId];
    const allowed = action => !Array.isArray(mask) || mask[action] > 0;
    const number = numbers[playerId] ?? playerId;
    const name = String(names[playerId] || '').trim().split(/\s+/).at(-1) || `Player ${playerId}`;
    const color = blue.has(playerId) ? '#64b6ff' : '#ff8888';
    const rows = [];
    const stay = probability(probs?.[0]);
    if (stay !== null && allowed(0)) rows.push({ text: `Stay ${formatPolicyPercent(stay)}`, color: '#ffffff' });
    if (Number(state.ball_holder) === Number(playerId) && state.ball_holder !== null && showShotValues) {
      const shoot = probability(probs?.[7]);
      if (shoot !== null && allowed(7)) labels.push({ key: `shoot-${playerId}`, playerId, shoot: true,
        title: `Shoot ${formatPolicyPercent(shoot)}`, color: SHOOT_COLOR,
        rows: [], direction: null });
    }
    if (rows.length) labels.push({ key: `player-${playerId}`, playerId, title: `#${number} ${name}`, color, rows, direction: null });
    if (!probs) continue;
    DIRECTIONS.forEach(([direction, q, r], i) => {
      const move = probability(probs[i + 1]), pass = probability(probs[i + 8]);
      if (move !== null && allowed(i + 1)) labels.push({ key: `direction-${playerId}-${i}`, playerId,
        title: `#${number} ${direction} ${formatPolicyPercent(move)}`, color, rows: [], direction: [q, r],
        move: true, moveProbability: move, percentage: formatPolicyPercent(move) });
      if (Number(holder) !== Number(playerId) || holder == null || pass === null || !allowed(i + 8)) return;
      const receiverId = policyPassReceiver(state, playerId, i);
      const receiverName = String(names[receiverId] || '').trim().split(/\s+/).at(-1) || `Player ${receiverId}`;
      labels.push({ key: `pass-${playerId}-${i}`, playerId, receiverId, pass: true,
        title: receiverId === null ? `${direction} · no receiver` : `#${numbers[receiverId] ?? receiverId} ${receiverName}`,
        color: PASS_COLOR, rows: [{ text: `Pass ${formatPolicyPercent(pass)}`, color: '#ffffff' }],
        direction: receiverId === null ? [q, r] : null });
    });
  }
  return labels;
}

const intersection = (a, b) => Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x))
  * Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));

// Keep text in screen pixels so orbiting/zooming cannot make it edge-on or tiny.
// Displace colliding labels and connect them to their original court anchor.
export function layoutPolicyLabels(items, width, height, obstacles = []) {
  const occupied = [...obstacles], placed = [];
  for (const item of [...items].sort((a, b) => Number(Boolean(a.direction)) - Number(Boolean(b.direction)))) {
    const desiredX = item.anchor[0] - item.width / 2, desiredY = item.anchor[1] - item.height - 8;
    let best, bestCost = Infinity;
    for (let ring = 0; ring <= Math.ceil(Math.max(width, height) / 28); ring++) {
      const count = ring ? 12 : 1;
      for (let angle = 0; angle < count; angle++) {
        const theta = angle * Math.PI * 2 / count;
        const x = Math.max(4, Math.min(width - item.width - 4, desiredX + ring * 28 * Math.cos(theta)));
        const y = Math.max(4, Math.min(height - item.height - 4, desiredY + ring * 28 * Math.sin(theta)));
        const box = { x, y, width: item.width, height: item.height };
        const overlap = occupied.reduce((sum, other) => sum + intersection({ x: x - 3, y: y - 3, width: box.width + 6, height: box.height + 6 }, other), 0);
        const cost = overlap * 100 + Math.hypot(x - desiredX, y - desiredY);
        if (cost < bestCost) { bestCost = cost; best = box; }
      }
      if (bestCost < ring * 28) break;
    }
    placed.push({ ...item, ...best }); occupied.push(best);
  }
  return placed;
}

export function paintPolicyOverlay(canvas, labels, project, obstacles, pixelRatio = 1) {
  if (!canvas) return [];
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return [];
  const pixelsWide = Math.round(width * pixelRatio), pixelsHigh = Math.round(height * pixelRatio);
  if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) { canvas.width = pixelsWide; canvas.height = pixelsHigh; }
  const ctx = canvas.getContext('2d');
  ctx.font = '600 12px sans-serif';
  const items = labels.map(label => ({ ...label, anchor: label.summary ? [width / 2, 95] : project(label),
    shotArc: label.shoot ? Array.from({ length: 33 }, (_, i) => project(label, i / 32)) : null,
    passStart: label.pass && label.receiverId !== null ? project(label, 'source') : null,
    passEnd: label.pass && label.receiverId !== null ? project(label, 'target') : null,
    width: Math.max(72, Math.min(220, Math.max(...[label.title, ...label.rows.map(row => row.text)].map(text => ctx.measureText(text).width)) + 14)),
    height: (label.title ? 19 : 6) + label.rows.length * 15,
  })).filter(item => item.anchor && item.anchor.every(Number.isFinite));
  const signature = JSON.stringify([pixelsWide, pixelsHigh, items, obstacles]);
  if (canvas._policySignature === signature) return canvas._policyLayout;
  canvas._policySignature = signature;
  ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0); ctx.clearRect(0, 0, width, height);
  const placed = layoutPolicyLabels(items, width, height, obstacles);
  canvas._policyLayout = placed;
  for (const item of placed) {
    if (!item.shotArc?.every(point => point?.every(Number.isFinite))) continue;
    ctx.globalAlpha = 1; ctx.setLineDash([]); ctx.beginPath();
    item.shotArc.forEach((point, i) => i ? ctx.lineTo(...point) : ctx.moveTo(...point));
    ctx.strokeStyle = '#14121e'; ctx.lineWidth = 5; ctx.stroke();
    ctx.strokeStyle = SHOOT_COLOR; ctx.lineWidth = 2.5; ctx.stroke();
    const [tx, ty] = item.shotArc.at(-1), [sx, sy] = item.shotArc.at(-2);
    const length = Math.hypot(tx - sx, ty - sy);
    if (length < .01) continue;
    const ux = (tx - sx) / length, uy = (ty - sy) / length;
    ctx.beginPath(); ctx.moveTo(tx, ty);
    ctx.lineTo(tx - ux * 10 - uy * 5, ty - uy * 10 + ux * 5);
    ctx.lineTo(tx - ux * 10 + uy * 5, ty - uy * 10 - ux * 5); ctx.closePath();
    ctx.strokeStyle = '#14121e'; ctx.lineWidth = 3; ctx.stroke(); ctx.fillStyle = SHOOT_COLOR; ctx.fill();
  }
  for (const item of placed) {
    if (!item.passStart || !item.passEnd) continue;
    const [sx, sy] = item.passStart, [tx, ty] = item.passEnd;
    const length = Math.hypot(tx - sx, ty - sy);
    if (length < 2) continue;
    const ux = (tx - sx) / length, uy = (ty - sy) / length;
    const inset = Math.min(18, length * .2), ex = tx - ux * inset, ey = ty - uy * inset;
    ctx.globalAlpha = 1;
    ctx.setLineDash([6, 4]); ctx.beginPath(); ctx.moveTo(sx + ux * inset, sy + uy * inset); ctx.lineTo(ex, ey);
    ctx.strokeStyle = '#14121e'; ctx.lineWidth = 5; ctx.stroke();
    ctx.strokeStyle = PASS_COLOR; ctx.lineWidth = 2.5; ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(ex - ux * 10 - uy * 5, ey - uy * 10 + ux * 5);
    ctx.lineTo(ex - ux * 10 + uy * 5, ey - uy * 10 - ux * 5); ctx.closePath();
    ctx.strokeStyle = '#14121e'; ctx.lineWidth = 3; ctx.stroke(); ctx.fillStyle = PASS_COLOR; ctx.fill();
  }
  for (const item of placed) {
    const x = Math.max(item.x, Math.min(item.x + item.width, item.anchor[0]));
    const y = Math.max(item.y, Math.min(item.y + item.height, item.anchor[1]));
    ctx.strokeStyle = item.color; ctx.globalAlpha = .65; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(...item.anchor); ctx.lineTo(x, y); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  for (const item of placed) {
    ctx.fillStyle = '#10202ff2'; ctx.strokeStyle = item.color; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.roundRect(item.x, item.y, item.width, item.height, 4); ctx.fill(); ctx.stroke();
    ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.font = 'bold 11px sans-serif'; ctx.fillStyle = item.color;
    if (item.title) ctx.fillText(item.title, item.x + 7, item.y + 4, item.width - 14);
    ctx.font = '600 12px sans-serif';
    item.rows.forEach((row, i) => { ctx.fillStyle = row.color; ctx.fillText(row.text, item.x + 7, item.y + (item.title ? 18 : 4) + i * 15, item.width - 14); });
  }
  return placed;
}
