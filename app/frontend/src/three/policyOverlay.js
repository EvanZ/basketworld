// Read-only labels shared by the live 3D view and exported frames.
const DIRECTIONS = [['E', 1, 0], ['NE', 1, -1], ['NW', 0, -1], ['W', -1, 0], ['SW', -1, 1], ['SE', 0, 1]];
const probability = value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value))
  ? Math.max(0, Math.min(1, Number(value))) : null;

export function buildPolicyLabels({ state, probabilities, visibleIds = [], makeProbability = null, showShotValues = true, names = {}, numbers = {} }) {
  const labels = [], blue = new Set(state?.team_a_ids || state?.user_player_ids || state?.offense_ids || []);
  const holder = state?.ball_holder, make = probability(makeProbability);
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
    if (stay !== null && allowed(0)) rows.push({ text: `Stay ${stay.toFixed(3)}`, color: '#ffffff' });
    if (Number(state.ball_holder) === Number(playerId) && state.ball_holder !== null && showShotValues) {
      const shoot = probability(probs?.[7]);
      if (shoot !== null && allowed(7)) rows.push({ text: `Shoot ${shoot.toFixed(3)}`, color: '#ffffff' });
    }
    if (rows.length) labels.push({ key: `player-${playerId}`, playerId, title: `#${number} ${name}`, color, rows, direction: null });
    if (!probs) continue;
    DIRECTIONS.forEach(([direction, q, r], i) => {
      const move = probability(probs[i + 1]), pass = probability(probs[i + 8]), rows = [];
      if (move !== null && allowed(i + 1)) rows.push({ text: `Move ${move.toFixed(3)}`, color: '#ffffff' });
      if (pass !== null && allowed(i + 8)) rows.push({ text: `Pass ${pass.toFixed(3)}`, color: '#ffda82' });
      if (rows.length) labels.push({ key: `direction-${playerId}-${i}`, playerId, title: `#${number} ${direction}`, color, rows, direction: [q, r] });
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
  const items = labels.map(label => ({ ...label, anchor: project(label),
    width: Math.max(72, Math.min(160, Math.max(...[label.title, ...label.rows.map(row => row.text)].map(text => ctx.measureText(text).width)) + 14)),
    height: 19 + label.rows.length * 15,
  })).filter(item => item.anchor && item.anchor.every(Number.isFinite));
  const signature = JSON.stringify([pixelsWide, pixelsHigh, items, obstacles]);
  if (canvas._policySignature === signature) return canvas._policyLayout;
  canvas._policySignature = signature;
  ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0); ctx.clearRect(0, 0, width, height);
  const placed = layoutPolicyLabels(items, width, height, obstacles);
  canvas._policyLayout = placed;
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
    ctx.fillText(item.title, item.x + 7, item.y + 4, item.width - 14);
    ctx.font = '600 12px sans-serif';
    item.rows.forEach((row, i) => { ctx.fillStyle = row.color; ctx.fillText(row.text, item.x + 7, item.y + 18 + i * 15, item.width - 14); });
  }
  return placed;
}
