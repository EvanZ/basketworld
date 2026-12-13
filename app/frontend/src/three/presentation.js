// Pure presentation math. No environment RNG, policy calls, or inferred outcomes.
export const HEX_RADIUS = 0.55;
export const DEFAULT_3D_STEP_DURATION_MS = 1500;
export const clamp = (v, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
export const smooth = (v) => { const t = clamp(v); return t * t * (3 - 2 * t); };
export const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
export const axial = ([q, r]) => [HEX_RADIUS * Math.sqrt(3) * (q + r / 2), 0, HEX_RADIUS * 1.5 * r];
export const angleDelta = (a, b) => Math.atan2(Math.sin(b - a), Math.cos(b - a));
const heading = (a, b) => Math.atan2(b[0] - a[0], b[2] - a[2]);
const distance = (a, b) => Math.hypot(a[0] - b[0], a[2] - b[2]);
const id = (value, n) => value !== null && value !== undefined && Number.isInteger(Number(value)) && Number(value) >= 0 && Number(value) < n ? Number(value) : null;
const point = (value) => Array.isArray(value) && value.length >= 2 && value.slice(0, 2).every(Number.isFinite);
const hexDistance = (a, b) => Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]), Math.abs(a[0] - b[0] + a[1] - b[1]));

function checkReferee(state, n) {
  if (!['check_setup', 'awaiting_check'].includes(state?.game_phase) || id(state.ball_holder, n) !== null) return null;
  const checkPosition = state.check_position || state.ball_position;
  if (!point(checkPosition)) return null;
  const ball = axial(checkPosition), basket = axial(state.basket_position || [0, 0]);
  const facing = heading(ball, basket);
  const position = [ball[0] - Math.sin(facing) * .42, 0, ball[2] - Math.cos(facing) * .42];
  ball[1] = 1.18;
  return { position, facing, ball };
}

// Legacy replay fallback: pick ONE strongest defender within the kernel's
// eligibility geometry. Modern snapshots use recorded box-score attribution.
export function shotContestDefenders(state, positions, shooter, defense) {
  const origin = positions?.[shooter], basket = state?.basket_position;
  if (!point(origin) || !point(basket)) return [];
  const toBasket = hexDistance(origin, basket);
  const rim = Boolean(state.shot_defense_parameters?.rim_protection_enabled) && toBasket <= 1;
  if (!rim && !state.shot_pressure_enabled) return [];
  const a = axial(origin), b = axial(basket), length = distance(a, b);
  const threshold = Math.cos(Number(state.shot_pressure_arc_degrees ?? 60) * Math.PI / 360);
  let best = null, bestScore = 0;
  for (const player of [...defense].sort((a, b) => a - b)) {
    const p = positions[player];
    if (!point(p)) continue;
    const hexes = hexDistance(origin, p);
    const d = axial(p), span = distance(a, d);
    const cosine = span && length ? ((d[0] - a[0]) * (b[0] - a[0]) + (d[2] - a[2]) * (b[2] - a[2])) / (span * length) : 0;
    if (rim ? hexes !== 1 : !(span > 0 && hexes <= toBasket && cosine >= threshold)) continue;
    const params = state.shot_defense_parameters || {};
    const base = clamp(rim ? Number(params.rim_protection_contest_base ?? .25)
      : Number(state.shot_pressure_max ?? .5) * Math.exp(-Number(state.shot_pressure_lambda ?? 1) * (hexes - 1))
        * ((cosine - threshold) / Math.max(1e-9, 1 - threshold)) ** 2);
    const skill = Number(state.player_episode_skills?.[player]?.[rim ? 'rim_protection' : 'shot_contest'] ?? 0);
    const weight = Number(rim ? params.rim_protection_contest_effect_weight ?? .5 : state.shot_contest_skill_effect_weight ?? 0);
    const score = base > 0 && base < 1 && weight > 0
      ? 1 / (1 + Math.exp(-(Math.log(base / (1 - base)) + weight * skill))) : base;
    if (score > bestScore) { best = player; bestScore = score; }
  }
  return best === null ? [] : [best];
}

function creditedShotDefenders(previous, state, defense) {
  const rows = snapshot => Object.values(snapshot?.box_score || {}).flatMap(team => team?.players || []);
  const before = new Map(rows(previous).map(row => [Number(row.player_id), row]));
  const after = new Map(rows(state).map(row => [Number(row.player_id), row]));
  const stats = ['perimeter_contests', 'rim_contests'];
  if (!defense.length || !defense.every(player => stats.every(stat =>
    Number.isFinite(before.get(player)?.[stat]) && Number.isFinite(after.get(player)?.[stat])))) return null;
  // A shot has one credited contest defender, including a recorded tie-break.
  // No increment means no actual contest; do not replace that with a guess.
  const player = defense.find(player => stats.some(stat => after.get(player)[stat] > before.get(player)[stat]));
  return player === undefined ? [] : [player];
}

// Action beats need time to read independently of the movement-speed slider.
// These durations are shared by the live clock and exported timelines.
export function transitionDurationMs(state, baseDuration = DEFAULT_3D_STEP_DURATION_MS) {
  const base = Math.max(120, Number(baseDuration) || 120);
  const results = state?.last_action_results || {};
  if (results.rebound || results.rebounds?.length) return Math.max(base, 3200);
  const shot = Object.values(results.shots || {})[0];
  if (shot) return Math.max(base, 2200 + 140 * clamp(Number(shot.distance) || 0, 0, 8));
  const pass = Object.entries(results.passes || {}).find(([, value]) => value.success);
  const steal = results.turnovers?.find(value => value.reason === 'steal');
  if (pass || steal) {
    const positions = results.pre_action_positions || state?.positions || [];
    const from = positions[pass ? Number(pass[0]) : steal.player_id];
    const to = positions[pass ? pass[1].target : steal.stolen_by];
    const hexes = point(from) && point(to)
      ? Math.max(Math.abs(from[0] - to[0]), Math.abs(from[1] - to[1]), Math.abs(from[0] - to[0] + from[1] - to[1])) : 0;
    return Math.max(base, 1200 + 100 * Math.min(10, hexes));
  }
  return base;
}

export function cosmeticSeed(value) {
  let hash = 2166136261;
  for (const char of String(value)) hash = Math.imul(hash ^ char.charCodeAt(0), 16777619);
  return hash >>> 0;
}

export function courtCells(state) {
  const cells = [];
  for (let r = 0; r < (state.court_height || 1); r++) {
    for (let c = 0; c < (state.court_width || 1); c++) {
      const q = c - ((r - (r & 1)) >> 1);
      cells.push({ q, r, position: axial([q, r]) });
    }
  }
  return cells;
}

// Keep nearby visual assignments unless another opponent is substantially closer.
// They are animation hints, never claims about the policy's defensive assignment.
export function defensiveAssignments(positions, offense, defense, previous = {}) {
  const available = new Set(offense);
  const result = {};
  for (const defender of defense) {
    const old = previous[defender];
    const nearest = Math.min(...offense.map((p) => distance(positions[defender], positions[p])));
    if (available.has(old) && distance(positions[defender], positions[old]) <= nearest + 1.25) {
      result[defender] = old;
      available.delete(old);
    }
  }
  const pairs = defense.filter((p) => result[p] === undefined).flatMap((d) =>
    [...available].map((o) => ({ d, o, cost: distance(positions[d], positions[o]) })))
    .sort((a, b) => a.cost - b.cost || a.d - b.d || a.o - b.o);
  for (const { d, o } of pairs) {
    if (result[d] === undefined && available.has(o)) { result[d] = o; available.delete(o); }
  }
  return result;
}

export function gaitForVelocity(velocity, facing) {
  const forward = velocity[0] * Math.sin(facing) + velocity[2] * Math.cos(facing);
  const lateral = velocity[0] * Math.cos(facing) - velocity[2] * Math.sin(facing);
  if (Math.hypot(forward, lateral) < 0.001) return { kind: 'idle', forward: 0, lateral: 0 };
  const angle = Math.abs(Math.atan2(lateral, forward));
  return { kind: angle < Math.PI / 4 ? 'forward' : angle > 3 * Math.PI / 4 ? 'backward' : 'shuffle', forward, lateral };
}

function stepFeet(velocity, progress, startFacing, turn) {
  const travel = Math.hypot(velocity[0], velocity[2]);
  const facing = startFacing + turn * progress;
  if ((!travel && !turn) || progress >= 1) return [[0, 0, 0, facing], [0, 0, 0, facing]];

  // Limit each pair to one hex and a quarter turn so the legs never cross
  // through a half turn while one shoe is planted.
  const pairs = Math.max(1, Math.ceil((travel - .00001) / (HEX_RADIUS * Math.sqrt(3))),
    Math.ceil(Math.abs(turn) / (Math.PI / 2)));
  const pair = Math.floor(progress * pairs);
  const phase = progress * pairs - pair;
  const gait = gaitForVelocity(velocity, startFacing + turn);
  // The body faces local +Z, so its right foot is on local -X.
  const lead = (gait.kind === 'idle' ? turn > 0 : gait.kind === 'shuffle' && gait.lateral > 0) ? 1 : 0;
  // A small stationary adjustment only needs the heel to lift slightly.
  const lift = travel ? .16 : .10 * Math.min(1, Math.abs(turn) / pairs / (Math.PI / 3));
  return [0, 1].map(side => {
    const swing = clamp(2 * phase - (side === lead ? 0 : 1));
    const footProgress = (pair + smooth(swing)) / pairs;
    const offset = footProgress - progress;
    return [velocity[0] * offset, lift * 4 * swing * (1 - swing), velocity[2] * offset,
      startFacing + turn * footProgress];
  });
}

export function buildTransition(state, previous, prior = null, index = 0) {
  const end = (state?.positions || []).map((p) => point(p) ? axial(p) : [0, 0, 0]);
  const n = end.length;
  const results = state?.last_action_results || {};
  const source = results.pre_action_positions || previous?.positions || state?.positions || [];
  const start = end.map((p, i) => point(source[i]) ? axial(source[i]) : p);
  const holder = id(Object.hasOwn(results, 'pre_action_ball_holder') ? results.pre_action_ball_holder
    : previous ? previous.ball_holder : state?.ball_holder, n);
  const nextHolder = id(state?.ball_holder, n);
  const basket = axial(point(state?.basket_position) ? state.basket_position : [0, 0]);
  const checkStart = checkReferee(previous || state, n), checkEnd = checkReferee(state, n);
  const loosePosition = (s) => {
    const p = s?.ball_position || (['check_setup', 'awaiting_check'].includes(s?.game_phase) ? s?.check_position : null);
    const value = point(p) ? axial(p) : [...basket]; value[1] = .17; return value;
  };
  const offense = (previous?.offense_ids || state?.offense_ids || []).map(Number).filter((p) => id(p, n) !== null);
  const defense = Array.from({ length: n }, (_, i) => i).filter((i) => !offense.includes(i));
  const assignments = defensiveAssignments(start, offense, defense, prior?.assignments);
  const shotEntry = Object.entries(results.shots || {}).find(([p]) => id(p, n) !== null);
  const shot = shotEntry ? { ...shotEntry[1], shooter: Number(shotEntry[0]) } : null;
  if (shot) {
    shot.blocker = id(shot.blocker_id, n);
    shot.kind = shot.is_dunk ? 'dunk' : !shot.is_three && Number(shot.distance) <= 1 ? 'layup' : 'jump';
    shot.contesters = shot.blocked && shot.blocker !== null ? [shot.blocker]
      : creditedShotDefenders(previous, state, defense)
        ?? shotContestDefenders({ ...previous, ...state }, source, shot.shooter, defense);
  }
  const rawRebound = results.rebound || results.rebounds?.[0];
  const rebound = rawRebound ? { ...rawRebound, winner: id(rawRebound.winner ?? rawRebound.winner_player_id ?? rawRebound.player_id, n) } : null;
  const passEntry = Object.entries(results.passes || {}).find(([p, value]) => id(p, n) !== null && value.success && id(value.target, n) !== null);
  const steal = results.turnovers?.find((t) => t.reason === 'steal' && id(t.player_id, n) !== null && id(t.stolen_by, n) !== null);
  const pass = passEntry ? { from: Number(passEntry[0]), to: Number(passEntry[1].target), stolen: false }
    : steal ? { from: Number(steal.player_id), to: Number(steal.stolen_by), stolen: true } : null;
  const key = JSON.stringify([state?.replay_session_id, index, state?.step_count, state?.game_clock_remaining,
    shot?.shooter, shot?.success, shot?.blocker, rebound?.winner, pass, state?.positions]);
  if (pass) pass.style = cosmeticSeed(key) % 2 ? 'bounce' : 'chest';
  const facing = start.map((position, i) => {
    const travel = distance(position, end[i]);
    let target = holder !== null ? start[holder] : basket;
    if (defense.includes(i)) {
      if (shot?.contesters.includes(i)) target = start[shot.shooter];
      else if (travel > 2.7) target = end[i];
      else if (holder !== null && distance(position, start[holder]) < 2.6) target = start[holder];
      else if (assignments[i] !== undefined) target = mix(start[assignments[i]], target, 0.35);
    } else if (i === holder || i === shot?.shooter) target = basket;
    else if (travel > 0.08) target = end[i];
    return distance(position, target) < 0.05 ? (prior?.facing[i] ?? 0) : heading(position, target);
  });
  return { state, index, start, end, basket, checkStart, checkEnd,
    looseStart: checkStart?.ball || loosePosition(previous || state), looseEnd: checkEnd?.ball || loosePosition(state), holder, nextHolder, offense, defense, assignments, shot, rebound, pass,
    facing, startFacing: facing.map((v, i) => prior?.facing[i] ?? v), key,
    // The backend records a check entry on every setup and pickup step.
    // Reserve late repositioning for restarts so players can walk to the check.
    reset: Boolean(shot?.success || results.inbounds?.length || results.checks?.some(check => check.violation)
      || results.turnovers?.some((t) => t.reason !== 'steal')) };
}

// Shared normalized timeline for live rendering, replay, PNG, GIF and MP4.
// Endpoint 1 always returns the exact authoritative positions and ball holder.
export function sampleTransition(plan, progress, physiques = []) {
  const t = clamp(progress);
  const { shot, rebound, pass } = plan;
  const poses = plan.end.map((end, i) => {
    let moveStart = 0, moveDuration = .85;
    if (plan.reset) { moveStart = .84; moveDuration = .16; }
    else if (shot?.shooter === i || shot?.blocker === i) { moveStart = .56; moveDuration = .44; }
    else if (rebound?.winner === i) { moveStart = .4; moveDuration = .36; }
    const move = smooth((t - moveStart) / moveDuration);
    const position = mix(plan.start[i], end, move);
    const velocity = end.map((v, k) => v - plan.start[i][k]);
    const startFacing = plan.startFacing[i];
    const turn = angleDelta(startFacing, plan.facing[i]);
    const walking = velocity[0] !== 0 || velocity[2] !== 0;
    // Walk through a turn on ordinary moves. When an event delays the walk,
    // finish the pivot first, then step away with both feet facing the new tile.
    const turnWhileWalking = walking && moveStart === 0;
    const pivotDuration = Math.min(walking && moveStart > 0 ? moveStart : 1, .35 + .5 * Math.abs(turn) / Math.PI);
    const turnProgress = turnWhileWalking ? move : smooth(t / pivotDuration);
    const facing = startFacing + turn * turnProgress;
    let feet;
    if (turnWhileWalking) feet = stepFeet(velocity, move, startFacing, turn);
    else if (walking && t >= moveStart) feet = stepFeet(velocity, move, facing, 0);
    else feet = stepFeet([0, 0, 0], turnProgress, startFacing, turn);
    return { position, facing, feet,
      jump: 0, gesture: null, defender: plan.defense.includes(i) };
  });
  let attachment = plan.holder;
  let ball = attachment !== null ? [...poses[attachment].position] : [...plan.looseStart];
  if (attachment !== null) ball[1] = 0.9;
  let phase = 'move';
  const handPoint = (p, height = 1.05) => {
    const body = physiques[p]?.body;
    const forward = body ? (height > 1.5 ? .12 : body.forwardReach) : .42;
    const y = body ? (height > 1.5 ? body.raisedHeight : body.chestHeight) : height;
    const v = [...poses[p].position]; v[0] += Math.sin(poses[p].facing) * forward; v[2] += Math.cos(poses[p].facing) * forward; v[1] += y + poses[p].jump; return v;
  };
  if (shot) {
    for (const player of shot.contesters) {
      poses[player].contest = smooth(t / .13) * (1 - smooth((t - .48) / .18));
    }
    const shooter = poses[shot.shooter];
    shooter.jump = Math.sin(Math.PI * clamp(t / (shot.kind === 'dunk' ? 0.84 : 0.56))) * (shot.kind === 'dunk' ? 0.95 : 0.48);
    shooter.gesture = t < (shot.kind === 'dunk' ? 0.75 : 0.56) ? shot.kind : null;
    const release = mix(plan.start[shot.shooter], plan.basket, shot.kind === 'dunk' ? 0.18 : 0.04);
    const shooterBody = physiques[shot.shooter]?.body;
    release[1] = shot.kind === 'dunk' ? 2.45 : (shooterBody?.raisedHeight ?? 2.1);
    if (shooterBody && shot.kind !== 'dunk') {
      // Release from this skeleton's raised hand, with the jump evaluated at
      // the release beat so the destination does not move during ball flight.
      release[0] = plan.start[shot.shooter][0] + Math.sin(plan.facing[shot.shooter]) * .12;
      release[2] = plan.start[shot.shooter][2] + Math.cos(plan.facing[shot.shooter]) * .12;
      release[1] += Math.sin(Math.PI * .22 / .56) * .48;
    }
    const rim = [...plan.basket]; rim[1] = 2.65;
    const closeFinish = !shot.blocked && (shot.kind === 'layup' || shot.kind === 'dunk');
    if (closeFinish) {
      // Bring the ball up beside the rim before guiding it down into the hoop.
      // A shooter can occupy the basket hex, so a simple interpolation from
      // their hand to the rim otherwise takes the ball up through the net.
      let dx = release[0] - rim[0], dz = release[2] - rim[2];
      let distance = Math.hypot(dx, dz);
      if (distance < .48) {
        if (distance < .001) { dx = -Math.sin(plan.facing[shot.shooter]); dz = -Math.cos(plan.facing[shot.shooter]); distance = Math.hypot(dx, dz) || 1; }
        release[0] = rim[0] + dx / distance * .48;
        release[2] = rim[2] + dz / distance * .48;
      }
      release[1] = Math.max(release[1], rim[1] + .22);
    }
    if (shot.blocked && shot.blocker !== null) {
      poses[shot.blocker].jump = Math.sin(Math.PI * clamp((t - 0.12) / 0.48)) * 0.65;
      poses[shot.blocker].gesture = t >= 0.12 && t < 0.6 ? 'block' : null;
    }
    const contact = shot.blocked && shot.blocker !== null ? handPoint(shot.blocker, 2.05) : rim;
    attachment = null;
    if (t < 0.22) {
      const hand = handPoint(shot.shooter);
      if (closeFinish) {
        const dx = hand[0] - rim[0], dz = hand[2] - rim[2], d = Math.hypot(dx, dz);
        if (d < .48) { hand[0] = release[0]; hand[2] = release[2]; }
      }
      ball = mix(hand, release, smooth(t / 0.22)); phase = 'release';
    }
    else if (t < 0.52) {
      const flight = (t - 0.22) / 0.3;
      ball = mix(release, contact, flight);
      ball[1] += Math.sin(Math.PI * flight) * (shot.kind === 'jump' ? 1.6 : closeFinish ? .55 : .2);
      phase = shot.blocked ? 'block' : 'shot';
    } else if (rebound?.winner !== null && rebound?.winner !== undefined) {
      const winner = poses[rebound.winner];
      winner.jump = Math.sin(Math.PI * clamp((t - 0.61) / 0.29)) * 0.55;
      winner.gesture = t < 0.9 ? 'rebound' : null;
      const catchPoint = handPoint(rebound.winner, 1.7);
      if (point(rebound.target)) {
        const target = axial(rebound.target); target[1] = 0.18;
        const descending = t < .64;
        const u = clamp(descending ? (t - .52) / .12 : (t - .64) / .12);
        ball = mix(descending ? contact : target, descending ? target : catchPoint, u);
        ball[1] += Math.sin(Math.PI * u) * .3;
      } else {
        const u = clamp((t - 0.52) / 0.24);
        ball = mix(contact, catchPoint, u); ball[1] += Math.sin(Math.PI * u) * (shot.blocked ? 0.25 : 0.7);
      }
      if (t >= 0.76) { ball = mix(catchPoint, handPoint(rebound.winner), smooth((t - 0.76) / 0.18)); attachment = rebound.winner; }
      phase = 'rebound';
    } else {
      ball = [...contact]; ball[1] -= clamp((t - 0.52) / 0.3) * 2.45;
      phase = shot.success ? 'made' : 'miss';
    }
  } else if (rebound?.winner !== null && rebound?.winner !== undefined) {
    const winner = poses[rebound.winner];
    winner.jump = Math.sin(Math.PI * clamp((t - 0.2) / 0.6)) * 0.55;
    winner.gesture = t < 0.85 ? 'rebound' : null;
    const origin = point(rebound.target) ? axial(rebound.target) : [...plan.basket]; origin[1] = 2.3;
    const catchPoint = handPoint(rebound.winner, 1.7);
    ball = mix(origin, catchPoint, smooth(t / .6));
    if (t >= .6) ball = mix(catchPoint, handPoint(rebound.winner), smooth((t - .6) / .3));
    attachment = t >= .6 ? rebound.winner : null; phase = 'rebound';
  } else if (pass) {
    const a = handPoint(pass.from), b = handPoint(pass.to);
    const u = clamp((t - 0.15) / 0.55);
    poses[pass.from].gesture = !pass.stolen && t < 0.4 ? 'pass' : null;
    poses[pass.to].gesture = pass.stolen && t >= .08 && t < .7 ? 'steal'
      : t > 0.5 && t < 0.85 ? 'catch' : null;
    ball = mix(a, b, u);
    ball[1] = !pass.stolen && pass.style === 'bounce'
      ? (u < .5 ? a[1] + (.17 - a[1]) * u * 2 : .17 + (b[1] - .17) * (u - .5) * 2)
      : a[1] + (b[1] - a[1]) * u + .15 * Math.sin(Math.PI * u);
    attachment = t < 0.15 ? pass.from : t >= 0.7 ? pass.to : null;
    phase = pass.stolen ? 'steal' : 'pass';
  } else if (plan.checkStart && plan.nextHolder !== null) {
    ball = mix(plan.checkStart.ball, handPoint(plan.nextHolder), smooth((t - .2) / .5));
    attachment = t >= .7 ? plan.nextHolder : null;
    poses[plan.nextHolder].gesture = t > .35 && t < .85 ? 'catch' : null;
    phase = 'check';
  } else if (attachment !== null) {
    ball = handPoint(attachment);
  }
  if (t >= 0.94) {
    const destination = plan.nextHolder !== null ? handPoint(plan.nextHolder) : [...plan.looseEnd];
    ball = mix(ball, destination, smooth((t - 0.94) / 0.06));
    if (t === 1) attachment = plan.nextHolder;
  }
  for (const pose of poses) pose.headYaw = clamp(angleDelta(pose.facing, heading(pose.position, ball)), -Math.PI / 3, Math.PI / 3);
  // The ball reaches the rim at .52. Keep the made-shot indicator at the
  // endpoint so paused/manual stepping can see it; the next action clears it.
  const basketFlash = shot?.success && !shot.blocked && t >= .52
    ? { points: shot.is_three ? 3 : 2, opacity: .65 + .35 * (1 + Math.cos((t - .52) / .48 * Math.PI * 4)) / 2 }
    : null;
  const referee = plan.checkEnd
    ? (plan.checkStart || t >= .9 ? plan.checkEnd : null)
    : plan.checkStart && t < .85 ? plan.checkStart : null;
  return { poses, ball, attachment, phase, progress: t, basketFlash, referee };
}

export function canDribble(state) {
  return !state?.done && (state?.game_phase === undefined || state.game_phase === 'live')
    && id(state?.ball_holder, state?.positions?.length || 0) !== null;
}

// Dribbling has its own clock: it must not restart on every policy decision or
// stop when an avatar reaches its hex. Explicit time also makes exports stable.
export function applyDribble(frame, plan, timeMs, physiques = []) {
  if (!canDribble(plan.state) || frame.attachment === null) return frame;
  const player = frame.attachment, pose = frame.poses[player];
  let amount = 1;
  if (plan.shot || plan.rebound) amount = smooth((frame.progress - .94) / .06);
  else if (plan.pass) amount = smooth((frame.progress - .8) / .15);
  else if (plan.checkStart) amount = smooth((frame.progress - .85) / .15);
  if (!amount) return frame;
  const phase = Math.max(0, timeMs) / 600;
  const body = physiques[player]?.body;
  const lateral = body ? body.shoulderWidth / 2 + .12 : .34;
  const forward = body ? Math.min(body.forwardReach, .27) : .27;
  const height = .16 + ((body?.dribbleHeight ?? 1.06) - .16) * Math.abs(Math.cos(Math.PI * phase));
  // Avatars face local +Z with +Y up: their own right is local -X.
  const dribbleBall = [
    pose.position[0] - Math.cos(pose.facing) * lateral + Math.sin(pose.facing) * forward,
    pose.position[1] + pose.jump + height,
    pose.position[2] + Math.sin(pose.facing) * lateral + Math.cos(pose.facing) * forward,
  ];
  return { ...frame, ball: mix(frame.ball, dribbleBall, amount), dribbler: player, dribbleHand: 0 };
}

// Cosmetic on-ball defense shares the continuous dribble clock. No RNG calls,
// possession changes or claims of successful steals; replay/export are stable.
export function applyGuarding(frame, plan, timeMs) {
  const holder = frame.attachment;
  const settled = frame.progress === 1;
  const defense = settled ? (plan.state.defense_ids || plan.defense) : plan.defense;
  for (let i = 0; i < frame.poses.length; i++) {
    const pose = frame.poses[i];
    pose.guard = 0; pose.swipe = 0;
    if (!canDribble(plan.state) || holder === null || i === holder || !defense.includes(i) || defense.includes(holder)) continue;
    const gap = distance(pose.position, frame.poses[holder].position);
    const turn = Math.abs(angleDelta(pose.facing, heading(pose.position, frame.poses[holder].position)));
    pose.guard = (1 - smooth((gap - 1.1) / 1.1)) * (1 - smooth((turn - Math.PI / 3) / (Math.PI / 3)));
    if (plan.shot || pose.gesture || pose.contest > 0 || frame.dribbler !== holder) continue;
    const seed = cosmeticSeed(`guard-${i}`), period = 4700 + seed % 2100;
    const beat = (Math.max(0, timeMs) + seed % period) % period;
    // A short reach and recovery roughly once every five to seven seconds.
    pose.swipe = pose.guard * (1 - smooth((gap - .95) / .55))
      * smooth(beat / 180) * (1 - smooth((beat - 180) / 380));
    // Periodic one- or two-hand threat displays, independent of game events.
    const contestPeriod = 6900 + seed % 2400;
    const contestBeat = (Math.max(0, timeMs) + seed % contestPeriod) % contestPeriod;
    const lift = pose.guard * smooth(contestBeat / 260) * (1 - smooth((contestBeat - 650) / 400));
    const cycle = Math.floor((Math.max(0, timeMs) + seed % contestPeriod) / contestPeriod);
    const arms = cosmeticSeed(`contest-${i}-${cycle}`) % 3;
    pose.contestArms = [arms !== 1 ? lift : 0, arms !== 0 ? lift : 0];
  }
  return frame;
}

// If a live response arrives before the last animation finishes, carry the
// displayed pose into the new transition. Recorded/export timelines stay pure.
export function blendInterruptedFrame(frame, origin, start) {
  if (!origin || origin.poses.length !== frame.poses.length) return frame;
  const weight = 1 - smooth(frame.progress);
  return {
    ...frame,
    poses: frame.poses.map((pose, i) => ({
      ...pose,
      position: pose.position.map((v, k) => v + (origin.poses[i].position[k] - start.poses[i].position[k]) * weight),
      facing: pose.facing + angleDelta(start.poses[i].facing, origin.poses[i].facing) * weight,
      jump: pose.jump + (origin.poses[i].jump - start.poses[i].jump) * weight,
      feet: origin.poses[i].feet ? pose.feet.map((foot, side) => foot.map((v, k) => {
        const from = start.poses[i].feet[side][k], to = origin.poses[i].feet[side][k];
        return v + (k === 3 ? angleDelta(from, to) : to - from) * weight;
      })) : pose.feet,
    })),
    ball: frame.ball.map((v, k) => v + (origin.ball[k] - start.ball[k]) * weight),
  };
}
