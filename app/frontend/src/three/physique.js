// Cosmetic sampling only: these values never enter environment or policy inputs.
export const SKILLS = [
  ['rim_protection', 'Rim protection'], ['rebound', 'Rebounding'], ['dunk', 'Dunking'],
  ['contested_shooting', 'Contested shooting'], ['ball_handling', 'Ball handling'],
  ['shot_contest', 'Shot contest'], ['steal', 'Steals'], ['pressure', 'Turnover pressure'],
  ['layup', 'Open layups'], ['three_pt', 'Three-point shooting'], ['passing', 'Passing'],
];
export const DIMENSIONS = ['height', 'reach', 'build'];
export const DEFAULT_PHYSIQUE = {
  heightMean: 78, heightStd: 3, weightMean: 220, weightPerInch: 3, buildStd: 18,
  reachMean: 4, reachStd: 2.5,
  shoulderWidth: 19, torsoDepth: 10, headHeight: 9.5, neckHeight: 3.5,
  pelvisOffset: 6, handLength: 8, minTorsoHeight: 18, maxTorsoHeight: 34,
  correlations: Object.fromEntries(SKILLS.map(([key], i) => [key, [
    [.35,.25,.15], [.30,.20,.40], [.20,.05,.10], [.25,.05,0], [-.30,-.05,-.10],
    [.10,.35,0], [0,.40,0], [0,.35,.10], [0,0,0], [0,0,0], [0,0,0],
  ][i]])),
};
export const PHYSIQUE_FIELDS = [
  ['heightMean', 'Average height (in)', 60, 90, .5], ['heightStd', 'Height SD (in)', 0, 8, .25],
  ['weightMean', 'Weight at average height (lb)', 120, 350, 5], ['weightPerInch', 'Weight per extra inch (lb)', 0, 8, .25],
  ['buildStd', 'Build SD (lb)', 0, 50, 1], ['reachMean', 'Average wingspan minus height (in)', -2, 10, .5],
  ['reachStd', 'Extra reach SD (in)', 0, 6, .25],
];
export const BODY_FIELDS = [
  ['shoulderWidth', 'Shoulder width at 6′6″ / 220 lb (in)', 14, 24, .5],
  ['torsoDepth', 'Torso depth (in)', 7, 14, .5],
  ['headHeight', 'Head height (in)', 8, 11, .25], ['neckHeight', 'Neck height (in)', 2, 5, .25],
  ['pelvisOffset', 'Hip joint above inseam (in)', 3, 8, .5], ['handLength', 'Hand length (in)', 6, 10, .25],
  ['minTorsoHeight', 'Minimum hip-to-shoulder height (in)', 14, 30, .5],
  ['maxTorsoHeight', 'Maximum hip-to-shoulder height (in)', 20, 38, .5],
];
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
// Preserve saved distributions/correlations when adding the body controls.
export function migratePhysiqueSettings(saved = {}) {
  return { ...JSON.parse(JSON.stringify(DEFAULT_PHYSIQUE)), ...saved };
}
export function validatePhysique(settings) {
  for (const [key, label, min, max] of [...PHYSIQUE_FIELDS, ...BODY_FIELDS]) {
    if (typeof settings?.[key] !== 'number' || !Number.isFinite(settings[key]) || settings[key] < min || settings[key] > max) return `${label} must be between ${min} and ${max}.`;
  }
  if (settings.minTorsoHeight > settings.maxTorsoHeight) return 'Minimum torso height must not exceed maximum torso height.';
  for (let dim = 0; dim < 3; dim++) {
    const values = SKILLS.map(([key]) => settings.correlations?.[key]?.[dim]);
    if (values.some(v => typeof v !== 'number' || !Number.isFinite(v) || Math.abs(v) > 1)) return 'Correlations must be numbers between -1 and 1.';
    if (values.reduce((sum, v) => sum + v * v, 0) > 1 + 1e-10) return `The squared ${DIMENSIONS[dim]} correlations must total at most 1. Reduce that column to leave room for random variation.`;
  }
  return '';
}
// One world-unit conversion for every bone, never a per-player body scale.
export const BODY_UNIT = 1.9 / 78;
export function bodyMeasurements(height, weight, wingspan, settings = DEFAULT_PHYSIQUE) {
  // Fixed depth: width accounts for mass relative to height. This is a visual
  // approximation, not an anatomical mass or body-composition estimator.
  const shoulderWidth = settings.shoulderWidth * (weight / 220) * (78 / height);
  const armLength = (wingspan - shoulderWidth) / 2;
  const inseam = armLength, hipHeight = inseam + settings.pelvisOffset;
  const shoulderHeight = height - settings.headHeight - settings.neckHeight;
  const torsoHeight = shoulderHeight - hipHeight;
  if (![height, weight, wingspan, shoulderWidth, torsoHeight].every(Number.isFinite)
    || shoulderWidth < height * .16 || shoulderWidth > height * .34
    || inseam < height * .32 || inseam > height * .52 || armLength <= settings.handLength + 8
    || torsoHeight < settings.minTorsoHeight || torsoHeight > settings.maxTorsoHeight) return null;
  const upperArm = (armLength - settings.handLength) * .54;
  const forearm = armLength - settings.handLength - upperArm;
  const ankleHeight = 3, upperLeg = (hipHeight - ankleHeight) * .52;
  const measurements = { height, shoulderWidth, armLength, inseam, hipHeight, shoulderHeight, torsoHeight,
    torsoDepth: settings.torsoDepth, headHeight: settings.headHeight, neckHeight: settings.neckHeight,
    pelvisOffset: settings.pelvisOffset, handLength: settings.handLength, upperArm, forearm,
    upperLeg, lowerLeg: hipHeight - ankleHeight - upperLeg, ankleHeight };
  const body = Object.fromEntries(Object.entries(measurements).map(([key, value]) => [key, value * BODY_UNIT]));
  // These targets are shared by rendering and the ball trajectory code.
  body.chestHeight = body.hipHeight + body.torsoHeight * .65;
  body.palmReach = body.armLength - body.handLength / 2;
  body.forwardReach = Math.min(body.palmReach * .6, body.torsoDepth / 2 + .28);
  body.raisedHeight = body.shoulderHeight + body.palmReach * .85;
  body.dribbleHeight = Math.max(body.hipHeight + .1, body.shoulderHeight - body.palmReach * .65);
  return { ...measurements, body };
}
function hash(value) { let h = 2166136261; for (const char of String(value)) h = Math.imul(h ^ char.charCodeAt(0), 16777619); return h >>> 0; }
function randomNormal(seed) {
  let x = hash(seed);
  const uniform = () => { x = (Math.imul(x, 1664525) + 1013904223) >>> 0; return (x + .5) / 4294967296; };
  return () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
}
// Acklam's inverse normal approximation, used for distribution percentiles.
export function normalQuantile(probability) {
  const p = clamp(probability, 1e-5, 1 - 1e-5);
  const a = [-39.6968302866538,220.946098424521,-275.928510446969,138.357751867269,-30.6647980661472,2.50662827745924];
  const b = [-54.4760987982241,161.585836858041,-155.698979859887,66.8013118877197,-13.2806815528857];
  const c = [-.00778489400243029,-.322396458041136,-2.40075827716184,-2.54973253934373,4.37466414146497,2.93816398269878];
  const d = [.00778469570904146,.32246712907004,2.445134137143,3.75440866190742];
  const poly = (values, x) => values.reduce((v, n) => v * x + n, 0);
  if (p < .02425 || p > .97575) { const q = Math.sqrt(-2 * Math.log(Math.min(p, 1 - p))); const v = poly(c, q) / (poly(d, q) * q + 1); return p < .5 ? v : -v; }
  const q = p - .5, r = q * q; return poly(a, r) * q / (poly(b, r) * r + 1);
}
function logGamma(z) {
  const coefficients = [676.5203681218851,-1259.1392167224028,771.3234287776531,-176.6150291621406,12.507343278686905,-.13857109526572012,9.984369578019572e-6,1.5056327351493116e-7];
  if (z < .5) return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - logGamma(1 - z);
  z--; let x = .9999999999998099; coefficients.forEach((v, i) => { x += v / (z + i + 1); });
  const t = z + 7.5; return .9189385332046727 + (z + .5) * Math.log(t) - t + Math.log(x);
}
export function betaPercentile(x, a, b) {
  x = clamp(x, 0, 1); if (x === 0 || x === 1) return x;
  if (x > (a + 1) / (a + b + 2)) return 1 - betaPercentile(1 - x, b, a);
  const safe = n => Math.abs(n) < 1e-30 ? 1e-30 : n;
  let c = 1, d = 1 / safe(1 - (a + b) * x / (a + 1)), h = d;
  for (let m = 1; m <= 200; m++) {
    for (const aa of [m * (b - m) * x / ((a + 2*m - 1) * (a + 2*m)), -(a + m) * (a + b + m) * x / ((a + 2*m) * (a + 2*m + 1))]) {
      d = 1 / safe(1 + aa * d); c = safe(1 + aa / c); h *= d * c;
    }
    if (Math.abs(d * c - 1) < 1e-12) break;
  }
  return clamp(Math.exp(logGamma(a+b) - logGamma(a) - logGamma(b) + a*Math.log(x) + b*Math.log1p(-x)) * h / a, 0, 1);
}
export function rosterProfiles(state) {
  return (state?.positions || []).map((_, slot) => {
    const person = state.league_rosters?.players?.[slot];
    const skills = { ...state.player_shooting_skills?.[slot], rebound: state.player_rebound_skills?.[slot], ...state.player_episode_skills?.[slot] };
    return { identity: person?.id || `slot-${slot}`, skills };
  });
}
export function physiqueRosterKey(state) {
  return JSON.stringify([state?.league_rosters?.league_id, state?.league_rosters?.sha256,
    state?.league_rosters?.player_roster_id, state?.league_rosters?.opponent_roster_id,
    rosterProfiles(state).map(p => [p.identity, SKILLS.map(([key]) => p.skills[key] ?? null)]), state?.player_skill_distributions]);
}
export function standardizedSkills(state) {
  const profiles = rosterProfiles(state);
  return profiles.map(profile => Object.fromEntries(SKILLS.map(([key]) => {
    const value = profile.skills[key], distribution = state.player_skill_distributions?.[key];
    if (['rim_protection', 'contested_shooting'].includes(key) && state.shot_defense_parameters?.[`${key}_enabled`] === false) return [key, 0];
    if (!Number.isFinite(value) || distribution?.enabled === false) return [key, 0];
    let z = 0;
    if (distribution?.type === 'normal') z = distribution.std > 0 ? (value - distribution.mean) / distribution.std : 0;
    else if (distribution?.type === 'rim_beta') {
      const { reference, maximum, alpha, beta } = distribution;
      const chance = 1 / (1 + Math.exp(-(value + Math.log(reference / (1 - reference)))));
      z = normalQuantile(betaPercentile(chance / maximum, alpha, beta));
    } else {
      // Old recordings lack sampling metadata. Tied skills stay tied; absent or
      // constant skills have no influence instead of inventing a distribution.
      const values = [...new Map(profiles.map(p => [p.identity, p.skills[key]])).values()].filter(Number.isFinite);
      if (values.some(v => v !== value)) {
        const below = values.filter(v => v < value).length, equal = values.filter(v => v === value).length;
        z = normalQuantile((below + equal / 2) / values.length);
      }
    }
    return [key, clamp(z, -3, 3)];
  })));
}
export function samplePhysiques(state, settings, seed) {
  const error = validatePhysique(settings); if (error) throw new Error(error);
  const scores = standardizedSkills(state), profiles = rosterProfiles(state);
  const noise = DIMENSIONS.map((_, d) => Math.sqrt(Math.max(0, 1 - SKILLS.reduce((sum, [key]) => sum + settings.correlations[key][d] ** 2, 0))));
  return profiles.map((profile, i) => {
    const normal = randomNormal(`${seed}:${profile.identity}`);
    for (let attempt = 0; attempt < 128; attempt++) {
      const values = DIMENSIONS.map((_, d) => SKILLS.reduce((sum, [key]) => sum + scores[i][key] * settings.correlations[key][d], 0) + noise[d] * normal());
      // Bounds keep extreme experiments drawable; they do not affect game rules.
      const height = clamp(settings.heightMean + settings.heightStd * values[0], 60, 90);
      const weight = clamp(settings.weightMean + settings.weightPerInch * (height - settings.heightMean) + settings.buildStd * values[2], 120, 350);
      const wingspan = height + clamp(settings.reachMean + settings.reachStd * values[1], -2, 12);
      const measurements = bodyMeasurements(height, weight, wingspan, settings);
      if (measurements) return { ...measurements, weight, wingspan };
    }
    throw new Error(`Could not sample valid proportions for player ${i + 1}. Widen the torso limits or reduce extreme height, weight or reach settings. Existing bodies were kept.`);
  });
}
