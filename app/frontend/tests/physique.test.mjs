import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
const source = await readFile(new URL('../src/three/physique.js', import.meta.url), 'utf8');
const { DEFAULT_PHYSIQUE, BODY_UNIT, BODY_FIELDS, migratePhysiqueSettings, bodyMeasurements, samplePhysiques, validatePhysique, physiqueRosterKey, standardizedSkills, betaPercentile, normalQuantile } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
const state = () => ({ positions: [[0,0],[1,0],[2,0],[3,0]], team_a_ids: [0,1], team_b_ids: [2,3],
  player_episode_skills: {0:{rebound:-1},1:{rebound:0},2:{rebound:1},3:{rebound:2}},
  player_skill_distributions:{rebound:{type:'normal',mean:0,std:1}} });

test('samples both teams deterministically without mutating game state or settings', () => {
  const s = state(), before = JSON.stringify(s), config = JSON.stringify(DEFAULT_PHYSIQUE);
  const first = samplePhysiques(s, DEFAULT_PHYSIQUE, 42);
  assert.equal(first.length, 4); assert.deepEqual(first, samplePhysiques(s, DEFAULT_PHYSIQUE, 42));
  const next = samplePhysiques(s, DEFAULT_PHYSIQUE, 43);
  first.forEach((p,i) => assert.notDeepEqual(p, next[i]));
  assert.equal(JSON.stringify(s), before); assert.equal(JSON.stringify(DEFAULT_PHYSIQUE), config);
});
test('roster identity ignores movement and possession but detects players and skills', () => {
  const s = state(), key = physiqueRosterKey(s); s.positions[0]=[6,8]; s.ball_holder=2; s.offense_ids=[2,3];
  assert.equal(physiqueRosterKey(s), key); s.player_episode_skills[0].rebound=3;
  assert.notEqual(physiqueRosterKey(s), key);
});
test('mirrored league players have identical measurements', () => {
  const s = state(); s.league_rosters={players:{0:{id:'same'},1:{id:'same'}}};
  s.player_episode_skills[1]=s.player_episode_skills[0];
  const samples=samplePhysiques(s,DEFAULT_PHYSIQUE,12);assert.deepEqual(samples[0],samples[1]);
});
test('zero variation and zero coefficients produce the configured dimensions', () => {
  const config=structuredClone(DEFAULT_PHYSIQUE); config.heightStd=config.buildStd=config.reachStd=0;
  config.heightMean=82;config.weightMean=245;config.reachMean=6;
  for(const p of samplePhysiques(state(),config,1)){assert.equal(p.height,82);assert.equal(p.weight,245);assert.equal(p.wingspan,88);}
});
test('invalid values and impossible correlation columns are rejected', () => {
  assert.equal(validatePhysique(DEFAULT_PHYSIQUE),'');
  for(const value of ['',NaN,Infinity,100]){const c=structuredClone(DEFAULT_PHYSIQUE);c.heightMean=value;assert.ok(validatePhysique(c));}
  const c=structuredClone(DEFAULT_PHYSIQUE);c.correlations.rebound[0]=1;assert.match(validatePhysique(c),/squared height/);
  assert.throws(()=>samplePhysiques(state(),c,2));
});
test('normal sampling metadata and old-recording tied ranks normalize correctly', () => {
  const s=state();assert.deepEqual(standardizedSkills(s).map(p=>p.rebound),[-1,0,1,2]);
  delete s.player_skill_distributions;s.player_episode_skills[1].rebound=-1;
  const scores=standardizedSkills(s);assert.equal(scores[0].rebound,scores[1].rebound);assert.ok(scores[3].rebound>scores[2].rebound);
  s.shot_defense_parameters={rim_protection_enabled:false};s.player_episode_skills[0].rim_protection=5;
  assert.equal(standardizedSkills(s)[0].rim_protection,0);
});
test('beta percentile inversion handles skewed rim protection and arbitrary beta parameters', () => {
  for(const x of [.001,.05,.25,.5,.9,.999]){
    assert.ok(Math.abs(betaPercentile(x,1,3)-(1-(1-x)**3))<1e-8);
    assert.ok(Math.abs(betaPercentile(x,2,2)-(3*x*x-2*x*x*x))<1e-8);
    assert.ok(Math.abs(betaPercentile(x,.5,.5)-2/Math.PI*Math.asin(Math.sqrt(x)))<1e-8);
  }
  assert.ok(Math.abs(normalQuantile(.975)-1.959964)<1e-5);
  const s=state(),chance=.1*(1-Math.cbrt(.5)),logit=p=>Math.log(p/(1-p));
  s.player_episode_skills[0].rim_protection=logit(chance)-logit(.02);
  s.player_skill_distributions.rim_protection={type:'rim_beta',reference:.02,maximum:.1,alpha:1,beta:3};
  assert.ok(Math.abs(standardizedSkills(s)[0].rim_protection)<1e-7);
});
test('body constraints reproduce height and wingspan without scaling heads or depth', () => {
  for (let seed = 0; seed < 100; seed++) for (const p of samplePhysiques(state(), DEFAULT_PHYSIQUE, seed)) {
    assert.equal(p.armLength, p.inseam);
    assert.ok(Math.abs(p.shoulderWidth + 2 * (p.upperArm + p.forearm + p.handLength) - p.wingspan) < 1e-10);
    assert.ok(Math.abs(p.upperLeg + p.lowerLeg + p.ankleHeight + p.torsoHeight + p.neckHeight + p.headHeight - p.height) < 1e-10);
    assert.equal(p.headHeight, DEFAULT_PHYSIQUE.headHeight);
    assert.equal(p.torsoDepth, DEFAULT_PHYSIQUE.torsoDepth);
    assert.equal(p.body.height, p.height * BODY_UNIT);
    assert.ok(p.torsoHeight >= DEFAULT_PHYSIQUE.minTorsoHeight && p.torsoHeight <= DEFAULT_PHYSIQUE.maxTorsoHeight);
  }
});
test('longer reach trades torso length for limbs; added weight widens torso', () => {
  const base = bodyMeasurements(78,220,82), reach = bodyMeasurements(78,220,86), heavy = bodyMeasurements(78,260,82);
  assert.equal(reach.armLength - base.armLength, 2);
  assert.equal(reach.inseam - base.inseam, 2);
  assert.equal(base.torsoHeight - reach.torsoHeight, 2);
  assert.ok(heavy.shoulderWidth > base.shoulderWidth);
  assert.ok(heavy.armLength < base.armLength);
  assert.ok(heavy.torsoHeight > base.torsoHeight);
  assert.equal(heavy.torsoDepth, base.torsoDepth);
});
test('impossible body settings fail promptly rather than silently changing target measurements', () => {
  const config = {...structuredClone(DEFAULT_PHYSIQUE), heightStd:0, buildStd:0, reachStd:0, minTorsoHeight:30};
  assert.throws(()=>samplePhysiques(state(),config,42), /Could not sample valid proportions/);
  config.minTorsoHeight=30;config.maxTorsoHeight=25;
  assert.match(validatePhysique(config), /Minimum torso height/);
});
test('saved v1 settings keep user distributions and gain the new body controls', () => {
  const old = structuredClone(DEFAULT_PHYSIQUE); for(const [key] of BODY_FIELDS) delete old[key];
  old.heightMean=80;old.correlations.rebound[0]=.1;
  const migrated=migratePhysiqueSettings(old);
  assert.equal(validatePhysique(migrated),'');assert.equal(migrated.heightMean,80);
  assert.equal(migrated.correlations.rebound[0],.1);assert.equal(migrated.handLength,8);
});
