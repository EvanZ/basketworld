import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
const source = await readFile(new URL('../src/three/presentation.js', import.meta.url), 'utf8');
const { axial, courtCells, buildTransition, sampleTransition, defensiveAssignments, gaitForVelocity, blendInterruptedFrame, applyDribble, applyGuarding, shotContestDefenders, transitionDurationMs } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
const state = (n = 8) => ({ positions: Array.from({ length: n }, (_, i) => [i % 4, Math.floor(i / 4)]), offense_ids: Array.from({ length: n / 2 }, (_, i) => i), ball_holder: 0, basket_position: [0, 1], court_width: 8, court_height: 7 });

test('close finishes rise outside the rim before reaching it from above', () => {
  for (const kind of ['layup', 'dunk']) {
    for (const position of [[0, 1], [1, 1]]) {
      const prev = state(); prev.positions[0] = position;
      const next = structuredClone(prev);
      next.last_action_results = { shots: { 0: { distance: kind === 'dunk' ? 0 : 1, is_dunk: kind === 'dunk', success: true } } };
      const plan = buildTransition(next, prev), rim = axial(prev.basket_position);
      let last = sampleTransition(plan, 0).ball;
      for (let i = 1; i <= 520; i++) {
        const ball = sampleTransition(plan, i / 1000).ball;
        if (last[1] < 2.65 && ball[1] >= 2.65) {
          assert.ok(Math.hypot(ball[0] - rim[0], ball[2] - rim[2]) >= .39, `${kind} rose through the rim`);
        }
        last = ball;
      }
      assert.ok(sampleTransition(plan, .5).ball[1] > 2.65, `${kind} approaches above the rim`);
      assert.equal(sampleTransition(plan, .52).ball[1], 2.65);
    }
  }
});

test('shot defenders follow perimeter arc and range, or adjacent all-direction rim eligibility', () => {
  const s = { positions: [[0,0],[1,0],[2,0],[-1,0],[0,1],[5,0]], basket_position: [4,0], shot_pressure_enabled: true, shot_pressure_arc_degrees: 60 };
  assert.deepEqual(shotContestDefenders(s,s.positions,0,[1,2,3,4,5]),[1]);
  assert.deepEqual(shotContestDefenders({...s,shot_pressure_enabled:false},s.positions,0,[1,2]),[]);
  const rim={...s,basket_position:[1,0],shot_defense_parameters:{rim_protection_enabled:true},shot_pressure_enabled:false};
  assert.deepEqual(shotContestDefenders(rim,s.positions,0,[1,2,3,4,5]),[1]);
  assert.deepEqual(shotContestDefenders({...rim,basket_position:[0,0]},s.positions,0,[1,2,3,4,5]),[1]);
  assert.deepEqual(shotContestDefenders({...rim,player_episode_skills:{3:{rim_protection:2}}},s.positions,0,[1,2,3,4,5]),[3]);
  assert.deepEqual(shotContestDefenders({...rim,shot_pressure_enabled:true,shot_defense_parameters:{rim_protection_enabled:false}},s.positions,0,[1,2,3,4,5]),[1]);
});

test('only the recorded contest defender raises hands, with blocker taking priority', () => {
  const prev={...state(6),positions:[[0,0],[0,2],[1,2],[1,0],[2,0],[3,0]],basket_position:[4,0],shot_pressure_enabled:true};
  const box=()=>({ai:{players:[3,4,5].map(player_id=>({player_id,perimeter_contests:0,rim_contests:0}))}});
  prev.box_score=box();
  const next={...prev,box_score:box(),last_action_results:{shots:{0:{distance:4,success:false}}}};
  next.box_score.ai.players[1].perimeter_contests=1;
  const plan=buildTransition(next,prev);
  assert.deepEqual(plan.shot.contesters,[4],'Recorded credit overrides the geometrically nearest defender');
  assert.deepEqual(sampleTransition(plan,.22).poses.map((p,i)=>p.contest>0?i:null).filter(i=>i!==null),[4]);
  next.last_action_results.shots[0].blocked=true;next.last_action_results.shots[0].blocker_id=5;
  assert.deepEqual(buildTransition(next,prev).shot.contesters,[5],'Do not append the blocker to a group of contesters');
  next.last_action_results.shots[0].blocked=false;next.box_score=box();
  assert.deepEqual(buildTransition(next,prev).shot.contesters,[],'Recorded absence of a contest must not trigger fallback');
  delete next.box_score;delete prev.box_score;
  assert.deepEqual(buildTransition(next,prev).shot.contesters,[3],'Legacy snapshots select just the strongest eligible defender');
});

test('hands rise on attempts regardless of outcome, using pre-shot positions and team before reset', () => {
  const prev={...state(6),positions:[[0,0],[0,2],[1,2],[1,0],[-1,0],[5,0]],basket_position:[4,0],shot_pressure_enabled:true};
  for(const success of [true,false]) {
    const next={...prev,offense_ids:[3,4,5],positions:prev.positions.map(()=>[8,8]),last_action_results:{pre_action_positions:prev.positions,shots:{0:{distance:4,success}}}};
    const plan=buildTransition(next,prev), frame=sampleTransition(plan,.22);
    assert.deepEqual(plan.shot.contesters,[3]);
    assert.equal(frame.poses[3].contest,1);
    assert.ok(!frame.poses[4].contest && !frame.poses[1].contest);
    assert.equal(sampleTransition(plan,0).poses[3].contest,0);
    assert.equal(sampleTransition(plan,.7).poses[3].contest,0);
  }
});

test('on-ball guarding and occasional swipes are deterministic and never change the ball or outcomes', () => {
  const s={...state(6),positions:[[0,0],[0,3],[1,3],[1,0],[5,0],[3,3]],basket_position:[4,0],defense_ids:[3,4,5]};
  const plan=buildTransition(s,s), before=JSON.stringify(plan);
  let swipes=0,rest=0,raises=0;
  for(let ms=0;ms<14000;ms+=100){
    const frame=applyDribble(sampleTransition(plan,1),plan,ms), ball=[...frame.ball];
    const guarded=applyGuarding(frame,plan,ms);
    assert.ok(guarded.poses[3].guard>.9);
    assert.equal(guarded.poses[4].swipe,0);assert.equal(guarded.poses[0].guard,0);
    if(guarded.poses[3].swipe>.1)swipes++;else rest++;
    if(guarded.poses[3].contestArms?.some(v=>v>.1))raises++;
    assert.deepEqual(guarded.ball,ball);assert.equal(guarded.attachment,0);
    assert.deepEqual(guarded,applyGuarding(applyDribble(sampleTransition(plan,1),plan,ms),plan,ms));
  }
  assert.ok(swipes>=4 && rest>swipes*4,'Swipes must be occasional, with recovery');
  assert.ok(raises>0 && raises<rest,'Arm raises must be occasional');
  assert.equal(JSON.stringify(plan),before);
  for(const changes of [{done:true},{game_phase:'awaiting_check'},{ball_holder:null}]){
    const p=buildTransition({...s,...changes},s);
    assert.ok(applyGuarding(applyDribble(sampleTransition(p,1),p,1000),p,1000).poses.every(p=>p.swipe===0&&p.guard===0));
  }
  const shot=buildTransition({...s,last_action_results:{shots:{0:{distance:4,blocked:true,blocker_id:3}}}},s);
  const frame=applyGuarding(applyDribble(sampleTransition(shot,.3),shot,1000),shot,1000);
  assert.equal(frame.poses[3].gesture,'block');assert.ok(frame.poses.every(p=>p.swipe===0));
});

test('pass and shot beats stay readable at fast movement speeds and preserve slower settings', () => {
  const s = state();
  assert.equal(transitionDurationMs(s), 1500);
  assert.equal(transitionDurationMs(s, 250), 250);
  const pass = { ...s, last_action_results: { passes: { 0: { success: true, target: 3 } } } };
  const shot = { ...s, last_action_results: { shots: { 0: { distance: 5, success: true } } } };
  assert.equal(transitionDurationMs(pass, 250), 1500);
  assert.equal(transitionDurationMs(shot, 250), 2900);
  assert.equal(transitionDurationMs(shot, 4000), 4000);
  assert.equal(transitionDurationMs({ ...shot, last_action_results: { ...shot.last_action_results, rebound: { winner: 2 } } }, 250), 3200);
});

test('interrupted live motion starts at the displayed pose and still reaches the authoritative endpoint', () => {
  const a = state(), b = structuredClone(a), c = structuredClone(a);
  b.positions[0] = [1, 1]; c.positions[0] = [2, 2];
  const origin = sampleTransition(buildTransition(b, a), .3);
  const plan = buildTransition(c, b), start = sampleTransition(plan, 0);
  const before = JSON.stringify({ origin, start, plan });
  const resumed = blendInterruptedFrame(start, origin, start);
  resumed.poses.forEach((p, i) => p.position.forEach((v, k) => assert.ok(Math.abs(v - origin.poses[i].position[k]) < 1e-12)));
  resumed.poses[0].feet.forEach((foot, side) => foot.forEach((v, k) =>
    assert.ok(Math.abs(v - origin.poses[0].feet[side][k]) < 1e-12)));
  resumed.ball.forEach((v, k) => assert.ok(Math.abs(v - origin.ball[k]) < 1e-12));
  const end = sampleTransition(plan, 1);
  assert.deepEqual(blendInterruptedFrame(end, origin, start), end);
  assert.equal(JSON.stringify({ origin, start, plan }), before);
  assert.deepEqual(blendInterruptedFrame(start, null, null), start);
});

test('dribble keeps bouncing after movement ends, is continuous across steps, and pauses for actions and dead balls', () => {
  const a = state(), b = structuredClone(a);
  b.positions[0] = [1, 1];
  const first = buildTransition(b, a), next = buildTransition(b, b, first);
  const high = applyDribble(sampleTransition(first, 1), first, 600);
  const low = applyDribble(sampleTransition(first, 1), first, 900);
  assert.ok(high.ball[1] - low.ball[1] > .8);
  assert.equal(high.dribbler, 0);
  const atBoundary = applyDribble(sampleTransition(next, 0), next, 900);
  assert.deepEqual(atBoundary.ball, low.ball);
  const shotState = { ...b, last_action_results: { shots: { 0: { distance: 2, success: false } } } };
  const shot = buildTransition(shotState, b), shooting = sampleTransition(shot, .3);
  assert.deepEqual(applyDribble(shooting, shot, 1200), shooting);
  for (const changes of [{ done: true }, { game_phase: 'awaiting_check' }, { ball_holder: null }]) {
    const plan = buildTransition({ ...b, ...changes }, b), frame = sampleTransition(plan, 1);
    assert.deepEqual(applyDribble(frame, plan, 900), frame);
  }
});

test('dribbling stays on the player anatomical right as the player turns', () => {
  const s = state(), plan = buildTransition(s, s);
  for (const [facing, axis, sign] of [[0, 0, -1], [Math.PI / 2, 2, 1], [Math.PI, 0, 1], [-Math.PI / 2, 2, -1]]) {
    const frame = sampleTransition(plan, 1); frame.poses[0].facing = facing;
    const dribble = applyDribble(frame, plan, 600);
    assert.ok((dribble.ball[axis] - frame.poses[0].position[axis]) * sign > .3);
    assert.equal(dribble.dribbleHand, 0); // Arm on local -X, the avatar's right.
  }
});

test('axial geometry preserves odd-row offsets and all team sizes finish at authoritative endpoints', () => {
  assert.equal(courtCells(state()).length, 56);
  assert.deepEqual(courtCells(state())[8].position, axial([0, 1]));
  for (const n of [6, 8, 10]) {
    const prev = state(n), next = structuredClone(prev); next.positions[0] = [2, 3]; next.ball_holder = 1;
    const before = JSON.stringify([prev, next]);
    const plan = buildTransition(next, prev);
    assert.deepEqual(sampleTransition(plan, 0).poses.map((p) => p.position), prev.positions.map(axial));
    assert.deepEqual(sampleTransition(plan, 1).poses.map((p) => p.position), next.positions.map(axial));
    assert.equal(sampleTransition(plan, 1).attachment, 1);
    assert.equal(JSON.stringify([prev, next]), before);
  }
});

test('facing and velocity distinguish forward, backpedal and lateral shuffle', () => {
  assert.equal(gaitForVelocity([0, 0, 1], 0).kind, 'forward');
  assert.equal(gaitForVelocity([0, 0, -1], 0).kind, 'backward');
  assert.equal(gaitForVelocity([1, 0, 0], 0).kind, 'shuffle');
  assert.equal(gaitForVelocity([0, 0, 0], 2).kind, 'idle');
});

test('neighboring moves swing one foot at a time and hold the other on the court', () => {
  const prev = state();
  const next = structuredClone(prev);
  next.positions[0] = [1, 0];
  const plan = buildTransition(next, prev);
  // This tile is +X from the start. Face along travel, against it, or across it.
  for (const [facing, lead] of [[Math.PI / 2, 0], [-Math.PI / 2, 0], [0, 1], [Math.PI, 0]]) {
    plan.startFacing[0] = plan.facing[0] = facing;
    const sample = t => sampleTransition(plan, t).poses[0];
    const trail = 1 - lead;
    const first = sample(.85 * .25);
    const second = sample(.85 * .75);
    assert.ok(first.feet[lead][1] > .07);
    assert.equal(first.feet[trail][1], 0);
    assert.ok(Math.abs(first.position[0] + first.feet[trail][0] - plan.start[0][0]) < 1e-12);
    assert.ok(second.feet[trail][1] > .07);
    assert.equal(second.feet[lead][1], 0);
    assert.ok(Math.abs(second.position[0] + second.feet[lead][0] - plan.end[0][0]) < 1e-12);
    assert.deepEqual(sample(1).feet, [[0, 0, 0, facing], [0, 0, 0, facing]]);
  }
});

test('turns plant one shoe between steps, including while moving and before a delayed move', () => {
  const prev = state();
  for (const walking of [false, true]) for (const delayed of [false, true]) {
    const next = structuredClone(prev);
    if (walking) next.positions[0] = [1, 0];
    if (delayed) next.last_action_results = { inbounds: [{ completed: false }] };
    const plan = buildTransition(next, prev);
    for (const turn of [Math.PI, -Math.PI, .15]) {
      // The short turn crosses the +/-pi boundary.
      plan.startFacing[0] = Math.PI - .05;
      plan.facing[0] = Math.atan2(Math.sin(plan.startFacing[0] + turn), Math.cos(plan.startFacing[0] + turn));
      const lifted = new Set();
      let lastShoes;
      for (let j = 0; j <= 200; j++) {
        const { position, feet } = sampleTransition(plan, j / 200).poses[0];
        const shoes = feet.map(([dx, lift, dz, yaw], side) => {
          const stance = side ? .14 : -.14;
          return { lift, x: position[0] + dx + stance * Math.cos(yaw),
            z: position[2] + dz - stance * Math.sin(yaw), yaw };
        });
        assert.ok(shoes.some(shoe => shoe.lift === 0));
        shoes.forEach((shoe, side) => {
          if (shoe.lift > 0) lifted.add(side);
          const last = lastShoes?.[side];
          if (last?.lift === 0 && shoe.lift === 0) {
            assert.ok(Math.hypot(shoe.x - last.x, shoe.z - last.z) < 1e-9);
            assert.ok(Math.abs(Math.sin((shoe.yaw - last.yaw) / 2)) < 1e-9);
          }
          if (j === 200) assert.ok(Math.abs(Math.sin((shoe.yaw - plan.facing[0]) / 2)) < 1e-9);
        });
        lastShoes = shoes;
      }
      assert.equal(lifted.size, 2);
    }
  }
});

test('defensive matchups are one-to-one and resist small nearest-player changes', () => {
  const positions = [[0, 0, 0], [2, 0, 0], [.9, 0, 1], [1.1, 0, 1]];
  const old = { 2: 1, 3: 0 };
  const assigned = defensiveAssignments(positions, [0, 1], [2, 3], old);
  assert.deepEqual(assigned, old);
  assert.equal(new Set(Object.values(assigned)).size, 2);
});

test('blocked shots use recorded blocker, keep ball loose, then transfer to recorded rebounder', () => {
  const prev = state(), next = structuredClone(prev); next.ball_holder = 2;
  next.last_action_results = { pre_action_positions: prev.positions, pre_action_ball_holder: 0,
    shots: { 0: { distance: 1, blocked: true, blocker_id: 5, success: false } }, rebound: { winner: 2, target: [1, 2] } };
  const plan = buildTransition(next, prev);
  assert.equal(plan.shot.blocker, 5); assert.equal(plan.shot.kind, 'layup');
  assert.equal(sampleTransition(plan, .5).attachment, null);
  assert.equal(sampleTransition(plan, .65).attachment, null);
  assert.equal(sampleTransition(plan, .8).attachment, 2);
  assert.equal(sampleTransition(plan, 1).attachment, 2);
  assert.deepEqual(sampleTransition(plan, .65), sampleTransition(plan, .65));
});

test('replay style is stable and steals animate to the actual interceptor', () => {
  const prev = state(), next = structuredClone(prev); next.ball_holder = 6;
  next.last_action_results = { turnovers: [{ reason: 'steal', player_id: 0, stolen_by: 6, intended_target: 1 }] };
  const plan = buildTransition(next, prev);
  assert.equal(plan.pass.to, 6); assert.equal(plan.pass.stolen, true);
  assert.equal(plan.pass.style, buildTransition(structuredClone(next), structuredClone(prev)).pass.style);
  const middle = sampleTransition(plan, .35);
  assert.equal(middle.poses[6].gesture, 'steal');
  assert.notEqual(middle.poses[0].gesture, 'pass');
  assert.equal(applyGuarding(middle, plan, 1000).poses[6].gesture, 'steal');
  assert.equal(sampleTransition(plan, .8).attachment, 6);
});

test('missing legacy metadata degrades without inventing blocker or rebound possession', () => {
  const s = state(); s.ball_holder = null; s.last_action_results = { shots: { 0: { distance: 2, blocked: true } } };
  const plan = buildTransition(s);
  assert.equal(plan.shot.blocker, null); assert.equal(plan.rebound, null);
  assert.equal(sampleTransition(plan, 1).attachment, null);
  for (const t of [0, .22, .52, .76, .94, 1]) assert.ok(sampleTransition(plan, t).ball.every(Number.isFinite));
});

test('referee holds the check ball above its authoritative court location without assigning a player', () => {
  const prev = state(), next = {...prev, ball_holder:null, game_phase:'check_setup',check_position:[4,3],last_action_results:{pre_action_ball_holder:null}};
  const plan = buildTransition(next,prev);
  assert.equal(plan.holder,null);
  const final=sampleTransition(plan,1), expected=axial(next.check_position);expected[1]=1.18;
  assert.equal(final.attachment,null);assert.deepEqual(final.ball,expected);
  assert.ok(final.referee);
  assert.equal(next.ball_holder,null);
});

test('setup, waiting for the check, and pickup use the live movement cadence', () => {
  const prev = { ...state(), ball_holder: null, check_position: [4, 3] };
  const next = structuredClone(prev);
  next.positions[0] = [0, -1];
  const live = buildTransition(next, prev);
  for (const [from, to, check] of [
    ['check_setup', 'check_setup', { setup: true }],
    ['check_setup', 'awaiting_check', { setup: true }],
    ['awaiting_check', 'awaiting_check', { completed: false }],
    ['awaiting_check', 'live', { completed: true, pickup_player: 0 }],
  ]) {
    const plan = buildTransition({
      ...next, game_phase: to, ball_holder: check.completed ? 0 : null,
      last_action_results: { checks: [check] },
    }, { ...prev, game_phase: from });
    for (const t of [.2, .6, .85, 1]) {
      const actual = sampleTransition(plan, t).poses[0];
      const expected = sampleTransition(live, t).poses[0];
      assert.deepEqual(actual.position, expected.position);
      assert.deepEqual(actual.feet, expected.feet);
    }
  }
});

test('check handoff leaves the referee, reaches the recorded player and then resumes dribbling', () => {
  const waiting = {...state(), game_phase:'awaiting_check', ball_holder:null, check_position:[4,3]};
  const heldPlan=buildTransition(waiting,waiting), held=sampleTransition(heldPlan,1);
  assert.deepEqual(held.ball,held.referee.ball);
  const live={...waiting,game_phase:'live',ball_holder:2,last_action_results:{checks:[{completed:true,pickup_player:2}]}};
  const plan=buildTransition(live,waiting);
  const start=sampleTransition(plan,0), mid=sampleTransition(plan,.5), end=sampleTransition(plan,1);
  assert.deepEqual(start.ball,held.ball); assert.equal(mid.attachment,null);
  assert.equal(mid.phase,'check'); assert.ok(mid.referee);
  assert.equal(end.attachment,2); assert.equal(end.referee,null);
  const caught=sampleTransition(plan,.75);
  assert.deepEqual(applyDribble(caught,plan,300).ball,caught.ball);
  for(const boundary of [.2,.7,.85,.94]) {
    const a=sampleTransition(plan,boundary-1e-7).ball,b=sampleTransition(plan,boundary+1e-7).ball;
    assert.ok(Math.hypot(...a.map((v,i)=>v-b[i]))<1e-4);
  }
  assert.equal(sampleTransition(buildTransition({...waiting,game_phase:'awaiting_inbound'},null),1).referee,null);
});

test('rebound trajectory includes its recorded target and remains continuous at phase boundaries', () => {
  const prev=state(),next=structuredClone(prev);next.ball_holder=2;
  next.last_action_results={shots:{0:{distance:1,blocked:true,blocker_id:5}},rebound:{winner:2,target:[2,2]}};
  const plan=buildTransition(next,prev),target=axial([2,2]);target[1]=.18;
  assert.deepEqual(sampleTransition(plan,.64).ball,target);
  for(const boundary of [.22,.52,.64,.76,.94]){
    const a=sampleTransition(plan,boundary-1e-7).ball,b=sampleTransition(plan,boundary+1e-7).ball;
    assert.ok(Math.hypot(...a.map((v,i)=>v-b[i]))<1e-4,`ball discontinuity at ${boundary}`);
  }
});
