import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
const source = (await readFile(new URL('../src/three/policyOverlay.js', import.meta.url), 'utf8'))
  .replace('../utils/probabilityFormat.mjs', new URL('../src/utils/probabilityFormat.mjs', import.meta.url).href);
const {buildPolicyLabels,layoutPolicyLabels}=await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
const state={positions:[[1,2],[2,3]],ball_holder:0,team_a_ids:[0],team_b_ids:[1]};
const props=()=>({state,probabilities:{0:Array(14).fill(.1),1:Array(14).fill(.2)},visibleIds:[0,1],makeProbability:.437,names:{0:'Alex Mitchell'},numbers:{0:7}});
test('3D policies distinguish action probability from conditional shooting percentage',()=>{
  const labels=buildPolicyLabels(props());
  const holder=labels.find(l=>l.key==='player-0'),other=labels.find(l=>l.key==='player-1');
  assert.equal(holder.title,'#7 Mitchell');
  assert.deepEqual(holder.rows.map(r=>r.text),['Stay 10.0%']);
  const shot=labels.find(l=>l.key==='shoot-0');
  assert.equal(shot.shoot,true);
  assert.equal(shot.title,'Shoot 10.0%');
  assert.deepEqual(shot.rows,[]);
  assert.equal(labels.find(l=>l.key==='fg-0').title,'44%');
  assert.deepEqual(other.rows.map(r=>r.text),['Stay 20.0%']);
  assert.deepEqual(labels.find(l=>l.key==='direction-0-0').direction,[1,0]);
  assert.equal(labels.find(l=>l.key==='direction-0-0').title,'#7 E 10.0%');
  assert.equal(labels.find(l=>l.key==='direction-0-0').move,true);
  assert.equal(labels.find(l=>l.key==='direction-0-0').moveProbability,.1);
  assert.equal(labels.find(l=>l.key==='direction-0-0').percentage,'10.0%');
  assert.deepEqual(labels.find(l=>l.key==='direction-0-5').direction,[0,1]);
});
test('visibility, legality, missing data and zero probabilities are respected',()=>{
  const alwaysVisible=buildPolicyLabels({...props(),visibleIds:[]});
  assert.equal(alwaysVisible.length,1);assert.equal(alwaysVisible[0].title,'44%');assert.equal(alwaysVisible[0].floor,true);
  assert.deepEqual(buildPolicyLabels({...props(),probabilities:null,makeProbability:null}),[]);
  const input=props();input.state={...state,action_mask:{0:Array(14).fill(1)}};
  input.state.action_mask[0][1]=0;input.state.action_mask[0][8]=0;input.probabilities[0][0]=0;
  const labels=buildPolicyLabels(input);
  assert.ok(!labels.some(l=>l.key==='direction-0-0'));
  assert.equal(labels.find(l=>l.key==='player-0').rows[0].text,'Stay 0.0%');
  const makeOnly=buildPolicyLabels({...props(),probabilities:null});
  assert.equal(makeOnly.length,1);assert.equal(makeOnly[0].title,'44%');
  assert.deepEqual(buildPolicyLabels({...props(),probabilities:null,state:{...state,ball_holder:null}}),[]);
  assert.equal(buildPolicyLabels({...props(),visibleIds:[],makeProbability:0})[0].title,'0%');
  const changedHolder=buildPolicyLabels({...props(),visibleIds:[],state:{...state,ball_holder:1}});
  assert.equal(changedHolder[0].playerId,1);
});
test('label layout separates colliding labels and stays inside the viewport',()=>{
  const items=Array.from({length:8},(_,i)=>({key:String(i),anchor:[400,400],width:90,height:49,direction:[1,0]}));
  const placed=layoutPolicyLabels(items,980,900);
  for(const [i,a]of placed.entries()){
    assert.ok(a.x>=0&&a.y>=0&&a.x+a.width<=980&&a.y+a.height<=900);
    for(const b of placed.slice(i+1))assert.ok(a.x+a.width<=b.x||b.x+b.width<=a.x||a.y+a.height<=b.y||b.y+b.height<=a.y);
  }
});
test('Situation rebound labels remain visible without policy labels and follow current team roles',()=>{
  const input={...props(),visibleIds:[],state:{...state,league_rosters:{teams:{team_a:{name:'Vista Gold'},team_b:{name:'Harbor Bay Embers'}}},
    situation_rebounds:{available:true,player_probs:{0:.12,1:.88},offense_team:'team_b',orb_probability:.88,drb_probability:.12}}};
  const labels=buildPolicyLabels(input);
  assert.equal(labels.find(l=>l.key==='rebound-0').rows[0].text,'REB 12.0%');
  assert.equal(labels.find(l=>l.key==='rebound-1').rows[0].text,'REB 88.0%');
  assert.equal(labels.find(l=>l.summary).title,'');
  assert.deepEqual(labels.find(l=>l.summary).rows.map(r=>r.text),['Embers ORB 88.0%','Gold DRB 12.0%']);
  assert.equal(labels.find(l=>l.floor).title,'44%');
  assert.ok(!buildPolicyLabels({...input,state}).some(l=>l.rebound||l.summary),'Pending/absent diagnostics clear rebound labels');
  input.state.situation_rebounds={available:false,reason:'Rebounds are disabled'};
  const disabled=buildPolicyLabels(input);
  assert.ok(!disabled.some(l=>l.rebound));
  assert.equal(disabled.find(l=>l.summary).rows[0].text,'Rebounds are disabled');
});
test('pointer passes name the actual teammate, independently of compass direction and team ordering',()=>{
  const input={...props(),state:{positions:[[0,0],[-2,0],[0,3],[3,0]],ball_holder:0,
    offense_ids:[3,0,2],defense_ids:[1],pass_mode:'pointer_targeted',action_mask:{0:Array(14).fill(1)}},
    names:{2:'Sam Jones',3:'Mike Brown'},numbers:{2:21,3:8},visibleIds:[0]};
  input.state.action_mask[0].fill(0,10);
  input.probabilities[0][8]=.37;input.probabilities[0][9]=0;
  const labels=buildPolicyLabels(input), passes=labels.filter(l=>l.pass);
  assert.deepEqual(passes.map(l=>l.receiverId),[2,3]);
  assert.equal(passes[0].title,'#21 Jones');
  assert.equal(passes[0].rows[0].text,'Pass 37.0%');
  assert.equal(passes[1].rows[0].text,'Pass 0.0%');
  assert.ok(labels.filter(l=>l.key.startsWith('direction-')).every(l=>l.rows.length===0 && /^#\d+ [A-Z]+ \d+\.\d%$/.test(l.title)));
  assert.equal(buildPolicyLabels({...input,visibleIds:[1]}).filter(l=>l.pass).length,0);
  assert.equal(buildPolicyLabels({...input,state:{...input.state,ball_holder:null}}).filter(l=>l.pass).length,0);
});
test('directional recordings resolve the saved nearest or best-EV receiver and preserve untargeted passes',()=>{
  const input={...props(),visibleIds:[0],state:{positions:[[0,0],[1,0],[2,0]],ball_holder:0,
    offense_ids:[0,2,1],pass_mode:'directional',ep_by_player:{1:.5,2:1.5}}};
  const passes=buildPolicyLabels(input).filter(l=>l.pass);
  assert.equal(passes[0].receiverId,1);
  assert.equal(passes.find(l=>l.key==='pass-0-3').receiverId,null);
  input.state.pass_target_strategy='best_ev';
  assert.equal(buildPolicyLabels(input).find(l=>l.key==='pass-0-0').receiverId,2);
  input.state.pass_steal_probabilities={2:.9};
  assert.equal(buildPolicyLabels(input).find(l=>l.key==='pass-0-0').receiverId,1);
});
