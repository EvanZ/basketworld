import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
const source = await readFile(new URL('../src/three/policyOverlay.js', import.meta.url), 'utf8');
const {buildPolicyLabels,layoutPolicyLabels}=await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
const state={positions:[[1,2],[2,3]],ball_holder:0,team_a_ids:[0],team_b_ids:[1]};
const props=()=>({state,probabilities:{0:Array(14).fill(.1),1:Array(14).fill(.2)},visibleIds:[0,1],makeProbability:.437,names:{0:'Alex Mitchell'},numbers:{0:7}});
test('3D policies distinguish action probability from conditional shooting percentage',()=>{
  const labels=buildPolicyLabels(props());
  const holder=labels.find(l=>l.key==='player-0'),other=labels.find(l=>l.key==='player-1');
  assert.equal(holder.title,'#7 Mitchell');
  assert.deepEqual(holder.rows.map(r=>r.text),['Stay 0.100','Shoot 0.100']);
  assert.equal(labels.find(l=>l.key==='fg-0').title,'44%');
  assert.deepEqual(other.rows.map(r=>r.text),['Stay 0.200']);
  assert.deepEqual(labels.find(l=>l.key==='direction-0-0').direction,[1,0]);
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
  assert.equal(labels.find(l=>l.key==='player-0').rows[0].text,'Stay 0.000');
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
