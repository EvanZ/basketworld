export const initial = {
  positions: [[1,4],[3,2],[3,5],[5,4],[1,3],[2,2],[2,5],[4,4]], basket_position: [-2,4],
  court_width: 11, court_height: 9, ball_holder: 0, offense_ids: [0,1,2,3], defense_ids: [4,5,6,7],
  team_a_ids:[0,1,2,3], team_b_ids:[4,5,6,7], user_player_ids:[0,1,2,3], ai_player_ids:[4,5,6,7],
  enable_multi_possession: true, episode_end_mode:'game_clock', game_clock_remaining:124, shot_clock:18,
  user_score: 12, ai_score: 10, team_a_score:12, team_b_score:10, offense_team:'team_a', offense_label:'user',
  team_ownership:{team_a:'user',team_b:'ai'}, game_phase:'live', last_action_results:{},
  three_point_distance:5, three_point_short_distance:4, three_point_hexes:[],
};
export function fixture(kind, n=8) {
  const prev = structuredClone(initial);
  if (n !== 8) {
    prev.positions = [[1,4],[3,2],[3,5],[5,4],[4,6],[1,3],[2,2],[2,5],[4,4],[3,6]].slice(0,n);
    prev.offense_ids = prev.team_a_ids = prev.user_player_ids = Array.from({length:n/2},(_,i)=>i);
    prev.defense_ids = prev.team_b_ids = prev.ai_player_ids = Array.from({length:n/2},(_,i)=>i+n/2);
  }
  if (['layup','block','rebound','dunk'].includes(kind)) prev.positions[0] = kind==='dunk'?[-2,4]:[-1,4];
  if (kind==='block') prev.positions[n/2]=[-1,3];
  const next = structuredClone(prev); next.shot_clock--; next.game_clock_remaining--;
  next.last_action_results={pre_action_positions:structuredClone(prev.positions),pre_action_ball_holder:0};
  if(kind==='move') next.positions=prev.positions.map(([q,r],i)=>[q+(i%2?0:1),r+(i%2?1:0)]);
  if(kind==='pass') {next.ball_holder=1;next.last_action_results.passes={0:{success:true,target:1}};}
  if(kind==='steal') {next.ball_holder=n/2;next.last_action_results.turnovers=[{player_id:0,reason:'steal',stolen_by:n/2,intended_target:1}];}
  if(['shot','layup','dunk','block','rebound'].includes(kind)) {
    next.last_action_results.shots={0:{distance:kind==='shot'?3:kind==='dunk'?0:1,is_dunk:kind==='dunk',success:!['block','rebound'].includes(kind),blocked:kind==='block',blocker_id:kind==='block'?n/2:-1}};
    if(['block','rebound'].includes(kind)) {
      next.ball_holder=kind==='block'?1:n/2;
      next.positions[next.ball_holder]=[0,4];
      next.last_action_results.rebound={winner:next.ball_holder,target:[0,4],offensive:kind==='block',defensive:kind==='rebound'};
    } else {next.ball_holder=n/2;next.user_score+=2;next.team_a_score+=2;}
  }
  return [prev,next];
}
