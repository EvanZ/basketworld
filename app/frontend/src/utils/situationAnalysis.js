// Deliberately exclude diagnostic probabilities: a preview may resample its AR
// context without changing the basketball situation being compared.
export function analysisContext({ state, draft, selected, token, playerDeterministic, opponentDeterministic }) {
  const fields = ['run_id', 'unified_policy_name', 'opponent_unified_policy_name', 'replay_session_id',
    'step_count', 'positions', 'ball_holder', 'shot_clock', 'game_clock_remaining', 'elapsed_game_clock_seconds',
    'team_a_score', 'team_b_score', 'done', 'game_phase', 'offense_team',
    'clearance_achieved', 'offense_clearance', 'league_rosters', 'player_episode_skills',
    'player_shooting_skills', 'player_rebound_skills', 'shot_defense_parameters', 'shot_pressure_max', 'environment_config'];
  const current = Object.fromEntries(fields.map(key => [key, state?.[key]]));
  return JSON.stringify([token, selected, draft, playerDeterministic, opponentDeterministic, current]);
}
export function actionLabel(action, metadata) {
  const directions = ['E', 'NE', 'NW', 'W', 'SW', 'SE'];
  if (action === 0) return 'Stay';
  if (action === 7) return 'Shoot';
  if (action < 7) return `Move ${directions[action - 1]}`;
  const receiver = metadata.pass_targets?.[metadata.selected_player]?.[action - 8];
  return receiver == null || receiver < 0 ? `Pass ${directions[action - 8]}` : `Pass to ${playerLabel(receiver, metadata)}`;
}
export function playerLabel(id, metadata) {
  const surname = String(metadata.names?.[id] || `Player ${id}`).trim().split(/\s+/).at(-1);
  return `#${metadata.numbers?.[id] ?? id} ${surname}`;
}
export function sortedActions(rows, key, descending) {
  return [...rows].sort((a, b) => {
    if (a[key] == null) return b[key] == null ? a.action - b.action : 1;
    if (b[key] == null) return -1;
    return (typeof a[key] === 'string' ? a[key].localeCompare(b[key]) : a[key] - b[key]) * (descending ? -1 : 1) || a.action - b.action;
  });
}
