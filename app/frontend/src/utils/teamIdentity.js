// Team identities follow stable rosters, never the current offense/defense role.
export function teamDisplayNames(state, { nicknameOnly = false } = {}) {
  const roster = state?.league_rosters;
  const teams = roster?.teams || {};
  const nameFor = (id, ids) => {
    if (id) {
      const team = Object.values(teams).find(team => team.id === id);
      if (team?.name) return team.name;
    }
    for (const key of ['team_a', 'team_b']) {
      if (ids?.length && state?.[`${key}_ids`]?.includes(ids[0])) return teams[key]?.name;
    }
    return null;
  };
  const names = {
    player: nameFor(roster?.player_roster_id, state?.user_player_ids) || 'Player',
    ai: nameFor(roster?.opponent_roster_id, state?.ai_player_ids) || 'AI',
    opponent: nameFor(roster?.opponent_roster_id, state?.ai_player_ids) || 'Opponent',
    team_a: teams.team_a?.name || 'Blue',
    team_b: teams.team_b?.name || 'Red',
  };
  // Generated league names end with a single-word nickname, after the place name.
  return nicknameOnly
    ? Object.fromEntries(Object.entries(names).map(([key, name]) => [key, name.trim().split(/\s+/).at(-1)]))
    : names;
}
