import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const source = await readFile(new URL('../src/utils/teamIdentity.js', import.meta.url), 'utf8');
const { teamDisplayNames } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);

test('roster labels follow ownership rather than changing offense or team A', () => {
  const state = {
    league_rosters: {
      player_roster_id: 'b', opponent_roster_id: 'a',
      teams: { team_a: { id: 'a', name: 'Harbor Bay Knights' }, team_b: { id: 'b', name: 'Desert Springs Chargers' } },
    },
    team_a_ids: [0, 1], team_b_ids: [2, 3], user_player_ids: [2, 3], ai_player_ids: [0, 1],
    offense_ids: [0, 1], defense_ids: [2, 3],
  };
  const names = teamDisplayNames(state);
  assert.equal(names.player, 'Desert Springs Chargers');
  assert.equal(names.ai, 'Harbor Bay Knights');
  assert.equal(names.team_a, 'Harbor Bay Knights');
  assert.deepEqual(teamDisplayNames(state, { nicknameOnly: true }), {
    player: 'Chargers', ai: 'Knights', opponent: 'Knights', team_a: 'Knights', team_b: 'Chargers',
  });
  assert.deepEqual(teamDisplayNames({ ...state, offense_ids: [2, 3], defense_ids: [0, 1] }), names);
  delete state.league_rosters.player_roster_id;
  delete state.league_rosters.opponent_roster_id;
  assert.deepEqual(teamDisplayNames(state), names);
});

test('mirror rosters keep their name on both sides; random play restores default labels', () => {
  const team = { id: 'a', name: 'Vista Gold' };
  const names = teamDisplayNames({ league_rosters: { player_roster_id: 'a', opponent_roster_id: 'a', teams: { team_a: team, team_b: team } } });
  assert.equal(names.player, 'Vista Gold');
  assert.equal(names.ai, 'Vista Gold');
  assert.deepEqual(teamDisplayNames({ league_rosters: {} }), { player: 'Player', ai: 'AI', opponent: 'Opponent', team_a: 'Blue', team_b: 'Red' });
});
