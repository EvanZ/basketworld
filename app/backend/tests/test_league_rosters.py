from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from app.backend.league_rosters import league_catalog, prepare_rosters
from app.backend.routes import lifecycle_routes
from app.backend.schemas import LoadLeagueRostersRequest
from app.backend.state import GameState
from app.backend.tests.test_jax_dev_runtime import _make_runtime
from basketworld.domain import Team
from basketworld_jax.eval.skills import ACTIVE_PLAYER_SKILL_REGISTRY
from basketworld_jax.leagues import canonical_bytes, generate_league, snapshot_digest


def snapshot_for(size=3, rules=None):
    snapshot = {**generate_league(name='Test league', team_count=2, team_size=size,
                                  seed=42, rules=rules), 'version': 1}
    snapshot['sha256'] = snapshot_digest(snapshot)
    return snapshot


@pytest.mark.parametrize('size', [3, 4, 5])
@pytest.mark.parametrize('user_is_a', [True, False])
def test_exact_profiles_follow_stable_slots_including_mirrors(size, user_is_a):
    snapshot = snapshot_for(size, rules={'rim_protection_enabled': True, 'contested_shooting_enabled': True})
    runtime = SimpleNamespace(n_players=2 * size, user_team_is_a=user_is_a,
                              _team_ids=lambda is_a: list(range(0, size) if is_a else range(size, 2 * size)))
    roster = snapshot['rosters'][0]
    updates, identity = prepare_rosters(runtime, snapshot, roster['id'], roster['id'])
    players = {p['id']: p for p in snapshot['players']}
    for side in (True, False):
        for slot, member in zip(runtime._team_ids(side), roster['members']):
            assert identity['players'][str(slot)]['id'] == member['player_id']
            assert identity['players'][str(slot)]['jersey_number'] == member['jersey_number']
            for d in ACTIVE_PLAYER_SKILL_REGISTRY.descriptors:
                assert updates[d.runtime_field][0, slot] == pytest.approx(players[member['player_id']]['skills'].get(d.key, 0.))


def test_saved_checkpoint_snapshot_and_reset_lifecycle(tmp_path, monkeypatch):
    runtime = _make_runtime(user_team=Team.DEFENSE)
    snapshot = snapshot_for()
    path = tmp_path / 'league.json'
    path.write_bytes(canonical_bytes(snapshot))
    runtime.unified_policy.metadata['trainer_config'] = {
        'league_reference': {k: snapshot[k] for k in ('league_id', 'version', 'sha256')},
    }
    state = GameState()
    state.jax_runtime = runtime
    state.unified_policy = runtime.unified_policy
    state.defense_policy = runtime.opponent_policy
    state.unified_policy_path = str(tmp_path)
    state.run_id, state.unified_policy_key = 'test-run', 'checkpoint-1'
    monkeypatch.setattr(lifecycle_routes, 'game_state', state)
    assert league_catalog(state)['available']
    request = LoadLeagueRostersRequest(run_id=state.run_id, policy_name=state.unified_policy_key,
                                      league_sha256=snapshot['sha256'],
                                      player_roster_id=snapshot['rosters'][0]['id'],
                                      opponent_roster_id=snapshot['rosters'][1]['id'])
    body = lifecycle_routes.load_league_rosters(request)
    identity = body['state']['league_rosters']
    assert identity['teams']['team_b']['id'] == request.player_roster_id
    assert body['state']['box_score']['player']['name'] == snapshot['rosters'][0]['name']
    before = {d.runtime_field: np.array(getattr(runtime.state, d.runtime_field))
              for d in ACTIVE_PLAYER_SKILL_REGISTRY.descriptors}
    runtime.reset(seed=999)
    for field, values in before.items():
        np.testing.assert_array_equal(getattr(runtime.state, field), values)
    assert runtime.get_full_game_state(state, compact=True)['league_rosters'] == identity
    # Invalid/stale selection must not replace the loaded game.
    request.player_roster_id = 'missing'
    with pytest.raises(HTTPException):
        lifecycle_routes.load_league_rosters(request)
    assert runtime.league_roster_identity == identity
    request.policy_name = 'older-checkpoint'
    with pytest.raises(HTTPException) as exc:
        lifecycle_routes.load_league_rosters(request)
    assert exc.value.status_code == 409
    random_request = LoadLeagueRostersRequest(run_id=state.run_id, policy_name=state.unified_policy_key)
    assert lifecycle_routes.load_league_rosters(random_request)['state']['league_rosters'] == {}
    assert runtime.league_roster_updates is None
    # Never substitute a mutable league or silently accept a corrupt snapshot.
    snapshot['name'] = 'tampered'
    path.write_bytes(canonical_bytes(snapshot))
    assert not league_catalog(state)['available']
    path.unlink()
    assert 'missing' in league_catalog(state)['reason']
    runtime.unified_policy.metadata.pop('trainer_config')
    assert 'not trained' in league_catalog(state)['reason']
