from copy import deepcopy

import numpy as np
import pytest

from basketworld_jax.box_score import empty_box_score, record_event
from basketworld_jax.eval.season_ratings import calculate_ratings, summarize_season
from basketworld_jax.eval.season_schedule import build_season_schedule
from tests.test_jax_season_foundations import snapshot, game_result


def test_contest_ties_and_block_use_independent_reproducible_credit():
    from basketworld_jax.env.minimal import SHOT_TYPE_DUNK
    event=dict(shot_attempt=1,shot_success=0,shot_shooter=0,shot_type=SHOT_TYPE_DUNK,shot_value=2,
               shot_blocked=1,shot_blocker=4,shot_rim_contest_candidates=(1<<3)|(1<<4))
    credits=[]
    for seed in range(100):
        first=[empty_box_score() for _ in range(6)]
        second=deepcopy(first)
        for rows in (first,second):
            record_event(rows,[0,0],event,prior_offense_team=0,attribution_seed=seed,step=3)
        assert first==second
        assert first[0]['fga']==first[0]['dunk_a']==1
        assert first[4]['blk']==1
        assert sum(p['rim_contests'] for p in first)==1
        assert sum(p['perimeter_contests'] for p in first)==0
        credits.append(first[3]['rim_contests'])
    assert 30 < sum(credits) < 70


def test_standings_shared_ranks_weighted_percentages_and_team_events():
    league=snapshot(count=3)
    schedule=build_season_schedule(league,2)
    results=[game_result(schedule,i) for i in range(len(schedule['games']))]
    # Every game is tied and all players appear in four completed games.
    summary=summarize_season(league,results)
    assert {row['rank'] for row in summary['standings']}=={1}
    assert {row['win_percentage'] for row in summary['standings']}=={50.}
    for row in summary['standings']:
        assert row['games']==4
        assert row['totals']['pts']==16
        assert row['totals']['tov']==4
        assert row['per_game']['pts']==4
        assert row['points_per_possession']==2
    assert any(row['percentages']['fg'] is None for row in summary['players'])


def test_ratings_recover_known_strength_and_cluster_bootstrap():
    league=snapshot(count=6)
    schedule=build_season_schedule(league,37)
    results=[]
    strength=dict(zip(schedule['team_ids'],[-10,-6,-2,2,6,10]))
    for index,game in enumerate(schedule['games']):
        result=game_result(schedule,index)
        diff=strength[game['team_a_id']]-strength[game['team_b_id']] + (3 if game['starting_team']=='team_a' else -3)
        result['teams'][0].update(points=100+diff,possessions=100)
        result['teams'][1].update(points=100,possessions=100)
        results.append(result)
    settings=dict(version='test',bootstrap_samples=100,bootstrap_seed=4,confidence_level=.95,minimum_valid_fraction=.9)
    result=calculate_ratings(schedule,results,settings)
    assert result['available']
    assert sum(row['rating'] for row in result['teams'].values())==pytest.approx(0)
    for team,row in result['teams'].items():
        assert row['rating']==pytest.approx(strength[team])
    assert result==calculate_ratings(schedule,list(reversed(results)),settings)
    assert result['coefficients']['opening_advantage']==pytest.approx(3)
    assert result['residuals']['rmse']==pytest.approx(0,abs=1e-10)
    swapped_schedule=deepcopy(schedule)
    swapped_results=deepcopy(results)
    for game in swapped_schedule['games']:
        game['starting_team']='team_b' if game['starting_team']=='team_a' else 'team_a'
    for game in swapped_results:
        game['teams'].reverse()
    swapped = calculate_ratings(swapped_schedule,swapped_results,settings)
    # Reversing the outcome orientation reverses residual signs, while team
    # strength, uncertainty, and the opening-possession effect stay invariant.
    assert result['teams'] == swapped['teams']
    assert result['coefficients'] == swapped['coefficients']
    assert swapped['residuals']['mean'] == pytest.approx(-result['residuals']['mean'])
    assert swapped['residuals']['rmse'] == pytest.approx(result['residuals']['rmse'])
    assert result['interval_available']
    assert calculate_ratings(schedule,results,settings,should_stop=lambda:True) is None
    assert not calculate_ratings(schedule,results[:-1],settings)['available']
    results[0]['teams'][0]['possessions']=0
    assert not calculate_ratings(schedule,results,settings)['available']


def test_two_team_schedule_has_point_estimates_but_no_bootstrap_interval():
    schedule=build_season_schedule(snapshot(count=2),9)
    result=calculate_ratings(schedule,[game_result(schedule,i) for i in range(2)],dict(version='test',bootstrap_samples=2000))
    assert result['available']
    assert not result['interval_available']
    assert 'three distinct' in result['interval_reason']


def test_rim_credit_requires_actual_applied_suppression():
    from tests.test_jax_rim_protection import profile
    assert int(profile()['rim_contest_candidates'][0,0])==2
    assert int(profile(rim_protection_contest_base=0)['rim_contest_candidates'][0,0])==0
    assert int(profile(defender=(2,0))['rim_contest_candidates'][0,0])==0
    assert int(profile(rim_protection_enabled=False)['rim_contest_candidates'][0,0])==0
    assert int(profile()['perimeter_contest_candidates'][0,0])==0


def test_perimeter_credit_respects_release_geometry_and_disabled_pressure():
    from tests.test_jax_rim_protection import profile
    shot = dict(shooter=(2,0),defender=(1,0),shot_pressure_enabled=True,
                shot_pressure_max=.75,shot_pressure_cos_threshold=0.)
    assert int(profile(**shot)['perimeter_contest_candidates'][0,0])==2
    assert int(profile(**{**shot,'shot_pressure_enabled':False})['perimeter_contest_candidates'][0,0])==0
    assert int(profile(**{**shot,'shot_pressure_max':0.})['perimeter_contest_candidates'][0,0])==0
    assert int(profile(**{**shot,'defender':(3,0)})['perimeter_contest_candidates'][0,0])==0


def test_contest_diagnostics_do_not_change_gameplay(monkeypatch):
    import jax
    import jax.numpy as jnp
    from basketworld.domain import ActionType
    from basketworld_jax.env import minimal
    from tests.test_jax_pressure_metrics import fixture
    static, batch = fixture()
    static = static._replace(rim_protection_enabled=jnp.int8(1),
                             rim_protection_contest_base=jnp.float32(.25))
    state = jax.tree.map(lambda value:value[0], batch)
    basket = np.asarray(static.basket_position)
    state = state._replace(positions=jnp.asarray(np.stack([
        basket, basket+[0,-3], basket+[1,-1], basket+[2,-3]])),
        clearance_achieved=jnp.int8(1), layup_pct=jnp.full_like(state.layup_pct,.8))
    actions = jnp.zeros(4,jnp.int32).at[0].set(ActionType.SHOOT.value)
    original = minimal.build_shot_profile_batch
    def without_diagnostics(*args):
        profile = original(*args)
        for key in ('perimeter_contest_candidates','rim_contest_candidates'):
            profile[key] = jnp.zeros_like(profile[key])
        return profile
    with jax.disable_jit():
        before = minimal._step_single_minimal(static,state,actions,jax.random.PRNGKey(17),jax,jnp)
        monkeypatch.setattr(minimal,'build_shot_profile_batch',without_diagnostics)
        after = minimal._step_single_minimal(static,state,actions,jax.random.PRNGKey(17),jax,jnp)
    assert bool(before.shot_attempt)
    assert int(before.shot_rim_contest_candidates) == 1<<2
    before = before._replace(shot_perimeter_contest_candidates=jnp.int32(0),shot_rim_contest_candidates=jnp.int32(0))
    for first,second in zip(jax.tree.leaves(before),jax.tree.leaves(after),strict=True):
        np.testing.assert_array_equal(first,second)
