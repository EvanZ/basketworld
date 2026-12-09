from copy import deepcopy
import json

import numpy as np
import pytest

from basketworld_jax.eval.season_skill_ratings import calculate_skill_ratings, default_settings, _matchup_outcome
from basketworld_jax.eval.season_schedule import build_season_schedule
from tests.test_jax_season_foundations import snapshot, game_result


def sample(size=4, count=32):
    league = snapshot(size=size, count=count, skills=True)
    schedule = build_season_schedule(league, 419)
    players = {p['id']:p for p in league['players']}
    keys = [s['key'] for s in league['skill_descriptors']]
    values = np.array([[p['skills'][k] for k in keys] for p in league['players']])
    raw = np.linspace(-3,4,len(keys))/values.std(axis=0)
    strength = {t['id']:np.array([[players[m['player_id']]['skills'][k] for k in keys] for m in t['members']]).mean(axis=0)@raw for t in league['rosters']}
    results = []
    for index,g in enumerate(schedule['games']):
        result = game_result(schedule,index)
        diff = strength[g['team_a_id']]-strength[g['team_b_id']] + (2 if g['starting_team']=='team_a' else -2)
        result['teams'][0].update(points=100+diff, possessions=100)
        result['teams'][1].update(points=100, possessions=100)
        results.append(result)
    settings = {**default_settings(schedule), 'bootstrap_samples':40, 'alphas':[1e-10]}
    return league,schedule,results,settings,raw


def test_win_score_outcome_counts_ties_as_half_and_ignores_margin():
    a = {'points': 20, 'possessions': 10}
    b = {'points': 19, 'possessions': 12}
    assert _matchup_outcome(a, b, 'win_score') == 50
    assert _matchup_outcome(b, a, 'win_score') == -50
    assert _matchup_outcome(a, {**b, 'points': 20}, 'win_score') == 0
    assert _matchup_outcome({**a, 'points': 100}, b, 'win_score') == 50


def test_win_score_regression_is_separate_deterministic_and_orientation_invariant():
    league, schedule, results, settings, _ = sample()
    result = calculate_skill_ratings(league, schedule, results, settings, outcome='win_score')
    assert result['available'], result
    assert result['outcome'] == 'win_score'
    assert result['estimator_version'] == 'season_skill_win_score_ridge_v1'
    assert 'win-score percentage points' in result['units']
    assert result == calculate_skill_ratings(league, schedule, list(reversed(results)), settings, outcome='win_score')
    swapped = deepcopy(schedule); swapped_results = deepcopy(results)
    for game in swapped['games']:
        game['team_a_id'], game['team_b_id'] = game['team_b_id'], game['team_a_id']
        game['starting_team'] = 'team_b' if game['starting_team'] == 'team_a' else 'team_a'
    for game in swapped_results: game['teams'].reverse()
    swapped_report = calculate_skill_ratings(league, swapped, swapped_results, settings, outcome='win_score')
    assert swapped_report['skills'] == result['skills']
    assert swapped_report['players'] == result['players']
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('size',[3,4,5])
def test_known_effects_player_centering_and_team_size(size):
    league,schedule,results,settings,raw = sample(size)
    output = calculate_skill_ratings(league,schedule,results,settings)
    assert output['available'],output
    assert output['opening_advantage'] == pytest.approx(2)
    assert output['validation']['rmse'] < 1e-5
    assert output['uncertainty']['available']
    keys = [s['key'] for s in league['skill_descriptors']]
    np.testing.assert_allclose([output['skills'][k]['raw_coefficient'] for k in keys],raw,rtol=1e-7)
    assert sum(p['rating'] for p in output['players'].values()) == pytest.approx(0,abs=1e-9)
    for roster in league['rosters']:
        team_sum = sum(output['players'][m['player_id']]['rating'] for m in roster['members'])
        assert team_sum == pytest.approx(output['teams'][roster['id']]['predicted_rating'])
    for p in league['players']:
        row=output['players'][p['id']]
        expected=sum(raw[k]*(p['skills'][key]-output['normalization']['mean'][key])/size for k,key in enumerate(keys))
        assert row['rating'] == pytest.approx(expected,abs=1e-7)
        assert sum(row['contributions'].values()) == pytest.approx(row['rating'])
        assert row['lower'] <= row['upper']
    assert sorted(p['rank'] for p in output['players'].values()) == list(range(1,len(league['players'])+1))
    json.dumps(output,allow_nan=False)


def test_determinism_orientation_and_team_cluster_uncertainty():
    league,schedule,results,settings,_=sample()
    settings['alphas']=[.0001,.01,1.]
    rng=np.random.default_rng(22)
    team_noise={t:rng.normal(0,3) for t in schedule['team_ids']}
    for g in results:
        a,b=g['teams']
        a['points']+=team_noise[a['team_id']]-team_noise[b['team_id']]+rng.normal()
    original=calculate_skill_ratings(league,schedule,results,settings)
    again=calculate_skill_ratings(league,schedule,list(reversed(results)),settings)
    assert original==again
    assert original['uncertainty']['available']
    assert any(p['upper']-p['lower']>.01 for p in original['players'].values())
    swapped=deepcopy(schedule); swapped_results=deepcopy(results)
    for g in swapped['games']:
        g['team_a_id'],g['team_b_id']=g['team_b_id'],g['team_a_id']
        g['starting_team']='team_b' if g['starting_team']=='team_a' else 'team_a'
    for g in swapped_results:g['teams'].reverse()
    output=calculate_skill_ratings(league,swapped,swapped_results,settings)
    assert original['players']==output['players']
    assert original['skills']==output['skills']
    assert original['opening_advantage']==pytest.approx(output['opening_advantage'])


def test_nested_validation_does_not_tune_on_outer_outcomes():
    league,schedule,results,settings,_=sample()
    settings['alphas']=[.0001,.01,1.]
    original=calculate_skill_ratings(league,schedule,results,settings)
    held=set(original['validation']['folds'][0]['held_out_teams'])
    changed=deepcopy(results)
    for g in changed:
        if any(t['team_id'] in held for t in g['teams']):
            g['teams'][0]['points']+=500 if g['teams'][0]['team_id'] < g['teams'][1]['team_id'] else -500
    output=calculate_skill_ratings(league,schedule,changed,settings)
    assert original['validation']['folds'][0]['selected_alpha']==output['validation']['folds'][0]['selected_alpha']
    assert output['validation']['rmse']>original['validation']['rmse']


def test_unavailable_inputs_and_stop():
    league,schedule,results,settings,_=sample()
    assert not calculate_skill_ratings(league,schedule,results[:-1],settings)['available']
    assert calculate_skill_ratings(league,schedule,results,settings,should_stop=lambda:True) is None
    invalid=deepcopy(results);invalid[0]['teams'][0]['possessions']=0
    assert 'denominator' in calculate_skill_ratings(league,schedule,invalid,settings)['reason']
    small,ss,rr,st,_=sample(count=8)
    assert 'at least' in calculate_skill_ratings(small,ss,rr,st)['reason']
    constant=deepcopy(league)
    for p in constant['players']:p['skills']=deepcopy(constant['players'][0]['skills'])
    assert 'No skills vary' in calculate_skill_ratings(constant,schedule,results,settings)['reason']
    dependent=deepcopy(league)
    keys=[s['key'] for s in league['skill_descriptors']]
    for p in dependent['players']:p['skills'][keys[1]]=p['skills'][keys[0]]
    assert 'linearly dependent' in calculate_skill_ratings(dependent,schedule,results,settings)['reason']


def test_constant_skill_is_explicitly_excluded_and_zero_effects_share_rank():
    league,schedule,results,settings,_=sample()
    key=league['skill_descriptors'][0]['key']
    for p in league['players']:p['skills'][key]=0.5
    for g in results:
        for t in g['teams']:t['points']=100
    output=calculate_skill_ratings(league,schedule,results,settings)
    assert output['available']
    assert output['skills'][key]['effect'] is None
    assert output['skills'][key]['reason']
    assert {p['rank'] for p in output['players'].values()}=={1}
    assert all(p['contributions'][key] is None for p in output['players'].values())


def test_insufficient_bootstrap_rank_preserves_point_ratings(monkeypatch):
    league,schedule,results,settings,_=sample()
    factory=np.random.default_rng
    class DegenerateBootstrap:
        def __init__(self,seed):self.rng=factory(seed)
        def permutation(self,values):return self.rng.permutation(values)
        def multinomial(self,n,probs):
            weights=np.zeros(len(probs),dtype=int);weights[0]=n
            return weights
    monkeypatch.setattr(np.random,'default_rng',DegenerateBootstrap)
    output=calculate_skill_ratings(league,schedule,results,settings)
    assert output['available'] and not output['uncertainty']['available']
    assert all(p['lower'] is None and p['upper'] is None for p in output['players'].values())
