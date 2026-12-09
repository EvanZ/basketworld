import copy

import numpy as np

from basketworld_jax.box_score import empty_box_score
from basketworld_jax.eval import season_three_factors as factors


def _team(team_id, fga, fgm, three_pm, tov, orb, drb, points, unattributed=0):
    stats = empty_box_score()
    stats.update(fga=fga, fgm=fgm, three_pm=three_pm, tov=tov, orb=orb, drb=drb)
    return {'team_id': team_id, 'points': points, 'players': [{'stats': stats}],
            'unattributed_turnovers': unattributed}


def test_factor_rates_include_team_turnovers_and_keep_matchup_legs_together(monkeypatch):
    schedule = {'games': []}
    results = []
    for pair in range(4):
        for leg in range(2):
            game_id = f'{pair}-{leg}'
            schedule['games'].append({'game_id': game_id, 'matchup_id': str(pair), 'team_a_id': 'a', 'team_b_id': 'b'})
            results.append({'game_id': game_id, 'completed': True, 'truncated': False,
                'teams': [_team('a', 10, 4, 2, 1, 2, 3, 11, unattributed=1),
                          _team('b', 8, 4, 0, 1, 1, 4, 8)]})
    original = copy.deepcopy(results)
    def inspect(feature_set, *, point_margin, train_indices, validation_indices, episodes):
        rates = feature_set['team_rates_percentage_points']
        assert rates['team_a']['effective_field_goal_pct'][0] == 50
        assert rates['team_a']['turnover_pct'][0] == 100 * 2 / 12
        assert rates['team_a']['offensive_rebound_pct'][0] == 100 * 2 / 6
        assert rates['team_b']['offensive_rebound_pct'][0] == 25
        assert set(episodes[i]['pair_id'] for i in train_indices).isdisjoint(
            episodes[i]['pair_id'] for i in validation_indices)
        np.testing.assert_array_equal(point_margin, np.full(8, 3.))
        return {'status': 'fit'}
    monkeypatch.setattr(factors, '_fit_conventional_three_factor_scenario_weights', inspect)
    assert factors.calculate_season_three_factors(schedule, results)['status'] == 'fit'
    assert results == original
    assert factors.calculate_season_three_factors(schedule, results[:-1])['status'] == 'excluded'


def test_real_fit_returns_normalized_factor_shares():
    rng = np.random.default_rng(43)
    schedule = {'games': []}
    results = []
    for pair in range(20):
        for leg in range(2):
            game_id = f'{pair:02}-{leg}'
            schedule['games'].append({'game_id': game_id, 'matchup_id': str(pair), 'team_a_id': 'a', 'team_b_id': 'b'})
            teams = []
            for team in ('a', 'b'):
                fga = int(rng.integers(10, 25)); fgm = int(rng.integers(1, fga))
                teams.append(_team(team, fga, fgm, int(rng.integers(0, fgm + 1)),
                    int(rng.integers(0, 8)), int(rng.integers(1, 8)), int(rng.integers(1, 8)), int(rng.integers(10, 45))))
            results.append({'game_id': game_id, 'completed': True, 'truncated': False, 'teams': teams})
    report = factors.calculate_season_three_factors(schedule, results)
    assert report['status'] == 'fit'
    assert set(report['factor_weights']) == {'effective_field_goal_pct', 'turnover_pct', 'offensive_rebound_pct'}
    np.testing.assert_allclose(sum(v['percent_of_total_margin_delta'] for v in report['factor_weights'].values()), 100, atol=1e-9)
