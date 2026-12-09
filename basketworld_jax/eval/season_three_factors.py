"""Three-factor scenario weights from the immutable season box scores."""
from __future__ import annotations

import numpy as np

from basketworld_jax.eval.fixed_pool_models import (
    _fit_conventional_three_factor_scenario_weights, paired_group_split,
)
from basketworld_jax.eval.season_results import team_totals


def calculate_season_three_factors(schedule, results):
    names = ('effective_field_goal_pct', 'turnover_pct', 'offensive_rebound_pct')
    definitions = {
        'effective_field_goal_pct': '(FGM + 0.5 × 3PM) / FGA',
        'turnover_pct': 'TOV / (FGA + TOV)',
        'offensive_rebound_pct': 'ORB / (ORB + opponent DRB)',
    }
    games = {game['game_id']: game for game in schedule['games']}
    if len(results) != len(games) or {result['game_id'] for result in results} != set(games):
        return {'status': 'excluded', 'reason': 'The complete season is required.'}
    ordered = sorted(results, key=lambda result: result['game_id'])
    if not ordered or any(not game.get('completed') or game.get('truncated') for game in ordered):
        return {'status': 'excluded', 'reason': 'Completed, non-truncated games are required.'}
    rates = {side: {name: [] for name in names} for side in ('team_a', 'team_b')}
    episodes, margins = [], []
    def ratio(numerator, denominator):
        return 100.0 * numerator / denominator if denominator else None
    for result in ordered:
        scheduled = games[result['game_id']]
        a, b = result['teams']
        if (a['team_id'], b['team_id']) != (scheduled['team_a_id'], scheduled['team_b_id']):
            return {'status': 'excluded', 'reason': 'Game teams do not match the saved schedule.'}
        totals = [team_totals(a), team_totals(b)]
        for index, side in enumerate(('team_a', 'team_b')):
            own, other = totals[index], totals[1-index]
            rates[side]['effective_field_goal_pct'].append(ratio(own['fgm'] + .5 * own['three_pm'], own['fga']))
            rates[side]['turnover_pct'].append(ratio(own['tov'], own['fga'] + own['tov']))
            rates[side]['offensive_rebound_pct'].append(ratio(own['orb'], own['orb'] + other['drb']))
        episodes.append({'pair_id': scheduled['matchup_id']})
        margins.append(float(a['points'] - b['points']))
    split = paired_group_split([e['pair_id'] for e in episodes], validation_fraction=.2, seed=0)
    report = _fit_conventional_three_factor_scenario_weights(
        {'factor_names': names, 'team_rates_percentage_points': rates, 'definitions': definitions},
        point_margin=np.asarray(margins), train_indices=np.asarray(split['train_indices']),
        validation_indices=np.asarray(split['validation_indices']), episodes=episodes,
    )
    report['game_count'] = len(ordered)
    report['split_seed'] = 0
    return report
