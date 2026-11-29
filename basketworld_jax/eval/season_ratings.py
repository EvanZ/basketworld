"""Season standings, box-score summaries and opponent-adjusted net ratings."""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from basketworld_jax.eval.season_results import BOX_SCORE_FIELDS, empty_box_score, team_totals


def _stat_summary(totals, games):
    result = {'games': games, 'totals': totals,
              'per_game': {key: value / games if games else None for key, value in totals.items()}}
    result['percentages'] = {name: 100 * totals[made] / totals[attempts] if totals[attempts] else None
                            for name, made, attempts in [('fg', 'fgm', 'fga'), ('two', 'two_pm', 'two_pa'),
                                                        ('three', 'three_pm', 'three_pa'), ('dunk', 'dunk_m', 'dunk_a')]}
    return result


def summarize_season(snapshot, results):
    teams = {team['id']: dict(team_id=team['id'], name=team['name'], wins=0, losses=0, ties=0,
                             games=0, totals=empty_box_score(), possessions=0, points_allowed=0,
                             opponent_possessions=0) for team in snapshot['rosters']}
    membership = {m['player_id']: (team['id'], m['jersey_number']) for team in snapshot['rosters'] for m in team['members']}
    players = {p['id']: dict(player_id=p['id'], name=p['name'], team_id=membership[p['id']][0],
                           jersey_number=membership[p['id']][1], games=0, totals=empty_box_score())
               for p in snapshot['players']}
    for game in results:
        for index, team in enumerate(game['teams']):
            other = game['teams'][1 - index]
            row = teams[team['team_id']]
            row['games'] += 1
            row['wins'] += int(team['points'] > other['points'])
            row['losses'] += int(team['points'] < other['points'])
            row['ties'] += int(team['points'] == other['points'])
            row['possessions'] += team['possessions']
            row['opponent_possessions'] += other['possessions']
            row['points_allowed'] += other['points']
            for key, value in team_totals(team).items():
                row['totals'][key] += value
            for player in team['players']:
                p = players[player['player_id']]
                p['games'] += 1
                for key in BOX_SCORE_FIELDS:
                    p['totals'][key] += player['stats'][key]
    ordered = sorted(teams.values(), key=lambda t: (-Fraction(2*t['wins']+t['ties'], 2*t['games']) if t['games'] else 1, t['name']))
    previous, rank = None, None
    for index, row in enumerate(ordered):
        score = Fraction(2*row['wins']+row['ties'], 2*row['games']) if row['games'] else None
        if score != previous or index == 0:
            rank = index + 1 if score is not None else None
        row['rank'], row['win_percentage'] = rank, float(score) * 100 if score is not None else None
        previous = score
        row.update(_stat_summary(row['totals'], row['games']))
        row['points_per_possession'] = row['totals']['pts'] / row['possessions'] if row['possessions'] else None
        row['points_allowed_per_possession'] = row['points_allowed'] / row['opponent_possessions'] if row['opponent_possessions'] else None
        row['net_points_per_100'] = (100 * (row['points_per_possession'] - row['points_allowed_per_possession'])
                                     if row['possessions'] and row['opponent_possessions'] else None)
    for row in players.values():
        row.update(_stat_summary(row['totals'], row['games']))
    return {'standings': ordered, 'players': list(players.values())}


def calculate_ratings(schedule, results, settings, *, should_stop=lambda: False):
    expected = {g['game_id']: g for g in schedule['games']}
    if len(results) != len(expected) or {r['game_id'] for r in results} != set(expected):
        return {'available': False, 'reason': 'Ratings require every scheduled game to finish.'}
    team_ids = schedule['team_ids']
    lookup = {team: index for index, team in enumerate(team_ids)}
    n = len(team_ids)
    pairs = {}
    observations = []
    for result in sorted(results, key=lambda r: r['game_id']):
        game = expected[result['game_id']]
        a, b = result['teams']
        if not a['possessions'] or not b['possessions']:
            return {'available': False, 'reason': 'A completed game has no possessions for one team; ratings are unavailable.'}
        i, j = lookup[a['team_id']], lookup[b['team_id']]
        value = 100 * (a['points']/a['possessions'] - b['points']/b['possessions'])
        observations.append((i, j, value, 1 if game['starting_team'] == 'team_a' else -1))
        pair = pairs.setdefault(game['matchup_id'], {'i': min(i,j), 'j': max(i,j), 'y': 0., 'count': 0})
        pair['y'] += value if i < j else -value
        pair['count'] += 1
    if any(pair['count'] != 2 for pair in pairs.values()):
        return {'available': False, 'reason': 'Ratings require both legs of every matchup.'}
    ordered = [pairs[key] for key in sorted(pairs)]
    left = np.array([pair['i'] for pair in ordered])
    right = np.array([pair['j'] for pair in ordered])
    target = np.array([pair['y'] / 2 for pair in ordered])

    def fit(weights):
        # Both legs swap team columns but keep the same opening-slot sign.
        # Thus team and opening-advantage columns are exactly orthogonal, even
        # after paired resampling. These Laplacian sufficient statistics give
        # the identical unregularized OLS fit without games x teams matrices
        # or one dense Gram matrix per pair (which grows as N^4).
        adjacency = np.zeros((n,n))
        adjacency[left,right] = weights
        adjacency[right,left] = weights
        laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
        reduced = laplacian[:-1,:-1]
        if np.linalg.matrix_rank(reduced) < n-1:
            return None
        rhs = np.bincount(left, weights=weights*target, minlength=n) - np.bincount(right, weights=weights*target, minlength=n)
        anchored = np.r_[np.linalg.solve(reduced, rhs[:-1]), 0.]
        return anchored - anchored.mean()

    estimates = fit(np.ones(len(pairs)))
    if estimates is None:
        return {'available': False, 'reason': 'The matchup graph cannot identify all team strengths.'}
    output = {'available': True, 'units': 'points per 100 possessions', 'estimator_version': settings['version'],
              'teams': {team: {'rating': float(estimates[i]), 'lower': None, 'upper': None} for i, team in enumerate(team_ids)},
              'bootstrap_valid': 0, 'bootstrap_requested': settings['bootstrap_samples'], 'interval_available': False}
    opening = sum(y * sign for _, _, y, sign in observations) / len(observations)
    residuals = np.array([y - (estimates[i]-estimates[j]+opening*sign) for i,j,y,sign in observations])
    output.update(
        design={'outcome': '100 * (points_A/possessions_A - points_B/possessions_B)',
                'formula': 'rating_A - rating_B + opening_advantage * opening_sign',
                'weighting': 'one equal-weight observation per completed game', 'constraint': 'sum(ratings)=0'},
        coefficients={'team_ratings': {team: float(estimates[i]) for i,team in enumerate(team_ids)},
                      'opening_advantage': float(opening)},
        residuals={'mean': float(residuals.mean()), 'sum_squares': float(residuals @ residuals),
                   'rmse': float(np.sqrt(np.mean(residuals**2))), 'degrees_of_freedom': len(observations)-n},
        game_count=len(observations), matchup_pair_count=len(pairs), design_rank=n,
        evidence={team: {'games': sum(i==k or j==k for i,j,_,_ in observations),
                         'opponents': len({j if i==k else i for i,j,_,_ in observations if i==k or j==k})}
                  for k,team in enumerate(team_ids)},
        bootstrap_attempted=0, confidence_level=settings.get('confidence_level', .95),
    )
    if len(pairs) < 3:
        output['interval_reason'] = 'At least three distinct matchup pairs are required for confidence intervals.'
        return output
    rng = np.random.default_rng(settings['bootstrap_seed'])
    draws = []
    for _ in range(settings['bootstrap_samples']):
        if should_stop():
            return None
        weights = rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)))
        estimate = fit(weights)
        if estimate is not None:
            draws.append(estimate)
    output['bootstrap_attempted'] = settings['bootstrap_samples']
    output['bootstrap_valid'] = len(draws)
    if len(draws) < settings['minimum_valid_fraction'] * settings['bootstrap_samples']:
        output['interval_reason'] = 'Fewer than 90% of paired bootstrap samples had an identifiable fit.'
        return output
    tail = (1 - settings['confidence_level']) / 2
    lower, upper = np.quantile(draws, [tail, 1-tail], axis=0)
    for i, team in enumerate(team_ids):
        output['teams'][team].update(lower=float(lower[i]), upper=float(upper[i]))
    output['interval_available'] = True
    return output
