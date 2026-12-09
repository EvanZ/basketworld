"""Checkpoint-conditional skill predictions from immutable, fixed-roster seasons.

No simulator/checkpoint restore is needed. Team effects and player APM are not
part of this model. Pair orientation removes balanced opening possession.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from basketworld_jax.eval.season_results import publish_json_once
from basketworld_jax.eval.season_schedule import seed_for
from basketworld_jax.leagues import canonical_bytes

VERSION = 'season_skill_ridge_v1'
FILENAME = 'skill_ratings_v1.json'
WIN_FILENAME = 'skill_win_score_v1.json'
WIN_VERSION = 'season_skill_win_score_ridge_v1'


def default_settings(schedule):
    return dict(version=VERSION, alphas=np.logspace(-4, 2, 13).tolist(), folds=5,
                bootstrap_samples=2000, confidence_level=.95, minimum_valid_fraction=.9,
                seed=seed_for(schedule['seed'], schedule['schedule_id'], VERSION))


class _Stopped(Exception):
    pass


def _check_stop(should_stop):
    if should_stop():
        raise _Stopped()


def _folds(ids, seed, maximum):
    ids = np.asarray(ids, dtype=int)
    return np.array_split(np.random.default_rng(seed).permutation(ids), min(maximum, len(ids)//2))


def _scale(skills, weights):
    # Equal roster size: weighting players by team multiplicity preserves the
    # approved player-population reference, including in bootstrap samples.
    mean = np.average(skills.mean(axis=1), axis=0, weights=weights)
    variance = np.average(((skills-mean)**2).mean(axis=1), axis=0, weights=weights)
    return mean, np.sqrt(np.maximum(variance, 0))


def _fit(skills, left, right, y, weights, alphas):
    _, scale = _scale(skills, weights)
    if np.any(scale <= 1e-12):
        raise np.linalg.LinAlgError('No skill variation in this fitting sample.')
    team = skills.mean(axis=1)
    x = (team[left]-team[right])/scale
    w = weights[left]*weights[right]
    if w.sum() <= 0:
        raise np.linalg.LinAlgError('No training matchups.')
    w = w/w.sum()
    gram = x.T @ (w[:, None]*x)
    rhs = x.T @ (w*y)
    # Eigen solve reuses one decomposition for the regularization grid.
    eigenvalues, vectors = np.linalg.eigh(gram)
    projected = vectors.T @ rhs
    beta = vectors @ (projected[:, None]/(np.maximum(eigenvalues, 0)[:, None]+np.asarray(alphas)[None, :]))
    return beta/scale[:, None]


def _select(skills, left, right, y, ids, settings, seed, should_stop):
    errors = np.zeros(len(settings['alphas']))
    count = 0
    folds = _folds(ids, seed, settings['folds'])
    for held in folds:
        _check_stop(should_stop)
        weights = np.zeros(len(skills))
        weights[np.setdiff1d(ids, held)] = 1
        raw = _fit(skills, left, right, y, weights, settings['alphas'])
        mask = np.isin(left, held) & np.isin(right, held)
        x = skills.mean(axis=1)[left[mask]]-skills.mean(axis=1)[right[mask]]
        errors += ((x@raw-y[mask, None])**2).sum(axis=0)
        count += int(mask.sum())
    if not count:
        raise np.linalg.LinAlgError('No held-out matchups.')
    losses = errors/count
    best = np.flatnonzero(np.isclose(losses, losses.min(), rtol=1e-10, atol=1e-12))[-1]
    return settings['alphas'][best], losses.tolist(), folds


def _digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _matchup_outcome(a, b, outcome):
    if outcome == 'win_score':
        return 100 * ((1.0 if a['points'] > b['points'] else .5 if a['points'] == b['points'] else 0.0) - .5)
    return 100 * (a['points'] / a['possessions'] - b['points'] / b['possessions'])


@threadpool_limits.wrap(limits=1, user_api='blas')
def calculate_skill_ratings(snapshot, schedule, results, settings=None, *, should_stop=lambda: False, outcome='net_points'):
    if outcome not in ('net_points', 'win_score'):
        raise ValueError('Unsupported season skill outcome.')
    settings = dict(settings or default_settings(schedule))
    if settings['version'] != VERSION:
        raise ValueError('Unsupported season skill estimator.')
    if (not settings['alphas'] or any(not np.isfinite(a) or a <= 0 for a in settings['alphas'])
            or settings['alphas'] != sorted(settings['alphas']) or settings['folds'] < 2
            or settings['bootstrap_samples'] < 1 or not 0 < settings['minimum_valid_fraction'] <= 1
            or not 0 < settings['confidence_level'] < 1):
        raise ValueError('Invalid skill estimator settings.')
    results = sorted(results, key=lambda g: g['game_id'])
    output = dict(available=False, estimator_version=WIN_VERSION if outcome == 'win_score' else VERSION, settings=settings,
                  outcome=outcome,
                  units=('win-score percentage points above an average league player' if outcome == 'win_score'
                         else 'net points per 100 possessions above an average league player'),
                  provenance=dict(schedule_id=schedule['schedule_id'], league_sha256=_digest(snapshot),
                                  results_sha256=_digest(results)))

    def unavailable(reason):
        return {**output, 'reason': reason}

    expected = {g['game_id']: g for g in schedule['games']}
    if len(results) != len(expected) or {r['game_id'] for r in results} != set(expected):
        return unavailable('Skill ratings require every scheduled game to finish.')
    ids = sorted(schedule['team_ids'])
    lookup = {tid: i for i, tid in enumerate(ids)}
    pairs, opening = {}, []
    for result in results:
        game = expected[result['game_id']]
        if not result.get('completed') or result.get('truncated'):
            return unavailable('Skill ratings require completed, non-truncated games.')
        a, b = result['teams']
        if (a['team_id'], b['team_id']) != (game['team_a_id'], game['team_b_id']):
            return unavailable('Game team identities differ from the saved schedule.')
        if any(not np.isfinite(t['possessions']) or t['possessions'] <= 0 or not np.isfinite(t['points']) for t in (a,b)):
            return unavailable('A completed game has invalid points or possession denominators.')
        y = _matchup_outcome(a, b, outcome)
        i, j = lookup[a['team_id']], lookup[b['team_id']]
        sign = 1 if game['starting_team'] == 'team_a' else -1
        opening.append(y*sign)
        pair = pairs.setdefault((min(i,j), max(i,j)), [])
        pair.append((y if i < j else -y, sign if i < j else -sign))
    if len(pairs) != len(ids)*(len(ids)-1)//2 or any(len(p) != 2 or sum(v[1] for v in p) != 0 for p in pairs.values()):
        return unavailable('Skill ratings require the complete balanced two-leg schedule.')
    pair_ids = sorted(pairs)
    left, right = np.array(pair_ids).T
    y = np.array([np.mean([v[0] for v in pairs[p]]) for p in pair_ids])
    descriptors = snapshot['skill_descriptors']
    keys = [s['key'] for s in descriptors]
    profiles = {p['id']: p for p in snapshot['players']}
    rosters = {t['id']: t for t in snapshot['rosters']}
    members = [[m['player_id'] for m in rosters[tid]['members']] for tid in ids]
    size = schedule['team_size']
    if any(len(m) != size for m in members):
        return unavailable('Saved roster sizes do not match the schedule.')
    values = np.array([[[profiles[pid]['skills'][key] for key in keys] for pid in team] for team in members], dtype=float)
    if not np.all(np.isfinite(values)):
        return unavailable('Saved player skills contain non-finite values.')
    mean, scale = _scale(values, np.ones(len(ids)))
    team = values.mean(axis=1)
    varying = (np.ptp(team, axis=0) > 1e-10) & (scale > 1e-12)
    excluded = {key:'No between-roster variation; skill effect cannot be estimated.' for key, keep in zip(keys, varying) if not keep}
    output.update(excluded_skills=excluded, evidence=dict(teams=len(ids), players=len(profiles), games=len(results), matchup_pairs=len(pairs)),
                  normalization=dict(team_size=size, reference='all players in the saved league',
                                     mean=dict(zip(keys, mean.tolist())), std=dict(zip(keys, scale.tolist()))))
    if not varying.any():
        return unavailable('No skills vary between roster averages.')
    minimum = max(8, int(varying.sum())+3)
    if len(ids) < minimum:
        return unavailable(f'Skill ratings need at least {minimum} teams for {int(varying.sum())} varying skills; this season has {len(ids)}.')
    x = (team[left]-team[right])[:, varying]/scale[varying]
    rank = int(np.linalg.matrix_rank(x))
    output['evidence']['skill_design_rank'] = rank
    if rank < int(varying.sum()):
        return unavailable('Roster skill differences are linearly dependent; separate skill effects cannot be identified.')
    skill_values = values[:, :, varying]
    try:
        _check_stop(should_stop)
        alpha, losses, folds = _select(skill_values, left, right, y, np.arange(len(ids)), settings, settings['seed'], should_stop)
        raw = _fit(skill_values, left, right, y, np.ones(len(ids)), [alpha])[:, 0]
        # Outer folds are never used to choose the penalty scored in that fold.
        nested_errors, nested_baseline, nested_folds = [], [], []
        for index, held in enumerate(folds):
            train = np.setdiff1d(np.arange(len(ids)), held)
            inner_alpha, _, _ = _select(skill_values, left, right, y, train, settings,
                                       settings['seed']+index+1, should_stop)
            weights = np.zeros(len(ids)); weights[train] = 1
            coefficients = _fit(skill_values, left, right, y, weights, [inner_alpha])[:,0]
            mask = np.isin(left, held) & np.isin(right, held)
            predicted = (team[left[mask]]-team[right[mask]])[:,varying]@coefficients
            nested_errors.extend((predicted-y[mask]).tolist())
            nested_baseline.extend(y[mask].tolist())
            nested_folds.append(dict(held_out_teams=[ids[i] for i in held], selected_alpha=inner_alpha, matchup_pairs=int(mask.sum())))
        validation_mse = float(np.mean(np.square(nested_errors)))
        baseline_mse = float(np.mean(np.square(nested_baseline)))
        raw_all = np.zeros(len(keys)); raw_all[varying] = raw
        contributions = (values-mean)*raw_all/size
        player_ratings = contributions.sum(axis=2)
        predicted_team = player_ratings.sum(axis=1)
        fit_residual = predicted_team[left]-predicted_team[right]-y
        output.update(available=True, selected_alpha=alpha,
            design=dict(outcome=('mean of two oriented win scores minus 50 percentage points per matchup' if outcome == 'win_score' else 'mean of two oriented net ratings per matchup'), features='roster-mean skill differences',
                        objective='mean squared error + alpha * sum(standardized coefficients squared)',
                        coefficient_display='one player +1 league-player SD, teammates fixed',
                        player_formula='sum_k raw_coefficient_k * (skill_k - league_player_mean_k) / team_size'),
            opening_advantage=float(np.mean(opening)),
            validation=dict(method='nested team-held-out; both validation teams unseen in training',
                alpha_grid_mse=losses, folds=nested_folds, matchup_pairs=len(nested_errors),
                rmse=float(np.sqrt(validation_mse)), r_squared_vs_zero=1-validation_mse/baseline_mse if baseline_mse > 0 else None),
            residuals=dict(pair_rmse=float(np.sqrt(np.mean(fit_residual**2)))),
            teams={tid:dict(predicted_rating=float(predicted_team[i])) for i, tid in enumerate(ids)},
            skills={}, players={})
        for k, descriptor in enumerate(descriptors):
            output['skills'][keys[k]] = dict(label=descriptor['display_label'], available=bool(varying[k]),
                reason=excluded.get(keys[k]), raw_coefficient=float(raw_all[k]) if varying[k] else None,
                effect=float(raw_all[k]*scale[k]/size) if varying[k] else None, lower=None, upper=None)
        for i, team_members in enumerate(members):
            for j, pid in enumerate(team_members):
                output['players'][pid] = dict(rating=float(player_ratings[i,j]), lower=None, upper=None,
                    contributions={key:float(contributions[i,j,k]) if varying[k] else None for k,key in enumerate(keys)})
        ordered = sorted(output['players'], key=lambda pid:(-output['players'][pid]['rating'], pid))
        previous = None
        for index, pid in enumerate(ordered):
            value = output['players'][pid]['rating']
            if value != previous:
                shared_rank = index+1
            output['players'][pid]['rank'] = shared_rank
            previous = value
        # Node bootstrap: resample roster compositions, not independent games.
        # The selected penalty is fixed; intervals are conditional on that choice.
        rng = np.random.default_rng(settings['seed'])
        draws = []
        for _ in range(settings['bootstrap_samples']):
            _check_stop(should_stop)
            weights = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)))
            mask = (weights[left]*weights[right]) > 0
            if mask.sum() < int(varying.sum()) or np.linalg.matrix_rank(x[mask]) < int(varying.sum()):
                continue
            try:
                draw = _fit(skill_values, left, right, y, weights, [alpha])[:,0]
                if np.all(np.isfinite(draw)):
                    draws.append(draw)
            except np.linalg.LinAlgError:
                continue
        valid = len(draws)
        interval_available = valid >= settings['bootstrap_samples']*settings['minimum_valid_fraction']
        output['uncertainty'] = dict(method='team multinomial bootstrap; matchup weight = multiplicity_A * multiplicity_B',
            conditional_on='selected ridge penalty and additive model', confidence_level=settings['confidence_level'],
            requested=settings['bootstrap_samples'], valid=valid, available=interval_available,
            reason=None if interval_available else f"Fewer than {100*settings['minimum_valid_fraction']:g}% of team bootstrap draws had an identifiable skill design.")
        if interval_available:
            tails = [(1-settings['confidence_level'])/2, (1+settings['confidence_level'])/2]
            draw_array = np.array(draws)
            effects = np.quantile(draw_array*scale[varying]/size, tails, axis=0)
            for k, key in enumerate(np.array(keys)[varying]):
                output['skills'][key].update(lower=float(effects[0,k]), upper=float(effects[1,k]))
            centered = ((values-mean)/size)[:,:,varying].reshape(-1, int(varying.sum()))
            intervals = np.quantile(draw_array@centered.T, tails, axis=0)
            for k, pid in enumerate(pid for team_members in members for pid in team_members):
                output['players'][pid].update(lower=float(intervals[0,k]), upper=float(intervals[1,k]))
        return output
    except _Stopped:
        return None
    except np.linalg.LinAlgError as exc:
        return {**output, 'available':False, 'reason':f'Skill regression could not be estimated: {exc}', 'skills':{}, 'players':{}}


def ensure_skill_ratings(directory, manifest, schedule, snapshot, results, *, should_stop=lambda: False, outcome='net_points'):
    """Publish a separate immutable derived artifact, including for older seasons."""
    if outcome not in ('net_points', 'win_score'):
        raise ValueError('Unsupported season skill outcome.')
    path = Path(directory)/(WIN_FILENAME if outcome == 'win_score' else FILENAME)
    if path.exists():
        return json.loads(path.read_text())
    output = calculate_skill_ratings(snapshot, schedule, results, manifest.get('skill_estimator'), should_stop=should_stop, outcome=outcome)
    if output is None:
        return None
    from basketworld_jax.provenance import capture_source_provenance
    output['provenance'].update(checkpoint=manifest['checkpoint'], league_reference=manifest['league_reference'],
        action_mode=manifest['action_mode'], manifest_sha256=_digest(manifest),
        source=capture_source_provenance(Path(__file__).resolve().parents[2]))
    publish_json_once(path, output)
    return output
