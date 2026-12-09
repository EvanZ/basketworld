"""Local, CPU-only checkpoint season runner using the native JAX evaluator."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

from basketworld_jax.eval.season_artifacts import read_season_inputs
from basketworld_jax.eval.season_checkpoint import verify_checkpoint
from basketworld_jax.eval.season_results import SeasonResultStore, publish_json_once
from basketworld_jax.eval.season_schedule import league_player_pool, native_schedule


def write_status(directory, **status):
    path = Path(directory) / 'status.json'
    temp = path.with_name(f'.status-{uuid4().hex}')
    temp.write_text(json.dumps(status, allow_nan=False))
    temp.replace(path)


def run_season(directory, *, should_stop=None, progress=None):
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import numpy as np
    from basketworld_jax.box_score import empty_box_score, record_event
    from basketworld_jax.checkpoints import load_checkpoint
    from basketworld_jax.config import JaxEnvironmentConfig, normalize_runtime_environment_config
    from basketworld_jax.eval.fixed_pool_runtime import build_fixed_pool_game_batch
    from basketworld_jax.eval.native import (
        _checkpoint_payload_params, _build_native_eval_runner, _apply_native_profile_rows,
        _apply_scheduled_starting_teams, _selector_eval_settings,
    )
    from basketworld_jax.env.minimal import build_kernel_static_from_config, reset_batch_minimal
    from basketworld_jax.train.cli import ensure_jax_available
    from basketworld_jax.eval.season_ratings import calculate_ratings
    from basketworld_jax.eval.season_skill_ratings import ensure_skill_ratings

    directory = Path(directory)
    manifest, schedule, league = read_season_inputs(directory)
    store = SeasonResultStore(directory / 'games', schedule, manifest['checkpoint']['sha256'])
    pending = store.remaining_games()
    completed = len(schedule['games']) - len(pending)
    should_stop = should_stop or (lambda: (directory / 'stop').exists())

    def report(phase, state='running', **details):
        status = dict(state=state, phase=phase, completed_games=completed,
                      total_games=len(schedule['games']), **details)
        write_status(directory, **status)
        if progress:
            progress(status)

    def stopped():
        if should_stop():
            report('stopped', 'stopped')
            return True
        return False

    if stopped():
        return 'stopped'
    # Completed games remain inspectable without the checkpoint. Resuming an
    # evaluation always verifies the saved reference, even if only ratings remain.
    report('loading')
    verify_checkpoint(manifest['checkpoint'])
    if pending:
        payload = load_checkpoint(manifest['checkpoint']['path'])
        payload, params, spec = _checkpoint_payload_params(payload)
        jax, jnp = ensure_jax_available('league season')
        params = jax.device_put(params)
        config = normalize_runtime_environment_config(JaxEnvironmentConfig.from_checkpoint_metadata(payload))
        static = build_kernel_static_from_config(config, jnp)
        pool = league_player_pool(league)
        adapted = native_schedule(schedule, pool)
        games_by_id = {g.game_id: g for g in adapted.games}
        size = schedule['team_size']
        batch_size = min(manifest['execution']['evaluation_batch_size'], len(pending))
        chunk_size = manifest['execution']['evaluation_chunk_steps']
        limit = manifest['execution']['max_game_steps']
        deterministic = manifest['action_mode'] == 'argmax'
        selector = _selector_eval_settings(payload=payload, spec=spec, training_params=None,
                                          intent_selection_mode='learned_sample')
        runner = _build_native_eval_runner(jax, jnp, spec, spec, fixed_pool_rng_streams=True,
                                          game_clock_mode=config.episode_end_mode == 'game_clock', season_mode=True)
        keys = lambda roots: jax.vmap(jax.random.PRNGKey)(jnp.asarray(roots, dtype=jnp.uint32))
        for offset in range(0, len(pending), batch_size):
            if stopped():
                return 'stopped'
            games = pending[offset:offset + batch_size]
            take = len(games)
            # Pad the last batch to keep one compiled shape. Padding is never recorded.
            padded = games + [games[-1]] * (batch_size - take)
            batch = build_fixed_pool_game_batch(pool, adapted, [games_by_id[g['game_id']] for g in padded],
                        team_a_slots=range(size), team_b_slots=range(size, size * 2), total_slots=size * 2)
            state = reset_batch_minimal(static, keys(batch.reset_rng_roots), jax, jnp)
            state = _apply_native_profile_rows(static, state, dict(batch.player_skill_rows), batch_size, jnp)
            state = _apply_scheduled_starting_teams(static, state, batch.starting_team_codes, jnp=jnp)
            rng = (keys(batch.policy_rng_roots), keys(batch.environment_rng_roots))
            lines = [[empty_box_score() for _ in range(size * 2)] for _ in games]
            unattributed = [[0, 0] for _ in games]
            done = set()
            for start in range(0, limit, chunk_size):
                if stopped():
                    return 'stopped'
                report('compiling' if offset == 0 and start == 0 else 'evaluating', game_steps=start)
                carry, trace_device = runner(static, state, params, params, rng, jnp.float32(1), jnp.float32(-1),
                    chunk_size, deterministic, deterministic, False, 0., False,
                    selector['min_play_steps'], selector['mode_code'])
                trace = jax.device_get(trace_device)
                state, rng = carry[0], (carry[1], carry[2])
                failure = None
                for tick in range(min(chunk_size, limit - start)):
                    for lane, game in enumerate(games):
                        if lane in done:
                            continue
                        event = {key: np.asarray(value)[tick, lane].item() for key, value in trace.items()}
                        record_event(lines[lane], unattributed[lane], event,
                                     prior_offense_team=event['prior_offense_team'],
                                     attribution_seed=game['rng_roots']['attribution'], step=start + tick)
                        if event['done'] or event['truncated']:
                            done.add(lane)
                            if event['truncated']:
                                failure = f"Game {game['game_id']} truncated at step {start + tick + 1} (reason {event['truncation_reason']}, limit {limit}). Completed games were preserved."
                                continue
                            teams = []
                            for side_index, side in enumerate(('team_a', 'team_b')):
                                player_lines = lines[lane][side_index * size:(side_index + 1) * size]
                                score = int(round(event[f'{side}_score']))
                                teams.append(dict(team_id=game[f'{side}_id'], points=score,
                                    possessions=int(event[f'{side}_completed_possessions']),
                                    unattributed_points=score - sum(p['pts'] for p in player_lines),
                                    unattributed_turnovers=unattributed[lane][side_index],
                                    players=[dict(player_id=pid, stats=stats) for pid, stats in
                                             zip(game[f'{side}_player_ids'], player_lines, strict=True)]))
                            store.publish(dict(schema_version=1, schedule_id=schedule['schedule_id'],
                                game_id=game['game_id'], checkpoint_sha256=manifest['checkpoint']['sha256'],
                                completed=True, truncated=False, steps=start + tick + 1, teams=teams,
                                termination={'kind': 'completed', 'possession_end_reason': int(event['possession_end_reason']),
                                             'game_clock_remaining': int(event['game_clock_remaining']),
                                             'overtime_round': int(event['overtime_round'])}))
                            completed += 1
                report('evaluating', game_steps=min(start + chunk_size, limit))
                if failure:
                    raise RuntimeError(failure)
                if len(done) == take:
                    break
            if len(done) != take:
                unfinished = [game['game_id'] for lane, game in enumerate(games) if lane not in done]
                raise RuntimeError(f'Game {unfinished[0]} exceeded its {limit}-step evaluation horizon. Completed games were preserved.')
    if stopped():
        return 'stopped'
    report('rating')
    ratings_path = directory / 'ratings.json'
    if not ratings_path.exists():
        ratings = calculate_ratings(schedule, list(store.completed().values()), manifest['estimator'], should_stop=should_stop)
        if ratings is None:
            report('stopped', 'stopped')
            return 'stopped'
        publish_json_once(ratings_path, ratings)
    report('skill ratings')
    if ensure_skill_ratings(directory, manifest, schedule, league, list(store.completed().values()),
                            should_stop=should_stop) is None:
        report('stopped', 'stopped')
        return 'stopped'
    report('win skill ratings')
    if ensure_skill_ratings(directory, manifest, schedule, league, list(store.completed().values()),
                            should_stop=should_stop, outcome='win_score') is None:
        report('stopped', 'stopped')
        return 'stopped'
    report('completed', 'completed')
    return 'completed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Prepared local season directory')
    args = parser.parse_args()
    try:
        run_season(args.directory)
    except Exception as exc:
        try:
            previous = json.loads((args.directory / 'status.json').read_text())
        except (OSError, ValueError):
            previous = {}
        write_status(args.directory, **{**previous, 'state': 'failed', 'error': str(exc)})
        raise


if __name__ == '__main__':
    main()
