"""Small real-checkpoint CPU seasons; no training run or MLflow server required."""
from dataclasses import asdict
import json

import numpy as np
import pytest

from basketworld_jax.eval.season_artifacts import prepare_season, write_season_inputs
from basketworld_jax.eval.season_results import SeasonResultStore
from basketworld_jax.eval.season import run_season
from basketworld_jax.leagues import generate_league, snapshot_digest


def create_checkpoint(path, size, *, ar=False, skills=False, clock=False):
    import jax
    import jax.numpy as jnp
    from basketworld_jax.checkpoints.checkpoint import build_checkpoint_payload, save_checkpoint
    from basketworld_jax.config import JaxEnvironmentConfig
    from basketworld_jax.env.minimal import (
        build_kernel_static_from_config, reset_batch_minimal, build_policy_observation_batch_with_role_flag,
        build_action_masks_batch, token_observation_dims,
    )
    from basketworld_jax.models import build_actor_critic_spec, init_actor_critic_params
    from basketworld_jax.shot_defense import shot_defense_contract
    config = JaxEnvironmentConfig(players=size, grid_size=9, enable_multi_possession=True,
        multi_possession_limit=2, multi_possession_overtime_round_cap=1, shot_clock=3, min_shot_clock=3,
        inbound_deadline_steps=2, rim_protection_enabled=skills, contested_shooting_enabled=skills,
        episode_end_mode='game_clock' if clock else 'possessions', game_clock_seconds=12,
        overtime_seconds=4, game_clock_max_total_steps=2048)
    static = build_kernel_static_from_config(config, jnp)
    state = reset_batch_minimal(static, jax.random.split(jax.random.PRNGKey(1), 1), jax, jnp)
    obs = build_policy_observation_batch_with_role_flag(static, state, jnp.float32(1), jnp,
        model_type='attention' if ar else 'mlp', multi_possession_features=True,
        shooting_skill_features=skills, check_clearance_features=skills, team_clearance_features=skills)
    mask = build_action_masks_batch(static, state, jnp)[:, static.offense_ids, :]
    token_dim, global_dim = token_observation_dims(multi_possession_features=True)
    spec = build_actor_critic_spec(np.asarray(obs), np.asarray(mask), (8,),
        model_type='attention' if ar else 'mlp', multi_possession_features=True,
        observation_schema_version=7 if skills else 4,
        team_action_mode='autoregressive' if ar else 'independent',
        offense_action_order='ball_handler_last', defense_action_order='random',
        token_player_count=size*2 if ar else 0, token_dim=token_dim if ar else 0, global_dim=global_dim if ar else 0,
        attention_embed_dim=8, attention_num_heads=2, attention_num_layers=1, attention_token_mlp_dim=8)
    params = init_actor_critic_params(jax, jnp, spec, seed=17)
    observation = {'shot_defense_contract': shot_defense_contract(config), 'episode_end_mode': config.episode_end_mode}
    if clock:
        observation.update(episode_budget_feature={'semantic':'game_clock_seconds_remaining','normalization':720.},
                           relative_score_feature={'semantic':'observing_team_score_difference','normalization':30.})
    payload = build_checkpoint_payload(update_index=1, trainer_config={}, policy_spec=asdict(spec), frozen_config={},
        params=params, opt_state={'dummy':np.array(0)}, current_state={'dummy':np.array(0)},
        eval_initial_state={'dummy':np.array(0)}, base_key=jax.random.PRNGKey(1), eval_trajectories=[], last_metrics=None,
        env_config=config.as_metadata(), observation_metadata=observation)
    save_checkpoint(path, payload)
    return config


@pytest.mark.parametrize('size', [3,4,5])
def test_cpu_season_and_exact_resume(tmp_path, size, monkeypatch):
    # Reuse the compiled callable across the in-process restart simulations.
    # A production worker already builds it once per process.
    from basketworld_jax.eval import native
    original = native._build_native_eval_runner
    compiled = {}
    def cached(*args, **kwargs):
        key = (repr(args[2:]), tuple(sorted(kwargs.items())))
        if key not in compiled:
            compiled[key] = original(*args, **kwargs)
        return compiled[key]
    monkeypatch.setattr(native, '_build_native_eval_runner', cached)
    checkpoint = tmp_path / 'update_0000001'
    create_checkpoint(checkpoint, size, ar=size==4, skills=size==5, clock=size==5)
    league = generate_league(name='CPU test', team_size=size, team_count=3 if size==5 else 2, seed=91,
        rules={'rim_protection_enabled':size==5,'contested_shooting_enabled':size==5})
    league['version']=1; league['sha256']=snapshot_digest(league)
    manifest, schedule = prepare_season(name='Smoke', snapshot=league, checkpoint_path=checkpoint,
                                       source_run_id='test', seed=47, code_provenance={})
    # Tiny batches/chunks exercise stop boundaries without a long test game.
    manifest['execution'].update(evaluation_batch_size=4 if size==5 else 1, evaluation_chunk_steps=4)
    if size==4:
        manifest['action_mode']='argmax'
    full = tmp_path / 'full'
    write_season_inputs(full, manifest, schedule, league)
    assert run_season(full) == 'completed'
    expected = SeasonResultStore(full/'games',schedule,manifest['checkpoint']['sha256']).completed()
    assert len(expected)==len(schedule['games'])
    assert all(r['completed'] and not r['truncated'] for r in expected.values())
    assert all(r['termination']['kind']=='completed' for r in expected.values())
    if size==5:
        # A resource guard must fail the season without counting the unfinished
        # game or discarding a result already published by an earlier worker.
        from copy import deepcopy
        limited=tmp_path/'limited'
        short_manifest=deepcopy(manifest)
        short_manifest['execution']['max_game_steps']=1
        write_season_inputs(limited,short_manifest,schedule,league)
        limited_store=SeasonResultStore(limited/'games',schedule,manifest['checkpoint']['sha256'])
        first=next(iter(expected.values()))
        limited_store.publish(first)
        with pytest.raises(RuntimeError,match='exceeded its 1-step evaluation horizon'):
            run_season(limited)
        assert limited_store.completed()=={first['game_id']:first}
        assert not (limited/'ratings.json').exists()
    if size==3:
        resumed=tmp_path/'resumed'
        write_season_inputs(resumed,manifest,schedule,league)
        stopped=[False]
        def halfway(status):
            if status.get('game_steps',0)>=4:
                stopped[0]=True
        assert run_season(resumed, should_stop=lambda:stopped[0],progress=halfway)=='stopped'
        store=SeasonResultStore(resumed/'games',schedule,manifest['checkpoint']['sha256'])
        assert len(store.completed())==0
        def after_one(status):
            if status['completed_games']==1:
                stopped[0]=True
        stopped[0]=False
        assert run_season(resumed,should_stop=lambda:stopped[0],progress=after_one)=='stopped'
        assert len(store.completed())==1
        assert run_season(resumed)=='completed'
        assert store.completed()==expected
        assert json.loads((resumed/'ratings.json').read_text())==json.loads((full/'ratings.json').read_text())

        from uuid import uuid4
        rerun=tmp_path/'rerun'
        manifest['season_id']=str(uuid4())
        write_season_inputs(rerun,manifest,schedule,league)
        assert run_season(rerun)=='completed'
        assert SeasonResultStore(rerun/'games',schedule,manifest['checkpoint']['sha256']).completed()==expected
