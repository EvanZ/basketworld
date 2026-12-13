import numpy as np
import pytest
from basketworld_jax.train.main import parse_args, validate_train_args, run_training_loop
from basketworld_jax.checkpoints.checkpoint import load_checkpoint


@pytest.mark.parametrize("autoregressive", [False, True])
def test_two_sided_training_and_resume(tmp_path, autoregressive, monkeypatch):
    common = ['--run-train-loop', '--enable-multi-possession', '--train-opponents',
        '--grid-size', '6', '--players', '1', '--policy-hidden-dims', '8',
        '--opponent-snapshot-every-updates', '2', '--opponent-pool-size', '2',
        '--multi-possession-limit', '25', '--kernel-batch-size', '1',
        '--rollout-horizon', '2', '--policy-update-epochs', '1', '--ppo-minibatches', '1',
        '--eval-every-updates', '0', '--eval-deploy-every-updates', '0',
        '--eval-deploy-batches', '0', '--checkpoint-dir', str(tmp_path),
        '--checkpoint-every-updates', '1', '--training-status-file', str(tmp_path / 'status.json'), '--no-progress']
    if autoregressive:
        common += ['--players', '2', '--policy-model', 'attention',
            '--team-action-mode', 'autoregressive', '--attention-embed-dim', '8',
            '--attention-token-mlp-dim', '8', '--episode-end-mode', 'game_clock']
    # Recompute the probability of each recorded opponent action before any
    # branch update or donated-bank write can change its behavior parameters.
    import jax
    import jax.numpy as jnp
    import basketworld_jax.train.main as main
    from basketworld_jax.models.actor_critic import actor_critic_forward, apply_action_mask
    original_builder = main.build_compiled_frozen_opponent_rollout_runner
    def checked_builder(*builder_args, **builder_kwargs):
        runner = original_builder(*builder_args, **builder_kwargs)
        spec = builder_args[2]
        def checked(*args):
            output = runner(*args)
            trace = output.trajectory.opponent_training
            assignments = np.asarray(output.trajectory.opponent_assignment).reshape(-1)
            for slot in np.unique(assignments):
                if slot < 0:
                    continue
                params = jax.tree.map(lambda x: x[int(slot)], args[3])
                obs = trace['flat_obs'].reshape(-1, trace['flat_obs'].shape[-1])
                actions = trace['actions'].reshape(-1, trace['actions'].shape[-1])
                order = trace['action_order'].reshape(actions.shape)
                forward = actor_critic_forward(params, obs, spec, jnp,
                    action_order=order, teacher_actions=actions,
                    intent_context={'intent_index': trace['policy_intent_index'].reshape(-1),
                                    'intent_gate': trace['policy_intent_gate'].reshape(-1)})
                mask = trace['action_mask'].reshape((-1,) + trace['action_mask'].shape[-2:])
                probs = apply_action_mask(forward['flat_policy_logits'], mask, spec, jax, jnp)['log_probs']
                selected = jnp.take_along_axis(probs, actions[..., None], axis=-1)[..., 0]
                actual = trace['selected_log_probs'].reshape(actions.shape)
                np.testing.assert_allclose(np.asarray(selected)[assignments == slot],
                    np.asarray(actual)[assignments == slot], atol=2e-5)
            return output
        return checked
    monkeypatch.setattr(main, 'build_compiled_frozen_opponent_rollout_runner', checked_builder)
    args = parse_args(common + ['--num-updates', '1'])
    validate_train_args(args)
    run_training_loop(args)
    saved = load_checkpoint(tmp_path / 'latest')
    pool = saved['opponent_pool_state']
    assert pool['evolving_enabled']
    initial = next(b for b in pool['evolving_state']['branches'] if b['source_update'] == 0)
    assert initial['training_steps'] == 4
    assert initial['learning_updates'] == 1
    assert initial['version'] == 1
    assert len(pool['candidate_infos']) == 1
    assert saved['last_metrics']['opponent_source'] == 'evolving_pool'
    run_training_loop(parse_args(common + ['--num-updates', '2', '--resume-checkpoint', str(tmp_path / 'latest')]))
    resumed = load_checkpoint(tmp_path / 'latest')['opponent_pool_state']
    initial2 = next(b for b in resumed['evolving_state']['branches'] if b['source_update'] == 0)
    assert initial2['training_steps'] == 8
    assert initial2['learning_updates'] == 2
    assert initial2['version'] == 2
    assert initial2['last_trained_at'] == 2
    assert all(int(np.asarray(state['step_count'])[0]) == 4
               for state in load_checkpoint(tmp_path / 'latest')['current_state'].values())
    assert len(resumed['candidate_infos']) == 2
    saved2 = load_checkpoint(tmp_path / 'latest')
    admitted = next(b for b in resumed['evolving_state']['branches'] if b['source_update'] == 2)
    assert admitted['learning_updates'] == 0
    for main_leaf, branch_leaf in zip(jax.tree.leaves(saved2['opt_state']), jax.tree.leaves(admitted['opt_state']), strict=True):
        np.testing.assert_array_equal(main_leaf, branch_leaf)
    copied_slot = next(i for i, info in enumerate(resumed['candidate_infos']) if info['update_index'] == 2)
    for main_leaf, bank_leaf in zip(jax.tree.leaves(saved2['params']), jax.tree.leaves(resumed['candidate_params']), strict=True):
        np.testing.assert_array_equal(main_leaf, bank_leaf[copied_slot])
    import json
    status = json.loads((tmp_path / 'status.json').read_text())
    rows = status['metrics']['evolving_opponents']
    assert next(row for row in rows if row['source_update'] == 0)['learning_updates'] == 2


def test_config_requires_sampled_policies_and_positive_cadence():
    from basketworld_jax.train.evolving_opponents import validate_evolving_config
    valid = dict(train_opponents=True, enable_multi_possession=True,
                 opponent_snapshot_every_updates=50, opponent_pool_size=50)
    validate_evolving_config(valid)
    for changes in ({'opponent_snapshot_every_updates': 0}, {'deterministic_opponent': True},
                    {'opponent_deterministic_episode_prob_end': .8}, {'enable_intent_learning': True}):
        with pytest.raises(ValueError):
            validate_evolving_config({**valid, **changes})
    validate_evolving_config({'train_opponents': False})


def test_pending_admission_copies_main_optimizer_and_retirement_identity():
    import jax
    import jax.numpy as jnp
    from basketworld_jax.train.opponent_cache import OpponentSnapshotCache
    from basketworld_jax.train.evolving_opponents import EvolvingOpponents
    cache = OpponentSnapshotCache([], capacity=2, interval=10, template={'w': jnp.zeros(1)}, jax=jax, jnp=jnp)
    pool = EvolvingOpponents(cache, jnp.array(0), jax.random.PRNGKey(0), jax=jax, jnp=jnp)
    for update in (10, 20):
        pool.advance(update=update, assignments={}, params={'w': jnp.array([float(update)])}, opt_state=jnp.array(update))
    pool.states['self_u10']['opt_state'] = jnp.array(-999)
    pool.advance(update=40, assignments={'a': np.array([0])}, params={'w': jnp.array([40.])}, opt_state=jnp.array(40))
    assert cache.retiring == 0
    pool.advance(update=41, assignments={}, params={'w': jnp.array([41.])}, opt_state=jnp.array(41))
    assert 'self_u10' not in pool.states
    assert int(pool.states['self_u40']['opt_state']) == 40
    assert pool.states['self_u40']['training_steps'] == 0
    assert pool.retired[0]['identity'] == 'self_u10'
    np.testing.assert_array_equal(cache.candidates[0]['params']['w'], [40.])


def test_branch_batch_normalizes_own_samples_and_masks_padding():
    import jax.numpy as jnp
    from basketworld_jax.train.types import PPOBatch
    from basketworld_jax.train.evolving_opponents import _prepare_opponent_batch

    fields = {name: jnp.ones(5) for name in PPOBatch._fields}
    batch = PPOBatch(**fields)._replace(returns=jnp.arange(5.0), active_mask=jnp.array([1, 0, 1, 0, 1]))
    result = _prepare_opponent_batch(batch, jnp.array([0, 2, 4, 4]), 3)
    for name in ("active_mask", "loss_weights", "rebound_aux_mask", "rebound_counterfactual_mask"):
        np.testing.assert_array_equal(getattr(result, name), [1, 1, 1, 0])
    np.testing.assert_array_equal(result.loss_denominator, [3] * 4)
    np.testing.assert_allclose(result.advantages, [-np.sqrt(1.5), 0, np.sqrt(1.5), 0], atol=1e-6)


@pytest.mark.parametrize("counts", [[1, 8, 2, 15, 1], [1] * 50, [17]])
def test_court_packing_preserves_assignment_order_and_keys(counts):
    import jax
    import jax.numpy as jnp
    from basketworld_jax.train.runtime import _grouped_court_inference

    slots = np.repeat(np.arange(len(counts)), counts)
    np.random.default_rng(7).shuffle(slots)
    slots = jnp.asarray(slots)
    weights = jnp.arange(50)
    courts = jnp.arange(slots.size)
    keys = jax.random.split(jax.random.PRNGKey(19), slots.size)

    def forward(weight, court, key):
        return weight * 100 + court, jax.random.bits(key)

    expected = jax.vmap(forward)(weights[slots], courts, keys)
    actual = _grouped_court_inference(forward, weights, slots, (courts, keys), 50, jax, jnp)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_reset_finished_courts_sparse_and_dense_use_original_rng_and_rosters(monkeypatch):
    import jax
    import jax.numpy as jnp
    from basketworld_jax.env.minimal import KernelState, replace_done_states
    from basketworld_jax.train import runtime

    courts = 16
    state = KernelState(*(jnp.arange(courts) + i for i, _ in enumerate(KernelState._fields)))
    keys = jax.random.split(jax.random.PRNGKey(7), courts)
    modes = jnp.arange(courts) % 2

    def reset(static, keys, jax, jnp, roster_state, opponent_modes):
        delta = jax.vmap(lambda k: jax.random.randint(k, (), 1, 100))(keys) + opponent_modes
        return jax.tree.map(lambda v: v + delta, roster_state)

    monkeypatch.setattr(runtime, "reset_batch_minimal", reset)
    reset_all = reset(None, keys, jax, jnp, state, modes)
    sparse = jax.jit(lambda done: runtime._reset_finished_courts(None, state, keys, modes, done, jax, jnp))
    order = np.random.default_rng(13).permutation(courts)
    for count in (0, 1, 8, 9, courts):
        done = jnp.asarray(order < count)
        expected = replace_done_states(state, reset_all, done, jnp)
        for a, b in zip(sparse(done), expected, strict=True):
            np.testing.assert_array_equal(a, b)


def test_grouped_ppo_keeps_independent_keys_and_skips_empty_members():
    import jax
    from dataclasses import replace
    from tests.test_jax_policy_entropy import _entropy_case
    from basketworld_jax.train.runtime import build_grouped_opponent_update_runner, build_jitted_ppo_update_runner

    spec, config, params, opt, batch, _, _ = _entropy_case(4, "sparse")
    config = replace(config, learning_rate=3e-4)
    serial, _ = build_jitted_ppo_update_runner(jax, jax.numpy, spec, config)
    grouped = build_grouped_opponent_update_runner(jax, jax.numpy, spec, config)
    keys = jax.random.split(jax.random.PRNGKey(19), 4)
    empty = batch._replace(active_mask=jax.numpy.zeros_like(batch.active_mask))
    members = tuple((params, opt, empty if i == 1 else batch, key) for i, key in enumerate(keys))
    for count, entropy in [(4, 0.3), (4, 0.12), (3, 0.12), (1, 0.1)]:
        actual = grouped(members[:count], entropy)
        expected = tuple(serial(*member, entropy)[:2] for member in members[:count])
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)


def test_empty_ppo_batch_does_not_advance_optimizer():
    import jax
    from tests.test_jax_policy_entropy import _entropy_case
    from basketworld_jax.train.runtime import build_jitted_ppo_update_runner
    spec, config, params, opt, batch, _, _ = _entropy_case(4, 'empty')
    runner, _ = build_jitted_ppo_update_runner(jax, jax.numpy, spec, config)
    updated, updated_opt, _ = runner(params, opt, batch, jax.random.PRNGKey(2))
    for old, new in zip(jax.tree.leaves((params, opt)), jax.tree.leaves((updated, updated_opt)), strict=True):
        np.testing.assert_array_equal(old, new)


def test_evolving_checkpoint_roundtrip(tmp_path):
    import jax
    import jax.numpy as jnp
    from basketworld_jax.checkpoints.checkpoint import build_checkpoint_payload, save_checkpoint
    from basketworld_jax.train.opponent_cache import OpponentSnapshotCache
    from basketworld_jax.train.evolving_opponents import EvolvingOpponents
    from tests.test_jax_policy_entropy import _entropy_case
    _, _, params, opt, _, _, _ = _entropy_case(1, 'all')
    candidates = [{'params': params, 'info': {'pfsp_id': 'initial', 'update_index': 0}}]
    cache = OpponentSnapshotCache(candidates, capacity=2, interval=10, template=params, jax=jax, jnp=jnp)
    pool = EvolvingOpponents(cache, opt, jax.random.PRNGKey(6), jax=jax, jnp=jnp)
    pool.advance(update=10, assignments={}, params=params, opt_state=opt)
    pool.advance(update=20, assignments={'offense': np.array([0])}, params=params, opt_state=opt)
    assert pool.pending is not None
    payload = build_checkpoint_payload(update_index=1, trainer_config={}, policy_spec={}, frozen_config={},
        params=params, opt_state=opt, current_state={'empty': np.empty((2, 0), dtype=np.float32)}, eval_initial_state={}, base_key=jax.random.PRNGKey(0),
        eval_trajectories=[], last_metrics={}, opponent_pool_state={'evolving_state': pool.payload(), 'pending_params': cache.pending_params})
    save_checkpoint(tmp_path / 'saved', payload)
    loaded = load_checkpoint(tmp_path / 'saved')
    assert loaded['current_state']['empty'].shape == (2, 0)
    assert loaded['current_state']['empty'].dtype == np.float32
    restored = loaded['opponent_pool_state']['evolving_state']
    recovered = EvolvingOpponents(cache, opt, jax.random.PRNGKey(0), jax=jax, jnp=jnp, restore=restored)
    assert recovered.rows() == pool.rows()
    for a, b in zip(jax.tree.leaves(recovered.payload()), jax.tree.leaves(pool.payload()), strict=True):
        np.testing.assert_array_equal(a, b)


def test_actual_opponent_win_percentage_excludes_truncations():
    import jax
    import jax.numpy as jnp
    from types import SimpleNamespace
    from basketworld_jax.train.opponent_cache import OpponentSnapshotCache
    from basketworld_jax.train.evolving_opponents import EvolvingOpponents
    candidate = {'params': {'w': jnp.zeros(1)}, 'info': {'pfsp_id': 'initial', 'update_index': 0}}
    cache = OpponentSnapshotCache([candidate], capacity=2, interval=10,
        template=candidate['params'], jax=jax, jnp=jnp)
    pool = EvolvingOpponents(cache, jnp.array(0), jax.random.PRNGKey(0), jax=jax, jnp=jnp)
    trace = SimpleNamespace(dones=np.ones((1, 4)), active_mask=np.ones((1, 4)),
        truncated=np.array([[0, 0, 0, 1]]), opponent_assignment=np.zeros((1, 4)),
        terminal_learner_win_score=np.array([[0, .5, 1, 0]]))
    pool.observe({'offense': SimpleNamespace(trajectory=trace)})
    assert pool.rows()[0]['games'] == 3
    assert pool.rows()[0]['wins'] == 1
    assert pool.rows()[0]['win_pct'] == pytest.approx(100 / 3)


def test_resume_rejects_mode_conversion_and_incomplete_pool():
    from types import SimpleNamespace
    from basketworld_jax.train.main import _validate_resume_checkpoint_payload
    args = SimpleNamespace(train_opponents=True)
    with pytest.raises(SystemExit, match='Cannot change'):
        _validate_resume_checkpoint_payload({}, trainer_config=None, spec=None, args=args)
    with pytest.raises(SystemExit, match='complete evolving'):
        _validate_resume_checkpoint_payload({'resolved_training_config': {'train_opponents': True}},
            trainer_config=None, spec=None, args=args)


def test_seeded_pool_waits_until_configured_interval_for_next_branch():
    import jax
    import jax.numpy as jnp
    from basketworld_jax.train.opponent_cache import OpponentSnapshotCache
    from basketworld_jax.train.evolving_opponents import EvolvingOpponents
    initial = {'params': {'w': jnp.array([0.])}, 'info': {
        'pfsp_id': 'evolving_initial_u0', 'update_index': 0,
        'cache_added_update': 0, 'cache_admitted_update': 0}}
    cache = OpponentSnapshotCache([initial], capacity=50, interval=50,
        template=initial['params'], jax=jax, jnp=jnp)
    pool = EvolvingOpponents(cache, jnp.array(0), jax.random.PRNGKey(0), jax=jax, jnp=jnp)
    for update in range(1, 50):
        assert pool.advance(update=update, assignments={},
            params={'w': jnp.array([float(update)])}, opt_state=jnp.array(update)) is None
        assert len(pool.states) == 1
        assert pool.pending is None
    event = pool.advance(update=50, assignments={}, params={'w': jnp.array([50.])}, opt_state=jnp.array(50))
    assert event['snapshot'] == 50
    assert set(pool.states) == {'evolving_initial_u0', 'self_u50'}
    np.testing.assert_array_equal(cache.candidates[1]['params']['w'], [50.])
    assert int(pool.states['self_u50']['opt_state']) == 50
