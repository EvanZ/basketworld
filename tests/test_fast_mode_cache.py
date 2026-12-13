"""Regression checks for prebuilt UI executables and checkpoint defaults."""
import numpy as np
import pytest

from basketworld_jax.fast_mode import PreparedFastStep, checkpoint_environment_params


def test_executable_load_skips_tracing_and_rebuilds_corrupt_cache(tmp_path):
    import jax
    import jax.numpy as jnp
    previous = jax.config.jax_compilation_cache_dir
    jax.config.update('jax_compilation_cache_dir', str(tmp_path))
    try:
        value = jnp.array([1., 2.])
        first = PreparedFastStep(jax.jit(lambda x: x + 3), (None, 3), jax)
        np.testing.assert_array_equal(first(value), [4., 5.])
        assert not first.loaded_from_disk
        path = first._path((value,))
        assert path.exists()

        def no_retrace(x):
            raise AssertionError('The prepared executable should bypass tracing')

        second = PreparedFastStep(jax.jit(no_retrace), (None, 3), jax)
        np.testing.assert_array_equal(second(value), [4., 5.])
        assert second.loaded_from_disk
        assert second._path((jnp.ones(3),)) != path
        assert PreparedFastStep(None, (None, 4), jax)._path((value,)) != path
        assert PreparedFastStep(None, (None, 3), jax, name='game-reset')._path((value,)) != path
        assert PreparedFastStep(None, (None, 3), jax, options={'model_type': 'attention'})._path((value,)) != path
        import jax.experimental.colocated_python
        option = 'jax_experimental_colocated_python_object_use_weakrefs_at_backend'
        previous_lifetime = jax.config.values[option]
        try:
            jax.config.update(option, not previous_lifetime)
            assert first._path((value,)) == path
        finally:
            jax.config.update(option, previous_lifetime)

        path.write_bytes(b'incomplete cache file')
        rebuilt = PreparedFastStep(jax.jit(lambda x: x + 3), (None, 3), jax)
        np.testing.assert_array_equal(rebuilt(value), [4., 5.])
        assert not rebuilt.loaded_from_disk
    finally:
        jax.config.update('jax_compilation_cache_dir', previous)


@pytest.mark.parametrize('metrics,expected', [({}, .2), ({'phi_beta': .7}, .7)])
def test_preparation_matches_checkpoint_ui_schedule(metrics, expected):
    metadata = {'env_config': {'players': 4, 'phi_beta_end': .2,
                              'offensive_three_seconds': False}, 'last_metrics': metrics}
    resolved = checkpoint_environment_params(metadata)
    assert resolved['phi_beta'] == expected
    assert resolved['allow_dunks'] is True
    assert resolved['offensive_three_seconds_enabled'] is False
    assert 'phi_beta' not in metadata['env_config']


@pytest.mark.parametrize('cache_fails', [False, True])
def test_checkpoint_publication_prepares_cache_and_survives_cache_failure(tmp_path, monkeypatch, cache_fails):
    from dataclasses import dataclass
    from types import SimpleNamespace
    from basketworld_jax.train import main
    from basketworld_jax import fast_mode

    @dataclass
    class Spec:
        players: int = 4

    calls = []
    monkeypatch.setattr(main, 'TRAIN_FROZEN_VALUES', [])
    for name in ('capture_source_provenance', '_checkpoint_trainer_config_from_args',
                 '_jax_env_config_from_args', '_checkpoint_observation_metadata',
                 '_checkpoint_resolved_training_config', '_effective_env_config_from_args'):
        monkeypatch.setattr(main, name, lambda *args, **kwargs: {})
    monkeypatch.setattr(main, 'build_checkpoint_payload', lambda **kwargs: kwargs)

    def prepare(metadata):
        assert metadata['update_index'] == 50
        calls.append('prepare')
        if cache_fails:
            raise OSError('cache unavailable')

    monkeypatch.setattr(fast_mode, 'prepare_checkpoint_fast_mode', prepare)
    monkeypatch.setattr(main, 'save_checkpoint', lambda *args: calls.append('save'))
    main._save_training_checkpoint(
        checkpoint_dir=str(tmp_path), update_index=50, trainer_config=None, spec=Spec(),
        args=SimpleNamespace(), params=None, opt_state=None, current_state=None,
        eval_initial_state=None, base_key=None, eval_trajectories=[], last_metrics=None,
        opponent_info=None,
    )
    assert calls == ['prepare', 'save', 'save']


def test_prepared_reset_preserves_seeded_sampling_and_observations_follow_edits(tmp_path):
    import jax
    import jax.numpy as jnp
    from basketworld_jax.config import JaxEnvironmentConfig
    from basketworld_jax.env.minimal import (
        build_kernel_static_from_config, reset_batch_minimal,
        build_policy_observation_batch_with_role_flag, build_action_masks_batch,
    )
    from basketworld_jax.fast_mode import make_reset_runner, make_observation_runner, observation_options
    previous = jax.config.jax_compilation_cache_dir
    jax.config.update('jax_compilation_cache_dir', str(tmp_path))
    try:
        static = build_kernel_static_from_config(JaxEnvironmentConfig(players=3), jnp)
        reset = make_reset_runner(static, jax, jnp)
        options = observation_options({'model_type': 'mlp'})
        observe = make_observation_runner(static, options, jax, jnp)
        states = []
        for seed in (17, 31):
            keys = jnp.asarray([jax.random.PRNGKey(seed)])
            state = reset(keys)
            reference = reset_batch_minimal(static, keys, jax, jnp)
            for actual, expected in zip(jax.tree_util.tree_leaves(state),
                                        jax.tree_util.tree_leaves(reference), strict=True):
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            states.append(state)
            for role, ids in ((1., static.offense_ids), (-1., static.defense_ids)):
                # Check observations after an actual board edit, using the
                # existing eager model-input and mask builders as the oracle.
                edited = state._replace(positions=jnp.roll(state.positions, 1, axis=1))
                output = observe(edited, jnp.asarray(role, dtype=jnp.float32), ids)
                expected = build_policy_observation_batch_with_role_flag(
                    static, edited, role, jnp, **options)
                np.testing.assert_allclose(output['obs'], expected, rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(output['action_mask'], build_action_masks_batch(static, edited, jnp)[0])
        assert not np.array_equal(states[0].positions, states[1].positions)
        restored = make_reset_runner(static, jax, jnp)
        restored(jnp.asarray([jax.random.PRNGKey(17)]))
        assert restored.loaded_from_disk
    finally:
        jax.config.update('jax_compilation_cache_dir', previous)
