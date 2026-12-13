"""Shared single-court executable and persistent cache for interactive play."""
from __future__ import annotations

from functools import lru_cache
import json
import hashlib
import logging
import os
from pathlib import Path
import pickle
import tempfile
import threading
import time

import numpy as np


_PREPARATION_LOCK = threading.RLock()


def configure_cache(jax):
    configured = jax.config.jax_compilation_cache_dir
    path = Path(configured or os.environ.get(
        'BASKETWORLD_JAX_CACHE_DIR',
        Path(__file__).resolve().parents[1] / 'var/jax_compilation_cache',
    )).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update('jax_compilation_cache_dir', str(path))
    return path


def make_fast_step_runner(static, jax, jnp):
    from basketworld_jax.env.minimal import (
        build_action_masks_batch, build_shot_profile_batch, step_batch_minimal,
    )

    configure_cache(jax)

    @jax.jit
    def fast_mode_step(state, actions, rng_keys, multi_possession_limit,
                       made_basket_restart_mode, check_deadline_steps, check_setup_steps):
        runtime_static = static._replace(
            multi_possession_limit=multi_possession_limit,
            made_basket_restart_mode=made_basket_restart_mode,
            check_deadline_steps=check_deadline_steps,
            check_setup_steps=check_setup_steps,
        )
        output = step_batch_minimal(runtime_static, state, actions, rng_keys, jax, jnp)
        shot_profile = build_shot_profile_batch(runtime_static, output.state, jnp)
        return (output, build_action_masks_batch(runtime_static, output.state, jnp),
                shot_profile['probability'], shot_profile['expected_points'])

    return PreparedFastStep(fast_mode_step, static, jax)


def make_reset_runner(static, jax, jnp):
    from basketworld_jax.env.minimal import reset_batch_minimal

    @jax.jit
    def reset(rng_keys):
        return reset_batch_minimal(static, rng_keys, jax, jnp)

    return PreparedFastStep(reset, static, jax, name='game-reset')


def observation_options(spec):
    """Only observation-building flags affect this executable, not weights."""
    from types import SimpleNamespace
    if isinstance(spec, dict):
        spec = SimpleNamespace(**spec)
    schema = int(getattr(spec, 'observation_schema_version', 1))
    return {
        'model_type': str(spec.model_type),
        'rebound_win_prob_features': bool(getattr(spec, 'rebound_win_prob_features', False)),
        'rebound_target_observation_features': bool(getattr(spec, 'rebound_target_observation_features', True)),
        'multi_possession_features': bool(getattr(spec, 'multi_possession_features', False)),
        'shooting_skill_features': schema >= 7,
        'team_clearance_features': schema >= 6,
        'check_clearance_features': schema >= 5,
    }


def build_ui_observation(static, state, role_flag, team_ids, options, jnp):
    """Device arrays for the UI, before its legacy checkpoint adaptation."""
    from basketworld_jax.env.minimal import (
        build_action_masks_batch, build_policy_observation_batch_with_role_flag,
        build_token_observation_components_batch,
    )
    obs = build_policy_observation_batch_with_role_flag(
        static, state, role_flag, jnp, **options)
    token_options = {k: v for k, v in options.items() if k != 'model_type'}
    players, globals_vec, _ = build_token_observation_components_batch(
        static, state, role_flag, jnp, **token_options)
    skills = jnp.stack([
        state.layup_pct[:, team_ids] - static.base_layup_pct,
        state.three_pt_pct[:, team_ids] - static.base_three_pt_pct,
        state.dunk_pct[:, team_ids] - static.base_dunk_pct,
    ], axis=-1).reshape((1, -1))
    return {
        'obs': obs,
        'action_mask': build_action_masks_batch(static, state, jnp)[0],
        'role_flag': jnp.asarray([role_flag], dtype=jnp.float32),
        'skills': skills[0], 'players': players[0], 'globals': globals_vec[0],
    }


def make_observation_runner(static, options, jax, jnp):
    @jax.jit
    def observation(state, role_flag, team_ids):
        return build_ui_observation(static, state, role_flag, team_ids, options, jnp)

    return PreparedFastStep(observation, static, jax, name='game-observation', options=options)


@lru_cache(maxsize=1)
def _source_digest():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    # Any simulator/helper change invalidates a serialized executable.
    for package in ('basketworld_jax', 'basketworld'):
        for path in sorted((root / package).rglob('*.py')):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


class PreparedFastStep:
    """Load a compatible local executable without repeating JAX tracing."""

    def __init__(self, runner, static, jax, *, name='fast-mode', options=None):
        self.runner, self.static, self.jax = runner, static, jax
        self.name, self.options = name, options
        self.compiled = None
        self.loaded_from_disk = False
        self.artifact_path = None

    def _path(self, args):
        import jaxlib
        digest = hashlib.sha256(_source_digest().encode())
        digest.update(json.dumps([self.name, self.options], sort_keys=True).encode())
        digest.update(str(self.jax.tree_util.tree_structure(args)).encode())
        # Static geometry, rules and fitted rebound tables are embedded constants.
        for value in self.static:
            if value is None:
                digest.update(b"None")
                continue
            array = np.asarray(value)
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(array.tobytes())
        for value in self.jax.tree_util.tree_leaves(args):
            array = np.asarray(value)
            digest.update(str((array.shape, array.dtype, getattr(value, 'weak_type', False))).encode())
        # Orbax lazily registers this Python-object lifetime option during a
        # restore. It does not affect compiled numerical code; including it
        # makes training/CLI preparation differ from the UI after loading weights.
        non_compiler_options = {
            'jax_default_device',
            'jax_experimental_colocated_python_object_use_weakrefs_at_backend',
        }
        config = {k: str(v) for k, v in self.jax.config.values.items()
                  if k not in non_compiler_options and not any(word in k for word in ('cache', 'log', 'debug', 'traceback', 'explain'))}
        platform = [(d.platform, d.device_kind, d.client.platform_version) for d in self.jax.devices('cpu')]
        cpu_info = Path('/proc/cpuinfo')
        cpu = [line for line in cpu_info.read_text().splitlines()
               if line.startswith(('model name', 'flags'))][:2] if cpu_info.exists() else []
        digest.update(json.dumps([self.jax.__version__, jaxlib.__version__, config, platform,
                                  cpu, os.environ.get('XLA_FLAGS', '')], sort_keys=True).encode())
        return configure_cache(self.jax) / (self.name + '-' + digest.hexdigest() + '.pkl')

    def __call__(self, *args):
        if self.compiled is not None:
            return self.compiled(*args)
        # Preparation temporarily changes JAX's global cache configuration.
        # Serialize cold preparations, including the background step warmup.
        with _PREPARATION_LOCK:
            return self._prepare_and_call(*args)

    def _prepare_and_call(self, *args):
        from jax.experimental.serialize_executable import serialize, deserialize_and_load
        if self.compiled is None:
            path = self._path(args)
            self.artifact_path = path
            if path.exists():
                try:
                    binary, in_tree, out_tree = pickle.loads(path.read_bytes())
                    self.compiled = deserialize_and_load(binary, in_tree, out_tree, backend='cpu')
                    result = self.compiled(*args)
                    self.jax.block_until_ready(result)
                    self.loaded_from_disk = True
                    return result
                except Exception as exc:
                    self.compiled = None
                    logging.getLogger(__name__).warning('Rebuilding unavailable %s executable: %s', self.name, exc)
            if self.compiled is None:
                # Compile a fresh binary for serialization. Re-serializing a
                # CPU executable loaded from JAX's cache loses fusion symbols.
                from jax.experimental.compilation_cache import compilation_cache
                cache_enabled = self.jax.config.jax_enable_compilation_cache
                try:
                    self.jax.config.update('jax_enable_compilation_cache', False)
                    compilation_cache.reset_cache()
                    self.compiled = self.runner.lower(*args).compile()
                finally:
                    self.jax.config.update('jax_enable_compilation_cache', cache_enabled)
                    compilation_cache.reset_cache()
                try:
                    binary = pickle.dumps(serialize(self.compiled))
                    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                        temporary = Path(handle.name)
                        handle.write(binary)
                    try:
                        os.replace(temporary, path)
                    finally:
                        temporary.unlink(missing_ok=True)
                except Exception as exc:
                    logging.getLogger(__name__).warning('Could not save %s executable: %s', self.name, exc)
        return self.compiled(*args)


def checkpoint_environment_params(metadata):
    """Resolve the same saved environment and shaping schedule used by the UI."""
    from basketworld.domain import Team
    config = dict(metadata.get('env_config') or metadata.get('frozen_config') or {})
    if not config:
        raise ValueError('JAX checkpoint is missing env_config/frozen_config metadata.')
    team = config.get('training_team')
    if isinstance(team, str):
        config['training_team'] = Team.DEFENSE if team.strip().lower() == 'defense' else Team.OFFENSE
    if 'offensive_three_seconds' in config and 'offensive_three_seconds_enabled' not in config:
        config['offensive_three_seconds_enabled'] = bool(config.pop('offensive_three_seconds'))
    config.setdefault('allow_dunks', True)
    if config.get('phi_beta') in ('', None):
        metrics = metadata.get('last_metrics') or {}
        candidates = [metrics.get(key) for key in ('phi_beta', 'phi_beta_mean', 'offense_phi_beta_mean')]
        candidates += [config.get(key) for key in ('phi_beta_end', 'phi_beta_start')]
        for value in candidates:
            if value in ('', None):
                continue
            try:
                config['phi_beta'] = float(value)
                break
            except (TypeError, ValueError):
                continue
    return config


def prepare_checkpoint_fast_mode(metadata):
    from basketworld_jax.config import JaxEnvironmentConfig, normalize_runtime_environment_config
    config = normalize_runtime_environment_config(
        JaxEnvironmentConfig.from_dev_game_params({}, checkpoint_environment_params(metadata)))
    # Weights and update number do not affect the simulator executable.
    options = observation_options(metadata['policy_spec'])
    return _prepare_environment(json.dumps(config.as_metadata(), sort_keys=True),
                                json.dumps(options, sort_keys=True))


@lru_cache(maxsize=8)
def _prepare_environment(config_json, options_json):
    import jax
    import jax.numpy as jnp
    from basketworld_jax.config import JaxEnvironmentConfig
    from basketworld_jax.env.minimal import build_kernel_static_from_config

    started = time.perf_counter()
    cache = configure_cache(jax)
    config = JaxEnvironmentConfig.from_mapping(json.loads(config_json))
    # The interactive app uses the CPU even when training runs on another device.
    with jax.default_device(jax.devices('cpu')[0]):
        static = build_kernel_static_from_config(config, jnp)
        keys = jnp.asarray([jax.random.PRNGKey(0)])
        reset_runner = make_reset_runner(static, jax, jnp)
        state = reset_runner(keys)
        jax.block_until_ready(state)
        observation_runner = make_observation_runner(static, json.loads(options_json), jax, jnp)
        for role, ids in ((1., static.offense_ids), (-1., static.defense_ids)):
            obs = observation_runner(state, jnp.asarray(role, dtype=jnp.float32),
                                     jnp.asarray(ids, dtype=jnp.int32))
            jax.block_until_ready(obs)
        runner = make_fast_step_runner(static, jax, jnp)
        output = runner(state, jnp.zeros((1, config.players * 2), dtype=jnp.int32), keys,
                        static.multi_possession_limit, static.made_basket_restart_mode,
                        static.check_deadline_steps, static.check_setup_steps)
        jax.block_until_ready(output)
        runners = (reset_runner, observation_runner, runner)
        if any(r.artifact_path is None or not r.artifact_path.exists() for r in runners):
            raise OSError('UI executable was not saved.')
    result = {'cache_dir': str(cache), 'preparation_seconds': time.perf_counter() - started,
              'artifacts': {r.name: str(r.artifact_path) for r in runners}}
    print(f"[Fast Mode] Prepared reset, observations and single-court step in "
          f"{result['preparation_seconds']:.2f}s at {cache}", flush=True)
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Prepare the UI Fast Mode cache for an existing checkpoint.')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.checkpoint / 'metadata.json').read_text())
    print(json.dumps(prepare_checkpoint_fast_mode(metadata)))


if __name__ == '__main__':
    main()
