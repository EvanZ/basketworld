from __future__ import annotations

from basketworld_jax.shot_defense import shot_defense_enabled, validate_trained_shot_defense

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from basketworld.domain import Team

from basketworld_jax.checkpoints import load_checkpoint
from basketworld_jax.config import (
    JaxEnvironmentConfig,
    normalize_runtime_environment_config,
)
from basketworld_jax.env.minimal import (
    CHECK_CLEARANCE_OBSERVATION_SCHEMA_VERSION,
    MULTI_POSSESSION_SCHEMA_VERSION,
    build_action_masks_batch,
    build_kernel_static_from_config,
    build_policy_intent_context_batch,
    build_policy_observation_batch,
    build_token_observation_components_batch,
    snapshot_state_from_env,
    stack_state_snapshots,
)
from basketworld_jax.models import (
    ActorCriticSpec,
    TEAM_ACTION_MODE_AUTOREGRESSIVE,
    actor_critic_forward,
    apply_action_mask,
    run_actor_critic,
)
from basketworld_jax.train.cli import ensure_jax_available


METADATA_FILENAME = "metadata.json"
STATE_SUBDIR = "state"


class UnsupportedCheckpointFormatError(ValueError):
    """Raised when a supported JAX inference path receives another artifact."""


def _adapt_observation_to_checkpoint(flat_obs, static, spec, jnp):
    """Adapt the current multi-possession observation for older inference."""
    expected_dim = int(spec.flat_obs_dim)
    current_dim = int(flat_obs.shape[-1])
    if current_dim == expected_dim:
        return flat_obs
    if current_dim < expected_dim:
        raise ValueError(
            f"Policy observation dim {current_dim} is smaller than checkpoint dim {expected_dim}."
        )
    n_players = int(static.role_encoding.shape[0])
    schema_version = int(getattr(spec, "observation_schema_version", 1))
    added_player_features = {2: 5, 3: 1}.get(schema_version)
    if not (
        bool(getattr(spec, "multi_possession_features", False))
        and added_player_features is not None
        and current_dim - expected_dim == (added_player_features * n_players)
    ):
        raise ValueError(
            "Policy observation does not match a supported checkpoint schema "
            f"adaptation (runtime={current_dim}, checkpoint={expected_dim}, schema={schema_version})."
        )
    if str(spec.model_type) == "attention":
        token_count = int(spec.token_player_count)
        current_token_dim = int(spec.token_dim) + added_player_features
        players = flat_obs[:, : token_count * current_token_dim].reshape(
            flat_obs.shape[0], token_count, current_token_dim
        )[:, :, : int(spec.token_dim)]
        global_start = token_count * current_token_dim
        globals_and_role = flat_obs[:, global_start:]
        return jnp.concatenate(
            [players.reshape(flat_obs.shape[0], -1), globals_and_role], axis=1
        ).astype(jnp.float32)
    offense_count = int(static.offense_ids.shape[0])
    tail_dim = 1 + (3 * offense_count)
    remove_width = added_player_features * n_players
    remove_start = current_dim - tail_dim - remove_width
    return jnp.concatenate(
        [flat_obs[:, :remove_start], flat_obs[:, remove_start + remove_width :]],
        axis=1,
    ).astype(jnp.float32)


def is_checkpoint_path(path: str | Path) -> bool:
    checkpoint_path = Path(path)
    return checkpoint_path.is_dir() and (checkpoint_path / METADATA_FILENAME).is_file() and (
        checkpoint_path / STATE_SUBDIR
    ).exists()


def require_checkpoint_path(path: str | Path) -> Path:
    checkpoint_path = Path(path)
    if not is_checkpoint_path(checkpoint_path):
        raise UnsupportedCheckpointFormatError(
            f"Unsupported checkpoint format at {checkpoint_path}. "
            "JAX checkpoint directories containing metadata.json and state/ are required; "
            "SB3/PyTorch artifacts are not supported."
        )
    return checkpoint_path


class JAXInferenceModel:
    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        environment_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        checkpoint_path = require_checkpoint_path(checkpoint_path)
        self.checkpoint_path = str(checkpoint_path)
        self.jax, self.jnp = ensure_jax_available("basketworld_jax/inference/policy.py")
        payload = load_checkpoint(checkpoint_path)
        self.params = self.jax.device_put(payload["params"])
        self.spec = ActorCriticSpec(**dict(payload["policy_spec"]))
        self.metadata = {
            "checkpoint_path": str(checkpoint_path),
            "update_index": int(payload.get("update_index", 0)),
            "saved_at": payload.get("saved_at"),
            "policy_spec": dict(payload.get("policy_spec", {})),
            "trainer_config": dict(payload.get("trainer_config", {})),
            "frozen_config": dict(payload.get("frozen_config", {})),
            "env_config": dict(payload.get("env_config", {}) or {}),
            "effective_env_config": dict(payload.get("effective_env_config", {}) or {}),
            "last_metrics": dict(payload.get("last_metrics", {}) or {}),
            "checkpoint_version": int(payload.get("checkpoint_version", 0)),
        }
        self.environment_config = normalize_runtime_environment_config(
            JaxEnvironmentConfig.from_evaluation_request(
                {},
                environment_overrides,
                checkpoint_metadata=payload,
            )
        )
        validate_trained_shot_defense(payload, self.environment_config)
        config_multi = bool(self.environment_config.enable_multi_possession)
        spec_multi = bool(getattr(self.spec, "multi_possession_features", False))
        if config_multi != spec_multi:
            raise ValueError(
                "JAX checkpoint policy_spec and environment metadata disagree on "
                f"multi-possession observations (policy={spec_multi}, environment={config_multi})."
            )
        if config_multi and not shot_defense_enabled(self.environment_config):
            runtime_schema = int(
                self.environment_config.multi_possession_schema_version
                or (
                    6
                    if self.environment_config.require_all_offense_clear
                    else (
                        CHECK_CLEARANCE_OBSERVATION_SCHEMA_VERSION
                        if int(self.environment_config.check_clearance) > 0
                        else MULTI_POSSESSION_SCHEMA_VERSION
                    )
                )
            )
            checkpoint_schema = int(
                getattr(self.spec, "observation_schema_version", 1)
            )
            compatible = (
                {6}
                if self.environment_config.require_all_offense_clear
                else (
                    {int(CHECK_CLEARANCE_OBSERVATION_SCHEMA_VERSION)}
                    if int(self.environment_config.check_clearance) > 0
                    else {2, 3, int(MULTI_POSSESSION_SCHEMA_VERSION)}
                )
            )
            if (
                runtime_schema
                != (
                    6
                    if self.environment_config.require_all_offense_clear
                    else (
                        int(CHECK_CLEARANCE_OBSERVATION_SCHEMA_VERSION)
                        if int(self.environment_config.check_clearance) > 0
                        else int(MULTI_POSSESSION_SCHEMA_VERSION)
                    )
                )
                or checkpoint_schema not in compatible
            ):
                raise ValueError(
                    "JAX checkpoint policy_spec and environment metadata use "
                    "incompatible observation schemas "
                    f"(policy={checkpoint_schema}, environment={runtime_schema})."
                )
        for key in (
            "play_name_metadata",
            "play_name_map",
            "model_codename",
            "observation_metadata",
        ):
            if key in payload:
                self.metadata[key] = payload[key]
        self._prepared_env = None
        self._prepared_observer_is_offense = True
        self._sample_key = self.jax.random.PRNGKey(0)
        self._static_cache: dict[bool, Any] = {}
        self._last_team_outputs: dict[str, Any] | None = None
        self._masked_runner = self._build_masked_runner()
        self._autoregressive_runner = self._build_autoregressive_runner()
        self._player_first_runner = self._build_player_first_runner()
        self._selector_runner = self._build_selector_runner()

    def _build_masked_runner(self):
        @self.jax.jit
        def _runner(params, flat_obs, team_action_mask, intent_context):
            forward_out = actor_critic_forward(
                params,
                flat_obs,
                self.spec,
                self.jnp,
                intent_context=intent_context,
            )
            masked_out = apply_action_mask(
                forward_out["flat_policy_logits"],
                team_action_mask,
                self.spec,
                self.jax,
                self.jnp,
            )
            return {
                **masked_out,
                "attention_weights": forward_out["attention_weights"],
                "values": forward_out["values"],
            }

        return _runner

    def _build_autoregressive_runner(self):
        @self.jax.jit
        def _runner(
            params,
            flat_obs,
            team_action_mask,
            intent_context,
            sample_key,
            ball_holder,
            team_ids,
        ):
            return run_actor_critic(
                params,
                flat_obs,
                team_action_mask,
                self.spec,
                sample_key,
                self.jax,
                self.jnp,
                intent_context=intent_context,
                ball_holder=ball_holder,
                controlled_player_ids=team_ids,
            )

        return _runner

    def _build_player_first_runner(self):
        """Each player's legal distribution with that player decoded first."""
        @self.jax.jit
        def _runner(params, flat_obs, team_action_mask, intent_context):
            n = int(self.spec.training_player_count)
            # Rotate the order so each batch row puts a different player first.
            order = (self.jnp.arange(n)[:, None] + self.jnp.arange(n)[None, :]) % n
            obs = self.jnp.repeat(flat_obs, n, axis=0)
            mask = self.jnp.repeat(team_action_mask, n, axis=0)
            context = self.jax.tree_util.tree_map(lambda x: self.jnp.repeat(x, n, axis=0), intent_context)
            out = actor_critic_forward(params, obs, self.spec, self.jnp,
                intent_context=context, action_order=order,
                teacher_actions=self.jnp.zeros((n, n), dtype=self.jnp.int32))
            probs = apply_action_mask(out["flat_policy_logits"], mask, self.spec, self.jax, self.jnp)["probs"]
            return probs[self.jnp.arange(n), self.jnp.arange(n)]
        return _runner

    def _build_selector_runner(self):
        @self.jax.jit
        def _runner(params, flat_obs):
            batch_size = flat_obs.shape[0]
            neutral_context = {
                "intent_index": self.jnp.zeros((batch_size,), dtype=self.jnp.int32),
                "intent_gate": self.jnp.zeros((batch_size,), dtype=self.jnp.float32),
            }
            forward_out = actor_critic_forward(
                params,
                flat_obs,
                self.spec,
                self.jnp,
                intent_context=neutral_context,
            )
            return {
                "selector_logits": forward_out["selector_logits"],
                "selector_values": forward_out["selector_values"],
            }

        return _runner

    def _resolve_base_env(self, env):
        return getattr(env, "unwrapped", env)

    def _build_static_for_role(self, observer_is_offense: bool):
        cache_key = bool(observer_is_offense)
        cached = self._static_cache.get(cache_key)
        if cached is not None:
            return cached

        desired_team = Team.OFFENSE if bool(observer_is_offense) else Team.DEFENSE
        role_config = replace(self.environment_config, training_team=desired_team)
        static = build_kernel_static_from_config(role_config, self.jnp)

        self._static_cache[cache_key] = static
        return static

    def _state_from_snapshot(self, snapshot):
        if shot_defense_enabled(self.environment_config):
            for field in ("rim_protection_skill", "contested_shooting_skill"):
                if field not in snapshot:
                    raise ValueError(f"Snapshot is missing persistent {field} for this policy.")
        return stack_state_snapshots([snapshot], self.jnp)

    def _snapshot_cache_key(self, source, observer_is_offense: bool, snapshot: dict[str, Any]):
        array_keys = (
            "positions",
            "offense_lane_steps",
            "defense_lane_steps",
            "layup_pct",
            "three_pt_pct",
            "dunk_pct",
            "rebound_skill",
            "rebound_skill_specialist",
            "pressure_skill",
            "steal_skill",
            "ball_handling_skill",
            "passing_skill",
            "shot_contest_skill",
            "rim_protection_skill",
            "contested_shooting_skill",
        )
        scalar_keys = (
            "ball_holder",
            "shot_clock",
            "step_count",
            "episode_ended",
            "pressure_exposure",
            "cached_phi",
            "offense_score",
            "defense_score",
            "assist_active",
            "assist_passer",
            "assist_recipient",
            "assist_expires_at",
            "intent_index",
            "intent_active",
            "intent_age",
            "intent_commitment_remaining",
            "intent_visible_to_defense",
            "defense_intent_index",
            "defense_intent_active",
            "defense_intent_age",
            "defense_intent_commitment_remaining",
        )
        arrays = tuple(np.asarray(snapshot.get(key, [])).tobytes() for key in array_keys)
        scalars = tuple(snapshot[key] for key in scalar_keys)
        clearance = np.asarray(
            snapshot.get("offense_clearance", []), dtype=np.int8
        ).tobytes()
        return (id(source), bool(observer_is_offense), arrays, scalars, clearance)

    def _snapshot_from_source(self, source) -> dict[str, Any]:
        if isinstance(source, Mapping):
            return dict(source)
        if callable(source):
            snapshot = source()
            if not isinstance(snapshot, Mapping):
                raise TypeError("JAX inference state providers must return a state snapshot mapping.")
            return dict(snapshot)
        return snapshot_state_from_env(self._resolve_base_env(source))

    def prepare_for_role(self, env=None, *, observer_is_offense: bool) -> None:
        self._prepared_env = env
        self._prepared_observer_is_offense = bool(observer_is_offense)
        self._build_static_for_role(observer_is_offense)

    def prepare_for_snapshot(
        self, snapshot: Mapping[str, Any], *, observer_is_offense: bool
    ) -> None:
        """Prepare inference directly from a JAX state snapshot mapping."""
        self.prepare_for_role(dict(snapshot), observer_is_offense=observer_is_offense)

    def _team_outputs(
        self,
        env,
        observer_is_offense: bool,
        *,
        force_autoregressive_refresh: bool = False,
    ):
        snapshot = self._snapshot_from_source(env)
        cache_key = self._snapshot_cache_key(env, observer_is_offense, snapshot)
        if (
            not force_autoregressive_refresh
            and self._last_team_outputs is not None
            and self._last_team_outputs.get("key") == cache_key
        ):
            return self._last_team_outputs["masked_out"]

        static = self._build_static_for_role(observer_is_offense)
        state = self._state_from_snapshot(snapshot)
        flat_obs = build_policy_observation_batch(
            static,
            state,
            self.jnp,
            model_type=self.spec.model_type,
            rebound_win_prob_features=bool(getattr(self.spec, "rebound_win_prob_features", False)),
            rebound_target_observation_features=bool(getattr(self.spec, "rebound_target_observation_features", True)),
            multi_possession_features=bool(getattr(self.spec, "multi_possession_features", False)),
            shooting_skill_features=int(getattr(self.spec, 'observation_schema_version', 1)) >= 7,
            team_clearance_features=(
                int(getattr(self.spec, "observation_schema_version", 1)) >= 6
            ),
            check_clearance_features=(
                int(getattr(self.spec, "observation_schema_version", 1)) >= 5
            ),
        )
        flat_obs = _adapt_observation_to_checkpoint(
            flat_obs,
            static,
            self.spec,
            self.jnp,
        )
        full_action_mask = build_action_masks_batch(static, state, self.jnp)
        team_ids = static.offense_ids if bool(observer_is_offense) else static.defense_ids
        team_action_mask = self.jnp.take(full_action_mask, team_ids, axis=1)
        intent_context = build_policy_intent_context_batch(static, state, self.jnp)
        if str(getattr(self.spec, "team_action_mode", "independent")) == TEAM_ACTION_MODE_AUTOREGRESSIVE:
            self._sample_key, sample_key = self.jax.random.split(self._sample_key)
            masked_out = self._autoregressive_runner(
                self.params,
                flat_obs,
                team_action_mask,
                intent_context,
                sample_key,
                state.ball_holder,
                team_ids,
            )
        else:
            masked_out = self._masked_runner(
                self.params,
                flat_obs,
                team_action_mask,
                intent_context,
            )
        self._last_team_outputs = {
            "key": cache_key,
            "masked_out": masked_out,
        }
        return masked_out

    def observation_vector(self, env, *, observer_is_offense: bool):
        static = self._build_static_for_role(observer_is_offense)
        state = self._state_from_snapshot(self._snapshot_from_source(env))
        flat_obs = build_policy_observation_batch(
            static,
            state,
            self.jnp,
            model_type=self.spec.model_type,
            rebound_win_prob_features=bool(getattr(self.spec, "rebound_win_prob_features", False)),
            rebound_target_observation_features=bool(getattr(self.spec, "rebound_target_observation_features", True)),
            multi_possession_features=bool(getattr(self.spec, "multi_possession_features", False)),
            shooting_skill_features=int(getattr(self.spec, 'observation_schema_version', 1)) >= 7,
            team_clearance_features=(
                int(getattr(self.spec, "observation_schema_version", 1)) >= 6
            ),
            check_clearance_features=(
                int(getattr(self.spec, "observation_schema_version", 1)) >= 5
            ),
        )
        flat_obs = _adapt_observation_to_checkpoint(
            flat_obs,
            static,
            self.spec,
            self.jnp,
        )
        return np.asarray(self.jax.device_get(flat_obs[0]), dtype=np.float32)

    def observation_tokens(self, env, *, observer_is_offense: bool):
        if str(self.spec.model_type) != "attention":
            return None
        static = self._build_static_for_role(observer_is_offense)
        state = self._state_from_snapshot(self._snapshot_from_source(env))
        players, globals_vec, _ = build_token_observation_components_batch(
            static,
            state,
            static.training_role_flag,
            self.jnp,
            rebound_win_prob_features=bool(
                getattr(self.spec, "rebound_win_prob_features", False)
            ),
            rebound_target_observation_features=bool(getattr(self.spec, "rebound_target_observation_features", True)),
            multi_possession_features=bool(getattr(self.spec, "multi_possession_features", False)),
            shooting_skill_features=int(getattr(self.spec, 'observation_schema_version', 1)) >= 7,
            team_clearance_features=(
                int(getattr(self.spec, "observation_schema_version", 1)) >= 6
            ),
            check_clearance_features=(
                int(getattr(self.spec, "observation_schema_version", 1)) >= 5
            ),
        )
        rebound_target_observation_features = bool(
            getattr(self.spec, "rebound_target_observation_features", True)
        )
        player_labels = [
            "q_norm", "r_norm", "role", "has_ball", "layup_pct", "three_pt_pct",
            "dunk_pct", "lane_steps_norm", "expected_points", "turnover_probability",
            "pass_steal_probability", "distance_to_ball", "distance_to_best_ep_player",
            "distance_to_nearest_opponent", "distance_to_nearest_teammate",
        ]
        if rebound_target_observation_features:
            player_labels.append("distance_to_expected_rebound_target")
        player_labels.append("rebound_skill")
        if rebound_target_observation_features:
            player_labels.append("rebound_skill_specialist")
        if bool(getattr(self.spec, "rebound_win_prob_features", False)):
            player_labels.append("rebound_win_probability")
        if bool(getattr(self.spec, "multi_possession_features", False)):
            player_labels.extend(
                [
                    "is_inbounder",
                    "on_court",
                    "pressure_skill",
                    "steal_skill",
                    "ball_handling_skill",
                    "passing_skill",
                    "shot_contest_skill",
            "rim_protection_skill",
            "contested_shooting_skill",
                ]
            )
        global_labels = ["shot_clock_norm", "pressure_exposure", "hoop_q_norm", "hoop_r_norm"]
        if rebound_target_observation_features:
            global_labels.extend(
                ["expected_rebound_target_q", "expected_rebound_target_r", "target_entropy"]
            )
        if bool(getattr(self.spec, "rebound_win_prob_features", False)):
            global_labels.append("offensive_rebound_probability")
        if bool(getattr(self.spec, "multi_possession_features", False)):
            global_labels.extend(
                [
                    "relative_score",
                    "possessions_remaining_norm",
                    "clearance_required",
                    "restart_phase",
                    "restart_countdown_norm",
                ]
            )
        return {
            "players": np.asarray(self.jax.device_get(players[0]), dtype=np.float32),
            "players_labels": player_labels,
            "globals": np.asarray(self.jax.device_get(globals_vec[0]), dtype=np.float32),
            "globals_labels": global_labels,
        }

    def predict(self, obs=None, deterministic: bool = False):
        if self._prepared_env is None:
            raise RuntimeError("JAXInferenceModel.predict called before prepare_for_role.")

        autoregressive = (
            str(getattr(self.spec, "team_action_mode", "independent"))
            == TEAM_ACTION_MODE_AUTOREGRESSIVE
        )
        masked_out = self._team_outputs(
            self._prepared_env,
            self._prepared_observer_is_offense,
            force_autoregressive_refresh=autoregressive,
        )
        if deterministic:
            actions = masked_out["deterministic_actions"]
            if autoregressive:
                masked_out = {
                    **masked_out,
                    "masked_logits": masked_out["deterministic_masked_logits"],
                    "log_probs": masked_out["deterministic_log_probs"],
                    "probs": masked_out["deterministic_probs"],
                    "entropy": masked_out["deterministic_entropy"],
                }
                if self._last_team_outputs is not None:
                    self._last_team_outputs["masked_out"] = masked_out
        elif autoregressive:
            actions = masked_out["sampled_actions"]
        else:
            self._sample_key, sample_key = self.jax.random.split(self._sample_key)
            actions = self.jax.random.categorical(
                sample_key,
                masked_out["masked_logits"],
                axis=-1,
            ).astype(self.jnp.int32)
        actions_np = np.asarray(self.jax.device_get(actions[0]), dtype=np.int32)
        return actions_np, None

    def action_probabilities(self, obs=None):
        if self._prepared_env is None:
            return None
        masked_out = self._team_outputs(
            self._prepared_env,
            self._prepared_observer_is_offense,
        )
        probs = np.asarray(self.jax.device_get(masked_out["probs"][0]), dtype=np.float32)
        return [probs[idx] for idx in range(probs.shape[0])]

    def state_value(self, env, *, observer_is_offense: bool) -> float:
        masked_out = self._team_outputs(env, bool(observer_is_offense))
        values = np.asarray(self.jax.device_get(masked_out["values"]), dtype=np.float32).reshape(-1)
        if values.size == 0:
            return 0.0
        return float(values[0])

    def has_intent_selector(self) -> bool:
        return bool(getattr(self.spec, "intent_selector_enabled", False))

    def get_intent_selector_outputs(self, obs=None):
        if not self.has_intent_selector() or self._prepared_env is None:
            return None, None
        static = self._build_static_for_role(observer_is_offense=True)
        state = self._state_from_snapshot(
            self._snapshot_from_source(self._prepared_env)
        )
        flat_obs = build_policy_observation_batch(
            static,
            state,
            self.jnp,
            model_type=self.spec.model_type,
            rebound_win_prob_features=bool(getattr(self.spec, "rebound_win_prob_features", False)),
            rebound_target_observation_features=bool(getattr(self.spec, "rebound_target_observation_features", True)),
            multi_possession_features=bool(getattr(self.spec, "multi_possession_features", False)),
            shooting_skill_features=int(getattr(self.spec, 'observation_schema_version', 1)) >= 7,
            team_clearance_features=(
                int(getattr(self.spec, "observation_schema_version", 1)) >= 6
            ),
            check_clearance_features=(
                int(getattr(self.spec, "observation_schema_version", 1)) >= 5
            ),
        )
        selector_out = self._selector_runner(self.params, flat_obs)
        logits = np.asarray(
            self.jax.device_get(selector_out["selector_logits"][0]),
            dtype=np.float32,
        )
        values = np.asarray(
            self.jax.device_get(selector_out["selector_values"][0:1]),
            dtype=np.float32,
        )
        return logits, values

    def attention_payload(self, env, *, observer_is_offense: bool):
        if str(self.spec.model_type) != "attention":
            return None
        masked_out = self._team_outputs(env, bool(observer_is_offense))
        weights_device = masked_out.get("attention_weights")
        if weights_device is None:
            return None
        weights = np.asarray(self.jax.device_get(weights_device[0]), dtype=np.float32)
        if weights.ndim != 3 or weights.shape[0] <= 0 or weights.shape[1] <= 0:
            return None

        static = self._build_static_for_role(observer_is_offense)
        state = self._state_from_snapshot(self._snapshot_from_source(env))
        intent_context = build_policy_intent_context_batch(static, state, self.jnp)
        intent_index = np.asarray(self.jax.device_get(intent_context["intent_index"]), dtype=np.int32)
        intent_gate = np.asarray(self.jax.device_get(intent_context["intent_gate"]), dtype=np.float32)
        offense_ids = set(int(pid) for pid in np.asarray(static.offense_ids).tolist())
        defense_ids = set(int(pid) for pid in np.asarray(static.defense_ids).tolist())
        labels: list[str] = []
        for pid in range(int(self.spec.token_player_count)):
            if pid in offense_ids:
                labels.append(f"O{pid}")
            elif pid in defense_ids:
                labels.append(f"D{pid}")
            else:
                labels.append(f"P{pid}")

        cls_labels: list[str] = []
        cls_count = int(self.spec.attention_num_cls_tokens)
        if cls_count >= 1:
            cls_labels.append("CLS_OFF")
        if cls_count >= 2:
            cls_labels.append("CLS_DEF")
        for idx in range(2, cls_count):
            cls_labels.append(f"CLS_{idx + 1}")
        labels.extend(cls_labels)

        token_count = int(weights.shape[-1])
        if len(labels) != token_count:
            labels = [f"T{idx}" for idx in range(token_count)]
            cls_labels = []

        return {
            "weights_avg": weights.mean(axis=0).tolist(),
            "weights_heads": weights.tolist(),
            "labels": labels,
            "heads": int(weights.shape[0]),
            "runtime_intent_index": int(intent_index[0]) if intent_index.size else 0,
            "runtime_intent_active": bool(intent_gate[0] > 0.5) if intent_gate.size else False,
            "runtime_intent_visible": bool(intent_gate[0] > 0.5) if intent_gate.size else False,
            "runtime_intent_gate": bool(intent_gate[0] > 0.5) if intent_gate.size else False,
            "observer_role": "offense" if bool(observer_is_offense) else "defense",
            "cls_labels": cls_labels,
        }


def load_inference_model(
    path: str | Path,
    *,
    environment_overrides: Mapping[str, Any] | None = None,
) -> JAXInferenceModel:
    require_checkpoint_path(path)
    return JAXInferenceModel(path, environment_overrides=environment_overrides)
