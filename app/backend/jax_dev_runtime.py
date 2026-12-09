from __future__ import annotations

import copy
from dataclasses import dataclass, fields
import threading
from typing import Any
import uuid

import numpy as np

from basketworld.domain import ActionType, Team
from basketworld_jax.shot_defense import SHOT_DEFENSE_DEFAULTS, shot_defense_values, validate_trained_shot_defense
from basketworld.utils.play_names import lookup_play_name
from basketworld.utils.start_templates import resolve_start_template
from basketworld_jax.config import (
    JaxEnvironmentConfig,
    JaxStaticEnvironment,
    build_static_environment,
    normalize_runtime_environment_config,
)
from basketworld_jax.env.minimal import (
    ACTION_COUNT,
    MULTI_POSSESSION_SCHEMA_VERSION,
    PASS_ACTION_START,
    REBOUND_CONTEST_MODE_LOCAL,
    REBOUND_SKILL_SAMPLING_ONE_HIGH_PER_TEAM,
    SHOT_TYPE_DUNK,
    SHOT_TYPE_THREE,
    TEAM_A,
    TEAM_B,
    GAME_PHASE_AWAITING_INBOUND,
    GAME_PHASE_AWAITING_CHECK,
    GAME_PHASE_CHECK_SETUP,
    GAME_PHASE_LIVE,
    EPISODE_END_GAME_CLOCK,
    MADE_BASKET_RESTART_BASELINE_INBOUND,
    MADE_BASKET_RESTART_CHECK,
    MADE_BASKET_RESTART_DIRECT_HANDOFF,
    POSSESSION_END_CHECK_VIOLATION,
    POSSESSION_END_DEFENSIVE_REBOUND,
    POSSESSION_END_DEFENSIVE_VIOLATION,
    POSSESSION_END_INBOUND_VIOLATION,
    POSSESSION_END_MADE_BASKET,
    POSSESSION_END_TURNOVER,
    TURNOVER_REASON_DEFENDER_PRESSURE,
    TURNOVER_REASON_CLEARANCE_VIOLATION,
    TURNOVER_REASON_CHECK_TIMEOUT,
    TURNOVER_REASON_INBOUND_INVALID_PASS,
    TURNOVER_REASON_INBOUND_TIMEOUT,
    TURNOVER_REASON_INTERCEPTED,
    TURNOVER_REASON_MOVE_OUT_OF_BOUNDS,
    TURNOVER_REASON_OFFENSIVE_THREE_SECONDS,
    TURNOVER_REASON_PASS_OUT_OF_BOUNDS,
    TURNOVER_REASON_SHOT_CLOCK,
    build_action_masks_batch,
    build_kernel_static_from_config,
    build_pass_steal_probabilities_batch,
    build_policy_intent_context_batch_with_role_flag,
    build_policy_observation_batch_with_role_flag,
    build_shot_profile_batch,
    build_token_observation_components_batch,
    reset_batch_minimal,
    stack_state_snapshots,
    step_batch_minimal,
    token_observation_labels,
)
from basketworld_jax.eval.skills import ACTIVE_PLAYER_SKILL_REGISTRY
from app.backend.situations import situation_status, guard_situation_step
from app.backend.inference_adapters import (
    get_policy_backend_kind,
    get_policy_capabilities,
    get_policy_metadata,
    unwrap_inference_model,
)

_JAX_STATIC_ONLY_ENV_KEYS = {
    *SHOT_DEFENSE_DEFAULTS,
    "enable_rebounds",
    "rebound_table_model_dir",
    "rebound_target_temperature",
    "rebound_target_uniform_mix",
    "rebound_winner_distance_weight",
    "rebound_basket_position_weight",
    "rebound_winner_temperature",
    "rebound_skill_std",
    "rebound_skill_sampling_mode",
    "rebound_skill_high",
    "rebound_skill_low",
    "rebound_skill_weight",
    "rebound_contest_mode",
    "rebound_contest_radius",
    "rebound_obs_top_n_targets",
    "offensive_rebound_shot_clock_reset",
    "rebound_terminal_reward_mode",
    "enable_rebound_reward_redistribution",
    "offensive_rebound_reward_advance",
    "rebound_reward_once_per_possession",
    # Multi-possession state is kernel-only.  The legacy display env does not
    # expose these constructor arguments, but the compiled kernel reads attrs.
    "enable_multi_possession",
    "multi_possession_limit",
    "multi_possession_limit_start",
    "multi_possession_limit_end",
    "multi_possession_limit_ramp_updates",
    "multi_possession_overtime_round_cap",
    "multi_possession_reward_mode",
    "score_potential_scale",
    "game_winner_reward",
    "multi_possession_aux_rewards_enabled",
    "multi_possession_use_inbounds",
    "made_basket_restart_mode",
    "multi_possession_schema_version",
    "shot_contest_skill_mean",
    "shot_contest_skill_std",
    "shot_contest_skill_effect_weight",
    "inbound_deadline_steps",
    "check_deadline_steps",
    "check_setup_steps",
    "check_clearance",
    "require_all_offense_clear",
    "prefer_higher_percentage_shot",
    "random_check_location",
    "episode_end_mode",
    "game_clock_seconds",
    "overtime_seconds",
    "game_clock_max_total_steps",
}


_JAX_STATIC_ONLY_ENV_DEFAULTS = {
    **SHOT_DEFENSE_DEFAULTS,
    "enable_rebounds": False,
    "rebound_table_model_dir": "",
    "rebound_target_temperature": 1.0,
    "rebound_target_uniform_mix": 0.0,
    "rebound_winner_distance_weight": 1.0,
    "rebound_basket_position_weight": 0.0,
    "rebound_winner_temperature": 1.0,
    "rebound_skill_std": 0.0,
    "rebound_skill_sampling_mode": "gaussian",
    "rebound_skill_high": 1.0,
    "rebound_skill_low": -0.25,
    "rebound_skill_weight": 0.0,
    "rebound_contest_mode": "global_contest",
    "rebound_contest_radius": 1,
    "rebound_obs_top_n_targets": 0,
    "offensive_rebound_shot_clock_reset": 14,
    "rebound_terminal_reward_mode": "actual_points",
    "enable_rebound_reward_redistribution": False,
    "offensive_rebound_reward_advance": 0.4,
    "rebound_reward_once_per_possession": True,
    "enable_multi_possession": False,
    "multi_possession_limit": 25,
    "multi_possession_limit_start": None,
    "multi_possession_limit_end": None,
    "multi_possession_limit_ramp_updates": 0,
    "multi_possession_overtime_round_cap": 0,
    "multi_possession_reward_mode": "win_loss",
    "score_potential_scale": 1.0,
    "game_winner_reward": 0.0,
    "multi_possession_aux_rewards_enabled": False,
    "multi_possession_use_inbounds": True,
    "made_basket_restart_mode": "baseline_inbound",
    "multi_possession_schema_version": MULTI_POSSESSION_SCHEMA_VERSION,
    "shot_contest_skill_mean": 0.0,
    "shot_contest_skill_std": 0.0,
    "shot_contest_skill_effect_weight": 0.0,
    "inbound_deadline_steps": 5,
    "check_deadline_steps": 5,
    "check_setup_steps": 0,
    "check_clearance": 0,
    "random_check_location": False,
    "require_all_offense_clear": False,
    "prefer_higher_percentage_shot": False,
    "episode_end_mode": "possessions",
    "game_clock_seconds": 300,
    "overtime_seconds": 120,
    "game_clock_max_total_steps": 10_000,
}

_JAX_STATIC_ONLY_ENV_CASTS = {
    **{key: "bool" if isinstance(value, bool) else "float" for key, value in SHOT_DEFENSE_DEFAULTS.items()},
    "enable_rebounds": "bool",
    "rebound_table_model_dir": "str",
    "rebound_target_temperature": "float",
    "rebound_target_uniform_mix": "float",
    "rebound_winner_distance_weight": "float",
    "rebound_basket_position_weight": "float",
    "rebound_winner_temperature": "float",
    "rebound_skill_std": "float",
    "rebound_skill_sampling_mode": "str",
    "rebound_skill_high": "float",
    "rebound_skill_low": "float",
    "rebound_skill_weight": "float",
    "rebound_contest_mode": "str",
    "rebound_contest_radius": "int",
    "rebound_obs_top_n_targets": "int",
    "offensive_rebound_shot_clock_reset": "int",
    "rebound_terminal_reward_mode": "str",
    "enable_rebound_reward_redistribution": "bool",
    "offensive_rebound_reward_advance": "float",
    "rebound_reward_once_per_possession": "bool",
    "enable_multi_possession": "bool",
    "multi_possession_limit": "int",
    "multi_possession_limit_start": "int",
    "multi_possession_limit_end": "int",
    "multi_possession_limit_ramp_updates": "int",
    "multi_possession_overtime_round_cap": "int",
    "multi_possession_reward_mode": "str",
    "score_potential_scale": "float",
    "game_winner_reward": "float",
    "multi_possession_aux_rewards_enabled": "bool",
    "multi_possession_use_inbounds": "bool",
    "made_basket_restart_mode": "str",
    "multi_possession_schema_version": "int",
    "shot_contest_skill_mean": "float",
    "shot_contest_skill_std": "float",
    "shot_contest_skill_effect_weight": "float",
    "inbound_deadline_steps": "int",
    "check_deadline_steps": "int",
    "check_setup_steps": "int",
    "check_clearance": "int",
    "random_check_location": "bool",
    "require_all_offense_clear": "bool",
    "prefer_higher_percentage_shot": "bool",
    "episode_end_mode": "str",
    "game_clock_seconds": "int",
    "overtime_seconds": "int",
    "game_clock_max_total_steps": "int",
}


def _canonical_rebound_contest_mode(value: Any) -> str:
    raw = str(value or "global_contest").strip().lower().replace("-", "_")
    if raw in {"local", "local_contest"}:
        return "local_contest"
    return "global_contest"


def _made_basket_restart_mode_from_static(static: Any) -> str:
    mode_id = _int_from_static_field(
        static,
        "made_basket_restart_mode",
        MADE_BASKET_RESTART_BASELINE_INBOUND,
    )
    if mode_id == MADE_BASKET_RESTART_CHECK:
        return "check"
    if mode_id == MADE_BASKET_RESTART_DIRECT_HANDOFF:
        return "direct_handoff"
    return "baseline_inbound"


def _rebound_contest_mode_from_static(static: Any) -> str:
    try:
        mode_id = int(np.asarray(static.rebound_contest_mode).reshape(-1)[0])
    except Exception:
        return "global_contest"
    return "local_contest" if mode_id == int(REBOUND_CONTEST_MODE_LOCAL) else "global_contest"


def _rebound_skill_sampling_mode_from_static(static: Any) -> str:
    try:
        mode_id = int(np.asarray(static.rebound_skill_sampling_mode).reshape(-1)[0])
    except Exception:
        return "gaussian"
    return "one_high_per_team" if mode_id == int(REBOUND_SKILL_SAMPLING_ONE_HIGH_PER_TEAM) else "gaussian"


def _float_from_static_field(static: Any, field_name: str, fallback: float) -> float:
    try:
        return float(np.asarray(getattr(static, field_name)).reshape(-1)[0])
    except Exception:
        return float(fallback)


def _int_from_static_field(static: Any, field_name: str, fallback: int) -> int:
    try:
        return int(np.asarray(getattr(static, field_name)).reshape(-1)[0])
    except Exception:
        return int(fallback)


def _infer_attention_observation_dims(
    current_dim: int,
    *,
    expected_dim: int,
    token_count: int,
    token_dim: int,
    global_dim: int,
) -> tuple[int, int] | None:
    if token_count <= 0:
        return None
    max_token_dim = max(1, (int(current_dim) - 1) // int(token_count))
    candidates: list[tuple[tuple[int, int, int], int, int]] = []
    for current_token_dim in range(1, max_token_dim + 1):
        current_global_dim = int(current_dim) - 1 - (int(token_count) * int(current_token_dim))
        if current_global_dim < 0:
            continue
        if current_dim >= expected_dim:
            if current_token_dim < token_dim or current_global_dim < global_dim:
                continue
            # Prefer interpreting extras as a small number of added globals, then
            # added per-token fields. This handles 10*18+8+1 -> 10*17+7+1.
            score = (current_global_dim - global_dim, current_token_dim - token_dim, -current_token_dim)
        else:
            if current_token_dim > token_dim or current_global_dim > global_dim:
                continue
            # When padding for older checkpoints, preserve as much current
            # structure as possible.
            score = (token_dim - current_token_dim, global_dim - current_global_dim, -current_token_dim)
        candidates.append((score, current_token_dim, current_global_dim))
    if not candidates:
        return None
    _score, current_token_dim, current_global_dim = min(candidates, key=lambda item: item[0])
    return int(current_token_dim), int(current_global_dim)


def _adapt_attention_observation_to_spec(flat_obs, spec, jnp):
    expected_dim = int(spec.flat_obs_dim)
    current_dim = int(flat_obs.shape[-1])
    token_count = int(spec.token_player_count)
    token_dim = int(spec.token_dim)
    global_dim = int(spec.global_dim)
    dims = _infer_attention_observation_dims(
        current_dim,
        expected_dim=expected_dim,
        token_count=token_count,
        token_dim=token_dim,
        global_dim=global_dim,
    )
    if dims is None:
        raise ValueError(f"Cannot adapt attention observation dim {current_dim} to checkpoint dim {expected_dim}.")
    current_token_dim, current_global_dim = dims
    if current_token_dim <= 0 or current_global_dim < 0:
        raise ValueError(f"Cannot adapt attention observation dim {current_dim} to checkpoint dim {expected_dim}.")

    players = flat_obs[:, : token_count * current_token_dim].reshape(
        flat_obs.shape[0], token_count, current_token_dim
    )
    if current_token_dim >= token_dim:
        players = players[:, :, :token_dim]
    else:
        pad = jnp.zeros((flat_obs.shape[0], token_count, token_dim - current_token_dim), dtype=flat_obs.dtype)
        players = jnp.concatenate([players, pad], axis=-1)

    global_start = token_count * current_token_dim
    globals_vec = flat_obs[:, global_start : global_start + current_global_dim]
    if current_global_dim >= global_dim:
        globals_vec = globals_vec[:, :global_dim]
    else:
        pad = jnp.zeros((flat_obs.shape[0], global_dim - current_global_dim), dtype=flat_obs.dtype)
        globals_vec = jnp.concatenate([globals_vec, pad], axis=-1)

    role_start = global_start + current_global_dim
    role_flag = flat_obs[:, role_start : role_start + 1]
    if role_flag.shape[-1] < 1:
        role_flag = jnp.zeros((flat_obs.shape[0], 1), dtype=flat_obs.dtype)

    return jnp.concatenate(
        [players.reshape(flat_obs.shape[0], token_count * token_dim), globals_vec, role_flag],
        axis=1,
    ).astype(jnp.float32)


def _adapt_policy_observation_to_spec(flat_obs, static, spec, jnp):
    if not hasattr(spec, "flat_obs_dim"):
        return flat_obs
    expected_dim = int(spec.flat_obs_dim)
    current_dim = int(flat_obs.shape[-1])
    if current_dim == expected_dim:
        return flat_obs
    if str(spec.model_type) == "attention":
        return _adapt_attention_observation_to_spec(flat_obs, spec, jnp)
    if current_dim < expected_dim:
        raise ValueError(f"Policy observation dim {current_dim} is smaller than checkpoint dim {expected_dim}.")
    n_players = int(static.role_encoding.shape[0])
    offense_count = int(static.offense_ids.shape[0])
    schema_version = int(getattr(spec, "observation_schema_version", 1))
    added_player_features = {2: 5, 3: 1}.get(schema_version)
    if (
        bool(getattr(spec, "multi_possession_features", False))
        and added_player_features is not None
        and current_dim - expected_dim == (added_player_features * n_players)
    ):
        # Additive episode-skill schemas place their new MLP feature block
        # immediately before the role flag and offense shooting-skill deltas.
        tail_dim = 1 + (3 * offense_count)
        remove_width = added_player_features * n_players
        remove_start = current_dim - tail_dim - remove_width
        return jnp.concatenate(
            [flat_obs[:, :remove_start], flat_obs[:, remove_start + remove_width :]],
            axis=1,
        ).astype(jnp.float32)
    tail_dim = 4 + 1 + (3 * offense_count)
    extra_dim = current_dim - expected_dim
    if (
        n_players > 0
        and extra_dim > 0
        and extra_dim % n_players == 0
        and extra_dim <= (2 * n_players)
        and current_dim > (extra_dim + tail_dim)
    ):
        remove_start = current_dim - tail_dim - extra_dim
        return jnp.concatenate([flat_obs[:, :remove_start], flat_obs[:, remove_start + extra_dim :]], axis=1).astype(jnp.float32)
    return flat_obs[:, :expected_dim].astype(jnp.float32)


_SELECTOR_METADATA_PRIORITY_KEYS = {
    "intent_selector_enabled",
    "intent_selector_mode",
    "intent_selector_multiselect_enabled",
    "intent_selector_min_play_steps",
    "intent_selector_hidden_dim",
    "intent_selector_value_coef",
}


def _as_int(value) -> int:
    return int(np.asarray(value).reshape(-1)[0])


def _as_float(value) -> float:
    return float(np.asarray(value).reshape(-1)[0])


def _as_bool(value) -> bool:
    return bool(_as_int(value))


def _field0(state, name: str):
    return np.asarray(getattr(state, name))[0]


def _param_lookup(params: dict[str, Any] | None, key: str, default: Any = None) -> Any:
    if not isinstance(params, dict):
        return default
    if key in params:
        return params[key]
    prefixed = f"jax/{key}"
    if prefixed in params:
        return params[prefixed]
    return default


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "t", "on"}
    return bool(value)


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)



def _coerce_runtime_static_value(key: str, value: Any) -> Any:
    kind = _JAX_STATIC_ONLY_ENV_CASTS.get(key)
    if kind == "bool":
        return _coerce_bool(value)
    if kind == "float":
        return _coerce_float(value)
    if kind == "int":
        return _coerce_int(value)
    if kind == "str":
        return str(value)
    return value


def _jax_static_env_params_from_policy(policy_obj: Any) -> dict[str, Any]:
    """Extract JAX kernel-only env attrs from checkpoint metadata.

    These fields are intentionally not passed to the legacy Python env
    constructor, but the JAX kernel reads them from display-env attributes.
    """
    metadata = get_policy_metadata(policy_obj) or {}
    sources = (
        metadata.get("frozen_config"),
        metadata.get("env_config"),
        metadata.get("trainer_config"),
        metadata.get("effective_env_config"),
    )
    out: dict[str, Any] = {}
    if any(isinstance(source, dict) for source in sources[:2]):
        out.update(_JAX_STATIC_ONLY_ENV_DEFAULTS)
    explicit_restart_mode = False
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in _JAX_STATIC_ONLY_ENV_KEYS:
            if key in source and source[key] not in (None, ""):
                out[key] = _coerce_runtime_static_value(key, source[key])
                if key == "made_basket_restart_mode":
                    explicit_restart_mode = True
    if not explicit_restart_mode and out:
        out["made_basket_restart_mode"] = (
            "baseline_inbound"
            if bool(out.get("multi_possession_use_inbounds", True))
            else "direct_handoff"
        )
    return out

def _coerce_play_name_map(metadata: dict[str, Any] | None, num_intents: int) -> dict[str, str]:
    if not isinstance(metadata, dict):
        return {}
    raw = metadata.get("play_name_map")
    if isinstance(raw, dict):
        out = {}
        for key, value in raw.items():
            try:
                idx = int(key)
            except Exception:
                continue
            if 0 <= idx < int(num_intents):
                label = str(value or "").strip()
                if label:
                    out[str(idx)] = label
        if out:
            return out
    play_meta = metadata.get("play_name_metadata")
    if isinstance(play_meta, dict):
        out = {}
        for item in play_meta.get("play_names", []) or []:
            if not isinstance(item, dict):
                continue
            try:
                idx = int(item.get("intent_index"))
            except Exception:
                continue
            if 0 <= idx < int(num_intents):
                label = str(item.get("play_name") or "").strip()
                if label:
                    out[str(idx)] = label
        return out
    return {}


@dataclass
class _TeamPolicyOutput:
    actions: np.ndarray
    probs_by_player: dict[int, list[float]]
    values: float
    attention_weights: np.ndarray | None
    raw_probs_by_player: dict[int, list[float]] | None = None
    selector_logits: np.ndarray | None = None
    selector_values: np.ndarray | None = None


class JaxDevRuntime:
    """Interactive backend runtime backed only by JAX state and shared geometry."""

    def __init__(
        self,
        *,
        required_params: dict[str, Any],
        env_params: dict[str, Any],
        unified_policy: Any,
        opponent_policy: Any | None,
        user_team: Team,
        role_flag_offense: float = 1.0,
        role_flag_defense: float = -1.0,
        rng_seed: int | None = None,
    ) -> None:
        self.unified_policy = unified_policy
        self.opponent_policy = opponent_policy
        self.user_team = user_team
        self.role_flag_offense = float(role_flag_offense)
        self.role_flag_defense = float(role_flag_defense)
        self.required_params = copy.deepcopy(required_params)
        self.league_roster_updates = None
        self.league_roster_identity = {}
        self.env_params = copy.deepcopy(env_params)
        self.environment_config = self._build_environment_config()
        self.environment = self._build_environment_view()

        raw_model = unwrap_inference_model(unified_policy)
        if raw_model is None:
            import jax
            import jax.numpy as jnp

            self.raw_model = None
            self.jax = jax
            self.jnp = jnp
        elif not hasattr(raw_model, "jax"):
            raise TypeError("JAX dev runtime requires a loaded JAX inference model.")
        else:
            self.raw_model = raw_model
            self.jax = raw_model.jax
            self.jnp = raw_model.jnp
        if raw_model is not None:
            validate_trained_shot_defense(getattr(raw_model, "metadata", {}), self.environment_config)
        opponent_raw = unwrap_inference_model(opponent_policy)
        if opponent_raw is not None:
            validate_trained_shot_defense(getattr(opponent_raw, "metadata", {}), self.environment_config)
        self.static = build_kernel_static_from_config(self.environment_config, self.jnp)
        self._clearance_zone_cells_cache: tuple[tuple[int, int], ...] | None = None
        self._step_batch_runner = None
        self._fast_action_mask = None
        self._fast_shot_probability = None
        self._fast_ep_by_player = None
        self._fast_episode_metadata_cache: dict[str, Any] | None = None
        self._fast_kernel_lock = threading.RLock()
        self._fast_kernel_generation = 0
        self._fast_kernel_ready = False
        self._fast_kernel_warming = False
        self._fast_kernel_error: str | None = None
        # State transitions and episode resets share one boundary. In
        # particular, a completed old step must either finish before a new
        # recording is opened (and then be discarded with the old recording),
        # or be rejected after it.
        self._episode_lock = threading.RLock()
        self._replay_session_id: str | None = None
        self._canonicalize_multi_possession_ownership()
        self.state = None
        self.last_step_output = None
        self.last_action_results = self._empty_action_results()
        self.episode_rebounds: list[dict[str, Any]] = []
        self.episode_check_stats = self._empty_episode_check_stats()
        self._reset_box_score()
        if rng_seed is None:
            rng_seed = int(np.random.default_rng().integers(0, 2**31 - 1))
        self._rng_seed = int(rng_seed)
        self._rng_key = self.jax.random.PRNGKey(self._rng_seed)
        self._last_policy_probs: dict[int, list[float]] | None = None
        self._last_raw_policy_probs: dict[int, list[float]] | None = None
        self._last_attention_payload: dict[str, Any] | None = None
        self._last_attention_payloads: dict[str, dict[str, Any] | None] = {
            "offense": None,
            "defense": None,
        }
        self._last_completed_pass_boundary = False
        self._last_offensive_rebound_boundary = False
        self._last_selector_transition: dict[str, Any] | None = None

    def _build_environment_config(self) -> JaxEnvironmentConfig:
        config = JaxEnvironmentConfig.from_dev_game_params(
            self.required_params,
            self.env_params,
        )
        return normalize_runtime_environment_config(config)

    def _build_environment_view(self) -> JaxStaticEnvironment:
        """Create the mutable backend view from JAX-owned config and geometry."""
        environment = build_static_environment(self.environment_config)
        config_fields = {field.name for field in fields(JaxEnvironmentConfig)}
        # Preserve optional metadata that is intentionally outside kernel state.
        # The active UI reads this object but never steps or resets it.
        for key, value in {**self.required_params, **self.env_params}.items():
            if key.startswith("_") or key in config_fields:
                continue
            try:
                setattr(environment, key, copy.deepcopy(value))
            except (AttributeError, TypeError):
                pass
        environment.render_mode = "jax_state"
        environment.shot_probs = {}
        return environment

    def _invalidate_compiled_kernels(self) -> None:
        """Discard interactive JIT kernels after a static/config runtime change."""
        with self._fast_kernel_lock:
            self._step_batch_runner = None
            self._fast_action_mask = None
            self._fast_shot_probability = None
            self._fast_ep_by_player = None
            self._fast_kernel_generation += 1
            self._fast_kernel_ready = False
            self._fast_kernel_warming = False
            self._fast_kernel_error = None

    def _compiled_step_batch_minimal(self):
        """Return the cached batch-one transition kernel used by Fast Mode.

        Training executes this transition inside a compiled rollout scan.  The
        normal interactive UI deliberately remains eager: editing positions or
        environment configuration should not make its next manual step pay the
        substantial compilation cost of the complete environment kernel.
        """
        if self._step_batch_runner is None:
            static = self.static
            jax = self.jax
            jnp = self.jnp

            def _runner(
                state,
                actions,
                rng_keys,
                multi_possession_limit,
                made_basket_restart_mode,
                check_deadline_steps,
                check_setup_steps,
            ):
                # These game settings change transition values, not shapes.
                # Keep them dynamic so in-game configuration reuses the
                # prepared Fast Mode executable.
                runtime_static = static._replace(
                    multi_possession_limit=multi_possession_limit,
                    made_basket_restart_mode=made_basket_restart_mode,
                    check_deadline_steps=check_deadline_steps,
                    check_setup_steps=check_setup_steps,
                )
                output = step_batch_minimal(runtime_static, state, actions, rng_keys, jax, jnp)
                # Fast Mode needs the next action mask only for a compact
                # board payload.  Produce it in the compiled transition rather
                # than launching another eager JAX program after every frame.
                shot_profile = build_shot_profile_batch(
                    runtime_static,
                    output.state,
                    jnp,
                )
                return (
                    output,
                    build_action_masks_batch(runtime_static, output.state, jnp),
                    shot_profile["probability"],
                    shot_profile["expected_points"],
                )

            self._step_batch_runner = jax.jit(_runner)
        return self._step_batch_runner

    def fast_kernel_status(self) -> dict[str, Any]:
        """Return readiness for the background Fast Mode kernel preparation."""
        with self._fast_kernel_lock:
            return {
                "ready": bool(self._fast_kernel_ready),
                "warming": bool(self._fast_kernel_warming),
                "error": self._fast_kernel_error,
            }

    def prepare_fast_mode(self) -> dict[str, Any]:
        """Compile the Fast Mode transition asynchronously, without stalling UI play."""
        if self.state is None:
            return self.fast_kernel_status()
        with self._fast_kernel_lock:
            if self._fast_kernel_ready or self._fast_kernel_warming:
                return {
                    "ready": bool(self._fast_kernel_ready),
                    "warming": bool(self._fast_kernel_warming),
                    "error": self._fast_kernel_error,
                }
            generation = self._fast_kernel_generation
            runner = self._compiled_step_batch_minimal()
            state = self.state
            actions = self.jnp.zeros((1, self.n_players), dtype=self.jnp.int32)
            keys = self.jnp.asarray([self.jax.random.PRNGKey(0)])
            self._fast_kernel_warming = True
            self._fast_kernel_error = None

        def _warm() -> None:
            try:
                _, next_mask, next_probability, next_ep = runner(
                    state,
                    actions,
                    keys,
                    self.static.multi_possession_limit,
                    self.static.made_basket_restart_mode,
                    self.static.check_deadline_steps,
                    self.static.check_setup_steps,
                )
                self.jax.block_until_ready(next_mask)
                self.jax.block_until_ready(next_probability)
                self.jax.block_until_ready(next_ep)
            except Exception as exc:
                with self._fast_kernel_lock:
                    if generation == self._fast_kernel_generation:
                        self._fast_kernel_warming = False
                        self._fast_kernel_error = str(exc)
                return
            with self._fast_kernel_lock:
                if generation == self._fast_kernel_generation:
                    self._fast_kernel_warming = False
                    self._fast_kernel_ready = True

        threading.Thread(
            target=_warm,
            name="basketworld-fast-mode-warmup",
            daemon=True,
        ).start()
        return self.fast_kernel_status()

    @property
    def n_players(self) -> int:
        return int(np.asarray(self.static.role_encoding).shape[0])

    @property
    def offense_ids(self) -> list[int]:
        return [int(v) for v in np.asarray(self.static.offense_ids).reshape(-1).tolist()]

    @property
    def defense_ids(self) -> list[int]:
        return [int(v) for v in np.asarray(self.static.defense_ids).reshape(-1).tolist()]

    @property
    def multi_possession_enabled(self) -> bool:
        return _as_bool(self.static.enable_multi_possession)

    def set_multi_possession_limit(self, limit: int) -> None:
        """Change the dev-game cap without discarding Fast Mode's JIT cache."""
        if not self.multi_possession_enabled:
            raise ValueError("The possession limit is available only for multi-possession games.")
        normalized = int(limit)
        if normalized < 1:
            raise ValueError("The possession limit must be at least one.")
        with self._fast_kernel_lock:
            current = _int_from_static_field(self.static, "multi_possession_limit", 1)
            if normalized == current:
                return
            # `multi_possession_limit` is supplied separately to the compiled
            # Fast Mode runner. Updating this copy keeps eager inspection and
            # UI state correct, without invalidating its compiled closure.
            self.static = self.static._replace(
                multi_possession_limit=self.jnp.asarray(
                    normalized,
                    dtype=self.static.multi_possession_limit.dtype,
                ),
            )
            self.env_params["multi_possession_limit"] = normalized
            self.environment_config = self._build_environment_config()
            self.environment.config = self.environment_config
            self.environment.multi_possession_limit = normalized
            self._fast_action_mask = None

    def set_made_basket_restart(
        self,
        mode: str,
        check_deadline_steps: int,
        check_setup_steps: int = 0,
    ) -> None:
        """Update made-basket restart rules without rebuilding policy state."""
        if not self.multi_possession_enabled:
            raise ValueError("Restart rules are available only for multi-possession games.")
        normalized_mode = str(mode or "baseline_inbound").strip().lower().replace("-", "_")
        mode_ids = {
            "baseline_inbound": MADE_BASKET_RESTART_BASELINE_INBOUND,
            "check": MADE_BASKET_RESTART_CHECK,
            "direct_handoff": MADE_BASKET_RESTART_DIRECT_HANDOFF,
        }
        if normalized_mode not in mode_ids:
            raise ValueError(
                "Restart mode must be baseline_inbound, check, or direct_handoff."
            )
        normalized_deadline = int(check_deadline_steps)
        if normalized_deadline < 1:
            raise ValueError("The check deadline must be at least one step.")
        normalized_setup = int(check_setup_steps)
        if normalized_setup < 0:
            raise ValueError("The check setup duration cannot be negative.")
        with self._fast_kernel_lock:
            self.static = self.static._replace(
                made_basket_restart_mode=self.jnp.asarray(
                    mode_ids[normalized_mode],
                    dtype=self.static.made_basket_restart_mode.dtype,
                ),
                check_deadline_steps=self.jnp.asarray(
                    normalized_deadline,
                    dtype=self.static.check_deadline_steps.dtype,
                ),
                check_setup_steps=self.jnp.asarray(
                    normalized_setup,
                    dtype=self.static.check_setup_steps.dtype,
                ),
            )
            self.env_params["made_basket_restart_mode"] = normalized_mode
            self.env_params["check_deadline_steps"] = normalized_deadline
            self.env_params["check_setup_steps"] = normalized_setup
            self.environment_config = self._build_environment_config()
            self.environment.config = self.environment_config
            self.environment.made_basket_restart_mode = normalized_mode
            self.environment.check_deadline_steps = normalized_deadline
            self.environment.check_setup_steps = normalized_setup
            self._fast_action_mask = None

    def _team_ids(self, team_is_a: bool) -> list[int]:
        """Return the stable roster for Team A or Team B.

        `KernelStatic.offense_ids` and `defense_ids` retain their historical
        names, but in a multi-possession game they are stable Team A and Team B
        rosters.  The active offense lives in `KernelState.offense_team`.
        """
        return self.offense_ids if bool(team_is_a) else self.defense_ids

    def _team_is_current_offense(self, team_is_a: bool) -> bool:
        if not self.multi_possession_enabled:
            return bool(team_is_a)
        return bool(_as_int(_field0(self.state, "offense_team")) == TEAM_A) == bool(team_is_a)

    def _active_team_ids(self, *, offense: bool) -> list[int]:
        team_a_is_offense = self._team_is_current_offense(True)
        return self._team_ids(team_a_is_offense if offense else not team_a_is_offense)

    def _role_flag_for_team(self, team_is_a: bool) -> float:
        return (
            self.role_flag_offense
            if self._team_is_current_offense(team_is_a)
            else self.role_flag_defense
        )

    def _team_is_user(self, team_is_a: bool) -> bool:
        return bool(team_is_a) == self.user_team_is_a

    @property
    def user_team_is_a(self) -> bool:
        """Whether the permanent user roster is Team A (the blue team)."""
        # Multi-possession setup intentionally has no side selector: blue is
        # always the user/player team, even while it is defending.
        return bool(self.multi_possession_enabled or self.user_team == Team.OFFENSE)

    def _canonicalize_multi_possession_ownership(self) -> None:
        """Enforce the permanent blue/user, red/AI team assignment."""
        # The opening jump ball only chooses the role of the first possession;
        # it must never reassign visual or policy ownership.  This is done in
        # the runtime, not only the setup form, because a policy swap can also
        # refresh the kernel's static environment configuration.
        if self.multi_possession_enabled or bool(
            getattr(self.raw_model.spec, "multi_possession_features", False)
        ):
            self.user_team = Team.OFFENSE
            self.environment.training_team = Team.OFFENSE

    def _next_key(self):
        self._rng_key, key = self.jax.random.split(self._rng_key)
        return key

    def _clear_attention_payload_cache(self) -> None:
        self._last_attention_payload = None
        self._last_attention_payloads = {"offense": None, "defense": None}

    def _clone_jax_tree(self, value):
        if value is None:
            return None

        def _clone_leaf(leaf):
            if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
                return self.jnp.asarray(np.array(self.jax.device_get(leaf)))
            return copy.deepcopy(leaf)

        return self.jax.tree_util.tree_map(_clone_leaf, value)

    def capture_snapshot(self, *, lightweight=False) -> dict[str, Any]:
        """Capture the canonical JAX runtime branch for counterfactual restore/replay."""
        opponent_raw = unwrap_inference_model(self.opponent_policy)
        # JAX arrays are immutable: recording can retain them without device
        # round-trips. Diagnostic caches are regenerated when inspecting a frame.
        clone = (lambda value: value) if lightweight else self._clone_jax_tree
        return {
            "state": clone(self.state),
            "rng_seed": int(self._rng_seed),
            "rng_key": clone(self._rng_key),
            "raw_model_sample_key": self._clone_jax_tree(
                getattr(self.raw_model, "_sample_key", None)
            ),
            "opponent_model_sample_key": (
                self._clone_jax_tree(getattr(opponent_raw, "_sample_key", None))
                if opponent_raw is not None and opponent_raw is not self.raw_model
                else None
            ),
            "environment_config": copy.deepcopy(self.environment_config),
            "env_params": copy.deepcopy(self.env_params),
            "last_step_output": clone(self.last_step_output),
            "last_action_results": copy.deepcopy(self.last_action_results),
            "episode_rebounds": copy.deepcopy(self.episode_rebounds),
            "episode_check_stats": copy.deepcopy(self.episode_check_stats),
            "box_score_steps": getattr(self, "_box_score_steps", 0),
            "box_score_players": copy.deepcopy(self._box_score_players),
            "box_score_unattributed_turnovers": copy.deepcopy(
                self._box_score_unattributed_turnovers
            ),
            "last_policy_probs": None if lightweight else copy.deepcopy(self._last_policy_probs),
            "last_raw_policy_probs": None if lightweight else copy.deepcopy(self._last_raw_policy_probs),
            "last_attention_payload": None if lightweight else copy.deepcopy(self._last_attention_payload),
            "last_attention_payloads": None if lightweight else copy.deepcopy(self._last_attention_payloads),
            "last_completed_pass_boundary": bool(self._last_completed_pass_boundary),
            "last_offensive_rebound_boundary": bool(
                self._last_offensive_rebound_boundary
            ),
            "last_selector_transition": copy.deepcopy(self._last_selector_transition),
        }

    def restore_snapshot(self, snapshot: dict[str, Any], *, game_state: Any | None = None) -> None:
        """Restore a snapshot produced by `capture_snapshot`."""
        if not isinstance(snapshot, dict) or snapshot.get("state") is None:
            raise ValueError("Invalid JAX runtime snapshot.")
        self.state = self._clone_jax_tree(snapshot["state"])
        self._rng_seed = int(snapshot.get("rng_seed", self._rng_seed))
        if snapshot.get("rng_key") is not None:
            self._rng_key = self._clone_jax_tree(snapshot["rng_key"])
        if snapshot.get("raw_model_sample_key") is not None and hasattr(self.raw_model, "_sample_key"):
            self.raw_model._sample_key = self._clone_jax_tree(snapshot["raw_model_sample_key"])
        opponent_raw = unwrap_inference_model(self.opponent_policy)
        if (
            opponent_raw is not None
            and opponent_raw is not self.raw_model
            and snapshot.get("opponent_model_sample_key") is not None
            and hasattr(opponent_raw, "_sample_key")
        ):
            opponent_raw._sample_key = self._clone_jax_tree(snapshot["opponent_model_sample_key"])
        if snapshot.get("environment_config") is not None:
            self.environment_config = copy.deepcopy(snapshot["environment_config"])
        if snapshot.get("env_params") is not None:
            self.env_params = copy.deepcopy(snapshot["env_params"])
        self.environment = self._build_environment_view()
        self.static = build_kernel_static_from_config(self.environment_config, self.jnp)
        self._clearance_zone_cells_cache = None
        self._fast_episode_metadata_cache = None
        self._invalidate_compiled_kernels()
        if hasattr(self, "_playbook_batch_runner_cache"):
            self._playbook_batch_runner_cache = None
        self.last_step_output = self._clone_jax_tree(snapshot.get("last_step_output"))
        self.last_action_results = copy.deepcopy(
            snapshot.get("last_action_results") or self._empty_action_results()
        )
        self.episode_rebounds = copy.deepcopy(snapshot.get("episode_rebounds") or [])
        self.episode_check_stats = copy.deepcopy(
            snapshot.get("episode_check_stats") or self._empty_episode_check_stats()
        )
        self._box_score_steps = int(snapshot.get("box_score_steps", 0))
        saved_box_score = snapshot.get("box_score_players") or {}
        self._box_score_players = {
            str(pid): {**self._empty_player_box_score(), **copy.deepcopy(saved_box_score.get(str(pid), {}))}
            for pid in range(self.n_players)
        }
        self._box_score_unattributed_turnovers = copy.deepcopy(
            snapshot.get("box_score_unattributed_turnovers")
            or {"team_a": 0, "team_b": 0}
        )
        self._last_policy_probs = copy.deepcopy(snapshot.get("last_policy_probs"))
        self._last_raw_policy_probs = copy.deepcopy(snapshot.get("last_raw_policy_probs"))
        self._last_attention_payload = copy.deepcopy(snapshot.get("last_attention_payload"))
        payloads = snapshot.get("last_attention_payloads")
        if isinstance(payloads, dict):
            self._last_attention_payloads = {
                "offense": copy.deepcopy(payloads.get("offense")),
                "defense": copy.deepcopy(payloads.get("defense")),
            }
        else:
            self._last_attention_payloads = {
                "offense": copy.deepcopy(self._last_attention_payload),
                "defense": None,
            }
        self._last_completed_pass_boundary = bool(
            snapshot.get("last_completed_pass_boundary", False)
        )
        self._last_offensive_rebound_boundary = bool(
            snapshot.get("last_offensive_rebound_boundary", False)
        )
        self._last_selector_transition = copy.deepcopy(snapshot.get("last_selector_transition"))
        self._sync_environment()
        if game_state is not None:
            game_state.env = self.environment
            game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
            game_state.prev_obs = None
            self._capture_turn_start(game_state)

    def set_current_rebound_skills(
        self,
        rebound_skills: list[float],
        *,
        rebound_skill_specialists: list[bool] | None = None,
        game_state: Any | None = None,
    ) -> dict[str, Any]:
        """Override current-state rebound skills without resetting or advancing RNG."""
        if self.state is None:
            raise RuntimeError("JAX runtime is not initialized.")
        values = np.asarray(rebound_skills, dtype=np.float32).reshape(-1)
        if values.size != int(self.n_players):
            raise ValueError(f"Expected {self.n_players} rebound skill values, got {values.size}.")

        current_skill = np.asarray(getattr(self.state, "rebound_skill"), dtype=np.float32)
        if current_skill.ndim != 2:
            raise RuntimeError("Unexpected rebound_skill state shape.")
        batch_size = int(current_skill.shape[0])
        skill_batch = np.broadcast_to(values[None, :], (batch_size, values.size)).astype(np.float32)

        if rebound_skill_specialists is None:
            if _rebound_skill_sampling_mode_from_static(self.static) == "one_high_per_team":
                specialist_values = (values > 0.0).astype(np.float32)
            else:
                specialist_values = np.zeros_like(values, dtype=np.float32)
        else:
            specialist_values = np.asarray(rebound_skill_specialists, dtype=np.float32).reshape(-1)
            if specialist_values.size != int(self.n_players):
                raise ValueError(
                    f"Expected {self.n_players} rebound skill specialist values, got {specialist_values.size}."
                )
            specialist_values = np.where(specialist_values > 0.0, 1.0, 0.0).astype(np.float32)
        specialist_batch = np.broadcast_to(
            specialist_values[None, :],
            (batch_size, specialist_values.size),
        ).astype(np.float32)

        self.state = self.state._replace(
            rebound_skill=self.jnp.asarray(skill_batch, dtype=self.jnp.float32),
            rebound_skill_specialist=self.jnp.asarray(specialist_batch, dtype=self.jnp.float32),
        )
        self._fast_episode_metadata_cache = None
        self._last_policy_probs = None
        self._clear_attention_payload_cache()
        self._sync_environment()
        if game_state is not None:
            game_state.env = self.environment
            game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
            game_state.prev_obs = None
        return {
            "rebound_skills": [float(v) for v in values.tolist()],
            "rebound_skill_specialists": [bool(v > 0.0) for v in specialist_values.tolist()],
        }

    def refresh_static_from_environment(self) -> None:
        """Refresh immutable JAX kernel config after live runtime-view edits."""
        current_view = self.environment
        for field in fields(JaxEnvironmentConfig):
            if hasattr(current_view, field.name):
                self.env_params[field.name] = copy.deepcopy(
                    getattr(current_view, field.name)
                )
        candidate = self._build_environment_config()
        if self.raw_model is not None:
            validate_trained_shot_defense(self.raw_model.metadata, candidate)
        self.environment_config = candidate
        self.environment = self._build_environment_view()
        self.static = build_kernel_static_from_config(self.environment_config, self.jnp)
        if self.state is not None:
            self._sync_environment()
        self._clearance_zone_cells_cache = None
        self._fast_episode_metadata_cache = None
        self._invalidate_compiled_kernels()
        self._canonicalize_multi_possession_ownership()
        self._last_policy_probs = None
        self._clear_attention_payload_cache()
        if hasattr(self, "_playbook_batch_runner_cache"):
            self._playbook_batch_runner_cache = None

    def replace_policies(
        self,
        *,
        unified_policy: Any,
        opponent_policy: Any | None,
        game_state: Any | None = None,
    ) -> None:
        """Replace live inference policies after a UI checkpoint swap."""
        raw_model = unwrap_inference_model(unified_policy)
        if raw_model is None or not hasattr(raw_model, "jax"):
            raise TypeError("JAX dev runtime requires a loaded JAX inference model.")

        checkpoint_static_params = _jax_static_env_params_from_policy(unified_policy)
        candidate = normalize_runtime_environment_config(JaxEnvironmentConfig.from_dev_game_params(
            self.required_params, {**self.env_params, **checkpoint_static_params}
        ))
        validate_trained_shot_defense(getattr(raw_model, "metadata", {}), candidate)
        opponent_raw = unwrap_inference_model(opponent_policy)
        if opponent_raw is not None:
            validate_trained_shot_defense(getattr(opponent_raw, "metadata", {}), candidate)
        self.unified_policy = unified_policy
        self.opponent_policy = opponent_policy
        self.raw_model = raw_model
        self.jax = raw_model.jax
        self.jnp = raw_model.jnp
        self._invalidate_compiled_kernels()

        checkpoint_static_params = _jax_static_env_params_from_policy(unified_policy)
        if checkpoint_static_params:
            self.env_params.update(checkpoint_static_params)
            for key, value in checkpoint_static_params.items():
                setattr(self.environment, key, copy.deepcopy(value))
            self.refresh_static_from_environment()

        self._last_policy_probs = None
        self._clear_attention_payload_cache()
        self._last_selector_transition = None
        if hasattr(self, "_playbook_batch_runner_cache"):
            self._playbook_batch_runner_cache = None

        if game_state is not None:
            game_state.env = self.environment
            if self.state is not None:
                game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
            game_state.prev_obs = None

    def sample_player_skill_profiles(self, *, seed: int | None = None) -> dict[str, dict[str, float]]:
        """Sample one complete roster without mutating the live game state."""
        key = self.jax.random.PRNGKey(int(seed)) if seed is not None else self._next_key()
        sampled_state = reset_batch_minimal(
            self.static,
            self.jnp.asarray([key]),
            self.jax,
            self.jnp,
        )
        skill_arrays = self.jax.device_get(
            {
                descriptor.key: getattr(sampled_state, descriptor.runtime_field)[0]
                for descriptor in ACTIVE_PLAYER_SKILL_REGISTRY.descriptors
            }
        )
        return {
            str(player_id): {
                skill_name: float(np.asarray(values)[player_id])
                for skill_name, values in skill_arrays.items()
            }
            for player_id in range(self.n_players)
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        template_id: str | None = None,
        template_mirrored: bool | None = None,
    ) -> dict[str, Any]:
        self._situation = None
        self._live_history = None
        key = self.jax.random.PRNGKey(int(seed or 0)) if seed is not None else self._next_key()
        self.state = reset_batch_minimal(self.static, self.jnp.asarray([key]), self.jax, self.jnp)
        if self.league_roster_updates is not None:
            self.state = self.state._replace(**{
                key: self.jnp.asarray(value) for key, value in self.league_roster_updates.items()
            })
        template_metadata = self._apply_forced_template(
            template_id=template_id,
            template_mirrored=template_mirrored,
            seed=seed,
        )
        self.last_step_output = None
        self.last_action_results = self._empty_action_results()
        self.episode_rebounds = []
        self.episode_check_stats = self._empty_episode_check_stats()
        self._reset_box_score()
        self._fast_episode_metadata_cache = None
        self._last_policy_probs = None
        self._clear_attention_payload_cache()
        self._last_completed_pass_boundary = False
        self._last_offensive_rebound_boundary = False
        self._last_selector_transition = None
        self._sync_environment()
        return {"start_template": template_metadata} if template_metadata else {}

    @staticmethod
    def _empty_player_box_score() -> dict[str, int]:
        from basketworld_jax.box_score import empty_box_score
        return empty_box_score()

    def _empty_box_score_players(self) -> dict[str, dict[str, int]]:
        return {
            str(player_id): self._empty_player_box_score()
            for player_id in range(self.n_players)
        }

    def _reset_box_score(self) -> None:
        self._box_score_steps = 0
        self._box_score_players = self._empty_box_score_players()
        self._box_score_unattributed_turnovers = {"team_a": 0, "team_b": 0}

    def _record_box_score_step(self, prev_state: Any, out: Any) -> None:
        from basketworld_jax.box_score import EVENT_FIELDS, record_event
        event = {key: np.asarray(getattr(out, key))[0].item()
                 for key in EVENT_FIELDS if getattr(out, key, None) is not None}
        turnovers = [self._box_score_unattributed_turnovers["team_a"],
                     self._box_score_unattributed_turnovers["team_b"]]
        record_event([self._box_score_players[str(pid)] for pid in range(self.n_players)],
                     turnovers, event, prior_offense_team=_as_int(_field0(prev_state, "offense_team")),
                     attribution_seed=int(getattr(self.environment_config, "seed", 0)) & 0xFFFFFFFF,
                     step=getattr(self, "_box_score_steps", 0))
        self._box_score_steps = getattr(self, "_box_score_steps", 0) + 1
        self._box_score_unattributed_turnovers = dict(zip(("team_a", "team_b"), turnovers))

    def _box_score_payload(self, *, team_a_score: float, team_b_score: float) -> dict[str, Any]:
        def team_payload(team_key: str, player_ids: list[int], score: float) -> dict[str, Any]:
            players = [
                {"player_id": int(player_id), **copy.deepcopy(self._box_score_players[str(player_id)])}
                for player_id in player_ids
            ]
            totals = self._empty_player_box_score()
            for row in players:
                for stat in totals:
                    totals[stat] += int(row[stat])
            player_points = int(totals["pts"])
            totals["pts"] = int(round(float(score)))
            totals["tov"] += int(self._box_score_unattributed_turnovers[team_key])
            return {
                "team": team_key,
                "name": self.league_roster_identity.get("teams", {}).get(team_key, {}).get("name"),
                "score": int(round(float(score))),
                "unattributed_points": int(round(float(score))) - player_points,
                "unattributed_turnovers": int(
                    self._box_score_unattributed_turnovers[team_key]
                ),
                "players": players,
                "totals": totals,
            }

        team_a = team_payload("team_a", self._team_ids(True), team_a_score)
        team_b = team_payload("team_b", self._team_ids(False), team_b_score)
        return {
            "player": copy.deepcopy(team_a if self.user_team_is_a else team_b),
            "ai": copy.deepcopy(team_b if self.user_team_is_a else team_a),
        }

    def _playable_skill_updates(self, offense_skills: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(offense_skills, dict):
            return {}
        offense_ids = np.asarray(self.offense_ids, dtype=np.int32)
        expected = int(offense_ids.size)
        updates: dict[str, Any] = {}
        for descriptor in ACTIVE_PLAYER_SKILL_REGISTRY.descriptors:
            if descriptor.semantic_group != "shooting":
                continue
            raw_values = offense_skills.get(descriptor.key)
            if raw_values is None:
                continue
            values = np.asarray(raw_values, dtype=np.float32).reshape(-1)
            if values.size != expected:
                continue
            current = np.asarray(
                _field0(self.state, descriptor.runtime_field), dtype=np.float32
            ).copy()
            current[offense_ids] = values
            updates[descriptor.runtime_field] = self.jnp.asarray(
                current[None, ...], dtype=self.jnp.float32
            )
        return updates

    def _apply_selector_episode_start(self, game_state: Any) -> dict[str, Any] | None:
        game_state.selector_segment_index = 0
        game_state.selector_last_boundary_reason = None
        if not self._selector_runtime_enabled(game_state):
            return None
        selection = self._sample_selector_intent(game_state)
        if selection is None:
            return None
        commitment_steps = max(1, _as_int(self.static.intent_commitment_steps))
        self.set_offense_intent_state(
            active=True,
            intent_index=int(selection["intent_index"]),
            intent_age=0,
            intent_commitment_remaining=commitment_steps,
            game_state=game_state,
        )
        transition = {
            "reason": "episode_start",
            "previous_intent_index": None,
            "intent_index": int(selection["intent_index"]),
            "changed_intent": None,
            "used_selector": bool(selection.get("used_selector", False)),
            "source": "learned_selector" if bool(selection.get("used_selector", False)) else "uniform_fallback",
            "alpha": float(selection.get("alpha", 0.0)),
            "eps": float(selection.get("eps", 0.0)),
            "value": selection.get("value"),
        }
        self._last_selector_transition = transition
        game_state.selector_last_boundary_reason = "episode_start"
        return dict(transition)

    def reset_playable_possession(
        self,
        *,
        game_state: Any,
        user_team: Team,
        offense_skills: dict[str, Any] | None = None,
        shot_clock: int = 24,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Reset the authoritative JAX state for playable-mode possession changes."""
        self.user_team = Team.OFFENSE if self.multi_possession_enabled else user_team
        self.reset(seed=seed)
        updates: dict[str, Any] = {
            "shot_clock": self.jnp.asarray([int(shot_clock)], dtype=self.jnp.int32),
        }
        updates.update(self._playable_skill_updates(offense_skills))
        self.state = self.state._replace(**updates)
        self.last_step_output = None
        self.last_action_results = self._empty_action_results()
        self.episode_rebounds = []
        self.episode_check_stats = self._empty_episode_check_stats()
        self._last_policy_probs = None
        self._clear_attention_payload_cache()
        self._last_completed_pass_boundary = False
        self._last_offensive_rebound_boundary = False
        self._last_selector_transition = None
        self._sync_environment()
        self.environment.training_team = self.user_team
        self.environment.shot_clock_steps = int(shot_clock)
        self.environment.min_shot_clock = int(shot_clock)

        game_state.user_team = self.user_team
        game_state.env = self.environment
        game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
        game_state.prev_obs = None
        self._apply_selector_episode_start(game_state)
        self._sync_environment()
        game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
        self._capture_turn_start(game_state)
        return self.get_full_game_state(
            game_state,
            include_policy_probs=True,
            include_action_values=True,
            include_state_values=True,
        )

    def _apply_forced_template(
        self,
        *,
        template_id: str | None,
        template_mirrored: bool | None,
        seed: int | None,
    ) -> dict[str, Any] | None:
        if not template_id:
            return None
        if self.multi_possession_enabled:
            raise ValueError(
                "Start templates are disabled for multi-possession games; "
                "the game uses its normal opening spawn and later inbound restarts."
            )
        library = self.env_params.get("start_template_library")
        if not isinstance(library, dict):
            raise ValueError("No start-template library is loaded for this JAX runtime.")
        template = next(
            (
                dict(item)
                for item in list(library.get("templates") or [])
                if str(item.get("id", "")).strip() == str(template_id).strip()
            ),
            None,
        )
        if template is None:
            raise ValueError(f"Unknown start template: {template_id}")

        original_rng = getattr(self.environment, "_rng", None)
        if seed is not None:
            self.environment._rng = np.random.default_rng(int(seed))
        try:
            resolved = resolve_start_template(
                self.environment,
                template,
                jitter_scale=float(self.env_params.get("start_template_jitter_scale", 1.0)),
                mirror=bool(template_mirrored) and bool(template.get("mirrorable", False)),
            )
        finally:
            if seed is not None:
                self.environment._rng = original_rng

        positions = np.asarray(resolved["initial_positions"], dtype=np.int32).reshape(self.n_players, 2)
        ball_holder = int(resolved["ball_holder"]) if resolved.get("ball_holder") is not None else -1
        shot_clock = int(resolved["shot_clock"]) if resolved.get("shot_clock") is not None else None
        updates = {
            "positions": self.jnp.asarray(positions[None, ...], dtype=self.jnp.int32),
            "ball_holder": self.jnp.asarray([ball_holder], dtype=self.jnp.int32),
        }
        if shot_clock is not None and shot_clock >= 0:
            updates["shot_clock"] = self.jnp.asarray([shot_clock], dtype=self.jnp.int32)
        self.state = self.state._replace(**updates)
        return {
            "template_id": str(resolved.get("template_id") or template_id),
            "mirrored": bool(resolved.get("mirrored", bool(template_mirrored))),
        }

    def observation_dict(self, *, observer_is_offense: bool = True) -> dict[str, Any]:
        if self.state is None:
            raise RuntimeError("JAX runtime is not initialized.")
        # Callers historically pass whether the observer is the static
        # offense-side roster.  In multi-possession mode that is Team A/B
        # identity, not the role on the current possession.
        team_is_a = bool(observer_is_offense)
        role_flag = self._role_flag_for_team(team_is_a)
        obs = build_policy_observation_batch_with_role_flag(
            self.static,
            self.state,
            role_flag,
            self.jnp,
            model_type=str(self.raw_model.spec.model_type),
            rebound_win_prob_features=bool(getattr(self.raw_model.spec, "rebound_win_prob_features", False)),
            rebound_target_observation_features=bool(getattr(self.raw_model.spec, "rebound_target_observation_features", True)),
            multi_possession_features=bool(getattr(self.raw_model.spec, "multi_possession_features", False)),
            shooting_skill_features=int(getattr(self.raw_model.spec, 'observation_schema_version', 1)) >= 7,
            team_clearance_features=(
                int(getattr(self.raw_model.spec, "observation_schema_version", 1)) >= 6
            ),
            check_clearance_features=(
                int(getattr(self.raw_model.spec, "observation_schema_version", 1)) >= 5
            ),
        )
        obs = _adapt_policy_observation_to_spec(obs, self.static, self.raw_model.spec, self.jnp)
        players, globals_vec, _ = build_token_observation_components_batch(
            self.static,
            self.state,
            role_flag,
            self.jnp,
            rebound_win_prob_features=bool(
                getattr(self.raw_model.spec, "rebound_win_prob_features", False)
            ),
            rebound_target_observation_features=bool(getattr(self.raw_model.spec, "rebound_target_observation_features", True)),
            multi_possession_features=bool(getattr(self.raw_model.spec, "multi_possession_features", False)),
            shooting_skill_features=int(getattr(self.raw_model.spec, 'observation_schema_version', 1)) >= 7,
            team_clearance_features=(
                int(getattr(self.raw_model.spec, "observation_schema_version", 1)) >= 6
            ),
            check_clearance_features=(
                int(getattr(self.raw_model.spec, "observation_schema_version", 1)) >= 5
            ),
        )
        skills = self.jnp.stack(
            [
                self.state.layup_pct[:, self._team_ids(team_is_a)] - self.static.base_layup_pct,
                self.state.three_pt_pct[:, self._team_ids(team_is_a)] - self.static.base_three_pt_pct,
                self.state.dunk_pct[:, self._team_ids(team_is_a)] - self.static.base_dunk_pct,
            ],
            axis=-1,
        ).reshape((1, -1))
        return {
            "obs": np.asarray(self.jax.device_get(obs[0]), dtype=np.float32),
            "action_mask": self.action_mask(),
            "role_flag": np.asarray([role_flag], dtype=np.float32),
            "skills": np.asarray(self.jax.device_get(skills[0]), dtype=np.float32),
            "players": np.asarray(self.jax.device_get(players[0]), dtype=np.float32),
            "globals": np.asarray(self.jax.device_get(globals_vec[0]), dtype=np.float32),
        }

    def action_mask(self) -> np.ndarray:
        # Action masks are needed for manual editing/stepping.  Keep this path
        # eager so normal interactive play does not trigger the expensive full
        # JAX compilation reserved for Fast Mode.
        mask = build_action_masks_batch(self.static, self.state, self.jnp)
        return np.asarray(self.jax.device_get(mask[0]), dtype=np.int8)

    def _team_policy_output(
        self,
        policy: Any,
        *,
        team_is_a: bool,
        deterministic: bool,
        include_diagnostics: bool = True,
        include_values: bool | None = None,
    ) -> _TeamPolicyOutput:
        raw = unwrap_inference_model(policy)
        if raw is None or not hasattr(raw, "_masked_runner"):
            return _TeamPolicyOutput(
                actions=np.zeros(self.n_players, dtype=np.int32),
                probs_by_player={},
                values=0.0,
                attention_weights=None,
            )
        role_flag = self._role_flag_for_team(team_is_a)
        flat_obs = build_policy_observation_batch_with_role_flag(
            self.static,
            self.state,
            role_flag,
            self.jnp,
            model_type=str(raw.spec.model_type),
            rebound_win_prob_features=bool(getattr(raw.spec, "rebound_win_prob_features", False)),
            rebound_target_observation_features=bool(getattr(raw.spec, "rebound_target_observation_features", True)),
            multi_possession_features=bool(getattr(raw.spec, "multi_possession_features", False)),
            shooting_skill_features=int(getattr(raw.spec, 'observation_schema_version', 1)) >= 7,
            team_clearance_features=(
                int(getattr(raw.spec, "observation_schema_version", 1)) >= 6
            ),
            check_clearance_features=(
                int(getattr(raw.spec, "observation_schema_version", 1)) >= 5
            ),
        )
        flat_obs = _adapt_policy_observation_to_spec(flat_obs, self.static, raw.spec, self.jnp)
        full_action_mask = build_action_masks_batch(self.static, self.state, self.jnp)
        team_ids_device = self.static.offense_ids if team_is_a else self.static.defense_ids
        team_ids = [int(v) for v in np.asarray(team_ids_device).reshape(-1).tolist()]
        team_action_mask = self.jnp.take(full_action_mask, team_ids_device, axis=1)
        intent_context = build_policy_intent_context_batch_with_role_flag(
            self.static,
            self.state,
            role_flag,
            self.jnp,
        )
        autoregressive = (
            str(getattr(raw.spec, "team_action_mode", "independent"))
            == "autoregressive"
        )
        if autoregressive:
            raw._sample_key, sample_key = raw.jax.random.split(raw._sample_key)
            masked_out = raw._autoregressive_runner(
                raw.params,
                flat_obs,
                team_action_mask,
                intent_context,
                sample_key,
                self.state.ball_holder,
                team_ids_device,
            )
        else:
            masked_out = raw._masked_runner(
                raw.params,
                flat_obs,
                team_action_mask,
                intent_context,
            )
        if deterministic:
            team_actions_device = masked_out["deterministic_actions"]
            if autoregressive:
                masked_out = {
                    **masked_out,
                    "masked_logits": masked_out["deterministic_masked_logits"],
                    "log_probs": masked_out["deterministic_log_probs"],
                    "probs": masked_out["deterministic_probs"],
                    "entropy": masked_out["deterministic_entropy"],
                }
        elif autoregressive:
            team_actions_device = masked_out["sampled_actions"]
        else:
            raw._sample_key, sample_key = raw.jax.random.split(raw._sample_key)
            team_actions_device = raw.jax.random.categorical(
                sample_key,
                masked_out["masked_logits"],
                axis=-1,
            ).astype(raw.jnp.int32)
        team_actions = np.asarray(raw.jax.device_get(team_actions_device[0]), dtype=np.int32)
        full_actions = np.zeros(self.n_players, dtype=np.int32)
        probs_by_player: dict[int, list[float]] = {}
        for idx, pid in enumerate(team_ids):
            full_actions[int(pid)] = int(team_actions[idx])
        # Full diagnostics include large policy and attention tensors.  The
        # scoreboard only needs the scalar value estimate, so let callers
        # request that independently without turning Fast Mode back into the
        # regular diagnostics path.
        if include_values is None:
            include_values = include_diagnostics
        values = np.asarray([0.0], dtype=np.float32)
        attention_np = None
        if include_values:
            values = np.asarray(
                raw.jax.device_get(masked_out.get("values", [0.0])),
                dtype=np.float32,
            ).reshape(-1)
        raw_probs_by_player = {}
        if include_diagnostics:
            probs = np.asarray(raw.jax.device_get(masked_out["probs"][0]), dtype=np.float32)
            raw_probs = (np.asarray(raw.jax.device_get(raw._player_first_runner(
                raw.params, flat_obs, team_action_mask, intent_context)), dtype=np.float32)
                if autoregressive else probs)
            for idx, pid in enumerate(team_ids):
                probs_by_player[int(pid)] = probs[idx].astype(float).tolist()
                raw_probs_by_player[int(pid)] = raw_probs[idx].astype(float).tolist()
            attention = masked_out.get("attention_weights")
            attention_np = (
                np.asarray(raw.jax.device_get(attention[0]), dtype=np.float32)
                if attention is not None
                else None
            )
        return _TeamPolicyOutput(
            actions=full_actions,
            probs_by_player=probs_by_player,
            values=float(values[0]) if values.size else 0.0,
            attention_weights=attention_np,
            raw_probs_by_player=raw_probs_by_player,
        )

    def _choose_joint_policy_actions(
        self,
        *,
        player_deterministic: bool,
        opponent_deterministic: bool,
        include_diagnostics: bool = True,
    ):
        def _policy_for_team(team_is_a: bool) -> tuple[Any, bool]:
            if self._team_is_user(team_is_a):
                return self.unified_policy, bool(player_deterministic)
            return (
                self.opponent_policy or self.unified_policy,
                bool(opponent_deterministic)
                if self.opponent_policy is not None
                else bool(player_deterministic),
            )

        team_a_policy, team_a_det = _policy_for_team(True)
        team_b_policy, team_b_det = _policy_for_team(False)
        team_a_out = self._team_policy_output(
            team_a_policy,
            team_is_a=True,
            deterministic=team_a_det,
            include_diagnostics=include_diagnostics,
        )
        team_b_out = self._team_policy_output(
            team_b_policy,
            team_is_a=False,
            deterministic=team_b_det,
            include_diagnostics=include_diagnostics,
        )
        full_actions = np.zeros(self.n_players, dtype=np.int32)
        for pid in self.offense_ids:
            full_actions[pid] = team_a_out.actions[pid]
        for pid in self.defense_ids:
            full_actions[pid] = team_b_out.actions[pid]
        probs = {**team_a_out.probs_by_player, **team_b_out.probs_by_player}
        if include_diagnostics:
            self._last_policy_probs = probs
            self._last_raw_policy_probs = {**(team_a_out.raw_probs_by_player or {}), **(team_b_out.raw_probs_by_player or {})}
            team_a_attention = self._attention_payload_from_weights(team_a_out.attention_weights, True)
            team_b_attention = self._attention_payload_from_weights(team_b_out.attention_weights, False)
            if self._team_is_current_offense(True):
                offense_attention, defense_attention = team_a_attention, team_b_attention
            else:
                offense_attention, defense_attention = team_b_attention, team_a_attention
            self._last_attention_payloads = {
                "offense": offense_attention,
                "defense": defense_attention,
            }
            self._last_attention_payload = offense_attention
        else:
            self._last_policy_probs = None
            self._last_raw_policy_probs = None
            self._clear_attention_payload_cache()
        return full_actions, probs

    def _normalize_overrides(self, raw_actions: Any) -> tuple[dict[int, int], dict[int, dict[str, Any]]]:
        overrides: dict[int, int] = {}
        meta: dict[int, dict[str, Any]] = {}
        if not isinstance(raw_actions, dict):
            return overrides, meta
        for key, value in raw_actions.items():
            try:
                pid = int(key)
            except Exception:
                continue
            if pid < 0 or pid >= self.n_players:
                continue
            if isinstance(value, dict):
                action_type = str(value.get("type", "")).upper()
                if action_type == "PASS" and "target" in value:
                    try:
                        target = int(value.get("target"))
                    except Exception:
                        continue
                    action_idx = self._pass_action_for_target(pid, target)
                    overrides[pid] = action_idx
                    meta[pid] = {"type": "PASS", "target": target}
                    continue
                value = value.get("action", value.get("selected_action", value))
            try:
                overrides[pid] = int(ActionType[str(value).strip().upper()].value) if isinstance(value, str) else int(value)
            except Exception:
                continue
        return overrides, meta

    def _pass_action_for_target(self, passer_id: int, target_id: int) -> int:
        target_ids = np.asarray(self.static.pointer_pass_target_ids, dtype=np.int32)
        if passer_id < 0 or passer_id >= target_ids.shape[0]:
            return int(ActionType.NOOP.value)
        matches = np.where(target_ids[passer_id] == int(target_id))[0]
        if matches.size == 0:
            return int(ActionType.NOOP.value)
        return int(PASS_ACTION_START + int(matches[0]))

    def step(self, request: Any, game_state: Any) -> dict[str, Any]:
        with self._episode_lock:
            return self._step_locked(request, game_state)

    def _step_locked(self, request: Any, game_state: Any) -> dict[str, Any]:
        guard_situation_step(self, request)
        if self.state is None:
            raise RuntimeError("JAX runtime is not initialized.")
        requested_replay_session_id = getattr(request, "replay_session_id", None)
        active_replay_session_id = getattr(game_state, "replay_session_id", None)
        if requested_replay_session_id is not None and requested_replay_session_id != active_replay_session_id:
            raise ValueError("This self-play step belongs to an earlier episode.")

        from app.backend.live_history import current_frame
        if current_frame(self, game_state) is None:
            initial = self.get_full_game_state(game_state, compact=True, include_episode_metadata=True)
            if active_replay_session_id:
                initial['replay_session_id'] = active_replay_session_id
            if game_state.episode_states and game_state.episode_states[-1].get('step_count') == initial.get('step_count'):
                from app.backend.live_history import record_frame
                game_state.episode_states[-1] = dict(initial)
                record_frame(self, game_state, initial)
                game_state.episode_states[-1]['situation_frame_id'] = initial['situation_frame_id']
            else:
                self._append_episode_state(game_state, initial)

        fast_mode = bool(getattr(request, "fast_mode", False))
        selector_transition = self._maybe_apply_selector_boundary(game_state)
        player_det = True if request.player_deterministic is None else bool(request.player_deterministic)
        opponent_det = True if request.opponent_deterministic is None else bool(request.opponent_deterministic)
        if fast_mode:
            full_actions, _ = self._choose_joint_policy_actions(
                player_deterministic=player_det,
                opponent_deterministic=opponent_det,
                include_diagnostics=False,
            )
        else:
            full_actions, _ = self._choose_joint_policy_actions(
                player_deterministic=player_det,
                opponent_deterministic=opponent_det,
            )
        overrides, action_meta = self._normalize_overrides(getattr(request, "actions", {}))
        if overrides:
            action_mask = self.action_mask()
            for pid, action_idx in overrides.items():
                if 0 <= action_idx < action_mask.shape[1] and int(action_mask[pid, action_idx]) == 1:
                    full_actions[pid] = int(action_idx)
                else:
                    full_actions[pid] = int(ActionType.NOOP.value)

        pre_values = None if fast_mode else self.state_values()
        prev_state = self.state
        step_key = self._next_key()
        actions_batch = self.jnp.asarray(full_actions[None, :], dtype=self.jnp.int32)
        step_keys = self.jnp.asarray([step_key])
        if fast_mode and self.fast_kernel_status()["ready"]:
            (
                out,
                self._fast_action_mask,
                self._fast_shot_probability,
                self._fast_ep_by_player,
            ) = self._compiled_step_batch_minimal()(
                self.state,
                actions_batch,
                step_keys,
                self.static.multi_possession_limit,
                self.static.made_basket_restart_mode,
                self.static.check_deadline_steps,
                self.static.check_setup_steps,
            )
        else:
            self._fast_action_mask = None
            self._fast_shot_probability = None
            self._fast_ep_by_player = None
            out = step_batch_minimal(
                self.static,
                self.state,
                actions_batch,
                step_keys,
                self.jax,
                self.jnp,
            )
        self.state = out.state
        self.last_step_output = out
        self.last_action_results = self._action_results_from_step(
            prev_state,
            out,
            include_rebound_diagnostics=not fast_mode,
        )
        self._record_episode_check_stats(prev_state, out)
        self._record_box_score_step(prev_state, out)
        if self.last_action_results.get("rebounds"):
            self.episode_rebounds.extend(copy.deepcopy(self.last_action_results["rebounds"]))
        self._last_completed_pass_boundary = bool(
            _as_bool(out.completed_pass[0]) and not _as_bool(out.done[0])
        )
        self._last_offensive_rebound_boundary = bool(
            _as_bool(out.offensive_rebound[0]) and not _as_bool(out.done[0])
        )
        self._last_policy_probs = None
        self._clear_attention_payload_cache()
        if not fast_mode:
            self._sync_environment()
            game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
        game_state.prev_obs = None
        game_state.actions_log.append([int(v) for v in full_actions.tolist()])

        rewards = np.asarray(self.jax.device_get(out.rewards[0]), dtype=np.float32)
        prior_team_a_is_offense = (
            not self.multi_possession_enabled
            or _as_int(_field0(prev_state, "offense_team")) == TEAM_A
        )
        prior_offense_ids = self._team_ids(prior_team_a_is_offense)
        prior_defense_ids = self._team_ids(not prior_team_a_is_offense)
        step_rewards = {
            "offense": float(np.sum(rewards[prior_offense_ids])),
            "defense": float(np.sum(rewards[prior_defense_ids])),
        }
        step_idx = len(game_state.reward_history) + 1
        ep_by_player = [] if fast_mode else self.expected_points()
        ball_handler = self.ball_holder
        is_terminal = bool(_as_bool(out.done[0]))
        phi_r_shape = _as_float(out.phi_r_shape[0])
        phi_prev = _as_float(out.phi_prev[0])
        phi_next = _as_float(out.phi_next[0])
        phi_beta = _as_float(out.phi_beta[0])
        team_best_ep, ball_handler_ep = self._phi_ep_summary(ep_by_player, ball_handler)
        game_state.episode_rewards["offense"] += step_rewards["offense"]
        game_state.episode_rewards["defense"] += step_rewards["defense"]
        game_state.reward_history.append(
            {
                "step": step_idx,
                "offense": step_rewards["offense"],
                "defense": step_rewards["defense"],
                "offense_reason": self._reward_reason(),
                "defense_reason": self._reward_reason(defense=True),
                "phi_r_shape": phi_r_shape,
                "phi_prev": phi_prev,
                "phi_next": phi_next,
                "phi_beta": phi_beta,
                "ep_by_player": ep_by_player,
                "ball_handler": int(ball_handler) if ball_handler is not None else -1,
                "offense_ids": prior_offense_ids,
                "defense_ids": prior_defense_ids,
                "is_terminal": is_terminal,
                "shot_clock": self.shot_clock,
            }
        )
        game_state.phi_log.append(
            {
                "step": step_idx,
                "phi_prev": phi_prev,
                "phi_next": phi_next,
                "phi_beta": phi_beta,
                "phi_r_shape": phi_r_shape,
                "ball_handler": int(ball_handler) if ball_handler is not None else -1,
                "offense_ids": prior_offense_ids,
                "defense_ids": prior_defense_ids,
                "shot_clock": self.shot_clock,
                "is_terminal": is_terminal,
                "ep_by_player": ep_by_player,
                "team_best_ep": team_best_ep,
                "ball_handler_ep": ball_handler_ep,
            }
        )
        self._append_shot_log_if_needed(game_state)
        self._capture_turn_start(game_state)

        actions_taken, actions_taken_meta = self._actions_taken_payload(full_actions, action_meta)
        state_payload = self.get_full_game_state(
            game_state,
            include_policy_probs=not fast_mode,
            include_action_values=not fast_mode,
            # The board's value overlay remains useful while watching Fast
            # Mode. Keep this small two-scalar diagnostic while continuing to
            # omit policy probabilities, attention, and action-value tables.
            include_state_values=True,
            compact=fast_mode,
        )
        state_payload["actions_taken"] = actions_taken
        state_payload["actions_taken_meta"] = actions_taken_meta
        # Keep the selector event beside the state that it produced.  The UI
        # renders from its state history, so relying only on the response-level
        # field makes short-lived play calls easy to miss (and impossible to
        # recover during replay/capture).
        state_payload["selector_transition"] = copy.deepcopy(selector_transition)
        if active_replay_session_id:
            state_payload["replay_session_id"] = active_replay_session_id
        self._append_episode_state(game_state, state_payload)
        if bool(state_payload.get("done")):
            game_state.self_play_active = False

        response = {
            "status": "success",
            "state": state_payload,
            "actions_taken": actions_taken,
            "actions_taken_meta": actions_taken_meta,
            "step_rewards": step_rewards,
            "episode_rewards": {
                "offense": float(game_state.episode_rewards["offense"]),
                "defense": float(game_state.episode_rewards["defense"]),
            },
            "selector_transition": selector_transition,
        }
        if not fast_mode:
            response["pre_step_state_values"] = pre_values
        else:
            response["fast_kernel"] = self.fast_kernel_status()
        return response

    def start_self_play(self, request: Any, game_state: Any) -> dict[str, Any]:
        with self._episode_lock:
            return self._start_self_play_locked(request, game_state)

    def _start_self_play_locked(self, request: Any, game_state: Any) -> dict[str, Any]:
        guard_situation_step(self, request)
        if situation_status(self).get("active") and getattr(request, "template_id", None):
            raise ValueError("Exit Situation mode before loading a start template.")
        fast_mode = bool(getattr(request, "fast_mode", False))
        self._fast_action_mask = None
        self._fast_shot_probability = None
        self._fast_ep_by_player = None
        self._fast_episode_metadata_cache = None
        requested_seed = getattr(request, "template_seed", None)
        seed = (
            int(requested_seed)
            if requested_seed is not None
            else int(np.random.SeedSequence().entropy % (2**32 - 1))
        )
        template_id = str(getattr(request, "template_id", "") or "").strip()
        from app.backend.live_history import current_frame
        frame_id = current_frame(self, game_state)
        if not template_id and frame_id is not None:
            game_state.self_play_active = True
            payload = self.get_full_game_state(game_state, compact=fast_mode,
                include_policy_probs=not fast_mode, include_state_values=True, include_episode_metadata=fast_mode)
            payload['situation_frame_id'] = frame_id
            payload['replay_session_id'] = game_state.replay_session_id
            return {'status': 'success', 'state': payload, 'resumed': True,
                    'replay_session_id': game_state.replay_session_id,
                    'fast_kernel': self.fast_kernel_status() if fast_mode else None}
        if template_id:
            meta = self.reset(
                seed=seed,
                template_id=template_id,
                template_mirrored=getattr(request, "template_mirrored", None),
            ).get("start_template")
        else:
            meta = None
            self._sync_environment()
        if meta is not None and "source" not in meta:
            meta["source"] = getattr(game_state, "start_template_library_source", None)
        self._last_completed_pass_boundary = False
        self._last_offensive_rebound_boundary = False
        self._last_selector_transition = None
        game_state.replay_seed = seed
        replay_session_id = uuid.uuid4().hex
        self._replay_session_id = replay_session_id
        game_state.replay_session_id = replay_session_id
        game_state.replay_initial_positions = [tuple(pos) for pos in self.positions]
        game_state.replay_ball_holder = self.ball_holder
        game_state.replay_shot_clock = self.shot_clock
        game_state.actions_log = []
        game_state.self_play_active = True
        game_state.selector_segment_index = 0
        game_state.selector_last_boundary_reason = None
        game_state.frames = []
        game_state.reward_history = []
        game_state.episode_rewards = {"offense": 0.0, "defense": 0.0}
        game_state.episode_states = []
        self._live_history = None
        game_state.phi_log = []
        if not fast_mode:
            game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
            self._append_initial_phi_log(game_state)
        # The Fast Mode toggle normally starts preparation before an episode
        # begins.  Starting self-play only observes that work; it starts a
        # warmup itself solely for direct API callers that skipped the toggle.
        fast_kernel = self.fast_kernel_status() if fast_mode else None
        if fast_kernel is not None and not fast_kernel["ready"] and not fast_kernel["warming"]:
            fast_kernel = self.prepare_fast_mode()
        self._capture_turn_start(game_state)
        state_payload = self.get_full_game_state(
            game_state,
            include_policy_probs=not fast_mode,
            include_action_values=not fast_mode,
            include_state_values=True,
            compact=fast_mode,
            include_episode_metadata=fast_mode,
        )
        state_payload["selector_transition"] = copy.deepcopy(
            self._last_selector_transition
        )
        state_payload["replay_session_id"] = replay_session_id
        self._append_episode_state(game_state, state_payload)
        if fast_kernel is not None:
            state_payload["fast_kernel"] = fast_kernel
        return {
            "status": "success",
            "state": state_payload,
            "replay_session_id": replay_session_id,
            "seed": seed,
            "start_template": meta,
            "fast_kernel": fast_kernel,
        }

    def reset_turn_state(self, game_state: Any) -> dict[str, Any]:
        if not game_state.turn_start_positions:
            raise ValueError("No turn snapshot available.")
        state_updates = {
            "positions": self.jnp.asarray(
                [game_state.turn_start_positions],
                dtype=self.jnp.int32,
            ),
            "ball_holder": self.jnp.asarray(
                [int(game_state.turn_start_ball_holder) if game_state.turn_start_ball_holder is not None else -1],
                dtype=self.jnp.int32,
            ),
        }
        if game_state.turn_start_shot_clock is not None:
            state_updates["shot_clock"] = self.jnp.asarray(
                [int(game_state.turn_start_shot_clock)],
                dtype=self.jnp.int32,
            )
        self.state = self.state._replace(**state_updates)
        self._last_completed_pass_boundary = False
        self._last_offensive_rebound_boundary = False
        self._last_selector_transition = None
        self._sync_environment()
        game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
        game_state.prev_obs = None
        return {"status": "success", "state": self.get_full_game_state(game_state, include_policy_probs=True, include_state_values=True)}

    def apply_resolved_start_template(self, resolved: dict[str, Any], game_state: Any) -> None:
        if self.state is None:
            raise RuntimeError("JAX runtime is not initialized.")
        if self.multi_possession_enabled:
            raise ValueError(
                "Start templates are disabled for multi-possession games; "
                "use the normal opening spawn."
            )
        positions = np.asarray(
            resolved.get("initial_positions") or [],
            dtype=np.int32,
        ).reshape(self.n_players, 2)
        updates = {
            "positions": self.jnp.asarray(positions[None, ...], dtype=self.jnp.int32),
        }
        if resolved.get("ball_holder") is not None:
            updates["ball_holder"] = self.jnp.asarray(
                [int(resolved["ball_holder"])],
                dtype=self.jnp.int32,
            )
        if resolved.get("shot_clock") is not None:
            updates["shot_clock"] = self.jnp.asarray(
                [int(resolved["shot_clock"])],
                dtype=self.jnp.int32,
            )
        self.state = self.state._replace(**updates)
        self.last_step_output = None
        self.last_action_results = self._empty_action_results()
        self.episode_rebounds = []
        self.episode_check_stats = self._empty_episode_check_stats()
        self._last_policy_probs = None
        self._clear_attention_payload_cache()
        self._last_completed_pass_boundary = False
        self._last_offensive_rebound_boundary = False
        self._last_selector_transition = None
        self._sync_environment()
        game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
        game_state.prev_obs = None
        self._capture_turn_start(game_state)

    def apply_environment_edits(self, game_state: Any) -> None:
        """Import live board edits from the JAX runtime view into kernel state."""
        if self.state is None:
            raise RuntimeError("JAX runtime is not initialized.")
        env = self.environment
        positions = np.asarray(getattr(env, "positions", []), dtype=np.int32).reshape(
            self.n_players,
            2,
        )
        ball_holder = getattr(env, "ball_holder", None)
        offense_ids = np.asarray(self.offense_ids, dtype=np.int32)

        def _skill_state(field_name: str, env_attr: str):
            current = np.asarray(_field0(self.state, field_name), dtype=np.float32).copy()
            raw_values = getattr(env, env_attr, None)
            if raw_values is None:
                return self.jnp.asarray(current[None, ...], dtype=self.jnp.float32)
            values = np.asarray(raw_values, dtype=np.float32).reshape(-1)
            if values.size != offense_ids.size:
                raise RuntimeError(
                    f"{env_attr} must contain {offense_ids.size} values, got {values.size}."
                )
            current[offense_ids] = values
            return self.jnp.asarray(current[None, ...], dtype=self.jnp.float32)

        updates = {
            "positions": self.jnp.asarray(positions[None, ...], dtype=self.jnp.int32),
            "ball_holder": self.jnp.asarray(
                [-1 if ball_holder is None else int(ball_holder)],
                dtype=self.jnp.int32,
            ),
            "shot_clock": self.jnp.asarray(
                [int(getattr(env, "shot_clock", self.shot_clock))],
                dtype=self.jnp.int32,
            ),
            "layup_pct": _skill_state("layup_pct", "offense_layup_pct_by_player"),
            "three_pt_pct": _skill_state("three_pt_pct", "offense_three_pt_pct_by_player"),
            "dunk_pct": _skill_state("dunk_pct", "offense_dunk_pct_by_player"),
        }
        self.state = self.state._replace(**updates)
        self._fast_episode_metadata_cache = None
        self._last_policy_probs = None
        self._clear_attention_payload_cache()
        self._sync_environment()
        game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
        game_state.prev_obs = None

    def set_offense_intent_state(
        self,
        *,
        active: bool,
        intent_index: int,
        intent_age: int,
        intent_commitment_remaining: int,
        game_state: Any,
    ) -> None:
        if self.state is None:
            raise RuntimeError("JAX runtime is not initialized.")
        self.state = self.state._replace(
            intent_active=self.jnp.asarray([1 if active else 0], dtype=self.jnp.int8),
            intent_index=self.jnp.asarray([int(intent_index)], dtype=self.jnp.int32),
            intent_age=self.jnp.asarray([int(intent_age)], dtype=self.jnp.int32),
            intent_commitment_remaining=self.jnp.asarray(
                [int(intent_commitment_remaining)],
                dtype=self.jnp.int32,
            ),
        )
        self._last_policy_probs = None
        self._clear_attention_payload_cache()
        self._last_completed_pass_boundary = False
        self._last_offensive_rebound_boundary = False
        self._last_selector_transition = None
        self._sync_environment()
        game_state.obs = self.observation_dict(observer_is_offense=self.user_team_is_a)
        game_state.prev_obs = None

    @property
    def positions(self) -> list[tuple[int, int]]:
        arr = np.asarray(self.jax.device_get(_field0(self.state, "positions")), dtype=np.int32)
        return [(int(q), int(r)) for q, r in arr.tolist()]

    @property
    def ball_holder(self) -> int | None:
        raw = _as_int(_field0(self.state, "ball_holder"))
        return raw if raw >= 0 else None

    @property
    def shot_clock(self) -> int:
        return _as_int(_field0(self.state, "shot_clock"))

    def _episode_skill_payload(self) -> dict[str, dict[str, float]]:
        arrays = self.jax.device_get({
            descriptor.key: getattr(self.state, descriptor.runtime_field)[0]
            for descriptor in ACTIVE_PLAYER_SKILL_REGISTRY.descriptors
        })
        return {
            str(pid): {key: float(values[pid]) for key, values in arrays.items()}
            for pid in range(self.n_players)
        }

    def _appearance_skill_distributions(self) -> dict[str, dict]:
        """Read-only sampling metadata for cosmetic avatar normalization."""
        config = self.environment_config
        result = {}
        for descriptor in ACTIVE_PLAYER_SKILL_REGISTRY.descriptors:
            defaults = dict(descriptor.sampling_defaults)
            if descriptor.key == "rim_protection":
                result[descriptor.key] = {
                    "type": "rim_beta", "enabled": bool(config.rim_protection_enabled),
                    "alpha": float(config.rim_protection_beta_alpha),
                    "beta": float(config.rim_protection_beta_beta),
                    "maximum": float(config.rim_protection_block_distribution_max),
                    "reference": float(config.rim_protection_skill_block_reference),
                }
            elif descriptor.key == "rebound" and str(config.rebound_skill_sampling_mode) != "gaussian":
                # Specialist mixtures use the UI's tie-aware empirical ranks.
                result[descriptor.key] = {"type": "empirical"}
            else:
                result[descriptor.key] = {
                    "type": "normal",
                    "mean": float(getattr(config, defaults.get("mean_field", ""), defaults.get("default_mean", 0.0))),
                    "std": float(getattr(config, defaults.get("std_field", ""), defaults.get("default_std", 0.0))),
                    "enabled": descriptor.key != "contested_shooting" or bool(config.contested_shooting_enabled),
                }
        return result

    def _sync_environment(self) -> None:
        env = self.environment
        for descriptor in ACTIVE_PLAYER_SKILL_REGISTRY.descriptors:
            setattr(env, f"{descriptor.runtime_field}_by_player", np.asarray(_field0(self.state, descriptor.runtime_field)))
        env.positions = self.positions
        env.ball_holder = self.ball_holder
        env.shot_clock = self.shot_clock
        env.step_count = _as_int(_field0(self.state, "step_count"))
        env.episode_ended = _as_bool(_field0(self.state, "episode_ended"))
        active_offense_ids = self._active_team_ids(offense=True)
        if self.multi_possession_enabled:
            team_a_is_offense = self._team_is_current_offense(True)
            env.offense_score = _as_float(
                _field0(self.state, "team_a_score" if team_a_is_offense else "team_b_score")
            )
            env.defense_score = _as_float(
                _field0(self.state, "team_b_score" if team_a_is_offense else "team_a_score")
            )
        else:
            env.offense_score = _as_float(_field0(self.state, "offense_score"))
            env.defense_score = _as_float(_field0(self.state, "defense_score"))
        env.offense_layup_pct_by_player = [
            float(v) for v in np.asarray(_field0(self.state, "layup_pct"))[active_offense_ids].tolist()
        ]
        env.offense_three_pt_pct_by_player = [
            float(v) for v in np.asarray(_field0(self.state, "three_pt_pct"))[active_offense_ids].tolist()
        ]
        env.offense_dunk_pct_by_player = [
            float(v) for v in np.asarray(_field0(self.state, "dunk_pct"))[active_offense_ids].tolist()
        ]
        env._offensive_lane_steps = {
            int(pid): int(v)
            for pid, v in enumerate(np.asarray(_field0(self.state, "offense_lane_steps")).tolist())
            if int(v) > 0
        }
        env._defender_in_key_steps = {
            int(pid): int(v)
            for pid, v in enumerate(np.asarray(_field0(self.state, "defense_lane_steps")).tolist())
            if int(v) > 0
        }
        env.intent_index = _as_int(_field0(self.state, "intent_index"))
        env.intent_active = _as_bool(_field0(self.state, "intent_active"))
        env.intent_age = _as_int(_field0(self.state, "intent_age"))
        env.intent_commitment_remaining = _as_int(_field0(self.state, "intent_commitment_remaining"))
        env._intent_visible_to_defense = _as_bool(_field0(self.state, "intent_visible_to_defense"))
        env.defense_intent_index = _as_int(_field0(self.state, "defense_intent_index"))
        env.defense_intent_active = _as_bool(_field0(self.state, "defense_intent_active"))
        env.defense_intent_age = _as_int(_field0(self.state, "defense_intent_age"))
        env.defense_intent_commitment_remaining = _as_int(_field0(self.state, "defense_intent_commitment_remaining"))
        env.last_action_results = copy.deepcopy(self.last_action_results)

    def expected_points(self) -> list[float]:
        profile = build_shot_profile_batch(self.static, self.state, self.jnp)
        return [
            float(v)
            for v in np.asarray(self.jax.device_get(profile["expected_points"][0]), dtype=np.float32).tolist()
        ]

    def _phi_ep_summary(
        self,
        ep_by_player: list[float],
        ball_handler: int | None,
    ) -> tuple[float, float]:
        offense_ids = self._active_team_ids(offense=True)
        team_eps = [
            float(ep_by_player[int(pid)])
            for pid in offense_ids
            if 0 <= int(pid) < len(ep_by_player)
        ]
        team_best_ep = max(team_eps) if team_eps else 0.0
        if ball_handler is not None and 0 <= int(ball_handler) < len(ep_by_player):
            ball_handler_ep = float(ep_by_player[int(ball_handler)])
        else:
            ball_handler_ep = 0.0
        return float(team_best_ep), float(ball_handler_ep)

    def _append_initial_phi_log(self, game_state: Any) -> None:
        ep_by_player = self.expected_points()
        ball_handler = self.ball_holder
        team_best_ep, ball_handler_ep = self._phi_ep_summary(ep_by_player, ball_handler)
        game_state.phi_log.append(
            {
                "step": 0,
                "phi_prev": 0.0,
                "phi_next": float(_as_float(_field0(self.state, "cached_phi"))),
                "phi_beta": float(np.asarray(self.static.phi_beta).reshape(-1)[0]),
                "phi_r_shape": 0.0,
                "ball_handler": int(ball_handler) if ball_handler is not None else -1,
                "offense_ids": self._active_team_ids(offense=True),
                "defense_ids": self._active_team_ids(offense=False),
                "shot_clock": self.shot_clock,
                "is_terminal": False,
                "ep_by_player": ep_by_player,
                "team_best_ep": team_best_ep,
                "ball_handler_ep": ball_handler_ep,
            }
        )

    def pass_steal_probabilities(self) -> dict[int, float]:
        if self.ball_holder is None:
            return {}
        probs = np.asarray(
            self.jax.device_get(build_pass_steal_probabilities_batch(self.static, self.state, self.jnp)[0]),
            dtype=np.float32,
        )
        out: dict[int, float] = {}
        for idx, pid in enumerate(self._active_team_ids(offense=True)):
            if int(pid) != int(self.ball_holder):
                out[int(pid)] = float(probs[idx])
        return out

    def state_values(self) -> dict[str, float]:
        team_a_policy = self.unified_policy if self._team_is_user(True) else (self.opponent_policy or self.unified_policy)
        team_b_policy = self.unified_policy if self._team_is_user(False) else (self.opponent_policy or self.unified_policy)
        team_a = self._team_policy_output(
            team_a_policy,
            team_is_a=True,
            deterministic=True,
            include_diagnostics=False,
            include_values=True,
        )
        team_b = self._team_policy_output(
            team_b_policy,
            team_is_a=False,
            deterministic=True,
            include_diagnostics=False,
            include_values=True,
        )
        if self._team_is_current_offense(True):
            offense_value, defense_value = team_a.values, team_b.values
        else:
            offense_value, defense_value = team_b.values, team_a.values
        return {"offensive_value": float(offense_value), "defensive_value": float(defense_value)}

    def _softmax_np(self, logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float64)
        if logits.size == 0:
            return logits
        shifted = logits - np.nanmax(logits)
        exp = np.exp(shifted)
        total = float(np.sum(exp))
        if total <= 0.0 or not np.isfinite(total):
            return np.ones_like(logits, dtype=np.float64) / float(logits.size)
        return exp / total

    def _cell_index_for_position(self, position: np.ndarray) -> int | None:
        coords = np.asarray(self.jax.device_get(self.static.cell_coords), dtype=np.int32)
        pos = np.asarray(position, dtype=np.int32).reshape(-1)[:2]
        matches = np.nonzero(np.all(coords == pos, axis=1))[0]
        if matches.size == 0:
            return None
        return int(matches[0])

    def _rebound_target_distribution_payload(
        self,
        *,
        shot_type: int,
        shooter: int,
        sampled_target_cell: int,
        prev_positions: np.ndarray,
    ) -> tuple[list[dict[str, Any]], float | None]:
        coords = np.asarray(self.jax.device_get(self.static.cell_coords), dtype=np.int32)
        if coords.ndim != 2 or coords.shape[0] == 0:
            return [], None
        if shooter < 0 or shooter >= int(prev_positions.shape[0]):
            return [], None
        shot_cell_idx = self._cell_index_for_position(prev_positions[shooter])
        if shot_cell_idx is None:
            return [], None

        table = np.asarray(self.jax.device_get(self.static.rebound_target_probs), dtype=np.float64)
        if table.ndim != 3 or table.shape[-1] != coords.shape[0]:
            return [], None
        safe_shot_type = int(np.clip(int(shot_type), 0, table.shape[0] - 1))
        safe_shot_cell = int(np.clip(int(shot_cell_idx), 0, table.shape[1] - 1))
        raw_probs = np.asarray(table[safe_shot_type, safe_shot_cell], dtype=np.float64)
        if raw_probs.size == 0:
            return [], None

        raw_total = float(np.sum(raw_probs))
        if raw_total <= 0.0 or not np.isfinite(raw_total):
            probs = np.ones_like(raw_probs, dtype=np.float64) / float(raw_probs.size)
        else:
            raw_probs = raw_probs / raw_total
            uniform = np.ones_like(raw_probs, dtype=np.float64) / float(raw_probs.size)
            mix = float(np.asarray(self.jax.device_get(self.static.rebound_target_uniform_mix)))
            mix = float(np.clip(mix, 0.0, 1.0))
            mixed = (1.0 - mix) * raw_probs + mix * uniform
            temp = float(np.asarray(self.jax.device_get(self.static.rebound_target_temperature)))
            temp = max(1.0e-6, temp if np.isfinite(temp) else 1.0)
            logits = np.log(np.maximum(mixed, 1.0e-8)) / temp
            probs = self._softmax_np(logits)

        target_cells = [
            {
                "index": int(idx),
                "q": int(coords[idx, 0]),
                "r": int(coords[idx, 1]),
                "prob": float(prob),
            }
            for idx, prob in enumerate(probs.tolist())
            if float(prob) > 0.0
        ]
        sampled_prob = None
        if 0 <= sampled_target_cell < probs.shape[0]:
            sampled_prob = float(probs[int(sampled_target_cell)])
        return target_cells, sampled_prob

    def _rebound_winner_probabilities_payload(
        self,
        *,
        sampled_target_cell: int,
        winner: int,
        next_state: Any,
        offense_ids: set[int] | None = None,
    ) -> tuple[list[dict[str, Any]], float | None, dict[str, Any]]:
        coords = np.asarray(self.jax.device_get(self.static.cell_coords), dtype=np.int32)
        kernel_contest_mode = _rebound_contest_mode_from_static(self.static)
        empty_info = {
            "contest_mode": kernel_contest_mode,
            "contest_radius_used": None,
            "contest_fallback_global": False,
        }
        if sampled_target_cell < 0 or sampled_target_cell >= int(coords.shape[0]):
            return [], None, empty_info
        positions = np.asarray(self.jax.device_get(_field0(next_state, "positions")), dtype=np.int32)
        player_cell_indices: list[int] = []
        player_on_court: list[bool] = []
        for pos in positions:
            idx = self._cell_index_for_position(pos)
            player_on_court.append(idx is not None)
            player_cell_indices.append(0 if idx is None else int(idx))
        on_court = np.asarray(player_on_court, dtype=bool)
        safe_indices = np.clip(np.asarray(player_cell_indices, dtype=np.int32), 0, coords.shape[0] - 1)
        distance_matrix = np.asarray(self.jax.device_get(self.static.cell_distance_matrix), dtype=np.float64)
        distances = distance_matrix[
            safe_indices,
            int(np.clip(sampled_target_cell, 0, distance_matrix.shape[1] - 1)),
        ]
        rebound_skill = np.asarray(self.jax.device_get(_field0(next_state, "rebound_skill")), dtype=np.float64)
        skill_weight = float(np.asarray(self.jax.device_get(self.static.rebound_skill_weight)))
        effective_distances = distances - (max(0.0, skill_weight) * rebound_skill)
        basket_distances_by_cell = np.asarray(
            self.jax.device_get(self.static.basket_distance_by_cell),
            dtype=np.float64,
        )
        target_basket_distance = float(
            basket_distances_by_cell[int(np.clip(sampled_target_cell, 0, len(coords) - 1))]
        )
        player_basket_distances = basket_distances_by_cell[safe_indices]
        basket_position_penalties = np.maximum(0.0, player_basket_distances - target_basket_distance)
        weight = float(np.asarray(self.jax.device_get(self.static.rebound_winner_distance_weight)))
        basket_weight = float(np.asarray(self.jax.device_get(self.static.rebound_basket_position_weight)))
        temp = float(np.asarray(self.jax.device_get(self.static.rebound_winner_temperature)))
        temp = max(1.0e-6, temp if np.isfinite(temp) else 1.0)
        global_logits = (
            (-max(0.0, weight) * effective_distances)
            - (max(0.0, basket_weight) * basket_position_penalties)
        ) / temp

        contest_mode = kernel_contest_mode
        radius_used: int | None = None
        fallback_global = False
        eligible = on_court.copy()
        logits = np.where(on_court, global_logits, -1.0e9)

        if contest_mode == "local_contest":
            initial_radius = max(0, _int_from_static_field(self.static, "rebound_contest_radius", 1))
            radius_eligible = (distances <= float(initial_radius)) & on_court
            if bool(np.any(radius_eligible)):
                eligible = radius_eligible.astype(bool)
                radius_used = int(initial_radius)
                logits = np.where(eligible, global_logits, -1.0e9)
            else:
                fallback_global = True

        probs = self._softmax_np(logits)
        rows = []
        offense_ids = (
            set(int(pid) for pid in self._active_team_ids(offense=True))
            if offense_ids is None
            else set(int(pid) for pid in offense_ids)
        )
        defense_ids = set(range(self.n_players)) - offense_ids
        row_indices = np.nonzero(eligible)[0].tolist()
        for pid in row_indices:
            prob = float(probs[int(pid)])
            team = "offense" if pid in offense_ids else ("defense" if pid in defense_ids else "unknown")
            rows.append({
                "player_id": int(pid),
                "team": team,
                "conditional_prob": prob,
                "distance_to_sampled_target": int(round(float(distances[pid]))),
                "effective_distance_to_sampled_target": float(effective_distances[pid]),
                "distance_to_basket": float(player_basket_distances[pid]),
                "target_distance_to_basket": float(target_basket_distance),
                "basket_position_penalty": float(basket_position_penalties[pid]),
                "rebound_skill": float(rebound_skill[pid]),
                "eligible": bool(eligible[pid]),
                "contest_mode": contest_mode,
                "contest_radius_used": radius_used,
                "contest_fallback_global": bool(fallback_global),
            })
        rows.sort(key=lambda row: (-float(row["conditional_prob"]), int(row["player_id"])))
        winner_prob = None
        if 0 <= winner < probs.shape[0]:
            winner_prob = float(probs[int(winner)])
        contest_info = {
            "contest_mode": contest_mode,
            "contest_radius_used": radius_used,
            "contest_fallback_global": bool(fallback_global),
        }
        return rows, winner_prob, contest_info

    def _empty_action_results(self) -> dict[str, Any]:
        return {
            # Action outcomes are attached to the state after a step. Keep the
            # positions where the action started with the event so replay and
            # GIF rendering never draw a made shot from the new inbound setup.
            "pre_action_positions": None,
            "pre_action_ball_holder": None,
            "moves": {},
            "passes": {},
            "shots": {},
            "rebounds": [],
            "collisions": [],
            "turnovers": [],
            "defensive_lane_violations": [],
            "offensive_lane_violations": [],
            "defender_pressure": {},
            "inbounds": [],
            "checks": [],
            "possession_events": [],
            "clearance": None,
        }

    @staticmethod
    def _empty_episode_check_stats() -> dict[str, dict[str, int]]:
        return {
            "team_a": {"opportunities": 0, "pickups": 0},
            "team_b": {"opportunities": 0, "pickups": 0},
        }

    @staticmethod
    def _check_team_key(team: int) -> str | None:
        if team == TEAM_A:
            return "team_a"
        if team == TEAM_B:
            return "team_b"
        return None

    def _record_episode_check_stats(self, prev_state: Any, out: Any) -> None:
        """Accumulate check opportunities and pickups for the current game."""
        previous_phase = _as_int(_field0(prev_state, "game_phase"))
        next_state = out.state
        next_phase = _as_int(_field0(next_state, "game_phase"))
        check_phases = {GAME_PHASE_CHECK_SETUP, GAME_PHASE_AWAITING_CHECK}
        if previous_phase not in check_phases and next_phase in check_phases:
            team_key = self._check_team_key(
                _as_int(_field0(next_state, "check_team"))
            )
            if team_key is not None:
                self.episode_check_stats[team_key]["opportunities"] += 1
        if _as_bool(out.check_pickup[0]):
            team_key = self._check_team_key(
                _as_int(_field0(prev_state, "check_team"))
            )
            if team_key is not None:
                self.episode_check_stats[team_key]["pickups"] += 1

    def _append_episode_state(self, game_state: Any, state_payload: dict[str, Any]) -> None:
        """Append a self-play state only if it continues the active recording."""
        replay_session_id = getattr(game_state, "replay_session_id", None)
        history = game_state.episode_states
        if replay_session_id:
            if state_payload.get("replay_session_id") != replay_session_id:
                raise RuntimeError("Refusing to append a state from another replay session.")
            if history:
                previous = history[-1]
                if previous.get("replay_session_id") != replay_session_id:
                    raise RuntimeError("Refusing to splice replay recordings.")
                for key in (
                    "completed_possessions",
                    "team_a_completed_possessions",
                    "team_b_completed_possessions",
                    "user_completed_possessions",
                    "ai_completed_possessions",
                    "user_score",
                    "ai_score",
                ):
                    prior_value = previous.get(key)
                    next_value = state_payload.get(key)
                    if prior_value is not None and next_value is not None and float(next_value) < float(prior_value):
                        raise RuntimeError("Refusing to append a non-monotonic replay state.")
        history.append(dict(state_payload))
        from app.backend.live_history import record_frame
        record_frame(self, game_state, state_payload)
        history[-1]['situation_frame_id'] = state_payload['situation_frame_id']

    def _action_results_from_step(
        self,
        prev_state,
        out,
        *,
        include_rebound_diagnostics: bool = True,
    ) -> dict[str, Any]:
        results = self._empty_action_results()
        prev_positions = np.asarray(self.jax.device_get(_field0(prev_state, "positions")), dtype=np.int32)
        results["pre_action_positions"] = [
            [int(q), int(r)] for q, r in prev_positions.tolist()
        ]
        prior_ball_holder = _as_int(_field0(prev_state, "ball_holder"))
        results["pre_action_ball_holder"] = (
            prior_ball_holder if prior_ball_holder >= 0 else None
        )
        next_state = out.state
        prev_phase = _as_int(_field0(prev_state, "game_phase"))
        next_phase = _as_int(_field0(next_state, "game_phase"))
        if _as_bool(out.shot_attempt[0]):
            shooter = _as_int(out.shot_shooter[0])
            shot_value = _as_float(out.shot_value[0])
            expected = _as_float(out.shot_expected_points[0])
            prob = expected / shot_value if shot_value > 0 else 0.0
            assist_potential = _as_bool(getattr(out, "potential_assist", np.asarray([0]))[0])
            assist_full = _as_bool(getattr(out, "assist", np.asarray([0]))[0])
            assist_passer = _as_int(getattr(out, "assist_passer", np.asarray([-1]))[0])
            results["shots"][str(shooter)] = {
                "success": _as_bool(out.shot_success[0]),
                "distance": int(round(_as_float(out.shot_distance[0]))),
                "probability": float(prob),
                "rng": -1.0,
                "base_probability": _as_float(getattr(out, "shot_open_probability", np.asarray([prob]))[0]),
                "pressure_multiplier": 1.0 - _as_float(getattr(out, "shot_suppression_after_resistance", np.asarray([0.0]))[0]),
                "blocked": _as_bool(getattr(out, "shot_blocked", np.asarray([0]))[0]),
                "blocker_id": _as_int(getattr(out, "shot_blocker", np.asarray([-1]))[0]),
                "conditional_probability": _as_float(getattr(out, "shot_conditional_probability", np.asarray([prob]))[0]),
                "block_probability": _as_float(getattr(out, "shot_block_probability", np.asarray([0.0]))[0]),
                "is_three": _as_int(out.shot_type[0]) == SHOT_TYPE_THREE,
                "is_dunk": _as_int(out.shot_type[0]) == SHOT_TYPE_DUNK,
                "expected_points": expected,
                "assist_potential": assist_potential,
                "assist_full": assist_full,
                "assist_passer_id": assist_passer if assist_passer >= 0 else None,
            }
        if _as_bool(getattr(out, "rebound_attempt", np.asarray([0]))[0]):
            winner = _as_int(out.rebound_winner[0])
            target_cell_idx = _as_int(out.rebound_target_cell[0])
            target = None
            if 0 <= target_cell_idx < int(np.asarray(self.static.cell_coords).shape[0]):
                target_arr = np.asarray(
                    self.jax.device_get(self.static.cell_coords[target_cell_idx]),
                    dtype=np.int32,
                )
                target = [int(target_arr[0]), int(target_arr[1])]
            prior_team_a_is_offense = (
                not self.multi_possession_enabled
                or _as_int(_field0(prev_state, "offense_team")) == TEAM_A
            )
            prior_offense_ids = set(self._team_ids(prior_team_a_is_offense))
            winner_team = None
            if 0 <= winner < self.n_players:
                winner_team = "OFFENSE" if winner in prior_offense_ids else "DEFENSE"
            shot_type = _as_int(out.shot_type[0])
            shot_shooter = _as_int(out.shot_shooter[0])
            if include_rebound_diagnostics:
                target_cells, target_prob = self._rebound_target_distribution_payload(
                    shot_type=shot_type,
                    shooter=shot_shooter,
                    sampled_target_cell=target_cell_idx,
                    prev_positions=prev_positions,
                )
                winner_probs, winner_prob, contest_info = self._rebound_winner_probabilities_payload(
                    sampled_target_cell=target_cell_idx,
                    winner=winner,
                    next_state=next_state,
                    offense_ids=prior_offense_ids,
                )
            else:
                target_cells, target_prob = [], None
                winner_probs, winner_prob, contest_info = [], None, {}
            rebound = {
                "attempt": True,
                "offensive": _as_bool(out.offensive_rebound[0]),
                "defensive": _as_bool(out.defensive_rebound[0]),
                "winner": winner if winner >= 0 else None,
                "winner_team": winner_team,
                "winner_conditional_prob": winner_prob,
                "winner_probs": winner_probs,
                "contest_mode": contest_info.get("contest_mode"),
                "contest_radius_used": contest_info.get("contest_radius_used"),
                "contest_fallback_global": contest_info.get("contest_fallback_global"),
                "target_cell_index": target_cell_idx if target_cell_idx >= 0 else None,
                "target": target,
                "target_prob": target_prob,
                "target_cells": target_cells,
                "shot_clock_reset_14": _as_bool(out.shot_clock_reset_14[0]),
                "shot_shooter": shot_shooter,
                "shot_type": shot_type,
            }
            results["rebounds"].append(rebound)
            results["rebound"] = rebound
        if _as_bool(out.pass_attempt[0]):
            passer = _as_int(out.pass_passer[0])
            receiver = _as_int(out.pass_receiver[0])
            if _as_bool(out.completed_pass[0]):
                results["passes"][str(passer)] = {
                    "success": True,
                    "target": receiver,
                    "intended_target": receiver,
                    "pass_distance": 0,
                    "target_strategy": "explicit_target",
                    "target_value": None,
                    "total_steal_prob": 0.0,
                    "defenders_evaluated": [],
                }
            elif _as_bool(out.turnover[0]):
                reason = _as_int(out.turnover_reason[0])
                stolen_by = _as_int(out.steal_player[0])
                results["turnovers"].append(
                    {
                        "player_id": passer,
                        "reason": "pass_out_of_bounds" if reason == TURNOVER_REASON_PASS_OUT_OF_BOUNDS else "steal",
                        "stolen_by": stolen_by if reason == TURNOVER_REASON_INTERCEPTED and stolen_by >= 0 else None,
                        "turnover_pos": tuple(int(v) for v in prev_positions[passer].tolist()),
                        "pass_target": receiver if receiver >= 0 else None,
                        "intended_target": receiver if receiver >= 0 else None,
                    }
                )
        if _as_bool(out.turnover[0]) and not results["turnovers"]:
            player = _as_int(out.turnover_player[0])
            reason = _as_int(out.turnover_reason[0])
            reason_map = {
                TURNOVER_REASON_DEFENDER_PRESSURE: "steal",
                TURNOVER_REASON_MOVE_OUT_OF_BOUNDS: "move_out_of_bounds",
                TURNOVER_REASON_OFFENSIVE_THREE_SECONDS: "offensive_three_seconds",
                TURNOVER_REASON_SHOT_CLOCK: "shot_clock_violation",
                TURNOVER_REASON_INTERCEPTED: "steal",
                TURNOVER_REASON_INBOUND_TIMEOUT: "inbound_timeout",
                TURNOVER_REASON_INBOUND_INVALID_PASS: "inbound_invalid_pass",
                TURNOVER_REASON_CLEARANCE_VIOLATION: "clearance_violation",
            }
            stealer = _as_int(out.steal_player[0])
            is_live_steal = reason in {
                TURNOVER_REASON_DEFENDER_PRESSURE,
                TURNOVER_REASON_INTERCEPTED,
            }
            turnover = {
                "player_id": player if player >= 0 else None,
                "reason": reason_map.get(reason, "turnover"),
                "stolen_by": stealer if is_live_steal and stealer >= 0 else None,
                "turnover_pos": tuple(int(v) for v in prev_positions[max(0, player)].tolist()) if player >= 0 else None,
            }
            if reason == TURNOVER_REASON_DEFENDER_PRESSURE:
                turnover["cause"] = "defender_pressure"
            results["turnovers"].append(turnover)
        if prev_phase == GAME_PHASE_AWAITING_INBOUND:
            inbounder = _as_int(_field0(prev_state, "inbound_player"))
            inbound_team = _as_int(_field0(prev_state, "inbound_team"))
            results["inbounds"].append(
                {
                    "inbounder": inbounder if inbounder >= 0 else None,
                    "team": "team_a" if inbound_team == TEAM_A else "team_b",
                    "completed": bool(_as_bool(out.completed_pass[0]) and next_phase == GAME_PHASE_LIVE),
                    "steps_remaining": _as_int(_field0(next_state, "inbound_steps_remaining")),
                }
            )
        if prev_phase == GAME_PHASE_AWAITING_CHECK:
            check_team = _as_int(_field0(prev_state, "check_team"))
            pickup_player = _as_int(_field0(next_state, "ball_holder"))
            results["checks"].append(
                {
                    "team": "team_a" if check_team == TEAM_A else "team_b",
                    "completed": _as_bool(out.check_pickup[0]),
                    "violation": _as_bool(out.check_violation[0]),
                    "defense_space_violation": _as_bool(
                        out.check_space_defense_violation[0]
                    ),
                    "pickup_player": pickup_player
                    if _as_bool(out.check_pickup[0]) and pickup_player >= 0
                    else None,
                    "pickup_steps": _as_int(out.check_pickup_steps[0])
                    if _as_bool(out.check_pickup[0])
                    else None,
                    "steps_remaining": _as_int(
                        _field0(next_state, "check_steps_remaining")
                    ),
                }
            )
        if prev_phase == GAME_PHASE_CHECK_SETUP:
            check_team = _as_int(_field0(prev_state, "check_team"))
            results["checks"].append(
                {
                    "team": "team_a" if check_team == TEAM_A else "team_b",
                    "setup": True,
                    "defense_space_violation": _as_bool(
                        out.check_space_defense_violation[0]
                    ),
                    "setup_steps_remaining": _as_int(
                        _field0(next_state, "check_setup_steps_remaining")
                    ),
                }
            )
        if _as_bool(getattr(out, "possession_ended", np.asarray([0]))[0]):
            reason = _as_int(out.possession_end_reason[0])
            reason_map = {
                POSSESSION_END_MADE_BASKET: "made_basket",
                POSSESSION_END_DEFENSIVE_REBOUND: "defensive_rebound",
                POSSESSION_END_TURNOVER: "turnover",
                POSSESSION_END_DEFENSIVE_VIOLATION: "defensive_violation",
                POSSESSION_END_INBOUND_VIOLATION: "inbound_violation",
                POSSESSION_END_CHECK_VIOLATION: "check_violation",
            }
            results["possession_events"].append(
                {
                    "reason": reason_map.get(reason, "possession_end"),
                    "completed_possessions": _as_int(_field0(next_state, "completed_possessions")),
                    "team_a_completed_possessions": _as_int(
                        _field0(next_state, "team_a_completed_possessions")
                    ),
                    "team_b_completed_possessions": _as_int(
                        _field0(next_state, "team_b_completed_possessions")
                    ),
                    "next_offense_team": "team_a"
                    if _as_int(_field0(next_state, "offense_team")) == TEAM_A
                    else "team_b",
                    "awaiting_inbound": bool(next_phase == GAME_PHASE_AWAITING_INBOUND),
                    "awaiting_check": bool(next_phase == GAME_PHASE_AWAITING_CHECK),
                }
            )
        if _as_bool(getattr(out, "clearance_event", np.asarray([0]))[0]):
            results["clearance"] = {
                "achieved": True,
                "elapsed_steps": _as_int(out.clearance_elapsed_steps[0]),
            }
        if _as_bool(out.offensive_three_seconds[0]):
            player = _as_int(out.turnover_player[0])
            results["offensive_lane_violations"].append(
                {
                    "player_id": player,
                    "position": tuple(int(v) for v in prev_positions[max(0, player)].tolist()) if player >= 0 else None,
                }
            )
        if _as_bool(out.defensive_lane_violation[0]):
            player = _as_int(out.defensive_lane_violation_player[0])
            results["defensive_lane_violations"].append(
                {
                    "player_id": player,
                    "position": tuple(int(v) for v in prev_positions[max(0, player)].tolist()) if player >= 0 else None,
                }
            )
        return results

    def _reward_reason(self, *, defense: bool = False) -> str:
        results = self.last_action_results
        if results.get("rebounds"):
            rebound = results["rebounds"][0]
            if rebound.get("offensive"):
                return "Off Reb" if not defense else "Opp Off Reb"
            if rebound.get("defensive"):
                return "Def Reb" if defense else "Opp Def Reb"
        if results.get("shots"):
            shot = next(iter(results["shots"].values()))
            return "Opp Shot" if defense else ("Shot Make" if shot.get("success") else "Shot Miss")
        if results.get("passes"):
            return "Opp Pass" if defense else "Pass"
        if results.get("turnovers"):
            return "Forced TO" if defense else "TO"
        if results.get("defensive_lane_violations"):
            return "Lane Violation"
        return "None"

    def _append_shot_log_if_needed(self, game_state: Any) -> None:
        for raw_pid, shot in (self.last_action_results.get("shots") or {}).items():
            pid = int(raw_pid)
            game_state.shot_log.append(
                {
                    "step": int(len(game_state.reward_history)),
                    "player_id": pid,
                    "distance": int(shot.get("distance", 0)),
                    "probability": float(shot.get("probability", 0.0)),
                    "success": bool(shot.get("success", False)),
                    "is_three": bool(shot.get("is_three", False)),
                    "is_dunk": bool(shot.get("is_dunk", False)),
                    "blocked": bool(shot.get("blocked", False)),
                    "blocker_id": shot.get("blocker_id"),
                    "conditional_probability": shot.get("conditional_probability"),
                    "block_probability": shot.get("block_probability"),
                    "rng": float(shot.get("rng", -1.0)),
                    "base_probability": float(shot.get("base_probability", -1.0)),
                    "pressure_multiplier": float(shot.get("pressure_multiplier", -1.0)),
                    "expected_points": float(shot.get("expected_points", 0.0)),
                    "shooter_fg_pct": float(shot.get("probability", 0.0)),
                    "assist_potential": bool(shot.get("assist_potential", False)),
                    "assist_full": bool(shot.get("assist_full", False)),
                    "assist_passer_id": shot.get("assist_passer_id"),
                }
            )

    def _actions_taken_payload(self, full_actions: np.ndarray, action_meta: dict[int, dict[str, Any]]):
        names = [action.name for action in ActionType]
        actions_taken = {}
        actions_taken_meta = {}
        for pid, action_idx in enumerate(full_actions.tolist()):
            name = names[int(action_idx)] if 0 <= int(action_idx) < len(names) else "UNKNOWN"
            actions_taken[str(pid)] = name
            if str(name).startswith("PASS"):
                pass_entry = self.last_action_results.get("passes", {}).get(str(pid), {})
                target = action_meta.get(pid, {}).get("target")
                if target is None:
                    target = pass_entry.get("intended_target", pass_entry.get("target"))
                if target is None:
                    for turnover in self.last_action_results.get("turnovers", []):
                        if turnover.get("player_id") == pid:
                            target = turnover.get("intended_target", turnover.get("pass_target"))
                            break
                actions_taken_meta[str(pid)] = {"type": "PASS", "target": target} if target is not None else {"type": "PASS"}
            else:
                actions_taken_meta[str(pid)] = {"type": name}
        return actions_taken, actions_taken_meta

    def _attention_payload_from_weights(self, weights: np.ndarray | None, team_is_a: bool):
        if weights is None:
            return None
        observer_is_offense = self._team_is_current_offense(team_is_a)
        offense_ids = set(self._active_team_ids(offense=True))
        defense_ids = set(self._active_team_ids(offense=False))
        labels = []
        for pid in range(self.n_players):
            if pid in offense_ids:
                labels.append(f"O{pid}")
            elif pid in defense_ids:
                labels.append(f"D{pid}")
            else:
                labels.append(f"P{pid}")
        cls_count = int(getattr(self.raw_model.spec, "attention_num_cls_tokens", 0) or 0)
        cls_labels = []
        if cls_count >= 1:
            cls_labels.append("CLS_OFF")
        if cls_count >= 2:
            cls_labels.append("CLS_DEF")
        for idx in range(2, cls_count):
            cls_labels.append(f"CLS_{idx + 1}")
        labels.extend(cls_labels)
        if len(labels) != int(weights.shape[-1]):
            labels = [f"T{idx}" for idx in range(int(weights.shape[-1]))]
            cls_labels = []
        if observer_is_offense:
            runtime_intent_index = int(_as_int(_field0(self.state, "intent_index")))
            runtime_intent_active = bool(_as_bool(_field0(self.state, "intent_active")))
            runtime_intent_visible = True
            runtime_intent_gate = runtime_intent_active
        else:
            runtime_intent_active = bool(_as_bool(_field0(self.state, "defense_intent_active")))
            runtime_intent_index = (
                int(_as_int(_field0(self.state, "defense_intent_index")))
                if runtime_intent_active
                else None
            )
            runtime_intent_visible = bool(_as_bool(_field0(self.state, "intent_visible_to_defense")))
            runtime_intent_gate = runtime_intent_active
        return {
            "weights_avg": weights.mean(axis=0).tolist(),
            "weights_heads": weights.tolist(),
            "labels": labels,
            "heads": int(weights.shape[0]),
            "runtime_intent_index": runtime_intent_index,
            "runtime_intent_active": runtime_intent_active,
            "runtime_intent_visible": runtime_intent_visible,
            "runtime_intent_gate": runtime_intent_gate,
            "observer_role": "offense" if observer_is_offense else "defense",
            "cls_labels": cls_labels,
        }

    def _attention_payloads_for_state(self, observer_is_offense: bool) -> dict[str, Any]:
        payloads = {
            "offense": self._last_attention_payloads.get("offense"),
            "defense": self._last_attention_payloads.get("defense"),
        }
        if str(getattr(self.raw_model.spec, "model_type", "")) == "attention":
            if payloads["offense"] is None:
                offense_team_is_a = self._team_is_current_offense(True)
                offense_policy = (
                    self.unified_policy
                    if self._team_is_user(offense_team_is_a)
                    else (self.opponent_policy or self.unified_policy)
                )
                offense_weights = self._team_policy_output(
                    offense_policy,
                    team_is_a=offense_team_is_a,
                    deterministic=True,
                ).attention_weights
                payloads["offense"] = self._attention_payload_from_weights(
                    offense_weights, offense_team_is_a
                )
            if payloads["defense"] is None:
                defense_team_is_a = not self._team_is_current_offense(True)
                defense_policy = (
                    self.unified_policy
                    if self._team_is_user(defense_team_is_a)
                    else (self.opponent_policy or self.unified_policy)
                )
                defense_weights = self._team_policy_output(
                    defense_policy,
                    team_is_a=defense_team_is_a,
                    deterministic=True,
                ).attention_weights
                payloads["defense"] = self._attention_payload_from_weights(
                    defense_weights, defense_team_is_a
                )
        self._last_attention_payloads = payloads
        self._last_attention_payload = payloads["offense"] if observer_is_offense else payloads["defense"]
        player_key = "offense" if self.user_team != Team.DEFENSE else "defense"
        opponent_key = "defense" if player_key == "offense" else "offense"
        return {
            "default": self._last_attention_payload,
            "offense": payloads["offense"],
            "defense": payloads["defense"],
            "player": payloads[player_key],
            "opponent": payloads[opponent_key],
        }

    def _selector_training_params(self, game_state: Any) -> dict[str, Any]:
        params: dict[str, Any] = {}
        game_params = getattr(game_state, "mlflow_training_params", None)
        if isinstance(game_params, dict):
            params.update(game_params)

        selector_policy = self._selector_policy_for_current_offense()
        selector_model = unwrap_inference_model(selector_policy)
        metadata = (
            get_policy_metadata(selector_policy)
            or get_policy_metadata(selector_model)
            or {}
        )
        trainer_config = metadata.get("trainer_config")
        if isinstance(trainer_config, dict):
            for key, value in trainer_config.items():
                params.setdefault(str(key), value)
            # Static selector architecture/runtime flags should come from the
            # loaded checkpoint. MLflow training-param extraction may populate
            # default False values for older/incomplete runs.
            for key in _SELECTOR_METADATA_PRIORITY_KEYS:
                if key in trainer_config:
                    params[key] = trainer_config[key]

        policy_spec = metadata.get("policy_spec")
        if isinstance(policy_spec, dict) and "intent_selector_enabled" in policy_spec:
            params.setdefault(
                "intent_selector_enabled",
                bool(policy_spec.get("intent_selector_enabled")),
            )
        return params

    def _selector_policy_for_current_offense(self) -> Any:
        """Return the loaded policy controlling the active offensive roster."""
        team_a_is_offense = self._team_is_current_offense(True)
        if self._team_is_user(team_a_is_offense):
            return self.unified_policy
        return self.opponent_policy or self.unified_policy

    def _selector_model_for_current_offense(self) -> Any:
        return unwrap_inference_model(self._selector_policy_for_current_offense())

    def _selector_runtime_enabled(self, game_state: Any) -> bool:
        selector_model = self._selector_model_for_current_offense()
        if selector_model is None or not bool(
            getattr(selector_model.spec, "intent_selector_enabled", False)
        ):
            return False
        if not _as_bool(self.static.enable_intent_learning):
            return False
        params = self._selector_training_params(game_state)
        return _coerce_bool(
            _param_lookup(params, "intent_selector_enabled", True),
            default=True,
        )

    def _selector_multiselect_enabled(self, game_state: Any) -> bool:
        if not self._selector_runtime_enabled(game_state):
            return False
        params = self._selector_training_params(game_state)
        return _coerce_bool(
            _param_lookup(params, "intent_selector_multiselect_enabled", False),
            default=False,
        )

    def _selector_config_alpha_eps(self, game_state: Any) -> tuple[float, float]:
        params = self._selector_training_params(game_state)
        alpha = _coerce_float(
            _param_lookup(
                params,
                "intent_selector_alpha_current",
                _param_lookup(
                    params,
                    "intent_selector_alpha_end",
                    _param_lookup(params, "selector_alpha", 1.0),
                ),
            ),
            default=1.0,
        )
        eps = _coerce_float(
            _param_lookup(
                params,
                "intent_selector_eps_current",
                _param_lookup(
                    params,
                    "intent_selector_eps_end",
                    _param_lookup(params, "selector_eps", 0.0),
                ),
            ),
            default=0.0,
        )
        return float(np.clip(alpha, 0.0, 1.0)), float(np.clip(eps, 0.0, 1.0))

    def _selector_force_learned_runtime(self, game_state: Any) -> bool:
        params = self._selector_training_params(game_state)
        return _coerce_bool(
            _param_lookup(params, "intent_selector_force_learned_runtime", True),
            default=True,
        )

    def _selector_alpha_eps(self, game_state: Any) -> tuple[float, float]:
        alpha, eps = self._selector_config_alpha_eps(game_state)
        if self._selector_runtime_enabled(game_state) and self._selector_force_learned_runtime(game_state):
            alpha = 1.0
        return float(alpha), float(eps)

    def _selector_forward(self):
        selector_model = self._selector_model_for_current_offense()
        if selector_model is None or not bool(
            getattr(selector_model.spec, "intent_selector_enabled", False)
        ):
            return None
        offense_team_is_a = self._team_is_current_offense(True)
        role_flag = self._role_flag_for_team(offense_team_is_a)
        flat_obs = build_policy_observation_batch_with_role_flag(
            self.static,
            self.state,
            role_flag,
            self.jnp,
            model_type=str(selector_model.spec.model_type),
            rebound_win_prob_features=bool(
                getattr(selector_model.spec, "rebound_win_prob_features", False)
            ),
            rebound_target_observation_features=bool(
                getattr(selector_model.spec, "rebound_target_observation_features", True)
            ),
            multi_possession_features=bool(
                getattr(selector_model.spec, "multi_possession_features", False)
            ),
            shooting_skill_features=int(getattr(selector_model.spec, 'observation_schema_version', 1)) >= 7,
            team_clearance_features=(
                int(getattr(selector_model.spec, "observation_schema_version", 1)) >= 6
            ),
            check_clearance_features=(
                int(getattr(selector_model.spec, "observation_schema_version", 1)) >= 5
            ),
        )
        flat_obs = _adapt_policy_observation_to_spec(
            flat_obs,
            self.static,
            selector_model.spec,
            self.jnp,
        )
        batch_size = flat_obs.shape[0]
        neutral_context = {
            "intent_index": self.jnp.zeros((batch_size,), dtype=self.jnp.int32),
            "intent_gate": self.jnp.zeros((batch_size,), dtype=self.jnp.float32),
        }
        from basketworld_jax.models import actor_critic_forward

        forward_out = actor_critic_forward(
            selector_model.params,
            flat_obs,
            selector_model.spec,
            self.jnp,
            intent_context=neutral_context,
        )
        return forward_out

    def _selector_distribution(self, game_state: Any) -> dict[str, Any] | None:
        forward_out = self._selector_forward()
        if forward_out is None:
            return None
        logits_device = forward_out["selector_logits"][0]
        values_device = forward_out["selector_values"][0:1]
        raw_probs_device = self.jax.nn.softmax(logits_device, axis=-1)
        alpha, eps = self._selector_alpha_eps(game_state)
        selector_model = self._selector_model_for_current_offense()
        num_intents = int(
            max(1, getattr(selector_model.spec, "num_intents", logits_device.shape[-1]))
        )
        uniform_device = self.jnp.full_like(raw_probs_device, 1.0 / float(num_intents))
        mixed_probs_device = ((1.0 - eps) * raw_probs_device) + (eps * uniform_device)
        deployed_probs_device = (alpha * mixed_probs_device) + ((1.0 - alpha) * uniform_device)
        return {
            "logits_device": logits_device,
            "mixed_probs_device": mixed_probs_device,
            "logits": np.asarray(self.jax.device_get(logits_device), dtype=np.float32),
            "raw_probs": np.asarray(self.jax.device_get(raw_probs_device), dtype=np.float32),
            "mixed_probs": np.asarray(self.jax.device_get(mixed_probs_device), dtype=np.float32),
            "deployed_probs": np.asarray(self.jax.device_get(deployed_probs_device), dtype=np.float32),
            "alpha": float(alpha),
            "eps": float(eps),
            "value": float(np.asarray(self.jax.device_get(values_device), dtype=np.float32).reshape(-1)[0]),
            "num_intents": int(num_intents),
        }

    def _sample_selector_intent(self, game_state: Any) -> dict[str, Any] | None:
        dist = self._selector_distribution(game_state)
        if dist is None:
            return None
        sample_key, alpha_key, fallback_key = self.jax.random.split(self._next_key(), 3)
        alpha_used = bool(
            float(self.jax.device_get(self.jax.random.uniform(alpha_key, shape=()))) < float(dist["alpha"])
        )
        if alpha_used:
            log_probs = self.jnp.log(self.jnp.maximum(dist["mixed_probs_device"], 1.0e-8))
            intent_index = int(self.jax.device_get(self.jax.random.categorical(sample_key, log_probs, axis=-1)))
        else:
            intent_index = int(
                self.jax.device_get(
                    self.jax.random.randint(
                        fallback_key,
                        shape=(),
                        minval=0,
                        maxval=int(dist["num_intents"]),
                        dtype=self.jnp.int32,
                    )
                )
            )
        return {
            "intent_index": int(intent_index),
            "used_selector": bool(alpha_used),
            "alpha": float(dist["alpha"]),
            "eps": float(dist["eps"]),
            "value": float(dist["value"]),
        }

    def _selector_boundary_reason(self, game_state: Any) -> str | None:
        if not self._selector_runtime_enabled(game_state):
            return None
        alpha, _ = self._selector_alpha_eps(game_state)
        multiselect_enabled = self._selector_multiselect_enabled(game_state)
        if alpha <= 0.0 and not multiselect_enabled:
            return None
        age = _as_int(_field0(self.state, "intent_age"))
        if not _as_bool(_field0(self.state, "intent_active")):
            return None
        live_phase = _as_int(_field0(self.state, "game_phase")) == GAME_PHASE_LIVE
        # Match the compiled training rollout: the kernel initializes a fresh
        # provisional intent at every possession boundary. The selector must
        # replace it on the first live action tick, after any inbound/check
        # dead-ball phase has completed.
        if live_phase and age == 0 and _as_int(_field0(self.state, "step_count")) > 0:
            return "possession_start"
        if not multiselect_enabled:
            return None
        if not live_phase:
            return None
        remaining = _as_int(_field0(self.state, "intent_commitment_remaining"))
        if age > 0 and remaining <= 0:
            return "commitment_timeout"
        params = self._selector_training_params(game_state)
        min_play_steps = max(
            1,
            _coerce_int(_param_lookup(params, "intent_selector_min_play_steps", 3), default=3),
        )
        if bool(self._last_completed_pass_boundary) and age >= min_play_steps:
            return "completed_pass"
        if bool(self._last_offensive_rebound_boundary) and age >= min_play_steps:
            return "offensive_rebound"
        return None

    def _maybe_apply_selector_boundary(self, game_state: Any) -> dict[str, Any] | None:
        reason = self._selector_boundary_reason(game_state)
        if reason is None:
            return None
        previous_intent = _as_int(_field0(self.state, "intent_index"))
        selection = self._sample_selector_intent(game_state)
        if selection is None:
            return None
        commitment_steps = max(1, _as_int(self.static.intent_commitment_steps))
        self.set_offense_intent_state(
            active=True,
            intent_index=int(selection["intent_index"]),
            intent_age=0,
            intent_commitment_remaining=commitment_steps,
            game_state=game_state,
        )
        game_state.selector_segment_index = int(getattr(game_state, "selector_segment_index", 0) or 0) + 1
        game_state.selector_last_boundary_reason = str(reason)
        self._last_completed_pass_boundary = False
        self._last_offensive_rebound_boundary = False
        self._last_selector_transition = {
            "reason": str(reason),
            "previous_intent_index": int(previous_intent),
            "intent_index": int(selection["intent_index"]),
            "changed_intent": int(selection["intent_index"]) != int(previous_intent),
            "used_selector": bool(selection.get("used_selector", False)),
            "source": "learned_selector" if bool(selection.get("used_selector", False)) else "uniform_fallback",
            "alpha": float(selection.get("alpha", 0.0)),
            "eps": float(selection.get("eps", 0.0)),
            "value": selection.get("value"),
        }
        return dict(self._last_selector_transition)

    def _selector_debug_payload(
        self,
        game_state: Any,
        selector_prefs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        params = self._selector_training_params(game_state)
        alpha, eps = self._selector_alpha_eps(game_state)
        training_alpha, training_eps = self._selector_config_alpha_eps(game_state)
        min_play_steps = max(
            1,
            _coerce_int(_param_lookup(params, "intent_selector_min_play_steps", 3), default=3),
        )
        intent_age = _as_int(_field0(self.state, "intent_age"))
        last_completed_pass_boundary = bool(self._last_completed_pass_boundary)
        last_offensive_rebound_boundary = bool(self._last_offensive_rebound_boundary)
        completed_pass_min_steps_remaining = max(0, int(min_play_steps) - int(intent_age))
        completed_pass_min_steps_met = (
            last_completed_pass_boundary and completed_pass_min_steps_remaining == 0
        )
        current_intent = _as_int(_field0(self.state, "intent_index"))
        current_probs = None
        current_rank = None
        rows = list((selector_prefs or {}).get("intent_probs") or [])
        ranked = sorted(rows, key=lambda row: float(row.get("deployed_prob", row.get("prob", 0.0))), reverse=True)
        for rank_idx, row in enumerate(ranked, start=1):
            if int(row.get("intent_index", -1)) == int(current_intent):
                current_rank = rank_idx
                current_probs = {
                    "raw_prob": float(row.get("raw_prob", 0.0)),
                    "mixed_prob": float(row.get("mixed_prob", 0.0)),
                    "deployed_prob": float(row.get("deployed_prob", row.get("prob", 0.0))),
                    "rank_deployed": int(rank_idx),
                    "play_name": row.get("play_name"),
                }
                break
        runtime_enabled = self._selector_runtime_enabled(game_state)
        selector_model = self._selector_model_for_current_offense()
        last_transition = copy.deepcopy(self._last_selector_transition)
        return {
            "runtime_enabled": bool(runtime_enabled),
            "model_selector_enabled": bool(
                selector_model is not None
                and getattr(selector_model.spec, "intent_selector_enabled", False)
            ),
            "env_intent_learning_enabled": bool(_as_bool(self.static.enable_intent_learning)),
            "training_selector_enabled": bool(
                _coerce_bool(_param_lookup(params, "intent_selector_enabled", True), default=True)
            ),
            "multiselect_enabled": bool(self._selector_multiselect_enabled(game_state)),
            "alpha_current": float(alpha),
            "eps_current": float(eps),
            "training_alpha_current": float(training_alpha),
            "training_eps_current": float(training_eps),
            "force_learned_runtime": bool(self._selector_force_learned_runtime(game_state)),
            "min_play_steps": int(min_play_steps),
            "commitment_steps": int(max(1, _as_int(self.static.intent_commitment_steps))),
            "eligible_boundary_reason": self._selector_boundary_reason(game_state),
            "last_completed_pass_boundary": bool(last_completed_pass_boundary),
            "last_offensive_rebound_boundary": bool(last_offensive_rebound_boundary),
            "completed_pass_min_steps_met": bool(completed_pass_min_steps_met),
            "completed_pass_min_steps_remaining": int(completed_pass_min_steps_remaining),
            "last_transition": last_transition,
            "last_transition_source": (
                None
                if not isinstance(last_transition, dict)
                else str(last_transition.get("source") or "")
            ),
            "current_play_probabilities": current_probs,
            "current_play_rank_deployed": current_rank,
        }

    def _selector_preferences(self, game_state: Any) -> dict[str, Any] | None:
        dist = self._selector_distribution(game_state)
        if dist is None:
            return None
        logits = dist["logits"]
        play_map = self._play_name_map(game_state)
        rows = []
        for idx, prob in enumerate(dist["deployed_probs"].tolist()):
            rows.append(
                {
                    "intent_index": int(idx),
                    "prob": float(prob),
                    "raw_prob": float(dist["raw_probs"][idx]),
                    "mixed_prob": float(dist["mixed_probs"][idx]),
                    "deployed_prob": float(prob),
                    "logit": float(logits[idx]),
                    "play_name": lookup_play_name(play_map, idx),
                }
            )
        rows.sort(key=lambda item: item["prob"], reverse=True)
        return {
            "current_intent_index": int(_as_int(_field0(self.state, "intent_index"))),
            "current_play_name": lookup_play_name(play_map, _as_int(_field0(self.state, "intent_index"))),
            "intent_probs": rows,
            "play_name_map": play_map,
            "alpha_current": float(dist["alpha"]),
            "eps_current": float(dist["eps"]),
            "selection_mode": "learned_sample_runtime" if self._selector_force_learned_runtime(game_state) else "learned_sample",
            "segment_index": int(_as_int(_field0(self.state, "intent_age"))),
            "value_estimate": float(dist["value"]),
        }

    def _play_name_map(self, game_state: Any) -> dict[str, str]:
        selector_policy = self._selector_policy_for_current_offense()
        selector_model = unwrap_inference_model(selector_policy)
        count = int(getattr(selector_model.spec, "num_intents", 0) or 0)
        metadata = get_policy_metadata(selector_policy) or get_policy_metadata(selector_model)
        return _coerce_play_name_map(metadata, count)

    def _counterfactual_snapshot_summary(self, game_state: Any) -> dict[str, Any]:
        snapshot = getattr(game_state, "counterfactual_snapshot", None)
        metadata = snapshot.get("metadata", {}) if isinstance(snapshot, dict) else {}
        return {
            "available": bool(snapshot),
            "captured_step": metadata.get("captured_step"),
            "shot_clock": metadata.get("shot_clock"),
            "ball_holder": metadata.get("ball_holder"),
            "intent_active": metadata.get("intent_active"),
            "intent_index": metadata.get("intent_index"),
            "intent_age": metadata.get("intent_age"),
            "captured_at": metadata.get("captured_at"),
        }

    def _capture_turn_start(self, game_state: Any) -> None:
        game_state.turn_start_positions = [tuple(pos) for pos in self.positions]
        game_state.turn_start_ball_holder = self.ball_holder
        game_state.turn_start_shot_clock = self.shot_clock

    def _clearance_zone_cells(self) -> list[list[int]]:
        if self._clearance_zone_cells_cache is None:
            coords, eligible = self.jax.device_get(
                (self.static.cell_coords, self.static.clearance_by_cell)
            )
            self._clearance_zone_cells_cache = tuple(
                (int(q), int(r))
                for (q, r), is_eligible in zip(
                    np.asarray(coords, dtype=np.int32).tolist(),
                    np.asarray(eligible, dtype=np.bool_).tolist(),
                )
                if is_eligible
            )
        return [[q, r] for q, r in self._clearance_zone_cells_cache]

    def _fast_episode_metadata(self, game_state: Any) -> dict[str, Any]:
        """Return immutable episode metadata, computed once per Fast Mode run."""
        if self._fast_episode_metadata_cache is not None:
            return self._fast_episode_metadata_cache

        skill_host = self.jax.device_get(
            {
                "layup_pct": _field0(self.state, "layup_pct"),
                "three_pt_pct": _field0(self.state, "three_pt_pct"),
                "dunk_pct": _field0(self.state, "dunk_pct"),
                "rebound_skill": _field0(self.state, "rebound_skill"),
                "rebound_skill_specialist": _field0(
                    self.state,
                    "rebound_skill_specialist",
                ),
                "pressure_skill": _field0(self.state, "pressure_skill"),
                "steal_skill": _field0(self.state, "steal_skill"),
                "ball_handling_skill": _field0(self.state, "ball_handling_skill"),
                "passing_skill": _field0(self.state, "passing_skill"),
                "shot_contest_skill": _field0(
                    self.state, "shot_contest_skill"
                ),
            }
        )
        layup_pct = np.asarray(skill_host["layup_pct"], dtype=np.float32).reshape(-1)
        three_pt_pct = np.asarray(
            skill_host["three_pt_pct"],
            dtype=np.float32,
        ).reshape(-1)
        dunk_pct = np.asarray(skill_host["dunk_pct"], dtype=np.float32).reshape(-1)
        rebound_skill = np.asarray(
            skill_host["rebound_skill"],
            dtype=np.float32,
        ).reshape(-1)
        rebound_specialist = np.asarray(
            skill_host["rebound_skill_specialist"],
            dtype=np.float32,
        ).reshape(-1)
        pressure_skill = np.asarray(skill_host["pressure_skill"], dtype=np.float32).reshape(-1)
        steal_skill = np.asarray(skill_host["steal_skill"], dtype=np.float32).reshape(-1)
        ball_handling_skill = np.asarray(skill_host["ball_handling_skill"], dtype=np.float32).reshape(-1)
        passing_skill = np.asarray(skill_host["passing_skill"], dtype=np.float32).reshape(-1)
        shot_contest_skill = np.asarray(
            skill_host["shot_contest_skill"], dtype=np.float32
        ).reshape(-1)

        def _team_skills(ids: list[int]) -> dict[str, list[float]]:
            return {
                "layup": [float(layup_pct[pid]) for pid in ids],
                "three_pt": [float(three_pt_pct[pid]) for pid in ids],
                "dunk": [float(dunk_pct[pid]) for pid in ids],
            }

        shot_params = {
            "layup_pct": float(self.environment.layup_pct or 0.0),
            "three_pt_pct": float(self.environment.three_pt_pct or 0.0),
            "three_pt_extra_hex_decay": float(
                self.environment.three_pt_extra_hex_decay or 0.05
            ),
            "dunk_pct": float(self.environment.dunk_pct or 0.0),
            "layup_std": float(self.environment.layup_std or 0.0),
            "three_pt_std": float(self.environment.three_pt_std or 0.0),
            "dunk_std": float(self.environment.dunk_std or 0.0),
            "allow_dunks": bool(self.environment.allow_dunks),
            "prefer_higher_percentage_shot": bool(self.environment.prefer_higher_percentage_shot),
        }
        rebound_runtime = {
            "enabled": bool(getattr(self.environment, "enable_rebounds", False)),
            "kernel_enabled": _as_bool(self.static.enable_rebounds),
            "table_model_dir": str(
                getattr(self.environment, "rebound_table_model_dir", "") or ""
            ),
            "target_temperature": float(
                getattr(self.environment, "rebound_target_temperature", 1.0)
            ),
            "target_uniform_mix": float(
                getattr(self.environment, "rebound_target_uniform_mix", 0.0)
            ),
            "winner_distance_weight": float(
                getattr(self.environment, "rebound_winner_distance_weight", 1.0)
            ),
            "basket_position_weight": _float_from_static_field(
                self.static,
                "rebound_basket_position_weight",
                0.0,
            ),
            "winner_temperature": float(
                getattr(self.environment, "rebound_winner_temperature", 1.0)
            ),
            "skill_std": float(
                getattr(self.environment, "rebound_skill_std", 0.0)
            ),
            "skill_sampling_mode": _rebound_skill_sampling_mode_from_static(
                self.static
            ),
            "skill_high": _float_from_static_field(
                self.static,
                "rebound_skill_high",
                1.0,
            ),
            "skill_low": _float_from_static_field(
                self.static,
                "rebound_skill_low",
                -0.25,
            ),
            "skill_weight": float(
                getattr(self.environment, "rebound_skill_weight", 0.0)
            ),
            "contest_mode": _rebound_contest_mode_from_static(self.static),
            "contest_radius": _int_from_static_field(
                self.static,
                "rebound_contest_radius",
                1,
            ),
            "obs_top_n_targets": _int_from_static_field(
                self.static,
                "rebound_obs_top_n_targets",
                0,
            ),
            "offensive_rebound_shot_clock_reset": int(
                getattr(self.environment, "offensive_rebound_shot_clock_reset", 14)
            ),
            "terminal_reward_mode": str(
                getattr(
                    self.environment,
                    "rebound_terminal_reward_mode",
                    "actual_points",
                )
                or "actual_points"
            ),
            "reward_redistribution_enabled": _as_bool(
                self.static.enable_rebound_reward_redistribution
            ),
            "offensive_rebound_reward_advance": _float_from_static_field(
                self.static,
                "offensive_rebound_reward_advance",
                0.4,
            ),
            "reward_once_per_possession": _as_bool(
                self.static.rebound_reward_once_per_possession
            ),
            "target_table_shape": [
                int(v) for v in self.static.rebound_target_probs.shape
            ],
        }
        policy = getattr(game_state, "unified_policy", None)
        opponent = getattr(game_state, "defense_policy", None)
        policy_metadata = get_policy_metadata(policy) or {}
        opponent_metadata = get_policy_metadata(opponent) or {}
        training_params = copy.deepcopy(
            getattr(game_state, "mlflow_training_params", None)
        )
        mlflow_env_defaults = copy.deepcopy(
            getattr(game_state, "mlflow_env_optional_defaults", {}) or {}
        )
        self._fast_episode_metadata_cache = {
            "league_rosters": copy.deepcopy(self.league_roster_identity),
            "episode_parameters": {
                "required_environment": copy.deepcopy(self.required_params),
                "environment": copy.deepcopy(self.env_params),
                "mlflow_environment_defaults": mlflow_env_defaults,
                "training": training_params,
                "shot": copy.deepcopy(shot_params),
                "rebound": copy.deepcopy(rebound_runtime),
            },
            "player_shooting_skills": {
                str(pid): {
                    "layup": float(layup_pct[pid]),
                    "three_pt": float(three_pt_pct[pid]),
                    "dunk": float(dunk_pct[pid]),
                }
                for pid in range(self.n_players)
            },
            "team_a_shooting_pct_by_player": _team_skills(self._team_ids(True)),
            "team_b_shooting_pct_by_player": _team_skills(self._team_ids(False)),
            "offense_shooting_pct_sampled": copy.deepcopy(
                getattr(game_state, "sampled_offense_skills", None) or {}
            ),
            "player_rebound_skills": {
                str(pid): float(rebound_skill[pid])
                for pid in range(self.n_players)
            },
            "player_rebound_skill_specialists": {
                str(pid): bool(rebound_specialist[pid] > 0.0)
                for pid in range(self.n_players)
            },
            "player_episode_skills": self._episode_skill_payload(),
            "player_skill_distributions": self._appearance_skill_distributions(),
            "shot_defense_parameters": shot_defense_values(self.environment_config),
            "shot_params": shot_params,
            "rebound_runtime": rebound_runtime,
            "training_params": training_params,
            "mlflow_env_defaults": mlflow_env_defaults,
            "model_backend": get_policy_backend_kind(policy),
            "model_capabilities": copy.deepcopy(get_policy_capabilities(policy)),
            "model_metadata": copy.deepcopy(policy_metadata),
            "opponent_model_backend": get_policy_backend_kind(opponent),
            "opponent_model_capabilities": copy.deepcopy(
                get_policy_capabilities(opponent)
            ),
            "opponent_model_metadata": copy.deepcopy(opponent_metadata),
            "run_id": getattr(game_state, "run_id", None),
            "run_name": getattr(game_state, "run_name", None),
            "model_codename": policy_metadata.get("model_codename"),
            "unified_policy_name": getattr(game_state, "unified_policy_key", None),
            "opponent_unified_policy_name": getattr(
                game_state,
                "opponent_unified_policy_key",
                None,
            ),
            "start_template_library": copy.deepcopy(
                getattr(game_state, "mlflow_start_template_library", None)
            ),
            "start_template_library_source": getattr(
                game_state,
                "start_template_library_source",
                None,
            ),
            "start_template_library_path": getattr(
                game_state,
                "start_template_library_path",
                None,
            ),
        }
        return self._fast_episode_metadata_cache

    def _team_clearance_fields(self, host=None) -> dict[str, Any]:
        if host is None:
            host = self.jax.device_get(
                {
                    name: _field0(self.state, name)
                    for name in (
                        "offense_clearance",
                        "offense_team",
                        "clearance_achieved",
                        "game_phase",
                    )
                }
            )
        enabled = bool(self.environment_config.require_all_offense_clear)
        flags = np.asarray(host["offense_clearance"], dtype=bool).reshape(-1)
        team = int(np.asarray(host["offense_team"]).item())
        ids = np.asarray(
            self.static.offense_ids if team == TEAM_A else self.static.defense_ids
        )
        team_ready = not enabled or bool(np.all(flags[ids]))
        live = int(np.asarray(host["game_phase"]).item()) == GAME_PHASE_LIVE
        return {
            "require_all_offense_clear": enabled,
            "offense_clearance": flags.tolist(),
            "team_clearance_required": enabled and not team_ready,
            "clearance_ready_to_shoot": team_ready
            and bool(np.asarray(host["clearance_achieved"]).item())
            and live,
        }

    def _fast_game_state(
        self,
        game_state: Any,
        *,
        include_state_values: bool = False,
        include_episode_metadata: bool = False,
    ) -> dict[str, Any]:
        """Return only the state needed to animate a live self-play board.

        The development UI normally asks for every inspection surface after
        each step: model probabilities, attention, observation tokens,
        parameter snapshots, and rebound distributions. Those are not needed
        while merely watching an episode, and several trigger extra model
        forwards or large device-to-host transfers. The two scalar team value
        estimates are an intentional exception when requested for the board
        overlay.
        """
        # A compact Fast Mode payload comes from one JAX state snapshot instead
        # of the individual device-to-host reads used by the inspector view.
        uncached_shot_profile = (
            build_shot_profile_batch(self.static, self.state, self.jnp)
            if self._fast_shot_probability is None or self._fast_ep_by_player is None
            else None
        )
        device_values: dict[str, Any] = {
            "positions": _field0(self.state, "positions"),
            "ball_holder": _field0(self.state, "ball_holder"),
            "shot_clock": _field0(self.state, "shot_clock"),
            "episode_end_mode": _field0(self.state, "episode_end_mode"),
            "game_clock_remaining": _field0(self.state, "game_clock_remaining"),
            "elapsed_game_clock_seconds": _field0(
                self.state, "elapsed_game_clock_seconds"
            ),
            "period_elapsed_game_clock_seconds": _field0(
                self.state, "period_elapsed_game_clock_seconds"
            ),
            "episode_ended": _field0(self.state, "episode_ended"),
            "offense_team": _field0(self.state, "offense_team"),
            "team_a_score": _field0(self.state, "team_a_score"),
            "team_b_score": _field0(self.state, "team_b_score"),
            "completed_possessions": _field0(self.state, "completed_possessions"),
            "team_a_completed_possessions": _field0(
                self.state, "team_a_completed_possessions"
            ),
            "team_b_completed_possessions": _field0(
                self.state, "team_b_completed_possessions"
            ),
            "episode_possession_limit": _field0(
                self.state, "episode_possession_limit"
            ),
            "episode_overtime_round_cap": _field0(
                self.state, "episode_overtime_round_cap"
            ),
            "overtime_round": _field0(self.state, "overtime_round"),
            "overtime_possessions_completed": _field0(
                self.state, "overtime_possessions_completed"
            ),
            "overtime_starting_team": _field0(self.state, "overtime_starting_team"),
            "starting_offense_team": _field0(self.state, "starting_offense_team"),
            "game_phase": _field0(self.state, "game_phase"),
            "inbound_player": _field0(self.state, "inbound_player"),
            "inbound_team": _field0(self.state, "inbound_team"),
            "inbound_reason": _field0(self.state, "inbound_reason"),
            "inbound_steps_remaining": _field0(self.state, "inbound_steps_remaining"),
            "check_team": _field0(self.state, "check_team"),
            "check_ball_position": _field0(self.state, "check_ball_position"),
            "check_setup_steps_remaining": _field0(
                self.state, "check_setup_steps_remaining"
            ),
            "check_steps_remaining": _field0(self.state, "check_steps_remaining"),
            "clearance_achieved": _field0(self.state, "clearance_achieved"),
            "offense_clearance": _field0(self.state, "offense_clearance"),
            "offense_lane_steps": _field0(self.state, "offense_lane_steps"),
            "defense_lane_steps": _field0(self.state, "defense_lane_steps"),
            # Play-call state is only a handful of scalars. Keep it in the
            # compact payload so Fast Mode can show live selector changes
            # without restoring policy probabilities or inspector tensors.
            "intent_active": _field0(self.state, "intent_active"),
            "intent_index": _field0(self.state, "intent_index"),
            "intent_age": _field0(self.state, "intent_age"),
            "intent_commitment_remaining": _field0(
                self.state,
                "intent_commitment_remaining",
            ),
            # This is a live board value, not episode metadata.  It changes as
            # players move between shot locations or gain/lose defender
            # pressure, so Fast Mode must refresh it on every step.
            "ep_by_player": (
                self._fast_ep_by_player[0]
                if self._fast_ep_by_player is not None
                else uncached_shot_profile["expected_points"][0]
            ),
            "shot_probability_by_player": (
                self._fast_shot_probability[0]
                if self._fast_shot_probability is not None
                else uncached_shot_profile["probability"][0]
            ),
        }
        if self._fast_action_mask is not None:
            device_values["action_mask"] = self._fast_action_mask[0]
        host = self.jax.device_get(device_values)
        positions = [
            (int(q), int(r))
            for q, r in np.asarray(host["positions"], dtype=np.int32).tolist()
        ]
        raw_ball_holder = int(np.asarray(host["ball_holder"]).reshape(-1)[0])
        ball_holder = raw_ball_holder if raw_ball_holder >= 0 else None
        action_mask = (
            np.asarray(host["action_mask"], dtype=np.int8)
            if "action_mask" in host
            else self.action_mask()
        )
        team_a_is_offense = int(np.asarray(host["offense_team"]).reshape(-1)[0]) == TEAM_A
        team_a_ids = self._team_ids(True)
        team_b_ids = self._team_ids(False)
        active_offense_ids = team_a_ids if team_a_is_offense else team_b_ids
        active_defense_ids = team_b_ids if team_a_is_offense else team_a_ids
        user_team_is_a = self.user_team_is_a
        user_ids = team_a_ids if user_team_is_a else team_b_ids
        ai_ids = team_b_ids if user_team_is_a else team_a_ids
        team_a_score = float(np.asarray(host["team_a_score"]).reshape(-1)[0])
        team_b_score = float(np.asarray(host["team_b_score"]).reshape(-1)[0])
        inbound_player = int(np.asarray(host["inbound_player"]).reshape(-1)[0])
        inbound_team = int(np.asarray(host["inbound_team"]).reshape(-1)[0])
        inbound_reason_code = int(np.asarray(host["inbound_reason"]).reshape(-1)[0])
        completed_possessions = int(np.asarray(host["completed_possessions"]).reshape(-1)[0])
        team_a_completed_possessions = int(
            np.asarray(host["team_a_completed_possessions"]).reshape(-1)[0]
        )
        team_b_completed_possessions = int(
            np.asarray(host["team_b_completed_possessions"]).reshape(-1)[0]
        )
        user_completed_possessions = (
            team_a_completed_possessions
            if user_team_is_a
            else team_b_completed_possessions
        )
        ai_completed_possessions = (
            team_b_completed_possessions
            if user_team_is_a
            else team_a_completed_possessions
        )
        game_phase = int(np.asarray(host["game_phase"]).reshape(-1)[0])
        clock_mode = (
            int(np.asarray(host["episode_end_mode"]).reshape(-1)[0])
            == EPISODE_END_GAME_CLOCK
        )
        clearance_achieved = bool(np.asarray(host["clearance_achieved"]).reshape(-1)[0])
        intent_active = bool(np.asarray(host["intent_active"]).reshape(-1)[0])
        intent_index = int(np.asarray(host["intent_index"]).reshape(-1)[0])
        intent_age = int(np.asarray(host["intent_age"]).reshape(-1)[0])
        intent_commitment_remaining = int(
            np.asarray(host["intent_commitment_remaining"]).reshape(-1)[0]
        )
        overtime_round = int(np.asarray(host["overtime_round"]).reshape(-1)[0])
        overtime_possessions_completed = int(
            np.asarray(host["overtime_possessions_completed"]).reshape(-1)[0]
        )
        overtime_starting_team = int(
            np.asarray(host["overtime_starting_team"]).reshape(-1)[0]
        )
        episode_possession_limit = int(
            np.asarray(host["episode_possession_limit"]).reshape(-1)[0]
        )
        episode_overtime_round_cap = int(
            np.asarray(host["episode_overtime_round_cap"]).reshape(-1)[0]
        )
        clearance_zone_cells = self._clearance_zone_cells()
        play_map = self._play_name_map(game_state)
        inbound_reason_map = {
            POSSESSION_END_MADE_BASKET: "made_basket",
            POSSESSION_END_DEFENSIVE_REBOUND: "defensive_rebound",
            POSSESSION_END_TURNOVER: "turnover",
            POSSESSION_END_DEFENSIVE_VIOLATION: "defensive_violation",
            POSSESSION_END_INBOUND_VIOLATION: "inbound_violation",
            POSSESSION_END_CHECK_VIOLATION: "check_violation",
        }
        inbound_position = (
            [int(v) for v in positions[inbound_player]]
            if 0 <= inbound_player < self.n_players
            else [int(v) for v in np.asarray(self.static.inbound_position).tolist()]
        )
        legal_inbound_entry_positions: list[list[int]] = []
        if 0 <= inbound_player < self.n_players:
            origin = positions[inbound_player]
            directions = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))
            for action_idx, (dq, dr) in enumerate(directions, start=1):
                if action_idx < action_mask.shape[1] and int(action_mask[inbound_player, action_idx]) == 1:
                    legal_inbound_entry_positions.append([int(origin[0] + dq), int(origin[1] + dr)])

        state = {
            "situation": situation_status(self),
            "league_rosters": copy.deepcopy(self.league_roster_identity),
            "fast_mode": True,
            "step_count": _as_int(_field0(self.state, "step_count")),
            "players_per_side": int(self.environment.players_per_side or 3),
            "players": int(self.environment.players_per_side or 3),
            "positions": positions,
            "ball_holder": ball_holder,
            "action_mask": action_mask.tolist(),
            "shot_clock": int(np.asarray(host["shot_clock"]).reshape(-1)[0]),
            "min_shot_clock": int(self.environment.min_shot_clock or 10),
            "shot_clock_steps": int(self.environment.shot_clock_steps or 24),
            "episode_end_mode": "game_clock" if clock_mode else "possessions",
            "game_clock_seconds": _int_from_static_field(
                self.static, "game_clock_seconds", 300
            ),
            "overtime_seconds": _int_from_static_field(
                self.static, "overtime_seconds", 120
            ),
            "game_clock_remaining": int(
                np.asarray(host["game_clock_remaining"]).reshape(-1)[0]
            ),
            "elapsed_game_clock_seconds": int(
                np.asarray(host["elapsed_game_clock_seconds"]).reshape(-1)[0]
            ),
            "period_elapsed_game_clock_seconds": int(
                np.asarray(host["period_elapsed_game_clock_seconds"]).reshape(-1)[0]
            ),
            "user_team_name": self.user_team.name,
            "done": bool(np.asarray(host["episode_ended"]).reshape(-1)[0]),
            "enable_multi_possession": bool(self.multi_possession_enabled),
            "multi_possession_limit": episode_possession_limit,
            "multi_possession_overtime_round_cap": episode_overtime_round_cap,
            "multi_possession_use_inbounds": bool(
                _int_from_static_field(
                    self.static,
                    "multi_possession_use_inbounds",
                    1,
                )
            ),
            "made_basket_restart_mode": _made_basket_restart_mode_from_static(
                self.static
            ),
            "team_a_ids": team_a_ids,
            "team_b_ids": team_b_ids,
            "user_player_ids": user_ids,
            "ai_player_ids": ai_ids,
            "team_ownership": {"team_a": "user", "team_b": "ai"},
            "team_a_score": float(team_a_score),
            "team_b_score": float(team_b_score),
            "user_score": float(team_a_score if user_team_is_a else team_b_score),
            "ai_score": float(team_b_score if user_team_is_a else team_a_score),
            "box_score": self._box_score_payload(
                team_a_score=team_a_score,
                team_b_score=team_b_score,
            ),
            "offense_team": "team_a" if team_a_is_offense else "team_b",
            "offense_label": "user" if self._team_is_user(team_a_is_offense) else "ai",
            "offense_ids": active_offense_ids,
            "defense_ids": active_defense_ids,
            "completed_possessions": completed_possessions,
            "team_a_completed_possessions": team_a_completed_possessions,
            "team_b_completed_possessions": team_b_completed_possessions,
            "user_completed_possessions": user_completed_possessions,
            "ai_completed_possessions": ai_completed_possessions,
            "in_overtime": overtime_round > 0,
            "overtime_round": overtime_round,
            "overtime_possessions_completed": overtime_possessions_completed,
            "overtime_starting_team": (
                "team_a"
                if overtime_starting_team == TEAM_A
                else ("team_b" if overtime_starting_team == TEAM_B else None)
            ),
            "starting_offense_team": (
                "team_a"
                if int(np.asarray(host["starting_offense_team"]).reshape(-1)[0]) == TEAM_A
                else "team_b"
            ),
            "remaining_possessions": max(
                0,
                (2 * episode_possession_limit)
                - completed_possessions,
            ),
            "game_phase": (
                "awaiting_inbound"
                if game_phase == GAME_PHASE_AWAITING_INBOUND
                else (
                    "check_setup"
                    if game_phase == GAME_PHASE_CHECK_SETUP
                    else (
                        "awaiting_check"
                        if game_phase == GAME_PHASE_AWAITING_CHECK
                        else "live"
                    )
                )
            ),
            "inbound_team": "team_a" if inbound_team == TEAM_A else ("team_b" if inbound_team == TEAM_B else None),
            "inbound_player": inbound_player if inbound_player >= 0 else None,
            "inbound_reason": inbound_reason_map.get(inbound_reason_code),
            "inbound_position": inbound_position,
            "inbound_steps_remaining": int(
                np.asarray(host["inbound_steps_remaining"]).reshape(-1)[0]
            ),
            "inbound_deadline_steps": _int_from_static_field(self.static, "inbound_deadline_steps", 5),
            "check_team": (
                "team_a"
                if int(np.asarray(host["check_team"]).reshape(-1)[0]) == TEAM_A
                else (
                    "team_b"
                    if int(np.asarray(host["check_team"]).reshape(-1)[0]) == TEAM_B
                    else None
                )
            ),
            "check_position": [
                int(v)
                for v in np.asarray(host["check_ball_position"], dtype=np.int32)
                .reshape(-1, 2)[0]
                .tolist()
            ],
            "check_clearance": _int_from_static_field(
                self.static,
                "check_clearance",
                0,
            ),
            "random_check_location": bool(_int_from_static_field(
                self.static, "random_check_location", 0
            )),
            "check_steps_remaining": int(
                np.asarray(host["check_steps_remaining"]).reshape(-1)[0]
            ),
            "check_setup_steps_remaining": int(
                np.asarray(host["check_setup_steps_remaining"]).reshape(-1)[0]
            ),
            "check_deadline_steps": _int_from_static_field(
                self.static,
                "check_deadline_steps",
                5,
            ),
            "check_setup_steps": _int_from_static_field(
                self.static,
                "check_setup_steps",
                0,
            ),
            "legal_inbound_entry_positions": legal_inbound_entry_positions,
            **self._team_clearance_fields(host),
            "clearance_achieved": clearance_achieved,
            "clearance_required": bool(
                self.multi_possession_enabled
                and not clearance_achieved
                and game_phase == GAME_PHASE_LIVE
            ),
            "clearance_zone_cells": clearance_zone_cells,
            "enable_intent_learning": bool(self.environment.enable_intent_learning),
            "num_intents": int(self.environment.num_intents or 0),
            "play_name_map": play_map,
            "intent_active_current": intent_active,
            "intent_index_current": intent_index,
            "current_play_name": lookup_play_name(play_map, intent_index),
            "intent_age": intent_age,
            "intent_commitment_remaining": intent_commitment_remaining,
            "selector_segment_index_current": int(
                getattr(game_state, "selector_segment_index", 0) or 0
            ),
            "selector_last_boundary_reason": getattr(
                game_state,
                "selector_last_boundary_reason",
                None,
            ),
            "last_action_results": copy.deepcopy(self.last_action_results),
            "episode_check_stats": copy.deepcopy(self.episode_check_stats),
            "basket_position": tuple(int(v) for v in np.asarray(self.static.basket_position).tolist()),
            "court_width": int(self.environment.court_width),
            "court_height": int(self.environment.court_height),
            "three_point_distance": float(self.environment.three_point_distance or 4.0),
            "three_point_short_distance": (
                float(self.environment.three_point_short_distance)
                if self.environment.three_point_short_distance is not None
                else None
            ),
            "three_point_hexes": [
                (int(q), int(r)) for q, r in getattr(self.environment, "_three_point_hexes", set())
            ],
            "offensive_lane_hexes": [
                (int(q), int(r)) for q, r in (self.environment.offensive_lane_hexes or set())
            ],
            "defensive_lane_hexes": [
                (int(q), int(r)) for q, r in (self.environment.defensive_lane_hexes or set())
            ],
            "offensive_three_seconds_enabled": bool(self.environment.offensive_three_seconds_enabled),
            "three_second_max_steps": int(self.environment.three_second_max_steps or 3),
            "offensive_lane_steps": {
                int(pid): int(v)
                for pid, v in enumerate(np.asarray(host["offense_lane_steps"]).reshape(-1).tolist())
            },
            "defensive_lane_steps": {
                int(pid): int(v)
                for pid, v in enumerate(np.asarray(host["defense_lane_steps"]).reshape(-1).tolist())
            },
            "ep_by_player": [
                float(v)
                for v in np.asarray(
                    host["ep_by_player"],
                    dtype=np.float32,
                ).reshape(-1).tolist()
            ],
            "ball_handler_shot_probability": (
                float(
                    np.asarray(
                        host["shot_probability_by_player"],
                        dtype=np.float32,
                    ).reshape(-1)[ball_holder]
                )
                if ball_holder is not None
                else None
            ),
            "pass_mode": self.environment.pass_mode or "directional",
        }
        episode_metadata = self._fast_episode_metadata(game_state)
        state["offense_shooting_pct_by_player"] = copy.deepcopy(
            episode_metadata[
                "team_a_shooting_pct_by_player"
                if team_a_is_offense
                else "team_b_shooting_pct_by_player"
            ]
        )
        if include_episode_metadata or state["done"]:
            state.update(copy.deepcopy(episode_metadata))
        if state["done"]:
            # Episode Stats consumes the full rebound history at completion.
            # The final tick alone usually contains no rebound in a timed or
            # multi-possession game. Keep intermediate Fast Mode frames small.
            state["episode_rebounds"] = copy.deepcopy(self.episode_rebounds)
        if include_state_values:
            state["state_values"] = self.state_values()
        return state

    def get_full_game_state(
        self,
        game_state: Any,
        *,
        include_policy_probs: bool = False,
        include_action_values: bool = False,
        include_state_values: bool = False,
        compact: bool = False,
        include_episode_metadata: bool = False,
    ) -> dict[str, Any]:
        self._canonicalize_multi_possession_ownership()
        if self.multi_possession_enabled:
            game_state.user_team = self.user_team
        if compact:
            return self._fast_game_state(
                game_state,
                include_state_values=include_state_values,
                include_episode_metadata=include_episode_metadata,
            )
        self._sync_environment()
        observer_is_offense = game_state.user_team != Team.DEFENSE
        obs_dict = self.observation_dict(observer_is_offense=observer_is_offense)
        game_state.obs = obs_dict
        positions = self.positions
        ball_holder = self.ball_holder
        profile = build_shot_profile_batch(self.static, self.state, self.jnp)
        shot_prob = np.asarray(self.jax.device_get(profile["probability"][0]), dtype=np.float32)
        shot_ep = np.asarray(self.jax.device_get(profile["expected_points"][0]), dtype=np.float32)
        shot_distance = np.asarray(self.jax.device_get(profile["distance"][0]), dtype=np.int32)
        shot_value = np.asarray(self.jax.device_get(profile["shot_value"][0]), dtype=np.float32)
        play_map = self._play_name_map(game_state)
        rebound_skill = np.asarray(self.jax.device_get(_field0(self.state, "rebound_skill")), dtype=np.float32)
        rebound_skill_specialist = np.asarray(
            self.jax.device_get(_field0(self.state, "rebound_skill_specialist")),
            dtype=np.float32,
        )
        episode_skills = self.jax.device_get(
            {
                "pressure": _field0(self.state, "pressure_skill"),
                "steal": _field0(self.state, "steal_skill"),
                "ball_handling": _field0(self.state, "ball_handling_skill"),
                "passing": _field0(self.state, "passing_skill"),
                "shot_contest": _field0(self.state, "shot_contest_skill"),
            }
        )
        pressure_skill = np.asarray(episode_skills["pressure"], dtype=np.float32)
        steal_skill = np.asarray(episode_skills["steal"], dtype=np.float32)
        ball_handling_skill = np.asarray(episode_skills["ball_handling"], dtype=np.float32)
        passing_skill = np.asarray(episode_skills["passing"], dtype=np.float32)
        shot_contest_skill = np.asarray(
            episode_skills["shot_contest"], dtype=np.float32
        )
        shooting_skills = self.jax.device_get(
            {
                "layup": _field0(self.state, "layup_pct"),
                "three_pt": _field0(self.state, "three_pt_pct"),
                "dunk": _field0(self.state, "dunk_pct"),
            }
        )
        layup_pct = np.asarray(shooting_skills["layup"], dtype=np.float32)
        three_pt_pct = np.asarray(shooting_skills["three_pt"], dtype=np.float32)
        dunk_pct = np.asarray(shooting_skills["dunk"], dtype=np.float32)
        player_shooting_skills = {
            str(pid): {
                "layup": float(layup_pct[pid]),
                "three_pt": float(three_pt_pct[pid]),
                "dunk": float(dunk_pct[pid]),
            }
            for pid in range(self.n_players)
        }
        player_rebound_skills = {str(pid): float(rebound_skill[int(pid)]) for pid in range(int(rebound_skill.shape[0]))}
        player_rebound_skill_specialists = {
            str(pid): bool(rebound_skill_specialist[int(pid)] > 0.0)
            for pid in range(int(rebound_skill_specialist.shape[0]))
        }
        player_episode_skills = self._episode_skill_payload()
        metadata = get_policy_metadata(getattr(game_state, "unified_policy", None)) or {}
        counterfactual_snapshot = self._counterfactual_snapshot_summary(game_state)
        rebound_target_observation_features = bool(
            getattr(self.raw_model.spec, "rebound_target_observation_features", True)
        )
        clock_mode = (
            _as_int(_field0(self.state, "episode_end_mode"))
            == EPISODE_END_GAME_CLOCK
        )
        player_labels, globals_labels = token_observation_labels(
            rebound_win_prob_features=bool(
                getattr(self.raw_model.spec, "rebound_win_prob_features", False)
            ),
            rebound_target_observation_features=rebound_target_observation_features,
            multi_possession_features=self.multi_possession_enabled,
            episode_end_mode="game_clock" if clock_mode else "possessions",
            shooting_skill_features=int(getattr(self.raw_model.spec, 'observation_schema_version', 1)) >= 7,
            team_clearance_features=(
                int(getattr(self.raw_model.spec, "observation_schema_version", 1)) >= 6
            ),
            check_clearance_features=(
                int(getattr(self.raw_model.spec, "observation_schema_version", 1)) >= 5
            ),
        )
        attention_payloads = self._attention_payloads_for_state(observer_is_offense)
        attention_payload = attention_payloads["default"]
        team_a_is_offense = self._team_is_current_offense(True)
        active_offense_ids = self._active_team_ids(offense=True)
        active_defense_ids = self._active_team_ids(offense=False)
        team_a_ids = self._team_ids(True)
        team_b_ids = self._team_ids(False)
        # Do not derive ownership from the current possession or from a stale
        # request-side legacy enum.  Runtime ownership is immutable for the
        # entire multi-possession game.
        user_team_is_a = self.user_team_is_a
        user_ids = self._team_ids(user_team_is_a)
        ai_ids = self._team_ids(not user_team_is_a)
        team_a_score = _as_float(_field0(self.state, "team_a_score"))
        team_b_score = _as_float(_field0(self.state, "team_b_score"))
        inbound_player = _as_int(_field0(self.state, "inbound_player"))
        inbound_team = _as_int(_field0(self.state, "inbound_team"))
        inbound_reason_code = _as_int(_field0(self.state, "inbound_reason"))
        overtime_round = _as_int(_field0(self.state, "overtime_round"))
        overtime_possessions_completed = _as_int(
            _field0(self.state, "overtime_possessions_completed")
        )
        overtime_starting_team = _as_int(
            _field0(self.state, "overtime_starting_team")
        )
        episode_possession_limit = _as_int(
            _field0(self.state, "episode_possession_limit")
        )
        episode_overtime_round_cap = _as_int(
            _field0(self.state, "episode_overtime_round_cap")
        )
        clearance_zone_cells = self._clearance_zone_cells()
        inbound_reason_map = {
            POSSESSION_END_MADE_BASKET: "made_basket",
            POSSESSION_END_DEFENSIVE_REBOUND: "defensive_rebound",
            POSSESSION_END_TURNOVER: "turnover",
            POSSESSION_END_DEFENSIVE_VIOLATION: "defensive_violation",
            POSSESSION_END_INBOUND_VIOLATION: "inbound_violation",
            POSSESSION_END_CHECK_VIOLATION: "check_violation",
        }
        inbound_position = (
            [int(v) for v in positions[inbound_player]]
            if 0 <= inbound_player < self.n_players
            else [int(v) for v in np.asarray(self.static.inbound_position).tolist()]
        )
        legal_inbound_entry_positions: list[list[int]] = []
        if inbound_player >= 0 and inbound_player < self.n_players:
            action_mask = np.asarray(obs_dict["action_mask"], dtype=np.int8)
            origin = positions[inbound_player]
            directions = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))
            for action_idx, (dq, dr) in enumerate(directions, start=1):
                if action_idx < action_mask.shape[1] and int(action_mask[inbound_player, action_idx]) == 1:
                    legal_inbound_entry_positions.append([int(origin[0] + dq), int(origin[1] + dr)])

        state = {
            "situation": situation_status(self),
            "league_rosters": copy.deepcopy(self.league_roster_identity),
            "players_per_side": int(self.environment.players_per_side or 3),
            "step_count": _as_int(_field0(self.state, "step_count")),
            "players": int(self.environment.players_per_side or 3),
            "positions": positions,
            "ball_holder": ball_holder,
            "ball_handler_shot_probability": float(shot_prob[ball_holder]) if ball_holder is not None else None,
            "pass_steal_probabilities": self.pass_steal_probabilities(),
            "shot_clock": self.shot_clock,
            "min_shot_clock": int(self.environment.min_shot_clock or 10),
            "shot_clock_steps": int(self.environment.shot_clock_steps or 24),
            "episode_end_mode": "game_clock" if clock_mode else "possessions",
            "game_clock_seconds": _int_from_static_field(
                self.static, "game_clock_seconds", 300
            ),
            "overtime_seconds": _int_from_static_field(
                self.static, "overtime_seconds", 120
            ),
            "game_clock_remaining": _as_int(
                _field0(self.state, "game_clock_remaining")
            ),
            "elapsed_game_clock_seconds": _as_int(
                _field0(self.state, "elapsed_game_clock_seconds")
            ),
            "period_elapsed_game_clock_seconds": _as_int(
                _field0(self.state, "period_elapsed_game_clock_seconds")
            ),
            "user_team_name": self.user_team.name,
            "done": _as_bool(_field0(self.state, "episode_ended")),
            "enable_multi_possession": bool(self.multi_possession_enabled),
            "multi_possession_limit": episode_possession_limit,
            "multi_possession_overtime_round_cap": episode_overtime_round_cap,
            "multi_possession_use_inbounds": bool(
                _int_from_static_field(
                    self.static,
                    "multi_possession_use_inbounds",
                    1,
                )
            ),
            "made_basket_restart_mode": _made_basket_restart_mode_from_static(
                self.static
            ),
            "team_a_ids": team_a_ids,
            "team_b_ids": team_b_ids,
            "user_player_ids": user_ids,
            "ai_player_ids": ai_ids,
            "team_ownership": {"team_a": "user", "team_b": "ai"},
            "team_a_score": float(team_a_score),
            "team_b_score": float(team_b_score),
            "user_score": float(team_a_score if user_team_is_a else team_b_score),
            "ai_score": float(team_b_score if user_team_is_a else team_a_score),
            "box_score": self._box_score_payload(
                team_a_score=team_a_score,
                team_b_score=team_b_score,
            ),
            "offense_team": "team_a" if team_a_is_offense else "team_b",
            "offense_label": "user" if self._team_is_user(team_a_is_offense) else "ai",
            "active_offense_ids": active_offense_ids,
            "active_defense_ids": active_defense_ids,
            "completed_possessions": _as_int(_field0(self.state, "completed_possessions")),
            "team_a_completed_possessions": _as_int(
                _field0(self.state, "team_a_completed_possessions")
            ),
            "team_b_completed_possessions": _as_int(
                _field0(self.state, "team_b_completed_possessions")
            ),
            "user_completed_possessions": _as_int(
                _field0(
                    self.state,
                    "team_a_completed_possessions"
                    if user_team_is_a
                    else "team_b_completed_possessions",
                )
            ),
            "ai_completed_possessions": _as_int(
                _field0(
                    self.state,
                    "team_b_completed_possessions"
                    if user_team_is_a
                    else "team_a_completed_possessions",
                )
            ),
            "in_overtime": overtime_round > 0,
            "overtime_round": overtime_round,
            "overtime_possessions_completed": overtime_possessions_completed,
            "overtime_starting_team": (
                "team_a"
                if overtime_starting_team == TEAM_A
                else ("team_b" if overtime_starting_team == TEAM_B else None)
            ),
            "starting_offense_team": (
                "team_a"
                if _as_int(_field0(self.state, "starting_offense_team")) == TEAM_A
                else "team_b"
            ),
            "remaining_possessions": max(
                0,
                (2 * episode_possession_limit)
                - _as_int(_field0(self.state, "completed_possessions")),
            ),
            "game_phase": (
                "awaiting_inbound"
                if _as_int(_field0(self.state, "game_phase")) == GAME_PHASE_AWAITING_INBOUND
                else (
                    "check_setup"
                    if _as_int(_field0(self.state, "game_phase"))
                    == GAME_PHASE_CHECK_SETUP
                    else (
                        "awaiting_check"
                        if _as_int(_field0(self.state, "game_phase"))
                        == GAME_PHASE_AWAITING_CHECK
                        else "live"
                    )
                )
            ),
            "inbound_team": (
                "team_a" if inbound_team == TEAM_A else ("team_b" if inbound_team == TEAM_B else None)
            ),
            "inbound_player": inbound_player if inbound_player >= 0 else None,
            "inbound_reason": inbound_reason_map.get(inbound_reason_code),
            "inbound_position": inbound_position,
            "inbound_steps_remaining": _as_int(_field0(self.state, "inbound_steps_remaining")),
            "inbound_deadline_steps": _int_from_static_field(
                self.static,
                "inbound_deadline_steps",
                5,
            ),
            "check_team": (
                "team_a"
                if _as_int(_field0(self.state, "check_team")) == TEAM_A
                else (
                    "team_b"
                    if _as_int(_field0(self.state, "check_team")) == TEAM_B
                    else None
                )
            ),
            "check_position": [
                int(v)
                for v in np.asarray(
                    _field0(self.state, "check_ball_position"),
                    dtype=np.int32,
                ).reshape(-1, 2)[0].tolist()
            ],
            "check_clearance": _int_from_static_field(
                self.static,
                "check_clearance",
                0,
            ),
            "random_check_location": bool(_int_from_static_field(
                self.static, "random_check_location", 0
            )),
            "check_steps_remaining": _as_int(
                _field0(self.state, "check_steps_remaining")
            ),
            "check_setup_steps_remaining": _as_int(
                _field0(self.state, "check_setup_steps_remaining")
            ),
            "check_deadline_steps": _int_from_static_field(
                self.static,
                "check_deadline_steps",
                5,
            ),
            "check_setup_steps": _int_from_static_field(
                self.static,
                "check_setup_steps",
                0,
            ),
            "legal_inbound_entry_positions": legal_inbound_entry_positions,
            **self._team_clearance_fields(),
            "clearance_achieved": bool(_as_bool(_field0(self.state, "clearance_achieved"))),
            "clearance_required": bool(
                self.multi_possession_enabled
                and not _as_bool(_field0(self.state, "clearance_achieved"))
                and _as_int(_field0(self.state, "game_phase")) == GAME_PHASE_LIVE
            ),
            "clearance_zone_cells": clearance_zone_cells,
            "start_templates_disabled": bool(self.multi_possession_enabled),
            "start_templates_disabled_reason": (
                (
                    "Multi-possession games use the normal opening spawn and "
                    "inbound restarts."
                    if _int_from_static_field(
                        self.static,
                        "multi_possession_use_inbounds",
                        1,
                    )
                    else (
                        "Multi-possession games use the normal opening spawn and "
                        "direct dead-ball handoffs."
                    )
                )
                if self.multi_possession_enabled
                else None
            ),
            "training_team": getattr(self.environment.training_team, "name", None),
            "counterfactual_snapshot_available": bool(counterfactual_snapshot["available"]),
            "counterfactual_snapshot_step": counterfactual_snapshot["captured_step"],
            "counterfactual_snapshot_shot_clock": counterfactual_snapshot["shot_clock"],
            "counterfactual_snapshot_ball_holder": counterfactual_snapshot["ball_holder"],
            "counterfactual_snapshot_intent_active": counterfactual_snapshot["intent_active"],
            "counterfactual_snapshot_intent_index": counterfactual_snapshot["intent_index"],
            "counterfactual_snapshot_intent_age": counterfactual_snapshot["intent_age"],
            "counterfactual_snapshot_captured_at": counterfactual_snapshot["captured_at"],
            "action_space": {action.name: action.value for action in ActionType},
            "action_mask": obs_dict["action_mask"].tolist(),
            "obs": np.asarray(obs_dict["obs"], dtype=np.float32).reshape(-1).tolist(),
            "obs_tokens": {
                "players": np.asarray(obs_dict["players"], dtype=np.float32).tolist(),
                "players_labels": list(player_labels),
                "globals": np.asarray(obs_dict["globals"], dtype=np.float32).tolist(),
                "globals_labels": list(globals_labels),
                "attention": attention_payload,
                "attention_by_observer": attention_payloads,
            },
            "obs_tokens_version": 1,
            "last_action_results": copy.deepcopy(self.last_action_results),
            "episode_rebounds": copy.deepcopy(self.episode_rebounds),
            "episode_check_stats": copy.deepcopy(self.episode_check_stats),
            "player_shooting_skills": player_shooting_skills,
            "player_rebound_skills": player_rebound_skills,
            "player_rebound_skill_specialists": player_rebound_skill_specialists,
            "player_episode_skills": player_episode_skills,
            "player_skill_distributions": self._appearance_skill_distributions(),
            "shot_defense_parameters": shot_defense_values(self.environment_config),
            # Preserve legacy field names for the board, while making them the
            # *current* offense/defense in continuous games.
            "offense_ids": active_offense_ids,
            "defense_ids": active_defense_ids,
            "basket_position": tuple(int(v) for v in np.asarray(self.static.basket_position).tolist()),
            "court_width": int(self.environment.court_width),
            "court_height": int(self.environment.court_height),
            "three_point_distance": float(self.environment.three_point_distance or 4.0),
            "three_point_short_distance": (
                float(self.environment.three_point_short_distance)
                if self.environment.three_point_short_distance is not None
                else None
            ),
            "three_point_hexes": [
                (int(q), int(r)) for q, r in getattr(self.environment, "_three_point_hexes", set())
            ],
            "three_point_line_hexes": [
                (int(q), int(r)) for q, r in getattr(self.environment, "_three_point_line_hexes", set())
            ],
            "three_point_outline": [
                (float(x), float(y)) for x, y in getattr(self.environment, "_three_point_outline_points", [])
            ],
            "shot_probs": getattr(self.environment, "shot_probs", {}),
            "shot_params": {
                "layup_pct": float(self.environment.layup_pct or 0.0),
                "three_pt_pct": float(self.environment.three_pt_pct or 0.0),
                "three_pt_extra_hex_decay": float(self.environment.three_pt_extra_hex_decay or 0.05),
                "dunk_pct": float(self.environment.dunk_pct or 0.0),
                "layup_std": float(self.environment.layup_std or 0.0),
                "three_pt_std": float(self.environment.three_pt_std or 0.0),
                "dunk_std": float(self.environment.dunk_std or 0.0),
                "allow_dunks": bool(self.environment.allow_dunks),
                "prefer_higher_percentage_shot": bool(self.environment.prefer_higher_percentage_shot),
            },
            "rebound_runtime": {
                "enabled": bool(getattr(self.environment, "enable_rebounds", False)),
                "kernel_enabled": _as_bool(self.static.enable_rebounds),
                "table_model_dir": str(getattr(self.environment, "rebound_table_model_dir", "") or ""),
                "target_temperature": float(getattr(self.environment, "rebound_target_temperature", 1.0)),
                "target_uniform_mix": float(getattr(self.environment, "rebound_target_uniform_mix", 0.0)),
                "winner_distance_weight": float(getattr(self.environment, "rebound_winner_distance_weight", 1.0)),
                "basket_position_weight": _float_from_static_field(self.static, "rebound_basket_position_weight", 0.0),
                "winner_temperature": float(getattr(self.environment, "rebound_winner_temperature", 1.0)),
                "skill_std": float(getattr(self.environment, "rebound_skill_std", 0.0)),
                "skill_sampling_mode": _rebound_skill_sampling_mode_from_static(self.static),
                "skill_high": _float_from_static_field(self.static, "rebound_skill_high", 1.0),
                "skill_low": _float_from_static_field(self.static, "rebound_skill_low", -0.25),
                "skill_weight": float(getattr(self.environment, "rebound_skill_weight", 0.0)),
                "contest_mode": _rebound_contest_mode_from_static(self.static),
                "contest_radius": _int_from_static_field(self.static, "rebound_contest_radius", 1),
                "obs_top_n_targets": _int_from_static_field(self.static, "rebound_obs_top_n_targets", 0),
                "offensive_rebound_shot_clock_reset": int(getattr(self.environment, "offensive_rebound_shot_clock_reset", 14)),
                "terminal_reward_mode": str(getattr(self.environment, "rebound_terminal_reward_mode", "actual_points") or "actual_points"),
                "reward_redistribution_enabled": _as_bool(self.static.enable_rebound_reward_redistribution),
                "offensive_rebound_reward_advance": _float_from_static_field(self.static, "offensive_rebound_reward_advance", 0.4),
                "reward_once_per_possession": _as_bool(self.static.rebound_reward_once_per_possession),
                "target_table_shape": [int(v) for v in self.static.rebound_target_probs.shape],
            },
            "defender_pressure_distance": int(self.environment.defender_pressure_distance or 1),
            "defender_pressure_turnover_chance": float(self.environment.defender_pressure_turnover_chance or 0.05),
            "defender_pressure_decay_lambda": float(self.environment.defender_pressure_decay_lambda or 1.0),
            "base_steal_rate": float(self.environment.base_steal_rate or 0.35),
            "steal_perp_decay": float(self.environment.steal_perp_decay or 1.5),
            "steal_distance_factor": float(self.environment.steal_distance_factor or 0.08),
            "steal_position_weight_min": float(self.environment.steal_position_weight_min or 0.3),
            "pass_interception_model": str(getattr(self.environment, "pass_interception_model", "line") or "line"),
            "pass_passer_pressure_weight": float(getattr(self.environment, "pass_passer_pressure_weight", 0.0)),
            "pass_receiver_pressure_weight": float(getattr(self.environment, "pass_receiver_pressure_weight", 0.0)),
            "pass_lob_lane_multiplier": float(getattr(self.environment, "pass_lob_lane_multiplier", 0.35)),
            "pass_lob_receiver_distance": float(getattr(self.environment, "pass_lob_receiver_distance", 1.0)),
            "pass_speed": float(getattr(self.environment, "pass_speed", 3.5)),
            "defender_reaction_time": float(getattr(self.environment, "defender_reaction_time", 0.35)),
            "defender_speed": float(getattr(self.environment, "defender_speed", 1.25)),
            "defender_reach_radius": float(getattr(self.environment, "defender_reach_radius", 0.65)),
            "reaction_softness": float(getattr(self.environment, "reaction_softness", 0.55)),
            "base_passer_risk": float(getattr(self.environment, "base_passer_risk", 0.06)),
            "passer_pressure_decay": float(getattr(self.environment, "passer_pressure_decay", 1.35)),
            "base_receiver_risk": float(getattr(self.environment, "base_receiver_risk", 0.35)),
            "receiver_alignment_min": float(getattr(self.environment, "receiver_alignment_min", 0.35)),
            "receiver_alignment_width": float(getattr(self.environment, "receiver_alignment_width", 2.0)),
            "max_receiver_hazard": float(getattr(self.environment, "max_receiver_hazard", 0.85)),
            "lane_weight": float(getattr(self.environment, "lane_weight", 0.0)),
            "spawn_distance": int(self.environment.spawn_distance or 3),
            "max_spawn_distance": (
                int(self.environment.max_spawn_distance)
                if self.environment.max_spawn_distance is not None
                else None
            ),
            "defender_spawn_distance": int(self.environment.defender_spawn_distance or 0),
            "defender_guard_distance": int(self.environment.defender_guard_distance or 1),
            "offense_spawn_boundary_margin": int(self.environment.offense_spawn_boundary_margin or 0),
            "shot_pressure_enabled": bool(self.environment.shot_pressure_enabled),
            "shot_pressure_max": float(self.environment.shot_pressure_max or 0.5),
            "shot_pressure_lambda": float(self.environment.shot_pressure_lambda or 1.0),
            "shot_pressure_arc_degrees": float(self.environment.shot_pressure_arc_degrees or 60.0),
            "three_pt_extra_hex_decay": float(self.environment.three_pt_extra_hex_decay or 0.05),
            "mask_occupied_moves": bool(self.environment.mask_occupied_moves),
            "three_second_lane_width": int(self.environment.three_second_lane_width or 1),
            "three_second_lane_height": int(self.environment.three_second_lane_height or 3),
            "three_second_max_steps": int(self.environment.three_second_max_steps or 3),
            "illegal_defense_enabled": bool(self.environment.illegal_defense_enabled),
            "offensive_three_seconds_enabled": bool(self.environment.offensive_three_seconds_enabled),
            "enable_intent_learning": bool(self.environment.enable_intent_learning),
            "num_intents": int(self.environment.num_intents or 0),
            "intent_commitment_steps": int(self.environment.intent_commitment_steps or 0),
            "intent_null_prob": float(self.environment.intent_null_prob or 0.0),
            "intent_visible_to_defense_prob": float(self.environment.intent_visible_to_defense_prob or 0.0),
            "enable_defense_intent_learning": bool(self.environment.enable_defense_intent_learning),
            "defense_intent_null_prob": float(self.environment.defense_intent_null_prob or 1.0),
            "play_name_map": play_map,
            "intent_diversity_enabled": bool((getattr(game_state, "mlflow_training_params", None) or {}).get("intent_diversity_enabled", False)),
            "intent_obs_mode": str(getattr(self.environment, "intent_obs_mode", "private_offense") or "private_offense"),
            "intent_active_current": _as_bool(_field0(self.state, "intent_active")),
            "intent_index_current": _as_int(_field0(self.state, "intent_index")),
            "current_play_name": lookup_play_name(play_map, _as_int(_field0(self.state, "intent_index"))),
            "intent_age": _as_int(_field0(self.state, "intent_age")),
            "intent_commitment_remaining": _as_int(_field0(self.state, "intent_commitment_remaining")),
            "selector_segment_index_current": int(getattr(game_state, "selector_segment_index", 0)),
            "selector_last_boundary_reason": getattr(game_state, "selector_last_boundary_reason", None),
            "intent_visible_to_defense_current": _as_bool(_field0(self.state, "intent_visible_to_defense")),
            "defense_intent_active_current": _as_bool(_field0(self.state, "defense_intent_active")),
            "defense_intent_index_current": _as_int(_field0(self.state, "defense_intent_index")),
            "current_defense_play_name": lookup_play_name(play_map, _as_int(_field0(self.state, "defense_intent_index"))),
            "defense_intent_age": _as_int(_field0(self.state, "defense_intent_age")),
            "defense_intent_commitment_remaining": _as_int(_field0(self.state, "defense_intent_commitment_remaining")),
            "include_hoop_vector": bool(self.environment.include_hoop_vector),
            "offensive_lane_hexes": [
                (int(q), int(r)) for q, r in (self.environment.offensive_lane_hexes or set())
            ],
            "defensive_lane_hexes": [
                (int(q), int(r)) for q, r in (self.environment.defensive_lane_hexes or set())
            ],
            "offensive_lane_steps": {
                int(pid): int(v)
                for pid, v in enumerate(np.asarray(_field0(self.state, "offense_lane_steps")).tolist())
            },
            "defensive_lane_steps": {
                int(pid): int(v)
                for pid, v in enumerate(np.asarray(_field0(self.state, "defense_lane_steps")).tolist())
            },
            "pass_arc_degrees": float(self.environment.pass_arc_degrees or 60.0),
            "pass_oob_turnover_prob": float(self.environment.pass_oob_turnover_prob or 1.0),
            "pass_target_strategy": self.environment.pass_target_strategy or "nearest",
            "pass_mode": self.environment.pass_mode or "directional",
            "illegal_action_policy": (
                getattr(
                    self.environment.illegal_action_policy,
                    "value",
                    self.environment.illegal_action_policy,
                )
                or "noop"
            ),
            "pass_logit_bias": 0.0,
            "model_backend": get_policy_backend_kind(getattr(game_state, "unified_policy", None)),
            "model_capabilities": copy.deepcopy(get_policy_capabilities(getattr(game_state, "unified_policy", None))),
            "model_metadata": copy.deepcopy(metadata),
            "opponent_model_backend": get_policy_backend_kind(getattr(game_state, "defense_policy", None)),
            "opponent_model_capabilities": copy.deepcopy(get_policy_capabilities(getattr(game_state, "defense_policy", None))),
            "opponent_model_metadata": copy.deepcopy(get_policy_metadata(getattr(game_state, "defense_policy", None))),
            "run_id": getattr(game_state, "run_id", None),
            "run_name": getattr(game_state, "run_name", None),
            "model_codename": metadata.get("model_codename"),
            "training_params": getattr(game_state, "mlflow_training_params", None),
            "start_template_library": copy.deepcopy(getattr(game_state, "mlflow_start_template_library", None)),
            "start_template_library_source": getattr(game_state, "start_template_library_source", None),
            "start_template_library_path": getattr(game_state, "start_template_library_path", None),
            "mlflow_env_defaults": dict(getattr(game_state, "mlflow_env_optional_defaults", {}) or {}),
            "unified_policy_name": getattr(game_state, "unified_policy_key", None),
            "opponent_unified_policy_name": getattr(game_state, "opponent_unified_policy_key", None),
            "offense_shooting_pct_by_player": {
                "layup": [float(v) for v in np.asarray(_field0(self.state, "layup_pct"))[active_offense_ids].tolist()],
                "three_pt": [float(v) for v in np.asarray(_field0(self.state, "three_pt_pct"))[active_offense_ids].tolist()],
                "dunk": [float(v) for v in np.asarray(_field0(self.state, "dunk_pct"))[active_offense_ids].tolist()],
            },
            "offense_shooting_pct_sampled": copy.deepcopy(getattr(game_state, "sampled_offense_skills", None) or {}),
            "ep_by_player": [float(v) for v in shot_ep.tolist()],
        }
        if include_policy_probs:
            if self._last_policy_probs is None:
                _, probs = self._choose_joint_policy_actions(player_deterministic=True, opponent_deterministic=True)
            else:
                probs = self._last_policy_probs
            state["policy_probabilities"] = {str(pid): values for pid, values in probs.items()}
            state["raw_policy_probabilities"] = {str(pid): values for pid, values in (self._last_raw_policy_probs or {}).items()}
            selector_prefs = self._selector_preferences(game_state)
            if selector_prefs is not None:
                state["selector_intent_preferences"] = selector_prefs
            state["selector_debug"] = self._selector_debug_payload(game_state, selector_prefs)
        else:
            state["selector_debug"] = self._selector_debug_payload(game_state)
        if include_action_values:
            state["action_values"] = {}
        if include_state_values:
            state["state_values"] = self.state_values()
        return state
