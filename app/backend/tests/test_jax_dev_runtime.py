from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from app.backend import state as backend_state
from app.backend.jax_dev_runtime import JaxDevRuntime, _adapt_policy_observation_to_spec
from app.backend.routes import admin_routes
from app.backend.routes import lifecycle_routes
from app.backend.schemas import (
    ActionRequest,
    ApplyStartTemplateRequest,
    PlaybookAnalysisRequest,
    ReplayCounterfactualRequest,
    SetIntentStateRequest,
    SetMultiPossessionLimitRequest,
    SetOffenseSkillsRequest,
    StartSelfPlayRequest,
    UpdatePositionRequest,
)
from app.backend.state import GameState
from basketworld.domain import Team
from basketworld_jax.config import JaxStaticEnvironment
from basketworld_jax.env.minimal import (
    GAME_PHASE_AWAITING_INBOUND,
    GAME_PHASE_AWAITING_CHECK,
    GAME_PHASE_CHECK_SETUP,
    GAME_PHASE_LIVE,
    SHOT_TYPE_DUNK,
    TEAM_A,
    TEAM_B,
    _defender_guarding_offense_mask,
    build_shot_profile_batch,
    step_batch_minimal,
)


jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@dataclass(frozen=True)
class _FakeSpec:
    model_type: str = "mlp"
    attention_num_cls_tokens: int = 0
    num_intents: int = 8
    intent_selector_enabled: bool = False
    rebound_win_prob_features: bool = False
    multi_possession_features: bool = False


@dataclass(frozen=True)
class _FakeAttentionSpec:
    model_type: str = "attention"
    flat_obs_dim: int = (10 * 17) + 7 + 1
    token_player_count: int = 10
    token_dim: int = 17
    global_dim: int = 7


def test_jax_dev_runtime_adapts_attention_observation_with_extra_token_and_global_features():
    spec = _FakeAttentionSpec()
    current_token_dim = 18
    current_global_dim = 8
    token_count = int(spec.token_player_count)
    current_dim = (token_count * current_token_dim) + current_global_dim + 1
    flat = jnp.arange(current_dim, dtype=jnp.float32)[None, :]

    adapted = np.asarray(_adapt_policy_observation_to_spec(flat, SimpleNamespace(), spec, jnp))

    assert adapted.shape == (1, int(spec.flat_obs_dim))
    current_players = np.asarray(flat[:, : token_count * current_token_dim]).reshape(1, token_count, current_token_dim)
    expected_players = current_players[:, :, : int(spec.token_dim)].reshape(1, token_count * int(spec.token_dim))
    np.testing.assert_allclose(adapted[:, : token_count * int(spec.token_dim)], expected_players)
    adapted_global_start = token_count * int(spec.token_dim)
    current_global_start = token_count * current_token_dim
    np.testing.assert_allclose(
        adapted[:, adapted_global_start : adapted_global_start + int(spec.global_dim)],
        np.asarray(flat[:, current_global_start : current_global_start + int(spec.global_dim)]),
    )
    np.testing.assert_allclose(adapted[:, -1], np.asarray(flat[:, current_global_start + current_global_dim]))


@pytest.mark.parametrize("checkpoint_schema,checkpoint_skill_count", [(2, 0), (3, 4)])
def test_jax_dev_runtime_adapts_current_flat_observation_for_older_checkpoint(
    checkpoint_schema, checkpoint_skill_count
):
    n_players = 4
    offense_count = 2
    prefix_dim = 9
    legacy_multi_dim = 7
    role_and_shooting_dim = 1 + (3 * offense_count)
    current_skill_dim = 5 * n_players
    remove_dim = (5 - checkpoint_skill_count) * n_players
    current_dim = prefix_dim + legacy_multi_dim + current_skill_dim + role_and_shooting_dim
    expected_dim = current_dim - remove_dim
    spec = SimpleNamespace(
        model_type="mlp",
        flat_obs_dim=expected_dim,
        multi_possession_features=True,
        observation_schema_version=checkpoint_schema,
    )
    static = SimpleNamespace(
        role_encoding=np.zeros((n_players,), dtype=np.float32),
        offense_ids=np.zeros((offense_count,), dtype=np.int32),
    )
    flat = jnp.arange(current_dim, dtype=jnp.float32)[None, :]

    adapted = np.asarray(_adapt_policy_observation_to_spec(flat, static, spec, jnp))

    remove_start = prefix_dim + legacy_multi_dim + (checkpoint_skill_count * n_players)
    expected = np.concatenate(
        [np.asarray(flat)[:, :remove_start], np.asarray(flat)[:, remove_start + remove_dim :]],
        axis=1,
    )
    np.testing.assert_allclose(adapted, expected)


class _FakeRawJaxModel:
    metadata = {"policy_spec": {"model_type": "mlp"}}

    def __init__(self, action_bias: int | None = None, metadata: dict | None = None):
        self.jax = jax
        self.jnp = jnp
        self.params = {}
        self.spec = _FakeSpec()
        self.metadata = dict(metadata or self.metadata)
        self._sample_key = jax.random.PRNGKey(123)
        self.action_bias = action_bias

    def _masked_runner(self, params, flat_obs, team_action_mask, intent_context):
        legal = team_action_mask.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(legal, axis=-1, keepdims=True), 1.0)
        base_probs = legal / denom
        masked_logits = jnp.where(legal > 0, jnp.log(jnp.maximum(base_probs, 1.0e-8)), -1.0e9)
        if self.action_bias is not None:
            bias = jax.nn.one_hot(int(self.action_bias), team_action_mask.shape[-1]) * 4.0
            masked_logits = jnp.where(legal > 0, masked_logits + bias, -1.0e9)
        probs = jax.nn.softmax(masked_logits, axis=-1)
        return {
            "probs": probs,
            "masked_logits": masked_logits,
            "deterministic_actions": jnp.argmax(masked_logits, axis=-1).astype(jnp.int32),
            "values": jnp.full((flat_obs.shape[0],), 0.5, dtype=jnp.float32),
            "attention_weights": None,
        }


class _ExplodingPythonEnv:
    episode_ended = False

    def step(self, actions):
        raise AssertionError("legacy Python env step should not be called for JAX sessions")


def _make_runtime(
    *,
    rng_seed: int | None = None,
    reset_seed: int | None = 17,
    env_params: dict | None = None,
    user_team: Team = Team.OFFENSE,
) -> JaxDevRuntime:
    policy = _FakeRawJaxModel()
    runtime_env_params = {
        "allow_dunks": True,
        "pass_mode": "pointer_targeted",
        "training_team": Team.OFFENSE,
    }
    runtime_env_params.update(dict(env_params or {}))
    runtime = JaxDevRuntime(
        required_params={"players": 3},
        env_params=runtime_env_params,
        unified_policy=policy,
        opponent_policy=policy,
        user_team=user_team,
        rng_seed=rng_seed,
    )
    if reset_seed is not None:
        runtime.reset(seed=reset_seed)
    return runtime


def test_jax_dev_runtime_owns_jax_config_geometry_and_state_view():
    runtime = _make_runtime()

    assert isinstance(runtime.environment, JaxStaticEnvironment)
    assert runtime.environment.config is runtime.environment_config
    assert not hasattr(runtime, "display_env")
    assert not hasattr(runtime.environment, "step")
    assert not hasattr(runtime.environment, "reset")
    assert runtime.environment.positions == runtime.positions


def test_jax_render_snapshot_contract_covers_live_restart_rebound_terminal_and_overtime():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "made_basket_restart_mode": "check",
            "check_setup_steps": 2,
        }
    )
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = runtime.user_team
    game_state.obs = runtime.observation_dict()

    cases = (
        ("live", GAME_PHASE_LIVE, False, 0, False),
        ("check_setup", GAME_PHASE_CHECK_SETUP, False, 0, False),
        ("awaiting_check", GAME_PHASE_AWAITING_CHECK, False, 0, False),
        ("awaiting_inbound", GAME_PHASE_AWAITING_INBOUND, False, 0, False),
        ("rebound", GAME_PHASE_LIVE, False, 0, True),
        ("terminal", GAME_PHASE_LIVE, True, 0, False),
        ("overtime", GAME_PHASE_LIVE, False, 1, False),
    )
    snapshots = []
    for label, phase, done, overtime_round, rebound in cases:
        runtime.state = runtime.state._replace(
            game_phase=jnp.asarray([phase], dtype=runtime.state.game_phase.dtype),
            episode_ended=jnp.asarray(
                [1 if done else 0], dtype=runtime.state.episode_ended.dtype
            ),
            overtime_round=jnp.asarray(
                [overtime_round], dtype=runtime.state.overtime_round.dtype
            ),
            overtime_starting_team=jnp.asarray(
                [TEAM_B if overtime_round else -1],
                dtype=runtime.state.overtime_starting_team.dtype,
            ),
        )
        runtime.last_action_results = runtime._empty_action_results()
        if rebound:
            runtime.last_action_results["rebounds"] = [
                {"winner": 0, "offensive": True, "target": [1, 1]}
            ]
        runtime._sync_environment()
        payload = runtime._fast_game_state(game_state)
        snapshots.append(
            {
                "label": label,
                "phase": payload["game_phase"],
                "done": payload["done"],
                "in_overtime": payload["in_overtime"],
                "overtime_round": payload["overtime_round"],
                "has_rebound": bool(payload["last_action_results"]["rebounds"]),
                "positions": len(payload["positions"]),
                "court": [payload["court_width"], payload["court_height"]],
            }
        )

    assert snapshots == [
        {"label": "live", "phase": "live", "done": False, "in_overtime": False, "overtime_round": 0, "has_rebound": False, "positions": 6, "court": [16, 16]},
        {"label": "check_setup", "phase": "check_setup", "done": False, "in_overtime": False, "overtime_round": 0, "has_rebound": False, "positions": 6, "court": [16, 16]},
        {"label": "awaiting_check", "phase": "awaiting_check", "done": False, "in_overtime": False, "overtime_round": 0, "has_rebound": False, "positions": 6, "court": [16, 16]},
        {"label": "awaiting_inbound", "phase": "awaiting_inbound", "done": False, "in_overtime": False, "overtime_round": 0, "has_rebound": False, "positions": 6, "court": [16, 16]},
        {"label": "rebound", "phase": "live", "done": False, "in_overtime": False, "overtime_round": 0, "has_rebound": True, "positions": 6, "court": [16, 16]},
        {"label": "terminal", "phase": "live", "done": True, "in_overtime": False, "overtime_round": 0, "has_rebound": False, "positions": 6, "court": [16, 16]},
        {"label": "overtime", "phase": "live", "done": False, "in_overtime": True, "overtime_round": 1, "has_rebound": False, "positions": 6, "court": [16, 16]},
    ]


@pytest.mark.parametrize("episode_end_mode", ["possessions", "game_clock"])
def test_fast_terminal_stats_keep_earlier_rebounds_matching_box_score(episode_end_mode):
    runtime = _make_runtime(env_params={
        "enable_multi_possession": True,
        "episode_end_mode": episode_end_mode,
    })
    game_state = GameState()
    offensive_winner = runtime._team_ids(True)[0]
    defensive_winner = runtime._team_ids(False)[0]
    runtime.episode_rebounds = [
        {"attempt": True, "offensive": True, "defensive": False, "winner": offensive_winner},
        {"attempt": True, "offensive": False, "defensive": True, "winner": defensive_winner},
        {"attempt": True, "offensive": False, "defensive": True, "winner": offensive_winner},
    ]
    runtime._box_score_players[str(offensive_winner)].update(orb=1, drb=1, reb=2)
    runtime._box_score_players[str(defensive_winner)].update(drb=1, reb=1)
    # The last tick ends the game without a rebound. Both teams have rebounded
    # earlier, including a defensive rebound by the initial offensive roster.
    runtime.last_action_results = runtime._empty_action_results()
    assert "episode_rebounds" not in runtime._fast_game_state(game_state)
    runtime.state = runtime.state._replace(
        episode_ended=jnp.ones_like(runtime.state.episode_ended),
    )
    runtime._sync_environment()

    fast = runtime.get_full_game_state(game_state, compact=True)
    full = runtime.get_full_game_state(game_state)
    assert fast["done"]
    assert not fast["last_action_results"]["rebounds"]
    assert fast["episode_rebounds"] == full["episode_rebounds"] == runtime.episode_rebounds
    for field in (
        "player_shooting_skills", "player_rebound_skills",
        "player_rebound_skill_specialists", "player_episode_skills",
    ):
        assert fast[field] == full[field]
        assert fast[field]
    for team, ids in (("team_a", runtime._team_ids(True)), ("team_b", runtime._team_ids(False))):
        for skill in ("layup", "three_pt", "dunk"):
            assert fast[f"{team}_shooting_pct_by_player"][skill] == [
                full["player_shooting_skills"][str(pid)][skill] for pid in ids
            ]
    orb = sum(int(row["offensive"]) for row in fast["episode_rebounds"])
    drb = sum(int(row["defensive"]) for row in fast["episode_rebounds"])
    assert orb == sum(team["totals"]["orb"] for team in fast["box_score"].values()) == 1
    assert drb == sum(team["totals"]["drb"] for team in fast["box_score"].values()) == 2
    assert 100 * drb / (orb + drb) == pytest.approx(66.6666667)
    # Saved replay snapshots must not change with the next episode's history.
    runtime.episode_rebounds.clear()
    assert len(fast["episode_rebounds"]) == 3


def test_jax_dev_runtime_labels_rebound_win_probability_observation_features():
    runtime = _make_runtime()
    runtime.raw_model.spec = _FakeSpec(rebound_win_prob_features=True)
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    state = runtime.get_full_game_state(game_state, include_policy_probs=False)
    obs_tokens = state["obs_tokens"]

    assert len(obs_tokens["globals"]) == 8
    assert len(obs_tokens["globals_labels"]) == len(obs_tokens["globals"])
    assert obs_tokens["globals_labels"][-1] == "offensive_rebound_probability"
    assert len(obs_tokens["players"][0]) == 19


def test_jax_dev_runtime_rebound_distribution_excludes_off_court_players():
    runtime = _make_runtime()
    off_court_player = int(runtime.offense_ids[0])
    positions = np.asarray(runtime.state.positions).copy()
    positions[0, off_court_player] = np.asarray(runtime.static.inbound_position)
    runtime.state = runtime.state._replace(
        positions=jnp.asarray(positions, dtype=jnp.int32),
    )

    rows, winner_prob, _contest = runtime._rebound_winner_probabilities_payload(
        sampled_target_cell=0,
        winner=off_court_player,
        next_state=runtime.state,
    )

    assert rows
    assert all(int(row["player_id"]) != off_court_player for row in rows)
    assert winner_prob == pytest.approx(0.0)


def test_state_snapshot_dispatches_to_jax_runtime(monkeypatch):
    class DummyRuntime:
        def __init__(self):
            self.kwargs = None

        def get_full_game_state(self, game_state, **kwargs):
            self.kwargs = dict(kwargs)
            return {"source": "jax-runtime"}

    fresh = GameState()
    runtime = DummyRuntime()
    fresh.jax_runtime = runtime
    monkeypatch.setattr(backend_state, "game_state", fresh)

    payload = backend_state.get_full_game_state(
        include_policy_probs=True,
        include_action_values=True,
        include_state_values=True,
    )

    assert payload == {"source": "jax-runtime"}
    assert runtime.kwargs == {
        "include_policy_probs": True,
        "include_action_values": True,
        "include_state_values": True,
    }


def test_step_route_dispatches_to_jax_runtime(monkeypatch):
    class DummyRuntime:
        def __init__(self):
            self.called = False

        def step(self, request, game_state):
            self.called = True
            return {"status": "success", "source": "jax-runtime"}

    fresh = GameState()
    fresh.jax_runtime = DummyRuntime()
    fresh.env = _ExplodingPythonEnv()
    monkeypatch.setattr(backend_state, "game_state", fresh)
    monkeypatch.setattr(lifecycle_routes, "game_state", fresh)

    body = lifecycle_routes.step(ActionRequest(actions={}))

    assert body == {"status": "success", "source": "jax-runtime"}
    assert fresh.jax_runtime.called is True


def test_jax_dev_runtime_step_does_not_call_python_env_step(monkeypatch):
    runtime = _make_runtime()
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE
    game_state.obs = runtime.observation_dict()

    runtime.environment.step = _ExplodingPythonEnv().step
    choose_calls = 0
    original_choose = runtime._choose_joint_policy_actions

    def spy_choose_joint_policy_actions(*, player_deterministic, opponent_deterministic):
        nonlocal choose_calls
        choose_calls += 1
        return original_choose(
            player_deterministic=player_deterministic,
            opponent_deterministic=opponent_deterministic,
        )

    monkeypatch.setattr(runtime, "_choose_joint_policy_actions", spy_choose_joint_policy_actions)

    before_positions = list(runtime.positions)
    body = runtime.step(
        ActionRequest(
            actions={},
            player_deterministic=True,
            opponent_deterministic=True,
        ),
        game_state,
    )

    assert body["status"] == "success"
    assert runtime.last_step_output is not None
    assert isinstance(body["state"]["positions"], list)
    assert len(body["state"]["positions"]) == runtime.n_players
    assert game_state.actions_log
    assert np.asarray(runtime.positions).shape == np.asarray(before_positions).shape
    assert choose_calls == 2
    assert {
        str(pid): probs
        for pid, probs in runtime._last_policy_probs.items()
    } == body["state"]["policy_probabilities"]


def test_jax_dev_runtime_replace_policies_refreshes_policy_outputs():
    runtime = _make_runtime()
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE
    game_state.obs = runtime.observation_dict()

    _, old_probs = runtime._choose_joint_policy_actions(
        player_deterministic=True,
        opponent_deterministic=True,
    )
    runtime._last_attention_payload = {"stale": True}
    runtime._last_selector_transition = {"stale": True}
    runtime._playbook_batch_runner_cache = {"spec": runtime.raw_model.spec, "runner": object()}

    new_policy = _FakeRawJaxModel(action_bias=0)
    runtime.replace_policies(
        unified_policy=new_policy,
        opponent_policy=new_policy,
        game_state=game_state,
    )

    assert runtime.unified_policy is new_policy
    assert runtime.opponent_policy is new_policy
    assert runtime.raw_model is new_policy
    assert runtime._last_policy_probs is None
    assert runtime._last_attention_payload is None
    assert runtime._last_selector_transition is None
    assert runtime._playbook_batch_runner_cache is None
    assert game_state.env is runtime.environment
    assert game_state.obs is not None

    _, new_probs = runtime._choose_joint_policy_actions(
        player_deterministic=True,
        opponent_deterministic=True,
    )
    first_player = runtime.offense_ids[0]
    assert new_probs[first_player][0] > old_probs[first_player][0]



def test_jax_dev_runtime_replace_policies_refreshes_jax_static_env_from_metadata():
    runtime = _make_runtime(
        env_params={
            "rebound_target_temperature": 0.25,
            "rebound_winner_temperature": 0.25,
        }
    )
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE
    game_state.obs = runtime.observation_dict()

    new_policy = _FakeRawJaxModel(
        metadata={
            "policy_spec": {"model_type": "mlp"},
            "env_config": {
                "enable_rebounds": False,
                "rebound_target_temperature": 0.75,
                "rebound_winner_temperature": 0.5,
                "offensive_rebound_shot_clock_reset": 13,
                "multi_possession_use_inbounds": False,
            },
        }
    )
    runtime.replace_policies(
        unified_policy=new_policy,
        opponent_policy=new_policy,
        game_state=game_state,
    )

    assert runtime.env_params["enable_rebounds"] is False
    assert runtime.environment.enable_rebounds is False
    assert float(np.asarray(runtime.static.rebound_target_temperature)) == pytest.approx(0.75)
    assert float(np.asarray(runtime.static.rebound_winner_temperature)) == pytest.approx(0.5)
    assert int(np.asarray(runtime.static.offensive_rebound_shot_clock_reset)) == 13
    assert runtime.env_params["multi_possession_use_inbounds"] is False
    assert int(np.asarray(runtime.static.multi_possession_use_inbounds)) == 0

    runtime.env_params["enable_rebounds"] = True
    runtime.environment.enable_rebounds = True
    non_rebound_policy = _FakeRawJaxModel(
        metadata={
            "policy_spec": {"model_type": "mlp"},
            "env_config": {},
        }
    )
    runtime.replace_policies(
        unified_policy=non_rebound_policy,
        opponent_policy=non_rebound_policy,
        game_state=game_state,
    )

    assert runtime.env_params["enable_rebounds"] is False
    assert runtime.environment.enable_rebounds is False
    assert int(np.asarray(runtime.static.enable_rebounds)) == 0


def test_jax_dev_runtime_self_play_respects_requested_template_seed():
    runtime = _make_runtime()
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    body = runtime.start_self_play(
        StartSelfPlayRequest(template_seed=4242),
        game_state,
    )

    assert body["status"] == "success"
    assert body["seed"] == 4242
    assert game_state.replay_seed == 4242


def test_jax_dev_runtime_self_play_without_template_preserves_current_board():
    runtime = _make_runtime()
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    cells = [
        tuple(int(v) for v in cell)
        for cell in sorted(runtime.environment._move_mask_by_cell.keys())
        if tuple(cell) != tuple(runtime.environment.basket_position)
    ][: runtime.n_players]
    runtime.apply_resolved_start_template(
        {
            "initial_positions": cells,
            "ball_holder": 1,
            "shot_clock": 18,
        },
        game_state,
    )

    body = runtime.start_self_play(StartSelfPlayRequest(), game_state)

    assert body["status"] == "success"
    assert body["start_template"] is None
    assert runtime.positions == cells
    assert runtime.ball_holder == 1
    assert runtime.shot_clock == 18
    assert game_state.replay_initial_positions == cells
    assert game_state.replay_ball_holder == 1
    assert game_state.replay_shot_clock == 18


def test_jax_dev_runtime_rejects_stale_self_play_steps_without_recording_them():
    runtime = _make_runtime()
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    first = runtime.start_self_play(StartSelfPlayRequest(), game_state)
    stale_session_id = first["replay_session_id"]
    second = runtime.start_self_play(StartSelfPlayRequest(), game_state)
    active_session_id = second["replay_session_id"]
    positions_before = np.asarray(runtime.state.positions).copy()
    history_before = list(game_state.episode_states)

    with pytest.raises(ValueError, match="earlier episode"):
        runtime.step(
            ActionRequest(
                actions={},
                player_deterministic=True,
                opponent_deterministic=True,
                replay_session_id=stale_session_id,
            ),
            game_state,
        )

    np.testing.assert_array_equal(np.asarray(runtime.state.positions), positions_before)
    assert game_state.replay_session_id == active_session_id
    assert game_state.episode_states == history_before

    body = runtime.step(
        ActionRequest(
            actions={},
            player_deterministic=True,
            opponent_deterministic=True,
            replay_session_id=active_session_id,
        ),
        game_state,
    )
    assert body["state"]["replay_session_id"] == active_session_id
    assert body["state"]["last_action_results"]["pre_action_positions"] == positions_before[0].tolist()


def test_jax_dev_runtime_fast_self_play_returns_board_state_with_value_overlay_only(monkeypatch):
    runtime = _make_runtime()
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    expected_values = {"offensive_value": 0.25, "defensive_value": -0.25}

    monkeypatch.setattr(runtime, "state_values", lambda: dict(expected_values))
    monkeypatch.setattr(
        runtime,
        "prepare_fast_mode",
        lambda: {"ready": True, "warming": False, "error": None},
    )
    runtime._fast_kernel_ready = True

    start = runtime.start_self_play(StartSelfPlayRequest(fast_mode=True), game_state)

    assert start["status"] == "success"
    assert start["state"]["fast_mode"] is True
    assert "policy_probabilities" not in start["state"]
    assert start["state"]["state_values"] == expected_values
    assert "obs_tokens" not in start["state"]
    assert "training_params" in start["state"]
    assert len(start["state"]["player_shooting_skills"]) == runtime.n_players
    assert len(start["state"]["player_rebound_skills"]) == runtime.n_players
    assert len(start["state"]["player_rebound_skill_specialists"]) == runtime.n_players
    assert len(start["state"]["player_episode_skills"]) == runtime.n_players
    from basketworld_jax.eval.skills import ACTIVE_PLAYER_SKILL_REGISTRY
    assert set(start["state"]["player_episode_skills"]["0"]) == set(ACTIVE_PLAYER_SKILL_REGISTRY.keys)
    assert start["state"]["shot_defense_parameters"]["rim_protection_enabled"] is False
    assert len(start["state"]["team_a_shooting_pct_by_player"]["layup"]) == runtime.n_players // 2
    assert len(start["state"]["team_b_shooting_pct_by_player"]["layup"]) == runtime.n_players // 2
    assert start["state"]["episode_parameters"]["shot"] == start["state"]["shot_params"]
    assert start["state"]["episode_parameters"]["rebound"] == start["state"]["rebound_runtime"]
    assert isinstance(start["state"]["play_name_map"], dict)
    assert "intent_active_current" in start["state"]
    assert "intent_index_current" in start["state"]
    assert "current_play_name" in start["state"]
    assert "intent_age" in start["state"]
    assert "intent_commitment_remaining" in start["state"]
    assert "selector_segment_index_current" in start["state"]
    assert "selector_transition" in start["state"]

    # The production Fast Mode path uses a cached JIT kernel.  Disable JIT for
    # this serialization-focused test so CI does not spend minutes compiling
    # the full environment just to validate the compact response contract.
    with runtime.jax.disable_jit():
        body = runtime.step(
            ActionRequest(
                actions={},
                player_deterministic=True,
                opponent_deterministic=True,
                fast_mode=True,
            ),
            game_state,
        )

    state = body["state"]
    assert body["status"] == "success"
    assert state["fast_mode"] is True
    assert len(state["positions"]) == runtime.n_players
    assert len(state["action_mask"]) == runtime.n_players
    assert state["starting_offense_team"] in {"team_a", "team_b"}
    assert runtime._fast_action_mask is not None
    assert "last_action_results" in state
    assert "policy_probabilities" not in state
    assert state["state_values"] == expected_values
    assert "pre_step_state_values" not in body
    assert "episode_parameters" not in state
    assert "offense_shooting_pct_by_player" in state
    assert "player_episode_skills" not in state
    assert "intent_active_current" in state
    assert "intent_index_current" in state
    assert "current_play_name" in state
    assert "intent_age" in state
    assert "intent_commitment_remaining" in state
    assert "selector_segment_index_current" in state
    assert "selector_transition" in state
    assert len(state["ep_by_player"]) == runtime.n_players
    np.testing.assert_allclose(
        state["ep_by_player"],
        runtime.expected_points(),
        rtol=1e-6,
        atol=1e-6,
    )
    profile = build_shot_profile_batch(runtime.static, runtime.state, runtime.jnp)
    expected_shot_probability = np.asarray(
        runtime.jax.device_get(profile["probability"][0]),
        dtype=np.float32,
    )[state["ball_holder"]]
    assert state["ball_handler_shot_probability"] == pytest.approx(
        float(expected_shot_probability)
    )

    # The compact payload must be live rather than episode metadata retained
    # by the frontend's Fast Mode state merge.
    player_id = 0
    runtime.static = runtime.static._replace(
        shot_pressure_enabled=jnp.asarray(0, dtype=jnp.int8),
    )
    positions = np.asarray(runtime.state.positions, dtype=np.int32).copy()
    basket = np.asarray(runtime.static.basket_position, dtype=np.int32)
    positions[0, player_id] = basket
    runtime.state = runtime.state._replace(
        positions=jnp.asarray(positions, dtype=jnp.int32),
    )
    runtime._fast_ep_by_player = None
    runtime._fast_shot_probability = None
    near_ep = runtime._fast_game_state(game_state)["ep_by_player"][player_id]

    cells = np.asarray(runtime.static.cell_coords, dtype=np.int32)
    deltas = cells - basket[None, :]
    distances = (
        np.abs(deltas[:, 0])
        + np.abs(deltas[:, 1])
        + np.abs(deltas[:, 0] + deltas[:, 1])
    ) // 2
    positions[0, player_id] = cells[int(np.argmax(distances))]
    runtime.state = runtime.state._replace(
        positions=jnp.asarray(positions, dtype=jnp.int32),
    )
    runtime._fast_ep_by_player = None
    runtime._fast_shot_probability = None
    far_ep = runtime._fast_game_state(game_state)["ep_by_player"][player_id]

    assert near_ep != pytest.approx(far_ep)


def test_jax_dev_runtime_fast_mode_warmup_accepts_shot_probability_output(monkeypatch):
    runtime = _make_runtime()

    class _ImmediateThread:
        def __init__(self, *, target, **_kwargs):
            self._target = target

        def start(self):
            self._target()

    def _runner(*_args):
        return (
            None,
            jnp.zeros((1, runtime.n_players, 14), dtype=jnp.int8),
            jnp.zeros((1, runtime.n_players), dtype=jnp.float32),
            jnp.zeros((1, runtime.n_players), dtype=jnp.float32),
        )

    monkeypatch.setattr(runtime, "_compiled_step_batch_minimal", lambda: _runner)
    monkeypatch.setattr(
        "app.backend.jax_dev_runtime.threading.Thread",
        _ImmediateThread,
    )

    status = runtime.prepare_fast_mode()

    assert status == {"ready": True, "warming": False, "error": None}


def _make_selector_runtime_and_state():
    runtime = _make_runtime(
        env_params={
            "enable_intent_learning": True,
            "num_intents": 8,
            "intent_commitment_steps": 4,
        }
    )
    runtime.raw_model.spec = _FakeSpec(intent_selector_enabled=True, num_intents=8)
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE
    game_state.self_play_active = True
    game_state.mlflow_training_params = {
        "intent_selector_enabled": True,
        "intent_selector_multiselect_enabled": True,
        "intent_selector_alpha_end": 1.0,
        "intent_selector_eps_end": 0.0,
        "intent_selector_min_play_steps": 3,
    }
    game_state.obs = runtime.observation_dict()
    return runtime, game_state


def _make_multi_possession_selector_runtime_and_state():
    player_policy = _FakeRawJaxModel()
    opponent_policy = _FakeRawJaxModel()
    selector_spec = _FakeSpec(
        intent_selector_enabled=True,
        num_intents=8,
        multi_possession_features=True,
    )
    player_policy.spec = selector_spec
    opponent_policy.spec = selector_spec
    runtime = JaxDevRuntime(
        required_params={"players": 3},
        env_params={
            "allow_dunks": True,
            "pass_mode": "pointer_targeted",
            "training_team": Team.OFFENSE,
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
            "enable_intent_learning": True,
            "num_intents": 8,
            "intent_commitment_steps": 4,
        },
        unified_policy=player_policy,
        opponent_policy=opponent_policy,
        user_team=Team.OFFENSE,
        rng_seed=17,
    )
    runtime.reset(seed=17)
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE
    game_state.self_play_active = True
    game_state.mlflow_training_params = {
        "intent_selector_enabled": True,
        "intent_selector_multiselect_enabled": True,
        "intent_selector_alpha_end": 1.0,
        "intent_selector_eps_end": 0.0,
        "intent_selector_min_play_steps": 3,
    }
    game_state.obs = runtime.observation_dict()
    return runtime, game_state, player_policy, opponent_policy


def _install_jax_runtime_session(monkeypatch, runtime: JaxDevRuntime | None = None):
    runtime = runtime or _make_runtime(
        env_params={
            "enable_intent_learning": True,
            "num_intents": 8,
            "intent_commitment_steps": 4,
        }
    )
    fresh = GameState()
    fresh.jax_runtime = runtime
    fresh.env = runtime.environment
    fresh.unified_policy = runtime.unified_policy
    fresh.defense_policy = runtime.opponent_policy
    fresh.user_team = Team.OFFENSE
    fresh.obs = runtime.observation_dict()
    fresh.episode_rewards = {"offense": 0.0, "defense": 0.0}
    fresh.mlflow_training_params = {
        "intent_selector_enabled": True,
        "intent_selector_multiselect_enabled": True,
        "intent_selector_alpha_end": 1.0,
        "intent_selector_eps_end": 0.0,
        "intent_selector_min_play_steps": 3,
    }
    monkeypatch.setattr(backend_state, "game_state", fresh)
    monkeypatch.setattr(admin_routes, "game_state", fresh)
    monkeypatch.setattr(lifecycle_routes, "game_state", fresh)
    return runtime, fresh


def test_counterfactual_snapshot_restores_jax_runtime_state(monkeypatch):
    runtime, game_state = _install_jax_runtime_session(monkeypatch)
    runtime.set_offense_intent_state(
        active=True,
        intent_index=2,
        intent_age=1,
        intent_commitment_remaining=3,
        game_state=game_state,
    )
    baseline_positions = list(runtime.positions)
    baseline_ball_holder = runtime.ball_holder
    baseline_shot_clock = runtime.shot_clock
    baseline_intent = int(runtime.environment.intent_index)

    capture_body = admin_routes.capture_counterfactual_snapshot_route()

    assert capture_body["status"] == "success"
    assert capture_body["snapshot"]["available"] is True
    assert capture_body["state"]["counterfactual_snapshot_available"] is True
    assert capture_body["state"]["counterfactual_snapshot_shot_clock"] == baseline_shot_clock
    assert capture_body["state"]["counterfactual_snapshot_ball_holder"] == baseline_ball_holder
    assert capture_body["state"]["counterfactual_snapshot_intent_index"] == baseline_intent
    assert game_state.counterfactual_snapshot["env"] is None
    assert "environment" not in game_state.counterfactual_snapshot["jax_runtime"]
    assert isinstance(
        game_state.counterfactual_snapshot["jax_runtime"]["environment_config"],
        type(runtime.environment_config),
    )

    runtime.set_offense_intent_state(
        active=True,
        intent_index=6,
        intent_age=3,
        intent_commitment_remaining=1,
        game_state=game_state,
    )
    runtime.state = runtime.state._replace(
        positions=jnp.asarray([[(9, 9)] * runtime.n_players], dtype=jnp.int32),
        ball_holder=jnp.asarray([1], dtype=jnp.int32),
        shot_clock=jnp.asarray([3], dtype=jnp.int32),
    )
    runtime._sync_environment()
    game_state.env = runtime.environment
    game_state.obs = runtime.observation_dict()

    backend_state.restore_counterfactual_snapshot()

    assert game_state.env is runtime.environment
    assert runtime.positions == baseline_positions
    assert runtime.ball_holder == baseline_ball_holder
    assert runtime.shot_clock == baseline_shot_clock
    assert int(runtime.environment.intent_index) == baseline_intent
    assert game_state.obs is not None


def test_replay_counterfactual_snapshot_route_uses_jax_runtime_snapshot(monkeypatch):
    runtime, _game_state = _install_jax_runtime_session(monkeypatch)
    backend_state.capture_counterfactual_snapshot()

    first = admin_routes.replay_counterfactual_snapshot_route(
        ReplayCounterfactualRequest(
            player_deterministic=True,
            opponent_deterministic=True,
            max_steps=3,
        )
    )
    backend_state.restore_counterfactual_snapshot()
    second = admin_routes.replay_counterfactual_snapshot_route(
        ReplayCounterfactualRequest(
            player_deterministic=True,
            opponent_deterministic=True,
            max_steps=3,
        )
    )

    assert first["status"] == "success"
    assert second["status"] == "success"
    assert first["steps_taken"] == second["steps_taken"]
    assert first["state"]["positions"] == second["state"]["positions"]
    assert first["state"]["shot_clock"] == second["state"]["shot_clock"]
    assert runtime.last_step_output is not None


def test_playbook_analysis_route_dispatches_to_jax_batch(monkeypatch):
    runtime, game_state = _install_jax_runtime_session(monkeypatch)
    backend_state.capture_counterfactual_snapshot()
    calls: list[int] = []

    def fake_run_jax_playbook_batch(**kwargs):
        intent_index = int(kwargs["intent_indices"][0])
        calls.append(intent_index)
        panel = admin_routes._init_playbook_panel_accumulator(kwargs["offense_ids"])
        panel["num_rollouts"] = 1
        return {intent_index: panel}, {
            "used_jax_fast_path": True,
            "compiled_batch_size": 1,
        }

    monkeypatch.setattr(admin_routes, "_can_run_jax_playbook_batch", lambda _runtime: True)
    monkeypatch.setattr(admin_routes, "_run_jax_playbook_batch", fake_run_jax_playbook_batch)

    body = admin_routes.playbook_analysis_route(
        PlaybookAnalysisRequest(
            intent_indices=[1],
            num_rollouts=1,
            max_steps=1,
            use_snapshot=True,
            player_deterministic=True,
            opponent_deterministic=True,
        )
    )

    assert body["status"] == "success"
    assert body["used_parallel"] is False
    assert body["used_jax_fast_path"] is True
    assert calls == [1]
    assert body["panels"][0]["intent_index"] == 1
    assert game_state.env is runtime.environment


def test_jax_dev_runtime_self_play_reselects_after_commitment_timeout(monkeypatch):
    runtime, game_state = _make_selector_runtime_and_state()
    runtime.set_offense_intent_state(
        active=True,
        intent_index=2,
        intent_age=4,
        intent_commitment_remaining=0,
        game_state=game_state,
    )
    monkeypatch.setattr(
        runtime,
        "_sample_selector_intent",
        lambda _game_state: {
            "intent_index": 5,
            "used_selector": True,
            "alpha": 1.0,
            "eps": 0.0,
            "value": 0.25,
        },
    )
    monkeypatch.setattr(runtime, "_selector_preferences", lambda _game_state: None)

    body = runtime.step(
        ActionRequest(actions={}, player_deterministic=True, opponent_deterministic=True),
        game_state,
    )

    assert body["status"] == "success"
    assert body["selector_transition"]["reason"] == "commitment_timeout"
    assert body["selector_transition"]["intent_index"] == 5
    assert body["state"]["intent_index_current"] == 5
    assert body["state"]["intent_age"] == 1
    assert body["state"]["intent_commitment_remaining"] == 3
    assert body["state"]["selector_last_boundary_reason"] == "commitment_timeout"
    assert game_state.selector_segment_index == 1


def test_jax_dev_runtime_reselection_can_sample_same_intent(monkeypatch):
    runtime, game_state = _make_selector_runtime_and_state()
    runtime.set_offense_intent_state(
        active=True,
        intent_index=2,
        intent_age=4,
        intent_commitment_remaining=0,
        game_state=game_state,
    )
    monkeypatch.setattr(
        runtime,
        "_sample_selector_intent",
        lambda _game_state: {
            "intent_index": 2,
            "used_selector": True,
            "alpha": 1.0,
            "eps": 0.0,
            "value": 0.25,
        },
    )
    monkeypatch.setattr(runtime, "_selector_preferences", lambda _game_state: None)

    body = runtime.step(
        ActionRequest(actions={}, player_deterministic=True, opponent_deterministic=True),
        game_state,
    )

    assert body["status"] == "success"
    assert body["selector_transition"]["reason"] == "commitment_timeout"
    assert body["selector_transition"]["previous_intent_index"] == 2
    assert body["selector_transition"]["intent_index"] == 2
    assert body["selector_transition"]["changed_intent"] is False
    assert body["state"]["intent_index_current"] == 2
    assert body["state"]["selector_last_boundary_reason"] == "commitment_timeout"
    assert game_state.selector_segment_index == 1


def test_jax_dev_runtime_forces_learned_selector_for_interactive_sampling(monkeypatch):
    runtime, game_state = _make_selector_runtime_and_state()
    game_state.mlflow_training_params.update(
        {
            "intent_selector_alpha_start": 0.0,
            "intent_selector_alpha_end": 0.0,
            "intent_selector_eps_end": 0.0,
        }
    )
    monkeypatch.setattr(
        runtime,
        "_selector_distribution",
        lambda _game_state: {
            "mixed_probs_device": jnp.asarray([0.0, 1.0, 0.0, 0.0], dtype=jnp.float32),
            "alpha": runtime._selector_alpha_eps(_game_state)[0],
            "eps": runtime._selector_alpha_eps(_game_state)[1],
            "value": 0.0,
            "num_intents": 4,
        },
    )

    selection = runtime._sample_selector_intent(game_state)
    debug = runtime._selector_debug_payload(game_state)

    assert selection["used_selector"] is True
    assert selection["intent_index"] == 1
    assert selection["alpha"] == pytest.approx(1.0)
    assert debug["alpha_current"] == pytest.approx(1.0)
    assert debug["training_alpha_current"] == pytest.approx(0.0)
    assert debug["force_learned_runtime"] is True


def test_jax_dev_runtime_selector_multiselect_prefers_checkpoint_metadata():
    runtime = _make_runtime(
        env_params={
            "enable_intent_learning": True,
            "num_intents": 8,
            "intent_commitment_steps": 4,
        }
    )
    runtime.raw_model.spec = _FakeSpec(intent_selector_enabled=True, num_intents=8)
    runtime.raw_model.metadata = {
        "policy_spec": {
            "model_type": "mlp",
            "intent_selector_enabled": True,
        },
        "trainer_config": {
            "intent_selector_enabled": True,
            "intent_selector_multiselect_enabled": True,
            "intent_selector_min_play_steps": 4,
            "intent_selector_alpha_end": 1.0,
            "intent_selector_eps_end": 0.0,
        },
    }
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.user_team = Team.OFFENSE
    game_state.mlflow_training_params = {
        "intent_selector_enabled": True,
        # Simulates a default produced by training-param extraction when the
        # checkpoint metadata carries the real static selector setting.
        "intent_selector_multiselect_enabled": False,
        "intent_selector_min_play_steps": 3,
    }

    debug = runtime._selector_debug_payload(game_state)

    assert debug["runtime_enabled"] is True
    assert debug["multiselect_enabled"] is True
    assert debug["min_play_steps"] == 4


@pytest.mark.parametrize("shot_type,is_dunk", [(SHOT_TYPE_DUNK, True), (2, False)])
def test_jax_dev_runtime_action_results_preserve_assisted_shot_metadata(shot_type, is_dunk):
    runtime = _make_runtime()
    prev_state = runtime.state
    out = SimpleNamespace(
        state=prev_state,
        shot_attempt=np.asarray([1], dtype=np.int8),
        shot_shooter=np.asarray([1], dtype=np.int32),
        shot_value=np.asarray([2.0], dtype=np.float32),
        shot_expected_points=np.asarray([1.4], dtype=np.float32),
        shot_distance=np.asarray([0.0], dtype=np.float32),
        shot_success=np.asarray([1], dtype=np.int8),
        shot_type=np.asarray([shot_type], dtype=np.int32),
        assist=np.asarray([1], dtype=np.int8),
        potential_assist=np.asarray([1], dtype=np.int8),
        assist_passer=np.asarray([0], dtype=np.int32),
        pass_attempt=np.asarray([0], dtype=np.int8),
        turnover=np.asarray([0], dtype=np.int8),
        offensive_three_seconds=np.asarray([0], dtype=np.int8),
        defensive_lane_violation=np.asarray([0], dtype=np.int8),
    )

    results = runtime._action_results_from_step(prev_state, out)

    shot = results["shots"]["1"]
    assert shot["success"] is True
    assert shot["distance"] == 0
    assert shot["is_dunk"] is is_dunk
    assert shot["is_three"] is False
    assert shot["assist_full"] is True
    assert shot["assist_potential"] is True
    assert shot["assist_passer_id"] == 0


def test_jax_dev_runtime_turn_step_does_not_reselect_at_episode_start(monkeypatch):
    runtime, game_state = _make_selector_runtime_and_state()
    game_state.self_play_active = False
    runtime.set_offense_intent_state(
        active=True,
        intent_index=2,
        intent_age=0,
        intent_commitment_remaining=4,
        game_state=game_state,
    )
    monkeypatch.setattr(
        runtime,
        "_sample_selector_intent",
        lambda _game_state: pytest.fail("episode start should not sample during step"),
    )
    monkeypatch.setattr(runtime, "_selector_preferences", lambda _game_state: None)

    body = runtime.step(
        ActionRequest(actions={}, player_deterministic=True, opponent_deterministic=True),
        game_state,
    )

    assert body["status"] == "success"
    assert body["selector_transition"] is None
    assert body["state"]["intent_index_current"] == 2
    assert body["state"]["intent_age"] == 1
    assert body["state"]["intent_commitment_remaining"] == 3
    assert body["state"]["selector_last_boundary_reason"] is None
    assert game_state.selector_segment_index == 0


def test_jax_dev_runtime_multi_possession_reselects_on_first_live_possession_tick(
    monkeypatch,
):
    runtime, game_state, player_policy, opponent_policy = (
        _make_multi_possession_selector_runtime_and_state()
    )
    runtime.state = runtime.state._replace(
        offense_team=jnp.asarray([TEAM_B], dtype=jnp.int32),
        intent_active=jnp.asarray([1], dtype=jnp.int8),
        intent_index=jnp.asarray([2], dtype=jnp.int32),
        intent_age=jnp.asarray([0], dtype=jnp.int32),
        intent_commitment_remaining=jnp.asarray([4], dtype=jnp.int32),
        step_count=jnp.asarray([9], dtype=jnp.int32),
        game_phase=jnp.asarray([GAME_PHASE_AWAITING_INBOUND], dtype=jnp.int32),
    )
    monkeypatch.setattr(
        runtime,
        "_sample_selector_intent",
        lambda _game_state: {
            "intent_index": 5,
            "used_selector": True,
            "alpha": 1.0,
            "eps": 0.0,
            "value": 0.25,
        },
    )

    assert runtime._selector_runtime_enabled(game_state) is True
    assert runtime._selector_policy_for_current_offense() is opponent_policy
    assert runtime._maybe_apply_selector_boundary(game_state) is None

    runtime.state = runtime.state._replace(
        game_phase=jnp.asarray([GAME_PHASE_LIVE], dtype=jnp.int32),
    )
    transition = runtime._maybe_apply_selector_boundary(game_state)

    assert transition is not None
    assert transition["reason"] == "possession_start"
    assert transition["previous_intent_index"] == 2
    assert transition["intent_index"] == 5
    assert game_state.selector_segment_index == 1
    assert game_state.selector_last_boundary_reason == "possession_start"
    assert int(np.asarray(runtime.state.intent_index)[0]) == 5

    runtime.state = runtime.state._replace(
        offense_team=jnp.asarray([TEAM_A], dtype=jnp.int32),
    )
    assert runtime._selector_policy_for_current_offense() is player_policy


def test_jax_dev_runtime_turn_step_reselects_after_commitment_timeout(monkeypatch):
    runtime, game_state = _make_selector_runtime_and_state()
    game_state.self_play_active = False
    runtime.set_offense_intent_state(
        active=True,
        intent_index=2,
        intent_age=4,
        intent_commitment_remaining=0,
        game_state=game_state,
    )
    monkeypatch.setattr(
        runtime,
        "_sample_selector_intent",
        lambda _game_state: {
            "intent_index": 4,
            "used_selector": True,
            "alpha": 1.0,
            "eps": 0.0,
            "value": 0.5,
        },
    )
    monkeypatch.setattr(runtime, "_selector_preferences", lambda _game_state: None)

    body = runtime.step(
        ActionRequest(actions={}, player_deterministic=True, opponent_deterministic=True),
        game_state,
    )

    assert body["status"] == "success"
    assert body["selector_transition"]["reason"] == "commitment_timeout"
    assert body["selector_transition"]["intent_index"] == 4
    assert body["state"]["intent_index_current"] == 4
    assert body["state"]["selector_last_boundary_reason"] == "commitment_timeout"


def test_jax_dev_runtime_reselects_after_natural_commitment_expiry(monkeypatch):
    runtime, game_state = _make_selector_runtime_and_state()
    runtime.set_offense_intent_state(
        active=True,
        intent_index=2,
        intent_age=3,
        intent_commitment_remaining=1,
        game_state=game_state,
    )
    selections = iter(
        [
            {
                "intent_index": 4,
                "used_selector": True,
                "alpha": 1.0,
                "eps": 0.0,
                "value": 0.5,
            }
        ]
    )
    monkeypatch.setattr(runtime, "_sample_selector_intent", lambda _game_state: next(selections))
    monkeypatch.setattr(runtime, "_selector_preferences", lambda _game_state: None)

    first = runtime.step(
        ActionRequest(actions={}, player_deterministic=True, opponent_deterministic=True),
        game_state,
    )
    second = runtime.step(
        ActionRequest(actions={}, player_deterministic=True, opponent_deterministic=True),
        game_state,
    )

    assert first["status"] == "success"
    assert first["selector_transition"] is None
    assert first["state"]["intent_active_current"] is True
    assert first["state"]["intent_commitment_remaining"] == 0
    assert second["status"] == "success"
    assert second["selector_transition"]["reason"] == "commitment_timeout"
    assert second["selector_transition"]["intent_index"] == 4
    assert second["state"]["intent_index_current"] == 4
    assert second["state"]["selector_last_boundary_reason"] == "commitment_timeout"


def test_jax_dev_runtime_self_play_ignores_completed_pass_before_min_play(monkeypatch):
    runtime, game_state = _make_selector_runtime_and_state()
    runtime.set_offense_intent_state(
        active=True,
        intent_index=2,
        intent_age=2,
        intent_commitment_remaining=2,
        game_state=game_state,
    )
    runtime._last_completed_pass_boundary = True

    def _fail_sample(_game_state):
        raise AssertionError("completed pass before min play should not sample selector")

    monkeypatch.setattr(runtime, "_sample_selector_intent", _fail_sample)
    monkeypatch.setattr(runtime, "_selector_preferences", lambda _game_state: None)

    body = runtime.step(
        ActionRequest(actions={}, player_deterministic=True, opponent_deterministic=True),
        game_state,
    )

    assert body["status"] == "success"
    assert body["selector_transition"] is None
    assert body["state"]["intent_index_current"] == 2
    debug = body["state"]["selector_debug"]
    assert debug["min_play_steps"] == 3
    assert debug["completed_pass_min_steps_met"] is False


def test_jax_dev_runtime_self_play_reselects_after_completed_pass_boundary(monkeypatch):
    runtime, game_state = _make_selector_runtime_and_state()
    runtime.set_offense_intent_state(
        active=True,
        intent_index=2,
        intent_age=3,
        intent_commitment_remaining=2,
        game_state=game_state,
    )
    runtime._last_completed_pass_boundary = True
    monkeypatch.setattr(
        runtime,
        "_sample_selector_intent",
        lambda _game_state: {
            "intent_index": 6,
            "used_selector": True,
            "alpha": 1.0,
            "eps": 0.0,
            "value": 0.5,
        },
    )
    monkeypatch.setattr(runtime, "_selector_preferences", lambda _game_state: None)

    body = runtime.step(
        ActionRequest(actions={}, player_deterministic=True, opponent_deterministic=True),
        game_state,
    )

    assert body["status"] == "success"
    assert body["selector_transition"]["reason"] == "completed_pass"
    assert body["selector_transition"]["intent_index"] == 6
    assert body["state"]["intent_index_current"] == 6
    assert body["state"]["selector_last_boundary_reason"] == "completed_pass"


def test_jax_dev_runtime_self_play_reselects_after_offensive_rebound_boundary(monkeypatch):
    runtime, game_state = _make_selector_runtime_and_state()
    runtime.set_offense_intent_state(
        active=True,
        intent_index=2,
        intent_age=3,
        intent_commitment_remaining=2,
        game_state=game_state,
    )
    runtime._last_offensive_rebound_boundary = True
    monkeypatch.setattr(
        runtime,
        "_sample_selector_intent",
        lambda _game_state: {
            "intent_index": 7,
            "used_selector": True,
            "alpha": 1.0,
            "eps": 0.0,
            "value": 0.5,
        },
    )
    monkeypatch.setattr(runtime, "_selector_preferences", lambda _game_state: None)

    body = runtime.step(
        ActionRequest(actions={}, player_deterministic=True, opponent_deterministic=True),
        game_state,
    )

    assert body["status"] == "success"
    assert body["selector_transition"]["reason"] == "offensive_rebound"
    assert body["selector_transition"]["intent_index"] == 7
    assert body["state"]["intent_index_current"] == 7
    assert body["state"]["selector_last_boundary_reason"] == "offensive_rebound"


def test_jax_dev_runtime_unseeded_resets_advance_rng_key():
    runtime = _make_runtime(rng_seed=0, reset_seed=None)

    key0 = np.asarray(jax.device_get(runtime._rng_key))
    runtime.reset()
    key1 = np.asarray(jax.device_get(runtime._rng_key))
    runtime.reset()
    key2 = np.asarray(jax.device_get(runtime._rng_key))

    assert not np.array_equal(key0, key1)
    assert not np.array_equal(key1, key2)


def test_jax_dev_runtime_apply_resolved_template_updates_kernel_state():
    runtime = _make_runtime()
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    cells = [
        tuple(int(v) for v in cell)
        for cell in sorted(runtime.environment._move_mask_by_cell.keys())
        if tuple(cell) != tuple(runtime.environment.basket_position)
    ][: runtime.n_players]
    resolved = {
        "initial_positions": cells,
        "ball_holder": 1,
        "shot_clock": 19,
    }

    runtime.apply_resolved_start_template(resolved, game_state)

    assert runtime.positions == cells
    assert runtime.ball_holder == 1
    assert runtime.shot_clock == 19
    assert game_state.turn_start_positions == cells
    assert game_state.turn_start_ball_holder == 1
    assert game_state.turn_start_shot_clock == 19
    assert isinstance(game_state.obs, dict)


def test_jax_dev_runtime_apply_environment_edits_updates_kernel_state():
    runtime = _make_runtime()
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    cells = [
        tuple(int(v) for v in cell)
        for cell in sorted(runtime.environment._move_mask_by_cell.keys())
        if tuple(cell) != tuple(runtime.environment.basket_position)
    ][: runtime.n_players]
    runtime.environment.positions = cells
    runtime.environment.ball_holder = 1
    runtime.environment.shot_clock = 17
    runtime.environment.offense_layup_pct_by_player = [0.11, 0.22, 0.33]
    runtime.environment.offense_three_pt_pct_by_player = [0.44, 0.55, 0.66]
    runtime.environment.offense_dunk_pct_by_player = [0.77, 0.88, 0.99]

    runtime.apply_environment_edits(game_state)

    assert runtime.positions == cells
    assert runtime.ball_holder == 1
    assert runtime.shot_clock == 17
    np.testing.assert_allclose(
        np.asarray(runtime.jax.device_get(runtime.state.layup_pct))[0, runtime.offense_ids],
        [0.11, 0.22, 0.33],
    )
    np.testing.assert_allclose(
        np.asarray(runtime.jax.device_get(runtime.state.three_pt_pct))[0, runtime.offense_ids],
        [0.44, 0.55, 0.66],
    )
    np.testing.assert_allclose(
        np.asarray(runtime.jax.device_get(runtime.state.dunk_pct))[0, runtime.offense_ids],
        [0.77, 0.88, 0.99],
    )
    assert isinstance(game_state.obs, dict)


def test_apply_start_template_route_updates_jax_runtime(monkeypatch):
    class DummyRuntime:
        def __init__(self):
            self.resolved = None

        def apply_resolved_start_template(self, resolved, game_state):
            self.resolved = dict(resolved)
            game_state.obs = {"action_mask": []}

    fresh = GameState()
    runtime = DummyRuntime()
    fresh.jax_runtime = runtime
    fresh.env = _ExplodingPythonEnv()
    fresh.obs = {"action_mask": []}
    monkeypatch.setattr(backend_state, "game_state", fresh)
    monkeypatch.setattr(admin_routes, "game_state", fresh)
    monkeypatch.setattr(
        admin_routes,
        "_resolve_start_template_request",
        lambda req: (
            {
                "template_id": "wing_entry",
                "initial_positions": [(0, 0), (1, 0)],
                "ball_holder": 0,
                "shot_clock": 24,
            },
            False,
        ),
    )
    monkeypatch.setattr(
        admin_routes,
        "get_ui_game_state",
        lambda: {"positions": [(0, 0), (1, 0)], "ball_holder": 0},
    )

    body = admin_routes.apply_start_template(
        ApplyStartTemplateRequest(template_id="wing_entry", apply_to_state=True)
    )

    assert body["status"] == "success"
    assert runtime.resolved["template_id"] == "wing_entry"
    assert body["state"]["ball_holder"] == 0


def test_update_player_position_route_syncs_jax_runtime(monkeypatch):
    class DummyEnv:
        n_players = 2
        positions = [(0, 0), (1, 0)]
        episode_ended = False

        def _is_valid_position(self, q, r):
            return True

    class DummyRuntime:
        def __init__(self):
            self.synced = False

        def apply_environment_edits(self, game_state):
            self.synced = True
            game_state.obs = {"action_mask": []}

    fresh = GameState()
    runtime = DummyRuntime()
    env = DummyEnv()
    fresh.jax_runtime = runtime
    fresh.env = env
    fresh.obs = {"action_mask": []}
    monkeypatch.setattr(backend_state, "game_state", fresh)
    monkeypatch.setattr(admin_routes, "game_state", fresh)
    monkeypatch.setattr(
        admin_routes,
        "get_ui_game_state",
        lambda: {"positions": [tuple(pos) for pos in fresh.env.positions]},
    )

    body = admin_routes.update_player_position(
        UpdatePositionRequest(player_id=0, q=2, r=0)
    )

    assert body["status"] == "success"
    assert env.positions[0] == (2, 0)
    assert runtime.synced is True


def test_set_offense_skills_route_syncs_jax_runtime(monkeypatch):
    class DummyEnv:
        players_per_side = 3
        offense_layup_pct_by_player = [0.5, 0.5, 0.5]
        offense_three_pt_pct_by_player = [0.35, 0.35, 0.35]
        offense_dunk_pct_by_player = [0.8, 0.8, 0.8]

    class DummyRuntime:
        def __init__(self):
            self.synced = False

        def apply_environment_edits(self, game_state):
            self.synced = True
            game_state.obs = {"action_mask": []}

    fresh = GameState()
    runtime = DummyRuntime()
    env = DummyEnv()
    fresh.jax_runtime = runtime
    fresh.env = env
    fresh.obs = {"action_mask": []}
    fresh.sampled_offense_skills = {
        "layup": [0.5, 0.5, 0.5],
        "three_pt": [0.35, 0.35, 0.35],
        "dunk": [0.8, 0.8, 0.8],
    }
    monkeypatch.setattr(backend_state, "game_state", fresh)
    monkeypatch.setattr(admin_routes, "game_state", fresh)
    monkeypatch.setattr(
        admin_routes,
        "get_ui_game_state",
        lambda: {
            "offense_shooting_pct_by_player": {
                "layup": list(fresh.env.offense_layup_pct_by_player),
                "three_pt": list(fresh.env.offense_three_pt_pct_by_player),
                "dunk": list(fresh.env.offense_dunk_pct_by_player),
            }
        },
    )

    body = admin_routes.set_offense_skills(
        SetOffenseSkillsRequest(
            skills={
                "layup": [0.61, 0.62, 0.63],
                "three_pt": [0.41, 0.42, 0.43],
                "dunk": [0.81, 0.82, 0.83],
            }
        )
    )

    assert body["status"] == "success"
    assert runtime.synced is True
    assert env.offense_layup_pct_by_player == [0.61, 0.62, 0.63]
    assert env.offense_three_pt_pct_by_player == [0.41, 0.42, 0.43]
    assert env.offense_dunk_pct_by_player == [0.81, 0.82, 0.83]


def test_jax_dev_runtime_set_offense_intent_state_updates_kernel_state():
    runtime = _make_runtime()
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    runtime.set_offense_intent_state(
        active=True,
        intent_index=5,
        intent_age=1,
        intent_commitment_remaining=3,
        game_state=game_state,
    )
    state = runtime.get_full_game_state(game_state, include_policy_probs=False)

    assert state["intent_active_current"] is True
    assert state["intent_index_current"] == 5
    assert state["intent_age"] == 1
    assert state["intent_commitment_remaining"] == 3
    assert runtime.environment.intent_index == 5


def test_set_intent_state_route_updates_jax_runtime(monkeypatch):
    class DummyRuntime:
        def __init__(self):
            self.payload = None

        def set_offense_intent_state(self, **kwargs):
            self.payload = dict(kwargs)
            kwargs["game_state"].obs = {"action_mask": []}

    fresh = GameState()
    runtime = DummyRuntime()
    fresh.jax_runtime = runtime
    fresh.env = type(
        "IntentEnv",
        (),
        {
            "episode_ended": False,
            "enable_intent_learning": True,
            "num_intents": 8,
            "intent_commitment_steps": 4,
        },
    )()
    fresh.obs = {"action_mask": []}
    monkeypatch.setattr(backend_state, "game_state", fresh)
    monkeypatch.setattr(admin_routes, "game_state", fresh)
    monkeypatch.setattr(
        admin_routes,
        "get_ui_game_state",
        lambda: {
            "intent_active_current": True,
            "intent_index_current": 6,
        },
    )

    body = admin_routes.set_intent_state(
        SetIntentStateRequest(active=True, intent_index=6, intent_age=1)
    )

    assert body["status"] == "success"
    assert runtime.payload["active"] is True
    assert runtime.payload["intent_index"] == 6
    assert runtime.payload["intent_age"] == 1
    assert runtime.payload["intent_commitment_remaining"] == 3
    assert body["state"]["intent_index_current"] == 6


def test_jax_dev_runtime_exposes_dynamic_multi_possession_game_context():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
            "inbound_deadline_steps": 4,
        }
    )
    runtime.raw_model.spec = _FakeSpec(multi_possession_features=True)
    inbounder = runtime.defense_ids[0]
    positions = np.asarray(runtime.state.positions).copy()
    positions[0, inbounder] = np.asarray(runtime.static.inbound_position)
    runtime.state = runtime.state._replace(
        positions=jnp.asarray(positions, dtype=jnp.int32),
        offense_team=jnp.asarray([TEAM_B], dtype=jnp.int8),
        team_a_score=jnp.asarray([4.0], dtype=jnp.float32),
        team_b_score=jnp.asarray([6.0], dtype=jnp.float32),
        team_a_completed_possessions=jnp.asarray([1], dtype=jnp.int32),
        team_b_completed_possessions=jnp.asarray([2], dtype=jnp.int32),
        completed_possessions=jnp.asarray([3], dtype=jnp.int32),
        overtime_round=jnp.asarray([2], dtype=jnp.int32),
        overtime_possessions_completed=jnp.asarray([1], dtype=jnp.int32),
        overtime_starting_team=jnp.asarray([TEAM_B], dtype=jnp.int8),
        game_phase=jnp.asarray([GAME_PHASE_AWAITING_INBOUND], dtype=jnp.int8),
        inbound_team=jnp.asarray([TEAM_B], dtype=jnp.int8),
        inbound_player=jnp.asarray([inbounder], dtype=jnp.int32),
        inbound_steps_remaining=jnp.asarray([4], dtype=jnp.int32),
        clearance_achieved=jnp.asarray([0], dtype=jnp.int8),
    )
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    state = runtime.get_full_game_state(game_state, include_policy_probs=False)

    assert len(state["player_shooting_skills"]) == runtime.n_players
    assert set(state["player_shooting_skills"]["0"]) == {
        "layup",
        "three_pt",
        "dunk",
    }
    assert state["enable_multi_possession"] is True
    assert state["multi_possession_limit"] == 5
    assert state["multi_possession_overtime_round_cap"] == 5
    assert state["multi_possession_use_inbounds"] is True
    assert state["team_a_score"] == pytest.approx(4.0)
    assert state["team_b_score"] == pytest.approx(6.0)
    assert state["user_score"] == pytest.approx(4.0)
    assert state["offense_team"] == "team_b"
    assert state["offense_label"] == "ai"
    assert state["offense_ids"] == runtime.defense_ids
    assert state["defense_ids"] == runtime.offense_ids
    assert state["user_player_ids"] == runtime.offense_ids
    assert state["completed_possessions"] == 3
    assert state["user_completed_possessions"] == 1
    assert state["ai_completed_possessions"] == 2
    assert state["in_overtime"] is True
    assert state["overtime_round"] == 2
    assert state["overtime_possessions_completed"] == 1
    assert state["overtime_starting_team"] == "team_b"
    assert state["clearance_zone_cells"]
    assert state["starting_offense_team"] == "team_a"
    assert state["remaining_possessions"] == 7
    assert state["game_phase"] == "awaiting_inbound"
    assert state["inbound_player"] == inbounder
    assert state["inbound_steps_remaining"] == 4
    assert state["inbound_deadline_steps"] == 4
    assert state["start_templates_disabled"] is True
    assert state["obs_tokens"]["globals"]
    assert state["obs_tokens"]["players_labels"][-7:] == [
        "is_inbounder",
        "on_court",
        "pressure_skill",
        "steal_skill",
        "ball_handling_skill",
        "passing_skill",
        "shot_contest_skill",
    ]
    assert len(state["obs_tokens"]["players_labels"]) == len(state["obs_tokens"]["players"][0])
    assert len(state["player_episode_skills"]) == runtime.n_players
    assert state["obs_tokens"]["globals_labels"][-5:] == [
        "relative_score",
        "possessions_remaining_norm",
        "clearance_required",
        "restart_phase",
        "restart_countdown_norm",
    ]
    assert runtime.observation_dict(observer_is_offense=True)["role_flag"].tolist() == [-1.0]


def test_jax_dev_runtime_box_score_accumulates_authoritative_events_and_team_totals():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
        }
    )
    prev_state = runtime.state._replace(
        offense_team=jnp.asarray([TEAM_A], dtype=jnp.int8),
    )
    shooter = runtime.offense_ids[0]
    passer = runtime.offense_ids[1]
    rebounder = runtime.offense_ids[2]
    stealer = runtime.defense_ids[0]

    def output(**updates):
        fields = {
            "shot_attempt": np.asarray([0]),
            "shot_shooter": np.asarray([-1]),
            "shot_type": np.asarray([0]),
            "shot_success": np.asarray([0]),
            "shot_value": np.asarray([0.0]),
            "assist": np.asarray([0]),
            "assist_passer": np.asarray([-1]),
            "rebound_attempt": np.asarray([0]),
            "rebound_winner": np.asarray([-1]),
            "offensive_rebound": np.asarray([0]),
            "defensive_rebound": np.asarray([0]),
            "turnover": np.asarray([0]),
            "turnover_player": np.asarray([-1]),
            "steal_player": np.asarray([-1]),
        }
        fields.update(updates)
        return SimpleNamespace(**fields)

    runtime._record_box_score_step(
        prev_state,
        output(
            shot_attempt=np.asarray([1]),
            shot_shooter=np.asarray([shooter]),
            shot_type=np.asarray([3]),
            shot_success=np.asarray([1]),
            shot_value=np.asarray([3.0]),
            shot_perimeter_contest_candidates=np.asarray([1 << stealer]),
            assist=np.asarray([1]),
            assist_passer=np.asarray([passer]),
        ),
    )
    runtime._record_box_score_step(
        prev_state,
        output(
            shot_attempt=np.asarray([1]),
            shot_shooter=np.asarray([shooter]),
            shot_type=np.asarray([SHOT_TYPE_DUNK]),
            shot_success=np.asarray([0]),
            shot_value=np.asarray([2.0]),
            shot_rim_contest_candidates=np.asarray([1 << stealer]),
            rebound_attempt=np.asarray([1]),
            rebound_winner=np.asarray([rebounder]),
            offensive_rebound=np.asarray([1]),
        ),
    )
    runtime._record_box_score_step(
        prev_state,
        output(
            turnover=np.asarray([1]),
            turnover_player=np.asarray([shooter]),
            steal_player=np.asarray([stealer]),
        ),
    )
    runtime._record_box_score_step(
        prev_state,
        output(turnover=np.asarray([1])),
    )

    payload = runtime._box_score_payload(team_a_score=4.0, team_b_score=0.0)
    player_rows = {row["player_id"]: row for row in payload["player"]["players"]}
    ai_rows = {row["player_id"]: row for row in payload["ai"]["players"]}

    assert player_rows[shooter] == {
        "player_id": shooter,
        "pts": 3,
        "fgm": 1,
        "fga": 2,
        "two_pm": 0,
        "two_pa": 1,
        "three_pm": 1,
        "three_pa": 1,
        "dunk_m": 0,
        "dunk_a": 1,
        "orb": 0,
        "drb": 0,
        "reb": 0,
        "ast": 0,
        "stl": 0,
        "blk": 0,
        "tov": 1,
        "perimeter_contests": 0,
        "rim_contests": 0,
    }
    assert player_rows[passer]["ast"] == 1
    assert player_rows[rebounder]["orb"] == 1
    assert player_rows[rebounder]["reb"] == 1
    assert ai_rows[stealer]["stl"] == 1
    assert ai_rows[stealer]["perimeter_contests"] == 1
    assert ai_rows[stealer]["rim_contests"] == 1
    assert payload["ai"]["totals"]["perimeter_contests"] == 1
    assert payload["ai"]["totals"]["rim_contests"] == 1
    assert payload["player"]["totals"]["pts"] == 4
    assert payload["player"]["unattributed_points"] == 1
    assert payload["player"]["totals"]["tov"] == 2
    assert payload["player"]["unattributed_turnovers"] == 1


def test_jax_dev_runtime_box_score_is_present_in_full_and_fast_state():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
        }
    )
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    for compact in (False, True):
        state = runtime.get_full_game_state(
            game_state,
            include_policy_probs=False,
            compact=compact,
        )
        assert set(state["box_score"]) == {"player", "ai"}
        assert len(state["box_score"]["player"]["players"]) == 3
        assert state["box_score"]["player"]["totals"]["pts"] == state["user_score"]
        assert state["box_score"]["ai"]["totals"]["pts"] == state["ai_score"]


def test_jax_dev_runtime_serializes_actual_clock_mode_in_full_and_fast_state():
    runtime = _make_runtime(env_params={
        "enable_multi_possession": True,
        "episode_end_mode": "game_clock",
        "game_clock_seconds": 300,
        "overtime_seconds": 120,
    })
    runtime.raw_model.spec = _FakeSpec(multi_possession_features=True)
    runtime.state = runtime.state._replace(
        game_clock_remaining=jnp.asarray([83], dtype=jnp.int32),
        elapsed_game_clock_seconds=jnp.asarray([217], dtype=jnp.int32),
        period_elapsed_game_clock_seconds=jnp.asarray([217], dtype=jnp.int32),
        overtime_round=jnp.asarray([2], dtype=jnp.int32),
    )
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    for compact in (False, True):
        state = runtime.get_full_game_state(
            game_state,
            include_policy_probs=False,
            compact=compact,
        )
        assert state["episode_end_mode"] == "game_clock"
        assert state["game_clock_seconds"] == 300
        assert state["overtime_seconds"] == 120
        assert state["game_clock_remaining"] == 83
        assert state["elapsed_game_clock_seconds"] == 217
        assert state["period_elapsed_game_clock_seconds"] == 217
        assert state["overtime_round"] == 2
        if not compact:
            tokens = state["obs_tokens"]
            labels = tokens["globals_labels"]
            assert "possessions_remaining_norm" not in labels
            clock_index = labels.index("game_clock_remaining_norm")
            assert tokens["globals"][clock_index] == pytest.approx(83 / 720)


def test_jax_dev_runtime_box_score_resets_with_game_and_restores_with_snapshot():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
        }
    )
    player_id = runtime.offense_ids[0]
    runtime._box_score_players[str(player_id)]["pts"] = 2
    snapshot = runtime.capture_snapshot()

    runtime._box_score_players[str(player_id)]["pts"] = 7
    runtime.restore_snapshot(snapshot)
    assert runtime._box_score_players[str(player_id)]["pts"] == 2

    runtime.reset(seed=99)
    assert runtime._box_score_players[str(player_id)]["pts"] == 0
    assert runtime._box_score_unattributed_turnovers == {"team_a": 0, "team_b": 0}


def test_jax_dev_runtime_serializes_check_restart_in_full_and_fast_modes():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
            "made_basket_restart_mode": "check",
            "check_deadline_steps": 4,
            "check_setup_steps": 2,
            "random_check_location": False,
        }
    )
    runtime.raw_model.spec = _FakeSpec(multi_possession_features=True)
    runtime.state = runtime.state._replace(
        ball_holder=jnp.asarray([-1], dtype=jnp.int32),
        offense_team=jnp.asarray([TEAM_B], dtype=jnp.int8),
        game_phase=jnp.asarray([GAME_PHASE_AWAITING_CHECK], dtype=jnp.int8),
        check_team=jnp.asarray([TEAM_B], dtype=jnp.int8),
        check_steps_remaining=jnp.asarray([3], dtype=jnp.int32),
        check_steps_elapsed=jnp.asarray([1], dtype=jnp.int32),
        clearance_achieved=jnp.asarray([0], dtype=jnp.int8),
    )
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    for compact in (False, True):
        state = runtime.get_full_game_state(
            game_state,
            include_policy_probs=False,
            compact=compact,
        )

        assert state["game_phase"] == "awaiting_check"
        assert state["made_basket_restart_mode"] == "check"
        assert state["check_team"] == "team_b"
        assert state["check_position"] == [
            int(v) for v in np.asarray(runtime.static.check_position).tolist()
        ]
        assert state["check_steps_remaining"] == 3
        assert state["check_deadline_steps"] == 4
        assert state["check_setup_steps"] == 2
        assert state["random_check_location"] is False
        assert state["check_setup_steps_remaining"] == 0
        assert state["ball_holder"] is None

    runtime.state = runtime.state._replace(
        game_phase=jnp.asarray([GAME_PHASE_CHECK_SETUP], dtype=jnp.int8),
        check_setup_steps_remaining=jnp.asarray([2], dtype=jnp.int32),
        check_steps_remaining=jnp.asarray([0], dtype=jnp.int32),
    )
    for compact in (False, True):
        state = runtime.get_full_game_state(
            game_state,
            include_policy_probs=False,
            compact=compact,
        )
        assert state["game_phase"] == "check_setup"
        assert state["check_setup_steps_remaining"] == 2
        assert state["check_steps_remaining"] == 0


def test_jax_dev_runtime_tracks_and_serializes_check_pickup_rates_by_team():
    runtime = _make_runtime()

    def phase_state(phase, check_team):
        return SimpleNamespace(
            game_phase=jnp.asarray([phase], dtype=jnp.int8),
            check_team=jnp.asarray([check_team], dtype=jnp.int8),
        )

    def outcome(previous, following, *, pickup=False):
        return SimpleNamespace(
            state=following,
            check_pickup=jnp.asarray([int(pickup)], dtype=jnp.int8),
        )

    live = phase_state(GAME_PHASE_LIVE, -1)
    team_a_setup = phase_state(GAME_PHASE_CHECK_SETUP, TEAM_A)
    team_a_check = phase_state(GAME_PHASE_AWAITING_CHECK, TEAM_A)
    team_b_check = phase_state(GAME_PHASE_AWAITING_CHECK, TEAM_B)

    runtime._record_episode_check_stats(live, outcome(live, team_a_setup))
    # Advancing setup into the actual pickup phase is still one opportunity.
    runtime._record_episode_check_stats(
        team_a_setup,
        outcome(team_a_setup, team_a_check),
    )
    runtime._record_episode_check_stats(
        team_a_check,
        outcome(team_a_check, live, pickup=True),
    )
    runtime._record_episode_check_stats(live, outcome(live, team_b_check))

    expected = {
        "team_a": {"opportunities": 1, "pickups": 1},
        "team_b": {"opportunities": 1, "pickups": 0},
    }
    assert runtime.episode_check_stats == expected

    snapshot = runtime.capture_snapshot()
    runtime.episode_check_stats["team_a"]["pickups"] = 0
    runtime.restore_snapshot(snapshot)
    assert runtime.episode_check_stats == expected

    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE
    for compact in (False, True):
        state = runtime.get_full_game_state(
            game_state,
            include_policy_probs=False,
            compact=compact,
        )
        assert state["episode_check_stats"] == expected


def test_out_of_bounds_inbounder_does_not_satisfy_defensive_lane_guarding():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
            "illegal_defense_enabled": True,
            "defender_guard_distance": 1,
        },
    )
    single_state = jax.tree_util.tree_map(lambda value: value[0], runtime.state)
    positions = np.asarray(single_state.positions).copy()
    basket = tuple(int(v) for v in np.asarray(runtime.static.basket_position))
    inbound = tuple(int(v) for v in np.asarray(runtime.static.inbound_position))
    defender = runtime.defense_ids[0]
    inbounder = runtime.offense_ids[0]

    # Keep every on-court offensive teammate farther than the one-hex guard
    # radius. The baseline inbounder is exactly one hex from the basket.
    far_cells = [
        tuple(int(v) for v in cell)
        for cell in np.asarray(runtime.static.cell_coords)
        if runtime.environment._hex_distance(tuple(int(v) for v in cell), basket) > 1
    ]
    for player_id, cell in zip(runtime.offense_ids[1:], far_cells):
        positions[player_id] = cell
    positions[inbounder] = inbound
    positions[defender] = basket
    state = single_state._replace(
        positions=jnp.asarray(positions, dtype=jnp.int32),
        offense_team=jnp.asarray(TEAM_A, dtype=jnp.int8),
        inbound_player=jnp.asarray(inbounder, dtype=jnp.int32),
    )

    guarding = _defender_guarding_offense_mask(runtime.static, state, state.positions, jax, jnp)

    assert bool(np.asarray(guarding)[runtime.defense_ids.index(defender)]) is False

    # Once the former inbounder has actually entered the court, they are a
    # valid guarding target again and can reset the defender's lane clock.
    reentered = next(
        tuple(int(v) for v in cell)
        for cell in np.asarray(runtime.static.cell_coords)
        if runtime.environment._hex_distance(tuple(int(v) for v in cell), basket) == 1
    )
    reentered_positions = positions.copy()
    reentered_positions[inbounder] = reentered
    reentered_state = state._replace(
        positions=jnp.asarray(reentered_positions, dtype=jnp.int32),
        inbound_player=jnp.asarray(-1, dtype=jnp.int32),
    )
    guarding_after_reentry = _defender_guarding_offense_mask(
        runtime.static,
        reentered_state,
        reentered_state.positions,
        jax,
        jnp,
    )

    assert bool(np.asarray(guarding_after_reentry)[runtime.defense_ids.index(defender)]) is True


def test_jax_dev_runtime_changes_possession_limit_without_discarding_fast_kernel():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
        },
    )
    cached_runner = object()
    runtime._step_batch_runner = cached_runner
    runtime._fast_kernel_ready = True
    runtime._fast_kernel_generation = 7

    runtime.set_multi_possession_limit(11)

    assert runtime._step_batch_runner is cached_runner
    assert runtime.fast_kernel_status()["ready"] is True
    assert runtime._fast_kernel_generation == 7
    assert int(np.asarray(runtime.static.multi_possession_limit)) == 11
    assert runtime.environment.multi_possession_limit == 11


def test_jax_dev_runtime_changes_check_restart_without_discarding_fast_kernel():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
        },
    )
    cached_runner = object()
    runtime._step_batch_runner = cached_runner
    runtime._fast_kernel_ready = True
    runtime._fast_kernel_generation = 7

    runtime.set_made_basket_restart("check", 4, 2)

    assert runtime._step_batch_runner is cached_runner
    assert runtime.fast_kernel_status()["ready"] is True
    assert runtime._fast_kernel_generation == 7
    assert runtime.env_params["made_basket_restart_mode"] == "check"
    assert runtime.env_params["check_deadline_steps"] == 4
    assert runtime.env_params["check_setup_steps"] == 2
    assert runtime.environment.made_basket_restart_mode == "check"
    assert runtime.environment.check_deadline_steps == 4
    assert runtime.environment.check_setup_steps == 2


def test_limit_restart_reuses_fast_kernel_and_returns_fresh_game(monkeypatch):
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
        },
    )
    runtime.raw_model.spec = _FakeSpec(multi_possession_features=True)
    cached_runner = object()
    runtime._step_batch_runner = cached_runner
    runtime._fast_kernel_ready = True
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE
    game_state.actions_log = [[1, 2, 3]]
    game_state.episode_states = [{"old": True}]
    monkeypatch.setattr(lifecycle_routes, "game_state", game_state)

    response = lifecycle_routes.set_multi_possession_limit(
        SetMultiPossessionLimitRequest(multi_possession_limit=9)
    )

    assert response["status"] == "success"
    assert response["state"]["multi_possession_limit"] == 9
    assert response["state"]["completed_possessions"] == 0
    assert response["fast_kernel"]["ready"] is True
    assert runtime._step_batch_runner is cached_runner
    assert game_state.actions_log == []
    assert len(game_state.episode_states) == 1


def test_current_limit_restart_reuses_fast_kernel_and_returns_fresh_game(monkeypatch):
    """New Game is an in-place reset even when the possession cap is unchanged."""
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
        },
    )
    runtime.raw_model.spec = _FakeSpec(multi_possession_features=True)
    cached_runner = object()
    runtime._step_batch_runner = cached_runner
    runtime._fast_kernel_ready = True
    runtime.state = runtime.state._replace(
        completed_possessions=jnp.asarray(
            [3], dtype=runtime.state.completed_possessions.dtype
        ),
    )
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE
    game_state.actions_log = [[1, 2, 3]]
    game_state.episode_states = [{"old": True}]
    monkeypatch.setattr(lifecycle_routes, "game_state", game_state)

    response = lifecycle_routes.set_multi_possession_limit(
        SetMultiPossessionLimitRequest(multi_possession_limit=5)
    )

    assert response["status"] == "success"
    assert response["state"]["multi_possession_limit"] == 5
    assert response["state"]["completed_possessions"] == 0
    assert response["fast_kernel"]["ready"] is True
    assert runtime._step_batch_runner is cached_runner
    assert game_state.actions_log == []
    assert len(game_state.episode_states) == 1


def test_jax_dev_runtime_keeps_blue_team_as_user_when_red_wins_opening_jump_ball():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 5,
        },
        # Simulate a direct API caller sending the old defensive selection.
        # The continuous-game ownership contract must still be blue/user.
        user_team=Team.DEFENSE,
    )
    runtime.state = runtime.state._replace(
        offense_team=jnp.asarray([TEAM_B], dtype=jnp.int8),
        starting_offense_team=jnp.asarray([TEAM_B], dtype=jnp.int8),
        ball_holder=jnp.asarray([runtime.defense_ids[0]], dtype=jnp.int32),
    )
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.user_team = Team.DEFENSE

    state = runtime.get_full_game_state(game_state, include_policy_probs=False)

    assert runtime.user_team == Team.OFFENSE
    assert state["user_team_name"] == "OFFENSE"
    assert state["offense_team"] == "team_b"
    assert state["offense_label"] == "ai"
    assert state["user_player_ids"] == runtime.offense_ids
    assert state["ai_player_ids"] == runtime.defense_ids
    assert state["team_ownership"] == {"team_a": "user", "team_b": "ai"}


def test_jax_dev_runtime_matches_native_kernel_for_seeded_multi_possession_actions():
    runtime = _make_runtime(
        rng_seed=91,
        env_params={
            "enable_multi_possession": True,
            "multi_possession_limit": 3,
        },
    )
    team_b_holder = runtime.defense_ids[0]
    runtime.state = runtime.state._replace(
        offense_team=jnp.asarray([TEAM_B], dtype=jnp.int8),
        starting_offense_team=jnp.asarray([TEAM_B], dtype=jnp.int8),
        ball_holder=jnp.asarray([team_b_holder], dtype=jnp.int32),
    )
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.unified_policy
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = Team.OFFENSE

    initial_state = runtime.state
    expected_rng, expected_step_key = jax.random.split(runtime._rng_key)
    noops = jnp.zeros((1, runtime.n_players), dtype=jnp.int32)
    expected = step_batch_minimal(
        runtime.static,
        initial_state,
        noops,
        jnp.asarray([expected_step_key]),
        jax,
        jnp,
    )

    response = runtime.step(
        ActionRequest(
            actions={str(pid): 0 for pid in range(runtime.n_players)},
            player_deterministic=True,
            opponent_deterministic=True,
        ),
        game_state,
    )

    np.testing.assert_array_equal(np.asarray(runtime._rng_key), np.asarray(expected_rng))
    np.testing.assert_array_equal(
        np.asarray(runtime.state.positions), np.asarray(expected.state.positions)
    )
    np.testing.assert_array_equal(
        np.asarray(runtime.state.ball_holder), np.asarray(expected.state.ball_holder)
    )
    np.testing.assert_array_equal(
        np.asarray(runtime.state.offense_team), np.asarray(expected.state.offense_team)
    )
    np.testing.assert_array_equal(
        np.asarray(runtime.state.game_phase), np.asarray(expected.state.game_phase)
    )
    np.testing.assert_array_equal(
        np.asarray(runtime.state.completed_possessions),
        np.asarray(expected.state.completed_possessions),
    )
    np.testing.assert_allclose(
        np.asarray(runtime.state.team_a_score), np.asarray(expected.state.team_a_score)
    )
    np.testing.assert_allclose(
        np.asarray(runtime.state.team_b_score), np.asarray(expected.state.team_b_score)
    )
    assert response["state"]["offense_team"] == "team_b"


def test_team_clearance_observations_and_fast_state_round_trip():
    runtime = _make_runtime(
        env_params={
            "enable_multi_possession": True,
            "require_all_offense_clear": True,
        }
    )
    runtime.raw_model.spec = SimpleNamespace(
        model_type="mlp",
        rebound_win_prob_features=False,
        rebound_target_observation_features=True,
        multi_possession_features=True,
        observation_schema_version=6,
        attention_num_cls_tokens=0,
        num_intents=8,
        intent_selector_enabled=False,
    )
    team = int(np.asarray(runtime.state.offense_team)[0])
    ids = runtime.static.offense_ids if team == TEAM_A else runtime.static.defense_ids
    flags = jnp.zeros_like(runtime.state.offense_clearance).at[0, ids[0]].set(1)
    runtime.state = runtime.state._replace(offense_clearance=flags)
    snapshot = runtime.capture_snapshot()
    runtime.state = runtime.state._replace(offense_clearance=jnp.zeros_like(flags))
    runtime.restore_snapshot(snapshot)
    np.testing.assert_array_equal(runtime.state.offense_clearance, flags)
    game_state = GameState()
    full = runtime.get_full_game_state(game_state)
    fast = runtime.get_full_game_state(game_state, compact=True)
    for body in (full, fast):
        assert body["require_all_offense_clear"] is True
        assert body["offense_clearance"] == np.asarray(flags[0], dtype=bool).tolist()
        assert body["team_clearance_required"] is True
        assert body["clearance_ready_to_shoot"] is False
    assert full["obs_tokens"]["players_labels"][-1] == "offense_cleared"
    assert full["obs_tokens"]["globals_labels"][-1] == "clearance_ready_to_shoot"


@pytest.mark.parametrize("saved", [None, False, True])
def test_checkpoint_shot_rule_reaches_kernel_and_full_and_fast_ui(saved):
    metadata = {"env_config": {"allow_dunks": True}}
    if saved is not None:
        metadata["env_config"]["prefer_higher_percentage_shot"] = saved
    policy = _FakeRawJaxModel(metadata=metadata)
    required, optional, _, _ = lifecycle_routes._jax_local_env_config_from_metadata(policy)
    runtime = JaxDevRuntime(
        required_params={**required, "players": 3}, env_params=optional,
        unified_policy=policy, opponent_policy=policy, user_team=Team.OFFENSE,
    )
    runtime.reset(seed=17)
    assert runtime.environment_config.prefer_higher_percentage_shot is bool(saved)
    assert bool(runtime.static.prefer_higher_percentage_shot) is bool(saved)
    game_state = GameState()
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = policy
    game_state.user_team = Team.OFFENSE
    for compact in (False, True):
        payload = runtime.get_full_game_state(
            game_state, include_policy_probs=False, compact=compact,
            include_episode_metadata=True,
        )
        assert payload["shot_params"]["prefer_higher_percentage_shot"] is bool(saved)

    # Checkpoint swaps also replace the flag, including reverting to legacy mode.
    replacement = _FakeRawJaxModel(metadata={"env_config": {"allow_dunks": True}})
    runtime.replace_policies(unified_policy=replacement, opponent_policy=replacement)
    assert runtime.environment_config.prefer_higher_percentage_shot is False
    assert not bool(runtime.static.prefer_higher_percentage_shot)
