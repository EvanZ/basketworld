"""Situation transactions use the real JAX state and policy diagnostics."""

import numpy as np
import pytest
from fastapi.encoders import jsonable_encoder

from app.backend.tests.test_jax_dev_runtime import _make_runtime, _FakeRawJaxModel
from app.backend.jax_dev_runtime import JaxDevRuntime
from app.backend.state import GameState
from app.backend.schemas import ActionRequest, StartSelfPlayRequest
from app.backend.situations import situation_command, situation_status, _apply
from basketworld.domain import Team
from basketworld_jax.env.minimal import GAME_PHASE_AWAITING_CHECK


@pytest.fixture(scope="module")
def base_runtime():
    return _make_runtime(env_params={
        "enable_multi_possession": True, "episode_end_mode": "game_clock",
        "game_clock_seconds": 300, "require_all_offense_clear": True,
    })


@pytest.fixture
def session(base_runtime):
    runtime = base_runtime
    runtime.reset(seed=17)
    game = GameState()
    game.jax_runtime, game.env = runtime, runtime.environment
    return runtime, game


def command(session, name, draft=None):
    runtime, game = session
    token = situation_status(runtime).get("token")
    return situation_command(runtime, game, name, token, draft)["state"]


def draft_from(state):
    result = jsonable_encoder({key: state[key] for key in (
        "positions", "ball_holder", "shot_clock", "game_clock_remaining",
        "clearance_achieved", "offense_clearance",
    )})
    result["offense_team"] = 0 if state["offense_team"] == "team_a" else 1
    return result


def assert_state_equal(a, b):
    for field in a._fields:
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)


def test_untouched_preview_comparison_and_apply_preserve_live_history(session, monkeypatch):
    from app.backend import situation_analysis
    from app.backend.schemas import SituationAnalysisRequest

    runtime, game = session
    history_fields = ("pressure_exposure", "offense_lane_steps", "defense_lane_steps",
                      "assist_active", "assist_expires_at", "assist_passer", "assist_recipient",
                      "intent_age", "defense_intent_age", "intent_commitment_remaining",
                      "defense_intent_commitment_remaining", "live_possession_steps",
                      "possession_game_clock_seconds", "rebound_reward_advance_paid", "cached_phi")
    runtime.state = runtime.state._replace(**{
        name: runtime.jnp.ones_like(getattr(runtime.state, name)) for name in history_fields
    })
    runtime._last_completed_pass_boundary = True
    game.episode_states = [{"previous": True}]
    game.actions_log = [[1] * runtime.n_players]
    game.prev_obs = {"previous_observation": True}
    original_state = runtime.state
    started = command(session, 'begin')
    draft = draft_from(started)
    before = runtime.capture_snapshot()
    original_diagnostics = runtime.get_full_game_state
    diagnostic_states = []

    def diagnostics(*args, **kwargs):
        diagnostic_states.append(runtime.state)
        return original_diagnostics(*args, **kwargs)

    monkeypatch.setattr(runtime, 'get_full_game_state', diagnostics)
    command(session, 'preview', draft)
    assert_state_equal(diagnostic_states[-1], original_state)
    assert_state_equal(runtime.state, original_state)
    np.testing.assert_array_equal(runtime._rng_key, before['rng_key'])
    np.testing.assert_array_equal(runtime.raw_model._sample_key, before['raw_model_sample_key'])

    request = SituationAnalysisRequest(token=situation_status(runtime)['token'], draft=draft,
                                      selected_player=runtime.ball_holder, rollouts_per_action=2)
    evaluator, arrays, metadata = situation_analysis.capture(runtime, request)
    assert not metadata['constructed']
    assert_state_equal(evaluator.state, original_state)
    for field in original_state._fields:
        np.testing.assert_array_equal(arrays[field], getattr(original_state, field))
    assert_state_equal(runtime.state, original_state)

    # Previewing a real edit must not destroy the original state's history;
    # undoing that edit restores the unmodified preview and comparison paths.
    edited = {**draft, 'shot_clock': draft['shot_clock'] - 1}
    command(session, 'preview', edited)
    assert not np.asarray(diagnostic_states[-1].assist_active).any()
    assert_state_equal(runtime.state, original_state)
    changed_request = request.model_copy(update={'draft': edited})
    changed, _, changed_meta = situation_analysis.capture(runtime, changed_request)
    assert changed_meta['constructed']
    assert not np.asarray(changed.state.assist_active).any()
    command(session, 'preview', draft)
    assert_state_equal(diagnostic_states[-1], original_state)
    reverted, _, reverted_meta = situation_analysis.capture(runtime, request)
    assert not reverted_meta['constructed']
    assert_state_equal(reverted.state, original_state)

    applied = situation_command(runtime, game, 'apply', situation_status(runtime)['token'], draft)
    assert applied['history_reset'] is False
    assert_state_equal(runtime.state, original_state)
    assert runtime._last_completed_pass_boundary
    assert game.prev_obs == {"previous_observation": True}
    assert game.actions_log == [[1] * runtime.n_players]
    assert game.episode_states[0]['previous']
    assert len(game.episode_states) == 1
    command(session, 'reset')
    assert_state_equal(runtime.state, original_state)


def test_apply_updates_authoritative_state_and_clears_transient_causality(session):
    runtime, game = session
    runtime.state = runtime.state._replace(
        pressure_exposure=runtime.jnp.ones_like(runtime.state.pressure_exposure),
        assist_active=runtime.jnp.ones_like(runtime.state.assist_active),
        intent_active=runtime.jnp.ones_like(runtime.state.intent_active),
    )
    before = runtime.capture_snapshot()
    state = command(session, "begin")
    draft = draft_from(state)
    # Exchange the roles, move two players without overlap, set clocks/clearance.
    draft["positions"][0], draft["positions"][1] = draft["positions"][1], draft["positions"][0]
    draft.update(offense_team=1, ball_holder=3, shot_clock=9, game_clock_remaining=127,
                 clearance_achieved=False, offense_clearance=[False, False, False, True, False, True])
    applied = command(session, "apply", draft)
    np.testing.assert_array_equal(runtime.state.positions[0], draft["positions"])
    assert applied["offense_ids"] == [3, 4, 5]
    assert applied["ball_holder"] == 3
    assert applied["shot_clock"] == 9
    assert applied["game_clock_remaining"] == 127
    assert applied["period_elapsed_game_clock_seconds"] == 173
    assert applied["offense_clearance"] == draft["offense_clearance"]
    for field in ("pressure_exposure", "assist_active", "offense_lane_steps", "defense_lane_steps"):
        assert not np.asarray(getattr(runtime.state, field)).any()
    np.testing.assert_array_equal(runtime.state.intent_active, before["state"].intent_active)
    for field in runtime.state._fields:
        if "skill" in field or field.endswith("_pct"):
            np.testing.assert_array_equal(getattr(runtime.state, field), getattr(before["state"], field))
    assert applied["policy_probabilities"] is not None
    assert applied["action_mask"] is not None
    assert len(game.episode_states) == 1
    assert not applied["situation"]["editing"]


@pytest.mark.parametrize("change, message", [
    ({"positions": [[0, 0]] * 6}, "different court hex"),
    ({"positions": [[999, 999]] * 6}, "outside the court"),
    ({"shot_clock": 0}, "Shot clock"),
    ({"game_clock_remaining": 301}, "Game clock"),
    ({"offense_team": 0, "ball_holder": 5}, "offensive team"),
    ({"offense_clearance": [True]}, "clearance flags"),
])
def test_invalid_apply_is_atomic_and_keeps_draft(session, change, message):
    runtime, game = session
    state = command(session, "begin")
    before = runtime.capture_snapshot()
    draft = {**draft_from(state), **change}
    with pytest.raises(ValueError, match=message):
        command(session, "apply", draft)
    assert_state_equal(runtime.state, before["state"])
    np.testing.assert_array_equal(runtime._rng_key, before["rng_key"])
    assert situation_status(runtime)["editing"]
    assert not situation_status(runtime)["can_reset"]


def test_cancel_restores_state_rng_and_recording(session):
    runtime, game = session
    game.episode_states = [{"previous": True}]
    game.actions_log = [[1] * 6]
    before = runtime.capture_snapshot()
    command(session, "begin")
    cancelled = command(session, "cancel")
    assert not cancelled["situation"]["active"]
    assert_state_equal(runtime.state, before["state"])
    np.testing.assert_array_equal(runtime._rng_key, before["rng_key"])
    assert game.actions_log == [[1] * 6]
    assert game.episode_states[0]["previous"]
    assert game.episode_states[0]["replay_session_id"] == game.replay_session_id


def test_reset_restores_scores_skills_box_score_and_fresh_rng(session):
    runtime, game = session
    runtime._box_score_players["0"]["points"] = 6
    state = command(session, "begin")
    applied = command(session, "apply", draft_from(state))
    before = runtime.capture_snapshot()
    old_token = applied["situation"]["token"]
    # A retry must also work after the attempted episode has ended.
    runtime.state = runtime.state._replace(
        episode_ended=runtime.jnp.ones_like(runtime.state.episode_ended),
        team_a_score=runtime.state.team_a_score + 3,
    )
    runtime._box_score_players["0"]["points"] += 3
    game.episode_states.append({"attempt": "finished"})
    game.actions_log.append([7] * 6)
    reset = command(session, "reset")
    assert_state_equal(runtime.state, before["state"])
    assert runtime._box_score_players == before["box_score_players"]
    assert len(game.episode_states) == 1 and game.actions_log == []
    assert not np.array_equal(runtime._rng_key, before["rng_key"])
    rng1 = np.asarray(runtime._rng_key).copy()
    assert reset["situation"]["token"] != old_token
    command(session, "reset")
    assert not np.array_equal(runtime._rng_key, rng1)
    # A cancelled re-edit keeps the original applied reset point.
    command(session, "begin")
    command(session, "cancel")
    assert situation_status(runtime)["can_reset"]
    command(session, "reset")
    assert_state_equal(runtime.state, before["state"])


def test_steps_are_fenced_during_edit_and_after_reset_or_exit(session):
    runtime, game = session
    state = command(session, "begin")
    with pytest.raises(ValueError, match="Apply or cancel"):
        runtime.step(ActionRequest(actions={}), game)
    applied = command(session, "apply", draft_from(state))
    stale = applied["situation"]["token"]
    command(session, "reset")
    with pytest.raises(ValueError, match="earlier situation"):
        runtime.step(ActionRequest(actions={}, situation_token=stale), game)
    with pytest.raises(ValueError, match="earlier situation"):
        runtime.start_self_play(StartSelfPlayRequest(situation_token=stale), game)
    command(session, "exit")
    with pytest.raises(ValueError, match="cleared"):
        runtime.step(ActionRequest(actions={}, situation_token=stale), game)


def test_skill_change_invalidates_without_restoring_old_skills(session):
    runtime, _ = session
    state = command(session, "begin")
    command(session, "apply", draft_from(state))
    new_skill = runtime.state.rebound_skill + 1
    runtime.state = runtime.state._replace(rebound_skill=new_skill)
    assert not situation_status(runtime)["active"]
    np.testing.assert_array_equal(runtime.state.rebound_skill, new_skill)
    with pytest.raises(ValueError, match="no longer current"):
        command(session, "reset")


def test_dead_ball_cannot_silently_become_live(session):
    runtime, _ = session
    runtime.state = runtime.state._replace(game_phase=runtime.jnp.full_like(runtime.state.game_phase, GAME_PHASE_AWAITING_CHECK))
    with pytest.raises(ValueError, match="live possession"):
        command(session, "begin")
    assert not situation_status(runtime)["active"]


@pytest.mark.parametrize('operation', ['apply', 'preview'])
def test_failed_diagnostics_roll_back_the_apply_transaction(session, monkeypatch, operation):
    runtime, game = session
    state = command(session, "begin")
    before = runtime.capture_snapshot()
    token = situation_status(runtime)["token"]
    draft = draft_from(state)
    draft["shot_clock"] = 5
    def fail(*args, **kwargs):
        raise RuntimeError("diagnostic failure")
    monkeypatch.setattr(runtime, "get_full_game_state", fail)
    with pytest.raises(RuntimeError, match="diagnostic failure"):
        command(session, operation, draft)
    assert_state_equal(runtime.state, before["state"])
    assert situation_status(runtime) == {"active": True, "editing": True, "token": token, "can_reset": False}


def test_preview_recalculates_without_committing_or_changing_rng_history_or_token(session):
    runtime, game = session
    started = command(session, 'begin')
    game.actions_log = [[1] * 6]
    game.episode_states = [{'previous': True}]
    before = runtime.capture_snapshot()
    status = situation_status(runtime)
    replay_id = game.replay_session_id
    draft = draft_from(started)
    draft.update(offense_team=1, ball_holder=3, shot_clock=7, game_clock_remaining=123)
    draft['positions'][0], draft['positions'][1] = draft['positions'][1], draft['positions'][0]
    preview = command(session, 'preview', draft)
    assert jsonable_encoder(preview['positions']) == draft['positions']
    assert preview['shot_clock'] == 7
    assert preview['offense_ids'] == [3, 4, 5]
    assert preview['policy_probabilities'] and preview['action_mask']
    assert preview['obs_tokens'] and preview['state_values']
    assert_state_equal(runtime.state, before['state'])
    np.testing.assert_array_equal(runtime._rng_key, before['rng_key'])
    if before['raw_model_sample_key'] is not None:
        np.testing.assert_array_equal(runtime.raw_model._sample_key, before['raw_model_sample_key'])
    assert situation_status(runtime) == status
    assert game.replay_session_id == replay_id
    assert game.episode_states == [{'previous': True}]
    assert game.actions_log == [[1] * 6]
    applied = command(session, 'apply', draft)
    for key in ('policy_probabilities', 'action_mask', 'ball_handler_shot_probability', 'state_values', 'obs_tokens'):
        assert jsonable_encoder(preview[key]) == jsonable_encoder(applied[key]), key


def test_preview_rejects_invalid_draft_and_stale_session(session):
    runtime, game = session
    state = command(session, 'begin')
    before = runtime.capture_snapshot()
    with pytest.raises(ValueError, match='Shot clock'):
        command(session, 'preview', {**draft_from(state), 'shot_clock': 0})
    assert_state_equal(runtime.state, before['state'])
    with pytest.raises(ValueError, match='current situation editor'):
        situation_command(runtime, game, 'preview', 'stale', draft_from(state))
    command(session, 'cancel')
    with pytest.raises(ValueError, match='current situation editor'):
        command(session, 'preview', draft_from(state))


def test_applied_situation_steps_and_resets_through_normal_jax_path(session):
    runtime, game = session
    state = command(session, "begin")
    applied = command(session, "apply", draft_from(state))
    baseline = runtime.capture_snapshot()
    response = runtime.step(ActionRequest(
        actions={}, player_deterministic=True, opponent_deterministic=True,
        situation_token=applied["situation"]["token"],
    ), game)
    assert response["status"] == "success"
    assert response["state"]["situation"]["active"]
    assert len(game.episode_states) == 2

    assert int(runtime.state.step_count[0]) == int(baseline["state"].step_count[0]) + 1
    command(session, "reset")
    assert_state_equal(runtime.state, baseline["state"])
    command(session, "begin")
    command(session, "cancel")
    command(session, "exit")
    runtime.step(ActionRequest(actions={}), game)
    assert len(game.episode_states) == 2


@pytest.mark.parametrize("players", [4, 5])
def test_other_checkpoint_team_sizes_and_single_possession_rules(players):
    policy = _FakeRawJaxModel()
    runtime = JaxDevRuntime(required_params={"players": players},
                            env_params={"allow_dunks": True, "pass_mode": "pointer_targeted"},
                            unified_policy=policy, opponent_policy=policy, user_team=Team.OFFENSE)
    runtime.reset(seed=11)
    draft = {"positions": [list(p) for p in runtime.positions], "offense_team": 0,
             "ball_holder": runtime.ball_holder, "shot_clock": 10,
             "clearance_achieved": True, "offense_clearance": [False] * (2 * players)}
    _apply(runtime, draft)
    assert len(runtime.positions) == 2 * players
    assert runtime.shot_clock == 10
    with pytest.raises(ValueError, match="fixed offensive"):
        _apply(runtime, {**draft, "offense_team": 1, "ball_holder": players})
