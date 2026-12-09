"""Interactive situation transactions; never used by training or evaluation."""
import copy
import uuid

import numpy as np

from basketworld_jax.env.minimal import GAME_PHASE_LIVE, _phi_shot_quality_single
from app.backend.situation_rebounds import situation_rebound_probabilities


_SESSION_FIELDS = (
    "frames", "reward_history", "episode_rewards", "shot_log", "phi_log",
    "actions_log", "episode_states", "replay_session_id", "self_play_active",
    "selector_segment_index", "selector_last_boundary_reason", "counterfactual_snapshot",
    "replay_seed", "replay_initial_positions", "replay_ball_holder", "replay_shot_clock",
    "replay_offense_skills", "prev_obs", "user_team",
)


def _signature(runtime):
    skills = tuple(
        (name, np.asarray(getattr(runtime.state, name)).tobytes())
        for name in runtime.state._fields
        if name.endswith(("_skill", "_pct")) or name in ("roster_ids", "rebound_skill_specialist")
    )
    return (id(runtime.raw_model), id(runtime.opponent_policy), repr(runtime.environment_config), skills)


def situation_status(runtime):
    session = getattr(runtime, "_situation", None)
    if session and session["signature"] != _signature(runtime):
        runtime._situation = None
        return {"active": False, "notice": "Situation cleared because the model, rules, or player skills changed."}
    if not session:
        return {"active": False}
    return {"active": True, "editing": session["editing"], "token": session["token"],
            "can_reset": session["baseline"] is not None}


def guard_situation_step(runtime, request):
    status = situation_status(runtime)
    if status.get("active"):
        if status["editing"]:
            raise ValueError("Apply or cancel the situation draft before playing.")
        if getattr(request, "situation_token", None) != status["token"]:
            raise ValueError("This step belongs to an earlier situation. Refresh the situation controls.")
    elif getattr(request, "situation_token", None):
        raise ValueError("The situation was cleared. Use the current game state.")


def _capture(runtime, game):
    return {"runtime": runtime.capture_snapshot(),
            "game": {key: copy.deepcopy(getattr(game, key, None)) for key in _SESSION_FIELDS}}


def _restore(runtime, game, snapshot, *, fresh=False):
    # Restore all RNGs too; a fresh retry splits them after restoration. Each
    # retry gets a new seed, including retries made before taking any steps.
    runtime.restore_snapshot(snapshot["runtime"], game_state=game)
    for key, value in snapshot["game"].items():
        setattr(game, key, copy.deepcopy(value))
    if fresh:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
        runtime._rng_key = runtime.jax.random.PRNGKey(seed)
        from app.backend.inference_adapters import unwrap_inference_model
        for model in (runtime.raw_model, unwrap_inference_model(runtime.opponent_policy)):
            if model is not None and hasattr(model, "_sample_key"):
                runtime._rng_key, model._sample_key = runtime.jax.random.split(runtime._rng_key)
    game.self_play_active = False


def _integer(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not lo <= value <= hi:
        raise ValueError(f"{name} must be a whole number from {lo} to {hi}.")
    return int(value)


def _apply(runtime, draft):
    """Validate a draft; return whether edits required resetting transient history."""
    state, jnp = runtime.state, runtime.jnp
    cells = {tuple(map(int, p)) for p in np.asarray(runtime.static.cell_coords)}
    raw = draft.get("positions")
    if not isinstance(raw, list) or len(raw) != runtime.n_players:
        raise ValueError("Provide one position for every current roster player.")
    positions = []
    for i, point in enumerate(raw):
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"Player {i}: choose a court hex.")
        pos = tuple(_integer(x, f"Player {i} coordinate", -1000, 1000) for x in point)
        if pos not in cells:
            raise ValueError(f"Player {i}: that hex is outside the court.")
        positions.append(pos)
    if len(set(positions)) != len(positions):
        raise ValueError("Each player needs a different court hex.")
    team = _integer(draft.get("offense_team"), "Offensive team", 0, 1)
    if not runtime.multi_possession_enabled and team != int(np.asarray(state.offense_team)[0]):
        raise ValueError("This single-possession checkpoint has fixed offensive and defensive teams.")
    offense = list(map(int, np.asarray(runtime.static.offense_ids if team == 0 else runtime.static.defense_ids)))
    holder = _integer(draft.get("ball_holder"), "Ball handler", 0, runtime.n_players - 1)
    if holder not in offense:
        raise ValueError("The ball handler must belong to the offensive team.")
    clock = _integer(draft.get("shot_clock"), "Shot clock", 1, int(runtime.environment.shot_clock_steps))
    clear = draft.get("clearance_achieved")
    flags = draft.get("offense_clearance")
    if not isinstance(clear, bool):
        raise ValueError("Choose whether the ball has been cleared.")
    team_clear = bool(runtime.environment_config.require_all_offense_clear)
    if not runtime.multi_possession_enabled and not team_clear and not clear:
        raise ValueError("This checkpoint does not require clearance.")
    if not isinstance(flags, list) or len(flags) != runtime.n_players or any(type(x) is not bool for x in flags):
        raise ValueError("Provide clearance flags for every player.")
    updates = {"positions": [positions], "ball_holder": [holder], "offense_team": [team],
               "shot_clock": [clock], "clearance_achieved": [int(clear)],
               "offense_clearance": [[int(flags[i] and i in offense) if team_clear else 0 for i in range(runtime.n_players)]]}
    # Compare only editable inputs, before normalization or recomputing derived
    # clocks. Opening the editor (or undoing all edits) is a read-only inspection.
    comparison = {k: v for k, v in updates.items() if k != "offense_clearance"}
    if team_clear:
        comparison["offense_clearance"] = [[int(flag) for flag in flags]]
    if runtime.environment_config.episode_end_mode == "game_clock":
        limit = (runtime.environment_config.overtime_seconds if int(np.asarray(state.overtime_round)[0])
                 else runtime.environment_config.game_clock_seconds)
        remaining = _integer(draft.get("game_clock_remaining"), "Game clock (seconds)", 1, int(limit))
        comparison["game_clock_remaining"] = [remaining]
        elapsed = int(np.asarray(state.elapsed_game_clock_seconds)[0])
        period_elapsed = int(np.asarray(state.period_elapsed_game_clock_seconds)[0])
        updates.update(game_clock_remaining=[remaining], period_elapsed_game_clock_seconds=[limit - remaining],
                       elapsed_game_clock_seconds=[max(0, elapsed - period_elapsed) + limit - remaining])
    if all(np.array_equal(getattr(state, name), values) for name, values in comparison.items()):
        return False
    # Edited geometry starts a new inspection boundary, not a basketball event.
    # Skills, scores and possession totals remain exact; transient causality is cleared.
    for name in ("pressure_exposure", "offense_lane_steps", "defense_lane_steps", "assist_active",
                 "assist_expires_at", "intent_age", "defense_intent_age",
                 "live_possession_steps", "possession_game_clock_seconds", "rebound_reward_advance_paid",
                 "check_steps_remaining", "check_steps_elapsed", "check_setup_steps_remaining",
                 "check_double_violation_count", "inbound_steps_remaining", "inbound_reason"):
        updates[name] = np.zeros_like(getattr(state, name))
    for name in ("assist_passer", "assist_recipient", "inbound_player", "inbound_team", "check_team"):
        updates[name] = np.full_like(getattr(state, name), -1)
    # Keep the chosen plays and their gates, rather than disabling a conditioning
    # input the checkpoint learned with. Restart their commitment clocks.
    for prefix in ("", "defense_"):
        updates[f"{prefix}intent_commitment_remaining"] = (
            getattr(state, f"{prefix}intent_active") * runtime.static.intent_commitment_steps
        )
    candidate = state._replace(**{k: jnp.asarray(v, dtype=getattr(state, k).dtype) for k, v in updates.items()})
    # Recompute reward potential from the edited state; do not reward the edit.
    phi = runtime.jax.vmap(lambda s: _phi_shot_quality_single(runtime.static, s, jnp))(candidate)
    if runtime.multi_possession_enabled:
        phi = runtime.static.phi_beta * runtime.static.score_potential_scale * (candidate.team_a_score - candidate.team_b_score)
        if runtime.environment_config.multi_possession_reward_mode == "scoring_events":
            phi = jnp.zeros_like(state.cached_phi)
    candidate = candidate._replace(cached_phi=phi.astype(state.cached_phi.dtype))
    runtime.state = candidate
    runtime.last_step_output = None
    runtime.last_action_results = runtime._empty_action_results()
    runtime._fast_action_mask = runtime._fast_shot_probability = runtime._fast_ep_by_player = None
    runtime._fast_episode_metadata_cache = None
    runtime._last_policy_probs = None
    runtime._clear_attention_payload_cache()
    runtime._last_completed_pass_boundary = runtime._last_offensive_rebound_boundary = False
    runtime._last_selector_transition = None
    runtime._sync_environment()
    runtime._live_history = None
    return True


def recorded_attention(runtime, game, frame_id):
    """Inspect a recorded frame without changing its live endpoint or RNGs."""
    from app.backend.live_history import restore_frame
    from app.backend.inference_adapters import unwrap_inference_model
    with runtime._episode_lock:
        # restore_snapshot rebuilds the environment and invalidates compiled
        # kernels. Do that on a copy, not on the live Fast Mode runtime.
        branch = copy.copy(runtime)
        branch_game = copy.copy(game)
        models = [runtime.raw_model, unwrap_inference_model(runtime.opponent_policy)]
        keys = [(model, getattr(model, '_sample_key', None)) for model in models if model is not None and hasattr(model, '_sample_key')]
        try:
            restore_frame(branch, branch_game, frame_id)
            branch._clear_attention_payload_cache()
            state = branch.get_full_game_state(branch_game)
            return state.get('obs_tokens')
        finally:
            for model, key in keys:
                model._sample_key = key


def situation_command(runtime, game, command, token=None, draft=None, frame_id=None):
    with runtime._episode_lock:
        situation_status(runtime)
        before = _capture(runtime, game)
        previous_session = copy.copy(getattr(runtime, "_situation", None))
        previous_history = getattr(runtime, '_live_history', None)
        if command == "preview":
            if not previous_session or token != previous_session["token"] or not previous_session["editing"]:
                raise ValueError("Open the current situation editor before previewing changes.")
            try:
                _apply(runtime, draft or {})
                payload = runtime.get_full_game_state(
                    game, include_policy_probs=True, include_action_values=True, include_state_values=True)
                payload["situation_rebounds"] = situation_rebound_probabilities(runtime)
                return {"status": "success", "state": payload}
            finally:
                # Inspection never commits geometry, consumes game/policy RNG,
                # rotates the session token, or changes the recording/reset point.
                _restore(runtime, game, before)
                runtime._situation = previous_session
                runtime._live_history = previous_history
        try:
            origin = None
            if frame_id is not None:
                if command != 'begin' or previous_session:
                    raise ValueError('Exit the current situation before opening a recorded frame.')
                from app.backend.live_history import restore_frame
                origin = {'snapshot': before, 'history': previous_history}
                restore_frame(runtime, game, frame_id)
            result = _command_locked(runtime, game, command, token, draft)
            if origin is not None:
                runtime._situation['historical_origin'] = origin
            return result
        except Exception:
            _restore(runtime, game, before)
            runtime._situation = previous_session
            runtime._live_history = previous_history
            raise


def _command_locked(runtime, game, command, token, draft):
    session = getattr(runtime, "_situation", None)
    history_reset = False
    if command == "begin":
        if int(np.asarray(runtime.state.game_phase)[0]) != GAME_PHASE_LIVE or bool(np.asarray(runtime.state.episode_ended)[0]):
            raise ValueError("Situation editing requires a live possession. Complete the check/inbound or start a new game first.")
        if session and session["editing"]:
            raise ValueError("A situation draft is already open.")
        before = _capture(runtime, game)
        session = {"signature": _signature(runtime), "editing": True, "token": uuid.uuid4().hex,
                   "before": before, "baseline": session["baseline"] if session else None,
                   "historical_origin": session.get('historical_origin') if session else None}
        runtime._situation = session
        game.self_play_active = False
    else:
        if not session or token != session["token"]:
            raise ValueError("This situation is no longer current; the model, rosters, rules, or session changed.")
        if command == "apply":
            if not session["editing"]:
                raise ValueError("Open the situation editor first.")
            history_reset = _apply(runtime, draft or {})
            if history_reset:
                game.frames, game.reward_history, game.shot_log, game.phi_log = [], [], [], []
                game.actions_log, game.episode_states = [], []
                game.episode_rewards = {"offense": 0.0, "defense": 0.0}
                game.counterfactual_snapshot = None
                game.replay_seed = None
                game.replay_initial_positions = runtime.positions
                game.replay_ball_holder, game.replay_shot_clock = runtime.ball_holder, runtime.shot_clock
                game.selector_segment_index, game.selector_last_boundary_reason = 0, None
                game.prev_obs = None
            game.env = runtime.environment
            game.obs = runtime.observation_dict(observer_is_offense=runtime.user_team_is_a)
            runtime._capture_turn_start(game)
            session["baseline"] = _capture(runtime, game)
            session["editing"] = False
        elif command == "cancel":
            if not session["editing"]:
                raise ValueError("There is no draft to cancel.")
            _restore(runtime, game, session["before"])
            session["editing"] = False
            if session["baseline"] is None:
                runtime._situation = None
        elif command == "reset":
            if session["editing"] or session["baseline"] is None:
                raise ValueError("Apply or cancel the draft before resetting.")
            _restore(runtime, game, session["baseline"], fresh=True)
            runtime._live_history = None
            game.episode_states, game.actions_log = [], []
        elif command == "exit":
            if session["editing"]:
                raise ValueError("Apply or cancel the draft before exiting.")
            runtime._situation = None
        else:
            raise ValueError("Unknown situation command.")
        session["token"] = uuid.uuid4().hex
    returned_to_recording = bool(session.get('historical_origin') and runtime._situation is None)
    if returned_to_recording:
        origin = session['historical_origin']
        _restore(runtime, game, origin['snapshot'])
        runtime._live_history = origin['history']
    # Fence earlier requests even if the mode was just exited/cancelled.
    game.replay_session_id = uuid.uuid4().hex
    game.self_play_active = False
    # Cancel/Exit preserve the recording. Retag it with the new fence, so a
    # subsequent ordinary step can append without splicing session identities.
    game.episode_states = [{**state, "replay_session_id": game.replay_session_id}
                           for state in game.episode_states]
    payload = runtime.get_full_game_state(game, include_policy_probs=True,
                                         include_action_values=True, include_state_values=True)
    payload["replay_session_id"] = game.replay_session_id
    if command == "reset" or (command == "apply" and (history_reset or not game.episode_states)):
        game.episode_states = [copy.deepcopy(payload)]
    return {"status": "success", "state": payload, "history_reset": history_reset,
            "returned_to_recording": returned_to_recording}
