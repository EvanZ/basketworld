import copy
import numpy as np
import pytest

from app.backend.tests.test_jax_dev_runtime import _make_runtime
from app.backend.tests.test_situations import assert_state_equal, draft_from
from app.backend.state import GameState
from app.backend.schemas import ActionRequest, StartSelfPlayRequest, SituationAnalysisRequest
from app.backend.situations import situation_command, situation_status, recorded_attention
from app.backend.situation_analysis import capture


@pytest.fixture(scope='module')
def runtime():
    return _make_runtime(env_params={'grid_size': 9, 'enable_multi_possession': True,
                                    'episode_end_mode': 'game_clock', 'game_clock_seconds': 300})


@pytest.mark.parametrize('fast', [False, True])
def test_recorded_frames_restore_exact_state_without_changing_original_future(runtime, monkeypatch, fast):
    runtime.reset(seed=23)
    game = GameState()
    game.jax_runtime, game.env = runtime, runtime.environment
    runtime.state = runtime.state._replace(
        step_count=runtime.jnp.full_like(runtime.state.step_count, 37),
        pressure_exposure=runtime.jnp.ones_like(runtime.state.pressure_exposure),
        assist_active=runtime.jnp.ones_like(runtime.state.assist_active),
        live_possession_steps=runtime.jnp.full_like(runtime.state.live_possession_steps, 4),
    )
    monkeypatch.setattr(runtime, 'prepare_fast_mode', lambda: {'ready': True, 'warming': False, 'error': None})
    runtime._fast_kernel_ready = fast
    # Exercise real transitions including the Fast Mode branch without spending
    # minutes recompiling the entire environment for a history-storage test.
    with runtime.jax.disable_jit():
        start = runtime.start_self_play(StartSelfPlayRequest(fast_mode=fast), game)
        first_id = start['state']['situation_frame_id']
        initial = runtime.capture_snapshot()
        request = ActionRequest(actions={str(i): 0 for i in range(runtime.n_players)},
                                player_deterministic=True, opponent_deterministic=True, fast_mode=fast)
        one = runtime.step(request, game)
        middle_id = one['state']['situation_frame_id']
        middle = runtime.capture_snapshot()
        runtime.step(request, game)
        endpoint = runtime.capture_snapshot()
        recording = copy.deepcopy(game.episode_states)
        actions = copy.deepcopy(game.actions_log)
        assert len(recording) == 3
        assert len({frame['situation_frame_id'] for frame in recording}) == 3
        records = runtime._live_history['frames']
        assert records[first_id]['logs']['episode_states'][0] is records[middle_id]['logs']['episode_states'][0]

        # Read-only diagnostics restore the endpoint and retain the original
        # append-only lists used by every historical snapshot.
        original_list = game.episode_states
        was_active = game.self_play_active
        kernel = runtime._step_batch_runner
        kernel_ready = runtime._fast_kernel_ready
        kernel_generation = runtime._fast_kernel_generation
        tokens = recorded_attention(runtime, game, middle_id)
        assert tokens is not None and 'attention' in tokens
        assert_state_equal(runtime.state, endpoint['state'])
        np.testing.assert_array_equal(runtime._rng_key, endpoint['rng_key'])
        assert game.episode_states is original_list and game.self_play_active == was_active
        assert runtime._step_batch_runner is kernel and runtime._fast_kernel_ready == kernel_ready
        assert runtime._fast_kernel_generation == kernel_generation
        assert runtime._live_history['frames'][first_id]['logs']['episode_states'][0] is original_list

        # Pause/resume must retain the recording, rather than starting it over.
        resumed = runtime.start_self_play(StartSelfPlayRequest(fast_mode=fast), game)
        assert resumed['resumed'] and len(game.episode_states) == 3
        assert game.actions_log == actions

        opened = situation_command(runtime, game, 'begin', frame_id=first_id)
        assert_state_equal(runtime.state, initial['state'])
        np.testing.assert_array_equal(runtime._rng_key, initial['rng_key'])
        assert len(game.episode_states) == 1 and game.actions_log == []
        token = opened['state']['situation']['token']
        draft = draft_from(opened['state'])
        evaluator, _, metadata = capture(runtime, SituationAnalysisRequest(
            token=token, draft=draft, selected_player=runtime.ball_holder, rollouts_per_action=1))
        assert not metadata['constructed']
        assert_state_equal(evaluator.state, initial['state'])
        canceled = situation_command(runtime, game, 'cancel', token)
        assert canceled['returned_to_recording']
        assert_state_equal(runtime.state, endpoint['state'])
        np.testing.assert_array_equal(runtime._rng_key, endpoint['rng_key'])
        assert game.actions_log == actions
        assert [f['situation_frame_id'] for f in game.episode_states] == [f['situation_frame_id'] for f in recording]

        # A simulated branch from the middle has the same random continuation,
        # but exiting it restores the original timeline and box scores.
        opened = situation_command(runtime, game, 'begin', frame_id=middle_id)
        assert_state_equal(runtime.state, middle['state'])
        applied = situation_command(runtime, game, 'apply', opened['state']['situation']['token'], draft_from(opened['state']))
        branch_request = request.model_copy(update={'situation_token': applied['state']['situation']['token']})
        runtime.step(branch_request, game)
        assert_state_equal(runtime.state, endpoint['state'])
        exited = situation_command(runtime, game, 'exit', situation_status(runtime)['token'])
        assert exited['returned_to_recording']
        assert_state_equal(runtime.state, endpoint['state'])
        assert runtime._box_score_players == endpoint['box_score_players']
        assert game.actions_log == actions
        assert len(game.episode_states) == 3

        # IDs must not restore a previous game's players or rules.
        runtime.reset(seed=24)
        fresh = runtime.state
        with pytest.raises(ValueError, match='no restorable state'):
            situation_command(runtime, game, 'begin', frame_id=first_id)
        assert_state_equal(runtime.state, fresh)
