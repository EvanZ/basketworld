"""Exact in-memory states behind the current recording's visible frames."""
import copy
import uuid
import numpy as np

from app.backend.situations import _SESSION_FIELDS, _signature


LOG_FIELDS = {"frames", "reward_history", "shot_log", "phi_log", "actions_log", "episode_states"}


def current_frame(runtime, game):
    history = getattr(runtime, '_live_history', None)
    if not history or history['signature'] != _signature(runtime):
        return None
    frame = history['frames'].get(history['latest'])
    same_state = frame and (frame['state_reference'] is runtime.state or all(
        np.array_equal(getattr(frame['state_reference'], field), getattr(runtime.state, field))
        for field in runtime.state._fields))
    if same_state and game.episode_states:
        return history['latest']
    return None


def record_frame(runtime, game, payload):
    history = getattr(runtime, '_live_history', None)
    signature = _signature(runtime)
    if history is None or history['signature'] != signature:
        history = runtime._live_history = {'signature': signature, 'frames': {}, 'latest': None}
    frame_id = uuid.uuid4().hex
    payload['situation_frame_id'] = frame_id
    # Log entries are append-only. Keep a reference and prefix length, rather
    # than copying the entire growing recording into every state snapshot.
    logs = {name: (getattr(game, name), len(getattr(game, name))) for name in LOG_FIELDS}
    values = {name: copy.deepcopy(getattr(game, name, None))
              for name in _SESSION_FIELDS if name not in LOG_FIELDS}
    history['frames'][frame_id] = {
        'runtime': runtime.capture_snapshot(lightweight=True),
        'state_reference': runtime.state, 'logs': logs, 'game': values,
    }
    history['latest'] = frame_id
    return frame_id


def restore_frame(runtime, game, frame_id):
    history = getattr(runtime, '_live_history', None)
    if not history or history['signature'] != _signature(runtime) or frame_id not in history['frames']:
        raise ValueError('This frame has no restorable state in the current recording. Record new play to analyze it.')
    frame = history['frames'][frame_id]
    runtime.restore_snapshot(frame['runtime'], game_state=game)
    for name, (entries, length) in frame['logs'].items():
        setattr(game, name, copy.deepcopy(entries[:length]))
    for name, value in frame['game'].items():
        setattr(game, name, copy.deepcopy(value))
    game.self_play_active = False
    # Situation simulations get a separate recording; never overwrite the
    # original future that normal playback will return to.
    runtime._live_history = None
