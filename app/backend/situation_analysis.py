"""Local, isolated background action comparisons for the dev Situation UI."""
from __future__ import annotations

import copy
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from app.backend.inference_adapters import unwrap_inference_model
from app.backend.situations import _apply, situation_status
from basketworld_jax.env.minimal import GAME_PHASE_LIVE
from basketworld_jax.eval.situation_actions import AnalysisCancelled, PossessionActionEvaluator

STORE = Path(os.environ.get('BASKETWORLD_SITUATION_ANALYSES_DIR', Path(__file__).resolve().parents[2] / 'var/situation_analyses'))
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix='situation-analysis')
LOCK = threading.RLock()
JOBS = {}


def jsonable(value):
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'tolist'):
        return jsonable(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def directory(analysis_id):
    if not re.fullmatch(r'[0-9a-f]{32}', analysis_id):
        raise ValueError('Invalid analysis identifier.')
    return STORE / analysis_id


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(jsonable(value), allow_nan=False))
    os.replace(temporary, path)


def _public(job):
    return {k: v for k, v in job.items() if k not in ('cancel', 'result')}


def get_analysis(analysis_id):
    path = directory(analysis_id)
    with LOCK:
        job = JOBS.get(analysis_id)
        if job:
            result = _public(job)
            if 'result' in job:
                result['result'] = {k: v for k, v in job['result'].items() if k != 'samples'}
            return result
    if not (path / 'manifest.json').exists():
        raise ValueError('Analysis not found.')
    result = json.loads((path / 'manifest.json').read_text())
    if (path / 'result.json').exists():
        result.update(status='complete', result=json.loads((path / 'result.json').read_text()))
        result['result'].pop('samples', None)
    elif result['status'] in ('queued', 'running'):
        result.update(status='interrupted', error='The server stopped before this analysis completed.')
    return result


def list_analyses():
    if not STORE.exists():
        return []
    items = []
    for path in STORE.glob('*/manifest.json'):
        try:
            with LOCK:
                live = JOBS.get(path.parent.name)
                item = _public(live) if live else json.loads(path.read_text())
            if (path.parent / 'result.json').exists():
                item['status'] = 'complete'
            elif not live and item['status'] in ('queued', 'running'):
                item['status'] = 'interrupted'
            items.append(item)
        except (ValueError, OSError):
            continue
    return sorted(items, key=lambda item: item['created_at'], reverse=True)


def cancel_analysis(analysis_id):
    with LOCK:
        job = JOBS.get(analysis_id)
        if job and job['status'] in ('queued', 'running'):
            job['cancel'].set()
    return get_analysis(analysis_id)


def capture(runtime, request):
    """Copy only the local simulation branch; never restore/mutate live objects."""
    with runtime._episode_lock:
        status = situation_status(runtime)
        if not status.get('active') or status.get('token') != request.token:
            raise ValueError('Open the current Situation mode before comparing actions.')
        if not 0 <= request.selected_player < runtime.n_players:
            raise ValueError('Select a current roster player.')
        branch = copy.copy(runtime)
        branch.environment = branch._build_environment_view()
        branch.env_params = copy.deepcopy(runtime.env_params)
        branch.league_roster_identity = copy.deepcopy(runtime.league_roster_identity)
        constructed = False
        if status.get('editing'):
            if request.draft is None:
                raise ValueError('The current situation draft is required.')
            constructed = _apply(branch, request.draft)
        elif request.draft is not None:
            raise ValueError('The situation editor is no longer active.')
        if int(np.asarray(branch.state.game_phase)[0]) != GAME_PHASE_LIVE or bool(np.asarray(branch.state.episode_ended)[0]):
            raise ValueError('Action comparison requires a live, nonterminal possession.')
        raw_user = unwrap_inference_model(runtime.unified_policy)
        raw_other = unwrap_inference_model(runtime.opponent_policy) or raw_user
        models = [raw_user, raw_other] if runtime.user_team_is_a else [raw_other, raw_user]
        modes = [request.player_deterministic, request.opponent_deterministic]
        if runtime.opponent_policy is None:
            modes[1] = modes[0]
        if not runtime.user_team_is_a:
            modes.reverse()
        # These wrappers own only read-only parameter arrays/specs. RNG keys in
        # live inference objects are never used by the functional evaluator.
        models = [copy.copy(model) for model in models]
        state_arrays = {field: np.asarray(getattr(branch.state, field)).copy() for field in branch.state._fields}
        metadata = {'schema_version': 1, 'analysis_mode': request.analysis_mode, 'selected_player': request.selected_player,
                    'rollouts_per_action': request.rollouts_per_action, 'seed': request.seed,
                    'action_modes': ['deterministic' if mode else 'sampled' for mode in modes],
                    'role_flags': [runtime.role_flag_offense, runtime.role_flag_defense],
                    'constructed': constructed, 'draft': request.draft,
                    'environment': branch.environment_config.as_metadata(),
                    'rosters': jsonable(branch.league_roster_identity),
                    'names': request.names, 'numbers': request.numbers,
                    'policies': [{'checkpoint': getattr(raw, 'checkpoint_path', None),
                                  'spec': jsonable(getattr(raw, 'spec', None)),
                                  'metadata': {key: jsonable(getattr(raw, 'metadata', {}).get(key))
                                               for key in ('update_index', 'saved_at', 'checkpoint_version')}} for raw in models],
                    'client_context': request.context_key,
                    'situation': {field: jsonable(state_arrays[field][0]) for field in (
                        'positions', 'ball_holder', 'offense_team', 'shot_clock', 'game_clock_remaining',
                        'clearance_achieved', 'offense_clearance', 'step_count')},
                    'state_sha256': hashlib.sha256(b''.join(state_arrays[f].tobytes() for f in sorted(state_arrays))).hexdigest()}
        evaluator = PossessionActionEvaluator(static=branch.static, config=branch.environment_config,
                       state=branch.state, models=models, deterministic=modes,
                       selected_player=request.selected_player, jax=runtime.jax, jnp=runtime.jnp,
                       role_flags=(runtime.role_flag_offense, runtime.role_flag_defense))
        metadata['actions'] = evaluator.actions
        metadata['team_ids'] = evaluator.team_ids
        metadata['pass_targets'] = np.asarray(branch.static.pointer_pass_target_ids).tolist()
        metadata['skills'] = {name: jsonable(values[0]) for name, values in state_arrays.items()
                              if name.endswith(('_skill', '_pct'))}
        metadata['policy_probability_context'] = 'Raw probabilities decode the player first; rollout probabilities average unforced autoregressive contexts for the rollout seeds.'
        return evaluator, state_arrays, metadata


def _load_capture(analysis_id, metadata):
    from basketworld_jax.config.environment import JaxEnvironmentConfig
    from basketworld_jax.env.minimal import KernelState
    from basketworld_jax.inference.policy import JAXInferenceModel

    with np.load(directory(analysis_id) / 'state.npz', allow_pickle=False) as archive:
        arrays = dict(archive)
    digest = hashlib.sha256(b''.join(arrays[f].tobytes() for f in sorted(arrays))).hexdigest()
    if digest != metadata['state_sha256']:
        raise ValueError('The saved situation state has changed on disk.')
    loaded = {}
    models = []
    for policy in metadata['policies']:
        checkpoint = policy['checkpoint']
        if not checkpoint or not Path(checkpoint).is_dir():
            raise ValueError('The checkpoint for this saved comparison is no longer available.')
        if checkpoint not in loaded:
            loaded[checkpoint] = JAXInferenceModel(checkpoint)
        model = loaded[checkpoint]
        if any(model.metadata.get(k) != v for k, v in policy['metadata'].items()):
            raise ValueError('The saved checkpoint has been replaced since this comparison.')
        models.append(model)
    jnp = models[0].jnp
    config = JaxEnvironmentConfig.from_mapping(metadata['environment'])
    state = KernelState(**{k: jnp.asarray(v) for k, v in arrays.items()})
    return arrays, models, config, state


@lru_cache(maxsize=1)
def _preview_runtime(analysis_id):
    from app.backend.inference_adapters import JAXInferenceAdapter
    from app.backend.jax_dev_runtime import JaxDevRuntime
    from app.backend.state import GameState
    from app.backend.situations import _signature
    from basketworld.domain import Team

    metadata = json.loads((directory(analysis_id) / 'manifest.json').read_text())['metadata']
    _, models, config, state = _load_capture(analysis_id, metadata)
    context = json.loads(metadata['client_context'])
    # Policies in the capture are in team A/B order, regardless of possession.
    runtime = JaxDevRuntime(required_params={}, env_params=config.as_metadata(),
                            unified_policy=JAXInferenceAdapter(models[0]),
                            opponent_policy=JAXInferenceAdapter(models[1]),
                            user_team=Team.OFFENSE, role_flag_offense=metadata['role_flags'][0],
                            role_flag_defense=metadata['role_flags'][1])
    runtime.state = state
    runtime.league_roster_identity = metadata['rosters']
    runtime._sync_environment()
    runtime._situation = {'signature': _signature(runtime), 'editing': True,
                          'baseline': None, 'token': context[0]}
    game = GameState()
    game.user_team = runtime.user_team
    game.run_id = context[5].get('run_id')
    game.replay_session_id = context[5].get('replay_session_id')
    game.unified_policy_key = context[5].get('unified_policy_name')
    game.opponent_unified_policy_key = context[5].get('opponent_unified_policy_name')
    return runtime, game


def recover_preview(token, draft):
    from app.backend.situations import situation_command

    for item in list_analyses():
        metadata = item['metadata']
        try:
            context = json.loads(metadata.get('client_context') or 'null')
        except (TypeError, ValueError):
            continue
        if not token or not isinstance(context, list) or len(context) < 6 or context[0] != token:
            continue
        # An edited capture cannot reconstruct the original transient history.
        if metadata['constructed'] and draft != metadata['draft']:
            continue
        runtime, game = _preview_runtime(item['id'])
        return situation_command(runtime, game, 'preview', token, draft)
    raise ValueError('The server restarted and has no saved snapshot for this draft. Load the checkpoint to start a new situation.')


def _recover_comparison(request):
    """Reopen the exact prior analysis capture after a dev-server reload."""
    from basketworld_jax.env.minimal import build_kernel_static_from_config

    saved = next((item for item in list_analyses()
                  if request.context_key and item['metadata'].get('client_context') == request.context_key), None)
    if saved is None:
        raise ValueError('The dev server has no live game or saved comparison matching this board. Reload the checkpoint to start a new situation.')
    metadata = dict(saved['metadata'])
    # The context includes the Situation token, board, player and action settings.
    # Compare the request fields too before replaying the saved first step.
    context = json.loads(request.context_key)
    if (context[:5] != [request.token, request.selected_player, request.draft,
                         request.player_deterministic, request.opponent_deterministic]
            or metadata['selected_player'] != request.selected_player or metadata['draft'] != request.draft):
        raise ValueError('The current selection or draft differs from the saved comparison.')
    arrays, models, config, state = _load_capture(saved['id'], metadata)
    jax, jnp = models[0].jax, models[0].jnp
    evaluator = PossessionActionEvaluator(
        static=build_kernel_static_from_config(config, jnp), config=config, state=state,
        models=models, deterministic=[mode == 'deterministic' for mode in metadata['action_modes']],
        selected_player=request.selected_player, jax=jax, jnp=jnp, role_flags=metadata['role_flags'])
    metadata.update(analysis_mode=request.analysis_mode, seed=request.seed,
                    rollouts_per_action=request.rollouts_per_action, recovered_from=saved['id'])
    return evaluator, arrays, metadata


def start_analysis(runtime, request):
    with LOCK:
        if any(job['status'] in ('queued', 'running') for job in JOBS.values()):
            raise ValueError('An action comparison is already running. Cancel it or wait for completion.')
        evaluator, arrays, metadata = capture(runtime, request) if runtime is not None else _recover_comparison(request)
        from basketworld_jax.provenance import capture_source_provenance
        metadata['source_provenance'] = capture_source_provenance()
        analysis_id = uuid.uuid4().hex
        path = directory(analysis_id)
        path.mkdir(parents=True)
        np.savez_compressed(path / 'state.npz', **arrays)
        job = {'id': analysis_id, 'created_at': datetime.now(timezone.utc).isoformat(),
               'status': 'queued', 'progress': 0, 'total': len(evaluator.actions) * request.rollouts_per_action,
               'metadata': metadata, 'cancel': threading.Event()}
        JOBS[analysis_id] = job
        save(path / 'manifest.json', _public(job))
        EXECUTOR.submit(_run, job, evaluator)
        return _public(job)


def _run(job, evaluator):
    path = directory(job['id'])
    def progress(completed, total):
        with LOCK:
            job.update(progress=completed, total=total)
    try:
        with LOCK:
            job['status'] = 'running'
        # Explicit CPU placement; no GPU or training runtime is required.
        jax = evaluator.jax
        with jax.default_device(jax.devices('cpu')[0]):
            evaluator.state = jax.device_put(evaluator.state, jax.devices('cpu')[0])
            evaluator.static = jax.device_put(evaluator.static, jax.devices('cpu')[0])
            for model in evaluator.models:
                model.params = jax.device_put(model.params, jax.devices('cpu')[0])
            result = evaluator.run(count=job['metadata']['rollouts_per_action'], seed=job['metadata']['seed'],
                                   cancel=job['cancel'], progress=progress,
                                   analysis_mode=job['metadata'].get('analysis_mode', 'possession'))
        if job['cancel'].is_set():
            raise AnalysisCancelled()
        save(path / 'result.json', result)
        with LOCK:
            job.update(status='complete', result={k: v for k, v in result.items() if k != 'samples'})
    except AnalysisCancelled:
        with LOCK:
            job['status'] = 'canceled'
    except Exception as error:
        with LOCK:
            job.update(status='failed', error=str(error))
    finally:
        with LOCK:
            save(path / 'manifest.json', _public(job))
