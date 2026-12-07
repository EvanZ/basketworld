import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from app.backend.tests.test_jax_dev_runtime import _make_runtime
from app.backend.tests.test_situations import draft_from, assert_state_equal
from app.backend.state import GameState
from app.backend.schemas import SituationAnalysisRequest
from app.backend.situations import situation_command
from app.backend import situation_analysis as jobs
from basketworld_jax.eval.situation_actions import summarize, AnalysisCancelled
from basketworld_jax.box_score import BOX_SCORE_FIELDS


def request_for(runtime, game):
    response = situation_command(runtime, game, 'begin')['state']
    draft = draft_from(response)
    draft['shot_clock'] = 1
    return SituationAnalysisRequest(token=response['situation']['token'], draft=draft,
                                    selected_player=0, rollouts_per_action=2)


def test_capture_and_real_jax_rollouts_preserve_live_state_rng_and_pair_all_actions():
    runtime = _make_runtime(env_params={'grid_size': 9, 'enable_multi_possession': True, 'episode_end_mode': 'game_clock', 'game_clock_seconds': 300})
    game = GameState()
    request = request_for(runtime, game)
    from basketworld_jax.eval.mcts_regret_jax import _observation_kwargs
    from basketworld_jax.env.minimal import build_policy_observation_batch_with_role_flag
    obs = build_policy_observation_batch_with_role_flag(runtime.static, runtime.state, 1., runtime.jnp,
                                                        **_observation_kwargs(runtime.raw_model.spec))
    from dataclasses import asdict
    runtime.raw_model.spec = SimpleNamespace(**asdict(runtime.raw_model.spec), flat_obs_dim=obs.shape[-1])
    before = runtime.capture_snapshot()
    evaluator, arrays, metadata = jobs.capture(runtime, request)
    assert_state_equal(runtime.state, before['state'])
    np.testing.assert_array_equal(runtime.raw_model._sample_key, before['raw_model_sample_key'])
    assert int(np.asarray(evaluator.state.shot_clock)[0]) == 1
    result = evaluator.run(count=2, seed=13, cancel=threading.Event(), progress=lambda *_: None, chunk_size=2, max_steps=8)
    assert len(result['samples']) == 2 * len(evaluator.actions)
    for action in evaluator.actions:
        assert {r['index'] for r in result['samples'] if r['action'] == action} == {0, 1}
    assert all(row['completed'] == 2 for row in result['rows'])
    assert all(row['paired_count'] == 2 for row in result['rows'])
    assert result['rows'][0]['mean'] >= result['rows'][-1]['mean']
    assert_state_equal(runtime.state, before['state'])
    np.testing.assert_array_equal(runtime._rng_key, before['rng_key'])
    np.testing.assert_array_equal(runtime.raw_model._sample_key, before['raw_model_sample_key'])
    again = evaluator.run(count=2, seed=13, cancel=threading.Event(), progress=lambda *_: None, chunk_size=2, max_steps=8)
    assert result == again
    cancel = threading.Event(); cancel.set()
    with pytest.raises(AnalysisCancelled):
        evaluator.run(count=2, seed=13, cancel=cancel, progress=lambda *_: None)
    assert metadata['constructed']


def test_paired_summaries_box_scores_and_truncation():
    samples = []
    for action in [0, 7]:
        for i in range(3):
            stats = np.zeros((2, len(BOX_SCORE_FIELDS)))
            stats[0, BOX_SCORE_FIELDS.index('ast')] = action == 0
            samples.append(dict(index=i, action=action, completed=not(action == 7 and i == 2),
                                value=i + (action == 7), scores=[i + (action == 7), 0],
                                players=stats.tolist(), unattributed_turnovers=[1, 0]))
    rows = summarize(samples, [0, 7], [0.5]*14, 0, [[0], [1]], 0)
    shot, stay = rows
    assert shot['advantage'] == 1 and shot['advantage_ci'] == [1, 1]
    assert stay['advantage'] == 0 and stay['advantage_ci'] == [0, 0]
    assert shot['paired_count'] == 2 and shot['truncated'] == 1
    assert shot['box_score'][0]['totals']['pts'] == 1.5
    assert shot['box_score'][0]['totals']['tov'] == 1
    assert stay['box_score'][0]['players'][0]['ast'] == 1


def test_saved_results_survive_manager_restart_and_reject_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'STORE', tmp_path)
    analysis_id = 'a'*32
    path = jobs.directory(analysis_id); path.mkdir()
    manifest = {'id': analysis_id, 'status': 'running', 'created_at': '2026-12-05', 'metadata': {}}
    jobs.save(path/'manifest.json', manifest)
    assert jobs.get_analysis(analysis_id)['status'] == 'interrupted'
    jobs.save(path/'result.json', {'rows': [{'mean': 1}], 'samples': [1]})
    result = jobs.get_analysis(analysis_id)
    assert result['status'] == 'complete' and result['result']['rows'] == [{'mean': 1}]
    assert 'samples' not in result['result']
    assert jobs.list_analyses()[0]['id'] == analysis_id
    with pytest.raises(ValueError):
        jobs.get_analysis('../../secrets')


def test_capture_rejects_stale_session():
    runtime = _make_runtime()
    with pytest.raises(ValueError, match='current Situation'):
        jobs.capture(runtime, SituationAnalysisRequest(token='stale', selected_player=0))


def test_job_routes_persist_complete_results_and_cancel(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.backend.routes import lifecycle_routes
    import jax
    monkeypatch.setattr(jobs, 'STORE', tmp_path)
    monkeypatch.setattr(jobs, 'JOBS', {})
    queued = []
    monkeypatch.setattr(jobs, 'EXECUTOR', SimpleNamespace(submit=lambda fn,*args: queued.append((fn,args))))
    evaluator = SimpleNamespace(actions=[0,7],jax=jax,state=np.array([0]),static=np.array([0]),models=[],
        run=lambda **kwargs: {'rows':[{'mean':1}], 'samples':[{'value':1}]})
    monkeypatch.setattr(jobs, 'capture', lambda runtime,request: (evaluator, {'positions':np.zeros((1,2,2))},
        {'rollouts_per_action':request.rollouts_per_action,'seed':request.seed,'selected_player':0}))
    monkeypatch.setattr(lifecycle_routes, 'game_state', SimpleNamespace(jax_runtime=object()))
    app=FastAPI();app.include_router(lifecycle_routes.router)
    client=TestClient(app)
    first=client.post('/api/situation/analyses',json={'token':'x','selected_player':0,'rollouts_per_action':2})
    assert first.status_code==200
    ident=first.json()['id']
    assert client.post('/api/situation/analyses',json={'token':'x','selected_player':0}).status_code==400
    fn,args=queued.pop();fn(*args)
    assert client.get(f'/api/situation/analyses/{ident}').json()['status']=='complete'
    assert (tmp_path/ident/'state.npz').exists()
    assert json.loads((tmp_path/ident/'result.json').read_text())['samples']==[{'value':1}]
    jobs.JOBS.clear()  # Simulate a fresh server; no model/runtime required to read.
    monkeypatch.setattr(lifecycle_routes, 'game_state', SimpleNamespace(jax_runtime=None))
    assert client.get(f'/api/situation/analyses/{ident}').json()['result']['rows']==[{'mean':1}]
    assert client.get('/api/situation/analyses').json()['analyses'][0]['id']==ident
    monkeypatch.setattr(lifecycle_routes, 'game_state', SimpleNamespace(jax_runtime=object()))
    other=client.post('/api/situation/analyses',json={'token':'x','selected_player':0}).json()['id']
    client.post(f'/api/situation/analyses/{other}/cancel')
    assert jobs.JOBS[other]['cancel'].is_set()
    fn,args=queued.pop();fn(*args)
    assert client.get(f'/api/situation/analyses/{other}').json()['status']=='canceled'
