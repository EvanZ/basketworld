"""Restart launches fresh training while retaining the source's immutable results."""
import json
from pathlib import Path

import pytest

from app.training_backend.config import Settings
from app.training_backend.database import TrainingRepository
from app.training_backend.jobs import JobManager
from app.training_backend.models import TrainingRunConfig


@pytest.fixture
def setup(tmp_path, monkeypatch):
    settings = Settings(repo_root=tmp_path / 'repo', data_dir=tmp_path / 'data',
        database_path=tmp_path / 'data' / 'training.duckdb', cors_origins=(), poll_interval_seconds=1)
    settings.ensure_directories()
    repository = TrainingRepository(settings.database_path)
    repository.initialize()
    manager = JobManager(settings, repository)
    monkeypatch.setattr(manager, '_launch', lambda run: run)
    source = manager.create_and_launch(config=TrainingRunConfig(name='Original', num_updates=50000,
        policy_seed=7, historical_eval_updates=[100, 250, 50000], resume_entropy_coefficient=.3,
        overrides={'ent_coef_start': .3, 'ent_coef_end': .3, 'entropy_decay_updates': 1}),
        idempotency_key='original-test-run')
    artifact = settings.data_dir / 'runs' / source['id'] / 'checkpoints' / 'historical_opponent_evaluation.json'
    artifact.parent.mkdir(parents=True)
    artifact.write_text('{"matches": [{"candidate_update": 100}]}')
    source = repository.update_run(source['id'], status='failed', current_update=21,
        checkpoint_path=str(artifact.parent / 'latest'), mlflow_run_id='old-mlflow-id')
    return manager, repository, source, artifact


def test_restart_is_fresh_linked_and_idempotent(setup, monkeypatch):
    manager, repository, source, artifact = setup
    from app.training_backend.application_training import APPLICATION_PRESET_VALUES
    # The source launch froze gamma=1. Restart must not inherit a new default.
    monkeypatch.setitem(APPLICATION_PRESET_VALUES, 'gamma', .5)
    original_bytes = artifact.read_bytes()
    original_events = repository.list_events(source['id'])
    restarted = manager.restart(source['id'], idempotency_key='restart-test-key')
    assert restarted['id'] != source['id']
    assert restarted['current_update'] == 0
    assert restarted['mlflow_run_id'] is None
    assert restarted['checkpoint_path'] is None
    assert restarted['target_updates'] == source['target_updates']
    assert restarted['config']['policy_seed'] == 7
    assert restarted['config']['historical_eval_updates'] == [100, 250, 50000]
    assert restarted['config']['overrides']['gamma'] == 1.
    assert restarted['config']['overrides']['ent_coef_start'] == .3
    assert restarted['config']['resume_entropy_coefficient'] is None
    assert '--resume-checkpoint' not in restarted['command']
    assert '--mlflow-resume-run-id' not in restarted['command']
    assert restarted['provenance']['restart_of']['run_id'] == source['id']
    assert repository.get_run(source['id']) == source
    assert repository.list_events(source['id']) == original_events
    assert artifact.read_bytes() == original_bytes
    assert manager.restart(source['id'], idempotency_key='restart-test-key')['id'] == restarted['id']
    assert len(repository.list_runs()) == 2
    assert len([e for e in repository.list_events(restarted['id']) if e['event_type'] == 'restarted_from']) == 1


@pytest.mark.parametrize('status', ['running', 'starting', 'pausing', 'stopping'])
def test_restart_rejects_active_source(setup, status):
    manager, repository, source, _ = setup
    repository.update_run(source['id'], status=status)
    with pytest.raises(RuntimeError):
        manager.restart(source['id'], idempotency_key='restart-test-key')
    assert len(repository.list_runs()) == 1


def test_restart_rejects_live_source_process(setup, monkeypatch):
    manager, repository, source, _ = setup
    monkeypatch.setattr('app.training_backend.jobs._process_matches', lambda *args: True)
    with pytest.raises(RuntimeError, match='worker to exit'):
        manager.restart(source['id'], idempotency_key='restart-test-key')
    assert len(repository.list_runs()) == 1


def test_restart_rejects_another_active_worker(setup):
    manager, repository, source, _ = setup
    other = manager.create_and_launch(config=TrainingRunConfig(), idempotency_key='another-test-run')
    repository.update_run(other['id'], status='running')
    with pytest.raises(RuntimeError, match='already active'):
        manager.restart(source['id'], idempotency_key='restart-test-key')
    assert len(repository.list_runs()) == 2


def test_restart_pins_original_league_bytes_even_if_archived(setup):
    manager, repository, _, _ = setup
    from app.training_backend.leagues import LeagueCreate, LeagueLibrary, LeagueReference
    library = LeagueLibrary(repository, manager.settings.data_dir)
    draft = library.create(LeagueCreate(name='Saved league', team_count=2, team_size=5, seed=8))
    snapshot = library.publish(draft['draft']['league_id'], draft['revision'])
    reference = LeagueReference(**{k: snapshot[k] for k in ('league_id', 'version', 'sha256')})
    source = manager.create_and_launch(config=TrainingRunConfig(roster_source='league',
        league_reference=reference), idempotency_key='league-source-run')
    repository.update_run(source['id'], status='stopped')
    saved = manager.settings.data_dir / 'runs' / source['id'] / 'league.json'
    original = saved.read_bytes()
    library.archive(snapshot['league_id'], True)
    restarted = manager.restart(source['id'], idempotency_key='restart-league-key')
    assert (manager.settings.data_dir / 'runs' / restarted['id'] / 'league.json').read_bytes() == original
    assert saved.read_bytes() == original
    assert restarted['config']['league_reference'] == source['config']['league_reference']


def test_restart_endpoint_uses_idempotency_and_reports_conflicts(setup, monkeypatch):
    from fastapi.testclient import TestClient
    import app.training_backend.main as backend
    manager, repository, source, _ = setup
    monkeypatch.setattr(backend, 'manager', manager)
    monkeypatch.setattr(backend, 'repository', repository)
    monkeypatch.setattr(manager, 'poll', lambda: None)
    client = TestClient(backend.app)
    url = f'/api/v1/runs/{source["id"]}/restart'
    assert client.post(url, json={}).status_code == 422
    result = client.post(url, json={'idempotency_key': 'restart-api-test'})
    assert result.status_code == 200
    child = result.json()['run']
    assert child['provenance']['restart_of']['run_id'] == source['id']
    assert client.post(url, json={'idempotency_key': 'restart-api-test'}).json()['run']['id'] == child['id']
    repository.update_run(source['id'], status='running')
    assert client.post(url, json={'idempotency_key': 'different-api-test'}).status_code == 409
