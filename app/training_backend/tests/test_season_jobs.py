import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.training_backend.config import Settings
from app.training_backend.database import TrainingRepository
from app.training_backend.jobs import JobManager
from app.training_backend.models import TrainingRunConfig
from app.training_backend.leagues import LeagueLibrary, LeagueCreate, DeleteLeagueRequest, DraftConflict
from app.training_backend.season_routes import SeasonCreate
from app.training_backend.season_jobs import recover_deleted_season_directories
from basketworld_jax.eval.season_results import SeasonResultStore
from tests.test_jax_season_foundations import checkpoint, game_result


@pytest.fixture
def setup(tmp_path, monkeypatch):
    settings=Settings(repo_root=Path(__file__).resolve().parents[3],data_dir=tmp_path/'data',
                      database_path=tmp_path/'db.duckdb',cors_origins=(),poll_interval_seconds=.1)
    settings.ensure_directories()
    repository=TrainingRepository(settings.database_path);repository.initialize()
    manager=JobManager(settings,repository)
    monkeypatch.setattr(manager,'_launch',lambda row:row)
    run=manager.create_and_launch(config=TrainingRunConfig(),idempotency_key='test')
    path=checkpoint(tmp_path/'checkpoints')
    repository.update_run(run['id'],status='completed',checkpoint_path=str(path))
    library=LeagueLibrary(repository,settings.data_dir)
    draft=library.create(LeagueCreate(name='Season tests',team_count=2,team_size=3))
    league=library.publish(draft['draft']['league_id'],draft['revision'])
    request=SeasonCreate(name='Season',league_reference={k:league[k] for k in ('league_id','version','sha256')},
                         source_run_id=run['id'],checkpoint_path=str(path))
    return manager,library,request,run


def test_season_creation_rerun_and_checkpoint_link(setup):
    manager,_,request,_=setup
    service=manager.seasons
    first=service.create(request); second=service.create(request)
    assert first['id']!=second['id']
    assert first['manifest']['schedule_id']==second['manifest']['schedule_id']
    assert first['status']=='ready'
    assert first['total_games']==2
    assert len(first['players'])==6
    assert list(service.directory(first['id']).iterdir())
    assert service.repository.list(request.league_reference.league_id)[0]['id']==second['id']


def test_slot_blocks_in_both_directions_and_stop_keeps_ownership(setup,monkeypatch):
    manager,_,request,run=setup
    service=manager.seasons
    season=service.create(request)
    manager.repository.update_run(run['id'],status='running')
    with pytest.raises(RuntimeError,match='already active'):
        service.launch(season['id'])
    manager.repository.update_run(run['id'],status='completed')
    service.repository.update(season['id'],status='running',pid=123,process_start_token='test')
    for operation in (lambda:manager._require_available_worker_slot(run['id']),
                      lambda:manager.create_and_launch(config=TrainingRunConfig(),idempotency_key='another')):
        with pytest.raises(RuntimeError,match='Season'):
            operation()
    service.stop(season['id'])
    assert service.repository.get(season['id'])['status']=='stopping'
    assert (service.directory(season['id'])/'stop').exists()
    with pytest.raises(RuntimeError,match='Season'):
        manager._require_available_worker_slot(run['id'])
    with pytest.raises(RuntimeError,match='Stop the season'):
        service.delete(season['id'],'Season')


def test_crash_recovers_published_game_before_failed_status(setup,monkeypatch):
    manager,_,request,_=setup
    service=manager.seasons; season=service.create(request)
    row=service.repository.get(season['id'])
    store=SeasonResultStore(service.directory(row['id'])/'games',row['schedule'],row['manifest']['checkpoint']['sha256'])
    store.publish(game_result(row['schedule'],digest=row['manifest']['checkpoint']['sha256']))
    service.repository.update(row['id'],status='running',pid=99999999,process_start_token='gone')
    service.poll()
    recovered=service.repository.get(row['id'])
    assert recovered['status']=='failed' and recovered['completed_games']==1
    # Recovering again cannot double count the already-published result.
    service.recover(recovered)
    assert service.repository.get(row['id'])['completed_games']==1


def test_launch_restart_recovery_and_rating_keeps_worker_slot(setup, monkeypatch):
    from app.training_backend.season_jobs import SeasonJobs
    from basketworld_jax.eval.season import write_status
    manager,_,request,_=setup
    service=manager.seasons; season=service.create(request)
    calls=[]
    def spawn(command, **kwargs):
        calls.append((command,kwargs))
        return SimpleNamespace(pid=12345, poll=lambda:None)
    monkeypatch.setattr('app.training_backend.season_jobs.subprocess.Popen',spawn)
    monkeypatch.setattr('app.training_backend.jobs._process_start_token',lambda pid:'identity')
    monkeypatch.setattr('app.training_backend.jobs._process_matches',lambda pid,token:pid==12345 and token=='identity')
    assert service.launch(season['id'])['status']=='running'
    assert calls[0][1]['env']['JAX_PLATFORMS']=='cpu'
    assert 'basketworld_jax.eval.season' in calls[0][0]
    assert calls[0][1]['start_new_session']
    # A restarted backend has no Popen handle; PID plus start token owns the slot.
    restored=SeasonJobs(manager)
    directory=restored.directory(season['id'])
    row=restored.repository.get(season['id'])
    store=SeasonResultStore(directory/'games',row['schedule'],row['manifest']['checkpoint']['sha256'])
    for index in range(len(row['schedule']['games'])):
        store.publish(game_result(row['schedule'],index,digest=row['manifest']['checkpoint']['sha256']))
    write_status(directory,state='running',phase='rating')
    restored.poll()
    assert restored.repository.get(season['id'])['completed_games']==2
    with pytest.raises(RuntimeError,match='Season'):
        manager._require_available_worker_slot('')
    (directory/'ratings.json').write_text(json.dumps({'available':False,'reason':'test'}))
    write_status(directory,state='completed',phase='completed')
    restored.poll()
    assert restored.repository.get(season['id'])['status']=='running'
    monkeypatch.setattr('app.training_backend.jobs._process_matches',lambda pid,token:False)
    restored.poll()
    assert restored.repository.get(season['id'])['status']=='completed'
    manager._require_available_worker_slot('')


def test_detached_worker_recovers_durable_games_and_finishes_ratings(setup):
    import time
    manager,_,request,_=setup
    service=manager.seasons; season=service.create(request)
    row=service.repository.get(season['id'])
    directory=service.directory(season['id'])
    store=SeasonResultStore(directory/'games',row['schedule'],row['manifest']['checkpoint']['sha256'])
    # Emulate a prior worker dying after game publication but before ingestion
    # or rating. The real detached CLI needs no policy restore in this case.
    for index in range(len(row['schedule']['games'])):
        store.publish(game_result(row['schedule'],index,digest=row['manifest']['checkpoint']['sha256']))
    service.launch(season['id'])
    process=service._processes[season['id']]
    try:
        deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            service.poll()
            row=service.repository.get(season['id'])
            if row['status'] not in {'starting','running','stopping'}:
                break
            time.sleep(.1)
        assert row['status']=='completed', (directory/'worker.log').read_text()
        assert row['completed_games']==2
        assert json.loads((directory/'ratings.json').read_text())['available']
        skills=json.loads((directory/'skill_ratings_v1.json').read_text())
        assert not skills['available'] and 'at least' in skills['reason']
        assert service.detail(season['id'])['standings'][0]['games']==2
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def test_league_delete_cascades_and_keeps_checkpoint(setup):
    manager,library,request,_=setup
    service=manager.seasons; season=service.create(request)
    league_id=str(request.league_reference.league_id)
    current=library.get(league_id)
    confirmation=DeleteLeagueRequest(revision=current['revision'],name=current['draft']['name'])
    service.repository.update(season['id'],status='running')
    with pytest.raises(DraftConflict,match='active season'):
        library.delete(league_id,confirmation)
    service.repository.update(season['id'],status='stopped')
    library.delete(league_id,confirmation)
    assert service.repository.list()==[]
    assert not service.directory(season['id']).exists()
    assert Path(request.checkpoint_path).is_dir()


def test_interrupted_deletion_recovery(setup):
    manager,_,request,_=setup
    service=manager.seasons; season=service.create(request)
    directory=service.directory(season['id'])
    staged=directory.with_name('.deleted-'+directory.name)
    directory.rename(staged)
    recover_deleted_season_directories(manager.repository,manager.settings.data_dir)
    assert directory.exists() and not staged.exists()
    service.delete(season['id'],'Season')
    assert Path(request.checkpoint_path).exists()
    with pytest.raises(KeyError):
        service.repository.get(season['id'])


def test_resume_rejects_deleted_checkpoint_without_destroying_records(setup):
    import shutil
    manager,_,request,_=setup
    service=manager.seasons; season=service.create(request)
    service.repository.update(season['id'],status='stopped')
    shutil.rmtree(request.checkpoint_path)
    assert service.detail(season['id'])['id']==season['id']
    with pytest.raises(ValueError,match='missing'):
        service.launch(season['id'])
    assert service.repository.get(season['id'])['status']=='stopped'


def test_season_http_contract(setup):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.training_backend.season_routes import season_router
    manager,_,request,run=setup
    app=FastAPI();app.include_router(season_router(lambda:manager.seasons))
    with TestClient(app) as client:
        payload=request.model_dump(mode='json')
        assert client.get('/api/v1/worker-slot').json() is None
        response=client.get(f"/api/v1/runs/{run['id']}/season-checkpoints")
        assert response.status_code==200 and len(response.json())==1
        preview=client.post('/api/v1/seasons/preview',json=payload)
        assert preview.status_code==200 and preview.json()['total_games']==2
        assert client.post('/api/v1/seasons/preview',json={**payload,'seed':-1}).status_code==422
        created=client.post('/api/v1/seasons',json=payload)
        assert created.status_code==201
        sid=created.json()['id']
        assert client.get(f'/api/v1/seasons/{sid}').json()['status']=='ready'
        assert client.post(f'/api/v1/seasons/{sid}/skill-ratings').status_code==409
        assert len(client.get(f'/api/v1/leagues/{request.league_reference.league_id}/seasons').json())==1
        manager.repository.update_run(run['id'],status='running')
        assert client.get('/api/v1/worker-slot').json()['kind']=='training'
        assert client.post(f'/api/v1/seasons/{sid}/start').status_code==409
        assert client.request('DELETE',f'/api/v1/seasons/{sid}',json={'name':'wrong'}).status_code==422
        assert client.request('DELETE',f'/api/v1/seasons/{sid}',json={'name':'Season'}).status_code==200
        assert client.get(f'/api/v1/seasons/{sid}').status_code==404


def test_skill_rating_backfill_without_checkpoint_is_cached_and_preserves_inputs(setup, monkeypatch):
    import shutil
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.training_backend.season_routes import season_router
    from basketworld_jax.eval.season_results import publish_json_once
    manager,library,request,_=setup
    draft=library.create(LeagueCreate(name='Rating backfill',team_count=24,team_size=3))
    league=library.publish(draft['draft']['league_id'],draft['revision'])
    request=SeasonCreate(**{**request.model_dump(), 'league_reference':{k:league[k] for k in ('league_id','version','sha256')}})
    service=manager.seasons;season=service.create(request);sid=season['id']
    row=service.repository.get(sid);directory=service.directory(sid)
    results=[game_result(row['schedule'],index,digest=row['manifest']['checkpoint']['sha256']) for index in range(row['total_games'])]
    service.repository.ingest(sid,results)
    service.repository.update(sid,status='completed')
    publish_json_once(directory/'ratings.json',{'available':True,'test':'preserve original team ratings'})
    before={p.name:p.read_bytes() for p in directory.iterdir() if p.is_file()}
    shutil.rmtree(request.checkpoint_path)
    app=FastAPI();app.include_router(season_router(lambda:service))
    with TestClient(app) as client:
        response=client.post(f'/api/v1/seasons/{sid}/skill-ratings')
        assert response.status_code==200,response.text
        output=response.json()['skill_ratings']
        assert output['available'],output
        assert len(output['players'])==72
        assert {p['rank'] for p in output['players'].values()}=={1}
        assert output['selected_alpha']==100
        assert output['provenance']['checkpoint']==row['manifest']['checkpoint']
        assert output['provenance']['manifest_sha256']
        assert output['uncertainty']['requested']==2000
        for name,content in before.items():assert (directory/name).read_bytes()==content
        assert service.repository.games(sid)==sorted(results,key=lambda g:g['game_id'])
        win_response=client.post(f'/api/v1/seasons/{sid}/skill-win-ratings')
        assert win_response.status_code==200,win_response.text
        win_output=win_response.json()['win_skill_ratings']
        assert win_output['available'] and win_output['outcome']=='win_score'
        assert win_output['estimator_version']=='season_skill_win_score_ridge_v1'
        assert client.get(f'/api/v1/seasons/{sid}').json()['win_skill_ratings']==win_output
        assert client.get(f'/api/v1/seasons/{sid}').json()['skill_ratings']==output
        monkeypatch.setattr('basketworld_jax.eval.season_skill_ratings.calculate_skill_ratings',lambda *a,**kw:pytest.fail('Cached ratings refitted'))
        assert client.post(f'/api/v1/seasons/{sid}/skill-ratings').json()['skill_ratings']==output
        assert client.post(f'/api/v1/seasons/{sid}/skill-win-ratings').json()['win_skill_ratings']==win_output
        assert client.get(f'/api/v1/seasons/{sid}').json()['skill_ratings']==output
