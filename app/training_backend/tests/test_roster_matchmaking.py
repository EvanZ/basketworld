import json
from pathlib import Path
from uuid import uuid4
import pytest
from pydantic import ValidationError
from app.training_backend.models import TrainingRunConfig
from app.training_backend.presets import build_halfcourt_multi_possession_preview
from basketworld_jax.train.roster_pfsp import DEFAULTS


def config(**kwargs):
    return TrainingRunConfig(roster_source='league', league_reference={'league_id':str(uuid4()),'version':1,'sha256':'a'*64},
                             roster_matchmaking='pfsp', **kwargs)


def test_config_controls_preview_copy_and_legacy(tmp_path):
    c=config(roster_pfsp_exponent=4,league_team_probability=.9,roster_pfsp_epsilon=.2,roster_pfsp_half_life_updates=250)
    p=build_halfcourt_multi_possession_preview(config=c,run_id=str(uuid4()),repo_root=Path(__file__).resolve().parents[3],data_dir=tmp_path)
    for name, value in {'roster-pfsp-exponent':'4.0','roster-matchmaking':'pfsp','roster-pfsp-epsilon':'0.2','roster-pfsp-half-life-updates':'250.0','roster-pfsp-max-effective-games':'256.0'}.items():
        i=p.argv.index('--'+name);assert p.argv[i+1]==value
    copied=TrainingRunConfig.model_validate(c.model_dump())
    assert copied==c and not any('evidence' in k for k in copied.model_dump())
    assert TrainingRunConfig().roster_matchmaking=='uniform'
    with pytest.raises(ValidationError):TrainingRunConfig(roster_matchmaking='pfsp')
    with pytest.raises(ValidationError):config(roster_pfsp_epsilon=2)
    with pytest.raises(ValueError,match='game-pinned'):
        build_halfcourt_multi_possession_preview(config=config(overrides={'grouped_opponent_sampling':True}),run_id=str(uuid4()),repo_root=Path(__file__).resolve().parents[3],data_dir=tmp_path)


def test_local_inspector_endpoint(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from app.training_backend import main
    c=config();run={'config':c.model_dump(mode='json'),'log_file':str(tmp_path/'training.log')}
    monkeypatch.setattr(main,'_run_or_404',lambda _:run)
    client=TestClient(main.app)
    url='/api/v1/runs/test/roster-matchmaking'
    assert client.get(url).json()['available'] is False
    report={'league_reference':c.league_reference.model_dump(mode='json'),'update':10,'recent_games':[]}
    (tmp_path/'roster_matchmaking.json').write_text(json.dumps(report))
    assert client.get(url).json()['update']==10
    report['league_reference']['version']=2
    (tmp_path/'roster_matchmaking.json').write_text(json.dumps(report))
    assert client.get(url).status_code==409
    run['config']['roster_matchmaking']='uniform'
    assert client.get(url).json()['reason']=='This run uses uniform roster selection.'


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf')])
def test_roster_exponent_validation(value):
    with pytest.raises(ValidationError):
        config(roster_pfsp_exponent=value)
