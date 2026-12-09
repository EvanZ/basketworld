"""Local season creation, lifecycle, and result browsing."""
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .leagues import LeagueReference


class SeasonCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=1, max_length=120)
    league_reference: LeagueReference
    source_run_id: UUID
    checkpoint_path: str
    action_mode: Literal['sampled', 'argmax'] = 'sampled'
    seed: int = Field(default=0, ge=0, le=4294967295, strict=True)


class SeasonDelete(BaseModel):
    name: str


def season_router(service_getter):
    router = APIRouter(prefix='/api/v1', tags=['seasons'])

    def invoke(fn):
        try:
            return fn()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get('/worker-slot')
    def worker_slot():
        service = service_getter()
        with service.manager._lock:
            training = service.manager.repository.list_active_runs()
            seasons = service.repository.list(active_only=True)
            if training:
                return {'kind': 'training', **{k: training[0][k] for k in ('id', 'name', 'status')}}
            if seasons:
                return {'kind': 'season', **{k: seasons[0][k] for k in ('id', 'name', 'status')}}
            return None

    @router.get('/runs/{run_id}/season-checkpoints')
    def checkpoints(run_id: UUID):
        return invoke(lambda: service_getter().checkpoints(str(run_id)))

    @router.post('/seasons/preview')
    def preview(request: SeasonCreate):
        def operation():
            manifest, schedule, _ = service_getter().preview(request)
            return {'manifest': manifest, 'total_games': len(schedule['games']), 'games_per_team': schedule['games_per_team']}
        return invoke(operation)

    @router.post('/seasons', status_code=201)
    def create(request: SeasonCreate):
        return invoke(lambda: service_getter().create(request))

    @router.get('/leagues/{league_id}/seasons')
    def seasons(league_id: UUID):
        return invoke(lambda: service_getter().repository.list(str(league_id)))

    @router.get('/seasons/{season_id}')
    def detail(season_id: UUID):
        return invoke(lambda: service_getter().detail(str(season_id)))

    @router.get('/seasons/{season_id}/games/{game_id}')
    def game(season_id: UUID, game_id: str):
        return invoke(lambda: service_getter().game(str(season_id), game_id))

    @router.post('/seasons/{season_id}/start')
    @router.post('/seasons/{season_id}/resume')
    def launch(season_id: UUID):
        return invoke(lambda: service_getter().launch(str(season_id)))

    @router.post('/seasons/{season_id}/stop')
    def stop(season_id: UUID):
        return invoke(lambda: service_getter().stop(str(season_id)))

    @router.post('/seasons/{season_id}/skill-ratings')
    def skill_ratings(season_id: UUID):
        return invoke(lambda: service_getter().skill_ratings(str(season_id)))

    @router.post('/seasons/{season_id}/skill-win-ratings')
    def skill_win_ratings(season_id: UUID):
        return invoke(lambda: service_getter().skill_ratings(str(season_id), outcome='win_score'))

    @router.delete('/seasons/{season_id}')
    def delete(season_id: UUID, request: SeasonDelete):
        return invoke(lambda: service_getter().delete(str(season_id), request.name))

    return router
