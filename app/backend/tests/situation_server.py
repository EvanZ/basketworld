"""Isolated browser-test server. Never connects to MLflow or a live session.

Run: .env/bin/python -m uvicorn app.backend.tests.situation_server:app --port 8093
"""
import numpy as np
from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder

from app.backend.routes.lifecycle_routes import router
from app.backend.state import game_state
from app.backend.tests.test_jax_dev_runtime import _make_runtime

app = FastAPI()
app.include_router(router)


@app.on_event("startup")
def initialize():
    runtime = _make_runtime(env_params={
        "enable_multi_possession": True, "episode_end_mode": "game_clock",
        "game_clock_seconds": 300, "require_all_offense_clear": True,
    })
    game_state.jax_runtime = runtime
    game_state.env = runtime.environment
    game_state.unified_policy = runtime.raw_model
    game_state.defense_policy = runtime.opponent_policy
    game_state.user_team = runtime.user_team
    game_state.obs = runtime.observation_dict(observer_is_offense=runtime.user_team_is_a)


@app.get("/test/situation_state")
def state():
    return jsonable_encoder(game_state.jax_runtime.get_full_game_state(game_state),
                            custom_encoder={np.ndarray: lambda v: v.tolist(), np.generic: lambda v: v.item()})


@app.post("/test/reset")
def reset():
    game_state.jax_runtime.reset(seed=17)
    game_state.episode_states, game_state.actions_log = [], []
    return state()
