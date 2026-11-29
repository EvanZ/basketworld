from copy import deepcopy
from uuid import uuid4

import pytest

from app.training_backend.database import TrainingRepository
from app.training_backend.season_repository import SeasonRepository
from basketworld_jax.eval.season_results import SeasonResultStore, empty_box_score
from basketworld_jax.eval.season_schedule import build_season_schedule
from basketworld_jax.leagues import generate_league, snapshot_digest


@pytest.fixture
def season(tmp_path):
    repository = TrainingRepository(tmp_path / "trainer.duckdb")
    repository.initialize()
    repository.initialize()  # Migration is safe on every backend startup.
    league = generate_league(name="Tests", team_count=2, team_size=3, seed=1)
    league["version"] = 1
    league["sha256"] = snapshot_digest(league)
    schedule = build_season_schedule(league, 42)
    manifest = {"season_id": str(uuid4()), "name": "Season", "schedule_id": schedule["schedule_id"],
                "league_reference": schedule["league_reference"], "checkpoint": {"sha256": "digest"}}
    seasons = SeasonRepository(repository)
    seasons.insert_ready(manifest, schedule)
    results = []
    for game in schedule["games"]:
        results.append({"schema_version": 1, "schedule_id": schedule["schedule_id"],
                        "game_id": game["game_id"], "checkpoint_sha256": "digest", "completed": True,
                        "truncated": False, "steps": 10,
                        "teams": [{"team_id": game[f"{side}_id"], "points": 0, "possessions": 2,
                                   "unattributed_points": 0, "unattributed_turnovers": 0,
                                   "players": [{"player_id": pid, "stats": empty_box_score()}
                                               for pid in game[f"{side}_player_ids"]]}
                                  for side in ("team_a", "team_b")]})
    return seasons, manifest, schedule, results


def test_durable_game_recovery_and_duplicate_ingestion(season, tmp_path):
    seasons, manifest, schedule, results = season
    store = SeasonResultStore(tmp_path / "games", schedule, "digest")
    store.publish(results[0])
    # Simulate worker exit after publication, before the trainer reads it.
    recovered = SeasonResultStore(tmp_path / "games", schedule, "digest")
    assert seasons.ingest(manifest["season_id"], list(recovered.completed().values())) == 1
    assert seasons.ingest(manifest["season_id"], results) == 1
    assert seasons.ingest(manifest["season_id"], results) == 0
    current = seasons.get(manifest["season_id"])
    assert current["completed_games"] == current["total_games"] == 2
    # Evaluation completion is deliberately separate from rating completion.
    assert current["status"] == "ready"
    with seasons.repository._connection() as connection:
        assert connection.execute("SELECT count(*) FROM season_player_stats").fetchone()[0] == 12
        assert connection.execute("SELECT count(*) FROM schema_migrations WHERE version=4").fetchone()[0] == 1


def test_conflict_rolls_back_game_player_rows_and_progress(season):
    seasons, manifest, _, results = season
    season_id = manifest["season_id"]
    seasons.ingest(season_id, results[:1])
    conflict = deepcopy(results[0])
    conflict["steps"] += 1
    with pytest.raises(ValueError, match="Conflicting completed"):
        seasons.ingest(season_id, [results[1], conflict])
    assert seasons.get(season_id)["completed_games"] == 1
    assert seasons.games(season_id) == results[:1]
    with seasons.repository._connection() as connection:
        assert connection.execute("SELECT count(*) FROM season_player_stats").fetchone()[0] == 6


def test_wrong_season_rejected_without_partial_insertion(season):
    seasons, manifest, _, results = season
    invalid = deepcopy(results[1])
    invalid["teams"][0]["players"].reverse()
    with pytest.raises(ValueError, match="identities/order"):
        seasons.ingest(manifest["season_id"], [results[0], invalid])
    assert seasons.get(manifest["season_id"])["completed_games"] == 0
    assert seasons.games(manifest["season_id"]) == []
