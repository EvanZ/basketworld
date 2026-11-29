from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
import json
import shutil

import pytest

from basketworld_jax.config import JaxEnvironmentConfig
from basketworld_jax.eval.season_artifacts import prepare_season, read_season_inputs, write_season_inputs
from basketworld_jax.eval.season_checkpoint import pin_checkpoint, preflight_season_checkpoint, verify_checkpoint
from basketworld_jax.eval.season_results import SeasonResultStore, empty_box_score, team_totals
from basketworld_jax.eval.season_schedule import build_season_schedule, league_player_pool, validate_season_schedule
from basketworld_jax.leagues import generate_league, snapshot_digest
from basketworld_jax.models import ActorCriticSpec


def snapshot(size=3, count=4, skills=False):
    value = generate_league(name="Season test", team_count=count, team_size=size, seed=19,
                            rules={"rim_protection_enabled": skills, "contested_shooting_enabled": skills})
    value["version"] = 1
    value["sha256"] = snapshot_digest(value)
    return value


def checkpoint(root, size=3, multi=True):
    path = root / "update_0000100"
    (path / "state").mkdir(parents=True)
    # These tests intentionally use unreadable tensors: preflight must only
    # inspect metadata and hash bytes, never initialize or restore a policy.
    (path / "state" / "tensor").write_bytes(b"test policy bytes")
    spec = ActorCriticSpec(flat_obs_dim=1, training_player_count=size, action_dim_per_player=10,
                           total_action_dim=10 * size, hidden_dims=(8,), multi_possession_features=multi,
                           team_action_mode="autoregressive", offense_action_order="random",
                           defense_action_order="fixed", observation_schema_version=4)
    metadata = {"checkpoint_version": 2, "saved_at": "2026-11-28T00:00:00Z", "update_index": 100,
                "trainer_config": {}, "frozen_config": {}, "policy_spec": asdict(spec),
                "env_config": JaxEnvironmentConfig(players=size, enable_multi_possession=multi).as_metadata()}
    (path / "metadata.json").write_text(json.dumps(metadata))
    return path


def game_result(schedule, index=0, digest="test-digest"):
    game = schedule["games"][index]
    teams = []
    for side in ("team_a", "team_b"):
        players = [{"player_id": pid, "stats": empty_box_score()} for pid in game[f"{side}_player_ids"]]
        players[0]["stats"].update(pts=3, fga=1, fgm=1, three_pa=1, three_pm=1)
        teams.append({"team_id": game[f"{side}_id"], "points": 4, "possessions": 2,
                      "unattributed_points": 1, "unattributed_turnovers": 1, "players": players})
    return {"schema_version": 1, "schedule_id": schedule["schedule_id"], "game_id": game["game_id"],
            "checkpoint_sha256": digest, "completed": True, "truncated": False, "steps": 10,
            "teams": teams}


@pytest.mark.parametrize("size", [3, 4, 5])
@pytest.mark.parametrize("skills", [False, True])
def test_double_round_robin_preserves_rosters_skills_and_balances_sides(size, skills):
    league = snapshot(size, skills=skills)
    schedule = build_season_schedule(league, 0xFFFFFFFF)
    assert len(schedule["games"]) == 12
    assert schedule["games_per_team"] == 6
    appearances, starts, pairs = Counter(), Counter(), defaultdict(list)
    for game in schedule["games"]:
        appearances[game["team_a_id"]] += 1
        appearances[game["team_b_id"]] += 1
        starts[game[f'{game["starting_team"]}_id']] += 1
        pairs[game["matchup_id"]].append(game)
    assert set(appearances.values()) == {6}
    assert set(starts.values()) == {3}
    for first, second in pairs.values():
        assert first["team_a_id"] == second["team_b_id"]
        assert first["team_a_player_ids"] == second["team_b_player_ids"]
        assert first["rng_roots"] != second["rng_roots"]
    pool = league_player_pool(league)
    assert {p.player_id: dict(p.skills) for p in pool.players} == {p["id"]: p["skills"] for p in league["players"]}
    assert build_season_schedule(league, 0xFFFFFFFF) == schedule
    reordered = deepcopy(league)
    reordered["rosters"].reverse()
    reordered["sha256"] = snapshot_digest(reordered)
    assert build_season_schedule(reordered, 0xFFFFFFFF)["games"] == schedule["games"]
    damaged = deepcopy(schedule)
    damaged["games"].pop()
    with pytest.raises(ValueError, match="does not match"):
        validate_season_schedule(damaged, league)


@pytest.mark.parametrize("seed", [-1, 2**32, True, 0.5])
def test_seed_rejects_invalid_values(seed):
    with pytest.raises(ValueError, match="seed"):
        build_season_schedule(snapshot(), seed)


def test_full_league_budget():
    schedule = build_season_schedule(snapshot(count=64), 1)
    assert len(schedule["games"]) == 4032
    assert schedule["games_per_team"] == 126


@pytest.mark.parametrize("size", [3, 4, 5])
def test_preflight_keeps_checkpoint_rules_and_ar_options(tmp_path, size):
    path = checkpoint(tmp_path, size)
    contract = preflight_season_checkpoint(path, snapshot(size), source_run_id="local-run")
    assert contract["environment"]["players"] == size
    assert contract["policy_spec"]["team_action_mode"] == "autoregressive"
    assert contract["policy_spec"]["defense_action_order"] == "fixed"
    assert contract["execution"]["max_game_steps"] > 100
    with pytest.raises(ValueError, match="League requires"):
        preflight_season_checkpoint(path, snapshot(4 if size == 3 else 3), source_run_id="local-run")
    with pytest.raises(ValueError, match="shot-defense"):
        preflight_season_checkpoint(path, snapshot(size, skills=True), source_run_id="local-run")


def test_preflight_requires_full_games(tmp_path):
    with pytest.raises(ValueError, match="multi-possession"):
        preflight_season_checkpoint(checkpoint(tmp_path, multi=False), snapshot(), source_run_id="run")


def test_latest_pins_numbered_update_and_resume_detects_changes(tmp_path):
    path = checkpoint(tmp_path)
    latest = tmp_path / "latest"
    shutil.copytree(path, latest)
    reference, _ = pin_checkpoint(latest, source_run_id="run")
    assert reference["path"] == str(path)
    (latest / "state" / "tensor").write_bytes(b"later training update")
    verify_checkpoint(reference)
    (path / "state" / "tensor").write_bytes(b"changed policy")
    with pytest.raises(ValueError, match="contents have changed"):
        verify_checkpoint(reference)
    shutil.rmtree(path)
    with pytest.raises(ValueError, match="numbered snapshot"):
        pin_checkpoint(latest, source_run_id="run")
    with pytest.raises(ValueError, match="missing"):
        verify_checkpoint(reference)


def test_inputs_survive_checkpoint_deletion_and_rerun_gets_new_identity(tmp_path):
    league = snapshot()
    path = checkpoint(tmp_path)
    options = dict(name="Test", snapshot=league, checkpoint_path=path, source_run_id="run",
                   seed=42, code_provenance={"commit": "test"})
    manifest, schedule = prepare_season(**options)
    rerun, repeat_schedule = prepare_season(**options)
    assert rerun["season_id"] != manifest["season_id"]
    assert repeat_schedule == schedule
    assert rerun["estimator"] == manifest["estimator"]
    directory = tmp_path / "season"
    write_season_inputs(directory, manifest, schedule, league)
    write_season_inputs(directory, manifest, schedule, league)
    shutil.rmtree(path)
    assert read_season_inputs(directory) == (manifest, schedule, league)
    with pytest.raises(ValueError, match="Conflicting immutable"):
        write_season_inputs(directory, rerun, schedule, league)
    assert read_season_inputs(directory)[0] == manifest


def test_result_publication_resume_and_conflicts(tmp_path):
    schedule = build_season_schedule(snapshot(), 5)
    store = SeasonResultStore(tmp_path, schedule, "test-digest")
    result = game_result(schedule)
    assert store.publish(result)
    assert not store.publish(result)
    (tmp_path / ".pending-interrupted").write_text("incomplete bytes")
    resumed = SeasonResultStore(tmp_path, schedule, "test-digest")
    assert len(resumed.completed()) == 1
    assert resumed.remaining_games() == schedule["games"][1:]
    assert team_totals(result["teams"][0])["pts"] == 4
    assert team_totals(result["teams"][0])["tov"] == 1
    conflict = deepcopy(result)
    conflict["steps"] += 1
    with pytest.raises(ValueError, match="Conflicting immutable"):
        store.publish(conflict)
    assert store.completed()[result["game_id"]] == result
    for key, value in [("truncated", True), ("completed", False), ("checkpoint_sha256", "wrong")]:
        invalid = {**game_result(schedule, 1), key: value}
        with pytest.raises(ValueError):
            store.publish(invalid)
    invalid = game_result(schedule, 1)
    invalid["teams"][0]["players"][0]["stats"]["fga"] = 0
    with pytest.raises(ValueError, match="makes"):
        store.publish(invalid)
    assert len(store.completed()) == 1
