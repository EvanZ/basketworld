"""Versioned double round robins over an exact published league snapshot.

Season matchups are deliberately separate from skill-study sampling groups.
There is no skill resampling, roster shuffling, or checkpoint-dependent RNG here.
"""
from __future__ import annotations

from itertools import combinations
import hashlib

from basketworld_jax.eval.fixed_pool import PlayerPool, pool_id_for_payload
from basketworld_jax.eval.skills import registry_for_schema
from basketworld_jax.leagues import canonical_bytes, validate_snapshot


SEASON_SCHEDULE_VERSION = "double_round_robin_v1"
RNG_STREAMS = ("reset", "environment", "policy", "attribution")


def validate_seed(seed: int) -> int:
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("Season seed must be an integer from 0 to 4294967295.")
    return seed


def seed_for(seed: int, identity: str, stream: str) -> int:
    """Stable uint32 root, independent of worker lanes and execution order."""
    validate_seed(seed)
    key = [SEASON_SCHEDULE_VERSION, seed, identity, stream]
    return int.from_bytes(hashlib.sha256(canonical_bytes(key)).digest()[:4], "big")


def build_season_schedule(snapshot: dict, seed: int) -> dict:
    validate_snapshot(snapshot)
    validate_seed(seed)
    teams = sorted(snapshot["rosters"], key=lambda team: team["id"])
    games = []
    for first, second in combinations(teams, 2):
        matchup_id = f'{first["id"]}:{second["id"]}'
        opening_slot = seed_for(seed, matchup_id, "opening") % 2
        # Swapping slots while keeping the opening slot gives each real team
        # one opening possession, as well as one game in each stable slot.
        for leg, (team_a, team_b) in enumerate(((first, second), (second, first))):
            game_id = f"{matchup_id}:{leg}"
            games.append({
                "game_id": game_id,
                "matchup_id": matchup_id,
                "leg": leg,
                "team_a_id": team_a["id"],
                "team_b_id": team_b["id"],
                "team_a_player_ids": [m["player_id"] for m in team_a["members"]],
                "team_b_player_ids": [m["player_id"] for m in team_b["members"]],
                "starting_team": "team_a" if opening_slot == 0 else "team_b",
                "rng_roots": {stream: seed_for(seed, game_id, stream) for stream in RNG_STREAMS},
            })
    payload = {
        "schema_version": SEASON_SCHEDULE_VERSION,
        "league_reference": {k: snapshot[k] for k in ("league_id", "version", "sha256")},
        "seed": seed,
        "team_size": snapshot["team_size"],
        "team_ids": [team["id"] for team in teams],
        "games_per_team": 2 * (len(teams) - 1),
        "games": games,
    }
    payload["schedule_id"] = hashlib.sha256(canonical_bytes(payload)).hexdigest()
    return payload


def validate_season_schedule(schedule: dict, snapshot: dict) -> dict:
    """Reject omissions, roster edits, seed changes, and unsupported versions."""
    expected = build_season_schedule(snapshot, schedule.get("seed"))
    if canonical_bytes(schedule) != canonical_bytes(expected):
        raise ValueError("Season schedule does not match its published league and seed.")
    return schedule


def league_player_pool(snapshot: dict) -> PlayerPool:
    """Adapt saved skills to the native evaluator without generating players."""
    validate_snapshot(snapshot)
    payload = {
        "schema_version": 1,
        "skill_schema_version": snapshot["skill_schema_version"],
        "skill_schema_hash": snapshot["skill_schema_hash"],
        "skill_descriptors": snapshot["skill_descriptors"],
        "pool_seed": snapshot["seed"],
        "players": [{"player_id": p["id"], "name": p["name"], "skills": p["skills"]}
                    for p in snapshot["players"]],
        "league_reference": {k: snapshot[k] for k in ("league_id", "version", "sha256")},
    }
    payload["pool_id"] = pool_id_for_payload(payload)
    return PlayerPool.from_payload(payload, registry=registry_for_schema(
        snapshot["skill_schema_version"], snapshot["skill_schema_hash"],
    ))


def native_schedule(schedule: dict, pool: PlayerPool):
    """Explicit adapter to native fixed-pool slots, keeping matchup groups separate."""
    from dataclasses import replace
    from basketworld_jax.eval.lineup_schedule import (
        LineupSchedule, ScheduledGame, schedule_balance_diagnostics, schedule_id_for_payload,
        validate_lineup_schedule,
    )
    games = tuple(ScheduledGame(
        game_id=g["game_id"], pair_id=g["game_id"], starting_team=g["starting_team"],
        team_a_player_ids=tuple(g["team_a_player_ids"]), team_b_player_ids=tuple(g["team_b_player_ids"]),
        reset_rng_root=g["rng_roots"]["reset"], environment_rng_root=g["rng_roots"]["environment"],
        policy_rng_root=g["rng_roots"]["policy"], extra_fields={"season_matchup_id": g["matchup_id"]},
    ) for g in schedule["games"])
    adapted = LineupSchedule(schema_version=3, schedule_id="", pool_id=pool.pool_id,
        pool_skill_schema_hash=pool.skill_schema_hash, pool_player_ids=tuple(p.player_id for p in pool.players),
        schedule_seed=schedule["seed"], team_size=schedule["team_size"],
        optimizer_version="season-double-round-robin-v1", candidate_count=1, games=games, diagnostics={})
    adapted = replace(adapted, diagnostics=schedule_balance_diagnostics(adapted))
    adapted = replace(adapted, schedule_id=schedule_id_for_payload(adapted.to_payload()))
    validate_lineup_schedule(adapted, pool=pool)
    return adapted
