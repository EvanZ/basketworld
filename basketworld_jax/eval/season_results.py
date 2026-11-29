"""Validated, immutable per-game files published by season workers.

Workers never open DuckDB. The trainer can ingest these files transactionally
and replay ingestion after a crash. Incomplete games are never published.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

from basketworld_jax.leagues import canonical_bytes
from basketworld_jax.box_score import BOX_SCORE_FIELDS, empty_box_score


SEASON_RESULT_VERSION = 1


def _count(value, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer.")
    return value


def validate_box_score(stats: dict) -> None:
    if not isinstance(stats, dict) or set(stats) != set(BOX_SCORE_FIELDS):
        raise ValueError("Player box score must contain exactly the supported statistics.")
    for key, value in stats.items():
        _count(value, key)
    if any(stats[m] > stats[a] for m, a in (
        ("fgm", "fga"), ("two_pm", "two_pa"), ("three_pm", "three_pa"), ("dunk_m", "dunk_a"),
    )):
        raise ValueError("Shot makes cannot exceed attempts.")
    if (stats["fgm"] != stats["two_pm"] + stats["three_pm"]
            or stats["fga"] != stats["two_pa"] + stats["three_pa"]
            or stats["pts"] != 2 * stats["two_pm"] + 3 * stats["three_pm"]
            or stats["reb"] != stats["orb"] + stats["drb"]
            or stats["dunk_m"] > stats["two_pm"] or stats["dunk_a"] > stats["two_pa"]):
        raise ValueError("Player box score totals are inconsistent.")


def validate_game_result(result: dict, game: dict, *, schedule_id: str, checkpoint_sha256: str) -> dict:
    if (result.get("schema_version") != SEASON_RESULT_VERSION
            or result.get("schedule_id") != schedule_id
            or result.get("game_id") != game["game_id"]
            or result.get("checkpoint_sha256") != checkpoint_sha256):
        raise ValueError("Game result does not match this season's schedule and checkpoint.")
    if result.get("completed") is not True or result.get("truncated") is not False:
        raise ValueError("Only completed, non-truncated games can enter season records.")
    if _count(result.get("steps"), "Game steps") == 0:
        raise ValueError("A completed game must contain steps.")
    teams = result.get("teams")
    if not isinstance(teams, list) or len(teams) != 2:
        raise ValueError("A game must contain exactly two team box scores.")
    for side, team in zip(("team_a", "team_b"), teams, strict=True):
        if team.get("team_id") != game[f"{side}_id"]:
            raise ValueError("Game team identities do not match their scheduled slots.")
        for field in ("points", "possessions", "unattributed_points", "unattributed_turnovers"):
            _count(team.get(field), field)
        players = team.get("players")
        if not isinstance(players, list) or [p.get("player_id") for p in players] != game[f"{side}_player_ids"]:
            raise ValueError("Game player identities/order do not match the published roster.")
        for player in players:
            validate_box_score(player.get("stats"))
        if team["points"] != team["unattributed_points"] + sum(p["stats"]["pts"] for p in players):
            raise ValueError("Team score must equal player points plus unattributed points.")
    return result


def team_totals(team: dict) -> dict:
    totals = {key: sum(p["stats"][key] for p in team["players"]) for key in BOX_SCORE_FIELDS}
    totals["pts"] = team["points"]
    totals["tov"] += team["unattributed_turnovers"]
    return totals


def publish_json_once(path: Path, payload: dict) -> bool:
    """Durably publish one complete JSON file, rejecting conflicting retries."""
    encoded = canonical_bytes(payload)
    missing = []
    directory = path.parent
    while not directory.exists():
        missing.append(directory)
        directory = directory.parent
    for directory in reversed(missing):
        directory.mkdir(exist_ok=True)
        parent_fd = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Atomic no-replace publication: unlike replace(), a duplicate
            # worker cannot silently overwrite an already completed game.
            os.link(temporary, path)
            created = True
        except FileExistsError:
            if path.read_bytes() != encoded:
                raise ValueError(f"Conflicting immutable season artifact: {path.name}")
            created = False
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return created
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class SeasonResultStore:
    def __init__(self, directory: str | Path, schedule: dict, checkpoint_sha256: str):
        self.directory = Path(directory)
        # Own a copy so caller mutation cannot change validation mid-season.
        self.schedule = json.loads(canonical_bytes(schedule))
        self.games = {game["game_id"]: game for game in self.schedule["games"]}
        self.checkpoint_sha256 = checkpoint_sha256

    def path_for(self, game_id: str) -> Path:
        if game_id not in self.games:
            raise ValueError("Game is not in this season schedule.")
        name = hashlib.sha256(game_id.encode()).hexdigest()
        return self.directory / f"{name}.json"

    def validate(self, result: dict) -> dict:
        game = self.games.get(result.get("game_id"))
        if game is None:
            raise ValueError("Game is not in this season schedule.")
        return validate_game_result(result, game, schedule_id=self.schedule["schedule_id"],
                                    checkpoint_sha256=self.checkpoint_sha256)

    def publish(self, result: dict) -> bool:
        self.validate(result)
        return publish_json_once(self.path_for(result["game_id"]), result)

    def completed(self) -> dict[str, dict]:
        results = {}
        for path in sorted(self.directory.glob("*.json")):
            result = self.validate(json.loads(path.read_bytes()))
            if path != self.path_for(result["game_id"]):
                raise ValueError(f"Game result has an unexpected filename: {path.name}")
            results[result["game_id"]] = result
        return results

    def remaining_games(self) -> list[dict]:
        completed = self.completed()
        return [game for game in self.schedule["games"] if game["game_id"] not in completed]
