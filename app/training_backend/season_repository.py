"""Trainer-owned season records. Workers publish files, never write this DB."""
from __future__ import annotations

import json

from basketworld_jax.eval.season_results import validate_game_result
from basketworld_jax.leagues import canonical_bytes

from .database import utc_now


def initialize_season_tables(connection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS seasons (
            id VARCHAR PRIMARY KEY,
            name VARCHAR NOT NULL,
            league_id VARCHAR NOT NULL,
            league_version INTEGER NOT NULL,
            status VARCHAR NOT NULL,
            phase VARCHAR,
            manifest_json VARCHAR NOT NULL,
            schedule_json VARCHAR NOT NULL,
            total_games INTEGER NOT NULL,
            completed_games INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            pid BIGINT,
            process_start_token VARCHAR,
            error_message VARCHAR
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS season_games (
            season_id VARCHAR NOT NULL,
            game_id VARCHAR NOT NULL,
            matchup_id VARCHAR NOT NULL,
            result_json VARCHAR NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            PRIMARY KEY (season_id, game_id)
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS season_player_stats (
            season_id VARCHAR NOT NULL,
            game_id VARCHAR NOT NULL,
            player_id VARCHAR NOT NULL,
            team_id VARCHAR NOT NULL,
            stats_json VARCHAR NOT NULL,
            PRIMARY KEY (season_id, game_id, player_id)
        )
    """)


class SeasonRepository:
    def __init__(self, repository):
        self.repository = repository

    def insert_ready(self, manifest: dict, schedule: dict) -> None:
        """Called after immutable artifacts have been published and validated."""
        if manifest["schedule_id"] != schedule["schedule_id"]:
            raise ValueError("Season manifest and schedule identities differ.")
        if manifest["league_reference"] != schedule["league_reference"]:
            raise ValueError("Season manifest and schedule league versions differ.")
        now = utc_now()
        with self.repository._lock, self.repository._connection() as connection:
            connection.execute("""
                INSERT INTO seasons (id, name, league_id, league_version, status,
                    manifest_json, schedule_json, total_games, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'ready', ?, ?, ?, ?, ?)
            """, [manifest["season_id"], manifest["name"], manifest["league_reference"]["league_id"],
                  manifest["league_reference"]["version"], canonical_bytes(manifest).decode(),
                  canonical_bytes(schedule).decode(), len(schedule["games"]), now, now])

    def get(self, season_id: str) -> dict:
        with self.repository._lock, self.repository._connection() as connection:
            cursor = connection.execute("SELECT * FROM seasons WHERE id=?", [season_id])
            row = cursor.fetchone()
            if row is None:
                raise KeyError(f"Season not found: {season_id}")
            result = self.repository._row_dict(cursor, row)
        result["manifest"] = json.loads(result.pop("manifest_json"))
        result["schedule"] = json.loads(result.pop("schedule_json"))
        return result

    def ingest(self, season_id: str, results: list[dict]) -> int:
        """Exactly-once game/player insertion and progress in one transaction.

        No running totals are incremented on retry. A conflicting game aborts
        the entire batch, leaving both progress and player records untouched.
        """
        with self.repository._lock, self.repository._connection() as connection:
            row = connection.execute(
                "SELECT manifest_json, schedule_json FROM seasons WHERE id=?", [season_id],
            ).fetchone()
            if row is None:
                raise KeyError(f"Season not found: {season_id}")
            manifest, schedule = (json.loads(value) for value in row)
            games = {g["game_id"]: g for g in schedule["games"]}
            inserted = 0
            connection.execute("BEGIN TRANSACTION")
            try:
                for result in results:
                    game = games.get(result.get("game_id"))
                    if game is None:
                        raise ValueError("Game is not in this season schedule.")
                    validate_game_result(result, game, schedule_id=schedule["schedule_id"],
                                         checkpoint_sha256=manifest["checkpoint"]["sha256"])
                    encoded = canonical_bytes(result).decode()
                    previous = connection.execute(
                        "SELECT result_json FROM season_games WHERE season_id=? AND game_id=?",
                        [season_id, game["game_id"]],
                    ).fetchone()
                    if previous is not None:
                        if previous[0] != encoded:
                            raise ValueError("Conflicting completed game; existing result was preserved.")
                        continue
                    connection.execute("INSERT INTO season_games VALUES (?, ?, ?, ?, ?)",
                                       [season_id, game["game_id"], game["matchup_id"], encoded, utc_now()])
                    for team in result["teams"]:
                        for player in team["players"]:
                            connection.execute("INSERT INTO season_player_stats VALUES (?, ?, ?, ?, ?)",
                                               [season_id, game["game_id"], player["player_id"], team["team_id"],
                                                canonical_bytes(player["stats"]).decode()])
                    inserted += 1
                connection.execute("""
                    UPDATE seasons SET completed_games=(
                        SELECT count(*) FROM season_games WHERE season_id=?
                    ), updated_at=? WHERE id=?
                """, [season_id, utc_now(), season_id])
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            return inserted

    def games(self, season_id: str) -> list[dict]:
        with self.repository._lock, self.repository._connection() as connection:
            rows = connection.execute(
                "SELECT result_json FROM season_games WHERE season_id=? ORDER BY game_id", [season_id],
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def list(self, league_id=None, *, active_only=False):
        clauses, params = [], []
        if league_id is not None:
            clauses.append('league_id=?')
            params.append(str(league_id))
        if active_only:
            clauses.append("status IN ('starting', 'running', 'stopping')")
        where = ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        with self.repository._lock, self.repository._connection() as connection:
            cursor = connection.execute('SELECT * FROM seasons' + where + ' ORDER BY created_at DESC', params)
            rows = [self.repository._row_dict(cursor, row) for row in cursor.fetchall()]
        for row in rows:
            row['manifest'] = json.loads(row.pop('manifest_json'))
            row.pop('schedule_json')
        return rows

    def update(self, season_id, **changes):
        allowed = {'status', 'phase', 'pid', 'process_start_token', 'error_message'}
        if set(changes) - allowed:
            raise ValueError('Unsupported season update.')
        changes['updated_at'] = utc_now()
        with self.repository._lock, self.repository._connection() as connection:
            connection.execute('UPDATE seasons SET ' + ', '.join(f'{key}=?' for key in changes) + ' WHERE id=?',
                               [*changes.values(), season_id])
        return self.get(season_id)
