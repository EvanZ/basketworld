"""Immutable season inputs shared by the CLI and trainer worker."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from basketworld_jax.checkpoints.checkpoint import _to_jsonable
from basketworld_jax.eval.season_checkpoint import preflight_season_checkpoint
from basketworld_jax.eval.season_results import publish_json_once
from basketworld_jax.eval.season_schedule import build_season_schedule, seed_for, validate_season_schedule
from basketworld_jax.eval.season_skill_ratings import default_settings as skill_rating_settings
from basketworld_jax.leagues import required_name


def prepare_season(*, name: str, snapshot: dict, checkpoint_path: str | Path,
                   source_run_id: str, seed: int, code_provenance: dict,
                   action_mode: str = "sampled") -> tuple[dict, dict]:
    name = required_name(name, "Season name")
    if action_mode not in ("sampled", "argmax"):
        raise ValueError("Season action mode must be sampled or argmax.")
    schedule = build_season_schedule(snapshot, seed)
    contract = preflight_season_checkpoint(checkpoint_path, snapshot, source_run_id=source_run_id)
    manifest = {
        "schema_version": 1, "season_id": str(uuid4()), "name": name,
        "league_reference": schedule["league_reference"], "schedule_id": schedule["schedule_id"],
        "seed": seed, "action_mode": action_mode, "code_provenance": code_provenance,
        "estimator": {"version": "opponent_adjusted_net_rating_v1", "bootstrap_samples": 2000,
                      "confidence_level": 0.95, "minimum_valid_fraction": 0.9,
                      "bootstrap_seed": seed_for(seed, schedule["schedule_id"], "bootstrap")},
        "skill_estimator": skill_rating_settings(schedule),
        **contract,
    }
    return _to_jsonable(manifest), schedule


def write_season_inputs(directory: str | Path, manifest: dict, schedule: dict, snapshot: dict) -> None:
    validate_season_schedule(schedule, snapshot)
    if manifest["execution"]["version"] != 1 or manifest["estimator"]["version"] != "opponent_adjusted_net_rating_v1":
        raise ValueError("Unsupported season execution or estimator version.")
    if (manifest["schedule_id"] != schedule["schedule_id"]
            or manifest["league_reference"] != schedule["league_reference"]
            or manifest["seed"] != schedule["seed"]):
        raise ValueError("Season manifest does not match its immutable inputs.")
    directory = Path(directory)
    # Manifest is the completion marker: readers must not use a partially
    # published bundle whose league or schedule has not reached disk yet.
    publish_json_once(directory / "league.json", snapshot)
    publish_json_once(directory / "schedule.json", schedule)
    publish_json_once(directory / "manifest.json", manifest)


def read_season_inputs(directory: str | Path) -> tuple[dict, dict, dict]:
    directory = Path(directory)
    manifest, schedule, snapshot = (
        json.loads((directory / filename).read_bytes())
        for filename in ("manifest.json", "schedule.json", "league.json")
    )
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported season manifest schema.")
    validate_season_schedule(schedule, snapshot)
    if manifest["execution"]["version"] != 1 or manifest["estimator"]["version"] != "opponent_adjusted_net_rating_v1":
        raise ValueError("Unsupported season execution or estimator version.")
    if (manifest["schedule_id"] != schedule["schedule_id"]
            or manifest["league_reference"] != schedule["league_reference"]
            or manifest["seed"] != schedule["seed"]):
        raise ValueError("Season manifest does not match its immutable inputs.")
    # Reading past records does not require a checkpoint that still exists.
    # Launch/resume separately call verify_checkpoint before restoring weights.
    return manifest, schedule, snapshot
