"""Read-only checkpoint preflight and identity checks for local seasons."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from basketworld_jax.checkpoints.checkpoint import _to_jsonable, load_checkpoint_metadata
from basketworld_jax.leagues import canonical_bytes, validate_snapshot


def checkpoint_digest(path: str | Path) -> str:
    """Hash file names and contents; never copy, modify, or retain a checkpoint."""
    path = Path(path)
    if not path.is_dir() or not (path / "metadata.json").is_file() or not (path / "state").is_dir():
        raise ValueError(f"Season checkpoint is missing or incomplete: {path}")
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not any(p.is_relative_to(path / "state") for p in files):
        raise ValueError(f"Season checkpoint state is empty: {path}")
    digest = hashlib.sha256()
    for file in files:
        digest.update(canonical_bytes(file.relative_to(path).as_posix()))
        file_digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                file_digest.update(chunk)
        digest.update(file_digest.digest())
    return digest.hexdigest()


def pin_checkpoint(path: str | Path, *, source_run_id: str) -> tuple[dict, dict]:
    """Resolve moving aliases to their saved numbered sibling, without restore."""
    if not isinstance(source_run_id, str) or not source_run_id.strip():
        raise ValueError("A source run identity is required for the checkpoint link.")
    path = Path(path).expanduser().absolute()
    if not path.is_dir():
        raise ValueError(f"A local JAX checkpoint directory is required: {path}")
    metadata = load_checkpoint_metadata(path)
    update = int(metadata["update_index"])
    if path.name in {"latest", "phase_a_latest"}:
        prefix = "phase_a_" if path.name == "phase_a_latest" else ""
        path = path.parent / f"{prefix}update_{update:07d}"
        if not path.is_dir():
            raise ValueError("The latest checkpoint has no numbered snapshot; select a saved update.")
        metadata = load_checkpoint_metadata(path)
        if int(metadata["update_index"]) != update:
            raise ValueError("Numbered checkpoint does not match the selected update.")
    path = path.resolve()
    match = re.fullmatch(r"(?:phase_a_)?update_(\d+)", path.name)
    if match and int(match.group(1)) != update:
        raise ValueError("Checkpoint directory and metadata disagree about the update.")
    digest = checkpoint_digest(path)
    if canonical_bytes(_to_jsonable(load_checkpoint_metadata(path))) != canonical_bytes(_to_jsonable(metadata)):
        raise ValueError("Checkpoint changed during preflight; select a stable saved update.")
    return {"source_run_id": source_run_id, "path": str(path),
            "update_index": update, "sha256": digest}, metadata


def verify_checkpoint(reference: dict) -> None:
    if checkpoint_digest(reference["path"]) != reference["sha256"]:
        raise ValueError("Season checkpoint contents have changed; resume requires the original checkpoint.")
    metadata = load_checkpoint_metadata(reference["path"])
    if int(metadata["update_index"]) != reference["update_index"]:
        raise ValueError("Season checkpoint update does not match its saved reference.")


def preflight_season_checkpoint(path: str | Path, snapshot: dict, *, source_run_id: str) -> dict:
    # Share the native evaluator's environment and observation contract checks.
    # This reads metadata only: no JAX device initialization or tensor restore.
    from basketworld_jax.eval.native import (
        _native_eval_horizon,
        _resolve_native_environment_config,
        _validate_native_checkpoint_episode_semantics,
        _selector_eval_settings,
    )
    from basketworld_jax.models import ActorCriticSpec

    reference, metadata = pin_checkpoint(path, source_run_id=source_run_id)
    environment = _resolve_native_environment_config(
        required_params={}, optional_params={}, unified_payload=metadata,
    )
    if not environment.enable_multi_possession:
        raise ValueError("Seasons require a multi-possession full-game checkpoint.")
    validate_snapshot(snapshot, environment=environment.as_metadata())
    _validate_native_checkpoint_episode_semantics(
        metadata, expected_mode=environment.episode_end_mode, context="Season checkpoint",
    )
    policy = ActorCriticSpec(**metadata["policy_spec"])
    if not policy.multi_possession_features:
        raise ValueError("Season checkpoint policy lacks multi-possession observations.")
    if policy.training_player_count != environment.players:
        raise ValueError("Season checkpoint policy and environment team sizes disagree.")
    runtime_schema = int(environment.multi_possession_schema_version)
    compatible = {2, 3, 4} if runtime_schema == 4 else {runtime_schema}
    if policy.observation_schema_version not in compatible:
        raise ValueError("Season checkpoint observation schema does not match its saved rules.")
    recorded_schema = metadata.get("observation_metadata", {}).get("schema_version")
    if recorded_schema is not None and int(recorded_schema) != policy.observation_schema_version:
        raise ValueError("Checkpoint policy and observation metadata schemas disagree.")
    selector = _selector_eval_settings(payload=metadata, spec=policy, training_params=None,
                                       intent_selection_mode='learned_sample')
    # Match native full-game evaluation: the historical fixed-offense selector
    # cannot run while the same policy changes offensive/defensive roles.
    selector.update(runtime_enabled=False, runtime_disabled_reason=(
        'multi_possession_dynamic_roles' if selector['enabled'] else selector['disabled_reason']))
    return {
        "checkpoint": reference,
        "environment": environment.as_metadata(),
        "policy_spec": metadata["policy_spec"],
        "observation_metadata": metadata.get("observation_metadata", {}),
        "trainer_config": metadata["trainer_config"],
        "selector_settings": selector,
        "checkpoint_provenance": metadata.get("source_provenance", {}),
        "execution": {"version": 1, "evaluation_batch_size": 16,
                      "evaluation_chunk_steps": 64,
                      "max_game_steps": _native_eval_horizon(environment, None, metadata)},
    }
