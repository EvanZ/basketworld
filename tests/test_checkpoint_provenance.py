from __future__ import annotations

import pytest

from basketworld_jax.checkpoints import build_checkpoint_payload
from basketworld_jax.provenance import (
    compare_source_provenance,
    resume_config_snapshot,
)


def test_checkpoint_payload_keeps_compact_source_and_resolved_config_metadata():
    provenance = {
        "schema_version": 1,
        "available": True,
        "commit_sha": "abc123",
        "worktree_dirty": True,
        "tracked_diff_sha256": "digest",
    }
    payload = build_checkpoint_payload(
        update_index=1,
        trainer_config={},
        policy_spec={},
        frozen_config={},
        params={},
        opt_state={},
        current_state={},
        eval_initial_state={},
        base_key=None,
        eval_trajectories=[],
        last_metrics=None,
        source_provenance=provenance,
        resolved_training_config={"policy_model": "attention"},
    )

    assert payload["source_provenance"] == provenance
    assert payload["resolved_training_config"] == {"policy_model": "attention"}


def test_provenance_comparison_requires_confirmation_for_changed_dirty_diff():
    checkpoint = {
        "available": True,
        "commit_sha": "abc123",
        "worktree_dirty": True,
        "tracked_diff_sha256": "before",
    }
    current = {**checkpoint, "tracked_diff_sha256": "after"}

    comparison = compare_source_provenance(checkpoint, current)

    assert comparison["status"] == "mismatch"
    assert comparison["requires_confirmation"] is True
    assert comparison["differences"] == ["tracked worktree diff differs"]


def test_resume_config_snapshot_excludes_target_and_runtime_paths():
    snapshot = resume_config_snapshot(
        {
            "policy_model": "attention",
            "num_updates": 31_000,
            "resume_checkpoint": "/tmp/checkpoint",
            "training_status_file": "/tmp/status.json",
        }
    )

    assert snapshot == {"policy_model": "attention"}


def test_checkpoint_metadata_preserves_matchmaking_state_without_tensor_restore(tmp_path, monkeypatch):
    import json
    import numpy as np
    from basketworld_jax.checkpoints import checkpoint

    payload = build_checkpoint_payload(
        update_index=42, trainer_config={}, policy_spec={}, frozen_config={},
        params={}, opt_state={}, current_state={}, eval_initial_state={}, base_key=None,
        eval_trajectories=[], last_metrics=None,
        opponent_pool_state={
            "enabled": True,
            "pfsp_state": {"games": [3, 5]},
            "roster_pfsp_state": {"evidence": np.asarray([[1.5, 2.0]], dtype=np.float32)},
        },
    )
    (tmp_path / "metadata.json").write_text(json.dumps(checkpoint._metadata_from_payload(payload)))
    monkeypatch.setattr(checkpoint, "_load_orbax_state", lambda *_: pytest.fail("Metadata read restored tensors"))
    loaded = checkpoint.load_checkpoint_metadata(tmp_path)
    assert loaded["opponent_pool_state"]["pfsp_state"] == {"games": [3, 5]}
    evidence = loaded["opponent_pool_state"]["roster_pfsp_state"]["evidence"]
    np.testing.assert_array_equal(evidence, np.asarray([[1.5, 2.0]], dtype=np.float32))
    assert evidence.dtype == np.float32


@pytest.mark.parametrize("has_roster_state", [True, False])
def test_resume_preflight_reads_saved_roster_pfsp_state(tmp_path, monkeypatch, has_roster_state):
    import json
    from types import SimpleNamespace
    from basketworld_jax.checkpoints import checkpoint
    from basketworld_jax.leagues import generate_league, snapshot_digest
    from basketworld_jax.train.roster_pfsp import RosterPFSP, DEFAULTS
    from app.training_backend.config import Settings
    from app.training_backend.database import TrainingRepository
    from app.training_backend.jobs import JobManager

    snapshot = generate_league(name="Resume test", team_count=2, team_size=3, seed=89)
    snapshot["version"] = 1
    snapshot["sha256"] = snapshot_digest(snapshot)
    league_path = tmp_path / "league.json"
    league_path.write_text(json.dumps(snapshot))
    reference = {key: snapshot[key] for key in ("league_id", "version", "sha256")}
    expected = {**DEFAULTS, "roster_source": "league", "roster_matchmaking": "pfsp",
                "league_snapshot_path": str(league_path), "league_team_probability": .75}
    pool = {"roster_pfsp_state": RosterPFSP(snapshot, expected).payload()} if has_roster_state else {}
    payload = build_checkpoint_payload(
        update_index=42, trainer_config={**expected, "league_reference": reference},
        policy_spec={"model_type": "attention", "flat_obs_dim": 32, "training_player_count": 3,
                     "action_dim_per_player": 14, "total_action_dim": 42, "observation_schema_version": 7},
        frozen_config={}, params={}, opt_state={}, current_state={}, eval_initial_state={},
        base_key=None, eval_trajectories=[], last_metrics=None, opponent_pool_state=pool,
    )
    directory = tmp_path / "checkpoint"
    (directory / "state").mkdir(parents=True)
    metadata_path = directory / "metadata.json"
    metadata_path.write_text(json.dumps(checkpoint._metadata_from_payload(payload)))
    before = metadata_path.read_bytes()
    settings = Settings(repo_root=tmp_path, data_dir=tmp_path / "data", database_path=tmp_path / "db",
                        cors_origins=(), poll_interval_seconds=1.)
    manager = JobManager(settings, TrainingRepository(settings.database_path))
    monkeypatch.setattr(manager, "_resolved_config_from_preview", lambda _: expected)
    if has_roster_state:
        metadata, _ = manager._preflight_resume(checkpoint=str(directory), preview=SimpleNamespace())
        assert metadata["opponent_pool_state"]["roster_pfsp_state"] == pool["roster_pfsp_state"]
    else:
        with pytest.raises(RuntimeError, match="lacks roster PFSP state"):
            manager._preflight_resume(checkpoint=str(directory), preview=SimpleNamespace())
    assert metadata_path.read_bytes() == before
