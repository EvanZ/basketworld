from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.training_backend.config import Settings
from app.training_backend.leagues import LeagueLibrary
from basketworld_jax.leagues import LEAGUE_TRAINING_AVAILABLE, UNAVAILABLE_MESSAGE
from app.training_backend.database import TrainingRepository, utc_now
from app.training_backend.models import RunStatus, TrainingRunConfig
from app.training_backend.presets import build_halfcourt_multi_possession_preview, _historical_updates
from app.training_backend.application_training import resolve_run_training_config, load_application_config_schema
from basketworld_jax.checkpoints import CHECKPOINT_VERSION, load_checkpoint_metadata
from basketworld_jax.provenance import (
    capture_source_provenance,
    compare_source_provenance,
    resume_config_snapshot,
)


ACTIVE_STATUSES = {
    RunStatus.STARTING.value,
    RunStatus.RUNNING.value,
    RunStatus.PAUSING.value,
    RunStatus.STOPPING.value,
}


class ProvenanceConfirmationRequired(RuntimeError):
    """Raised when a restore source mismatch has not been approved explicitly."""

    def __init__(self, comparison: dict[str, Any]):
        super().__init__(str(comparison["message"]))
        self.comparison = comparison


def _process_start_token(pid: int) -> str | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        fields = raw[raw.rfind(")") + 2 :].split()
        return fields[19]
    except (OSError, IndexError):
        return None


def _process_matches(pid: int | None, token: str | None) -> bool:
    if not pid or not token:
        return False
    return _process_start_token(pid) == token


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def _read_json(path: str | Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


class JobManager:
    def __init__(self, settings: Settings, repository: TrainingRepository):
        self.settings = settings
        self.repository = repository
        self._processes: dict[str, subprocess.Popen[bytes]] = {}
        self._lock = repository._lock
        self._season_jobs = None
        self._exploiter_jobs = None

    @property
    def exploiters(self):
        with self._lock:
            if self._exploiter_jobs is None:
                from .exploiter_jobs import ExploiterJobs
                self._exploiter_jobs = ExploiterJobs(self)
            return self._exploiter_jobs

    @property
    def seasons(self):
        with self._lock:
            if self._season_jobs is None:
                from .season_jobs import SeasonJobs
                self._season_jobs = SeasonJobs(self)
            return self._season_jobs

    def _event(
        self,
        run_id: str,
        event_type: str,
        *,
        status: str | None = None,
        message: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.repository.append_event(
            {
                "id": str(uuid4()),
                "run_id": run_id,
                "event_type": event_type,
                "status": status,
                "message": message,
                "payload": payload or {},
                "created_at": utc_now(),
            }
        )

    def preview(self, config: TrainingRunConfig, *, run_id: str | None = None, league_source_run_id: str | None = None):
        preview = build_halfcourt_multi_possession_preview(
            config=config,
            run_id=run_id or str(uuid4()),
            repo_root=self.settings.repo_root,
            data_dir=self.settings.data_dir,
        )

        if config.league_reference:
            library = LeagueLibrary(self.repository, self.settings.data_dir)
            environment = resolve_run_training_config(tuple(preview.argv))
            if league_source_run_id:
                library.restore_for_run(config.league_reference, league_source_run_id, environment=environment)
            else:
                library.load(config.league_reference, environment=environment)
        return preview

    def create_and_launch(
        self,
        *,
        config: TrainingRunConfig,
        idempotency_key: str,
        restart_of: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            existing = self.repository.get_run_by_idempotency_key(idempotency_key)
            if existing is not None:
                return existing
            # A resume marker belongs to the source run, not a new run copied
            # from its configuration. Preserve the actual entropy schedule.
            config = config.model_copy(update={'resume_entropy_coefficient': None})
            if config.league_reference and not LEAGUE_TRAINING_AVAILABLE:
                raise RuntimeError(UNAVAILABLE_MESSAGE)
            self._require_available_worker_slot('')
            run_id = str(uuid4())
            source_id = restart_of['run_id'] if restart_of else None
            preview = self.preview(config, run_id=run_id, league_source_run_id=source_id)
            # Freeze new defaults in saved configs so future copies/resumes do
            # not depend on a later application recipe.
            resolved = resolve_run_training_config(tuple(preview.argv))
            config = config.model_copy(
                update={
                    "overrides": {
                        **config.overrides,
                        "opponent_snapshot_every_updates": resolved[
                            "opponent_snapshot_every_updates"
                        ],
                        "opponent_pool_size": resolved["opponent_pool_size"],
                        "opponent_pfsp_exponent": resolved["opponent_pfsp_exponent"],
                    }
                }
            )
            if config.league_reference:
                if source_id:
                    source = self.settings.data_dir / 'runs' / source_id / 'league.json'
                    target = self.settings.data_dir / 'runs' / run_id / 'league.json'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read_bytes())
                else:
                    LeagueLibrary(self.repository, self.settings.data_dir).pin_for_run(
                        config.league_reference, run_id, environment=resolved)
            now = utc_now()
            created = self.repository.create_run(
                {
                    "id": run_id,
                    "idempotency_key": idempotency_key,
                    "name": config.name,
                    "preset": config.preset,
                    "status": RunStatus.QUEUED.value,
                    "config_json": config.model_dump_json(),
                    "command_json": json.dumps(preview.argv),
                    "environment_json": json.dumps(preview.environment, sort_keys=True),
                    "cwd": str(self.settings.repo_root),
                    "created_at": now,
                    "updated_at": now,
                    "target_updates": config.num_updates,
                    "control_file": preview.control_file,
                    "status_file": preview.status_file,
                    "log_file": preview.log_file,
                    "provenance_json": json.dumps(
                        {"schema_version": 1, "launches": [], **({"restart_of": restart_of} if restart_of else {})}, sort_keys=True
                    ),
                }
            )
            self._event(
                run_id,
                "created",
                status=RunStatus.QUEUED.value,
                payload={"display_command": preview.display_command},
            )
            try:
                return self._launch(created)
            except Exception as exc:
                failed = self.repository.update_run(
                    run_id,
                    status=RunStatus.FAILED.value,
                    finished_at=utc_now(),
                    error_message=str(exc),
                )
                self._event(
                    run_id,
                    "launch_failed",
                    status=RunStatus.FAILED.value,
                    message=str(exc),
                )
                return failed

    def restart(self, run_id: str, *, idempotency_key: str) -> dict[str, Any]:
        """Launch fresh training using saved settings, without restoring state."""
        with self._lock:
            key = f'restart:{run_id}:{idempotency_key}'
            existing = self.repository.get_run_by_idempotency_key(key)
            if existing is not None:
                return existing
            source = self._require_status(run_id, {'paused', 'stopped', 'failed', 'completed'})
            if _process_matches(source.get('pid'), source.get('process_start_token')):
                raise RuntimeError('Wait for the original training worker to exit before restarting.')
            if source.get('provenance', {}).get('exploiter_experiment'):
                raise RuntimeError('Restart from scratch is available for ordinary training runs, not exploiter branches.')
            config = TrainingRunConfig.model_validate(source['config'])
            # Preserve effective launch settings, including defaults that have
            # since changed. Internal restore/storage flags never become overrides.
            effective = resolve_run_training_config(tuple(source['command']))
            editable = {field['name'] for field in load_application_config_schema(str(self.settings.repo_root))
                        if field.get('editable') and not field.get('internal')}
            overrides = {name: value for name, value in effective.items()
                         if name in editable and value is not None and value != []}
            overrides.update(config.overrides)
            config = config.model_copy(update={
                'name': source['name'][:112] + ' restart',
                'overrides': overrides, 'resume_entropy_coefficient': None,
            })
            origin = {'run_id': run_id, 'name': source['name'],
                      'mlflow_run_id': source.get('mlflow_run_id'),
                      'update': source['current_update']}
            restarted = self.create_and_launch(config=config, idempotency_key=key, restart_of=origin)
            self._event(restarted['id'], 'restarted_from', payload=origin,
                        message='Restarted from scratch using the source run configuration.')
            return restarted

    def _launch(self, run: dict[str, Any]) -> dict[str, Any]:
        run_id = run["id"]
        log_path = Path(run["log_file"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        Path(run["control_file"]).unlink(missing_ok=True)
        environment = os.environ.copy()
        environment.update(run["environment"])
        launch_provenance = capture_source_provenance(self.settings.repo_root)
        provenance = dict(run.get("provenance", {}) or {})
        launches = list(provenance.get("launches", []) or [])
        launches.append(
            {
                "at": utc_now().isoformat(),
                "source_provenance": launch_provenance,
            }
        )
        provenance.update({"schema_version": 1, "launches": launches})
        run = self.repository.update_run(
            run_id, provenance_json=json.dumps(provenance, sort_keys=True)
        )
        self.repository.update_run(run_id, status=RunStatus.STARTING.value)
        with log_path.open("ab", buffering=0) as log_handle:
            process = subprocess.Popen(
                run["command"],
                cwd=run["cwd"],
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        token = _process_start_token(process.pid)
        if token is None:
            process.terminate()
            raise RuntimeError(
                "Training worker started but its process identity could not be verified."
            )
        with self._lock:
            self._processes[run_id] = process
        updated = self.repository.update_run(
            run_id,
            status=RunStatus.RUNNING.value,
            pid=process.pid,
            process_start_token=token,
            started_at=utc_now(),
            finished_at=None,
            exit_code=None,
            error_message=None,
        )
        self._event(
            run_id,
            "started",
            status=RunStatus.RUNNING.value,
            payload={"pid": process.pid, "source_provenance": launch_provenance},
        )
        return updated

    def request_checkpoint(self, run_id: str) -> dict[str, Any]:
        run = self._require_status(run_id, {RunStatus.RUNNING.value})
        request_id = str(uuid4())
        _atomic_json(
            Path(run["control_file"]),
            {
                "request_id": request_id,
                "action": "checkpoint",
                "requested_at": utc_now().isoformat(),
            },
        )
        self._event(run_id, "checkpoint_requested", payload={"request_id": request_id})
        return self.repository.get_run(run_id)

    def request_pause(self, run_id: str) -> dict[str, Any]:
        run = self._require_status(run_id, {RunStatus.RUNNING.value})
        if run.get('provenance', {}).get('exploiter_experiment'):
            raise RuntimeError('Pausing an exploiter experiment is not supported; stop it if necessary.')
        request_id = str(uuid4())
        _atomic_json(
            Path(run["control_file"]),
            {
                "request_id": request_id,
                "action": "pause",
                "requested_at": utc_now().isoformat(),
            },
        )
        updated = self.repository.update_run(run_id, status=RunStatus.PAUSING.value)
        self._event(
            run_id,
            "pause_requested",
            status=RunStatus.PAUSING.value,
            payload={"request_id": request_id},
        )
        return updated

    def request_stop(self, run_id: str, *, force: bool = False) -> dict[str, Any]:
        run = self._require_status(run_id, ACTIVE_STATUSES)
        if not _process_matches(run.get("pid"), run.get("process_start_token")):
            raise RuntimeError(
                "Training worker identity no longer matches the stored process."
            )
        os.killpg(int(run["pid"]), signal.SIGKILL if force else signal.SIGTERM)
        updated = self.repository.update_run(run_id, status=RunStatus.STOPPING.value)
        self._event(
            run_id,
            "force_stop_requested" if force else "stop_requested",
            status=RunStatus.STOPPING.value,
        )
        return updated

    def resume(
        self, run_id: str, *, confirm_provenance_mismatch: bool = False,
        additional_historical_eval_updates: list[int] | None = None,
        entropy_coefficient: float | None = None,
    ) -> dict[str, Any]:
        run = self._require_status(
            run_id,
            {
                RunStatus.PAUSED.value,
                RunStatus.STOPPED.value,
                RunStatus.FAILED.value,
            },
        )
        if run.get('provenance', {}).get('exploiter_experiment'):
            raise RuntimeError('Exploiter experiment recovery is not available through ordinary run resume.')
        config = TrainingRunConfig.model_validate(run["config"])
        self._require_available_worker_slot(run_id)
        if entropy_coefficient is not None:
            import math
            if isinstance(entropy_coefficient, bool) or not isinstance(entropy_coefficient, (int, float)) or not math.isfinite(entropy_coefficient) or entropy_coefficient < 0:
                raise RuntimeError("Entropy coefficient must be finite and nonnegative.")
            coefficient = float(entropy_coefficient)
            overrides = {**config.overrides, 'ent_coef_start': coefficient, 'ent_coef_end': coefficient,
                         'ent_schedule': 'linear', 'entropy_decay_updates': 1}
            config = config.model_copy(update={'overrides': overrides, 'resume_entropy_coefficient': coefficient})
        added = list(additional_historical_eval_updates or [])
        schedule_event = {'entropy_coefficient': float(entropy_coefficient)} if entropy_coefficient is not None else {}
        if added:
            if any(isinstance(update, bool) or not isinstance(update, int) for update in added):
                raise RuntimeError("Added Elo checkpoints must be whole-number updates.")
            if len(set(added)) != len(added):
                raise RuntimeError("Each added Elo checkpoint must appear only once.")
            if any(update <= int(run["current_update"]) or update < 1 for update in added):
                raise RuntimeError(
                    f"Added Elo checkpoints must be after the current update U{int(run['current_update']):,}."
                )
            if any(update > int(run["target_updates"]) for update in added):
                raise RuntimeError(
                    f"Added Elo checkpoints must be no later than the target U{int(run['target_updates']):,}."
                )
            existing = (
                list(config.historical_eval_updates)
                if config.historical_eval_updates is not None
                else _historical_updates(config)
            )
            if set(added).intersection(existing):
                raise RuntimeError("An added Elo checkpoint is already in the saved schedule.")
            resulting = sorted(set(existing).union(added))
            config = config.model_copy(update={"historical_eval_updates": resulting})
            schedule_event.update({
                "previous_historical_eval_updates": existing,
                "added_historical_eval_updates": sorted(added),
                "resulting_historical_eval_updates": resulting,
            })
        return self._resume_from_checkpoint(
            run,
            config,
            event_type=(
                "resume_requested"
                if run["status"] == RunStatus.PAUSED.value
                else f"{run['status']}_recovery_requested"
            ),
            event_payload=schedule_event,
            confirm_provenance_mismatch=confirm_provenance_mismatch,
        )

    def continue_completed(
        self,
        run_id: str,
        *,
        additional_updates: int,
        additional_historical_eval_updates: list[int] | None = None,
        confirm_provenance_mismatch: bool = False,
    ) -> dict[str, Any]:
        run = self._require_status(run_id, {RunStatus.COMPLETED.value})
        self._require_available_worker_slot(run_id)
        if additional_updates < 1:
            raise RuntimeError("Continuation requires at least one additional update.")

        previous_target = max(
            int(run["target_updates"]), int(run["current_update"])
        )
        target_updates = previous_target + int(additional_updates)
        if target_updates > 1_000_000:
            raise RuntimeError(
                "Continuation target exceeds the maximum of 1,000,000 updates."
            )

        existing_config = TrainingRunConfig.model_validate(run["config"])
        existing_historical_updates = list(
            existing_config.historical_eval_updates or []
        )
        added_historical_updates = list(additional_historical_eval_updates or [])
        if any(
            isinstance(update, bool) or not isinstance(update, int)
            for update in added_historical_updates
        ):
            raise RuntimeError("Added Elo checkpoints must be whole-number updates.")
        if any(update < 1 for update in added_historical_updates):
            raise RuntimeError("Added Elo checkpoints must be positive.")
        if len(set(added_historical_updates)) != len(added_historical_updates):
            raise RuntimeError("Each added Elo checkpoint must appear only once.")
        if any(update <= previous_target for update in added_historical_updates):
            raise RuntimeError(
                "Added Elo checkpoints must be after the completed update "
                f"U{previous_target:,}."
            )
        if any(update > target_updates for update in added_historical_updates):
            raise RuntimeError(
                "Added Elo checkpoints must be no later than the continuation "
                f"target U{target_updates:,}."
            )
        duplicated = set(existing_historical_updates).intersection(
            added_historical_updates
        )
        if duplicated:
            duplicate_list = ", ".join(
                f"U{update:,}" for update in sorted(duplicated)
            )
            raise RuntimeError(
                "Added Elo checkpoints are already in the saved schedule: "
                f"{duplicate_list}."
            )

        resulting_historical_updates = sorted(
            set(existing_historical_updates).union(added_historical_updates)
        )
        config_updates: dict[str, Any] = {"num_updates": target_updates}
        if added_historical_updates:
            config_updates["historical_eval_updates"] = resulting_historical_updates
        config = existing_config.model_copy(update=config_updates)
        return self._resume_from_checkpoint(
            run,
            config,
            event_type="continuation_requested",
            event_payload={
                "additional_updates": int(additional_updates),
                "previous_target_updates": previous_target,
                "target_updates": target_updates,
                "previous_historical_eval_updates": existing_historical_updates,
                "added_historical_eval_updates": added_historical_updates,
                "resulting_historical_eval_updates": list(
                    config.historical_eval_updates or []
                ),
            },
            target_updates=target_updates,
            confirm_provenance_mismatch=confirm_provenance_mismatch,
        )

    def _resume_from_checkpoint(
        self,
        run: dict[str, Any],
        config: TrainingRunConfig,
        *,
        event_type: str,
        event_payload: dict[str, Any] | None = None,
        target_updates: int | None = None,
        confirm_provenance_mismatch: bool = False,
    ) -> dict[str, Any]:
        run_id = run["id"]
        checkpoint = run.get("checkpoint_path") or str(
            Path(run["status_file"]).parent / "checkpoints" / "latest"
        )
        if not Path(checkpoint).exists():
            raise RuntimeError(f"Resume checkpoint does not exist: {checkpoint}")
        preview = build_halfcourt_multi_possession_preview(
            config=config,
            run_id=run_id,
            repo_root=self.settings.repo_root,
            data_dir=self.settings.data_dir,
            resume_checkpoint=checkpoint,
            mlflow_resume_run_id=run.get("mlflow_run_id"),
        )
        if config.league_reference:
            LeagueLibrary(self.repository, self.settings.data_dir).restore_for_run(
                config.league_reference, run_id,
                environment=resolve_run_training_config(tuple(preview.argv)))
            if not LEAGUE_TRAINING_AVAILABLE:
                raise RuntimeError(UNAVAILABLE_MESSAGE)
        checkpoint_metadata, provenance_comparison = self._preflight_resume(
            checkpoint=checkpoint,
            preview=preview,
            entropy_override=config.resume_entropy_coefficient,
        )
        if config.resume_entropy_coefficient is not None:
            expected = self._resolved_config_from_preview(preview)
            coefficient = config.resume_entropy_coefficient
            fixed = {'ent_coef_start': coefficient, 'ent_coef_end': coefficient,
                     'ent_schedule': 'linear', 'entropy_decay_updates': 1}
            if any(expected.get(key) != value for key, value in fixed.items()):
                # Preflight verified the saved schedule matches the checkpoint.
                config = config.model_copy(update={'resume_entropy_coefficient': None})
        added_evaluations = (event_payload or {}).get("added_historical_eval_updates", [])
        if any(update <= int(checkpoint_metadata["update_index"]) for update in added_evaluations):
            raise RuntimeError("Added Elo checkpoints must be after the saved checkpoint update.")
        if (
            provenance_comparison["requires_confirmation"]
            and not confirm_provenance_mismatch
        ):
            raise ProvenanceConfirmationRequired(provenance_comparison)
        updated = self.repository.update_run(
            run_id,
            command_json=json.dumps(preview.argv),
            environment_json=json.dumps(preview.environment, sort_keys=True),
            config_json=config.model_dump_json(),
            status=RunStatus.QUEUED.value,
            finished_at=None,
            target_updates=(
                int(run["target_updates"])
                if target_updates is None
                else target_updates
            ),
        )
        self._event(
            run_id,
            event_type,
            status=RunStatus.QUEUED.value,
            payload={
                **(event_payload or {}),
                "checkpoint_path": checkpoint,
                "checkpoint_update": int(checkpoint_metadata["update_index"]),
                **({"entropy_effective_from_update": int(checkpoint_metadata["update_index"]) + 1,
                    "previous_entropy_schedule": {k: (checkpoint_metadata.get("resolved_training_config") or {}).get(k)
                        for k in ("ent_coef", "ent_coef_start", "ent_coef_end", "ent_schedule", "entropy_decay_updates")}}
                   if (event_payload or {}).get("entropy_coefficient") is not None else {}),
                "checkpoint_provenance": checkpoint_metadata.get(
                    "source_provenance"
                ),
                "provenance_comparison": provenance_comparison,
                "provenance_confirmation": {
                    "required": bool(provenance_comparison["requires_confirmation"]),
                    "confirmed": bool(confirm_provenance_mismatch),
                },
            },
        )
        return self._launch(updated)

    def provenance_comparison(self, run: dict[str, Any]) -> dict[str, Any] | None:
        """Return a display-safe checkpoint/current-checkout source comparison."""

        checkpoint = run.get("checkpoint_path") or str(
            Path(run["status_file"]).parent / "checkpoints" / "latest"
        )
        if not Path(checkpoint).exists():
            return {
                "status": "missing",
                "exact": False,
                "requires_confirmation": False,
                "message": "No durable checkpoint is available for restore.",
            }
        try:
            metadata = load_checkpoint_metadata(checkpoint)
        except (OSError, ValueError, KeyError) as exc:
            return {
                "status": "invalid",
                "exact": False,
                "requires_confirmation": False,
                "message": f"Checkpoint cannot be inspected: {exc}",
            }
        return compare_source_provenance(
            metadata.get("source_provenance"),
            capture_source_provenance(self.settings.repo_root),
        )

    @staticmethod
    def _resolved_config_from_preview(preview) -> dict[str, Any]:
        return resume_config_snapshot(resolve_run_training_config(tuple(preview.argv)))

    @staticmethod
    def _validate_checkpoint_metadata(metadata: dict[str, Any]) -> None:
        if int(metadata.get("checkpoint_version", 0)) != CHECKPOINT_VERSION:
            raise RuntimeError(
                "Resume checkpoint schema is unsupported: "
                f"expected version {CHECKPOINT_VERSION}."
            )
        policy_spec = metadata.get("policy_spec")
        if not isinstance(policy_spec, dict):
            raise RuntimeError("Resume checkpoint is missing policy_spec metadata.")
        required_shape_keys = (
            "model_type",
            "flat_obs_dim",
            "training_player_count",
            "action_dim_per_player",
            "total_action_dim",
            "observation_schema_version",
        )
        missing = [key for key in required_shape_keys if key not in policy_spec]
        if missing:
            raise RuntimeError(
                "Resume checkpoint policy/action/observation metadata is incomplete: "
                + ", ".join(missing)
                + "."
            )
        try:
            player_count = int(policy_spec["training_player_count"])
            action_dim = int(policy_spec["action_dim_per_player"])
            total_dim = int(policy_spec["total_action_dim"])
            observation_dim = int(policy_spec["flat_obs_dim"])
            schema = int(policy_spec["observation_schema_version"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "Resume checkpoint policy/action/observation metadata is invalid."
            ) from exc
        if min(player_count, action_dim, total_dim, observation_dim, schema) <= 0:
            raise RuntimeError(
                "Resume checkpoint policy/action/observation metadata has non-positive dimensions."
            )
        if total_dim != player_count * action_dim:
            raise RuntimeError(
                "Resume checkpoint action shape is inconsistent: total_action_dim must "
                "equal training_player_count × action_dim_per_player."
            )
        for key in ("trainer_config", "frozen_config"):
            if not isinstance(metadata.get(key), dict):
                raise RuntimeError(f"Resume checkpoint is missing {key} metadata.")

    def _preflight_resume(self, *, checkpoint: str, preview,
                          entropy_override: float | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_dir():
            raise RuntimeError(
                "Resume checkpoint must be a durable JAX checkpoint directory."
            )
        if not (checkpoint_path / "state").is_dir():
            raise RuntimeError("Resume checkpoint is missing its durable state directory.")
        try:
            metadata = load_checkpoint_metadata(checkpoint_path)
        except FileNotFoundError as exc:
            raise RuntimeError(f"Resume checkpoint metadata is missing: {exc}") from exc
        except (OSError, ValueError, KeyError) as exc:
            raise RuntimeError(f"Resume checkpoint cannot be inspected: {exc}") from exc
        self._validate_checkpoint_metadata(metadata)

        expected_roster = self._resolved_config_from_preview(preview)
        saved_roster = metadata.get("trainer_config", {})
        if expected_roster.get("train_opponents", False) and not (metadata.get("opponent_pool_state") or {}).get("evolving_enabled"):
            raise RuntimeError("Resume checkpoint lacks evolving opponent training state.")
        from basketworld_jax.train.roster_pfsp import DEFAULTS as roster_pfsp_defaults
        for key, default in (("roster_source", "random"), ("league_team_probability", .75), *roster_pfsp_defaults.items()):
            if saved_roster.get(key, default) != expected_roster.get(key, default):
                raise RuntimeError(f"Resume roster configuration mismatch for {key}; create a new run to change it.")
        if expected_roster.get("roster_source", "random") == "league":
            from basketworld_jax.leagues import load_league_snapshot
            snapshot = load_league_snapshot(expected_roster["league_snapshot_path"])
            reference = {key: snapshot[key] for key in ("league_id", "version", "sha256")}
            if saved_roster.get("league_reference") != reference:
                raise RuntimeError("Resume checkpoint league reference does not match the pinned snapshot.")
        if expected_roster.get('roster_matchmaking', 'uniform') == 'pfsp':
            if (metadata.get('opponent_pool_state') or {}).get('roster_pfsp_state') is None:
                raise RuntimeError('Resume checkpoint lacks roster PFSP state. Start a new run to enable it.')
        saved_config = metadata.get("resolved_training_config")
        if isinstance(saved_config, dict):
            saved_config = dict(saved_config)
            for key, default in roster_pfsp_defaults.items():
                saved_config.setdefault(key, default)
            saved_config.setdefault("roster_source", "random")
            saved_config.setdefault("league_team_probability", 0.75)
            saved_config.setdefault("league_snapshot_path", "")
            saved_config.setdefault("require_all_offense_clear", False)
            saved_config.setdefault("prefer_higher_percentage_shot", False)
            # Old checkpoints used recency; introducing opt-in PFSP must not
            # make unchanged legacy resumes fail the config comparison.
            saved_config.setdefault("opponent_pool_sampling", "recency")
            saved_config.setdefault("opponent_pfsp_exponent", 1.0)
            saved_config.setdefault("opponent_pfsp_alpha", 0.5)
            saved_config.setdefault("opponent_pfsp_epsilon", 0.1)
            saved_config.setdefault("train_opponents", False)
            saved_config.setdefault("opponent_snapshot_every_updates", 0)
            expected_config = self._resolved_config_from_preview(preview)
            allowed_entropy = set()
            if entropy_override is not None:
                requested = {'ent_coef_start': entropy_override, 'ent_coef_end': entropy_override,
                             'ent_schedule': 'linear', 'entropy_decay_updates': 1}
                if any(expected_config.get(key) != value for key, value in requested.items()):
                    # Older copied runs can carry a stale resume marker. It is
                    # safe to ignore only when the actual checkpoint schedule
                    # and requested schedule agree exactly.
                    if any(saved_config.get(key) != expected_config.get(key) for key in requested):
                        raise RuntimeError('Saved entropy override does not match the requested fixed schedule.')
                else:
                    allowed_entropy = set(requested)
            changed = [
                key
                for key in sorted(set(saved_config) | set(expected_config))
                if saved_config.get(key) != expected_config.get(key) and key not in allowed_entropy
            ]
            if changed:
                raise RuntimeError(
                    "Resume checkpoint resolved training config mismatch for "
                    + ", ".join(repr(key) for key in changed[:8])
                    + ("." if len(changed) <= 8 else ", and more.")
                )

        comparison = compare_source_provenance(
            metadata.get("source_provenance"),
            capture_source_provenance(self.settings.repo_root),
        )
        return metadata, comparison

    def _require_available_worker_slot(self, run_id: str) -> None:
        from .season_repository import SeasonRepository
        seasons = SeasonRepository(self.repository).list(active_only=True)
        if seasons:
            raise RuntimeError(f"Season {seasons[0]['name']} is active. Stop it and wait for its worker to exit first.")
        for active in self.repository.list_active_runs():
            if active["id"] != run_id:
                raise RuntimeError(
                    f"Training run {active['id']} is already active; v0 permits one active worker."
                )

    def poll(self) -> None:
        for run in self.repository.list_active_runs():
            self._sync_worker_status(run)
            run = self.repository.get_run(run["id"]) or run
            process = self._processes.get(run["id"])
            exit_code = process.poll() if process is not None else None
            alive = _process_matches(run.get("pid"), run.get("process_start_token"))
            if process is not None and exit_code is None:
                continue
            if process is None and alive:
                continue
            if process is not None:
                with self._lock:
                    self._processes.pop(run["id"], None)
            worker_status = _read_json(run["status_file"]) or {}
            worker_state = str(worker_status.get("state", ""))
            if run["status"] == RunStatus.STOPPING.value:
                final_status = RunStatus.STOPPED.value
            elif worker_state == "paused" or run["status"] == RunStatus.PAUSING.value:
                final_status = RunStatus.PAUSED.value
            elif exit_code == 0 or worker_state == "completed":
                final_status = RunStatus.COMPLETED.value
            else:
                final_status = RunStatus.FAILED.value
            error = None
            if final_status == RunStatus.FAILED.value:
                error = str(worker_status.get('error') or f"Training worker exited with code {exit_code}.")
                if process is None and not worker_status.get('error'):
                    error = "Training worker disappeared while the backend was not its parent."
            self.repository.update_run(
                run["id"],
                status=final_status,
                exit_code=exit_code,
                finished_at=utc_now(),
                error_message=error,
            )
            self._event(
                run["id"],
                final_status,
                status=final_status,
                message=error,
            )
        self.launch_queued_exploiters()

    def launch_queued_exploiters(self) -> None:
        """Start one queued experiment only after the source worker has exited."""
        with self._lock:
            active = self.repository.list_active_runs()
            if active:
                queued = self.repository.list_runs(limit=10000)
                for run in queued:
                    experiment = run.get('provenance', {}).get('exploiter_experiment') or {}
                    if run['status'] != 'queued' or not experiment.get('wait_for_pause'):
                        continue
                    source = next((item for item in active if item['id'] == experiment.get('source_run_id')), None)
                    source = self.repository.get_run(source['id']) if source else None
                    if source and source['status'] == 'running':
                        try:
                            self.request_pause(source['id'])
                        except Exception as exc:
                            self.repository.update_run(run['id'], status='failed', finished_at=utc_now(),
                                                       error_message=f'Could not pause source run: {exc}')
                return
            if self.seasons.repository.list(active_only=True):
                return
            for run in self.repository.list_runs(limit=10000):
                experiment = run.get('provenance', {}).get('exploiter_experiment')
                if run['status'] != 'queued' or not experiment:
                    continue
                source = self.repository.get_run(experiment['source_run_id'])
                if not source:
                    self.repository.update_run(run['id'], status='failed', finished_at=utc_now(),
                                               error_message='Source training run is missing.')
                    continue
                if source['status'] in ACTIVE_STATUSES:
                    continue
                if _process_matches(source.get('pid'), source.get('process_start_token')):
                    continue
                if experiment.get('wait_for_pause') and source['status'] not in {'paused', 'completed'}:
                    self.repository.update_run(run['id'], status='failed', finished_at=utc_now(),
                                               error_message='Source run did not pause successfully.')
                    continue
                try:
                    self._launch(run)
                except Exception as exc:
                    self.repository.update_run(run['id'], status='failed', finished_at=utc_now(),
                                               error_message=str(exc))
                    self._event(run['id'], 'launch_failed', status='failed', message=str(exc))
                return

    def _sync_worker_status(self, run: dict[str, Any]) -> None:
        status = _read_json(run["status_file"])
        if not status:
            return
        changes: dict[str, Any] = {}
        if status.get("completed_updates") is not None:
            changes["current_update"] = int(status["completed_updates"])
        if status.get("checkpoint_path"):
            changes["checkpoint_path"] = str(status["checkpoint_path"])
        checkpoint_provenance = status.get("checkpoint_provenance")
        if isinstance(checkpoint_provenance, dict):
            provenance = dict(run.get("provenance", {}) or {})
            if provenance.get("latest_checkpoint") != checkpoint_provenance:
                provenance.update(
                    {
                        "schema_version": 1,
                        "latest_checkpoint": checkpoint_provenance,
                    }
                )
                changes["provenance_json"] = json.dumps(provenance, sort_keys=True)
        if status.get("mlflow_run_id"):
            changes["mlflow_run_id"] = str(status["mlflow_run_id"])
        if changes:
            self.repository.update_run(run["id"], **changes)

    def _require_status(self, run_id: str, statuses: set[str]) -> dict[str, Any]:
        run = self.repository.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        if run["status"] not in statuses:
            raise RuntimeError(
                f"Run {run_id} is {run['status']}; expected one of {sorted(statuses)}."
            )
        return run

    def worker_status(self, run: dict[str, Any]) -> dict[str, Any] | None:
        return _read_json(run["status_file"])
