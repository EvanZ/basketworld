from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, StrictInt, field_validator, model_validator


class RunStatus(str, Enum):
    QUEUED = "queued"
    STARTING = "starting"
    RUNNING = "running"
    PAUSING = "pausing"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    COMPLETED = "completed"
    FAILED = "failed"


from app.training_backend.leagues import LeagueReference


class TrainingRunConfig(BaseModel):
    name: str = Field(
        default="halfcourt-multi-possession", min_length=1, max_length=120
    )
    preset: Literal["halfcourt_multi_possession"] = "halfcourt_multi_possession"
    mlflow_tracking_uri: str = Field(
        default="http://localhost:5000", min_length=1, max_length=2048
    )
    mlflow_experiment_name: str = Field(
        default="halfcourt_multi_possessions", min_length=1, max_length=250
    )
    num_updates: int = Field(default=5000, ge=1, le=1_000_000)
    policy_seed: int = Field(default=0, ge=0, le=2_147_483_647)
    historical_eval_updates: list[int] | None = None
    historical_eval_episodes: int = Field(default=200, ge=2, le=100_000)
    possession_limit_start: int = Field(default=1, ge=1, le=1000)
    possession_limit_end: int = Field(default=25, ge=1, le=1000)
    possession_limit_ramp_updates: int = Field(default=5000, ge=0)
    made_basket_restart_mode: Literal["baseline_inbound", "check", "direct_handoff"] = (
        "check"
    )
    check_deadline_steps: int = Field(default=5, ge=1, le=120)
    check_setup_steps: int = Field(default=5, ge=0, le=120)
    check_clearance: int = Field(default=0, ge=0, le=12)
    require_all_offense_clear: bool = False
    random_check_location: bool = False
    multi_possession_use_inbounds: bool = True
    roster_source: Literal["random", "league"] = "random"
    league_team_probability: float = Field(default=0.75, ge=0, le=1, allow_inf_nan=False)
    league_reference: LeagueReference | None = None
    roster_matchmaking: Literal['uniform', 'pfsp'] = 'uniform'
    roster_pfsp_exponent: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    roster_pfsp_epsilon: float = Field(default=.10, ge=0, le=1, allow_inf_nan=False)
    roster_pfsp_half_life_updates: float = Field(default=500., gt=0, allow_inf_nan=False)
    roster_pfsp_max_effective_games: float = Field(default=256., gt=0, allow_inf_nan=False)
    resume_entropy_coefficient: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    overrides: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_roster_source(self):
        if self.roster_matchmaking == 'pfsp' and self.roster_source != 'league':
            raise ValueError('Roster PFSP requires selecting League + fresh teams.')
        if self.roster_source == "league" and self.league_reference is None:
            raise ValueError("Select a published league version for league training.")
        if self.roster_source == "random" and self.league_reference is not None:
            raise ValueError("Select League + fresh teams to use a league version.")
        return self

    @field_validator("name", "mlflow_tracking_uri", "mlflow_experiment_name")
    @classmethod
    def normalize_required_text(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("Value cannot be blank.")
        return normalized

    @field_validator("historical_eval_episodes")
    @classmethod
    def require_paired_eval_episodes(cls, value: int) -> int:
        if value % 2:
            raise ValueError("Historical evaluation episodes must be even.")
        return value

    @model_validator(mode="after")
    def validate_cross_fields(self) -> "TrainingRunConfig":
        episode_end_mode = str(
            self.overrides.get("episode_end_mode", "possessions") or "possessions"
        ).strip().lower()
        if episode_end_mode not in {"possessions", "game_clock"}:
            raise ValueError("episode_end_mode must be 'possessions' or 'game_clock'.")
        if (
            episode_end_mode == "possessions"
            and self.possession_limit_start > self.possession_limit_end
        ):
            raise ValueError(
                "possession_limit_start cannot exceed possession_limit_end."
            )
        if episode_end_mode == "game_clock":
            for name, default in (
                ("game_clock_seconds", 300),
                ("overtime_seconds", 120),
            ):
                raw_value = self.overrides.get(name, default)
                if isinstance(raw_value, bool):
                    raise ValueError(f"{name} must be a positive whole number.")
                try:
                    value = int(raw_value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{name} must be a positive whole number."
                    ) from exc
                try:
                    preserves_whole_value = float(raw_value) == value
                except (TypeError, ValueError):
                    preserves_whole_value = False
                if value < 1 or not preserves_whole_value:
                    raise ValueError(f"{name} must be a positive whole number.")
        if self.check_clearance > 0:
            if self.made_basket_restart_mode != "check":
                raise ValueError(
                    "check_clearance requires made_basket_restart_mode='check'."
                )
            if self.check_setup_steps < 1:
                raise ValueError(
                    "check_clearance requires at least one check_setup_steps tick."
                )
        if self.historical_eval_updates is not None:
            cleaned = sorted(set(self.historical_eval_updates))
            if any(update <= 0 for update in cleaned):
                raise ValueError("Historical evaluation updates must be positive.")
            # Preserve the complete schedule for copies and continuations;
            # command generation limits execution to this run's update budget.
            self.historical_eval_updates = cleaned
        return self


class RunCreateRequest(BaseModel):
    config: TrainingRunConfig
    idempotency_key: str = Field(min_length=8, max_length=200)


class RunRestartRequest(BaseModel):
    idempotency_key: str = Field(min_length=8, max_length=200)


class MlflowImportRequest(BaseModel):
    tracking_uri: str = Field(min_length=1, max_length=2048)
    run_id: str = Field(min_length=1, max_length=128)


class RunPreview(BaseModel):
    preset: str
    argv: list[str]
    environment: dict[str, str]
    display_command: str
    checkpoint_dir: str
    control_file: str
    status_file: str
    log_file: str


class RunEloBadge(BaseModel):
    status: Literal["waiting", "ready", "unavailable"]
    rating: float | None = None
    update: int | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class TrainingRun(BaseModel):
    id: str
    idempotency_key: str
    name: str
    preset: str
    status: RunStatus
    config: dict[str, Any]
    command: list[str]
    environment: dict[str, str]
    cwd: str
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    pid: int | None = None
    process_start_token: str | None = None
    exit_code: int | None = None
    mlflow_run_id: str | None = None
    current_update: int = 0
    target_updates: int
    checkpoint_path: str | None = None
    control_file: str
    status_file: str
    log_file: str
    error_message: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    training_elapsed_seconds: float | None = None
    elo_badge: RunEloBadge | None = None


class RunEvent(BaseModel):
    id: str
    run_id: str
    event_type: str
    status: RunStatus | None = None
    message: str | None = None
    payload: dict[str, Any]
    created_at: datetime


class RunDetail(TrainingRun):
    events: list[RunEvent] = Field(default_factory=list)
    worker_status: dict[str, Any] | None = None
    display_command: str
    resolved_config: list[dict[str, Any]] = Field(default_factory=list)
    provenance_comparison: dict[str, Any] | None = None


class HistoricalEloSummary(BaseModel):
    status: Literal["waiting", "ready"]
    anchor_update: int | None = None
    anchor_rating: float | None = None
    latest: dict[str, Any] | None = None
    points: list[dict[str, Any]] = Field(default_factory=list)
    next_evaluation_update: int | None = None
    warnings: list[str] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    source_signature: dict[str, int] | None = None


class RunActionResponse(BaseModel):
    run: TrainingRun
    message: str


class RunContinuationRequest(BaseModel):
    additional_updates: int = Field(default=10_000, ge=1, le=1_000_000)
    additional_historical_eval_updates: list[int] = Field(default_factory=list)
    confirm_provenance_mismatch: bool = False

    @field_validator("additional_historical_eval_updates")
    @classmethod
    def validate_added_historical_eval_updates(cls, value: list[int]) -> list[int]:
        if any(update <= 0 for update in value):
            raise ValueError("Added Elo checkpoints must be positive.")
        if len(set(value)) != len(value):
            raise ValueError("Each added Elo checkpoint must appear only once.")
        return sorted(value)


class RunResumeRequest(BaseModel):
    confirm_provenance_mismatch: bool = False
    additional_historical_eval_updates: list[StrictInt] = Field(default_factory=list)
    entropy_coefficient: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @field_validator("additional_historical_eval_updates")
    @classmethod
    def validate_added_historical_eval_updates(cls, value: list[int]) -> list[int]:
        if any(update <= 0 for update in value):
            raise ValueError("Added Elo checkpoints must be positive.")
        if len(set(value)) != len(value):
            raise ValueError("Each added Elo checkpoint must appear only once.")
        return sorted(value)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    database_path: str
    now: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
