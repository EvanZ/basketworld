from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ReboundSkillSamplingSetup(BaseModel):
    mode: Literal["constrained_gaussian"] = "constrained_gaussian"
    std: float = 1.0
    target_edge: float = 0.0
    tolerance: float = 0.25
    max_attempts: int = 5000


class CustomEvalSetup(BaseModel):
    initial_positions: list[tuple[int, int]] | None = None
    ball_holder: int | None = None
    shooting_mode: Literal["random", "fixed"] = "random"
    offense_skills: dict[str, list[float]] | None = None
    # Complete, stable player profiles keyed by player id.  When supplied,
    # these values override every reset-time skill draw for the whole eval.
    player_skills: dict[str, dict[str, float]] | None = None
    rebound_skills: list[float] | None = None
    rebound_skill_sampling: ReboundSkillSamplingSetup | None = None


class InitGameRequest(BaseModel):
    run_id: str
    user_team_name: str  # "OFFENSE" or "DEFENSE"
    run_name: str | None = None
    unified_policy_name: str | None = None
    opponent_unified_policy_name: str | None = None
    # Optional overrides
    spawn_distance: int | None = None
    defender_spawn_distance: int | None = None
    allow_dunks: bool | None = None
    dunk_pct: float | None = None
    multi_possession_limit: int | None = Field(default=None, ge=1)
    episode_end_mode: Literal["possessions", "game_clock"] | None = None
    game_clock_seconds: int | None = Field(default=None, ge=1)
    overtime_seconds: int | None = Field(default=None, ge=1)


class SetMultiPossessionLimitRequest(BaseModel):
    multi_possession_limit: int = Field(ge=1)
    made_basket_restart_mode: Literal[
        "baseline_inbound",
        "check",
        "direct_handoff",
    ] | None = None
    check_deadline_steps: int | None = Field(default=None, ge=1)
    check_setup_steps: int | None = Field(default=None, ge=0)


class TemplateBootstrapRequest(BaseModel):
    run_id: str | None = None
    user_team_name: str = "OFFENSE"
    players_per_side: int = 3
    allow_dunks: bool | None = None


class ApplyStartTemplateRequest(BaseModel):
    template_id: str
    mirrored: bool | None = None
    apply_to_state: bool = True
    seed: int | None = None


class LoadStartTemplateLibraryRequest(BaseModel):
    path: str


class ImportStartTemplateLibraryRequest(BaseModel):
    filename: str | None = None
    contents: str


class SetStartTemplateLibraryRequest(BaseModel):
    library: dict
    source: str | None = None
    path: str | None = None


class SaveStartTemplateLibraryRequest(BaseModel):
    path: str
    library: dict


class ListPoliciesRequest(BaseModel):
    run_id: str


class SwapPoliciesRequest(BaseModel):
    user_policy_name: str | None = None
    opponent_policy_name: str | None = None


class PassStealPreviewRequest(BaseModel):
    positions: list[tuple[int, int]]
    ball_holder: int


class ReboundPreviewRequest(BaseModel):
    enabled: bool = True
    seed: int | None = None
    target_temperature: float = 1.0
    target_uniform_mix: float = 0.0
    target_distance_weight: float | None = None
    winner_temperature: float | None = None
    table_model_dir: str | None = None


class ActionRequest(BaseModel):
    situation_token: str | None = None
    actions: dict[str, object]  # Accept ints, action names, or structured payloads like {type:"PASS", target:id}.
    player_deterministic: bool | None = None
    opponent_deterministic: bool | None = None
    # Present for browser-driven self-play. It fences an in-flight request
    # from an earlier episode after the user starts another game.
    replay_session_id: str | None = None
    # Fast self-play keeps the simulation authoritative while omitting the
    # per-step inspection payload used by the development controls.
    fast_mode: bool = False
    team: str | None = None  # Optional override of training_team ("OFFENSE"/"DEFENSE")


class SetPhiParamsRequest(BaseModel):
    enable_phi_shaping: bool | None = None
    phi_beta: float | None = None
    reward_shaping_gamma: float | None = None
    phi_use_ball_handler_only: bool | None = None
    phi_blend_weight: float | None = None
    phi_aggregation_mode: str | None = None


class EvaluationRequest(BaseModel):
    num_episodes: int = 100
    player_deterministic: bool = True
    opponent_deterministic: bool = True
    action_mode_matrix: bool = False
    eval_seed: int | None = None
    custom_setup: CustomEvalSetup | None = None
    randomize_offense_permutation: bool = False
    intent_selection_mode: Literal["learned_sample", "best_intent", "uniform_random"] = "learned_sample"
    start_template_mode: Literal["checkpoint", "enabled", "disabled"] = "checkpoint"
    start_template_prob: float | None = None
    start_template_jitter_scale: float | None = None
    start_template_mirror_prob: float | None = None
    env_overrides: dict[str, object] | None = None


class SaveEpisodeRequest(BaseModel):
    frames: List[str]  # Base64-encoded PNG images
    durations: Optional[List[float]] = None  # Optional per-frame durations in seconds
    step_duration_ms: Optional[float] = None  # Optional fallback duration per step in milliseconds


class EpisodeExportFrameRequest(BaseModel):
    index: int = Field(ge=0)
    frame: str = Field(max_length=32 * 1024 * 1024)
    duration: float = Field(ge=0.01, le=655.35, allow_inf_nan=False)


class EpisodeExportFinishRequest(BaseModel):
    frame_count: int = Field(ge=1)


class UpdatePositionRequest(BaseModel):
    player_id: int
    q: int
    r: int


class UpdateShotClockRequest(BaseModel):
    delta: int


class SetBallHolderRequest(BaseModel):
    player_id: int


class BatchUpdatePositionRequest(BaseModel):
    updates: List[UpdatePositionRequest]


class SetIntentStateRequest(BaseModel):
    active: bool
    intent_index: int
    intent_age: int


class LoadLeagueRostersRequest(BaseModel):
    run_id: str
    policy_name: str
    league_sha256: str | None = None
    player_roster_id: str | None = None
    opponent_roster_id: str | None = None


class StartSelfPlayRequest(BaseModel):
    situation_token: str | None = None
    template_id: str | None = None
    template_mirrored: bool | None = None
    template_seed: int | None = None
    fast_mode: bool = False


class ReplayCounterfactualRequest(BaseModel):
    player_deterministic: bool = True
    opponent_deterministic: bool = True
    max_steps: int = 256


class SetCurrentReboundSkillsRequest(BaseModel):
    rebound_skills: List[float]
    rebound_skill_specialists: List[bool] | None = None


class PlaybookAnalysisRequest(BaseModel):
    intent_indices: List[int]
    num_rollouts: int = 16
    max_steps: int = 8
    run_to_end: bool = False
    use_snapshot: bool = True
    player_deterministic: bool = False
    opponent_deterministic: bool = True


class OffenseSkillsPayload(BaseModel):
    layup: List[float]
    three_pt: List[float]
    dunk: List[float]


class SetOffenseSkillsRequest(BaseModel):
    skills: OffenseSkillsPayload | None = None
    reset_to_sampled: bool = False


class SetPassTargetStrategyRequest(BaseModel):
    strategy: str


class SetPassLogitBiasRequest(BaseModel):
    bias: float | None = None


class SetPressureParamsRequest(BaseModel):
    reset_to_mlflow_defaults: bool = False
    scope: str | None = None
    reset_group: str | None = None
    reset_keys: List[str] | None = None
    # Shot make probability distance decay
    three_pt_extra_hex_decay: float | None = None
    # Shot pressure
    shot_pressure_enabled: bool | None = None
    shot_pressure_max: float | None = None
    shot_pressure_lambda: float | None = None
    shot_pressure_arc_degrees: float | None = None
    shot_contest_skill_mean: float | None = None
    shot_contest_skill_std: float | None = None
    shot_contest_skill_effect_weight: float | None = None
    # Pass interception
    base_steal_rate: float | None = None
    steal_perp_decay: float | None = None
    steal_distance_factor: float | None = None
    steal_position_weight_min: float | None = None
    pass_interception_model: str | None = None
    pass_passer_pressure_weight: float | None = None
    pass_receiver_pressure_weight: float | None = None
    pass_lob_lane_multiplier: float | None = None
    pass_lob_receiver_distance: float | None = None
    pass_speed: float | None = None
    defender_reaction_time: float | None = None
    defender_speed: float | None = None
    defender_reach_radius: float | None = None
    reaction_softness: float | None = None
    base_passer_risk: float | None = None
    passer_pressure_decay: float | None = None
    base_receiver_risk: float | None = None
    receiver_alignment_min: float | None = None
    receiver_alignment_width: float | None = None
    max_receiver_hazard: float | None = None
    lane_weight: float | None = None
    # Defender turnover pressure
    defender_pressure_distance: int | None = None
    defender_pressure_turnover_chance: float | None = None
    defender_pressure_decay_lambda: float | None = None
    # Rebounding winner model
    rebound_winner_distance_weight: float | None = None
    rebound_basket_position_weight: float | None = None
    rebound_winner_temperature: float | None = None
    rebound_skill_std: float | None = None
    rebound_skill_sampling_mode: str | None = None
    rebound_skill_high: float | None = None
    rebound_skill_low: float | None = None
    rebound_skill_weight: float | None = None
    rebound_contest_mode: str | None = None
    rebound_contest_radius: int | None = None
    rebound_obs_top_n_targets: int | None = None


class PlayableStartRequest(BaseModel):
    players_per_side: int
    difficulty: Literal["easy", "medium", "hard"]
    period_mode: Literal["period", "halves", "quarters"] = "period"
    period_length_minutes: int = 5


class PlayableDemoTakeoverRequest(BaseModel):
    period_mode: Literal["period", "halves", "quarters"] = "period"
    period_length_minutes: int = 5


class PlayableStepRequest(BaseModel):
    actions: dict[str, object]
    auto_user_actions: bool = False


class SituationRequest(BaseModel):
    command: Literal["begin", "preview", "apply", "cancel", "reset", "exit"]
    token: str | None = None
    draft: dict | None = None
    frame_id: str | None = Field(default=None, max_length=64)


class RecordedAttentionRequest(BaseModel):
    frame_id: str = Field(min_length=1, max_length=64)


class SituationAnalysisRequest(BaseModel):
    token: str
    analysis_mode: Literal['possession', 'critic'] = 'possession'
    selected_player: int = Field(ge=0, le=19)
    draft: dict | None = None
    rollouts_per_action: int = Field(default=512, ge=1, le=10000)
    seed: int = Field(default=1, ge=0, le=4294967295)
    player_deterministic: bool = False
    opponent_deterministic: bool = True
    names: dict[str, str] = Field(default_factory=dict)
    numbers: dict[str, str] = Field(default_factory=dict)
    context_key: str = Field(default='', max_length=100000)
