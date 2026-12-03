from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

from basketworld.domain import ActionType, Team
from basketworld_jax.shot_defense import SHOT_DEFENSE_DEFAULTS, rim_skill_from_block_sample
from basketworld.utils.start_templates import (
    _mirror_anchor,
    _project_anchor_to_valid_cell,
    resolve_start_template,
)
from basketworld_jax.config.environment import (
    JaxEnvironmentConfig,
    build_static_environment,
)


MOVE_ACTION_START = ActionType.MOVE_E.value
MOVE_ACTION_END = ActionType.MOVE_SE.value + 1
PASS_ACTION_START = ActionType.PASS_E.value
PASS_ACTION_END = ActionType.PASS_SE.value + 1
ACTION_COUNT = len(ActionType)
SQRT3 = float(np.sqrt(3.0))
TOKEN_OBS_PLAYER_DIM = 18
TOKEN_OBS_GLOBAL_DIM = 7
TOKEN_OBS_ROLE_FLAG_DIM = 1
TOKEN_OBS_REBOUND_WIN_PROB_PLAYER_DIM = 1
TOKEN_OBS_REBOUND_WIN_PROB_GLOBAL_DIM = 1
TOKEN_OBS_REBOUND_TARGET_PLAYER_DIM = 2
TOKEN_OBS_REBOUND_TARGET_GLOBAL_DIM = 3
TOKEN_OBS_MULTI_POSSESSION_PLAYER_DIM = 7
TOKEN_OBS_MULTI_POSSESSION_GLOBAL_DIM = 5
TOKEN_OBS_CHECK_CLEARANCE_PLAYER_DIM = 1
TOKEN_OBS_CHECK_CLEARANCE_GLOBAL_DIM = 5
GAME_CLOCK_TIME_NORMALIZATION_SECONDS = 720.0
GAME_CLOCK_SCORE_DIFFERENCE_NORMALIZATION = 30.0


def token_observation_dims(
    rebound_win_prob_features: bool = False,
    rebound_target_observation_features: bool = True,
    multi_possession_features: bool = False,
    check_clearance_features: bool = False,
    team_clearance_features: bool = False,
    shooting_skill_features: bool = False,
) -> tuple[int, int]:
    """Return player/global token dimensions for the selected observation schema."""
    player_dim = TOKEN_OBS_PLAYER_DIM
    global_dim = TOKEN_OBS_GLOBAL_DIM
    if not bool(rebound_target_observation_features):
        player_dim -= TOKEN_OBS_REBOUND_TARGET_PLAYER_DIM
        global_dim -= TOKEN_OBS_REBOUND_TARGET_GLOBAL_DIM
    if bool(rebound_win_prob_features):
        player_dim += TOKEN_OBS_REBOUND_WIN_PROB_PLAYER_DIM
        global_dim += TOKEN_OBS_REBOUND_WIN_PROB_GLOBAL_DIM
    if bool(multi_possession_features):
        player_dim += TOKEN_OBS_MULTI_POSSESSION_PLAYER_DIM
        global_dim += TOKEN_OBS_MULTI_POSSESSION_GLOBAL_DIM
    if bool(check_clearance_features) and bool(multi_possession_features):
        player_dim += TOKEN_OBS_CHECK_CLEARANCE_PLAYER_DIM
        global_dim += TOKEN_OBS_CHECK_CLEARANCE_GLOBAL_DIM
    if team_clearance_features:
        player_dim += 1
        global_dim += 1
    if shooting_skill_features:
        player_dim += 2
    return player_dim, global_dim


def token_observation_labels(
    rebound_win_prob_features: bool = False,
    rebound_target_observation_features: bool = True,
    multi_possession_features: bool = False,
    check_clearance_features: bool = False,
    episode_end_mode: str = "possessions",
    team_clearance_features: bool = False,
    shooting_skill_features: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the ordered labels for the selected token-observation schema."""
    player_labels = [
        "q_norm",
        "r_norm",
        "role",
        "has_ball",
        "layup_pct",
        "three_pt_pct",
        "dunk_pct",
        "lane_steps_norm",
        "expected_points",
        "turnover_probability",
        "pass_steal_probability",
        "distance_to_ball",
        "distance_to_best_ep_player",
        "distance_to_nearest_opponent",
        "distance_to_nearest_teammate",
    ]
    if bool(rebound_target_observation_features):
        player_labels.append("distance_to_expected_rebound_target")
    player_labels.append("rebound_skill")
    if bool(rebound_target_observation_features):
        player_labels.append("rebound_skill_specialist")
    if bool(rebound_win_prob_features):
        player_labels.append("rebound_win_probability")
    if bool(multi_possession_features):
        player_labels.extend(
            (
                "is_inbounder",
                "on_court",
                "pressure_skill",
                "steal_skill",
                "ball_handling_skill",
                "passing_skill",
                "shot_contest_skill",
            )
        )

    global_labels = [
        "shot_clock_norm",
        "pressure_exposure",
        "hoop_q_norm",
        "hoop_r_norm",
    ]
    if bool(rebound_target_observation_features):
        global_labels.extend(
            (
                "expected_rebound_target_q",
                "expected_rebound_target_r",
                "target_entropy",
            )
        )
    if bool(rebound_win_prob_features):
        global_labels.append("offensive_rebound_probability")
    if bool(multi_possession_features):
        global_labels.extend(
            (
                "relative_score",
                (
                    "game_clock_remaining_norm"
                    if episode_end_mode == "game_clock"
                    else "possessions_remaining_norm"
                ),
                "clearance_required",
                "restart_phase",
                "restart_countdown_norm",
            )
        )
    if bool(check_clearance_features) and bool(multi_possession_features):
        player_labels.append("inside_check_clearance")
        global_labels.extend(
            (
                "check_ball_q_norm",
                "check_ball_r_norm",
                "check_clearance_norm",
                "check_double_violation_count_norm",
                "check_timer_remaining_fixed_norm",
            )
        )
    if team_clearance_features:
        player_labels.append("offense_cleared")
        global_labels.append("clearance_ready_to_shoot")
    if shooting_skill_features:
        player_labels.extend(("rim_protection_skill", "contested_shooting_skill"))
    return tuple(player_labels), tuple(global_labels)
TURNOVER_REASON_NONE = 0
TURNOVER_REASON_PASS_OUT_OF_BOUNDS = 1
TURNOVER_REASON_INTERCEPTED = 2
TURNOVER_REASON_DEFENDER_PRESSURE = 3
TURNOVER_REASON_MOVE_OUT_OF_BOUNDS = 4
TURNOVER_REASON_SHOT_CLOCK = 5
TURNOVER_REASON_OFFENSIVE_THREE_SECONDS = 6
TURNOVER_REASON_INBOUND_TIMEOUT = 7
TURNOVER_REASON_INBOUND_INVALID_PASS = 8
TURNOVER_REASON_CLEARANCE_VIOLATION = 9
TURNOVER_REASON_CHECK_TIMEOUT = 10
TEAM_A = 0
TEAM_B = 1
GAME_PHASE_LIVE = 0
# A designated player holds the ball outside the baseline until a pass is
# released or the inbound deadline expires.  Keep the old name as the public
# alias used by the #19 state-contract tests.
GAME_PHASE_AWAITING_INBOUND = 1
GAME_PHASE_INBOUND = GAME_PHASE_AWAITING_INBOUND
GAME_PHASE_AWAITING_CHECK = 2
GAME_PHASE_CHECK_SETUP = 3
POSSESSION_END_NONE = 0
POSSESSION_END_MADE_BASKET = 1
POSSESSION_END_DEFENSIVE_REBOUND = 2
POSSESSION_END_TURNOVER = 3
POSSESSION_END_DEFENSIVE_VIOLATION = 4
POSSESSION_END_INBOUND_VIOLATION = 5
POSSESSION_END_CHECK_VIOLATION = 6
POSSESSION_END_PERIOD_EXPIRED = 7
EPISODE_END_POSSESSIONS = 0
EPISODE_END_GAME_CLOCK = 1
EPISODE_END_MODE_IDS = {
    "possessions": EPISODE_END_POSSESSIONS,
    "game_clock": EPISODE_END_GAME_CLOCK,
}
TRUNCATION_REASON_NONE = 0
TRUNCATION_REASON_TOTAL_STEPS = 1
SHOT_TYPE_NONE = 0
SHOT_TYPE_DUNK = 1
SHOT_TYPE_TWO = 2
SHOT_TYPE_THREE = 3
REBOUND_TERMINAL_REWARD_ACTUAL_POINTS = 0
REBOUND_TERMINAL_REWARD_LAST_SHOT_EP_ON_DEFENSIVE_REBOUND = 1
REBOUND_TERMINAL_REWARD_LAST_SHOT_EP = 2
REBOUND_TERMINAL_REWARD_MODE_IDS = {
    "actual_points": REBOUND_TERMINAL_REWARD_ACTUAL_POINTS,
    "last_shot_ep_on_defensive_rebound": REBOUND_TERMINAL_REWARD_LAST_SHOT_EP_ON_DEFENSIVE_REBOUND,
    "last_shot_ep": REBOUND_TERMINAL_REWARD_LAST_SHOT_EP,
}
MULTI_POSSESSION_REWARD_WIN_LOSS = 0
MULTI_POSSESSION_REWARD_POINT_DIFFERENTIAL = 1
MULTI_POSSESSION_REWARD_SCORING_EVENTS = 2
MULTI_POSSESSION_REWARD_MODE_IDS = {
    "win_loss": MULTI_POSSESSION_REWARD_WIN_LOSS,
    "point_differential": MULTI_POSSESSION_REWARD_POINT_DIFFERENTIAL,
    "scoring_events": MULTI_POSSESSION_REWARD_SCORING_EVENTS,
}
MULTI_POSSESSION_SCHEMA_VERSION = 4
CHECK_CLEARANCE_OBSERVATION_SCHEMA_VERSION = 5
TEAM_CLEARANCE_OBSERVATION_SCHEMA_VERSION = 6
MADE_BASKET_RESTART_BASELINE_INBOUND = 0
MADE_BASKET_RESTART_CHECK = 1
MADE_BASKET_RESTART_DIRECT_HANDOFF = 2
MADE_BASKET_RESTART_MODE_IDS = {
    "baseline_inbound": MADE_BASKET_RESTART_BASELINE_INBOUND,
    "baseline-inbound": MADE_BASKET_RESTART_BASELINE_INBOUND,
    "inbound": MADE_BASKET_RESTART_BASELINE_INBOUND,
    "check": MADE_BASKET_RESTART_CHECK,
    "direct_handoff": MADE_BASKET_RESTART_DIRECT_HANDOFF,
    "direct-handoff": MADE_BASKET_RESTART_DIRECT_HANDOFF,
    "handoff": MADE_BASKET_RESTART_DIRECT_HANDOFF,
}
REBOUND_CONTEST_MODE_GLOBAL = 0
REBOUND_CONTEST_MODE_LOCAL = 1
REBOUND_CONTEST_MODE_IDS = {
    "global": REBOUND_CONTEST_MODE_GLOBAL,
    "global_contest": REBOUND_CONTEST_MODE_GLOBAL,
    "global_softmax": REBOUND_CONTEST_MODE_GLOBAL,
    "local": REBOUND_CONTEST_MODE_LOCAL,
    "local_contest": REBOUND_CONTEST_MODE_LOCAL,
}
REBOUND_SKILL_SAMPLING_GAUSSIAN = 0
REBOUND_SKILL_SAMPLING_ONE_HIGH_PER_TEAM = 1
REBOUND_SKILL_SAMPLING_MODE_IDS = {
    "gaussian": REBOUND_SKILL_SAMPLING_GAUSSIAN,
    "normal": REBOUND_SKILL_SAMPLING_GAUSSIAN,
    "one_high": REBOUND_SKILL_SAMPLING_ONE_HIGH_PER_TEAM,
    "one_high_per_team": REBOUND_SKILL_SAMPLING_ONE_HIGH_PER_TEAM,
    "specialist": REBOUND_SKILL_SAMPLING_ONE_HIGH_PER_TEAM,
    "specialist_per_team": REBOUND_SKILL_SAMPLING_ONE_HIGH_PER_TEAM,
}
REBOUND_OBS_TOP_N_MAX = 8
REBOUND_SHOT_TYPE_TO_JAX = {
    "dunk": SHOT_TYPE_DUNK,
    "finger_roll": SHOT_TYPE_TWO,
    "layup": SHOT_TYPE_TWO,
    "jumper": SHOT_TYPE_THREE,
}
PHI_MODE_TEAM_BEST = 0
PHI_MODE_TEAMMATES_BEST = 1
PHI_MODE_TEAMMATES_AVG = 2
PHI_MODE_TEAM_AVG = 3
PHI_MODE_TEAM_WORST = 4
PHI_MODE_TEAMMATES_WORST = 5
PHI_AGGREGATION_MODE_IDS = {
    "team_best": PHI_MODE_TEAM_BEST,
    "teammates_best": PHI_MODE_TEAMMATES_BEST,
    "teammates_avg": PHI_MODE_TEAMMATES_AVG,
    "team_avg": PHI_MODE_TEAM_AVG,
    "team_worst": PHI_MODE_TEAM_WORST,
    "teammates_worst": PHI_MODE_TEAMMATES_WORST,
}
PASS_INTERCEPTION_MODEL_LINE = 0
PASS_INTERCEPTION_MODEL_LOB_AWARE = 1
PASS_INTERCEPTION_MODEL_REACTION = 2
PASS_INTERCEPTION_MODEL_IDS = {
    "line": PASS_INTERCEPTION_MODEL_LINE,
    "lob": PASS_INTERCEPTION_MODEL_LOB_AWARE,
    "lob-aware": PASS_INTERCEPTION_MODEL_LOB_AWARE,
    "lob_aware": PASS_INTERCEPTION_MODEL_LOB_AWARE,
    "reaction": PASS_INTERCEPTION_MODEL_REACTION,
    "speed": PASS_INTERCEPTION_MODEL_REACTION,
    "speed_based": PASS_INTERCEPTION_MODEL_REACTION,
    "speed-based": PASS_INTERCEPTION_MODEL_REACTION,
}


class KernelStatic(NamedTuple):
    cell_coords: Any
    basket_distance_by_cell: Any
    cell_distance_matrix: Any
    non_basket_cell_mask: Any
    offense_spawn_candidate_mask: Any
    move_mask_by_cell: Any
    boundary_cell_mask: Any
    corner_cell_mask: Any
    three_point_by_cell: Any
    clearance_by_cell: Any
    basket_position: Any
    hex_directions: Any
    offense_ids: Any
    defense_ids: Any
    role_encoding: Any
    opponent_mask: Any
    pointer_pass_slot_mask: Any
    pointer_pass_target_ids: Any
    start_template_enabled: Any
    start_template_prob: Any
    start_template_positions: Any
    start_template_ball_holders: Any
    start_template_shot_clocks: Any
    start_template_weights: Any
    start_template_entry_anchors: Any
    start_template_entry_jitter_radii: Any
    start_template_entry_has_ball: Any
    court_norm_den: Any
    offensive_lane_by_cell: Any
    defensive_lane_by_cell: Any
    allow_dunks: Any
    prefer_higher_percentage_shot: Any
    mask_occupied_moves: Any
    enable_pass_gating: Any
    shot_pressure_enabled: Any
    shot_pressure_max: Any
    shot_pressure_lambda: Any
    shot_pressure_cos_threshold: Any
    defender_pressure_distance: Any
    defender_pressure_turnover_chance: Any
    defender_pressure_decay_lambda: Any
    pressure_skill_mean: Any
    pressure_skill_std: Any
    shot_contest_skill_mean: Any
    shot_contest_skill_std: Any
    ball_handling_skill_mean: Any
    ball_handling_skill_std: Any
    pressure_skill_effect_weight: Any
    shot_contest_skill_effect_weight: Any
    base_steal_rate: Any
    steal_perp_decay: Any
    steal_distance_factor: Any
    steal_position_weight_min: Any
    pass_interception_model_id: Any
    pass_passer_pressure_weight: Any
    pass_receiver_pressure_weight: Any
    pass_lob_lane_multiplier: Any
    pass_lob_receiver_distance: Any
    pass_speed: Any
    defender_reaction_time: Any
    defender_speed: Any
    defender_reach_radius: Any
    reaction_softness: Any
    base_passer_risk: Any
    passer_pressure_decay: Any
    base_receiver_risk: Any
    receiver_alignment_min: Any
    receiver_alignment_width: Any
    max_receiver_hazard: Any
    lane_weight: Any
    steal_skill_mean: Any
    steal_skill_std: Any
    passing_skill_mean: Any
    passing_skill_std: Any
    steal_skill_effect_weight: Any
    three_point_distance: Any
    three_pt_extra_hex_decay: Any
    shot_clock_min: Any
    shot_clock_max: Any
    three_second_max_steps: Any
    defense_min_spawn_distance: Any
    max_spawn_distance_enabled: Any
    max_spawn_distance: Any
    defender_spawn_distance: Any
    defender_guard_distance: Any
    illegal_defense_enabled: Any
    offensive_three_seconds_enabled: Any
    pass_reward: Any
    violation_reward: Any
    reward_shaping_gamma: Any
    enable_phi_shaping: Any
    phi_beta: Any
    phi_blend_weight: Any
    phi_use_ball_handler_only: Any
    phi_aggregation_mode: Any
    pass_oob_turnover_prob: Any
    assist_window: Any
    potential_assist_pct: Any
    full_assist_bonus_pct: Any
    base_layup_pct: Any
    base_three_pt_pct: Any
    base_dunk_pct: Any
    layup_std: Any
    three_pt_std: Any
    dunk_std: Any
    training_player_mask: Any
    training_role_flag: Any
    task_reward_scale: Any
    enable_intent_learning: Any
    enable_defense_intent_learning: Any
    num_intents: Any
    intent_commitment_steps: Any
    intent_null_prob: Any
    defense_intent_null_prob: Any
    intent_visible_to_defense_prob: Any
    enable_rebounds: Any
    rebound_target_probs: Any
    rebound_target_temperature: Any
    rebound_target_uniform_mix: Any
    rebound_winner_distance_weight: Any
    rebound_basket_position_weight: Any
    rebound_winner_temperature: Any
    rebound_skill_std: Any
    rebound_skill_sampling_mode: Any
    rebound_skill_high: Any
    rebound_skill_low: Any
    rebound_skill_weight: Any
    rebound_contest_mode: Any
    rebound_contest_radius: Any
    rebound_counterfactual_positioning_enabled: Any
    rebound_obs_top_n_targets: Any
    offensive_rebound_shot_clock_reset: Any
    rebound_terminal_reward_mode: Any
    enable_rebound_reward_redistribution: Any
    offensive_rebound_reward_advance: Any
    rebound_reward_once_per_possession: Any
    enable_multi_possession: Any
    multi_possession_limit: Any
    # Zero means derive the effective paired-overtime cap from the episode's
    # per-team regulation possession limit.
    multi_possession_overtime_round_cap: Any
    multi_possession_reward_mode: Any
    score_potential_scale: Any
    game_winner_reward: Any
    episode_end_mode: Any
    game_clock_seconds: Any
    overtime_seconds: Any
    game_clock_max_total_steps: Any
    multi_possession_aux_rewards_enabled: Any
    multi_possession_schema_version: Any
    # When disabled, dead-ball restarts hand the ball directly to a uniformly
    # sampled member of the receiving team instead of beginning an inbound.
    multi_possession_use_inbounds: Any
    made_basket_restart_mode: Any
    inbound_position: Any
    technical_inbound_positions: Any
    inbound_deadline_steps: Any
    check_position: Any
    check_candidate_mask: Any
    check_anchor_position: Any
    random_check_location: Any
    check_clearance: Any
    require_all_offense_clear: Any
    check_deadline_steps: Any
    check_setup_steps: Any

    contested_shooting_enabled: Any
    contested_shooting_skill_mean: Any
    contested_shooting_skill_std: Any
    contested_shooting_effect_weight: Any
    rim_protection_enabled: Any
    rim_protection_beta_alpha: Any
    rim_protection_beta_beta: Any
    rim_protection_block_distribution_max: Any
    rim_protection_skill_block_reference: Any
    rim_protection_block_base: Any
    rim_protection_block_effect_weight: Any
    rim_protection_contest_base: Any
    rim_protection_contest_effect_weight: Any

    league_pool: Any = None
    league_team_probability: Any = None
    roster_pfsp_probabilities: Any = None
    roster_update: Any = None


class KernelState(NamedTuple):
    positions: Any
    ball_holder: Any
    shot_clock: Any
    step_count: Any
    episode_ended: Any
    pressure_exposure: Any
    offense_lane_steps: Any
    defense_lane_steps: Any
    cached_phi: Any
    offense_score: Any
    defense_score: Any
    assist_active: Any
    assist_passer: Any
    assist_recipient: Any
    assist_expires_at: Any
    intent_index: Any
    intent_active: Any
    intent_age: Any
    intent_commitment_remaining: Any
    intent_visible_to_defense: Any
    defense_intent_index: Any
    defense_intent_active: Any
    defense_intent_age: Any
    defense_intent_commitment_remaining: Any
    layup_pct: Any
    three_pt_pct: Any
    dunk_pct: Any
    rebound_skill: Any
    rebound_skill_specialist: Any
    pressure_skill: Any
    steal_skill: Any
    ball_handling_skill: Any
    passing_skill: Any
    shot_contest_skill: Any
    rebound_reward_advance_paid: Any
    # Team A/B are stable roster identities.  Offense is dynamic per
    # possession, so it deliberately does not reuse the legacy static role
    # encoding above.
    offense_team: Any
    starting_offense_team: Any
    # `multi_possession_limit` is a per-team quota.  Keep explicit stable-team
    # counts so an episode configured for 25 possessions does not terminate
    # after only 25 combined possessions (roughly 12 per team).
    team_a_completed_possessions: Any
    team_b_completed_possessions: Any
    # Legacy/aggregate counter: total completed possessions across both teams.
    completed_possessions: Any
    # Episode-scoped copies keep curriculum changes from altering games that
    # were already in progress when a new training update began.
    episode_possession_limit: Any
    episode_overtime_round_cap: Any
    # Overtime is made of fair two-possession rounds. Zero means regulation.
    overtime_round: Any
    overtime_possessions_completed: Any
    overtime_starting_team: Any
    # Timed-game state. ``overtime_round == 0`` denotes regulation.
    episode_end_mode: Any
    game_clock_remaining: Any
    elapsed_game_clock_seconds: Any
    period_elapsed_game_clock_seconds: Any
    possession_game_clock_seconds: Any
    episode_overtime_seed: Any
    overtime_pair_inversion: Any
    episode_truncated: Any
    truncation_reason: Any
    # Counts only LIVE action ticks in the current possession. Dead-ball
    # inbound ticks are intentionally excluded.
    live_possession_steps: Any
    game_phase: Any
    team_a_score: Any
    team_b_score: Any
    # Dead-ball inbound and live-possession clearance state.
    inbound_team: Any
    inbound_player: Any
    inbound_reason: Any
    inbound_steps_remaining: Any
    check_team: Any
    check_ball_position: Any
    # Retained as a zero-valued serialized field for pre-defense-only check
    # checkpoints. The current rule has no double-violation mechanic.
    check_double_violation_count: Any
    check_setup_steps_remaining: Any
    check_steps_remaining: Any
    check_steps_elapsed: Any
    clearance_achieved: Any
    offense_clearance: Any

    rim_protection_skill: Any = None
    contested_shooting_skill: Any = None
    roster_rng: Any = None
    roster_ids: Any = None
    roster_counts: Any = None
    roster_seen: Any = None
    roster_selection_probability: Any = None
    roster_assignment_update: Any = None


class StepBatchOutput(NamedTuple):
    state: KernelState
    rewards: Any
    done: Any
    pass_attempt: Any
    pass_passer: Any
    pass_receiver: Any
    completed_pass: Any
    assist: Any
    turnover: Any
    terminal_episode_steps: Any
    shot_attempt: Any
    shot_success: Any
    shot_shooter: Any
    shot_value: Any
    shot_expected_points: Any
    shot_distance: Any
    shot_type: Any
    shot_q: Any
    shot_r: Any
    potential_assist: Any
    assist_passer: Any
    turnover_player: Any
    turnover_reason: Any
    steal_player: Any
    offensive_three_seconds: Any
    defensive_lane_violation: Any
    defensive_lane_violation_player: Any
    rebound_attempt: Any
    offensive_rebound: Any
    defensive_rebound: Any
    rebound_target_cell: Any
    rebound_winner: Any
    rebound_counterfactual_advantages: Any
    rebound_counterfactual_mask: Any
    rebound_global_contest: Any
    shot_clock_reset_14: Any
    rebound_reward_advance: Any
    rebound_reward_settlement: Any
    phi_r_shape: Any
    phi_prev: Any
    phi_next: Any
    phi_beta: Any
    game_reward: Any
    winner_reward: Any
    auxiliary_reward: Any
    team_a_score_delta: Any
    team_b_score_delta: Any
    rebound_diagnostics: Any
    possession_ended: Any
    possession_end_reason: Any
    # The finished possession's live-action duration. Zero for non-boundary
    # steps and for a possession lost during an inbound before live play.
    completed_possession_live_steps: Any
    # Elapsed game-clock time includes check pickup and excludes setup/inbound.
    completed_possession_game_clock_seconds: Any
    clearance_event: Any
    clearance_elapsed_steps: Any
    turnover_before_clearance: Any
    check_opportunity: Any
    check_setup_opportunity: Any
    check_setup_step: Any
    check_pickup: Any
    check_violation: Any
    # Retained zero-valued rollout diagnostics preserve existing trace shapes.
    check_space_offense_violation: Any
    check_space_defense_violation: Any
    check_space_double_violation: Any
    check_space_random_resolution: Any
    check_pickup_steps: Any
    truncated: Any
    truncation_reason: Any

    shot_suppression_before_resistance: Any
    shot_suppression_after_resistance: Any
    shot_blocked: Any
    shot_blocker: Any
    shot_is_finish: Any
    shot_contested: Any
    shot_open_probability: Any
    shot_conditional_probability: Any
    shot_block_probability: Any
    shot_perimeter_contest_candidates: Any = None
    shot_rim_contest_candidates: Any = None


class ReboundDiagnosticTotals(NamedTuple):
    attempts: Any
    eligible_players: Any
    eligible_offense_players: Any
    eligible_defense_players: Any
    eligible_skill: Any
    eligible_offense_skill: Any
    eligible_defense_skill: Any
    offense_target_logit: Any
    defense_target_logit: Any
    offense_basket_logit: Any
    defense_basket_logit: Any
    offense_skill_logit: Any
    defense_skill_logit: Any
    offense_total_logit: Any
    defense_total_logit: Any
    winner_prob_attempts: Any
    offense_winner_prob: Any
    defense_winner_prob: Any
    local_offense_only: Any
    local_defense_only: Any


def zero_rebound_diagnostic_totals_like(value, jnp) -> ReboundDiagnosticTotals:
    zero = jnp.zeros_like(value, dtype=jnp.float32)
    return ReboundDiagnosticTotals(*([zero] * len(ReboundDiagnosticTotals._fields)))


def build_rebound_diagnostics(
    *,
    rebound_active,
    role_encoding,
    rebound_skill,
    rebound_distances,
    basket_position_penalty,
    distance_weight,
    basket_weight,
    skill_weight,
    temperature,
    global_winner_logits,
    winner_logits,
    use_local_contest,
    local_eligible,
    participant_mask,
    jax,
    jnp,
) -> ReboundDiagnosticTotals:
    active = rebound_active.astype(jnp.float32)
    offense_mask = role_encoding > 0.0
    defense_mask = ~offense_mask
    eligible = jnp.where(
        use_local_contest,
        local_eligible,
        participant_mask.astype(jnp.bool_),
    )
    eligible_offense = eligible & offense_mask
    eligible_defense = eligible & defense_mask
    eligible_float = eligible.astype(jnp.float32)
    eligible_offense_float = eligible_offense.astype(jnp.float32)
    eligible_defense_float = eligible_defense.astype(jnp.float32)
    target_logit = (-distance_weight * rebound_distances.astype(jnp.float32)) / temperature
    basket_logit = (-basket_weight * basket_position_penalty.astype(jnp.float32)) / temperature
    skill_logit = (
        distance_weight
        * skill_weight
        * rebound_skill.astype(jnp.float32)
    ) / temperature
    winner_probs = jax.nn.softmax(winner_logits)
    return ReboundDiagnosticTotals(
        attempts=active,
        eligible_players=active * jnp.sum(eligible_float),
        eligible_offense_players=active * jnp.sum(eligible_offense_float),
        eligible_defense_players=active * jnp.sum(eligible_defense_float),
        eligible_skill=active * jnp.sum(rebound_skill.astype(jnp.float32) * eligible_float),
        eligible_offense_skill=active * jnp.sum(rebound_skill.astype(jnp.float32) * eligible_offense_float),
        eligible_defense_skill=active * jnp.sum(rebound_skill.astype(jnp.float32) * eligible_defense_float),
        offense_target_logit=active * jnp.sum(target_logit * eligible_offense_float),
        defense_target_logit=active * jnp.sum(target_logit * eligible_defense_float),
        offense_basket_logit=active * jnp.sum(basket_logit * eligible_offense_float),
        defense_basket_logit=active * jnp.sum(basket_logit * eligible_defense_float),
        offense_skill_logit=active * jnp.sum(skill_logit * eligible_offense_float),
        defense_skill_logit=active * jnp.sum(skill_logit * eligible_defense_float),
        offense_total_logit=active * jnp.sum(global_winner_logits * eligible_offense_float),
        defense_total_logit=active * jnp.sum(global_winner_logits * eligible_defense_float),
        winner_prob_attempts=active,
        offense_winner_prob=active * jnp.sum(winner_probs * offense_mask.astype(jnp.float32)),
        defense_winner_prob=active * jnp.sum(winner_probs * defense_mask.astype(jnp.float32)),
        local_offense_only=active * (use_local_contest & (jnp.sum(eligible_offense_float) > 0.0) & (jnp.sum(eligible_defense_float) <= 0.0)).astype(jnp.float32),
        local_defense_only=active * (use_local_contest & (jnp.sum(eligible_defense_float) > 0.0) & (jnp.sum(eligible_offense_float) <= 0.0)).astype(jnp.float32),
    )


def _player_skill_arrays(env) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    layup = np.full(env.n_players, float(env.layup_pct), dtype=np.float32)
    three = np.full(env.n_players, float(env.three_pt_pct), dtype=np.float32)
    dunk = np.full(env.n_players, float(env.dunk_pct), dtype=np.float32)
    layup[np.asarray(env.offense_ids, dtype=np.int32)] = np.asarray(
        env.offense_layup_pct_by_player,
        dtype=np.float32,
    )
    three[np.asarray(env.offense_ids, dtype=np.int32)] = np.asarray(
        env.offense_three_pt_pct_by_player,
        dtype=np.float32,
    )
    dunk[np.asarray(env.offense_ids, dtype=np.int32)] = np.asarray(
        env.offense_dunk_pct_by_player,
        dtype=np.float32,
    )
    return layup, three, dunk


def _player_rebound_skill_array(env) -> np.ndarray:
    raw = (
        getattr(env, "rebound_skill_by_player", None)
        or getattr(env, "_rebound_skill_by_player", None)
        or getattr(env, "player_rebound_skills", None)
    )
    if raw is None:
        return np.zeros(env.n_players, dtype=np.float32)
    if isinstance(raw, dict):
        out = np.zeros(env.n_players, dtype=np.float32)
        for pid, value in raw.items():
            try:
                idx = int(pid)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < env.n_players:
                out[idx] = float(value)
        return out
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    out = np.zeros(env.n_players, dtype=np.float32)
    count = min(env.n_players, int(arr.shape[0]))
    if count:
        out[:count] = arr[:count]
    return out


def _player_rebound_skill_specialist_array(env) -> np.ndarray:
    raw = (
        getattr(env, "rebound_skill_specialist_by_player", None)
        or getattr(env, "_rebound_skill_specialist_by_player", None)
        or getattr(env, "player_rebound_skill_specialists", None)
    )
    if raw is None:
        return np.zeros(env.n_players, dtype=np.float32)
    if isinstance(raw, dict):
        out = np.zeros(env.n_players, dtype=np.float32)
        for pid, value in raw.items():
            try:
                idx = int(pid)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < env.n_players:
                out[idx] = 1.0 if bool(value) else 0.0
        return out
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    out = np.zeros(env.n_players, dtype=np.float32)
    count = min(env.n_players, int(arr.shape[0]))
    if count:
        out[:count] = (arr[:count] > 0.0).astype(np.float32)
    return out


def _player_episode_skill_array(env, name: str, default: float = 0.0) -> np.ndarray:
    raw = getattr(env, f"{name}_by_player", None)
    if raw is None:
        raw = getattr(env, f"player_{name}s", None)
    if raw is None:
        return np.full(env.n_players, float(default), dtype=np.float32)
    if isinstance(raw, dict):
        out = np.full(env.n_players, float(default), dtype=np.float32)
        for pid, value in raw.items():
            try:
                idx = int(pid)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < env.n_players:
                out[idx] = float(value)
        return out
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    out = np.full(env.n_players, float(default), dtype=np.float32)
    count = min(env.n_players, int(arr.shape[0]))
    if count:
        out[:count] = arr[:count]
    return out


def _lane_step_arrays(env) -> tuple[np.ndarray, np.ndarray]:
    offense = np.zeros(env.n_players, dtype=np.float32)
    defense = np.zeros(env.n_players, dtype=np.float32)
    for pid in range(env.n_players):
        offense[pid] = float(getattr(env, "_offensive_lane_steps", {}).get(pid, 0))
        defense[pid] = float(getattr(env, "_defender_in_key_steps", {}).get(pid, 0))
    return offense, defense


def snapshot_state_from_env(env) -> dict[str, np.ndarray | int]:
    layup, three, dunk = _player_skill_arrays(env)
    rebound_skill = _player_rebound_skill_array(env)
    rebound_skill_specialist = _player_rebound_skill_specialist_array(env)
    pressure_skill = _player_episode_skill_array(env, "pressure_skill", getattr(env, "pressure_skill_mean", 0.0))
    steal_skill = _player_episode_skill_array(env, "steal_skill", getattr(env, "steal_skill_mean", 0.0))
    ball_handling_skill = _player_episode_skill_array(env, "ball_handling_skill", getattr(env, "ball_handling_skill_mean", 0.0))
    passing_skill = _player_episode_skill_array(env, "passing_skill", getattr(env, "passing_skill_mean", 0.0))
    shot_contest_skill = _player_episode_skill_array(
        env,
        "shot_contest_skill",
        getattr(env, "shot_contest_skill_mean", 0.0),
    )
    offense_lane_steps, defense_lane_steps = _lane_step_arrays(env)
    assist_candidate = getattr(env, "_assist_candidate", None)
    episode_possession_limit = max(
        1,
        int(getattr(env, "multi_possession_limit", 25)),
    )
    configured_overtime_cap = max(
        0,
        int(getattr(env, "multi_possession_overtime_round_cap", 0)),
    )
    episode_overtime_round_cap = (
        configured_overtime_cap
        if configured_overtime_cap > 0
        else episode_possession_limit
    )
    return {
        "positions": np.asarray(env.positions, dtype=np.int32).copy(),
        "ball_holder": int(env.ball_holder) if env.ball_holder is not None else -1,
        "shot_clock": int(env.shot_clock),
        "step_count": int(getattr(env, "step_count", 0)),
        "episode_ended": 1 if bool(getattr(env, "episode_ended", False)) else 0,
        "pressure_exposure": float(getattr(env, "pressure_exposure", 0.0)),
        "offense_lane_steps": offense_lane_steps,
        "defense_lane_steps": defense_lane_steps,
        "cached_phi": float(getattr(env, "_cached_phi", 0.0) or 0.0),
        "offense_score": float(getattr(env, "offense_score", 0.0)),
        "defense_score": float(getattr(env, "defense_score", 0.0)),
        "assist_active": 1 if assist_candidate is not None else 0,
        "assist_passer": int(assist_candidate.get("passer_id", -1)) if assist_candidate is not None else -1,
        "assist_recipient": int(assist_candidate.get("recipient_id", -1)) if assist_candidate is not None else -1,
        "assist_expires_at": int(assist_candidate.get("expires_at_step", -1)) if assist_candidate is not None else -1,
        "intent_index": int(getattr(env, "intent_index", 0)),
        "intent_active": 1 if bool(getattr(env, "intent_active", False)) else 0,
        "intent_age": int(getattr(env, "intent_age", 0)),
        "intent_commitment_remaining": int(getattr(env, "intent_commitment_remaining", 0)),
        "intent_visible_to_defense": 1 if bool(getattr(env, "_intent_visible_to_defense", False)) else 0,
        "defense_intent_index": int(getattr(env, "defense_intent_index", 0)),
        "defense_intent_active": 1 if bool(getattr(env, "defense_intent_active", False)) else 0,
        "defense_intent_age": int(getattr(env, "defense_intent_age", 0)),
        "defense_intent_commitment_remaining": int(
            getattr(env, "defense_intent_commitment_remaining", 0)
        ),
        "layup_pct": layup,
        "three_pt_pct": three,
        "rebound_reward_advance_paid": float(
            getattr(env, "_rebound_reward_advance_paid", 0.0) or 0.0
        ),
        "dunk_pct": dunk,
        "rebound_skill": rebound_skill,
        "rebound_skill_specialist": rebound_skill_specialist,
        "pressure_skill": pressure_skill,
        "steal_skill": steal_skill,
        "ball_handling_skill": ball_handling_skill,
        "passing_skill": passing_skill,
        "shot_contest_skill": shot_contest_skill,
        "rim_protection_skill": _player_episode_skill_array(env, "rim_protection_skill", 0.0),
        "contested_shooting_skill": _player_episode_skill_array(env, "contested_shooting_skill", 0.0),
        "offense_team": TEAM_A,
        "starting_offense_team": TEAM_A,
        "team_a_completed_possessions": 0,
        "team_b_completed_possessions": 0,
        "completed_possessions": 0,
        "episode_possession_limit": episode_possession_limit,
        "episode_overtime_round_cap": episode_overtime_round_cap,
        "overtime_round": 0,
        "overtime_possessions_completed": 0,
        "overtime_starting_team": -1,
        "episode_end_mode": EPISODE_END_MODE_IDS.get(
            str(getattr(env, "episode_end_mode", "possessions") or "possessions")
            .strip()
            .lower(),
            EPISODE_END_POSSESSIONS,
        ),
        "game_clock_remaining": int(getattr(env, "game_clock_remaining", 0)),
        "elapsed_game_clock_seconds": int(
            getattr(env, "elapsed_game_clock_seconds", 0)
        ),
        "period_elapsed_game_clock_seconds": int(
            getattr(env, "period_elapsed_game_clock_seconds", 0)
        ),
        "possession_game_clock_seconds": int(
            getattr(env, "possession_game_clock_seconds", 0)
        ),
        "episode_overtime_seed": np.asarray(
            getattr(env, "episode_overtime_seed", (0, 0)), dtype=np.uint32
        ),
        "overtime_pair_inversion": int(
            getattr(env, "overtime_pair_inversion", 0)
        ),
        "episode_truncated": int(bool(getattr(env, "episode_truncated", False))),
        "truncation_reason": int(getattr(env, "truncation_reason", 0)),
        "live_possession_steps": 0,
        "game_phase": GAME_PHASE_LIVE,
        "team_a_score": float(getattr(env, "offense_score", 0.0)),
        "team_b_score": float(getattr(env, "defense_score", 0.0)),
        "inbound_team": -1,
        "inbound_player": -1,
        "inbound_reason": POSSESSION_END_NONE,
        "inbound_steps_remaining": 0,
        "check_team": -1,
        "check_ball_position": np.asarray(
            getattr(env, "check_ball_position", (0, 0)), dtype=np.int32
        ),
        "check_double_violation_count": 0,
        "check_setup_steps_remaining": 0,
        "check_steps_remaining": 0,
        "check_steps_elapsed": 0,
        "clearance_achieved": 1,
    }


def stack_state_snapshots(
    snapshots: Sequence[dict[str, np.ndarray | int]],
    xp,
) -> KernelState:
    return KernelState(
        roster_selection_probability=xp.zeros((len(snapshots),), dtype=xp.float32),
        roster_assignment_update=xp.zeros((len(snapshots),), dtype=xp.int32),
        roster_rng=xp.zeros((len(snapshots), 2), dtype=xp.uint32),
        roster_ids=xp.full((len(snapshots), 2), -1, dtype=xp.int32),
        roster_counts=xp.zeros((len(snapshots), 3), dtype=xp.int32),
        roster_seen=xp.zeros((len(snapshots), 0), dtype=xp.bool_),
        contested_shooting_skill=xp.asarray(np.stack([item.get("contested_shooting_skill", np.zeros_like(item["dunk_pct"])) for item in snapshots]), dtype=xp.float32),
        rim_protection_skill=xp.asarray(np.stack([item.get("rim_protection_skill", np.zeros_like(item["dunk_pct"])) for item in snapshots]), dtype=xp.float32),
        positions=xp.asarray(
            np.stack([np.asarray(item["positions"], dtype=np.int32) for item in snapshots], axis=0),
            dtype=xp.int32,
        ),
        ball_holder=xp.asarray(
            np.asarray([int(item["ball_holder"]) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        shot_clock=xp.asarray(
            np.asarray([int(item["shot_clock"]) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        step_count=xp.asarray(
            np.asarray([int(item["step_count"]) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        episode_ended=xp.asarray(
            np.asarray([int(item["episode_ended"]) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
        pressure_exposure=xp.asarray(
            np.asarray([float(item["pressure_exposure"]) for item in snapshots], dtype=np.float32),
            dtype=xp.float32,
        ),
        offense_lane_steps=xp.asarray(
            np.stack(
                [np.asarray(item["offense_lane_steps"], dtype=np.float32) for item in snapshots],
                axis=0,
            ),
            dtype=xp.float32,
        ),
        defense_lane_steps=xp.asarray(
            np.stack(
                [np.asarray(item["defense_lane_steps"], dtype=np.float32) for item in snapshots],
                axis=0,
            ),
            dtype=xp.float32,
        ),
        cached_phi=xp.asarray(
            np.asarray([float(item["cached_phi"]) for item in snapshots], dtype=np.float32),
            dtype=xp.float32,
        ),
        offense_score=xp.asarray(
            np.asarray([float(item["offense_score"]) for item in snapshots], dtype=np.float32),
            dtype=xp.float32,
        ),
        defense_score=xp.asarray(
            np.asarray([float(item["defense_score"]) for item in snapshots], dtype=np.float32),
            dtype=xp.float32,
        ),
        assist_active=xp.asarray(
            np.asarray([int(item["assist_active"]) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
        assist_passer=xp.asarray(
            np.asarray([int(item["assist_passer"]) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        assist_recipient=xp.asarray(
            np.asarray([int(item["assist_recipient"]) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        assist_expires_at=xp.asarray(
            np.asarray([int(item["assist_expires_at"]) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        intent_index=xp.asarray(
            np.asarray([int(item.get("intent_index", 0)) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        intent_active=xp.asarray(
            np.asarray([int(item.get("intent_active", 0)) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
        intent_age=xp.asarray(
            np.asarray([int(item.get("intent_age", 0)) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        intent_commitment_remaining=xp.asarray(
            np.asarray(
                [int(item.get("intent_commitment_remaining", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        intent_visible_to_defense=xp.asarray(
            np.asarray([int(item.get("intent_visible_to_defense", 0)) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
        defense_intent_index=xp.asarray(
            np.asarray([int(item.get("defense_intent_index", 0)) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        defense_intent_active=xp.asarray(
            np.asarray([int(item.get("defense_intent_active", 0)) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
        defense_intent_age=xp.asarray(
            np.asarray([int(item.get("defense_intent_age", 0)) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        defense_intent_commitment_remaining=xp.asarray(
            np.asarray(
                [int(item.get("defense_intent_commitment_remaining", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        layup_pct=xp.asarray(
            np.stack([np.asarray(item["layup_pct"], dtype=np.float32) for item in snapshots], axis=0),
            dtype=xp.float32,
        ),
        three_pt_pct=xp.asarray(
            np.stack([np.asarray(item["three_pt_pct"], dtype=np.float32) for item in snapshots], axis=0),
            dtype=xp.float32,
        ),
        dunk_pct=xp.asarray(
            np.stack([np.asarray(item["dunk_pct"], dtype=np.float32) for item in snapshots], axis=0),
            dtype=xp.float32,
        ),
        rebound_skill=xp.asarray(
            np.stack(
                [
                    np.asarray(
                        item.get("rebound_skill", np.zeros_like(item["dunk_pct"])),
                        dtype=np.float32,
                    )
                    for item in snapshots
                ],
                axis=0,
            ),
            dtype=xp.float32,
        ),
        rebound_skill_specialist=xp.asarray(
            np.stack(
                [
                    np.asarray(
                        item.get("rebound_skill_specialist", np.zeros_like(item["dunk_pct"])),
                        dtype=np.float32,
                    )
                    for item in snapshots
                ],
                axis=0,
            ),
            dtype=xp.float32,
        ),
        pressure_skill=xp.asarray(
            np.stack([np.asarray(item.get("pressure_skill", np.zeros_like(item["dunk_pct"])), dtype=np.float32) for item in snapshots], axis=0),
            dtype=xp.float32,
        ),
        steal_skill=xp.asarray(
            np.stack([np.asarray(item.get("steal_skill", np.zeros_like(item["dunk_pct"])), dtype=np.float32) for item in snapshots], axis=0),
            dtype=xp.float32,
        ),
        ball_handling_skill=xp.asarray(
            np.stack([np.asarray(item.get("ball_handling_skill", np.zeros_like(item["dunk_pct"])), dtype=np.float32) for item in snapshots], axis=0),
            dtype=xp.float32,
        ),
        passing_skill=xp.asarray(
            np.stack([np.asarray(item.get("passing_skill", np.zeros_like(item["dunk_pct"])), dtype=np.float32) for item in snapshots], axis=0),
            dtype=xp.float32,
        ),
        shot_contest_skill=xp.asarray(
            np.stack([np.asarray(item.get("shot_contest_skill", np.zeros_like(item["dunk_pct"])), dtype=np.float32) for item in snapshots], axis=0),
            dtype=xp.float32,
        ),
        rebound_reward_advance_paid=xp.asarray(
            np.asarray(
                [float(item.get("rebound_reward_advance_paid", 0.0)) for item in snapshots],
                dtype=np.float32,
            ),
            dtype=xp.float32,
        ),
        offense_team=xp.asarray(
            np.asarray([int(item.get("offense_team", TEAM_A)) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
        starting_offense_team=xp.asarray(
            np.asarray([int(item.get("starting_offense_team", TEAM_A)) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
        team_a_completed_possessions=xp.asarray(
            np.asarray(
                [int(item.get("team_a_completed_possessions", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        team_b_completed_possessions=xp.asarray(
            np.asarray(
                [int(item.get("team_b_completed_possessions", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        completed_possessions=xp.asarray(
            np.asarray([int(item.get("completed_possessions", 0)) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        episode_possession_limit=xp.asarray(
            np.asarray(
                [int(item.get("episode_possession_limit", 25)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        episode_overtime_round_cap=xp.asarray(
            np.asarray(
                [
                    int(
                        item.get(
                            "episode_overtime_round_cap",
                            item.get("episode_possession_limit", 25),
                        )
                    )
                    for item in snapshots
                ],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        overtime_round=xp.asarray(
            np.asarray([int(item.get("overtime_round", 0)) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        overtime_possessions_completed=xp.asarray(
            np.asarray(
                [int(item.get("overtime_possessions_completed", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        overtime_starting_team=xp.asarray(
            np.asarray(
                [int(item.get("overtime_starting_team", -1)) for item in snapshots],
                dtype=np.int8,
            ),
            dtype=xp.int8,
        ),
        episode_end_mode=xp.asarray(
            np.asarray(
                [
                    int(item.get("episode_end_mode", EPISODE_END_POSSESSIONS))
                    for item in snapshots
                ],
                dtype=np.int8,
            ),
            dtype=xp.int8,
        ),
        game_clock_remaining=xp.asarray(
            np.asarray(
                [int(item.get("game_clock_remaining", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        elapsed_game_clock_seconds=xp.asarray(
            np.asarray(
                [
                    int(item.get("elapsed_game_clock_seconds", 0))
                    for item in snapshots
                ],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        period_elapsed_game_clock_seconds=xp.asarray(
            np.asarray(
                [
                    int(item.get("period_elapsed_game_clock_seconds", 0))
                    for item in snapshots
                ],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        possession_game_clock_seconds=xp.asarray(
            np.asarray(
                [
                    int(item.get("possession_game_clock_seconds", 0))
                    for item in snapshots
                ],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        episode_overtime_seed=xp.asarray(
            np.stack(
                [
                    np.asarray(
                        item.get("episode_overtime_seed", (0, 0)),
                        dtype=np.uint32,
                    )
                    for item in snapshots
                ],
                axis=0,
            ),
            dtype=xp.uint32,
        ),
        overtime_pair_inversion=xp.asarray(
            np.asarray(
                [int(item.get("overtime_pair_inversion", 0)) for item in snapshots],
                dtype=np.int8,
            ),
            dtype=xp.int8,
        ),
        episode_truncated=xp.asarray(
            np.asarray(
                [int(item.get("episode_truncated", 0)) for item in snapshots],
                dtype=np.int8,
            ),
            dtype=xp.int8,
        ),
        truncation_reason=xp.asarray(
            np.asarray(
                [int(item.get("truncation_reason", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        live_possession_steps=xp.asarray(
            np.asarray([int(item.get("live_possession_steps", 0)) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        game_phase=xp.asarray(
            np.asarray([int(item.get("game_phase", GAME_PHASE_LIVE)) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
        team_a_score=xp.asarray(
            np.asarray([float(item.get("team_a_score", item["offense_score"])) for item in snapshots], dtype=np.float32),
            dtype=xp.float32,
        ),
        team_b_score=xp.asarray(
            np.asarray([float(item.get("team_b_score", item["defense_score"])) for item in snapshots], dtype=np.float32),
            dtype=xp.float32,
        ),
        inbound_team=xp.asarray(
            np.asarray([int(item.get("inbound_team", -1)) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
        inbound_player=xp.asarray(
            np.asarray([int(item.get("inbound_player", -1)) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        inbound_reason=xp.asarray(
            np.asarray([int(item.get("inbound_reason", POSSESSION_END_NONE)) for item in snapshots], dtype=np.int32),
            dtype=xp.int32,
        ),
        inbound_steps_remaining=xp.asarray(
            np.asarray(
                [int(item.get("inbound_steps_remaining", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        check_team=xp.asarray(
            np.asarray([int(item.get("check_team", -1)) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
        check_ball_position=xp.asarray(
            np.stack(
                [
                    np.asarray(item.get("check_ball_position", (0, 0)), dtype=np.int32)
                    for item in snapshots
                ],
                axis=0,
            ),
            dtype=xp.int32,
        ),
        check_double_violation_count=xp.asarray(
            np.asarray(
                [int(item.get("check_double_violation_count", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        check_setup_steps_remaining=xp.asarray(
            np.asarray(
                [int(item.get("check_setup_steps_remaining", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        check_steps_remaining=xp.asarray(
            np.asarray(
                [int(item.get("check_steps_remaining", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        check_steps_elapsed=xp.asarray(
            np.asarray(
                [int(item.get("check_steps_elapsed", 0)) for item in snapshots],
                dtype=np.int32,
            ),
            dtype=xp.int32,
        ),
        offense_clearance=xp.asarray(
            np.stack(
                [
                    np.asarray(
                        item.get("offense_clearance", np.zeros(len(item["positions"]))),
                        dtype=np.int8,
                    )
                    for item in snapshots
                ]
            ),
            dtype=xp.int8,
        ),
        clearance_achieved=xp.asarray(
            np.asarray([int(item.get("clearance_achieved", 1)) for item in snapshots], dtype=np.int8),
            dtype=xp.int8,
        ),
    )



def _compiled_rebound_target_probs(env, cells: list[tuple[int, int]]) -> np.ndarray:
    """Pre-expand fitted rebound target tables into JAX cell order.

    Runtime JAX code only indexes this dense array; all Python artifact loading,
    canonical reflection, and shot-type dispatch happens here.
    """
    n_cells = len(cells)
    fallback = np.zeros((4, n_cells, n_cells), dtype=np.float32)
    basket_idx = 0
    try:
        basket_idx = cells.index(tuple(int(v) for v in env.basket_position))
    except ValueError:
        basket_idx = 0
    fallback[:, :, basket_idx] = 1.0

    if not bool(getattr(env, "enable_rebounds", False)):
        return fallback
    model_dir = str(getattr(env, "rebound_table_model_dir", "") or "").strip()
    if not model_dir:
        raise ValueError("enable_rebounds=True requires rebound_table_model_dir.")
    if not Path(model_dir).exists():
        raise FileNotFoundError(f"Missing rebound table model dir: {model_dir}")

    try:
        from analytics.rebound_sim.model import CourtSpec, build_court
        from analytics.rebound_sim.table_model import FittedReboundTableModel
    except Exception as exc:  # pragma: no cover - import errors should be explicit in training setup
        raise RuntimeError("Unable to import fitted rebound table helpers for JAX rebounds.") from exc

    court = build_court(
        CourtSpec(
            rows=int(env.court_height),
            cols=int(env.court_width),
            basket_col=0,
            basket_row=int(env.court_height) // 2,
            three_point_distance=float(env.three_point_distance),
            three_point_short_distance=float(getattr(env, "three_point_short_distance", 3.0)),
        )
    )
    if tuple(court.cells) != tuple(cells):
        court_index_by_cell = {tuple(cell): idx for idx, cell in enumerate(court.cells)}
        jax_to_court = np.asarray([court_index_by_cell[tuple(cell)] for cell in cells], dtype=np.int32)
    else:
        jax_to_court = np.arange(n_cells, dtype=np.int32)

    model = FittedReboundTableModel.load(model_dir, court=court)
    dense = np.zeros((4, n_cells, n_cells), dtype=np.float32)
    row_counts = np.zeros((4, n_cells), dtype=np.int32)
    basket_distances = _hex_distance(np.asarray(cells), np.asarray(env.basket_position), np)
    layup_neighbor_rows = []
    for jax_shot_idx in range(n_cells):
        court_shot_idx = int(jax_to_court[jax_shot_idx])
        shot_type_name = model.shot_type_for_shot(court, court_shot_idx)
        if shot_type_name == "jumper":
            jax_type = SHOT_TYPE_THREE if bool(court.three_point_mask[court_shot_idx]) else SHOT_TYPE_TWO
        else:
            jax_type = int(REBOUND_SHOT_TYPE_TO_JAX.get(shot_type_name, SHOT_TYPE_TWO))
        probs_court = np.asarray(model.target_probabilities(court, court_shot_idx), dtype=np.float64)
        probs_jax = probs_court[jax_to_court]
        total = float(np.sum(probs_jax))
        if not np.isfinite(total) or total <= 0.0:
            probs_jax = fallback[jax_type, jax_shot_idx]
        else:
            probs_jax = probs_jax / total
        dense[jax_type, jax_shot_idx, :] = probs_jax.astype(np.float32)
        row_counts[jax_type, jax_shot_idx] = 1
        if basket_distances[jax_shot_idx] == 1:
            # Every legal distance-one cell uses layup_pct. Keep its fitted
            # geometry (including finger rolls) and already-reflected targets.
            layup_neighbor_rows.append(probs_jax)

    for shot_type in range(1, 4):
        missing = row_counts[shot_type] == 0
        dense[shot_type, missing, :] = fallback[shot_type, missing, :]
    dense[SHOT_TYPE_NONE, :, :] = fallback[SHOT_TYPE_NONE, :, :]
    if bool(getattr(env, "prefer_higher_percentage_shot", False)):
        if not layup_neighbor_rows:
            raise ValueError("Under-basket layup rebounds require legal distance-one cells.")
        layup_mixture = np.mean(layup_neighbor_rows, axis=0)
        dense[SHOT_TYPE_TWO, basket_idx, :] = layup_mixture / layup_mixture.sum()
    return dense

def _compiled_start_template_arrays(env) -> dict[str, np.ndarray | float | bool]:
    n_players = int(env.n_players)
    fallback_holder = int(env.offense_ids[0]) if len(env.offense_ids) else 0
    fallback = {
        "enabled": False,
        "prob": 0.0,
        "positions": np.zeros((1, n_players, 2), dtype=np.int32),
        "ball_holders": np.full((1,), fallback_holder, dtype=np.int32),
        "shot_clocks": np.full((1,), -1, dtype=np.int32),
        "weights": np.ones((1,), dtype=np.float32),
        "entry_anchors": np.zeros((1, n_players, 2), dtype=np.int32),
        "entry_jitter_radii": np.zeros((1, n_players), dtype=np.int32),
        "entry_has_ball": np.zeros((1, n_players), dtype=np.int8),
    }

    # A multi-possession game samples the normal initial spawn exactly once.
    # Templates are intentionally unavailable there: subsequent restarts are
    # governed by the inbound state machine rather than a fresh formation.
    enabled = bool(getattr(env, "start_template_enabled", False)) and not bool(
        getattr(env, "enable_multi_possession", False)
    )
    library = getattr(env, "start_template_library", None)
    prob = float(np.clip(float(getattr(env, "start_template_prob", 0.0)), 0.0, 1.0))
    if not enabled or library is None or prob <= 0.0:
        return fallback

    jitter_scale = float(getattr(env, "start_template_jitter_scale", 1.0))
    mirror_prob = float(np.clip(float(getattr(env, "start_template_mirror_prob", 0.0)), 0.0, 1.0))
    strict = bool(getattr(env, "start_template_strict", False))
    positions: list[np.ndarray] = []
    ball_holders: list[int] = []
    shot_clocks: list[int] = []
    weights: list[float] = []
    entry_anchors: list[np.ndarray] = []
    entry_jitter_radii: list[np.ndarray] = []
    entry_has_ball: list[np.ndarray] = []
    valid_cells = list(
        getattr(env, "_valid_axial", ())
        or getattr(env, "_cell_index", {}).keys()
    )

    for template in list(library.get("templates", []) or []):
        template_weight = max(0.0, float(template.get("weight", 1.0)))
        if template_weight <= 0.0:
            continue
        mirrorable = bool(template.get("mirrorable", False))
        variants: list[tuple[bool, float]]
        if mirrorable and mirror_prob > 0.0:
            variants = [(False, template_weight * (1.0 - mirror_prob))]
            variants.append((True, template_weight * mirror_prob))
        else:
            variants = [(False, template_weight)]

        for mirror, variant_weight in variants:
            if variant_weight <= 0.0:
                continue
            try:
                resolved = resolve_start_template(
                    env,
                    template,
                    jitter_scale=jitter_scale,
                    mirror=mirror,
                )
            except Exception:
                if strict:
                    raise
                continue
            variant_anchors: list[tuple[int, int]] = []
            variant_jitter: list[int] = []
            variant_has_ball: list[int] = []
            try:
                for team_name in ("offense", "defense"):
                    for entry in list(template.get(team_name, []) or []):
                        anchor = _project_anchor_to_valid_cell(
                            env,
                            (int(entry["anchor"][0]), int(entry["anchor"][1])),
                            valid_cells=valid_cells,
                        )
                        if mirror and bool(template.get("mirrorable", False)):
                            anchor = _project_anchor_to_valid_cell(
                                env,
                                _mirror_anchor(env, anchor),
                                valid_cells=valid_cells,
                            )
                        variant_anchors.append((int(anchor[0]), int(anchor[1])))
                        variant_jitter.append(
                            max(
                                0,
                                int(
                                    round(
                                        float(entry.get("jitter_radius", 0))
                                        * max(0.0, jitter_scale)
                                    )
                                ),
                            )
                        )
                        variant_has_ball.append(1 if bool(entry.get("has_ball", False)) else 0)
            except Exception:
                if strict:
                    raise
                continue
            if len(variant_anchors) != n_players:
                if strict:
                    raise ValueError(
                        f"start template '{template.get('id', '')}' has {len(variant_anchors)} entries, expected {n_players}"
                    )
                continue
            positions.append(
                np.asarray(resolved["initial_positions"], dtype=np.int32).reshape(n_players, 2)
            )
            ball_holders.append(int(resolved.get("ball_holder", -1)))
            shot_clocks.append(int(resolved.get("shot_clock", -1)))
            weights.append(float(variant_weight))
            entry_anchors.append(np.asarray(variant_anchors, dtype=np.int32).reshape(n_players, 2))
            entry_jitter_radii.append(np.asarray(variant_jitter, dtype=np.int32).reshape(n_players))
            entry_has_ball.append(np.asarray(variant_has_ball, dtype=np.int8).reshape(n_players))

    if not positions:
        if strict:
            raise ValueError("start-template library did not produce any valid JAX reset candidates")
        return fallback

    weight_array = np.asarray(weights, dtype=np.float32)
    if float(np.sum(weight_array)) <= 0.0:
        weight_array = np.ones_like(weight_array, dtype=np.float32)
    return {
        "enabled": True,
        "prob": prob,
        "positions": np.stack(positions, axis=0).astype(np.int32, copy=False),
        "ball_holders": np.asarray(ball_holders, dtype=np.int32),
        "shot_clocks": np.asarray(shot_clocks, dtype=np.int32),
        "weights": weight_array,
        "entry_anchors": np.stack(entry_anchors, axis=0).astype(np.int32, copy=False),
        "entry_jitter_radii": np.stack(entry_jitter_radii, axis=0).astype(np.int32, copy=False),
        "entry_has_ball": np.stack(entry_has_ball, axis=0).astype(np.int8, copy=False),
    }


def build_kernel_static_from_config(
    config: JaxEnvironmentConfig | Mapping[str, Any], xp
) -> KernelStatic:
    """Build JAX static state without constructing the legacy Gym environment."""
    if not isinstance(config, JaxEnvironmentConfig):
        config = JaxEnvironmentConfig.from_mapping(config)
    return _build_kernel_static_from_source(build_static_environment(config), xp)


def _build_kernel_static_from_source(env, xp) -> KernelStatic:
    episode_end_mode_name = str(
        getattr(env, "episode_end_mode", "possessions") or "possessions"
    ).strip().lower()
    if episode_end_mode_name not in EPISODE_END_MODE_IDS:
        raise ValueError("episode_end_mode must be 'possessions' or 'game_clock'.")
    if (
        episode_end_mode_name == "game_clock"
        and not bool(getattr(env, "enable_multi_possession", False))
    ):
        raise ValueError("game_clock episode mode requires enable_multi_possession.")
    game_clock_seconds = int(getattr(env, "game_clock_seconds", 300))
    overtime_seconds = int(getattr(env, "overtime_seconds", 120))
    game_clock_max_total_steps = int(
        getattr(env, "game_clock_max_total_steps", 10_000)
    )
    if game_clock_seconds < 1:
        raise ValueError("game_clock_seconds must be at least 1.")
    if overtime_seconds < 1:
        raise ValueError("overtime_seconds must be at least 1.")
    if game_clock_max_total_steps < 1:
        raise ValueError("game_clock_max_total_steps must be at least 1.")
    cells = sorted(env._move_mask_by_cell.keys())
    basket_position = np.asarray(env.basket_position, dtype=np.int32)
    basket_distance = np.asarray(
        [env._hex_distance(cell, env.basket_position) for cell in cells],
        dtype=np.int32,
    )
    cell_distance_matrix = np.asarray(
        [[env._hex_distance(src, dst) for dst in cells] for src in cells],
        dtype=np.int32,
    )
    non_basket_mask = np.asarray(
        [0 if np.array_equal(np.asarray(cell, dtype=np.int32), basket_position) else 1 for cell in cells],
        dtype=np.int8,
    )
    offense_min_spawn = max(0, int(getattr(env, "spawn_distance", 0)))
    defense_min_spawn = max(0, int(getattr(env, "spawn_distance", 0)) - 1)
    max_spawn_distance = getattr(env, "max_spawn_distance", None)
    max_spawn_enabled = max_spawn_distance is not None
    max_spawn_value = int(max_spawn_distance) if max_spawn_enabled else -1
    offense_spawn_candidate_mask = (
        (non_basket_mask == 1)
        & (basket_distance >= offense_min_spawn)
        & ((basket_distance <= max_spawn_value) if max_spawn_enabled else np.ones_like(basket_distance, dtype=bool))
    ).astype(np.int8)
    if int(np.sum(offense_spawn_candidate_mask)) < int(env.players_per_side):
        offense_spawn_candidate_mask = non_basket_mask.copy()
    move_masks = np.stack(
        [np.asarray(env._move_mask_by_cell[cell], dtype=np.int8) for cell in cells],
        axis=0,
    )
    # A boundary cell lacks at least one neighbor.  The small subset with at
    # most three legal exits represents the court's corner zones (including
    # the cells immediately adjacent to a geometric corner), which is more
    # useful for detecting baseline clustering than the two literal corners.
    neighbor_counts = np.sum(move_masks, axis=1)
    boundary_cell_mask = (neighbor_counts < len(env.hex_directions)).astype(np.int8)
    corner_cell_mask = (neighbor_counts <= 3).astype(np.int8)
    three_point_mask = np.asarray(
        [1 if cell in getattr(env, "_three_point_hexes", set()) else 0 for cell in cells],
        dtype=np.int8,
    )
    # Clearing is intentionally stricter than three-point shot eligibility.
    # Exclude the short corner/sideline segment and retain only cells behind
    # the full-radius curved arc.
    hoop_x, _ = env._axial_to_cartesian(*env.basket_position)
    radius_cart = float(env.three_point_distance) * math.sqrt(3.0)
    short_distance = getattr(env, "three_point_short_distance", None)
    short_band = (
        float(short_distance) * math.sqrt(3.0)
        if short_distance is not None
        else None
    )
    horizontal_reach = (
        math.sqrt(max(0.0, radius_cart**2 - short_band**2))
        if short_band is not None and short_band < radius_cart
        else 0.0
    )
    clearance_mask = np.asarray(
        [
            1
            if (
                three_point_mask[idx] == 1
                and (
                    short_band is None
                    or (env._axial_to_cartesian(*cell)[0] - hoop_x) >= horizontal_reach
                )
            )
            else 0
            for idx, cell in enumerate(cells)
        ],
        dtype=np.int8,
    )
    clearance_indices = np.flatnonzero(clearance_mask == 1)
    if clearance_indices.size == 0:
        raise ValueError("Check restart requires at least one curved-arc clearance cell.")
    _, hoop_y = env._axial_to_cartesian(*env.basket_position)
    check_idx = min(
        (int(idx) for idx in clearance_indices),
        key=lambda idx: (
            abs(float(env._axial_to_cartesian(*cells[idx])[1]) - float(hoop_y)),
            int(basket_distance[idx]),
            int(cells[idx][0]),
            int(cells[idx][1]),
        ),
    )
    check_position = np.asarray(cells[check_idx], dtype=np.int32)
    check_clearance = int(getattr(env, "check_clearance", 0))
    if check_clearance < 0:
        raise ValueError("check_clearance must be >= 0.")
    if check_clearance > 0 and int(getattr(env, "check_setup_steps", 0)) < 1:
        raise ValueError(
            "check_clearance requires at least one check_setup_steps tick."
        )
    check_candidate_mask = np.zeros(len(cells), dtype=np.int8)
    if check_clearance > 0:
        # A candidate needs the protected disk plus one full inbounds ring.
        # The dense cell-distance matrix lets us reject boundary locations
        # without relying on an implicit rectangular court margin.
        candidate_margin = check_clearance + 1
        expected_disk_cells = 1 + (3 * candidate_margin * (candidate_margin + 1))
        inbounds_disk_sizes = np.sum(
            cell_distance_matrix <= candidate_margin,
            axis=1,
        )
        check_candidate_mask = (
            (clearance_mask == 1)
            & (inbounds_disk_sizes == expected_disk_cells)
        ).astype(np.int8)
        if not np.any(check_candidate_mask):
            raise ValueError(
                "check_clearance leaves no eligible outside-arc pickup tile with "
                "the required inbounds boundary margin."
            )
    else:
        # Radius zero retains the legacy fixed check location.
        check_candidate_mask[check_idx] = 1
    # A deterministic nonzero-clearance check still needs a pickup tile whose
    # protected disk fits inbounds. Choose the eligible tile closest to the
    # legacy location, then use axial coordinates as a stable tie-breaker.
    check_anchor_idx = min(
        np.flatnonzero(check_candidate_mask).tolist(),
        key=lambda idx: (
            int(cell_distance_matrix[check_idx, idx]),
            int(cells[idx][0]),
            int(cells[idx][1]),
        ),
    )
    check_anchor_position = np.asarray(cells[check_anchor_idx], dtype=np.int32)
    offensive_lane_mask = np.asarray(
        [1 if cell in getattr(env, "offensive_lane_hexes", set()) else 0 for cell in cells],
        dtype=np.int8,
    )
    defensive_lane_mask = np.asarray(
        [1 if cell in getattr(env, "defensive_lane_hexes", set()) else 0 for cell in cells],
        dtype=np.int8,
    )
    player_is_offense = np.asarray(
        [1 if pid in env.offense_ids else 0 for pid in range(env.n_players)],
        dtype=np.int8,
    )
    if getattr(env, "training_team", Team.OFFENSE) == Team.DEFENSE:
        training_ids = np.asarray(env.defense_ids, dtype=np.int32)
        training_role_flag = -1.0
    else:
        training_ids = np.asarray(env.offense_ids, dtype=np.int32)
        training_role_flag = 1.0
    training_player_mask = np.zeros(env.n_players, dtype=np.float32)
    training_player_mask[training_ids] = 1.0
    role_encoding = np.where(player_is_offense == 1, 1.0, -1.0).astype(np.float32)
    opponent_mask = (player_is_offense[:, None] != player_is_offense[None, :]).astype(np.int8)
    pass_slot_mask = np.zeros((env.n_players, 6), dtype=np.int8)
    pass_target_ids = np.full((env.n_players, 6), -1, dtype=np.int32)
    for passer_id in range(env.n_players):
        if passer_id in env.offense_ids:
            teammates = [pid for pid in env.offense_ids if pid != passer_id]
        else:
            teammates = [pid for pid in env.defense_ids if pid != passer_id]
        teammates = sorted(int(pid) for pid in teammates)[:6]
        pass_slot_mask[passer_id, : len(teammates)] = 1
        pass_target_ids[passer_id, : len(teammates)] = np.asarray(teammates, dtype=np.int32)
    start_templates = _compiled_start_template_arrays(env)
    rebound_target_probs = _compiled_rebound_target_probs(env, cells)
    baseline_west = np.asarray(
        env.hex_directions[ActionType.MOVE_W.value - MOVE_ACTION_START],
        dtype=np.int32,
    )
    inbound_position = basket_position + baseline_west
    if tuple(inbound_position.tolist()) in set(cells):
        raise ValueError("Baseline inbound position must be outside the playable court.")
    # Defensive three seconds resumes with a frontcourt sideline throw-in at
    # the free-throw-line extension. Sidelines are not modeled as court cells,
    # so use one off-court coordinate on each side of the half court. After the
    # pass, ordinary movement masks expose their adjacent on-court entry cells.
    free_throw_line_col = min(
        max(0, int(env.three_second_lane_height)),
        max(0, int(env.court_width) - 1),
    )
    technical_inbound_positions = np.asarray(
        [
            env._offset_to_axial(free_throw_line_col, -1),
            env._offset_to_axial(free_throw_line_col, int(env.court_height)),
        ],
        dtype=np.int32,
    )
    court_cells = set(cells)
    for position in technical_inbound_positions.tolist():
        if tuple(position) in court_cells:
            raise ValueError("Technical-foul inbound position must be outside the playable court.")
        has_entry_cell = any(
            tuple((np.asarray(position, dtype=np.int32) + direction).tolist())
            in court_cells
            for direction in np.asarray(env.hex_directions, dtype=np.int32)
        )
        if not has_entry_cell:
            raise ValueError("Technical-foul inbound position must border the playable court.")

    return KernelStatic(
        **{key: xp.asarray(getattr(env, key, default), dtype=xp.int8 if isinstance(default, bool) else xp.float32)
           for key, default in SHOT_DEFENSE_DEFAULTS.items()},
        cell_coords=xp.asarray(np.asarray(cells, dtype=np.int32), dtype=xp.int32),
        basket_distance_by_cell=xp.asarray(basket_distance, dtype=xp.int32),
        cell_distance_matrix=xp.asarray(cell_distance_matrix, dtype=xp.int32),
        non_basket_cell_mask=xp.asarray(non_basket_mask, dtype=xp.int8),
        offense_spawn_candidate_mask=xp.asarray(offense_spawn_candidate_mask, dtype=xp.int8),
        move_mask_by_cell=xp.asarray(move_masks, dtype=xp.int8),
        boundary_cell_mask=xp.asarray(boundary_cell_mask, dtype=xp.int8),
        corner_cell_mask=xp.asarray(corner_cell_mask, dtype=xp.int8),
        three_point_by_cell=xp.asarray(three_point_mask, dtype=xp.int8),
        clearance_by_cell=xp.asarray(clearance_mask, dtype=xp.int8),
        basket_position=xp.asarray(basket_position, dtype=xp.int32),
        hex_directions=xp.asarray(np.asarray(env.hex_directions, dtype=np.int32), dtype=xp.int32),
        offense_ids=xp.asarray(np.asarray(env.offense_ids, dtype=np.int32), dtype=xp.int32),
        defense_ids=xp.asarray(np.asarray(env.defense_ids, dtype=np.int32), dtype=xp.int32),
        role_encoding=xp.asarray(role_encoding, dtype=xp.float32),
        opponent_mask=xp.asarray(opponent_mask, dtype=xp.int8),
        pointer_pass_slot_mask=xp.asarray(pass_slot_mask, dtype=xp.int8),
        pointer_pass_target_ids=xp.asarray(pass_target_ids, dtype=xp.int32),
        start_template_enabled=xp.asarray(1 if bool(start_templates["enabled"]) else 0, dtype=xp.int8),
        start_template_prob=xp.asarray(float(start_templates["prob"]), dtype=xp.float32),
        start_template_positions=xp.asarray(start_templates["positions"], dtype=xp.int32),
        start_template_ball_holders=xp.asarray(start_templates["ball_holders"], dtype=xp.int32),
        start_template_shot_clocks=xp.asarray(start_templates["shot_clocks"], dtype=xp.int32),
        start_template_weights=xp.asarray(start_templates["weights"], dtype=xp.float32),
        start_template_entry_anchors=xp.asarray(start_templates["entry_anchors"], dtype=xp.int32),
        start_template_entry_jitter_radii=xp.asarray(start_templates["entry_jitter_radii"], dtype=xp.int32),
        start_template_entry_has_ball=xp.asarray(start_templates["entry_has_ball"], dtype=xp.int8),
        court_norm_den=xp.asarray(
            float(max(env.court_width, env.court_height)) if env.normalize_obs else 1.0,
            dtype=xp.float32,
        ),
        offensive_lane_by_cell=xp.asarray(offensive_lane_mask, dtype=xp.int8),
        defensive_lane_by_cell=xp.asarray(defensive_lane_mask, dtype=xp.int8),
        allow_dunks=xp.asarray(1 if env.allow_dunks else 0, dtype=xp.int8),
        prefer_higher_percentage_shot=xp.asarray(
            env.prefer_higher_percentage_shot, dtype=xp.int8
        ),
        mask_occupied_moves=xp.asarray(1 if env.mask_occupied_moves else 0, dtype=xp.int8),
        enable_pass_gating=xp.asarray(1 if env.enable_pass_gating else 0, dtype=xp.int8),
        shot_pressure_enabled=xp.asarray(1 if env.shot_pressure_enabled else 0, dtype=xp.int8),
        shot_pressure_max=xp.asarray(float(env.shot_pressure_max), dtype=xp.float32),
        shot_pressure_lambda=xp.asarray(float(env.shot_pressure_lambda), dtype=xp.float32),
        shot_pressure_cos_threshold=xp.asarray(float(math.cos(env.shot_pressure_arc_rad / 2.0)), dtype=xp.float32),
        defender_pressure_distance=xp.asarray(float(env.defender_pressure_distance), dtype=xp.float32),
        defender_pressure_turnover_chance=xp.asarray(float(env.defender_pressure_turnover_chance), dtype=xp.float32),
        defender_pressure_decay_lambda=xp.asarray(float(env.defender_pressure_decay_lambda), dtype=xp.float32),
        pressure_skill_mean=xp.asarray(float(getattr(env, "pressure_skill_mean", 0.0)), dtype=xp.float32),
        pressure_skill_std=xp.asarray(max(0.0, float(getattr(env, "pressure_skill_std", 0.0))), dtype=xp.float32),
        shot_contest_skill_mean=xp.asarray(float(getattr(env, "shot_contest_skill_mean", 0.0)), dtype=xp.float32),
        shot_contest_skill_std=xp.asarray(max(0.0, float(getattr(env, "shot_contest_skill_std", 0.0))), dtype=xp.float32),
        ball_handling_skill_mean=xp.asarray(float(getattr(env, "ball_handling_skill_mean", 0.0)), dtype=xp.float32),
        ball_handling_skill_std=xp.asarray(max(0.0, float(getattr(env, "ball_handling_skill_std", 0.0))), dtype=xp.float32),
        pressure_skill_effect_weight=xp.asarray(max(0.0, float(getattr(env, "pressure_skill_effect_weight", 0.0))), dtype=xp.float32),
        shot_contest_skill_effect_weight=xp.asarray(max(0.0, float(getattr(env, "shot_contest_skill_effect_weight", 0.0))), dtype=xp.float32),
        base_steal_rate=xp.asarray(float(env.base_steal_rate), dtype=xp.float32),
        steal_perp_decay=xp.asarray(float(env.steal_perp_decay), dtype=xp.float32),
        steal_distance_factor=xp.asarray(float(env.steal_distance_factor), dtype=xp.float32),
        steal_position_weight_min=xp.asarray(float(env.steal_position_weight_min), dtype=xp.float32),
        pass_interception_model_id=xp.asarray(
            PASS_INTERCEPTION_MODEL_IDS.get(
                str(getattr(env, "pass_interception_model", "line") or "line").strip().lower(),
                PASS_INTERCEPTION_MODEL_LINE,
            ),
            dtype=xp.int32,
        ),
        pass_passer_pressure_weight=xp.asarray(float(getattr(env, "pass_passer_pressure_weight", 0.0)), dtype=xp.float32),
        pass_receiver_pressure_weight=xp.asarray(float(getattr(env, "pass_receiver_pressure_weight", 0.0)), dtype=xp.float32),
        pass_lob_lane_multiplier=xp.asarray(float(getattr(env, "pass_lob_lane_multiplier", 0.35)), dtype=xp.float32),
        pass_lob_receiver_distance=xp.asarray(float(getattr(env, "pass_lob_receiver_distance", 1.0)), dtype=xp.float32),
        pass_speed=xp.asarray(float(getattr(env, "pass_speed", 3.5)), dtype=xp.float32),
        defender_reaction_time=xp.asarray(float(getattr(env, "defender_reaction_time", 0.35)), dtype=xp.float32),
        defender_speed=xp.asarray(float(getattr(env, "defender_speed", 1.25)), dtype=xp.float32),
        defender_reach_radius=xp.asarray(float(getattr(env, "defender_reach_radius", 0.65)), dtype=xp.float32),
        reaction_softness=xp.asarray(float(getattr(env, "reaction_softness", 0.55)), dtype=xp.float32),
        base_passer_risk=xp.asarray(float(getattr(env, "base_passer_risk", 0.06)), dtype=xp.float32),
        passer_pressure_decay=xp.asarray(float(getattr(env, "passer_pressure_decay", 1.35)), dtype=xp.float32),
        base_receiver_risk=xp.asarray(float(getattr(env, "base_receiver_risk", 0.35)), dtype=xp.float32),
        receiver_alignment_min=xp.asarray(float(getattr(env, "receiver_alignment_min", 0.35)), dtype=xp.float32),
        receiver_alignment_width=xp.asarray(float(getattr(env, "receiver_alignment_width", 2.0)), dtype=xp.float32),
        max_receiver_hazard=xp.asarray(float(getattr(env, "max_receiver_hazard", 0.85)), dtype=xp.float32),
        lane_weight=xp.asarray(float(getattr(env, "lane_weight", 0.0)), dtype=xp.float32),
        steal_skill_mean=xp.asarray(float(getattr(env, "steal_skill_mean", 0.0)), dtype=xp.float32),
        steal_skill_std=xp.asarray(max(0.0, float(getattr(env, "steal_skill_std", 0.0))), dtype=xp.float32),
        passing_skill_mean=xp.asarray(float(getattr(env, "passing_skill_mean", 0.0)), dtype=xp.float32),
        passing_skill_std=xp.asarray(max(0.0, float(getattr(env, "passing_skill_std", 0.0))), dtype=xp.float32),
        steal_skill_effect_weight=xp.asarray(max(0.0, float(getattr(env, "steal_skill_effect_weight", 0.0))), dtype=xp.float32),
        three_point_distance=xp.asarray(float(env.three_point_distance), dtype=xp.float32),
        three_pt_extra_hex_decay=xp.asarray(float(env.three_pt_extra_hex_decay), dtype=xp.float32),
        shot_clock_min=xp.asarray(int(env.min_shot_clock), dtype=xp.int32),
        shot_clock_max=xp.asarray(int(env.shot_clock_steps), dtype=xp.int32),
        three_second_max_steps=xp.asarray(float(env.three_second_max_steps), dtype=xp.float32),
        defense_min_spawn_distance=xp.asarray(float(defense_min_spawn), dtype=xp.float32),
        max_spawn_distance_enabled=xp.asarray(1 if max_spawn_enabled else 0, dtype=xp.int8),
        max_spawn_distance=xp.asarray(float(max_spawn_value), dtype=xp.float32),
        defender_spawn_distance=xp.asarray(float(env.defender_spawn_distance), dtype=xp.float32),
        defender_guard_distance=xp.asarray(float(env.defender_guard_distance), dtype=xp.float32),
        illegal_defense_enabled=xp.asarray(1 if env.illegal_defense_enabled else 0, dtype=xp.int8),
        offensive_three_seconds_enabled=xp.asarray(
            1 if env.offensive_three_seconds_enabled else 0,
            dtype=xp.int8,
        ),
        pass_reward=xp.asarray(float(env.pass_reward), dtype=xp.float32),
        violation_reward=xp.asarray(float(env.violation_reward), dtype=xp.float32),
        reward_shaping_gamma=xp.asarray(float(env.reward_shaping_gamma), dtype=xp.float32),
        enable_phi_shaping=xp.asarray(1 if env.enable_phi_shaping else 0, dtype=xp.int8),
        phi_beta=xp.asarray(float(env.phi_beta), dtype=xp.float32),
        phi_blend_weight=xp.asarray(float(env.phi_blend_weight), dtype=xp.float32),
        phi_use_ball_handler_only=xp.asarray(1 if env.phi_use_ball_handler_only else 0, dtype=xp.int8),
        phi_aggregation_mode=xp.asarray(
            PHI_AGGREGATION_MODE_IDS.get(str(env.phi_aggregation_mode), PHI_MODE_TEAM_BEST),
            dtype=xp.int32,
        ),
        pass_oob_turnover_prob=xp.asarray(float(env.pass_oob_turnover_prob), dtype=xp.float32),
        assist_window=xp.asarray(float(env.assist_window), dtype=xp.float32),
        potential_assist_pct=xp.asarray(float(env.potential_assist_pct), dtype=xp.float32),
        full_assist_bonus_pct=xp.asarray(float(env.full_assist_bonus_pct), dtype=xp.float32),
        base_layup_pct=xp.asarray(float(env.layup_pct), dtype=xp.float32),
        base_three_pt_pct=xp.asarray(float(env.three_pt_pct), dtype=xp.float32),
        base_dunk_pct=xp.asarray(float(env.dunk_pct), dtype=xp.float32),
        layup_std=xp.asarray(float(env.layup_std), dtype=xp.float32),
        three_pt_std=xp.asarray(float(env.three_pt_std), dtype=xp.float32),
        dunk_std=xp.asarray(float(env.dunk_std), dtype=xp.float32),
        training_player_mask=xp.asarray(training_player_mask, dtype=xp.float32),
        training_role_flag=xp.asarray(float(training_role_flag), dtype=xp.float32),
        task_reward_scale=xp.asarray(float(getattr(env, "task_reward_scale", 1.0)), dtype=xp.float32),
        enable_intent_learning=xp.asarray(
            1 if bool(getattr(env, "enable_intent_learning", False)) else 0,
            dtype=xp.int8,
        ),
        enable_defense_intent_learning=xp.asarray(
            1 if bool(getattr(env, "enable_defense_intent_learning", False)) else 0,
            dtype=xp.int8,
        ),
        num_intents=xp.asarray(max(1, int(getattr(env, "num_intents", 8))), dtype=xp.int32),
        intent_commitment_steps=xp.asarray(
            max(1, int(getattr(env, "intent_commitment_steps", 4))),
            dtype=xp.int32,
        ),
        intent_null_prob=xp.asarray(
            float(np.clip(float(getattr(env, "intent_null_prob", 0.2)), 0.0, 1.0)),
            dtype=xp.float32,
        ),
        defense_intent_null_prob=xp.asarray(
            float(np.clip(float(getattr(env, "defense_intent_null_prob", 1.0)), 0.0, 1.0)),
            dtype=xp.float32,
        ),
        intent_visible_to_defense_prob=xp.asarray(
            float(np.clip(float(getattr(env, "intent_visible_to_defense_prob", 0.0)), 0.0, 1.0)),
            dtype=xp.float32,
        ),
        enable_rebounds=xp.asarray(1 if bool(getattr(env, "enable_rebounds", False)) else 0, dtype=xp.int8),
        rebound_target_probs=xp.asarray(rebound_target_probs, dtype=xp.float32),
        rebound_target_temperature=xp.asarray(
            max(1.0e-6, float(getattr(env, "rebound_target_temperature", 1.0))),
            dtype=xp.float32,
        ),
        rebound_target_uniform_mix=xp.asarray(
            float(np.clip(float(getattr(env, "rebound_target_uniform_mix", 0.0)), 0.0, 1.0)),
            dtype=xp.float32,
        ),
        rebound_winner_distance_weight=xp.asarray(
            max(0.0, float(getattr(env, "rebound_winner_distance_weight", 1.0))),
            dtype=xp.float32,
        ),
        rebound_basket_position_weight=xp.asarray(
            max(0.0, float(getattr(env, "rebound_basket_position_weight", 0.0))),
            dtype=xp.float32,
        ),
        rebound_winner_temperature=xp.asarray(
            max(1.0e-6, float(getattr(env, "rebound_winner_temperature", 1.0))),
            dtype=xp.float32,
        ),
        rebound_skill_std=xp.asarray(
            max(0.0, float(getattr(env, "rebound_skill_std", 0.0))),
            dtype=xp.float32,
        ),
        rebound_skill_sampling_mode=xp.asarray(
            REBOUND_SKILL_SAMPLING_MODE_IDS.get(
                str(getattr(env, "rebound_skill_sampling_mode", "gaussian") or "gaussian").strip().lower().replace("-", "_"),
                REBOUND_SKILL_SAMPLING_GAUSSIAN,
            ),
            dtype=xp.int32,
        ),
        rebound_skill_high=xp.asarray(
            float(getattr(env, "rebound_skill_high", 1.0)),
            dtype=xp.float32,
        ),
        rebound_skill_low=xp.asarray(
            float(getattr(env, "rebound_skill_low", -0.25)),
            dtype=xp.float32,
        ),
        rebound_skill_weight=xp.asarray(
            max(0.0, float(getattr(env, "rebound_skill_weight", 0.0))),
            dtype=xp.float32,
        ),
        rebound_contest_mode=xp.asarray(
            REBOUND_CONTEST_MODE_IDS.get(
                str(getattr(env, "rebound_contest_mode", "global_contest") or "global_contest").strip().lower().replace("-", "_"),
                REBOUND_CONTEST_MODE_GLOBAL,
            ),
            dtype=xp.int32,
        ),
        rebound_contest_radius=xp.asarray(
            max(0, int(getattr(env, "rebound_contest_radius", 1))),
            dtype=xp.int32,
        ),
        rebound_counterfactual_positioning_enabled=xp.asarray(
            1 if bool(getattr(env, "rebound_counterfactual_positioning_enabled", False)) else 0,
            dtype=xp.int8,
        ),
        rebound_obs_top_n_targets=xp.asarray(
            max(0, int(getattr(env, "rebound_obs_top_n_targets", 0))),
            dtype=xp.int32,
        ),
        offensive_rebound_shot_clock_reset=xp.asarray(
            max(1, int(getattr(env, "offensive_rebound_shot_clock_reset", 14))),
            dtype=xp.int32,
        ),
        rebound_terminal_reward_mode=xp.asarray(
            REBOUND_TERMINAL_REWARD_MODE_IDS.get(
                str(getattr(env, "rebound_terminal_reward_mode", "actual_points") or "actual_points"),
                REBOUND_TERMINAL_REWARD_ACTUAL_POINTS,
            ),
            dtype=xp.int32,
        ),
        enable_rebound_reward_redistribution=xp.asarray(
            1 if bool(getattr(env, "enable_rebound_reward_redistribution", False)) else 0,
            dtype=xp.int8,
        ),
        offensive_rebound_reward_advance=xp.asarray(
            max(0.0, float(getattr(env, "offensive_rebound_reward_advance", 0.4))),
            dtype=xp.float32,
        ),
        rebound_reward_once_per_possession=xp.asarray(
            1 if bool(getattr(env, "rebound_reward_once_per_possession", True)) else 0,
            dtype=xp.int8,
        ),
        enable_multi_possession=xp.asarray(
            1 if bool(getattr(env, "enable_multi_possession", False)) else 0,
            dtype=xp.int8,
        ),
        multi_possession_limit=xp.asarray(
            max(1, int(getattr(env, "multi_possession_limit", 25))),
            dtype=xp.int32,
        ),
        multi_possession_overtime_round_cap=xp.asarray(
            max(
                0,
                int(getattr(env, "multi_possession_overtime_round_cap", 0)),
            ),
            dtype=xp.int32,
        ),
        multi_possession_reward_mode=xp.asarray(
            MULTI_POSSESSION_REWARD_MODE_IDS.get(
                str(
                    getattr(env, "multi_possession_reward_mode", "win_loss")
                    or "win_loss"
                ).strip().lower(),
                MULTI_POSSESSION_REWARD_WIN_LOSS,
            ),
            dtype=xp.int32,
        ),
        score_potential_scale=xp.asarray(
            max(0.0, float(getattr(env, "score_potential_scale", 1.0))),
            dtype=xp.float32,
        ),
        game_winner_reward=xp.asarray(
            max(0.0, float(getattr(env, "game_winner_reward", 0.0))),
            dtype=xp.float32,
        ),
        episode_end_mode=xp.asarray(
            EPISODE_END_MODE_IDS[episode_end_mode_name], dtype=xp.int8
        ),
        game_clock_seconds=xp.asarray(game_clock_seconds, dtype=xp.int32),
        overtime_seconds=xp.asarray(overtime_seconds, dtype=xp.int32),
        game_clock_max_total_steps=xp.asarray(
            game_clock_max_total_steps, dtype=xp.int32
        ),
        multi_possession_aux_rewards_enabled=xp.asarray(
            1
            if bool(getattr(env, "multi_possession_aux_rewards_enabled", False))
            else 0,
            dtype=xp.int8,
        ),
        multi_possession_schema_version=xp.asarray(
            int(
                getattr(
                    env,
                    "multi_possession_schema_version",
                    (
                        (
                            TEAM_CLEARANCE_OBSERVATION_SCHEMA_VERSION
                            if bool(getattr(env, "require_all_offense_clear", False))
                            else (
                                CHECK_CLEARANCE_OBSERVATION_SCHEMA_VERSION
                                if check_clearance > 0
                                else MULTI_POSSESSION_SCHEMA_VERSION
                            )
                        )
                        if bool(getattr(env, "enable_multi_possession", False))
                        else 1
                    ),
                )
            ),
            dtype=xp.int32,
        ),
        multi_possession_use_inbounds=xp.asarray(
            1
            if bool(getattr(env, "multi_possession_use_inbounds", True))
            else 0,
            dtype=xp.int8,
        ),
        made_basket_restart_mode=xp.asarray(
            MADE_BASKET_RESTART_MODE_IDS.get(
                str(
                    getattr(
                        env,
                        "made_basket_restart_mode",
                        "baseline_inbound"
                        if bool(getattr(env, "multi_possession_use_inbounds", True))
                        else "direct_handoff",
                    )
                    or "baseline_inbound"
                ).strip().lower(),
                MADE_BASKET_RESTART_BASELINE_INBOUND,
            ),
            dtype=xp.int8,
        ),
        inbound_position=xp.asarray(inbound_position, dtype=xp.int32),
        technical_inbound_positions=xp.asarray(
            technical_inbound_positions,
            dtype=xp.int32,
        ),
        inbound_deadline_steps=xp.asarray(
            max(1, int(getattr(env, "inbound_deadline_steps", 5))),
            dtype=xp.int32,
        ),
        check_position=xp.asarray(check_position, dtype=xp.int32),
        check_candidate_mask=xp.asarray(check_candidate_mask, dtype=xp.int8),
        check_anchor_position=xp.asarray(check_anchor_position, dtype=xp.int32),
        random_check_location=xp.asarray(
            bool(getattr(env, "random_check_location", False)),
            dtype=xp.bool_,
        ),
        require_all_offense_clear=xp.asarray(
            bool(getattr(env, "require_all_offense_clear", False)), dtype=xp.bool_
        ),
        check_clearance=xp.asarray(check_clearance, dtype=xp.int32),
        check_deadline_steps=xp.asarray(
            max(1, int(getattr(env, "check_deadline_steps", 5))),
            dtype=xp.int32,
        ),
        check_setup_steps=xp.asarray(
            max(0, int(getattr(env, "check_setup_steps", 0))),
            dtype=xp.int32,
        ),
    )


def _axial_to_cartesian(q, r, jnp):
    qf = q.astype(jnp.float32)
    rf = r.astype(jnp.float32)
    x = (SQRT3 * qf) + ((SQRT3 / 2.0) * rf)
    y = 1.5 * rf
    return x, y


def _hex_distance(a, b, jnp):
    q1 = a[..., 0]
    r1 = a[..., 1]
    q2 = b[..., 0]
    r2 = b[..., 1]
    return (
        jnp.abs(q1 - q2)
        + jnp.abs((q1 + r1) - (q2 + r2))
        + jnp.abs(r1 - r2)
    ) // 2


def _lookup_cell_indices(cell_coords, positions, jnp):
    matches = jnp.all(positions[..., None, :] == cell_coords, axis=-1)
    indices = jnp.argmax(matches.astype(jnp.int32), axis=-1)
    found = jnp.any(matches, axis=-1)
    return indices, found


def _safe_ball_holder_positions(state: KernelState, jnp):
    n_players = state.positions.shape[1]
    safe_holder = jnp.clip(state.ball_holder, 0, n_players - 1)
    return jnp.take_along_axis(state.positions, safe_holder[:, None, None], axis=1)[:, 0, :]


def _single_state_to_batched(state: KernelState, jnp) -> KernelState:
    return KernelState(*(jnp.expand_dims(field, axis=0) for field in state))


def _replace_state(state: KernelState, **updates) -> KernelState:
    return state._replace(**updates)


def _active_offense_ids_single(static: KernelStatic, state: KernelState, jax):
    """Return the stable roster currently playing offense for one game row."""
    return jax.lax.cond(
        state.offense_team == TEAM_A,
        lambda _: static.offense_ids,
        lambda _: static.defense_ids,
        operand=None,
    )


def _active_defense_ids_single(static: KernelStatic, state: KernelState, jax):
    return jax.lax.cond(
        state.offense_team == TEAM_A,
        lambda _: static.defense_ids,
        lambda _: static.offense_ids,
        operand=None,
    )


def _active_role_encoding_single(static: KernelStatic, state: KernelState, jnp):
    """Encode active offense as +1 and active defense as -1 for one row."""
    team_a_mask = static.role_encoding > 0.0
    team_a_is_offense = state.offense_team == TEAM_A
    return jnp.where(team_a_mask == team_a_is_offense, 1.0, -1.0).astype(jnp.float32)


def _active_offense_ids_batch(static: KernelStatic, state: KernelState, jnp):
    return jnp.where(
        (state.offense_team[:, None] == TEAM_A),
        static.offense_ids[None, :],
        static.defense_ids[None, :],
    ).astype(jnp.int32)


def _active_defense_ids_batch(static: KernelStatic, state: KernelState, jnp):
    return jnp.where(
        (state.offense_team[:, None] == TEAM_A),
        static.defense_ids[None, :],
        static.offense_ids[None, :],
    ).astype(jnp.int32)


def _active_role_encoding_batch(static: KernelStatic, state: KernelState, jnp):
    team_a_mask = static.role_encoding[None, :] > 0.0
    team_a_is_offense = state.offense_team[:, None] == TEAM_A
    return jnp.where(team_a_mask == team_a_is_offense, 1.0, -1.0).astype(jnp.float32)


def build_spatial_diagnostics_batch(static: KernelStatic, state: KernelState, jnp):
    """Return geometry diagnostics for every environment row.

    Distances use hex steps.  Team diagnostics follow the active offensive and
    defensive assignments, so they remain meaningful when a multi-possession
    episode switches sides.  The caller decides which game phases to include.
    """
    positions = state.positions
    batch_size, player_count = positions.shape[:2]
    all_pair_distances = _hex_distance(
        positions[:, :, None, :],
        positions[:, None, :, :],
        jnp,
    ).astype(jnp.float32)
    unique_pairs = jnp.triu(all_pair_distances, k=1)
    all_pair_count = max(1, (player_count * (player_count - 1)) // 2)

    offense_ids = _active_offense_ids_batch(static, state, jnp)
    defense_ids = _active_defense_ids_batch(static, state, jnp)
    coordinate_count = int(positions.shape[2])
    offense_positions = jnp.take_along_axis(
        positions,
        jnp.broadcast_to(
            offense_ids[:, :, None],
            (*offense_ids.shape, coordinate_count),
        ),
        axis=1,
    )
    defense_positions = jnp.take_along_axis(
        positions,
        jnp.broadcast_to(
            defense_ids[:, :, None],
            (*defense_ids.shape, coordinate_count),
        ),
        axis=1,
    )
    offense_pairs = _unordered_teammate_distances(offense_positions, jnp)
    defense_pairs = _unordered_teammate_distances(defense_positions, jnp)
    offense_defense_distances = _hex_distance(
        offense_positions[:, :, None, :],
        defense_positions[:, None, :, :],
        jnp,
    ).astype(jnp.float32)
    nearest_defender_by_offense = jnp.min(offense_defense_distances, axis=2)

    safe_ball_holder = jnp.clip(state.ball_holder, 0, player_count - 1)
    ball_holder_is_offense = (
        (state.ball_holder >= 0)
        & jnp.any(
            offense_ids == state.ball_holder[:, None],
            axis=1,
        )
    )
    ball_holder_positions = jnp.take_along_axis(
        positions,
        jnp.broadcast_to(
            safe_ball_holder[:, None, None],
            (batch_size, 1, coordinate_count),
        ),
        axis=1,
    )[:, 0, :]
    ball_handler_defender_distances = _hex_distance(
        ball_holder_positions[:, None, :],
        defense_positions,
        jnp,
    ).astype(jnp.float32)
    ball_handler_nearest_defender = jnp.min(
        ball_handler_defender_distances,
        axis=1,
    )
    ball_handler_nearest_defender = jnp.where(
        ball_holder_is_offense,
        ball_handler_nearest_defender,
        jnp.zeros_like(ball_handler_nearest_defender),
    )
    pressure_distance = static.defender_pressure_distance.astype(jnp.float32)

    offense_centroid = jnp.mean(offense_positions.astype(jnp.float32), axis=1)
    defense_centroid = jnp.mean(defense_positions.astype(jnp.float32), axis=1)
    centroid_delta = offense_centroid - defense_centroid
    team_centroid_distance = 0.5 * (
        jnp.abs(centroid_delta[:, 0])
        + jnp.abs(centroid_delta[:, 1])
        + jnp.abs(centroid_delta[:, 0] + centroid_delta[:, 1])
    )
    cell_indices, in_court = _lookup_cell_indices(static.cell_coords, positions, jnp)
    boundary_players = static.boundary_cell_mask[cell_indices] * in_court.astype(jnp.int8)
    corner_players = static.corner_cell_mask[cell_indices] * in_court.astype(jnp.int8)

    return {
        "spatial_all_player_pair_distance": (
            jnp.sum(unique_pairs, axis=(1, 2)) / float(all_pair_count)
        ).astype(jnp.float32),
        "spatial_offense_teammate_pair_distance": jnp.mean(
            offense_pairs,
            axis=1,
        ).astype(jnp.float32),
        "spatial_defense_teammate_pair_distance": jnp.mean(
            defense_pairs,
            axis=1,
        ).astype(jnp.float32),
        "spatial_boundary_player_fraction": jnp.mean(
            boundary_players.astype(jnp.float32),
            axis=1,
        ),
        "spatial_corner_player_fraction": jnp.mean(
            corner_players.astype(jnp.float32),
            axis=1,
        ),
        "spatial_ball_handler_samples": ball_holder_is_offense.astype(jnp.float32),
        "spatial_ball_handler_nearest_defender_distance": (
            ball_handler_nearest_defender.astype(jnp.float32)
        ),
        "spatial_ball_handler_pressured": (
            ball_holder_is_offense
            & (ball_handler_nearest_defender <= pressure_distance)
        ).astype(jnp.float32),
        "spatial_offense_nearest_defender_distance": jnp.mean(
            nearest_defender_by_offense,
            axis=1,
        ).astype(jnp.float32),
        "spatial_unguarded_offense_fraction": jnp.mean(
            (nearest_defender_by_offense > 2.0).astype(jnp.float32),
            axis=1,
        ),
        "spatial_team_centroid_distance": team_centroid_distance.astype(jnp.float32),
    }


def build_training_role_flags_batch(static: KernelStatic, state: KernelState, jnp):
    """Return each fixed learner team's current offense/defense role per row."""
    training_team_is_a = static.training_role_flag > 0.0
    team_a_is_offense = state.offense_team == TEAM_A
    return jnp.where(
        training_team_is_a == team_a_is_offense,
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray(-1.0, dtype=jnp.float32),
    )


def build_opponent_role_flags_batch(static: KernelStatic, state: KernelState, jnp):
    return -build_training_role_flags_batch(static, state, jnp)


def _broadcast_role_flag_batch(role_flag_value, batch_size: int, jnp):
    role_flag = jnp.asarray(role_flag_value, dtype=jnp.float32)
    if role_flag.ndim > 0:
        role_flag = role_flag.reshape((batch_size,))
    return jnp.broadcast_to(role_flag, (batch_size,))


def _advance_role_intent_single(static: KernelStatic, enabled, index, active, age, remaining, jnp):
    enabled_bool = enabled.astype(jnp.bool_)
    active_bool = active.astype(jnp.bool_)
    should_expire = enabled_bool & active_bool & (remaining <= 0)
    should_advance = enabled_bool & active_bool & (remaining > 0)
    next_active = jnp.where(should_expire, jnp.asarray(0, dtype=jnp.int8), active)
    next_age = jnp.where(should_advance, age + 1, age)
    next_remaining = jnp.where(
        should_expire,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.where(should_advance, jnp.maximum(0, remaining - 1), remaining),
    )
    disabled = ~enabled_bool
    return {
        "index": jnp.where(disabled, jnp.asarray(0, dtype=jnp.int32), index),
        "active": jnp.where(disabled, jnp.asarray(0, dtype=jnp.int8), next_active),
        "age": jnp.where(disabled, jnp.asarray(0, dtype=jnp.int32), next_age),
        "commitment_remaining": jnp.where(
            disabled,
            jnp.asarray(0, dtype=jnp.int32),
            next_remaining,
        ),
    }


def advance_intent_clock_single(static: KernelStatic, state: KernelState, jnp) -> KernelState:
    offense = _advance_role_intent_single(
        static,
        static.enable_intent_learning,
        state.intent_index,
        state.intent_active,
        state.intent_age,
        state.intent_commitment_remaining,
        jnp,
    )
    defense = _advance_role_intent_single(
        static,
        static.enable_defense_intent_learning,
        state.defense_intent_index,
        state.defense_intent_active,
        state.defense_intent_age,
        state.defense_intent_commitment_remaining,
        jnp,
    )
    return _replace_state(
        state,
        intent_index=offense["index"],
        intent_active=offense["active"],
        intent_age=offense["age"],
        intent_commitment_remaining=offense["commitment_remaining"],
        defense_intent_index=defense["index"],
        defense_intent_active=defense["active"],
        defense_intent_age=defense["age"],
        defense_intent_commitment_remaining=defense["commitment_remaining"],
    )


def _team_mask_for_holder(static: KernelStatic, ball_holder, jnp):
    is_offense_holder = jnp.any(ball_holder == static.offense_ids)
    return jnp.where(
        is_offense_holder,
        static.role_encoding > 0.0,
        static.role_encoding < 0.0,
    )


def _signed_angles(base_positions, target_positions, basket_position, jnp):
    basket_delta = basket_position - base_positions
    target_delta = target_positions - base_positions
    basket_x, basket_y = _axial_to_cartesian(basket_delta[..., 0], basket_delta[..., 1], jnp)
    target_x, target_y = _axial_to_cartesian(target_delta[..., 0], target_delta[..., 1], jnp)
    basket_mag = jnp.sqrt((basket_x**2) + (basket_y**2))
    target_mag = jnp.sqrt((target_x**2) + (target_y**2))
    dot = (basket_x * target_x) + (basket_y * target_y)
    cross = (basket_x * target_y) - (basket_y * target_x)
    signed_angle = jnp.arctan2(cross, dot) / jnp.pi
    return jnp.where((basket_mag == 0.0) | (target_mag == 0.0), 0.0, signed_angle)


def _unordered_teammate_distances(team_positions, jnp):
    batch_size = team_positions.shape[0]
    team_size = team_positions.shape[1]
    parts = []
    for idx in range(team_size - 1):
        part = _hex_distance(
            team_positions[:, idx : idx + 1, :],
            team_positions[:, idx + 1 :, :],
            jnp,
        ).astype(jnp.float32)
        parts.append(part.reshape(batch_size, -1))
    if not parts:
        return jnp.zeros((batch_size, 0), dtype=jnp.float32)
    return jnp.concatenate(parts, axis=1)


def _ordered_teammate_angles(team_positions, basket_position, jnp):
    batch_size = team_positions.shape[0]
    team_size = team_positions.shape[1]
    parts = []
    for idx in range(team_size):
        target_indices = [target_idx for target_idx in range(team_size) if target_idx != idx]
        if not target_indices:
            continue
        part = _signed_angles(
            team_positions[:, idx : idx + 1, :],
            team_positions[:, target_indices, :],
            basket_position,
            jnp,
        ).astype(jnp.float32)
        parts.append(part.reshape(batch_size, -1))
    if not parts:
        return jnp.zeros((batch_size, 0), dtype=jnp.float32)
    return jnp.concatenate(parts, axis=1)


def _point_to_segment_distance_and_projection(point_x, point_y, line_x, line_y, jnp):
    line_length_sq = (line_x**2) + (line_y**2)
    safe_line_length_sq = jnp.where(line_length_sq == 0.0, 1.0, line_length_sq)
    t_raw = ((point_x * line_x) + (point_y * line_y)) / safe_line_length_sq
    t_clipped = jnp.clip(t_raw, 0.0, 1.0)
    closest_x = line_x * t_clipped
    closest_y = line_y * t_clipped
    perp_distance = jnp.sqrt(((point_x - closest_x) ** 2) + ((point_y - closest_y) ** 2))
    perp_distance = jnp.where(line_length_sq == 0.0, jnp.sqrt((point_x**2) + (point_y**2)), perp_distance)
    return perp_distance, t_raw


def build_action_masks_batch(static: KernelStatic, state: KernelState, jnp):
    batch_size, n_players, _ = state.positions.shape
    masks = jnp.zeros((batch_size, n_players, ACTION_COUNT), dtype=jnp.int8)
    masks = masks.at[:, :, ActionType.NOOP.value].set(1)

    cell_indices, found = _lookup_cell_indices(static.cell_coords, state.positions, jnp)
    move_masks = static.move_mask_by_cell[cell_indices]
    move_masks = move_masks * found[..., None].astype(jnp.int8)

    neighbor_positions = state.positions[:, :, None, :] + static.hex_directions[None, None, :, :]
    occupied = jnp.any(
        jnp.all(
            neighbor_positions[:, :, :, None, :] == state.positions[:, None, None, :, :],
            axis=-1,
        ),
        axis=-1,
    )
    occupied_move_masks = move_masks * (1 - occupied.astype(jnp.int8))
    move_masks = jnp.where(
        static.mask_occupied_moves.astype(jnp.bool_),
        occupied_move_masks,
        move_masks,
    )

    # A positive clearance radius is a defense-only rule. During setup,
    # defenders outside the protected disk cannot enter it, and defenders
    # inherited inside must take an unoccupied outward move whenever one is
    # available. The offense may position freely but cannot pick up until the
    # setup countdown ends. During pickup, the disk remains closed to the
    # defense until a valid pickup makes play live. Radius zero preserves the
    # legacy loose-ball-cell restriction.
    player_ids = jnp.arange(n_players, dtype=jnp.int32)
    stable_team_a = jnp.any(
        player_ids[:, None] == static.offense_ids[None, :],
        axis=1,
    )
    active_defender = jnp.where(
        state.offense_team[:, None] == TEAM_A,
        ~stable_team_a[None, :],
        stable_team_a[None, :],
    )
    targets_check = jnp.all(
        neighbor_positions == state.check_ball_position[:, None, None, :],
        axis=-1,
    )
    clearance_enabled = static.check_clearance.astype(jnp.bool_)
    target_clearance_distance = _hex_distance(
        neighbor_positions,
        state.check_ball_position[:, None, None, :],
        jnp,
    )
    current_clearance_distance = _hex_distance(
        state.positions,
        state.check_ball_position[:, None, :],
        jnp,
    )
    targets_clearance = (
        target_clearance_distance <= static.check_clearance.astype(jnp.int32)
    )
    currently_inside_clearance = (
        current_clearance_distance <= static.check_clearance.astype(jnp.int32)
    )
    setup_phase = state.game_phase[:, None, None] == GAME_PHASE_CHECK_SETUP
    awaiting_check_phase = (
        state.game_phase[:, None, None] == GAME_PHASE_AWAITING_CHECK
    )
    setup_clearance = (
        (state.game_phase[:, None] == GAME_PHASE_CHECK_SETUP)
        & clearance_enabled
    )
    setup_forbidden = setup_phase & jnp.where(
        clearance_enabled,
        active_defender[:, :, None]
        & (~currently_inside_clearance[:, :, None])
        & targets_clearance,
        targets_check,
    )
    pickup_defense_forbidden = (
        awaiting_check_phase
        & active_defender[:, :, None]
        & jnp.where(clearance_enabled, targets_clearance, targets_check)
    )
    pre_clearance_move_masks = move_masks
    move_masks = move_masks * (~(setup_forbidden | pickup_defense_forbidden)).astype(
        jnp.int8
    )
    forced_egress_candidates = (
        pre_clearance_move_masks
        * (
            target_clearance_distance
            > current_clearance_distance[:, :, None]
        ).astype(jnp.int8)
        * (~occupied).astype(jnp.int8)
    )
    must_egress = (
        setup_clearance
        & active_defender
        & currently_inside_clearance
    )
    move_masks = jnp.where(
        must_egress[:, :, None],
        forced_egress_candidates,
        move_masks,
    )
    forced_egress = must_egress & jnp.any(
        forced_egress_candidates.astype(jnp.bool_), axis=-1
    )
    masks = masks.at[:, :, ActionType.NOOP.value].set(
        jnp.where(
            forced_egress,
            jnp.asarray(0, dtype=jnp.int8),
            masks[:, :, ActionType.NOOP.value],
        )
    )

    # After releasing an inbound pass, the inbounder remains at the single
    # outside-baseline coordinate until taking a legal adjacent move onto the
    # court.  These are the only generally out-of-bounds movement masks.
    pending_inbounder = (
        (state.inbound_player[:, None] == player_ids[None, :])
        & (state.inbound_player[:, None] >= 0)
        & (~found)
    )
    entry_positions = state.positions[:, :, None, :] + static.hex_directions[None, None, :, :]
    _, entry_found = _lookup_cell_indices(static.cell_coords, entry_positions, jnp)
    entry_occupied = jnp.any(
        jnp.all(
            entry_positions[:, :, :, None, :] == state.positions[:, None, None, :, :],
            axis=-1,
        ),
        axis=-1,
    )
    reentry_masks = (
        entry_found
        & (~entry_occupied)
    ).astype(jnp.int8)
    reentry_active = pending_inbounder & (
        state.game_phase[:, None] == GAME_PHASE_LIVE
    )
    move_masks = jnp.where(reentry_active[:, :, None], reentry_masks, move_masks)
    # Once an entry cell is available, the inbounder must use a legal move to
    # return to the court.  Leaving NOOP enabled here allowed policies to keep
    # an inbounder outside indefinitely even while an adjacent cell was empty.
    # Waiting remains legal while every adjacent court cell is occupied.
    forced_reentry = reentry_active & jnp.any(
        reentry_masks.astype(jnp.bool_),
        axis=-1,
    )
    masks = masks.at[:, :, ActionType.NOOP.value].set(
        jnp.where(
            forced_reentry,
            jnp.asarray(0, dtype=jnp.int8),
            masks[:, :, ActionType.NOOP.value],
        )
    )
    current_inbounder = pending_inbounder & (
        state.game_phase[:, None] == GAME_PHASE_INBOUND
    )
    move_masks = jnp.where(
        current_inbounder[:, :, None],
        jnp.zeros_like(move_masks),
        move_masks,
    )
    masks = masks.at[:, :, MOVE_ACTION_START:MOVE_ACTION_END].set(move_masks)

    holder_mask = (state.ball_holder[:, None] == player_ids[None, :]) & (state.ball_holder[:, None] >= 0)
    shot_allowed = state.game_phase[:, None] == GAME_PHASE_LIVE
    masks = masks.at[:, :, ActionType.SHOOT.value].set(
        (holder_mask & shot_allowed).astype(jnp.int8)
    )

    safe_targets = jnp.clip(static.pointer_pass_target_ids, 0, n_players - 1)
    target_positions = state.positions[:, safe_targets, :]
    _, target_on_court = _lookup_cell_indices(static.cell_coords, target_positions, jnp)
    valid_targets = (
        (static.pointer_pass_target_ids[None, :, :] >= 0)
        & target_on_court
    )
    pass_masks = (
        holder_mask[:, :, None]
        & static.pointer_pass_slot_mask[None, :, :].astype(jnp.bool_)
        & valid_targets
    ).astype(jnp.int8)
    masks = masks.at[:, :, PASS_ACTION_START:PASS_ACTION_END].set(pass_masks)
    active = (~state.episode_ended.astype(jnp.bool_))[:, None, None]
    masks = masks.at[:, :, 1:].set(
        masks[:, :, 1:] * active.astype(jnp.int8)
    )
    return masks


def build_shot_profile_batch(static: KernelStatic, state: KernelState, jnp):
    batch_size, n_players, _ = state.positions.shape
    basket = jnp.broadcast_to(static.basket_position, (batch_size, n_players, 2))
    distances = _hex_distance(state.positions, basket, jnp).astype(jnp.int32)
    basket_delta = static.basket_position[None, None, :] - state.positions
    shot_x, shot_y = _axial_to_cartesian(basket_delta[..., 0], basket_delta[..., 1], jnp)
    shot_distances_f = jnp.sqrt((shot_x**2) + (shot_y**2)) / SQRT3

    cell_indices, found = _lookup_cell_indices(static.cell_coords, state.positions, jnp)
    is_three = jnp.where(
        found,
        static.three_point_by_cell[cell_indices].astype(jnp.bool_),
        jnp.zeros((batch_size, n_players), dtype=jnp.bool_),
    )

    d0 = jnp.asarray(1.0, dtype=jnp.float32)
    d1 = jnp.maximum(static.three_point_distance + 1.0, d0 + 1.0)
    hex_distances_f = distances.astype(jnp.float32)
    t = (shot_distances_f - d0) / (d1 - d0)
    t = jnp.clip(t, 0.0, 1.0)
    base_prob = state.layup_pct + (state.three_pt_pct - state.layup_pct) * t
    base_prob = jnp.where(distances <= 1, state.layup_pct, base_prob)
    extra_hexes = jnp.maximum(0.0, shot_distances_f - jnp.floor(d1))
    base_prob = jnp.where(
        shot_distances_f > d1,
        base_prob - (static.three_pt_extra_hex_decay * extra_hexes),
        base_prob,
    )
    is_dunk = (
        static.allow_dunks.astype(jnp.bool_)
        & (distances == 0)
        & (
            ~static.prefer_higher_percentage_shot.astype(jnp.bool_)
            | (state.dunk_pct >= state.layup_pct)
        )
    )
    shot_type = jnp.where(
        is_dunk,
        SHOT_TYPE_DUNK,
        jnp.where(is_three & (distances > 0), SHOT_TYPE_THREE, SHOT_TYPE_TWO),
    ).astype(jnp.int32)
    base_prob = jnp.where(
        is_dunk,
        state.dunk_pct,
        base_prob,
    )
    base_prob = jnp.clip(base_prob, 0.01, 0.99)

    shooter_pos = state.positions[:, :, None, :]
    defender_pos = state.positions[:, None, :, :]
    defender_delta = defender_pos - shooter_pos

    dir_x, dir_y = _axial_to_cartesian(basket_delta[..., 0], basket_delta[..., 1], jnp)
    vx, vy = _axial_to_cartesian(defender_delta[..., 0], defender_delta[..., 1], jnp)
    dir_norm = jnp.sqrt((dir_x**2) + (dir_y**2))
    dir_norm = jnp.where(dir_norm == 0.0, 1.0, dir_norm)
    vnorm = jnp.sqrt((vx**2) + (vy**2))
    safe_vnorm = jnp.where(vnorm == 0.0, 1.0, vnorm)
    cosang = (vx * dir_x[:, :, None] + vy * dir_y[:, :, None]) / (safe_vnorm * dir_norm[:, :, None])
    in_arc = cosang >= static.shot_pressure_cos_threshold
    defender_distance = _hex_distance(shooter_pos, defender_pos, jnp).astype(jnp.float32)
    valid_defender = (
        static.opponent_mask[None, :, :].astype(jnp.bool_)
        & (vnorm > 0.0)
        & in_arc
        & (defender_distance <= hex_distances_f[:, :, None])
    )

    angle_factor = (cosang - static.shot_pressure_cos_threshold) / (1.0 - static.shot_pressure_cos_threshold)
    distance_reduction = static.shot_pressure_max * jnp.exp(
        -static.shot_pressure_lambda * (defender_distance - 1.0)
    )
    pressure_reduction = distance_reduction * (angle_factor**2)
    geometric_reduction = pressure_reduction
    contest_adjusted_reduction = _skill_adjust_probability(
        pressure_reduction,
        state.shot_contest_skill[:, None, :],
        static.shot_contest_skill_effect_weight,
        jnp,
    )
    pressure_reduction = jnp.where(
        (static.shot_contest_skill_effect_weight == 0.0)
        | (pressure_reduction <= 0.0),
        pressure_reduction,
        contest_adjusted_reduction,
    )
    suppression_before_resistance = jnp.max(jnp.where(valid_defender, pressure_reduction, 0.0), axis=-1)
    resistance_skill = state.contested_shooting_skill
    if resistance_skill is None:
        resistance_skill = jnp.zeros_like(state.layup_pct)
    resistance = static.contested_shooting_effect_weight * resistance_skill
    resisted_reduction = _skill_adjust_probability(
        geometric_reduction,
        static.shot_contest_skill_effect_weight * state.shot_contest_skill[:, None, :] - resistance[:, :, None],
        jnp.asarray(1.0, dtype=jnp.float32), jnp,
    )
    use_resistance = static.contested_shooting_enabled.astype(jnp.bool_) & (distances > 1) & (resistance != 0.0)
    pressure_reduction = jnp.where(use_resistance[:, :, None], resisted_reduction, pressure_reduction)
    masked_reduction = jnp.where(
        valid_defender,
        pressure_reduction,
        jnp.full_like(pressure_reduction, -jnp.inf),
    )
    best_reduction = jnp.max(masked_reduction, axis=-1)
    has_pressure = jnp.any(valid_defender, axis=-1)
    pressure_multiplier = jnp.where(
        has_pressure,
        jnp.maximum(0.0, 1.0 - best_reduction),
        jnp.ones_like(best_reduction),
    )
    pressure_multiplier = jnp.where(
        static.shot_pressure_enabled.astype(jnp.bool_),
        pressure_multiplier,
        jnp.ones_like(pressure_multiplier),
    )

    legacy_probability = jnp.clip(base_prob * pressure_multiplier, 0.01, 0.99)
    is_finish = distances <= 1
    rim_enabled = static.rim_protection_enabled.astype(jnp.bool_) & is_finish
    rim_eligible = (
        static.opponent_mask[None, :, :].astype(jnp.bool_)
        & (defender_distance == 1)
        & found[:, :, None] & found[:, None, :]
        & rim_enabled[:, :, None]
    )
    rim_skill = state.rim_protection_skill
    if rim_skill is None:  # Historical in-memory state without the new skill.
        rim_skill = jnp.zeros_like(state.layup_pct)
    individual_contest = _skill_adjust_probability(
        static.rim_protection_contest_base, rim_skill[:, None, :],
        static.rim_protection_contest_effect_weight, jnp,
    )
    individual_block = _skill_adjust_probability(
        static.rim_protection_block_base, rim_skill[:, None, :],
        static.rim_protection_block_effect_weight, jnp,
    )
    rim_reduction = jnp.max(jnp.where(rim_eligible, individual_contest, 0.0), axis=-1)
    block_probability = jnp.max(jnp.where(rim_eligible, individual_block, 0.0), axis=-1)
    blocker_candidates = rim_eligible & (individual_block == block_probability[:, :, None])
    pressure_multiplier = jnp.where(rim_enabled, 1.0 - rim_reduction, pressure_multiplier)
    conditional_probability = jnp.where(
        rim_enabled, jnp.clip(base_prob * pressure_multiplier, 0.01, 0.99), legacy_probability,
    )
    probability = conditional_probability * (1.0 - block_probability)
    shot_value = jnp.where(shot_type == SHOT_TYPE_THREE, 3.0, 2.0)
    expected_points = shot_value * probability

    return {
        "distance": distances,
        "is_three": is_three,
        "shot_type": shot_type,
        "base_probability": base_prob,
        "is_finish": is_finish,
        "suppression_before_resistance": jnp.where(
            rim_enabled, rim_reduction,
            jnp.where(static.shot_pressure_enabled.astype(jnp.bool_), suppression_before_resistance, 0.0),
        ),
        "suppression_after_resistance": 1.0 - pressure_multiplier,
        "rim_contested": jnp.any(rim_eligible, axis=-1),
        "block_probability": block_probability,
        "blocker_candidates": blocker_candidates,
        # Attribution-only bitmasks: no draws or changes to gameplay RNG.
        "perimeter_contest_candidates": jnp.sum(jnp.where(
            valid_defender & (pressure_reduction == best_reduction[:, :, None])
            & (distances > 1)[:, :, None]
            & (conditional_probability < base_prob)[:, :, None]
            & static.shot_pressure_enabled.astype(jnp.bool_),
            jnp.left_shift(jnp.int32(1), jnp.arange(state.positions.shape[1], dtype=jnp.int32)), 0,
        ), axis=-1, dtype=jnp.int32),
        "rim_contest_candidates": jnp.sum(jnp.where(
            rim_eligible & (individual_contest == rim_reduction[:, :, None])
            & (conditional_probability < base_prob)[:, :, None],
            jnp.left_shift(jnp.int32(1), jnp.arange(state.positions.shape[1], dtype=jnp.int32)), 0,
        ), axis=-1, dtype=jnp.int32),
        "conditional_probability": conditional_probability,
        "contested": jnp.where(rim_enabled, jnp.any(rim_eligible, axis=-1), has_pressure & static.shot_pressure_enabled.astype(jnp.bool_)),
        "pressure_multiplier": pressure_multiplier,
        "probability": probability,
        "shot_value": shot_value,
        "expected_points": expected_points,
    }


def build_offense_expected_points_batch(static: KernelStatic, state: KernelState, jnp):
    profile = build_shot_profile_batch(static, state, jnp)
    return jnp.take_along_axis(
        profile["expected_points"],
        _active_offense_ids_batch(static, state, jnp),
        axis=1,
    )


def _build_legacy_phi_expected_points_batch(static: KernelStatic, state: KernelState, jnp):
    """Expected points under the Python environment's discrete Phi definition.

    The JAX shot-profile features intentionally interpolate make probability by
    continuous court distance.  The legacy Python potential function instead
    calls ``_calculate_shot_probability`` with *hex* distance.  Keep that
    distance convention here while sharing the current dunk/layup selection
    with the shot profile.
    """
    profile = build_shot_profile_batch(static, state, jnp)
    distances = profile["distance"].astype(jnp.float32)
    d0 = jnp.asarray(1.0, dtype=jnp.float32)
    d1 = jnp.maximum(static.three_point_distance + 1.0, d0 + 1.0)
    interpolation = jnp.clip((distances - d0) / (d1 - d0), 0.0, 1.0)
    base_probability = state.layup_pct + (
        state.three_pt_pct - state.layup_pct
    ) * interpolation
    base_probability = jnp.where(distances <= d0, state.layup_pct, base_probability)
    extra_hexes = jnp.maximum(0.0, distances - jnp.floor(d1))
    base_probability = jnp.where(
        distances > d1,
        base_probability - (static.three_pt_extra_hex_decay * extra_hexes),
        base_probability,
    )
    base_probability = jnp.where(
        profile["shot_type"] == SHOT_TYPE_DUNK,
        state.dunk_pct,
        base_probability,
    )
    base_probability = jnp.clip(base_probability, 0.01, 0.99)
    probability = jnp.clip(
        base_probability * profile["pressure_multiplier"],
        0.01,
        0.99,
    )
    shot_value = profile["shot_value"]
    return shot_value * probability * (1.0 - profile["block_probability"])


def _local_rebound_contest_mask_from_distances(
    static: KernelStatic,
    target_distances,
    player_player_distances,
    jnp,
    participant_mask=None,
):
    """Return local-contest eligibility for one target in one env row."""
    initial_radius = jnp.maximum(jnp.asarray(0, dtype=jnp.int32), static.rebound_contest_radius.astype(jnp.int32))
    target_distances_i32 = target_distances.astype(jnp.int32)

    participants = (
        jnp.ones_like(target_distances_i32, dtype=jnp.bool_)
        if participant_mask is None
        else participant_mask.astype(jnp.bool_)
    )
    radius_eligible = (target_distances_i32 <= initial_radius) & participants
    found = jnp.any(radius_eligible)
    eligible = jnp.where(
        found,
        radius_eligible,
        participants,
    )
    radius_used = jnp.where(found, initial_radius, jnp.asarray(-1, dtype=jnp.int32))
    fallback_global = ~found
    return eligible.astype(jnp.bool_), radius_used, fallback_global



def _rebound_winner_logits_for_positions(
    static: KernelStatic,
    positions,
    rebound_skill,
    sampled_rebound_target,
    jnp,
):
    """Return rebound logits and local eligibility for one or more position scenarios."""
    player_cell_idx, player_cell_found = _lookup_cell_indices(static.cell_coords, positions, jnp)
    safe_player_cell_idx = jnp.where(
        player_cell_found,
        player_cell_idx.astype(jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )
    rebound_distances = static.cell_distance_matrix[
        jnp.clip(safe_player_cell_idx, 0, static.cell_distance_matrix.shape[0] - 1),
        jnp.clip(sampled_rebound_target, 0, static.cell_distance_matrix.shape[1] - 1),
    ].astype(jnp.float32)
    target_basket_distance = static.basket_distance_by_cell[
        jnp.clip(sampled_rebound_target, 0, static.basket_distance_by_cell.shape[0] - 1)
    ].astype(jnp.float32)
    player_basket_distances = static.basket_distance_by_cell[
        jnp.clip(safe_player_cell_idx, 0, static.basket_distance_by_cell.shape[0] - 1)
    ].astype(jnp.float32)
    basket_position_penalty = jnp.maximum(
        jnp.asarray(0.0, dtype=jnp.float32),
        player_basket_distances - target_basket_distance,
    )
    effective_rebound_distances = rebound_distances - (
        static.rebound_skill_weight * rebound_skill.astype(jnp.float32)
    )
    raw_global_winner_logits = (
        (-static.rebound_winner_distance_weight * effective_rebound_distances)
        - (static.rebound_basket_position_weight * basket_position_penalty)
    ) / static.rebound_winner_temperature
    global_winner_logits = jnp.where(
        player_cell_found,
        raw_global_winner_logits,
        jnp.asarray(-1.0e9, dtype=jnp.float32),
    )
    radius = jnp.maximum(
        jnp.asarray(0, dtype=jnp.int32),
        static.rebound_contest_radius.astype(jnp.int32),
    )
    radius_eligible = (rebound_distances.astype(jnp.int32) <= radius) & player_cell_found
    found_eligible = jnp.any(radius_eligible, axis=-1)
    local_eligible = jnp.where(
        found_eligible[..., None],
        radius_eligible,
        player_cell_found,
    )
    use_local_contest = (
        (static.rebound_contest_mode == REBOUND_CONTEST_MODE_LOCAL)
        & found_eligible
    )
    winner_logits = jnp.where(
        use_local_contest[..., None],
        jnp.where(
            local_eligible,
            global_winner_logits,
            jnp.asarray(-1.0e9, dtype=jnp.float32),
        ),
        global_winner_logits,
    )
    return (
        winner_logits,
        local_eligible.astype(jnp.bool_),
        use_local_contest.astype(jnp.bool_),
    )

def build_rebound_observation_features_batch(
    static: KernelStatic,
    state: KernelState,
    shot_profile,
    jnp,
    *,
    include_win_prob_features: bool = False,
) -> dict[str, Any]:
    """Table-derived rebound features for the current ball holder's shot.

    The environment samples rebound targets from the fitted table only after a
    miss. These features expose the pre-sample distribution implied by the
    current shooter's location, without revealing the future random draw.
    """
    batch_size, n_players, _ = state.positions.shape
    norm_den = static.court_norm_den
    holder_valid = state.ball_holder >= 0
    safe_holder = jnp.clip(state.ball_holder, 0, n_players - 1)
    holder_pos = jnp.take_along_axis(state.positions, safe_holder[:, None, None], axis=1)[:, 0, :]
    holder_cell_idx, holder_cell_found = _lookup_cell_indices(static.cell_coords, holder_pos, jnp)
    holder_cell_idx = jnp.where(
        holder_cell_found,
        holder_cell_idx.astype(jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )

    shot_type = jnp.take_along_axis(
        shot_profile["shot_type"],
        safe_holder[:, None],
        axis=1,
    )[:, 0]
    rebound_available = (
        static.enable_rebounds.astype(jnp.bool_)
        & holder_valid
        & holder_cell_found
        & (_active_role_encoding_batch(static, state, jnp)[jnp.arange(batch_size), safe_holder] > 0.0)
    )

    raw_target_probs = static.rebound_target_probs[
        jnp.clip(shot_type, 0, static.rebound_target_probs.shape[0] - 1),
        jnp.clip(holder_cell_idx, 0, static.rebound_target_probs.shape[1] - 1),
    ]
    uniform_probs = jnp.full_like(raw_target_probs, 1.0 / float(raw_target_probs.shape[1]))
    mixed_probs = (
        ((1.0 - static.rebound_target_uniform_mix) * raw_target_probs)
        + (static.rebound_target_uniform_mix * uniform_probs)
    )
    def _softmax(logits, axis):
        shifted = logits - jnp.max(logits, axis=axis, keepdims=True)
        exp_values = jnp.exp(shifted)
        denom = jnp.maximum(jnp.sum(exp_values, axis=axis, keepdims=True), 1.0e-8)
        return exp_values / denom

    target_logits = jnp.log(jnp.maximum(mixed_probs, 1.0e-8)) / static.rebound_target_temperature
    target_probs = _softmax(target_logits, axis=-1)
    target_probs = jnp.where(rebound_available[:, None], target_probs, jnp.zeros_like(target_probs))

    import jax as _jax

    def _truncate_to_top_n(probs):
        max_top_n = min(REBOUND_OBS_TOP_N_MAX, probs.shape[-1])
        top_values, top_indices = _jax.lax.top_k(probs, max_top_n)
        top_n = jnp.clip(static.rebound_obs_top_n_targets.astype(jnp.int32), 1, max_top_n)
        keep = jnp.arange(max_top_n, dtype=jnp.int32)[None, :] < top_n
        kept_values = jnp.where(keep, top_values, jnp.zeros_like(top_values))
        denom = jnp.maximum(jnp.sum(kept_values, axis=-1, keepdims=True), 1.0e-8)
        kept_values = kept_values / denom
        batch_indices = jnp.arange(probs.shape[0], dtype=jnp.int32)[:, None]
        return jnp.zeros_like(probs).at[batch_indices, top_indices].add(kept_values)

    use_obs_top_n = (
        (static.rebound_obs_top_n_targets > 0)
        & (static.rebound_obs_top_n_targets < target_probs.shape[-1])
    )
    target_probs = _jax.lax.cond(
        use_obs_top_n,
        _truncate_to_top_n,
        lambda probs: probs,
        target_probs,
    )

    target_coords = static.cell_coords.astype(jnp.float32)
    expected_target_q = jnp.sum(target_probs * target_coords[None, :, 0], axis=-1)
    expected_target_r = jnp.sum(target_probs * target_coords[None, :, 1], axis=-1)
    target_entropy = -jnp.sum(
        jnp.where(target_probs > 0.0, target_probs * jnp.log(jnp.maximum(target_probs, 1.0e-8)), 0.0),
        axis=-1,
    )
    max_entropy = jnp.log(jnp.asarray(float(static.cell_coords.shape[0]), dtype=jnp.float32))
    target_entropy_norm = jnp.where(max_entropy > 0.0, target_entropy / max_entropy, 0.0)

    player_positions = state.positions.astype(jnp.float32)
    dq = player_positions[..., 0] - expected_target_q[:, None]
    dr = player_positions[..., 1] - expected_target_r[:, None]
    dist_to_expected_target = (jnp.abs(dq) + jnp.abs(dq + dr) + jnp.abs(dr)) * 0.5 / norm_den
    dist_to_expected_target = jnp.where(
        rebound_available[:, None],
        dist_to_expected_target,
        jnp.zeros_like(dist_to_expected_target),
    )

    features = {
        "expected_target_q": expected_target_q / norm_den,
        "expected_target_r": expected_target_r / norm_den,
        "target_entropy": target_entropy_norm,
        "dist_to_expected_target": dist_to_expected_target,
    }
    if include_win_prob_features:
        player_cell_idx, player_cell_found = _lookup_cell_indices(
            static.cell_coords,
            state.positions,
            jnp,
        )
        safe_player_cell_idx = jnp.where(
            player_cell_found,
            player_cell_idx.astype(jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
        target_indices = jnp.arange(static.cell_coords.shape[0], dtype=jnp.int32)
        rebound_distances = static.cell_distance_matrix[
            jnp.clip(safe_player_cell_idx, 0, static.cell_distance_matrix.shape[0] - 1)[..., None],
            target_indices[None, None, :],
        ].astype(jnp.float32)
        target_basket_distances = static.basket_distance_by_cell[target_indices].astype(jnp.float32)
        player_basket_distances = static.basket_distance_by_cell[
            jnp.clip(safe_player_cell_idx, 0, static.basket_distance_by_cell.shape[0] - 1)
        ].astype(jnp.float32)
        basket_position_penalty = jnp.maximum(
            jnp.asarray(0.0, dtype=jnp.float32),
            player_basket_distances[..., None] - target_basket_distances[None, None, :],
        )
        effective_rebound_distances = rebound_distances - (
            static.rebound_skill_weight
            * state.rebound_skill.astype(jnp.float32)[..., None]
        )
        raw_global_winner_logits = (
            (-static.rebound_winner_distance_weight * effective_rebound_distances)
            - (static.rebound_basket_position_weight * basket_position_penalty)
        ) / static.rebound_winner_temperature
        global_winner_logits = jnp.where(
            player_cell_found[..., None],
            raw_global_winner_logits,
            jnp.asarray(-1.0e9, dtype=jnp.float32),
        )

        radius = jnp.maximum(
            jnp.asarray(0, dtype=jnp.int32),
            static.rebound_contest_radius.astype(jnp.int32),
        )
        local_eligible = (
            (rebound_distances.astype(jnp.int32) <= radius)
            & player_cell_found[..., None]
        )
        local_has_eligible = jnp.any(local_eligible, axis=1)
        use_local_contest = (
            (static.rebound_contest_mode == REBOUND_CONTEST_MODE_LOCAL)
            & local_has_eligible
        )
        winner_logits = jnp.where(
            use_local_contest[:, None, :],
            jnp.where(
                local_eligible,
                global_winner_logits,
                jnp.asarray(-1.0e9, dtype=jnp.float32),
            ),
            global_winner_logits,
        )
        winner_probs_by_target = _softmax(winner_logits, axis=1)
        win_prob = jnp.sum(
            winner_probs_by_target * target_probs[:, None, :],
            axis=-1,
        )
        offense_mask = (_active_role_encoding_batch(static, state, jnp) > 0.0).astype(jnp.float32)
        orb_prob = jnp.sum(win_prob * offense_mask, axis=-1)
        features["win_prob"] = win_prob.astype(jnp.float32)
        features["orb_prob"] = orb_prob.astype(jnp.float32)
    return features


def _phi_shot_quality_single(static: KernelStatic, state: KernelState, jnp):
    """Potential Phi(s): current possession team's pressure-adjusted shot quality."""
    n_players = int(static.role_encoding.shape[0])
    holder_valid = state.ball_holder >= 0
    safe_holder = jnp.clip(state.ball_holder, 0, n_players - 1)
    batched_state = _single_state_to_batched(state, jnp)
    expected_points = _build_legacy_phi_expected_points_batch(
        static,
        batched_state,
        jnp,
    )[0]
    player_ids = jnp.arange(n_players, dtype=jnp.int32)
    role_encoding = _active_role_encoding_single(static, state, jnp)
    holder_is_offense = role_encoding[safe_holder] > 0.0
    team_mask = jnp.where(
        holder_is_offense,
        role_encoding > 0.0,
        role_encoding < 0.0,
    )
    teammate_mask = team_mask & (player_ids != safe_holder)
    team_count = jnp.maximum(jnp.sum(team_mask.astype(jnp.float32)), 1.0)
    teammate_count = jnp.sum(teammate_mask.astype(jnp.float32))
    ball_ep = jnp.where(holder_valid, expected_points[safe_holder], jnp.asarray(0.0, dtype=jnp.float32))

    neg_inf = jnp.asarray(-jnp.inf, dtype=jnp.float32)
    pos_inf = jnp.asarray(jnp.inf, dtype=jnp.float32)
    team_best = jnp.max(jnp.where(team_mask, expected_points, neg_inf))
    team_worst = jnp.min(jnp.where(team_mask, expected_points, pos_inf))
    team_avg = jnp.sum(jnp.where(team_mask, expected_points, 0.0)) / team_count
    teammate_best = jnp.max(jnp.where(teammate_mask, expected_points, neg_inf))
    teammate_worst = jnp.min(jnp.where(teammate_mask, expected_points, pos_inf))
    teammate_avg = jnp.sum(jnp.where(teammate_mask, expected_points, 0.0)) / jnp.maximum(teammate_count, 1.0)
    teammate_best = jnp.where(teammate_count > 0.0, teammate_best, ball_ep)
    teammate_worst = jnp.where(teammate_count > 0.0, teammate_worst, ball_ep)
    teammate_avg = jnp.where(teammate_count > 0.0, teammate_avg, ball_ep)

    mode = static.phi_aggregation_mode.astype(jnp.int32)
    aggregate = jnp.where(
        mode == PHI_MODE_TEAMMATES_BEST,
        teammate_best,
        jnp.where(
            mode == PHI_MODE_TEAMMATES_AVG,
            teammate_avg,
            jnp.where(
                mode == PHI_MODE_TEAM_AVG,
                team_avg,
                jnp.where(
                    mode == PHI_MODE_TEAM_WORST,
                    team_worst,
                    jnp.where(
                        mode == PHI_MODE_TEAMMATES_WORST,
                        teammate_worst,
                        team_best,
                    ),
                ),
            ),
        ),
    )
    blend_weight = jnp.clip(static.phi_blend_weight.astype(jnp.float32), 0.0, 1.0)
    blended = ((1.0 - blend_weight) * aggregate) + (blend_weight * ball_ep)
    phi = jnp.where(static.phi_use_ball_handler_only.astype(jnp.bool_), ball_ep, blended)
    return jnp.where(holder_valid, phi, jnp.asarray(0.0, dtype=jnp.float32))


def _apply_phi_shaping_single(
    static: KernelStatic,
    previous_state: KernelState,
    next_state: KernelState,
    rewards,
    done,
    jnp,
):
    # Scoring-event mode deliberately exposes only actual scored points.  It
    # must not silently add score-potential deltas on top of that transparent
    # objective, even if a stale checkpoint or UI override still requests Phi.
    scoring_events_mode = (
        static.multi_possession_reward_mode
        == jnp.asarray(MULTI_POSSESSION_REWARD_SCORING_EVENTS, dtype=jnp.int32)
    )
    enabled = static.enable_phi_shaping.astype(jnp.bool_) & (~scoring_events_mode)
    multi = static.enable_multi_possession.astype(jnp.bool_)
    phi_prev = previous_state.cached_phi.astype(jnp.float32)
    legacy_raw_phi_next = _phi_shot_quality_single(static, next_state, jnp)
    score_phi_next = (
        static.score_potential_scale.astype(jnp.float32)
        * (
            next_state.team_a_score.astype(jnp.float32)
            - next_state.team_b_score.astype(jnp.float32)
        )
    )
    # In multi-possession mode the cache stores the effective, beta-weighted
    # team-A potential.  Retaining that exact value across rollout/update
    # boundaries makes coefficient changes telescope instead of silently
    # reweighting the previous state with the new beta.
    multi_phi_next = static.phi_beta.astype(jnp.float32) * score_phi_next
    legacy_phi_next = jnp.where(
        done.astype(jnp.bool_),
        jnp.asarray(0.0, dtype=jnp.float32),
        legacy_raw_phi_next,
    )
    phi_next = jnp.where(multi, multi_phi_next, legacy_phi_next)
    phi_next = jnp.where(
        done.astype(jnp.bool_),
        jnp.asarray(0.0, dtype=jnp.float32),
        phi_next,
    )
    r_shape = (static.reward_shaping_gamma.astype(jnp.float32) * phi_next) - phi_prev
    shaped = jnp.where(
        multi,
        r_shape,
        static.phi_beta.astype(jnp.float32) * r_shape,
    )
    per_team = shaped / static.offense_ids.shape[0]
    team_a_mask = static.role_encoding > 0.0
    active_offense_mask = _active_role_encoding_single(static, next_state, jnp) > 0.0
    reward_positive_mask = jnp.where(multi, team_a_mask, active_offense_mask)
    shaped_rewards = rewards + jnp.where(reward_positive_mask, per_team, -per_team)
    next_state = _replace_state(
        next_state,
        cached_phi=jnp.where(
            enabled,
            phi_next,
            jnp.where(scoring_events_mode, jnp.asarray(0.0, dtype=jnp.float32), next_state.cached_phi),
        ),
    )
    return (
        next_state,
        jnp.where(enabled, shaped_rewards, rewards),
        jnp.where(enabled, per_team, jnp.asarray(0.0, dtype=jnp.float32)),
        jnp.where(enabled, phi_prev, jnp.asarray(0.0, dtype=jnp.float32)),
        jnp.where(enabled, phi_next, jnp.asarray(0.0, dtype=jnp.float32)),
        jnp.where(enabled, static.phi_beta.astype(jnp.float32), jnp.asarray(0.0, dtype=jnp.float32)),
    )


def _fixed_team_reward_vector_single(static: KernelStatic, team_a_value, jnp):
    per_player = team_a_value.astype(jnp.float32) / static.offense_ids.shape[0]
    return jnp.where(static.role_encoding > 0.0, per_player, -per_player)


def _finalize_step_rewards_single(
    static: KernelStatic,
    previous_state: KernelState,
    output: StepBatchOutput,
    jnp,
):
    """Apply fixed-team game rewards and potential shaping exactly once."""
    multi = static.enable_multi_possession.astype(jnp.bool_)
    done = output.done.astype(jnp.bool_)
    score_diff = (
        output.state.team_a_score.astype(jnp.float32)
        - output.state.team_b_score.astype(jnp.float32)
    )
    scoring_events_mode = (
        static.multi_possession_reward_mode
        == jnp.asarray(MULTI_POSSESSION_REWARD_SCORING_EVENTS, dtype=jnp.int32)
    )
    terminal_value = jnp.where(
        static.multi_possession_reward_mode
        == jnp.asarray(MULTI_POSSESSION_REWARD_POINT_DIFFERENTIAL, dtype=jnp.int32),
        score_diff,
        jnp.sign(score_diff),
    )
    score_event_value = (
        output.state.team_a_score.astype(jnp.float32)
        - previous_state.team_a_score.astype(jnp.float32)
        - output.state.team_b_score.astype(jnp.float32)
        + previous_state.team_b_score.astype(jnp.float32)
    )
    completed_terminal = (
        multi
        & done
        & (~output.truncated.astype(jnp.bool_))
        & (~previous_state.episode_ended.astype(jnp.bool_))
    )
    terminal_game_reward = jnp.where(
        completed_terminal,
        _fixed_team_reward_vector_single(static, terminal_value, jnp),
        jnp.zeros_like(output.rewards),
    )
    base_game_reward = jnp.where(
        multi & scoring_events_mode,
        _fixed_team_reward_vector_single(static, score_event_value, jnp),
        terminal_game_reward,
    )
    winner_reward = jnp.where(
        completed_terminal,
        _fixed_team_reward_vector_single(
            static,
            jnp.sign(score_diff) * static.game_winner_reward.astype(jnp.float32),
            jnp,
        ),
        jnp.zeros_like(output.rewards),
    )
    # Keep possession/terminal game scoring and the winner bonus as distinct
    # telemetry components. The optimization reward includes both exactly
    # once below, while callers can audit either component independently.
    game_reward = base_game_reward
    auxiliary_reward = jnp.where(
        multi
        & (~scoring_events_mode)
        & static.multi_possession_aux_rewards_enabled.astype(jnp.bool_),
        output.rewards,
        jnp.where(multi, jnp.zeros_like(output.rewards), output.rewards),
    )
    reward_base = jnp.where(
        multi,
        game_reward + winner_reward + auxiliary_reward,
        output.rewards,
    )
    (
        next_state,
        rewards,
        phi_r_shape,
        phi_prev,
        phi_next,
        phi_beta,
    ) = _apply_phi_shaping_single(
        static,
        previous_state,
        output.state,
        reward_base,
        output.done,
        jnp,
    )
    return output._replace(
        state=next_state,
        rewards=rewards,
        phi_r_shape=phi_r_shape,
        phi_prev=phi_prev,
        phi_next=phi_next,
        phi_beta=phi_beta,
        game_reward=game_reward,
        winner_reward=winner_reward,
        auxiliary_reward=jnp.where(multi, auxiliary_reward, jnp.zeros_like(output.rewards)),
        team_a_score_delta=(
            output.state.team_a_score.astype(jnp.float32)
            - previous_state.team_a_score.astype(jnp.float32)
        ),
        team_b_score_delta=(
            output.state.team_b_score.astype(jnp.float32)
            - previous_state.team_b_score.astype(jnp.float32)
        ),
        check_opportunity=(
            output.check_opportunity.astype(jnp.bool_)
            | (
                (
                    (output.state.game_phase == GAME_PHASE_AWAITING_CHECK)
                    | (output.state.game_phase == GAME_PHASE_CHECK_SETUP)
                )
                & (previous_state.game_phase != GAME_PHASE_AWAITING_CHECK)
                & (previous_state.game_phase != GAME_PHASE_CHECK_SETUP)
            )
        ).astype(jnp.int8),
        check_setup_opportunity=(
            output.check_setup_opportunity.astype(jnp.bool_)
            | (
                (output.state.game_phase == GAME_PHASE_CHECK_SETUP)
                & (previous_state.game_phase != GAME_PHASE_CHECK_SETUP)
            )
        ).astype(jnp.int8),
    )


def _skill_adjust_probability(base_probability, skill_delta, effect_weight, jnp):
    """Apply a logit-space skill matchup while preserving weight-zero parity."""
    base = jnp.clip(base_probability.astype(jnp.float32), 0.0, 1.0)
    safe = jnp.clip(base, 1e-6, 1.0 - 1e-6)
    logit = jnp.log(safe) - jnp.log1p(-safe)
    adjusted = 1.0 / (1.0 + jnp.exp(-jnp.clip(logit + (effect_weight * skill_delta), -60.0, 60.0)))
    adjusted = jnp.where(base <= 0.0, 0.0, jnp.where(base >= 1.0, 1.0, adjusted))
    return jnp.where(effect_weight > 0.0, adjusted, base)


def build_turnover_probabilities_batch(static: KernelStatic, state: KernelState, jnp):
    batch_size = state.positions.shape[0]
    offense_count = static.offense_ids.shape[0]
    passer_pos = _safe_ball_holder_positions(state, jnp)
    offense_ids = _active_offense_ids_batch(static, state, jnp)
    defense_ids = _active_defense_ids_batch(static, state, jnp)
    defense_positions = jnp.take_along_axis(
        state.positions,
        jnp.broadcast_to(
            defense_ids[..., None],
            defense_ids.shape + (state.positions.shape[-1],),
        ),
        axis=1,
    )

    ball_holder_offense_mask = state.ball_holder[:, None] == offense_ids
    has_offense_holder = jnp.any(ball_holder_offense_mask, axis=1)

    distances = _hex_distance(passer_pos[:, None, :], defense_positions, jnp).astype(jnp.float32)
    basket_delta = static.basket_position[None, :] - passer_pos
    defender_delta = defense_positions - passer_pos[:, None, :]
    basket_x, basket_y = _axial_to_cartesian(basket_delta[..., 0], basket_delta[..., 1], jnp)
    defender_x, defender_y = _axial_to_cartesian(defender_delta[..., 0], defender_delta[..., 1], jnp)
    basket_mag = jnp.sqrt((basket_x**2) + (basket_y**2))
    defender_mag = jnp.sqrt((defender_x**2) + (defender_y**2))
    safe_den = jnp.where((basket_mag[:, None] * defender_mag) == 0.0, 1.0, basket_mag[:, None] * defender_mag)
    cos_angle = ((basket_x[:, None] * defender_x) + (basket_y[:, None] * defender_y)) / safe_den
    cos_angle = jnp.where((basket_mag[:, None] == 0.0) | (defender_mag == 0.0), 0.0, cos_angle)

    valid = has_offense_holder[:, None] & (distances <= static.defender_pressure_distance) & (cos_angle >= 0.0)
    turnover_prob = static.defender_pressure_turnover_chance * jnp.exp(
        -static.defender_pressure_decay_lambda * jnp.maximum(0.0, distances - 1.0)
    )
    defender_pressure_skill = jnp.take_along_axis(state.pressure_skill, defense_ids, axis=1)
    safe_holder = jnp.clip(state.ball_holder, 0, state.positions.shape[1] - 1)
    handler_skill = jnp.take_along_axis(
        state.ball_handling_skill,
        safe_holder[:, None],
        axis=1,
    )[:, 0]
    turnover_prob = _skill_adjust_probability(
        turnover_prob,
        defender_pressure_skill - handler_skill[:, None],
        static.pressure_skill_effect_weight,
        jnp,
    )
    turnover_prob = jnp.where(valid, turnover_prob, 0.0)
    total_turnover = 1.0 - jnp.prod(1.0 - turnover_prob, axis=1)

    out = jnp.zeros((batch_size, offense_count), dtype=jnp.float32)
    holder_risk = jnp.where(ball_holder_offense_mask, total_turnover[:, None], out)
    return jnp.where(
        (state.game_phase == GAME_PHASE_LIVE)[:, None],
        holder_risk,
        out,
    )


def build_pass_steal_contributions_batch(static: KernelStatic, state: KernelState, jnp):
    batch_size = state.positions.shape[0]
    offense_count = static.offense_ids.shape[0]
    passer_pos = _safe_ball_holder_positions(state, jnp)
    offense_ids = _active_offense_ids_batch(static, state, jnp)
    defense_ids = _active_defense_ids_batch(static, state, jnp)
    offense_positions = jnp.take_along_axis(
        state.positions,
        jnp.broadcast_to(
            offense_ids[..., None],
            offense_ids.shape + (state.positions.shape[-1],),
        ),
        axis=1,
    )
    defense_positions = jnp.take_along_axis(
        state.positions,
        jnp.broadcast_to(
            defense_ids[..., None],
            defense_ids.shape + (state.positions.shape[-1],),
        ),
        axis=1,
    )

    ball_holder_offense_mask = state.ball_holder[:, None] == offense_ids
    has_offense_holder = jnp.any(ball_holder_offense_mask, axis=1)
    valid_receivers = has_offense_holder[:, None] & (~ball_holder_offense_mask)

    line_delta = offense_positions - passer_pos[:, None, :]
    line_x, line_y = _axial_to_cartesian(line_delta[..., 0], line_delta[..., 1], jnp)
    line_mag = jnp.sqrt((line_x**2) + (line_y**2))
    safe_line_mag = jnp.where(line_mag == 0.0, 1.0, line_mag)
    pass_distance = _hex_distance(passer_pos[:, None, :], offense_positions, jnp).astype(jnp.float32)
    distance_factor = 1.0 + (static.steal_distance_factor * pass_distance[:, :, None])
    lob_aware = static.pass_interception_model_id == PASS_INTERCEPTION_MODEL_LOB_AWARE
    reaction_model = static.pass_interception_model_id == PASS_INTERCEPTION_MODEL_REACTION

    defender_delta = defense_positions[:, None, :, :] - passer_pos[:, None, None, :]
    defender_x, defender_y = _axial_to_cartesian(defender_delta[..., 0], defender_delta[..., 1], jnp)
    defender_mag = jnp.sqrt((defender_x**2) + (defender_y**2))
    dot = (defender_x * line_x[:, :, None]) + (defender_y * line_y[:, :, None])
    forward_defender = dot >= 0.0

    same_as_passer = jnp.all(defense_positions[:, None, :, :] == passer_pos[:, None, None, :], axis=-1)
    same_as_receiver = jnp.all(defense_positions[:, None, :, :] == offense_positions[:, :, None, :], axis=-1)
    perp_distance, position_t = _point_to_segment_distance_and_projection(
        defender_x,
        defender_y,
        line_x[:, :, None],
        line_y[:, :, None],
        jnp,
    )
    between_endpoints = (position_t > 0.0) & (position_t < 1.0)
    position_weight = static.steal_position_weight_min + ((1.0 - static.steal_position_weight_min) * position_t)

    receiver_basket_distance = _hex_distance(offense_positions, static.basket_position[None, :], jnp).astype(jnp.float32)
    lob_candidate = lob_aware & (receiver_basket_distance <= static.pass_lob_receiver_distance)
    lane_multiplier = jnp.where(lob_candidate[:, :, None], static.pass_lob_lane_multiplier, 1.0)
    lane_contrib = (
        static.base_steal_rate
        * jnp.exp(-static.steal_perp_decay * perp_distance)
        * distance_factor
        * position_weight
        * lane_multiplier
    )
    lane_contrib = jnp.where(
        forward_defender & between_endpoints,
        lane_contrib,
        0.0,
    )

    alignment_den = jnp.where((defender_mag * safe_line_mag[:, :, None]) == 0.0, 1.0, defender_mag * safe_line_mag[:, :, None])
    passer_alignment = jnp.clip(dot / alignment_den, 0.0, 1.0)
    passer_distance = _hex_distance(passer_pos[:, None, None, :], defense_positions[:, None, :, :], jnp).astype(jnp.float32)
    passer_contrib = (
        static.base_steal_rate
        * static.pass_passer_pressure_weight
        * jnp.exp(-static.steal_perp_decay * jnp.maximum(0.0, passer_distance - 1.0))
        * distance_factor
        * passer_alignment
    )

    receiver_delta = defense_positions[:, None, :, :] - offense_positions[:, :, None, :]
    receiver_x, receiver_y = _axial_to_cartesian(receiver_delta[..., 0], receiver_delta[..., 1], jnp)
    receiver_mag = jnp.sqrt((receiver_x**2) + (receiver_y**2))
    receiver_dot = (receiver_x * line_x[:, :, None]) + (receiver_y * line_y[:, :, None])
    receiver_den = jnp.where((receiver_mag * safe_line_mag[:, :, None]) == 0.0, 1.0, receiver_mag * safe_line_mag[:, :, None])
    receiver_alignment = jnp.clip(-(receiver_dot / receiver_den), 0.0, 1.0)
    receiver_distance = _hex_distance(offense_positions[:, :, None, :], defense_positions[:, None, :, :], jnp).astype(jnp.float32)
    receiver_contrib = (
        static.base_steal_rate
        * static.pass_receiver_pressure_weight
        * jnp.exp(-static.steal_perp_decay * jnp.maximum(0.0, receiver_distance - 1.0))
        * distance_factor
        * receiver_alignment
    )

    pressure_contrib = jnp.where(lob_aware, passer_contrib + receiver_contrib, 0.0)
    legacy_steal_contrib = jnp.clip(lane_contrib + pressure_contrib, 0.0, 1.0)

    safe_pass_speed = jnp.maximum(static.pass_speed, 0.1)
    safe_reaction_softness = jnp.maximum(static.reaction_softness, 0.05)
    safe_alignment_width = jnp.maximum(static.receiver_alignment_width, 0.1)
    pass_time = pass_distance / safe_pass_speed
    available_time = jnp.maximum(0.0, pass_time - jnp.maximum(static.defender_reaction_time, 0.0))
    reachable = (jnp.maximum(static.defender_speed, 0.0) * available_time) + jnp.maximum(static.defender_reach_radius, 0.0)

    reaction_passer_hazard = jnp.clip(
        static.base_passer_risk
        * jnp.exp(-static.passer_pressure_decay * jnp.maximum(0.0, passer_distance - 1.0)),
        0.0,
        1.0,
    )
    reaction_arg = jnp.clip((reachable[:, :, None] - receiver_distance) / safe_reaction_softness, -60.0, 60.0)
    reaction_prob = 1.0 / (1.0 + jnp.exp(-reaction_arg))
    receiver_alignment_fade = 1.0 - jnp.clip(perp_distance / safe_alignment_width, 0.0, 1.0)
    receiver_alignment_multiplier = static.receiver_alignment_min + (
        (1.0 - static.receiver_alignment_min)
        * jnp.where(between_endpoints, receiver_alignment_fade, 0.0)
    )
    reaction_receiver_hazard = jnp.clip(
        static.base_receiver_risk * reaction_prob * receiver_alignment_multiplier,
        0.0,
        static.max_receiver_hazard,
    )
    reaction_lane_hazard = jnp.clip(static.lane_weight * lane_contrib, 0.0, 1.0)
    reaction_steal_contrib = 1.0 - (
        (1.0 - reaction_passer_hazard)
        * (1.0 - reaction_receiver_hazard)
        * (1.0 - reaction_lane_hazard)
    )
    steal_contrib = jnp.where(reaction_model, reaction_steal_contrib, legacy_steal_contrib)
    defender_steal_skill = jnp.take_along_axis(state.steal_skill, defense_ids, axis=1)
    safe_passer = jnp.clip(state.ball_holder, 0, state.positions.shape[1] - 1)
    passer_skill = jnp.take_along_axis(state.passing_skill, safe_passer[:, None], axis=1)[:, 0]
    steal_contrib = _skill_adjust_probability(
        steal_contrib,
        defender_steal_skill[:, None, :] - passer_skill[:, None, None],
        static.steal_skill_effect_weight,
        jnp,
    )
    steal_contrib = jnp.where(
        valid_receivers[:, :, None]
        & (~same_as_passer)
        & (~same_as_receiver),
        jnp.clip(steal_contrib, 0.0, 1.0),
        0.0,
    )
    return steal_contrib


def build_pass_steal_probabilities_batch(static: KernelStatic, state: KernelState, jnp):
    batch_size = state.positions.shape[0]
    offense_count = static.offense_ids.shape[0]
    steal_contrib = build_pass_steal_contributions_batch(static, state, jnp)
    total_steal = 1.0 - jnp.prod(1.0 - steal_contrib, axis=-1)
    ball_holder_offense_mask = state.ball_holder[:, None] == _active_offense_ids_batch(static, state, jnp)
    has_offense_holder = jnp.any(ball_holder_offense_mask, axis=1)
    valid_receivers = has_offense_holder[:, None] & (~ball_holder_offense_mask)
    return jnp.where(valid_receivers, total_steal, jnp.zeros((batch_size, offense_count), dtype=jnp.float32))


def build_observation_vector_batch(
    static: KernelStatic,
    state: KernelState,
    jnp,
    *,
    rebound_win_prob_features: bool = False,
    rebound_target_observation_features: bool = True,
):
    batch_size = state.positions.shape[0]
    n_players = state.positions.shape[1]
    norm_den = static.court_norm_den
    positions_norm = state.positions.astype(jnp.float32).reshape(batch_size, -1) / norm_den

    player_ids = jnp.arange(n_players, dtype=jnp.int32)
    ball_holder_one_hot = (
        (state.ball_holder[:, None] == player_ids[None, :]) & (state.ball_holder[:, None] >= 0)
    ).astype(jnp.float32)

    pressure_exposure = state.pressure_exposure[:, None]
    shot_clock_den = jnp.maximum(static.shot_clock_max.astype(jnp.float32), 1.0)
    shot_clock = (state.shot_clock.astype(jnp.float32) / shot_clock_den)[:, None]
    role_encoding = _active_role_encoding_batch(static, state, jnp)

    passer_pos = _safe_ball_holder_positions(state, jnp).astype(jnp.float32)
    ball_handler_pos = jnp.where(
        (state.ball_holder[:, None] >= 0),
        passer_pos,
        jnp.broadcast_to(static.basket_position[None, :], passer_pos.shape).astype(jnp.float32),
    ) / norm_den
    hoop_vec = jnp.broadcast_to(static.basket_position.astype(jnp.float32)[None, :] / norm_den, (batch_size, 2))

    offense_ids = _active_offense_ids_batch(static, state, jnp)
    defense_ids = _active_defense_ids_batch(static, state, jnp)
    offense_positions = jnp.take_along_axis(
        state.positions,
        jnp.broadcast_to(
            offense_ids[..., None], offense_ids.shape + (state.positions.shape[-1],)
        ),
        axis=1,
    )
    defense_positions = jnp.take_along_axis(
        state.positions,
        jnp.broadcast_to(
            defense_ids[..., None], defense_ids.shape + (state.positions.shape[-1],)
        ),
        axis=1,
    )
    off_def_distances = _hex_distance(
        offense_positions[:, :, None, :],
        defense_positions[:, None, :, :],
        jnp,
    ).astype(jnp.float32)
    off_def_distances = off_def_distances.reshape(batch_size, -1) / norm_den
    off_def_angles = _signed_angles(
        offense_positions[:, :, None, :],
        defense_positions[:, None, :, :],
        static.basket_position,
        jnp,
    ).astype(jnp.float32).reshape(batch_size, -1)

    teammate_distances = jnp.concatenate(
        [
            _unordered_teammate_distances(offense_positions, jnp),
            _unordered_teammate_distances(defense_positions, jnp),
        ],
        axis=1,
    ) / norm_den
    teammate_angles = jnp.concatenate(
        [
            _ordered_teammate_angles(offense_positions, static.basket_position, jnp),
            _ordered_teammate_angles(defense_positions, static.basket_position, jnp),
        ],
        axis=1,
    )

    lane_steps = jnp.where(
        role_encoding > 0.0,
        state.offense_lane_steps,
        state.defense_lane_steps,
    ).astype(jnp.float32)
    shot_profile = build_shot_profile_batch(static, state, jnp)
    ep_values = jnp.take_along_axis(shot_profile["expected_points"], offense_ids, axis=1)
    rebound_features = build_rebound_observation_features_batch(
        static,
        state,
        shot_profile,
        jnp,
        include_win_prob_features=rebound_win_prob_features,
    )
    turnover_probs = build_turnover_probabilities_batch(static, state, jnp)
    steal_risks = build_pass_steal_probabilities_batch(static, state, jnp)

    observation_parts = [
            positions_norm,
            ball_holder_one_hot,
            shot_clock,
            pressure_exposure,
            role_encoding,
            ball_handler_pos,
            hoop_vec,
            off_def_distances,
            off_def_angles,
            teammate_distances,
            teammate_angles,
            lane_steps,
            ep_values,
            turnover_probs,
            steal_risks,
        ]
    if rebound_target_observation_features:
        observation_parts.append(rebound_features["dist_to_expected_target"])
    observation_parts.append(state.rebound_skill.astype(jnp.float32))
    if rebound_target_observation_features:
        observation_parts.extend(
            [
                state.rebound_skill_specialist.astype(jnp.float32),
                rebound_features["expected_target_q"][:, None],
                rebound_features["expected_target_r"][:, None],
                rebound_features["target_entropy"][:, None],
            ]
        )
    if rebound_win_prob_features:
        observation_parts.extend(
            [
                rebound_features["win_prob"],
                rebound_features["orb_prob"][:, None],
            ]
        )
    return jnp.concatenate(observation_parts, axis=1)


def build_offense_skill_deltas_batch(static: KernelStatic, state: KernelState, jnp):
    offense_ids = _active_offense_ids_batch(static, state, jnp)
    layup_delta = jnp.take_along_axis(state.layup_pct, offense_ids, axis=1) - static.base_layup_pct
    three_delta = jnp.take_along_axis(state.three_pt_pct, offense_ids, axis=1) - static.base_three_pt_pct
    dunk_delta = jnp.take_along_axis(state.dunk_pct, offense_ids, axis=1) - static.base_dunk_pct
    stacked = jnp.stack([layup_delta, three_delta, dunk_delta], axis=-1)
    return stacked.reshape(stacked.shape[0], -1).astype(jnp.float32)


def build_multi_possession_observation_features_batch(
    static: KernelStatic,
    state: KernelState,
    role_flag_value,
    jnp,
) -> tuple[Any, Any]:
    """Return versioned per-player and global game-context features."""
    batch_size, n_players, _ = state.positions.shape
    role_flag = _broadcast_role_flag_batch(role_flag_value, batch_size, jnp)
    viewer_is_offense = role_flag > 0.0
    viewer_is_team_a = jnp.where(
        viewer_is_offense,
        state.offense_team == TEAM_A,
        state.offense_team == TEAM_B,
    )
    score_diff_a = (
        state.team_a_score.astype(jnp.float32)
        - state.team_b_score.astype(jnp.float32)
    )
    possession_score_norm = jnp.maximum(
        3.0 * state.episode_possession_limit.astype(jnp.float32),
        1.0,
    )
    clock_mode = state.episode_end_mode == jnp.asarray(
        EPISODE_END_GAME_CLOCK, dtype=state.episode_end_mode.dtype
    )
    score_norm = jnp.where(
        clock_mode,
        jnp.asarray(GAME_CLOCK_SCORE_DIFFERENCE_NORMALIZATION, dtype=jnp.float32),
        possession_score_norm,
    )
    relative_score = (
        jnp.where(viewer_is_team_a, score_diff_a, -score_diff_a) / score_norm
    )
    possession_limit = jnp.maximum(
        state.episode_possession_limit.astype(jnp.float32),
        1.0,
    )
    viewer_completed_possessions = jnp.where(
        viewer_is_team_a,
        state.team_a_completed_possessions,
        state.team_b_completed_possessions,
    ).astype(jnp.float32)
    possessions_remaining = jnp.maximum(
        0.0,
        possession_limit - viewer_completed_possessions,
    ) / possession_limit
    episode_budget_remaining = jnp.where(
        clock_mode,
        state.game_clock_remaining.astype(jnp.float32)
        / jnp.asarray(GAME_CLOCK_TIME_NORMALIZATION_SECONDS, dtype=jnp.float32),
        possessions_remaining,
    )
    # Clearance only constrains a live possession. During a dead-ball inbound
    # the receiving side has not yet established possession to clear, so keep
    # this feature aligned with the rule and the UI indicator.
    clearance_required = (
        (state.game_phase == GAME_PHASE_LIVE)
        & (~state.clearance_achieved.astype(jnp.bool_))
    ).astype(jnp.float32)
    inbound_phase = (
        state.game_phase == GAME_PHASE_AWAITING_INBOUND
    ).astype(jnp.float32)
    inbound_countdown = (
        state.inbound_steps_remaining.astype(jnp.float32)
        / jnp.maximum(static.inbound_deadline_steps.astype(jnp.float32), 1.0)
    )
    check_phase = (
        state.game_phase == GAME_PHASE_AWAITING_CHECK
    ).astype(jnp.float32)
    check_countdown = (
        state.check_steps_remaining.astype(jnp.float32)
        / jnp.maximum(static.check_deadline_steps.astype(jnp.float32), 1.0)
    )
    setup_phase = (
        state.game_phase == GAME_PHASE_CHECK_SETUP
    ).astype(jnp.float32)
    setup_countdown = (
        state.check_setup_steps_remaining.astype(jnp.float32)
        / jnp.maximum(static.check_setup_steps.astype(jnp.float32), 1.0)
    )
    # Preserve the v2 observation width (and exact baseline-inbound values)
    # for checkpoint compatibility. This existing dead-ball phase slot now
    # encodes 0=live, 1=inbound, 2=check, 3=check setup; the countdown slot
    # selects the matching normalized clock.
    restart_phase = inbound_phase + (2.0 * check_phase) + (3.0 * setup_phase)
    restart_countdown = jnp.where(
        setup_phase.astype(jnp.bool_),
        setup_countdown,
        jnp.where(
            check_phase.astype(jnp.bool_),
            check_countdown,
            inbound_countdown,
        ),
    )
    globals_vec = jnp.stack(
        [
            relative_score,
            episode_budget_remaining,
            clearance_required,
            restart_phase,
            restart_countdown,
        ],
        axis=-1,
    ).astype(jnp.float32)

    player_ids = jnp.arange(n_players, dtype=jnp.int32)
    is_inbounder = (
        (state.inbound_player[:, None] == player_ids[None, :])
        & (state.inbound_player[:, None] >= 0)
    ).astype(jnp.float32)
    on_court = jnp.any(
        jnp.all(
            state.positions[:, :, None, :] == static.cell_coords[None, None, :, :],
            axis=-1,
        ),
        axis=-1,
    ).astype(jnp.float32)
    players = jnp.stack([is_inbounder, on_court], axis=-1).astype(jnp.float32)
    return players, globals_vec


def build_check_clearance_observation_features_batch(
    static: KernelStatic,
    state: KernelState,
    jnp,
) -> tuple[Any, Any]:
    """Expose the dynamic check geometry only to the new schema.

    The values are zero outside the check setup/pickup phases so a policy does
    not learn an artificial pickup-location signal during live play.
    """
    check_active = (
        (state.game_phase == GAME_PHASE_CHECK_SETUP)
        | (state.game_phase == GAME_PHASE_AWAITING_CHECK)
    )
    check_position = state.check_ball_position.astype(jnp.int32)
    distance = _hex_distance(
        state.positions,
        check_position[:, None, :],
        jnp,
    )
    inside = (
        check_active[:, None]
        & (distance <= static.check_clearance.astype(jnp.int32))
    ).astype(jnp.float32)
    norm_den = jnp.maximum(static.court_norm_den.astype(jnp.float32), 1.0)
    check_position_norm = check_position.astype(jnp.float32) / norm_den
    active_timer = jnp.where(
        state.game_phase == GAME_PHASE_CHECK_SETUP,
        state.check_setup_steps_remaining,
        jnp.where(
            state.game_phase == GAME_PHASE_AWAITING_CHECK,
            state.check_steps_remaining,
            jnp.zeros_like(state.check_steps_remaining),
        ),
    ).astype(jnp.float32)
    globals_vec = jnp.stack(
        [
            jnp.where(check_active, check_position_norm[:, 0], 0.0),
            jnp.where(check_active, check_position_norm[:, 1], 0.0),
            jnp.where(
                check_active,
                static.check_clearance.astype(jnp.float32) / norm_den,
                0.0,
            ),
            jnp.where(
                check_active,
                jnp.zeros_like(state.check_double_violation_count, dtype=jnp.float32),
                0.0,
            ),
            jnp.where(check_active, active_timer / 120.0, 0.0),
        ],
        axis=-1,
    ).astype(jnp.float32)
    return inside[..., None], globals_vec


def initialize_team_clearance_batch(static, state, jnp):
    """Reinitialize an enabled opening after evaluation changes starter/layout.

    This is for fresh evaluation states only, never for restoring latched
    history. Disabled checkpoints retain their existing reset behavior.
    """
    cell_idx, found = _lookup_cell_indices(static.cell_coords, state.positions, jnp)
    outside = static.clearance_by_cell[
        jnp.clip(cell_idx, 0, static.clearance_by_cell.shape[0] - 1)
    ].astype(jnp.bool_) & found
    flags = outside & (_active_role_encoding_batch(static, state, jnp) > 0)
    holder = jnp.clip(state.ball_holder, 0, state.positions.shape[1] - 1)
    ball_clear = (state.ball_holder >= 0) & jnp.take_along_axis(
        flags, holder[:, None], axis=1
    )[:, 0]
    return state._replace(
        offense_clearance=jnp.where(
            static.require_all_offense_clear, flags, state.offense_clearance
        ).astype(jnp.int8),
        clearance_achieved=jnp.where(
            static.require_all_offense_clear, ball_clear, state.clearance_achieved
        ).astype(jnp.int8),
    )


def build_team_clearance_observation_features_batch(static, state, jnp):
    offense = _active_role_encoding_batch(static, state, jnp) > 0
    team_clear = jnp.all(
        (~offense) | state.offense_clearance.astype(jnp.bool_), axis=-1
    )
    ready = (
        team_clear
        & state.clearance_achieved.astype(jnp.bool_)
        & (state.game_phase == GAME_PHASE_LIVE)
    )
    return (
        state.offense_clearance.astype(jnp.float32)[..., None],
        ready.astype(jnp.float32)[:, None],
    )


def build_flat_observation_batch_with_role_flag(
    static: KernelStatic,
    state: KernelState,
    role_flag_value,
    jnp,
    *,
    rebound_win_prob_features: bool = False,
    rebound_target_observation_features: bool = True,
    multi_possession_features: bool = False,
    check_clearance_features: bool = False,
    team_clearance_features: bool = False,
    shooting_skill_features: bool = False,
):
    batch_size = state.positions.shape[0]
    role_flag = _broadcast_role_flag_batch(role_flag_value, batch_size, jnp)[:, None]
    parts = [
        build_observation_vector_batch(
            static,
            state,
            jnp,
            rebound_win_prob_features=rebound_win_prob_features,
            rebound_target_observation_features=rebound_target_observation_features,
        )
    ]
    if multi_possession_features:
        multi_players, multi_globals = build_multi_possession_observation_features_batch(
            static,
            state,
            role_flag_value,
            jnp,
        )
        episode_skills = jnp.stack(
            [
                state.pressure_skill,
                state.steal_skill,
                state.ball_handling_skill,
                state.passing_skill,
            ],
            axis=-1,
        ).astype(jnp.float32)
        parts.extend(
            [
                multi_players.reshape(batch_size, -1),
                multi_globals,
                episode_skills.reshape(batch_size, -1),
                state.shot_contest_skill.astype(jnp.float32),
            ]
        )
        if check_clearance_features:
            clearance_players, clearance_globals = (
                build_check_clearance_observation_features_batch(static, state, jnp)
            )
            parts.extend(
                [
                    clearance_players.reshape(batch_size, -1),
                    clearance_globals,
                ]
            )
    if team_clearance_features:
        team_players, team_globals = build_team_clearance_observation_features_batch(
            static, state, jnp
        )
        parts.extend([team_players.reshape(batch_size, -1), team_globals])
    if shooting_skill_features:
        parts.extend([jnp.where(static.rim_protection_enabled, state.rim_protection_skill, 0.0),
                      jnp.where(static.contested_shooting_enabled, state.contested_shooting_skill, 0.0)])
    parts.extend(
        [
            role_flag,
            build_offense_skill_deltas_batch(static, state, jnp),
        ]
    )
    return jnp.concatenate(parts, axis=1).astype(jnp.float32)


def build_flat_observation_batch(
    static: KernelStatic,
    state: KernelState,
    jnp,
    *,
    rebound_win_prob_features: bool = False,
    rebound_target_observation_features: bool = True,
    multi_possession_features: bool = False,
    check_clearance_features: bool = False,
    team_clearance_features: bool = False,
    shooting_skill_features: bool = False,
):
    return build_flat_observation_batch_with_role_flag(
        static,
        state,
        build_training_role_flags_batch(static, state, jnp),
        jnp,
        rebound_win_prob_features=rebound_win_prob_features,
        rebound_target_observation_features=rebound_target_observation_features,
        multi_possession_features=multi_possession_features,
        check_clearance_features=check_clearance_features,
        shooting_skill_features=shooting_skill_features,
        team_clearance_features=team_clearance_features,
    )


def _scatter_offense_features(static: KernelStatic, state: KernelState, offense_values, n_players: int, jnp):
    batch_size = offense_values.shape[0]
    out = jnp.zeros((batch_size, int(n_players)), dtype=jnp.float32)
    batch_indices = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    return out.at[batch_indices, _active_offense_ids_batch(static, state, jnp)].set(
        offense_values.astype(jnp.float32)
    )


def _nearest_masked_distance(distance_matrix, valid_mask, jnp):
    masked = jnp.where(
        valid_mask,
        distance_matrix,
        jnp.full(distance_matrix.shape, jnp.inf, dtype=jnp.float32),
    )
    nearest = jnp.min(masked, axis=-1)
    return jnp.where(jnp.isfinite(nearest), nearest, jnp.zeros_like(nearest))


def build_token_observation_components_batch(
    static: KernelStatic,
    state: KernelState,
    role_flag_value,
    jnp,
    *,
    rebound_win_prob_features: bool = False,
    rebound_target_observation_features: bool = True,
    multi_possession_features: bool = False,
    check_clearance_features: bool = False,
    team_clearance_features: bool = False,
    shooting_skill_features: bool = False,
):
    """Build set-observation components matching the production token layout."""
    batch_size, n_players, _ = state.positions.shape
    norm_den = static.court_norm_den
    positions_norm = state.positions.astype(jnp.float32) / norm_den
    player_ids = jnp.arange(n_players, dtype=jnp.int32)
    role_encoding = _active_role_encoding_batch(static, state, jnp)
    is_offense = role_encoding > 0.0
    has_ball = (
        (state.ball_holder[:, None] == player_ids[None, :]) & (state.ball_holder[:, None] >= 0)
    ).astype(jnp.float32)

    skill_gate = is_offense.astype(jnp.float32)
    layup = state.layup_pct.astype(jnp.float32) * skill_gate
    three = state.three_pt_pct.astype(jnp.float32) * skill_gate
    dunk = state.dunk_pct.astype(jnp.float32) * skill_gate
    rebound_skill = state.rebound_skill.astype(jnp.float32)
    rebound_skill_specialist = state.rebound_skill_specialist.astype(jnp.float32)

    max_lane_steps = jnp.maximum(static.three_second_max_steps, jnp.asarray(1.0, dtype=jnp.float32))
    lane_steps = jnp.where(
        is_offense,
        state.offense_lane_steps,
        state.defense_lane_steps,
    ).astype(jnp.float32)
    lane_steps_norm = jnp.clip(lane_steps / max_lane_steps, 0.0, 1.0)

    shot_profile = build_shot_profile_batch(static, state, jnp)
    expected_points = jnp.where(
        is_offense,
        shot_profile["expected_points"].astype(jnp.float32),
        jnp.zeros((batch_size, n_players), dtype=jnp.float32),
    )
    offense_ids = _active_offense_ids_batch(static, state, jnp)
    offense_expected_points = jnp.take_along_axis(expected_points, offense_ids, axis=1)
    best_offense_slot = jnp.argmax(offense_expected_points, axis=1)
    best_ep_player = jnp.take_along_axis(offense_ids, best_offense_slot[:, None], axis=1)[:, 0]
    best_ep_pos = jnp.take_along_axis(
        state.positions,
        best_ep_player[:, None, None],
        axis=1,
    )[:, 0, :]

    rebound_features = build_rebound_observation_features_batch(
        static,
        state,
        shot_profile,
        jnp,
        include_win_prob_features=rebound_win_prob_features,
    )
    turnover_probs = _scatter_offense_features(
        static,
        state,
        build_turnover_probabilities_batch(static, state, jnp),
        n_players,
        jnp,
    )
    steal_risks = _scatter_offense_features(
        static,
        state,
        build_pass_steal_probabilities_batch(static, state, jnp),
        n_players,
        jnp,
    )

    ball_pos = _safe_ball_holder_positions(state, jnp)
    ball_pos = jnp.where(
        (
            (state.game_phase == GAME_PHASE_AWAITING_CHECK)
            | (state.game_phase == GAME_PHASE_CHECK_SETUP)
        )[:, None],
        state.check_ball_position,
        ball_pos,
    )
    dist_to_ball = _hex_distance(state.positions, ball_pos[:, None, :], jnp).astype(jnp.float32) / norm_den
    ball_location_known = (
        (state.ball_holder >= 0)
        | (state.game_phase == GAME_PHASE_AWAITING_CHECK)
        | (state.game_phase == GAME_PHASE_CHECK_SETUP)
    )
    dist_to_ball = jnp.where(
        ball_location_known[:, None],
        dist_to_ball,
        jnp.zeros_like(dist_to_ball),
    )
    dist_to_best_ep = _hex_distance(state.positions, best_ep_pos[:, None, :], jnp).astype(jnp.float32) / norm_den

    all_distances = _hex_distance(
        state.positions[:, :, None, :],
        state.positions[:, None, :, :],
        jnp,
    ).astype(jnp.float32)
    opponent_mask = static.opponent_mask.astype(jnp.bool_)[None, :, :]
    same_team_mask = role_encoding[:, :, None] == role_encoding[:, None, :]
    not_self_mask = ~jnp.eye(n_players, dtype=jnp.bool_)[None, :, :]
    dist_to_nearest_opp = _nearest_masked_distance(all_distances, opponent_mask, jnp) / norm_den
    dist_to_nearest_team = _nearest_masked_distance(all_distances, same_team_mask & not_self_mask, jnp) / norm_den

    player_features = [
        positions_norm[..., 0],
        positions_norm[..., 1],
        role_encoding,
        has_ball,
        layup,
        three,
        dunk,
        lane_steps_norm,
        expected_points,
        turnover_probs,
        steal_risks,
        dist_to_ball,
        dist_to_best_ep,
        dist_to_nearest_opp,
        dist_to_nearest_team,
    ]
    if rebound_target_observation_features:
        player_features.append(rebound_features["dist_to_expected_target"])
    player_features.append(rebound_skill)
    if rebound_target_observation_features:
        player_features.append(rebound_skill_specialist)
    if rebound_win_prob_features:
        player_features.append(rebound_features["win_prob"])
    players = jnp.stack(player_features, axis=-1).astype(jnp.float32)

    global_features = [
        state.shot_clock.astype(jnp.float32)
        / jnp.maximum(static.shot_clock_max.astype(jnp.float32), 1.0),
        state.pressure_exposure.astype(jnp.float32),
        jnp.full((batch_size,), static.basket_position[0].astype(jnp.float32) / norm_den, dtype=jnp.float32),
        jnp.full((batch_size,), static.basket_position[1].astype(jnp.float32) / norm_den, dtype=jnp.float32),
    ]
    if rebound_target_observation_features:
        global_features.extend(
            [
                rebound_features["expected_target_q"],
                rebound_features["expected_target_r"],
                rebound_features["target_entropy"],
            ]
        )
    if rebound_win_prob_features:
        global_features.append(rebound_features["orb_prob"])
    globals_vec = jnp.stack(global_features, axis=-1).astype(jnp.float32)
    if multi_possession_features:
        multi_players, multi_globals = build_multi_possession_observation_features_batch(
            static,
            state,
            role_flag_value,
            jnp,
        )
        players = jnp.concatenate([players, multi_players], axis=-1)
        globals_vec = jnp.concatenate([globals_vec, multi_globals], axis=-1)
        episode_skills = jnp.stack(
            [
                state.pressure_skill,
                state.steal_skill,
                state.ball_handling_skill,
                state.passing_skill,
                state.shot_contest_skill,
            ],
            axis=-1,
        ).astype(jnp.float32)
        players = jnp.concatenate([players, episode_skills], axis=-1)
        if check_clearance_features:
            clearance_players, clearance_globals = (
                build_check_clearance_observation_features_batch(static, state, jnp)
            )
            players = jnp.concatenate([players, clearance_players], axis=-1)
            globals_vec = jnp.concatenate([globals_vec, clearance_globals], axis=-1)
    if team_clearance_features:
        team_players, team_globals = build_team_clearance_observation_features_batch(
            static, state, jnp
        )
        players = jnp.concatenate([players, team_players], axis=-1)
        globals_vec = jnp.concatenate([globals_vec, team_globals], axis=-1)
    if shooting_skill_features:
        players = jnp.concatenate([players, jnp.stack([jnp.where(static.rim_protection_enabled, state.rim_protection_skill, 0.0),
                                                     jnp.where(static.contested_shooting_enabled, state.contested_shooting_skill, 0.0)], axis=-1)], axis=-1)
    role_flag = _broadcast_role_flag_batch(role_flag_value, batch_size, jnp)[:, None]
    return players, globals_vec, role_flag


def canonicalize_player_tokens_by_active_role(
    static: KernelStatic,
    state: KernelState,
    player_tokens,
    jnp,
):
    """Order tokens as current offense then current defense for policy heads.

    Attention policies emit one action slot per controlled roster slot and
    select the first or second half of the player tokens from the viewer's
    current offense/defense role. Stable Team A/Team B token order is only
    equivalent while Team A is on offense. Once Team B gains possession, the
    active rosters must be swapped as complete, internally stable blocks so
    that action slot ``i`` still describes controlled roster slot ``i``.

    Raw observation components intentionally remain in stable player-ID order
    for diagnostics. Only the packed policy observation is canonicalized.
    """
    offense_ids = _active_offense_ids_batch(static, state, jnp)
    defense_ids = _active_defense_ids_batch(static, state, jnp)
    token_order = jnp.concatenate([offense_ids, defense_ids], axis=1)
    return jnp.take_along_axis(
        player_tokens,
        token_order[..., None],
        axis=1,
    )


def build_token_observation_batch_with_role_flag(
    static: KernelStatic,
    state: KernelState,
    role_flag_value,
    jnp,
    *,
    rebound_win_prob_features: bool = False,
    rebound_target_observation_features: bool = True,
    multi_possession_features: bool = False,
    check_clearance_features: bool = False,
    team_clearance_features: bool = False,
    shooting_skill_features: bool = False,
):
    players, globals_vec, role_flag = build_token_observation_components_batch(
        static,
        state,
        role_flag_value,
        jnp,
        rebound_win_prob_features=rebound_win_prob_features,
        rebound_target_observation_features=rebound_target_observation_features,
        multi_possession_features=multi_possession_features,
        check_clearance_features=check_clearance_features,
        shooting_skill_features=shooting_skill_features,
        team_clearance_features=team_clearance_features,
    )
    players = canonicalize_player_tokens_by_active_role(
        static,
        state,
        players,
        jnp,
    )
    return jnp.concatenate(
        [
            players.reshape(players.shape[0], -1),
            globals_vec,
            role_flag,
        ],
        axis=1,
    ).astype(jnp.float32)


def build_token_observation_batch(
    static: KernelStatic,
    state: KernelState,
    jnp,
    *,
    rebound_win_prob_features: bool = False,
    rebound_target_observation_features: bool = True,
    multi_possession_features: bool = False,
    check_clearance_features: bool = False,
    team_clearance_features: bool = False,
    shooting_skill_features: bool = False,
):
    return build_token_observation_batch_with_role_flag(
        static,
        state,
        build_training_role_flags_batch(static, state, jnp),
        jnp,
        rebound_win_prob_features=rebound_win_prob_features,
        rebound_target_observation_features=rebound_target_observation_features,
        multi_possession_features=multi_possession_features,
        check_clearance_features=check_clearance_features,
        shooting_skill_features=shooting_skill_features,
        team_clearance_features=team_clearance_features,
    )


def build_policy_observation_batch_with_role_flag(
    static: KernelStatic,
    state: KernelState,
    role_flag_value,
    jnp,
    *,
    model_type: str,
    rebound_win_prob_features: bool = False,
    rebound_target_observation_features: bool = True,
    multi_possession_features: bool = False,
    check_clearance_features: bool = False,
    team_clearance_features: bool = False,
    shooting_skill_features: bool = False,
):
    if str(model_type) == "attention":
        return build_token_observation_batch_with_role_flag(
            static,
            state,
            role_flag_value,
            jnp,
            rebound_win_prob_features=rebound_win_prob_features,
            rebound_target_observation_features=rebound_target_observation_features,
            multi_possession_features=multi_possession_features,
            check_clearance_features=check_clearance_features,
            shooting_skill_features=shooting_skill_features,
            team_clearance_features=team_clearance_features,
        )
    return build_flat_observation_batch_with_role_flag(
        static,
        state,
        role_flag_value,
        jnp,
        rebound_win_prob_features=rebound_win_prob_features,
        rebound_target_observation_features=rebound_target_observation_features,
        multi_possession_features=multi_possession_features,
        check_clearance_features=check_clearance_features,
        shooting_skill_features=shooting_skill_features,
        team_clearance_features=team_clearance_features,
    )


def build_policy_observation_batch(
    static: KernelStatic,
    state: KernelState,
    jnp,
    *,
    model_type: str,
    rebound_win_prob_features: bool = False,
    rebound_target_observation_features: bool = True,
    multi_possession_features: bool = False,
    check_clearance_features: bool = False,
    team_clearance_features: bool = False,
    shooting_skill_features: bool = False,
):
    return build_policy_observation_batch_with_role_flag(
        static,
        state,
        build_training_role_flags_batch(static, state, jnp),
        jnp,
        model_type=model_type,
        rebound_win_prob_features=rebound_win_prob_features,
        rebound_target_observation_features=rebound_target_observation_features,
        multi_possession_features=multi_possession_features,
        check_clearance_features=check_clearance_features,
        shooting_skill_features=shooting_skill_features,
        team_clearance_features=team_clearance_features,
    )


def build_policy_intent_context_batch_with_role_flag(
    static: KernelStatic,
    state: KernelState,
    role_flag_value,
    jnp,
) -> dict[str, Any]:
    """Return the runtime intent context consumed by intent-conditioned policies."""
    batch_size = state.positions.shape[0]
    role_flag = _broadcast_role_flag_batch(role_flag_value, batch_size, jnp)
    is_offense = role_flag > 0.0
    offense_gate = (
        static.enable_intent_learning.astype(jnp.bool_)
        & state.intent_active.astype(jnp.bool_)
    )
    defense_gate = (
        static.enable_defense_intent_learning.astype(jnp.bool_)
        & state.defense_intent_active.astype(jnp.bool_)
    )
    intent_index = jnp.where(is_offense, state.intent_index, state.defense_intent_index)
    intent_gate = jnp.where(is_offense, offense_gate, defense_gate)
    return {
        "intent_index": intent_index.astype(jnp.int32),
        "intent_gate": intent_gate.astype(jnp.float32),
    }


def build_policy_intent_context_batch(
    static: KernelStatic,
    state: KernelState,
    jnp,
) -> dict[str, Any]:
    return build_policy_intent_context_batch_with_role_flag(
        static,
        state,
        build_training_role_flags_batch(static, state, jnp),
        jnp,
    )


def build_aggregated_reward_batch(static: KernelStatic, rewards, jnp):
    scaled = rewards.astype(jnp.float32) * static.training_player_mask[None, :]
    return jnp.sum(scaled, axis=1) * static.task_reward_scale


def _offense_team_reward_vector_single(static: KernelStatic, state: KernelState, offense_value, jnp):
    per_player = offense_value.astype(jnp.float32) / static.offense_ids.shape[0]
    offense_mask = _active_role_encoding_single(static, state, jnp) > 0.0
    return jnp.where(offense_mask, per_player, -per_player)


def _turnover_to_defense_single(static: KernelStatic, state: KernelState, positions, from_player, jax, jnp):
    from_pos = positions[from_player]
    offense_turnover = _active_role_encoding_single(static, state, jnp)[from_player] > 0.0
    active_defense_ids = _active_defense_ids_single(static, state, jax)
    active_offense_ids = _active_offense_ids_single(static, state, jax)
    candidate_ids = jnp.where(offense_turnover, active_defense_ids, active_offense_ids)
    candidate_positions = positions[candidate_ids]
    distances = _hex_distance(from_pos[None, :], candidate_positions, jnp)
    nearest_idx = jnp.argmin(distances)
    return candidate_ids[nearest_idx]


def _pass_steal_probs_single(static: KernelStatic, state: KernelState, jnp):
    batched_state = _single_state_to_batched(state, jnp)
    return build_pass_steal_probabilities_batch(static, batched_state, jnp)[0]


def _pass_steal_contribs_single(static: KernelStatic, state: KernelState, jnp):
    batched_state = _single_state_to_batched(state, jnp)
    return build_pass_steal_contributions_batch(static, batched_state, jnp)[0]


def _pressure_turnover_probs_single(static: KernelStatic, state: KernelState, jax, jnp):
    batched_state = _single_state_to_batched(state, jnp)
    offense_probs = build_turnover_probabilities_batch(static, batched_state, jnp)[0]
    total_prob = jnp.max(offense_probs)

    passer_pos = state.positions[jnp.clip(state.ball_holder, 0, state.positions.shape[0] - 1)]
    defense_positions = state.positions[_active_defense_ids_single(static, state, jax)]
    distances = _hex_distance(passer_pos[None, :], defense_positions, jnp).astype(jnp.float32)
    basket_delta = static.basket_position - passer_pos
    defender_delta = defense_positions - passer_pos[None, :]
    basket_x, basket_y = _axial_to_cartesian(basket_delta[0], basket_delta[1], jnp)
    defender_x, defender_y = _axial_to_cartesian(defender_delta[:, 0], defender_delta[:, 1], jnp)
    basket_mag = jnp.sqrt((basket_x**2) + (basket_y**2))
    defender_mag = jnp.sqrt((defender_x**2) + (defender_y**2))
    safe_den = jnp.where((basket_mag * defender_mag) == 0.0, 1.0, basket_mag * defender_mag)
    cos_angle = ((basket_x * defender_x) + (basket_y * defender_y)) / safe_den
    cos_angle = jnp.where((basket_mag == 0.0) | (defender_mag == 0.0), 0.0, cos_angle)
    valid = (
        jnp.any(state.ball_holder == _active_offense_ids_single(static, state, jax))
        & (distances <= static.defender_pressure_distance)
        & (cos_angle >= 0.0)
    )
    per_defender = static.defender_pressure_turnover_chance * jnp.exp(
        -static.defender_pressure_decay_lambda * jnp.maximum(0.0, distances - 1.0)
    )
    defense_ids = _active_defense_ids_single(static, state, jax)
    safe_holder = jnp.clip(state.ball_holder, 0, state.positions.shape[0] - 1)
    per_defender = _skill_adjust_probability(
        per_defender,
        state.pressure_skill[defense_ids] - state.ball_handling_skill[safe_holder],
        static.pressure_skill_effect_weight,
        jnp,
    )
    return jnp.where(valid, per_defender, 0.0), total_prob


def _positions_in_lane(static: KernelStatic, positions, lane_mask, jnp):
    cell_indices, found = _lookup_cell_indices(static.cell_coords, positions, jnp)
    return found & lane_mask[cell_indices].astype(jnp.bool_)


def _defender_guarding_offense_mask(static: KernelStatic, state: KernelState, positions, jax, jnp):
    defense_positions = positions[_active_defense_ids_single(static, state, jax)]
    offense_positions = positions[_active_offense_ids_single(static, state, jax)]
    # A baseline inbounder is deliberately outside the playable cells until
    # they re-enter. They cannot satisfy the "guarding an offensive player"
    # exemption once a teammate catches the inbound: otherwise a defender one
    # hex inside the basket can camp in the lane while nominally guarding that
    # out-of-bounds player.
    _, offense_on_court = _lookup_cell_indices(
        static.cell_coords,
        offense_positions,
        jnp,
    )
    distances = _hex_distance(
        defense_positions[:, None, :],
        offense_positions[None, :, :],
        jnp,
    ).astype(jnp.float32)
    guarding = jnp.any(
        (distances <= static.defender_guard_distance) & offense_on_court[None, :],
        axis=1,
    )
    return jnp.where(static.defender_guard_distance > 0.0, guarding, jnp.zeros_like(guarding))


def _apply_offensive_three_seconds_single(static: KernelStatic, state: KernelState, actions, jax, jnp):
    n_players = state.positions.shape[0]
    player_ids = jnp.arange(n_players, dtype=jnp.int32)
    enabled = static.offensive_three_seconds_enabled.astype(jnp.bool_)
    in_lane = _positions_in_lane(static, state.positions, static.offensive_lane_by_cell, jnp)
    offense_mask = _active_role_encoding_single(static, state, jnp) > 0.0
    updated_steps = jnp.where(
        offense_mask & in_lane,
        state.offense_lane_steps + 1.0,
        jnp.zeros_like(state.offense_lane_steps),
    )
    updated_steps = jnp.where(enabled, updated_steps, state.offense_lane_steps)

    has_ball = player_ids == state.ball_holder
    threshold = static.three_second_max_steps
    # A player may occupy the lane for the configured number of complete
    # simulation ticks. Remaining for one additional tick is the violation.
    non_holder_violation = offense_mask & in_lane & (~has_ball) & (updated_steps > threshold)
    holder_violation = (
        offense_mask
        & in_lane
        & has_ball
        & (updated_steps > threshold)
        & (actions != ActionType.SHOOT.value)
    )
    violation_mask = enabled & (non_holder_violation | holder_violation)
    has_violation = jnp.any(violation_mask)
    violating_player = jnp.argmax(violation_mask.astype(jnp.int32)).astype(jnp.int32)
    turnover_from = jnp.where(
        state.ball_holder >= 0,
        state.ball_holder,
        violating_player,
    )
    new_holder = jnp.where(
        has_violation,
        _turnover_to_defense_single(static, state, state.positions, turnover_from, jax, jnp),
        state.ball_holder,
    )
    next_state = _replace_state(
        state,
        ball_holder=new_holder,
        offense_lane_steps=updated_steps,
    )
    return next_state, has_violation, jnp.where(has_violation, violating_player, jnp.asarray(-1, dtype=jnp.int32))


def _apply_defensive_lane_rule_single(static: KernelStatic, state: KernelState, *, shot_active, jax, jnp):
    enabled = static.illegal_defense_enabled.astype(jnp.bool_) & (~shot_active)
    n_players = state.positions.shape[0]
    player_ids = jnp.arange(n_players, dtype=jnp.int32)
    defense_mask = _active_role_encoding_single(static, state, jnp) < 0.0
    in_lane = _positions_in_lane(static, state.positions, static.defensive_lane_by_cell, jnp)
    guarding_by_defender = _defender_guarding_offense_mask(static, state, state.positions, jax, jnp)
    guarding = jnp.zeros((n_players,), dtype=jnp.bool_)
    guarding = guarding.at[_active_defense_ids_single(static, state, jax)].set(guarding_by_defender)
    should_increment = defense_mask & in_lane & (~guarding)
    updated_steps = jnp.where(
        should_increment,
        state.defense_lane_steps + 1.0,
        jnp.zeros_like(state.defense_lane_steps),
    )
    updated_steps = jnp.where(enabled, updated_steps, state.defense_lane_steps)
    violation_mask = enabled & should_increment & (updated_steps > static.three_second_max_steps)
    has_violation = jnp.any(violation_mask)
    violating_player = jnp.argmax(violation_mask.astype(jnp.int32)).astype(jnp.int32)
    updated_steps = jnp.where(
        has_violation & (player_ids == violating_player),
        jnp.zeros_like(updated_steps),
        updated_steps,
    )
    next_state = _replace_state(
        state,
        defense_lane_steps=updated_steps,
        offense_score=state.offense_score
        + ((state.offense_team == TEAM_A).astype(jnp.float32) * has_violation.astype(jnp.float32)),
        defense_score=state.defense_score
        + ((state.offense_team == TEAM_B).astype(jnp.float32) * has_violation.astype(jnp.float32)),
        team_a_score=state.team_a_score
        + ((state.offense_team == TEAM_A).astype(jnp.float32) * has_violation.astype(jnp.float32)),
        team_b_score=state.team_b_score
        + ((state.offense_team == TEAM_B).astype(jnp.float32) * has_violation.astype(jnp.float32)),
    )
    return next_state, has_violation, jnp.where(has_violation, violating_player, jnp.asarray(-1, dtype=jnp.int32))


def _resolve_movement_single(static: KernelStatic, state: KernelState, actions, key, jax, jnp):
    n_players = state.positions.shape[0]
    current_positions = state.positions
    ball_holder = state.ball_holder
    move_keys = jax.random.uniform(key, shape=(n_players,), minval=0.0, maxval=1.0)

    intended_dest = current_positions
    requested_move = (actions >= MOVE_ACTION_START) & (actions < MOVE_ACTION_END)
    direction_idx = jnp.clip(actions - MOVE_ACTION_START, 0, 5)
    deltas = static.hex_directions[direction_idx]
    proposed = current_positions + deltas

    _, proposed_found = _lookup_cell_indices(static.cell_coords, proposed, jnp)
    reentering_inbounder = (
        (jnp.arange(n_players, dtype=jnp.int32) == state.inbound_player)
        & (state.inbound_player >= 0)
        & (state.game_phase == GAME_PHASE_LIVE)
        & (~_lookup_cell_indices(static.cell_coords, current_positions, jnp)[1])
    )
    basket_collision = (
        jnp.all(proposed == static.basket_position, axis=-1)
        & (~static.allow_dunks.astype(jnp.bool_))
        & (~reentering_inbounder)
    )
    stable_team_a = jnp.any(
        jnp.arange(n_players, dtype=jnp.int32)[:, None]
        == static.offense_ids[None, :],
        axis=1,
    )
    active_defender = jnp.where(
        state.offense_team == TEAM_A,
        ~stable_team_a,
        stable_team_a,
    )
    check_position = _active_check_ball_position_single(static, state, jnp)
    targets_check = jnp.all(proposed == check_position[None, :], axis=-1)
    target_clearance_distance = _hex_distance(
        proposed,
        check_position[None, :],
        jnp,
    )
    current_clearance_distance = _hex_distance(
        current_positions,
        check_position[None, :],
        jnp,
    )
    targets_clearance = (
        target_clearance_distance <= static.check_clearance.astype(jnp.int32)
    )
    currently_inside_clearance = (
        current_clearance_distance <= static.check_clearance.astype(jnp.int32)
    )
    setup_entry_forbidden = (
        (state.game_phase == GAME_PHASE_CHECK_SETUP)
        & jnp.where(
            static.check_clearance.astype(jnp.bool_),
            active_defender
            & jnp.where(
                currently_inside_clearance,
                target_clearance_distance <= current_clearance_distance,
                targets_clearance,
            ),
            targets_check,
        )
    )
    pickup_defense_entry_forbidden = (
        (state.game_phase == GAME_PHASE_AWAITING_CHECK)
        & active_defender
        & jnp.where(
            static.check_clearance.astype(jnp.bool_),
            targets_clearance,
            targets_check,
        )
    )
    protected_check_entry = setup_entry_forbidden | pickup_defense_entry_forbidden
    valid_move = (
        requested_move
        & proposed_found
        & (~basket_collision)
        & (~protected_check_entry)
    )
    intended_dest = jnp.where(valid_move[:, None], proposed, intended_dest)

    ball_holder_turnover = requested_move & (~valid_move) & (jnp.arange(n_players) == ball_holder)
    turnover_any = jnp.any(ball_holder_turnover)
    turnover_player = jnp.argmax(ball_holder_turnover.astype(jnp.int32))
    ball_holder = jnp.where(
        turnover_any,
        _turnover_to_defense_single(static, state, current_positions, turnover_player, jax, jnp),
        ball_holder,
    )

    occupied_start = jnp.all(intended_dest[:, None, :] == current_positions[None, :, :], axis=-1)
    occupied_by_other = requested_move & jnp.any(
        occupied_start & (~jnp.eye(n_players, dtype=jnp.bool_)),
        axis=1,
    )
    valid_move = valid_move & (~occupied_by_other)
    intended_dest = jnp.where(valid_move[:, None], proposed, current_positions)

    final_positions = current_positions
    player_ids = jnp.arange(n_players)
    for dest_idx in range(static.cell_coords.shape[0]):
        dest = static.cell_coords[dest_idx]
        contenders = valid_move & jnp.all(intended_dest == dest, axis=-1)
        static_occupant = (~valid_move) & jnp.all(current_positions == dest, axis=-1)
        move_count = jnp.sum(contenders.astype(jnp.int32))
        # An inbounder entering from outside has priority over an ordinary
        # on-court player simultaneously targeting the same empty cell.  This
        # prevents another mover from repeatedly taking the only available
        # entry cell and stranding the inbounder behind the baseline.
        reentry_contenders = contenders & reentering_inbounder
        has_reentry_contender = jnp.any(reentry_contenders)
        random_winner_idx = jnp.argmax(
            jnp.where(contenders, move_keys, -jnp.ones_like(move_keys))
        )
        reentry_winner_idx = jnp.argmax(reentry_contenders.astype(jnp.int32))
        winner_idx = jnp.where(
            has_reentry_contender,
            reentry_winner_idx,
            random_winner_idx,
        )
        winner_mask = contenders & (player_ids == winner_idx)
        single_move = contenders & (move_count == 1) & (~jnp.any(static_occupant))
        collision_move = winner_mask & (move_count > 1) & (~jnp.any(static_occupant))
        applied = single_move | collision_move
        final_positions = jnp.where(applied[:, None], jnp.broadcast_to(dest, final_positions.shape), final_positions)

    turnover_player = jnp.where(
        turnover_any,
        turnover_player,
        jnp.asarray(-1, dtype=jnp.int32),
    )
    return final_positions, ball_holder, turnover_any, turnover_player


def _return_pending_inbounder_to_court_single(
    static: KernelStatic,
    state: KernelState,
    jnp,
):
    """Place an outside pending inbounder on the nearest free legal cell.

    This is used only when another dead-ball boundary occurs before that player
    re-enters. It supports both baseline and sideline inbound coordinates.
    """
    n_players = state.positions.shape[0]
    safe_player = jnp.clip(state.inbound_player, 0, n_players - 1)
    pending_position = state.positions[safe_player]
    _, pending_on_court = _lookup_cell_indices(
        static.cell_coords,
        pending_position[None, :],
        jnp,
    )
    needs_return = (state.inbound_player >= 0) & (~pending_on_court[0])

    player_ids = jnp.arange(n_players, dtype=jnp.int32)
    other_positions = jnp.where(
        (player_ids == safe_player)[:, None],
        jnp.broadcast_to(pending_position, state.positions.shape),
        state.positions,
    )
    occupied = jnp.any(
        jnp.all(
            static.cell_coords[:, None, :] == other_positions[None, :, :],
            axis=-1,
        ),
        axis=1,
    )
    legal = ~occupied
    distances = _hex_distance(
        static.cell_coords,
        pending_position[None, :],
        jnp,
    ).astype(jnp.int32)
    tie_break = jnp.arange(static.cell_coords.shape[0], dtype=jnp.int32)
    score = (distances * (static.cell_coords.shape[0] + 1)) + tie_break
    return_idx = jnp.argmin(
        jnp.where(legal, score, jnp.full_like(score, 1_000_000))
    )
    return_position = static.cell_coords[return_idx]
    updated_position = jnp.where(needs_return, return_position, pending_position)
    return state.positions.at[safe_player].set(updated_position)


def _select_inbounder_single(
    static: KernelStatic,
    positions,
    receiving_team,
    inbound_selection_key,
    jax,
    jnp,
):
    return _select_inbounder_at_position_single(
        static,
        positions,
        receiving_team,
        static.inbound_position,
        inbound_selection_key,
        jax,
        jnp,
    )


def _select_inbounder_at_position_single(
    static: KernelStatic,
    positions,
    receiving_team,
    inbound_position,
    inbound_selection_key,
    jax,
    jnp,
):
    """Select a closest receiving player, breaking equal distances uniformly."""
    receiving_ids = jnp.where(
        receiving_team == TEAM_A,
        static.offense_ids,
        static.defense_ids,
    )
    distances = _hex_distance(
        positions[receiving_ids],
        inbound_position[None, :],
        jnp,
    )
    closest_distance = jnp.min(distances)
    tied_for_closest = distances == closest_distance
    # There can be more than two equally near teammates. A uniform draw among
    # all tied candidates generalizes the requested coin flip without using
    # stable roster order as a hidden tie-break.
    tie_scores = jax.random.uniform(inbound_selection_key, shape=distances.shape)
    selected_index = jnp.argmax(
        jnp.where(tied_for_closest, tie_scores, -jnp.ones_like(tie_scores))
    )
    return receiving_ids[selected_index]


def _prepare_inbound_positions_single(
    static: KernelStatic,
    state: KernelState,
    receiving_team,
    inbound_position,
    inbound_selection_key,
    jax,
    jnp,
):
    restored_positions = _return_pending_inbounder_to_court_single(
        static,
        state,
        jnp,
    )
    inbounder = _select_inbounder_at_position_single(
        static,
        restored_positions,
        receiving_team,
        inbound_position,
        inbound_selection_key,
        jax,
        jnp,
    )
    inbound_positions = restored_positions.at[inbounder].set(
        inbound_position
    )
    return restored_positions, inbound_positions, inbounder


def _active_check_ball_position_single(static: KernelStatic, state: KernelState, jnp):
    """Return the per-check pickup tile, preserving radius-zero behavior."""
    return jnp.where(
        static.check_clearance > 0,
        state.check_ball_position,
        static.check_position,
    ).astype(jnp.int32)


def _sample_check_ball_position_single(static: KernelStatic, selection_key, jax, jnp):
    """Choose an eligible location for a nonzero-clearance check."""
    candidate = static.check_candidate_mask.astype(jnp.bool_)
    scores = jax.random.uniform(selection_key, shape=candidate.shape)
    sampled_index = jnp.argmax(
        jnp.where(candidate, scores, -jnp.ones_like(scores))
    )
    sampled = static.cell_coords[sampled_index].astype(jnp.int32)
    nonzero_clearance_position = jnp.where(
        static.random_check_location.astype(jnp.bool_),
        sampled,
        static.check_anchor_position,
    )
    return jnp.where(
        static.check_clearance > 0,
        nonzero_clearance_position,
        static.check_position,
    ).astype(jnp.int32)


def _prepare_check_positions_single(
    static: KernelStatic,
    state: KernelState,
    relocation_key,
    jax,
    jnp,
):
    """Apply legacy ball-cell relocation only when clearance is disabled."""
    restored_positions = _return_pending_inbounder_to_court_single(
        static,
        state,
        jnp,
    )
    n_players = restored_positions.shape[0]
    player_ids = jnp.arange(n_players, dtype=jnp.int32)
    on_check = jnp.all(
        restored_positions == _active_check_ball_position_single(static, state, jnp)[None, :],
        axis=-1,
    )
    has_occupant = jnp.any(on_check)
    occupant = jnp.argmax(on_check.astype(jnp.int32)).astype(jnp.int32)
    safe_occupant = jnp.clip(occupant, 0, n_players - 1)

    other_occupied = jnp.any(
        jnp.all(
            static.cell_coords[:, None, :] == restored_positions[None, :, :],
            axis=-1,
        )
        & (player_ids[None, :] != safe_occupant),
        axis=1,
    )
    is_check_cell = jnp.all(
        static.cell_coords
        == _active_check_ball_position_single(static, state, jnp)[None, :],
        axis=-1,
    )
    legal = (~other_occupied) & (~is_check_cell)
    legal = legal & (
        static.allow_dunks.astype(jnp.bool_)
        | (~jnp.all(static.cell_coords == static.basket_position[None, :], axis=-1))
    )
    distances = _hex_distance(
        static.cell_coords,
        _active_check_ball_position_single(static, state, jnp)[None, :],
        jnp,
    ).astype(jnp.int32)
    nearest_distance = jnp.min(
        jnp.where(legal, distances, jnp.full_like(distances, 1_000_000))
    )
    tied = legal & (distances == nearest_distance)
    tie_scores = jax.random.uniform(relocation_key, shape=distances.shape)
    destination_idx = jnp.argmax(
        jnp.where(tied, tie_scores, -jnp.ones_like(tie_scores))
    )
    destination = static.cell_coords[destination_idx]
    relocated = restored_positions.at[safe_occupant].set(destination)
    legacy_positions = jnp.where(has_occupant, relocated, restored_positions)
    return jnp.where(
        static.check_clearance > 0,
        restored_positions,
        legacy_positions,
    )


def _clear_reentered_inbound_metadata_single(
    static: KernelStatic,
    state: KernelState,
    jnp,
):
    safe_player = jnp.clip(
        state.inbound_player,
        0,
        state.positions.shape[0] - 1,
    )
    _, found = _lookup_cell_indices(
        static.cell_coords,
        state.positions[safe_player][None, :],
        jnp,
    )
    reentered = (state.inbound_player >= 0) & found[0]
    return _replace_state(
        state,
        inbound_team=jnp.where(
            reentered,
            jnp.asarray(-1, dtype=jnp.int8),
            state.inbound_team,
        ),
        inbound_player=jnp.where(
            reentered,
            jnp.asarray(-1, dtype=jnp.int32),
            state.inbound_player,
        ),
        inbound_reason=jnp.where(
            reentered,
            jnp.asarray(POSSESSION_END_NONE, dtype=jnp.int32),
            state.inbound_reason,
        ),
    )


def _holder_controls_three_point_single(
    static: KernelStatic,
    state: KernelState,
    offense_team,
    jnp,
):
    """Whether the designated offense controls the ball beyond the arc."""
    n_players = state.positions.shape[0]
    safe_holder = jnp.clip(state.ball_holder, 0, n_players - 1)
    offense_ids = jnp.where(
        offense_team == TEAM_A,
        static.offense_ids,
        static.defense_ids,
    )
    holder_is_offense = jnp.any(offense_ids == state.ball_holder)
    cell_idx, found = _lookup_cell_indices(
        static.cell_coords,
        state.positions[safe_holder][None, :],
        jnp,
    )
    outside_arc = static.clearance_by_cell[
        jnp.clip(cell_idx[0], 0, static.clearance_by_cell.shape[0] - 1)
    ].astype(jnp.bool_)
    return (
        (state.ball_holder >= 0)
        & holder_is_offense
        & found[0]
        & outside_arc
    )


def _offense_clearance_at_positions_single(static, state, jnp):
    cell_idx, found = _lookup_cell_indices(static.cell_coords, state.positions, jnp)
    outside = (
        static.clearance_by_cell[
            jnp.clip(cell_idx, 0, static.clearance_by_cell.shape[0] - 1)
        ].astype(jnp.bool_)
        & found
    )
    offense = _active_role_encoding_single(static, state, jnp) > 0
    return (outside & offense & static.require_all_offense_clear).astype(jnp.int8)


def _latch_offense_clearance_single(static, state, jnp):
    return _replace_state(
        state,
        offense_clearance=(
            state.offense_clearance
            | _offense_clearance_at_positions_single(static, state, jnp)
        ).astype(jnp.int8),
    )


def _team_clearance_satisfied_single(static, state, jnp):
    offense = _active_role_encoding_single(static, state, jnp) > 0
    return jnp.all((~offense) | state.offense_clearance.astype(jnp.bool_))


def _apply_clearance_for_current_holder_single(
    static: KernelStatic,
    state: KernelState,
    jnp,
):
    holder_cleared = _holder_controls_three_point_single(
        static,
        state,
        state.offense_team,
        jnp,
    )
    can_clear = (
        static.enable_multi_possession.astype(jnp.bool_)
        & (state.game_phase == GAME_PHASE_LIVE)
        & holder_cleared
    )
    return _replace_state(
        state,
        clearance_achieved=(
            state.clearance_achieved.astype(jnp.bool_) | can_clear
        ).astype(jnp.int8),
    )


def _finalize_possession_single(
    static: KernelStatic,
    state: KernelState,
    *,
    possession_ended,
    possession_end_reason,
    next_offense_team,
    requires_inbound,
    inbound_selection_key,
    jax,
    jnp,
):
    """Advance the game-level state after one completed possession.

    Dead-ball endings either designate and relocate the nearest inbounder, or
    (for the no-inbounds experiment) give a uniformly sampled receiving player
    the ball in place. Live rebounds and steals retain their winner, immediately
    become the next possession, and derive clearance from the new holder's
    actual location.
    """
    multi = static.enable_multi_possession.astype(jnp.bool_)
    possession_ended = possession_ended.astype(jnp.bool_)
    advance = multi & possession_ended
    completed = state.completed_possessions + advance.astype(jnp.int32)
    completed_by_team_a = advance & (state.offense_team == TEAM_A)
    completed_by_team_b = advance & (state.offense_team == TEAM_B)
    team_a_completed = (
        state.team_a_completed_possessions
        + completed_by_team_a.astype(jnp.int32)
    )
    team_b_completed = (
        state.team_b_completed_possessions
        + completed_by_team_b.astype(jnp.int32)
    )
    regulation_quota_complete = (
        (team_a_completed >= state.episode_possession_limit)
        & (team_b_completed >= state.episode_possession_limit)
    )
    scores_tied = state.team_a_score == state.team_b_score
    already_overtime = state.overtime_round > 0
    possession_end_mode = static.episode_end_mode == jnp.asarray(
        EPISODE_END_POSSESSIONS, dtype=jnp.int8
    )
    overtime_pair_done = (
        possession_end_mode
        & already_overtime
        & advance
        & (state.overtime_possessions_completed >= 1)
    )
    regulation_boundary = advance & regulation_quota_complete & (~already_overtime)
    regulation_boundary = regulation_boundary & possession_end_mode
    start_overtime = regulation_boundary & scores_tied
    tied_overtime_cap_reached = (
        overtime_pair_done
        & scores_tied
        & (state.overtime_round >= state.episode_overtime_round_cap)
    )
    continue_overtime = overtime_pair_done & scores_tied & (~tied_overtime_cap_reached)
    game_done = (
        (regulation_boundary & (~scores_tied))
        | (overtime_pair_done & (~scores_tied))
        | tied_overtime_cap_reached
    )
    next_overtime_round = jnp.where(
        start_overtime,
        jnp.asarray(1, dtype=jnp.int32),
        jnp.where(
            continue_overtime,
            state.overtime_round + jnp.asarray(1, dtype=jnp.int32),
            state.overtime_round,
        ),
    )
    next_overtime_starting_team = jnp.where(
        start_overtime,
        state.starting_offense_team,
        jnp.where(
            continue_overtime,
            1 - state.overtime_starting_team,
            state.overtime_starting_team,
        ),
    ).astype(jnp.int8)
    next_overtime_possessions_completed = jnp.where(
        start_overtime | continue_overtime,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.where(
            possession_end_mode & already_overtime & advance,
            state.overtime_possessions_completed + jnp.asarray(1, dtype=jnp.int32),
            state.overtime_possessions_completed,
        ),
    )
    effective_next_offense_team = jnp.where(
        start_overtime | continue_overtime,
        next_overtime_starting_team,
        next_offense_team,
    ).astype(jnp.int8)
    (
        inbound_key,
        check_relocation_key,
        check_location_key,
        direct_handoff_key,
        offense_intent_key,
        defense_intent_key,
        intent_visible_key,
    ) = jax.random.split(inbound_selection_key, 7)
    next_offense_intent = _sample_role_intent_single(
        static,
        static.enable_intent_learning,
        static.intent_null_prob,
        offense_intent_key,
        jax,
        jnp,
    )
    next_defense_intent = _sample_role_intent_single(
        static,
        static.enable_defense_intent_learning,
        static.defense_intent_null_prob,
        defense_intent_key,
        jax,
        jnp,
    )
    next_intent_visible_to_defense = (
        static.enable_intent_learning.astype(jnp.bool_)
        & (jax.random.uniform(intent_visible_key) < static.intent_visible_to_defense_prob)
    ).astype(jnp.int8)
    # This is a multi-possession experiment. `advance` is false in legacy
    # single-possession mode, so this branch cannot alter that lifecycle.
    use_inbounds = (
        (~static.enable_multi_possession.astype(jnp.bool_))
        | static.multi_possession_use_inbounds.astype(jnp.bool_)
    )
    is_made_basket = possession_end_reason == jnp.asarray(
        POSSESSION_END_MADE_BASKET,
        dtype=jnp.int32,
    )
    is_check_violation = possession_end_reason == jnp.asarray(
        POSSESSION_END_CHECK_VIOLATION,
        dtype=jnp.int32,
    )
    made_restart_is_inbound = (
        static.made_basket_restart_mode
        == jnp.asarray(MADE_BASKET_RESTART_BASELINE_INBOUND, dtype=jnp.int8)
    ) & use_inbounds
    made_restart_is_check = static.made_basket_restart_mode == jnp.asarray(
        MADE_BASKET_RESTART_CHECK,
        dtype=jnp.int8,
    )
    made_restart_is_direct = (
        static.made_basket_restart_mode
        == jnp.asarray(MADE_BASKET_RESTART_DIRECT_HANDOFF, dtype=jnp.int8)
    ) | (
        (
            static.made_basket_restart_mode
            == jnp.asarray(MADE_BASKET_RESTART_BASELINE_INBOUND, dtype=jnp.int8)
        )
        & (~use_inbounds)
    )
    check_restart = advance & (~game_done) & is_made_basket & made_restart_is_check
    check_setup = check_restart & (static.check_setup_steps > 0)
    awaiting_check = check_restart & (~check_setup)
    awaiting_inbound = (
        advance
        & (~game_done)
        & requires_inbound.astype(jnp.bool_)
        & jnp.where(is_made_basket, made_restart_is_inbound, use_inbounds)
    )
    direct_dead_ball_handoff = (
        advance
        & (~game_done)
        & requires_inbound.astype(jnp.bool_)
        & jnp.where(is_made_basket, made_restart_is_direct, ~use_inbounds)
    )
    live_handoff = (
        advance
        & (~game_done)
        & (~requires_inbound.astype(jnp.bool_))
        & (~check_restart)
    )
    active_check_position = _active_check_ball_position_single(static, state, jnp)
    check_violation_inbound_position = _select_technical_inbound_position_single(
        static,
        active_check_position,
        check_relocation_key,
        jax,
        jnp,
    )
    dead_ball_inbound_position = jnp.where(
        is_check_violation,
        check_violation_inbound_position,
        static.inbound_position,
    )
    (
        restored_positions,
        inbound_positions,
        selected_inbounder,
    ) = _prepare_inbound_positions_single(
        static,
        state,
        effective_next_offense_team,
        dead_ball_inbound_position,
        inbound_key,
        jax,
        jnp,
    )
    sampled_check_position = _sample_check_ball_position_single(
        static,
        check_location_key,
        jax,
        jnp,
    )
    check_positions = _prepare_check_positions_single(
        static,
        _replace_state(
            state,
            positions=restored_positions,
            check_ball_position=sampled_check_position,
        ),
        check_relocation_key,
        jax,
        jnp,
    )
    boundary_positions = jnp.where(
        advance,
        jnp.where(
            check_restart,
            check_positions,
            jnp.where(
                awaiting_inbound,
                inbound_positions,
                # A live turnover or direct handoff can interrupt the prior
                # inbounder's re-entry. Restore that player before clearing
                # the inbound metadata below; otherwise their out-of-bounds
                # coordinate can remain stranded after the boundary.
                restored_positions,
            ),
        ),
        state.positions,
    )
    receiving_player_ids = jnp.where(
        effective_next_offense_team == TEAM_A,
        static.offense_ids,
        static.defense_ids,
    )
    direct_handoff_player = receiving_player_ids[
        jax.random.randint(
            direct_handoff_key,
            shape=(),
            minval=0,
            maxval=receiving_player_ids.shape[0],
        )
    ].astype(jnp.int32)
    next_ball_holder = jnp.where(
        check_restart,
        jnp.asarray(-1, dtype=jnp.int32),
        jnp.where(
            awaiting_inbound,
            selected_inbounder.astype(jnp.int32),
            jnp.where(
                direct_dead_ball_handoff,
                direct_handoff_player,
                state.ball_holder,
            ),
        ),
    )
    next_live_state = _replace_state(
        state,
        positions=boundary_positions,
        ball_holder=next_ball_holder,
    )
    next_holder_cleared = _holder_controls_three_point_single(
        static,
        next_live_state,
        effective_next_offense_team,
        jnp,
    )
    reset_possession_state = advance
    next_state = _replace_state(
        state,
        positions=boundary_positions,
        ball_holder=next_ball_holder,
        shot_clock=jnp.where(advance, static.shot_clock_max, state.shot_clock),
        pressure_exposure=jnp.where(advance, jnp.asarray(0.0, dtype=jnp.float32), state.pressure_exposure),
        offense_lane_steps=jnp.where(
            reset_possession_state,
            jnp.zeros_like(state.offense_lane_steps),
            state.offense_lane_steps,
        ),
        defense_lane_steps=jnp.where(
            reset_possession_state,
            jnp.zeros_like(state.defense_lane_steps),
            state.defense_lane_steps,
        ),
        assist_active=jnp.where(reset_possession_state, jnp.asarray(0, dtype=jnp.int8), state.assist_active),
        assist_passer=jnp.where(reset_possession_state, jnp.asarray(-1, dtype=jnp.int32), state.assist_passer),
        assist_recipient=jnp.where(reset_possession_state, jnp.asarray(-1, dtype=jnp.int32), state.assist_recipient),
        assist_expires_at=jnp.where(reset_possession_state, jnp.asarray(-1, dtype=jnp.int32), state.assist_expires_at),
        # A multi-possession boundary creates a fresh offensive segment. This
        # provisional sampled intent keeps the new offense conditioned during
        # an inbound and lets the learned selector replace it on that team's
        # first action tick.
        intent_index=jnp.where(advance, next_offense_intent["index"], state.intent_index),
        intent_active=jnp.where(advance, next_offense_intent["active"], state.intent_active),
        intent_age=jnp.where(advance, next_offense_intent["age"], state.intent_age),
        intent_commitment_remaining=jnp.where(
            advance,
            next_offense_intent["commitment_remaining"],
            state.intent_commitment_remaining,
        ),
        intent_visible_to_defense=jnp.where(
            advance,
            next_intent_visible_to_defense,
            state.intent_visible_to_defense,
        ),
        defense_intent_index=jnp.where(
            advance,
            next_defense_intent["index"],
            state.defense_intent_index,
        ),
        defense_intent_active=jnp.where(
            advance,
            next_defense_intent["active"],
            state.defense_intent_active,
        ),
        defense_intent_age=jnp.where(
            advance,
            next_defense_intent["age"],
            state.defense_intent_age,
        ),
        defense_intent_commitment_remaining=jnp.where(
            advance,
            next_defense_intent["commitment_remaining"],
            state.defense_intent_commitment_remaining,
        ),
        rebound_reward_advance_paid=jnp.where(
            reset_possession_state,
            jnp.asarray(0.0, dtype=jnp.float32),
            state.rebound_reward_advance_paid,
        ),
        offense_team=jnp.where(advance, effective_next_offense_team, state.offense_team),
        team_a_completed_possessions=team_a_completed,
        team_b_completed_possessions=team_b_completed,
        completed_possessions=completed,
        overtime_round=next_overtime_round,
        overtime_possessions_completed=next_overtime_possessions_completed,
        overtime_starting_team=next_overtime_starting_team,
        live_possession_steps=jnp.where(
            advance,
            jnp.asarray(0, dtype=jnp.int32),
            state.live_possession_steps,
        ),
        possession_game_clock_seconds=jnp.where(
            advance,
            jnp.asarray(0, dtype=jnp.int32),
            state.possession_game_clock_seconds,
        ),
        game_phase=jnp.where(
            check_restart,
            jnp.where(
                check_setup,
                jnp.asarray(GAME_PHASE_CHECK_SETUP, dtype=jnp.int8),
                jnp.asarray(GAME_PHASE_AWAITING_CHECK, dtype=jnp.int8),
            ),
            jnp.where(
                awaiting_inbound,
                jnp.asarray(GAME_PHASE_AWAITING_INBOUND, dtype=jnp.int8),
                jnp.asarray(GAME_PHASE_LIVE, dtype=jnp.int8),
            ),
        ),
        inbound_team=jnp.where(
            awaiting_inbound,
                effective_next_offense_team,
            jnp.where(
                advance,
                jnp.asarray(-1, dtype=jnp.int8),
                state.inbound_team,
            ),
        ),
        inbound_player=jnp.where(
            awaiting_inbound,
            selected_inbounder.astype(jnp.int32),
            jnp.where(
                advance,
                jnp.asarray(-1, dtype=jnp.int32),
                state.inbound_player,
            ),
        ),
        inbound_reason=jnp.where(
            awaiting_inbound,
            possession_end_reason.astype(jnp.int32),
            jnp.where(
                advance,
                jnp.asarray(POSSESSION_END_NONE, dtype=jnp.int32),
                state.inbound_reason,
            ),
        ),
        inbound_steps_remaining=jnp.where(
            awaiting_inbound,
            static.inbound_deadline_steps.astype(jnp.int32),
            jnp.where(
                advance,
                jnp.asarray(0, dtype=jnp.int32),
                state.inbound_steps_remaining,
            ),
        ),
        check_team=jnp.where(
            check_restart,
            effective_next_offense_team,
            jnp.where(
                advance,
                jnp.asarray(-1, dtype=jnp.int8),
                state.check_team,
            ),
        ),
        check_ball_position=jnp.where(
            check_restart,
            sampled_check_position,
            jnp.where(
                advance,
                static.check_position,
                state.check_ball_position,
            ),
        ),
        # Keep the field in serialized state trees for legacy checkpoints.
        # Defense-only clearance has no retry counter.
        check_double_violation_count=jnp.asarray(0, dtype=jnp.int32),
        check_setup_steps_remaining=jnp.where(
            check_setup,
            static.check_setup_steps.astype(jnp.int32),
            jnp.where(
                advance,
                jnp.asarray(0, dtype=jnp.int32),
                state.check_setup_steps_remaining,
            ),
        ),
        check_steps_remaining=jnp.where(
            awaiting_check,
            static.check_deadline_steps.astype(jnp.int32),
            jnp.where(
                advance,
                jnp.asarray(0, dtype=jnp.int32),
                state.check_steps_remaining,
            ),
        ),
        check_steps_elapsed=jnp.where(
            advance,
            jnp.asarray(0, dtype=jnp.int32),
            state.check_steps_elapsed,
        ),
        clearance_achieved=jnp.where(
            advance,
            jnp.where(
                (live_handoff | direct_dead_ball_handoff) & next_holder_cleared,
                jnp.asarray(1, dtype=jnp.int8),
                jnp.asarray(0, dtype=jnp.int8),
            ),
            state.clearance_achieved,
        ),
        episode_ended=jnp.where(game_done, jnp.asarray(1, dtype=jnp.int8), state.episode_ended),
    )
    next_state = _replace_state(
        next_state,
        offense_clearance=jnp.where(
            advance,
            _offense_clearance_at_positions_single(static, next_state, jnp),
            state.offense_clearance,
        ),
    )
    completed_possession_live_steps = jnp.where(
        advance,
        state.live_possession_steps.astype(jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )
    return next_state, game_done, possession_ended, completed_possession_live_steps


def _select_technical_inbound_position_single(
    static: KernelStatic,
    interruption_position,
    selection_key,
    jax,
    jnp,
):
    """Choose a nearest frontcourt sideline, randomizing exact distance ties."""
    distances = _hex_distance(
        static.technical_inbound_positions,
        interruption_position[None, :],
        jnp,
    )
    nearest_distance = jnp.min(distances)
    tied = distances == nearest_distance
    tie_scores = jax.random.uniform(selection_key, shape=distances.shape)
    selected_index = jnp.argmax(
        jnp.where(tied, tie_scores, -jnp.ones_like(tie_scores))
    )
    return static.technical_inbound_positions[selected_index]


def _technical_inbound_position_single(
    static: KernelStatic,
    state: KernelState,
    selection_key,
    jax,
    jnp,
):
    """Choose the nearer frontcourt sideline for a defensive technical restart."""
    safe_holder = jnp.clip(
        state.ball_holder,
        0,
        state.positions.shape[0] - 1,
    )
    interruption_position = state.positions[safe_holder]
    return _select_technical_inbound_position_single(
        static,
        interruption_position,
        selection_key,
        jax,
        jnp,
    )


def _restart_after_defensive_technical_single(
    static: KernelStatic,
    state: KernelState,
    *,
    shot_clock_before_interruption,
    interruption_position=None,
    inbound_selection_key,
    jax,
    jnp,
):
    """Award the technical point and resume the *same* possession from sideline."""
    technical_position_key, inbound_key, direct_handoff_key = jax.random.split(
        inbound_selection_key,
        3,
    )
    # ``interruption_position`` is a Python-level optional argument.  Choose
    # the implementation while tracing, rather than passing a Python boolean
    # through ``lax.cond``.
    if interruption_position is None:
        technical_inbound_position = _technical_inbound_position_single(
            static,
            state,
            technical_position_key,
            jax,
            jnp,
        )
    else:
        technical_inbound_position = _select_technical_inbound_position_single(
            static,
            interruption_position,
            technical_position_key,
            jax,
            jnp,
        )
    (
        _,
        inbound_positions,
        inbounder,
    ) = _prepare_inbound_positions_single(
        static,
        state,
        state.offense_team,
        technical_inbound_position,
        inbound_key,
        jax,
        jnp,
    )
    # Defensive technical restarts do not complete a possession, so explicitly
    # retain legacy single-possession inbound behavior here.
    use_inbounds = (
        (~static.enable_multi_possession.astype(jnp.bool_))
        | static.multi_possession_use_inbounds.astype(jnp.bool_)
    )
    receiving_player_ids = jnp.where(
        state.offense_team.astype(jnp.int8) == TEAM_A,
        static.offense_ids,
        static.defense_ids,
    )
    direct_handoff_player = receiving_player_ids[
        jax.random.randint(
            direct_handoff_key,
            shape=(),
            minval=0,
            maxval=receiving_player_ids.shape[0],
        )
    ].astype(jnp.int32)
    technical_minimum_clock = jnp.minimum(
        static.shot_clock_max.astype(jnp.int32),
        jnp.asarray(14, dtype=jnp.int32),
    )
    return _replace_state(
        state,
        positions=jnp.where(use_inbounds, inbound_positions, state.positions),
        ball_holder=jnp.where(
            use_inbounds,
            inbounder.astype(jnp.int32),
            direct_handoff_player,
        ),
        # The technical interrupts play before the current simulation tick has
        # consumed the clock. NBA treatment preserves that clock or grants 14.
        shot_clock=jnp.maximum(
            shot_clock_before_interruption.astype(jnp.int32),
            technical_minimum_clock,
        ),
        pressure_exposure=jnp.asarray(0.0, dtype=jnp.float32),
        offense_lane_steps=jnp.zeros_like(state.offense_lane_steps),
        defense_lane_steps=jnp.zeros_like(state.defense_lane_steps),
        assist_active=jnp.asarray(0, dtype=jnp.int8),
        assist_passer=jnp.asarray(-1, dtype=jnp.int32),
        assist_recipient=jnp.asarray(-1, dtype=jnp.int32),
        assist_expires_at=jnp.asarray(-1, dtype=jnp.int32),
        game_phase=jnp.where(
            use_inbounds,
            jnp.asarray(GAME_PHASE_AWAITING_INBOUND, dtype=jnp.int8),
            jnp.asarray(GAME_PHASE_LIVE, dtype=jnp.int8),
        ),
        inbound_team=jnp.where(
            use_inbounds,
            state.offense_team.astype(jnp.int8),
            jnp.asarray(-1, dtype=jnp.int8),
        ),
        inbound_player=jnp.where(
            use_inbounds,
            inbounder.astype(jnp.int32),
            jnp.asarray(-1, dtype=jnp.int32),
        ),
        inbound_reason=jnp.where(
            use_inbounds,
            jnp.asarray(POSSESSION_END_DEFENSIVE_VIOLATION, dtype=jnp.int32),
            jnp.asarray(POSSESSION_END_NONE, dtype=jnp.int32),
        ),
        inbound_steps_remaining=jnp.where(
            use_inbounds,
            static.inbound_deadline_steps.astype(jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        ),
        # Retaining possession also retains clearance status, live-possession
        # time, selected intents, and the completed-possession counter.
    )


def _start_timed_overtime_single(
    static: KernelStatic,
    state: KernelState,
    overtime_round,
    jax,
    jnp,
):
    """Start a neutral timed overtime using episode-stable randomness.

    Overtime randomness is derived from a seed stored at reset plus the
    overtime number. It therefore does not depend on how many environment
    steps either member of an evaluation pair needed to reach that overtime.
    Evaluation can set ``overtime_pair_inversion`` on the partner state to
    invert every overtime starter while retaining the same layouts/draws.
    """
    round_key = jax.random.fold_in(
        state.episode_overtime_seed,
        overtime_round.astype(jnp.uint32),
    )
    (
        positions_key,
        starter_key,
        holder_key,
        offense_intent_key,
        defense_intent_key,
        intent_visible_key,
    ) = jax.random.split(round_key, 6)
    positions = _sample_neutral_opening_positions_single(
        static, positions_key, jax, jnp
    )
    sampled_team_b = jax.random.bernoulli(starter_key)
    inverted_team_b = jnp.logical_xor(
        sampled_team_b,
        state.overtime_pair_inversion.astype(jnp.bool_),
    )
    offense_team = jnp.where(
        inverted_team_b,
        jnp.asarray(TEAM_B, dtype=jnp.int8),
        jnp.asarray(TEAM_A, dtype=jnp.int8),
    )
    offense_ids = jnp.where(
        offense_team == TEAM_A,
        static.offense_ids,
        static.defense_ids,
    )
    holder_slot = jax.random.randint(
        holder_key,
        shape=(),
        minval=0,
        maxval=offense_ids.shape[0],
        dtype=jnp.int32,
    )
    ball_holder = offense_ids[holder_slot]
    offense_intent = _sample_role_intent_single(
        static,
        static.enable_intent_learning,
        static.intent_null_prob,
        offense_intent_key,
        jax,
        jnp,
    )
    defense_intent = _sample_role_intent_single(
        static,
        static.enable_defense_intent_learning,
        static.defense_intent_null_prob,
        defense_intent_key,
        jax,
        jnp,
    )
    intent_visible = (
        static.enable_intent_learning.astype(jnp.bool_)
        & (
            jax.random.uniform(intent_visible_key)
            < static.intent_visible_to_defense_prob
        )
    ).astype(jnp.int8)
    overtime_state = _replace_state(
        state,
        positions=positions,
        ball_holder=ball_holder.astype(jnp.int32),
        shot_clock=static.shot_clock_max.astype(jnp.int32),
        episode_ended=jnp.asarray(0, dtype=jnp.int8),
        episode_truncated=jnp.asarray(0, dtype=jnp.int8),
        truncation_reason=jnp.asarray(TRUNCATION_REASON_NONE, dtype=jnp.int32),
        pressure_exposure=jnp.asarray(0.0, dtype=jnp.float32),
        offense_lane_steps=jnp.zeros_like(state.offense_lane_steps),
        defense_lane_steps=jnp.zeros_like(state.defense_lane_steps),
        assist_active=jnp.asarray(0, dtype=jnp.int8),
        assist_passer=jnp.asarray(-1, dtype=jnp.int32),
        assist_recipient=jnp.asarray(-1, dtype=jnp.int32),
        assist_expires_at=jnp.asarray(-1, dtype=jnp.int32),
        intent_index=offense_intent["index"],
        intent_active=offense_intent["active"],
        intent_age=offense_intent["age"],
        intent_commitment_remaining=offense_intent["commitment_remaining"],
        intent_visible_to_defense=intent_visible,
        defense_intent_index=defense_intent["index"],
        defense_intent_active=defense_intent["active"],
        defense_intent_age=defense_intent["age"],
        defense_intent_commitment_remaining=defense_intent[
            "commitment_remaining"
        ],
        rebound_reward_advance_paid=jnp.asarray(0.0, dtype=jnp.float32),
        offense_team=offense_team,
        overtime_round=overtime_round.astype(jnp.int32),
        overtime_possessions_completed=jnp.asarray(0, dtype=jnp.int32),
        overtime_starting_team=offense_team,
        game_clock_remaining=static.overtime_seconds.astype(jnp.int32),
        period_elapsed_game_clock_seconds=jnp.asarray(0, dtype=jnp.int32),
        possession_game_clock_seconds=jnp.asarray(0, dtype=jnp.int32),
        live_possession_steps=jnp.asarray(0, dtype=jnp.int32),
        game_phase=jnp.asarray(GAME_PHASE_LIVE, dtype=jnp.int8),
        inbound_team=jnp.asarray(-1, dtype=jnp.int8),
        inbound_player=jnp.asarray(-1, dtype=jnp.int32),
        inbound_reason=jnp.asarray(POSSESSION_END_NONE, dtype=jnp.int32),
        inbound_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
        check_team=jnp.asarray(-1, dtype=jnp.int8),
        check_ball_position=static.check_position.astype(jnp.int32),
        check_double_violation_count=jnp.asarray(0, dtype=jnp.int32),
        check_setup_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
        check_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
        check_steps_elapsed=jnp.asarray(0, dtype=jnp.int32),
    )
    holder_cleared = _holder_controls_three_point_single(
        static, overtime_state, offense_team, jnp
    )
    return _replace_state(
        overtime_state,
        clearance_achieved=holder_cleared.astype(jnp.int8),
        offense_clearance=_offense_clearance_at_positions_single(
            static, overtime_state, jnp
        ),
    )


def _apply_game_clock_single(
    static: KernelStatic,
    previous_state: KernelState,
    output: StepBatchOutput,
    jax,
    jnp,
):
    """Apply timed-period boundaries after the step's actions have resolved."""
    clock_mode = static.episode_end_mode == jnp.asarray(
        EPISODE_END_GAME_CLOCK, dtype=jnp.int8
    )
    clock_phase = (previous_state.game_phase == GAME_PHASE_LIVE) | (
        previous_state.game_phase == GAME_PHASE_AWAITING_CHECK
    )
    consumes_clock = (
        clock_mode
        & clock_phase
        & (~previous_state.episode_ended.astype(jnp.bool_))
    )
    tick = consumes_clock.astype(jnp.int32)
    remaining = jnp.maximum(
        jnp.asarray(0, dtype=jnp.int32),
        previous_state.game_clock_remaining.astype(jnp.int32) - tick,
    )
    clocked_state = _replace_state(
        output.state,
        game_clock_remaining=jnp.where(
            clock_mode, remaining, output.state.game_clock_remaining
        ),
        elapsed_game_clock_seconds=jnp.where(
            clock_mode,
            previous_state.elapsed_game_clock_seconds + tick,
            output.state.elapsed_game_clock_seconds,
        ),
        period_elapsed_game_clock_seconds=jnp.where(
            clock_mode,
            previous_state.period_elapsed_game_clock_seconds + tick,
            output.state.period_elapsed_game_clock_seconds,
        ),
    )
    output = output._replace(state=clocked_state)
    period_expired = consumes_clock & (remaining <= 0)

    def _expire_period(current_output):
        raw_state = current_output.state
        shot_clock_violation = current_output.turnover_reason == jnp.asarray(
            TURNOVER_REASON_SHOT_CLOCK, dtype=jnp.int32
        )
        check_deadline_violation = current_output.turnover_reason == jnp.asarray(
            TURNOVER_REASON_CHECK_TIMEOUT, dtype=jnp.int32
        )
        superseded_violation = shot_clock_violation | check_deadline_violation
        action_ended_possession = (
            current_output.possession_ended.astype(jnp.bool_)
            & (~superseded_violation)
        )
        interrupted_live_steps = previous_state.live_possession_steps + (
            previous_state.game_phase == GAME_PHASE_LIVE
        ).astype(jnp.int32)
        completed_game_clock_seconds = (
            previous_state.possession_game_clock_seconds
            + jnp.asarray(1, dtype=jnp.int32)
        )
        increment_team_a = (
            (~action_ended_possession) & (previous_state.offense_team == TEAM_A)
        ).astype(jnp.int32)
        increment_team_b = (
            (~action_ended_possession) & (previous_state.offense_team == TEAM_B)
        ).astype(jnp.int32)
        team_a_completed = jnp.where(
            action_ended_possession,
            raw_state.team_a_completed_possessions,
            previous_state.team_a_completed_possessions + increment_team_a,
        )
        team_b_completed = jnp.where(
            action_ended_possession,
            raw_state.team_b_completed_possessions,
            previous_state.team_b_completed_possessions + increment_team_b,
        )
        completed = jnp.where(
            action_ended_possession,
            raw_state.completed_possessions,
            previous_state.completed_possessions + jnp.asarray(1, dtype=jnp.int32),
        )
        # A coincident check deadline is subordinate to period expiration, so
        # remove its technical point before deciding whether overtime begins.
        team_a_score = jnp.where(
            check_deadline_violation,
            previous_state.team_a_score,
            raw_state.team_a_score,
        )
        team_b_score = jnp.where(
            check_deadline_violation,
            previous_state.team_b_score,
            raw_state.team_b_score,
        )
        period_state = _replace_state(
            raw_state,
            offense_score=jnp.where(
                check_deadline_violation,
                previous_state.offense_score,
                raw_state.offense_score,
            ),
            defense_score=jnp.where(
                check_deadline_violation,
                previous_state.defense_score,
                raw_state.defense_score,
            ),
            offense_team=jnp.where(
                action_ended_possession,
                raw_state.offense_team,
                previous_state.offense_team,
            ).astype(jnp.int8),
            team_a_score=team_a_score,
            team_b_score=team_b_score,
            team_a_completed_possessions=team_a_completed,
            team_b_completed_possessions=team_b_completed,
            completed_possessions=completed,
            game_clock_remaining=jnp.asarray(0, dtype=jnp.int32),
            possession_game_clock_seconds=jnp.asarray(0, dtype=jnp.int32),
            live_possession_steps=jnp.asarray(0, dtype=jnp.int32),
        )
        scores_tied = team_a_score == team_b_score
        next_overtime_round = previous_state.overtime_round + jnp.asarray(
            1, dtype=jnp.int32
        )
        next_state = jax.lax.cond(
            scores_tied,
            lambda state: _start_timed_overtime_single(
                static, state, next_overtime_round, jax, jnp
            ),
            lambda state: _replace_state(
                state,
                episode_ended=jnp.asarray(1, dtype=jnp.int8),
            ),
            period_state,
        )
        done = ~scores_tied
        no_player = jnp.asarray(-1, dtype=jnp.int32)
        zero_flag = jnp.asarray(0, dtype=jnp.int8)
        zero_rewards = jnp.zeros_like(current_output.rewards)
        return current_output._replace(
            state=next_state,
            rewards=jnp.where(
                superseded_violation, zero_rewards, current_output.rewards
            ),
            done=done,
            terminal_episode_steps=jnp.where(
                done,
                next_state.step_count.astype(jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            ),
            turnover=jnp.where(
                superseded_violation, zero_flag, current_output.turnover
            ),
            turnover_player=jnp.where(
                superseded_violation, no_player, current_output.turnover_player
            ),
            turnover_reason=jnp.where(
                superseded_violation,
                jnp.asarray(TURNOVER_REASON_NONE, dtype=jnp.int32),
                current_output.turnover_reason,
            ),
            steal_player=jnp.where(
                superseded_violation, no_player, current_output.steal_player
            ),
            possession_ended=jnp.asarray(1, dtype=jnp.int8),
            possession_end_reason=jnp.where(
                action_ended_possession,
                current_output.possession_end_reason,
                jnp.asarray(POSSESSION_END_PERIOD_EXPIRED, dtype=jnp.int32),
            ),
            completed_possession_live_steps=jnp.where(
                action_ended_possession,
                current_output.completed_possession_live_steps,
                interrupted_live_steps,
            ),
            completed_possession_game_clock_seconds=(
                completed_game_clock_seconds.astype(jnp.int32)
            ),
            turnover_before_clearance=jnp.where(
                superseded_violation,
                zero_flag,
                current_output.turnover_before_clearance,
            ),
            check_violation=jnp.where(
                check_deadline_violation,
                zero_flag,
                current_output.check_violation,
            ),
        )

    output = jax.lax.cond(period_expired, _expire_period, lambda value: value, output)
    hit_total_step_ceiling = (
        clock_mode
        & (~output.done.astype(jnp.bool_))
        & (output.state.step_count >= static.game_clock_max_total_steps)
    )

    def _truncate(current_output):
        truncated_state = _replace_state(
            current_output.state,
            episode_ended=jnp.asarray(1, dtype=jnp.int8),
            episode_truncated=jnp.asarray(1, dtype=jnp.int8),
            truncation_reason=jnp.asarray(
                TRUNCATION_REASON_TOTAL_STEPS, dtype=jnp.int32
            ),
        )
        return current_output._replace(
            state=truncated_state,
            done=jnp.asarray(True),
            terminal_episode_steps=truncated_state.step_count.astype(jnp.int32),
            truncated=jnp.asarray(1, dtype=jnp.int8),
            truncation_reason=jnp.asarray(
                TRUNCATION_REASON_TOTAL_STEPS, dtype=jnp.int32
            ),
        )

    return jax.lax.cond(
        hit_total_step_ceiling, _truncate, lambda value: value, output
    )


def _step_single_minimal(
    static: KernelStatic,
    state: KernelState,
    actions,
    key,
    jax,
    jnp,
    *,
    apply_game_clock: bool = True,
):
    zero_rewards = jnp.zeros((state.positions.shape[0],), dtype=jnp.float32)
    zero_flag = jnp.asarray(0, dtype=jnp.int8)
    zero_steps = jnp.asarray(0, dtype=jnp.int32)
    zero_float = jnp.asarray(0.0, dtype=jnp.float32)
    no_player = jnp.asarray(-1, dtype=jnp.int32)
    no_reason = jnp.asarray(TURNOVER_REASON_NONE, dtype=jnp.int32)
    zero_rebound_diagnostics = zero_rebound_diagnostic_totals_like(zero_float, jnp)

    def _already_done(_):
        return StepBatchOutput(
            shot_suppression_before_resistance=zero_float,
            shot_suppression_after_resistance=zero_float,
            shot_blocked=zero_flag,
            shot_blocker=no_player,
            shot_is_finish=zero_flag,
            shot_contested=zero_flag,
            shot_perimeter_contest_candidates=zero_flag.astype(jnp.int32),
            shot_rim_contest_candidates=zero_flag.astype(jnp.int32),
            shot_open_probability=zero_float,
            shot_conditional_probability=zero_float,
            shot_block_probability=zero_float,
            state=state,
            rewards=zero_rewards,
            done=jnp.asarray(True),
            pass_attempt=zero_flag,
            pass_passer=no_player,
            pass_receiver=no_player,
            completed_pass=zero_flag,
            assist=zero_flag,
            turnover=zero_flag,
            terminal_episode_steps=zero_steps,
            shot_attempt=zero_flag,
            shot_success=zero_flag,
            shot_shooter=no_player,
            shot_value=zero_float,
            shot_expected_points=zero_float,
            shot_distance=zero_float,
            shot_type=jnp.asarray(SHOT_TYPE_NONE, dtype=jnp.int32),
            shot_q=zero_steps,
            shot_r=zero_steps,
            potential_assist=zero_flag,
            assist_passer=no_player,
            turnover_player=no_player,
            turnover_reason=no_reason,
            steal_player=no_player,
            offensive_three_seconds=zero_flag,
            defensive_lane_violation=zero_flag,
            defensive_lane_violation_player=no_player,
            rebound_attempt=zero_flag,
            offensive_rebound=zero_flag,
            defensive_rebound=zero_flag,
            rebound_counterfactual_advantages=jnp.zeros((state.positions.shape[0],), dtype=jnp.float32),
            rebound_counterfactual_mask=jnp.zeros((state.positions.shape[0],), dtype=jnp.int8),
            rebound_target_cell=no_player,
            rebound_winner=no_player,
            rebound_global_contest=zero_flag,
            shot_clock_reset_14=zero_flag,
            rebound_reward_advance=zero_float,
            rebound_reward_settlement=zero_float,
            phi_r_shape=zero_float,
            phi_prev=zero_float,
            phi_next=zero_float,
            phi_beta=zero_float,
            game_reward=zero_rewards,
            winner_reward=zero_rewards,
            auxiliary_reward=zero_rewards,
            team_a_score_delta=zero_float,
            team_b_score_delta=zero_float,
            rebound_diagnostics=zero_rebound_diagnostics,
            possession_ended=zero_flag,
            possession_end_reason=jnp.asarray(POSSESSION_END_NONE, dtype=jnp.int32),
            completed_possession_live_steps=zero_steps,
            completed_possession_game_clock_seconds=zero_steps,
            clearance_event=zero_flag,
            clearance_elapsed_steps=zero_steps,
            turnover_before_clearance=zero_flag,
            check_opportunity=zero_flag,
            check_setup_opportunity=zero_flag,
            check_setup_step=zero_flag,
            check_pickup=zero_flag,
            check_violation=zero_flag,
            check_space_offense_violation=zero_flag,
            check_space_defense_violation=zero_flag,
            check_space_double_violation=zero_flag,
            check_space_random_resolution=zero_flag,
            check_pickup_steps=zero_steps,
            truncated=zero_flag,
            truncation_reason=jnp.asarray(
                TRUNCATION_REASON_NONE, dtype=jnp.int32
            ),
        )

    def _check_phase(_):
        is_setup = state.game_phase == GAME_PHASE_CHECK_SETUP
        timed_check_pickup = (
            static.episode_end_mode
            == jnp.asarray(EPISODE_END_GAME_CLOCK, dtype=jnp.int8)
        ) & (~is_setup)
        check_move_key, next_check_key = jax.random.split(key)
        move_key = jnp.where(is_setup, key, check_move_key)
        countdown_state = _replace_state(
            state,
            step_count=state.step_count + 1,
            shot_clock=jnp.where(
                timed_check_pickup,
                state.shot_clock - jnp.asarray(1, dtype=jnp.int32),
                state.shot_clock,
            ),
            possession_game_clock_seconds=(
                state.possession_game_clock_seconds
                + timed_check_pickup.astype(jnp.int32)
            ),
            check_setup_steps_remaining=jnp.where(
                is_setup,
                jnp.maximum(
                    jnp.asarray(0, dtype=jnp.int32),
                    state.check_setup_steps_remaining - 1,
                ),
                state.check_setup_steps_remaining,
            ),
            check_steps_remaining=jnp.where(
                is_setup,
                state.check_steps_remaining,
                jnp.maximum(
                    jnp.asarray(0, dtype=jnp.int32),
                    state.check_steps_remaining - 1,
                ),
            ),
            check_steps_elapsed=jnp.where(
                is_setup,
                state.check_steps_elapsed,
                state.check_steps_elapsed + 1,
            ),
            offense_lane_steps=state.offense_lane_steps,
            defense_lane_steps=state.defense_lane_steps,
        )
        positions_after, _, _, _ = _resolve_movement_single(
            static,
            countdown_state,
            actions,
            move_key,
            jax,
            jnp,
        )
        moved_state = _replace_state(
            countdown_state,
            positions=positions_after,
            ball_holder=jnp.asarray(-1, dtype=jnp.int32),
        )

        base_output = _already_done(None)._replace(
            state=moved_state,
            done=jnp.asarray(False),
        )

        check_position = _active_check_ball_position_single(static, moved_state, jnp)
        active_roles = _active_role_encoding_single(static, moved_state, jnp)
        inside_clearance = _hex_distance(
            positions_after,
            check_position[None, :],
            jnp,
        ) <= static.check_clearance.astype(jnp.int32)
        defense_inside = jnp.any(inside_clearance & (active_roles < 0.0))

        def _defense_space_violation(_):
            """Award the offense a technical point without ending possession."""
            point = jnp.asarray(1.0, dtype=jnp.float32)
            penalized_state = _replace_state(
                moved_state,
                offense_score=moved_state.offense_score
                + jnp.where(moved_state.offense_team == TEAM_A, point, 0.0),
                defense_score=moved_state.defense_score
                + jnp.where(moved_state.offense_team == TEAM_B, point, 0.0),
                team_a_score=moved_state.team_a_score
                + jnp.where(moved_state.offense_team == TEAM_A, point, 0.0),
                team_b_score=moved_state.team_b_score
                + jnp.where(moved_state.offense_team == TEAM_B, point, 0.0),
                ball_holder=jnp.asarray(-1, dtype=jnp.int32),
                check_team=jnp.asarray(-1, dtype=jnp.int8),
                check_setup_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
                check_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
                check_steps_elapsed=jnp.asarray(0, dtype=jnp.int32),
                check_double_violation_count=jnp.asarray(0, dtype=jnp.int32),
                clearance_achieved=jnp.asarray(1, dtype=jnp.int8),
            )
            restarted_state = _restart_after_defensive_technical_single(
                static,
                penalized_state,
                shot_clock_before_interruption=moved_state.shot_clock,
                interruption_position=check_position,
                inbound_selection_key=next_check_key,
                jax=jax,
                jnp=jnp,
            )
            return base_output._replace(
                state=restarted_state,
                check_violation=jnp.asarray(1, dtype=jnp.int8),
                check_space_defense_violation=jnp.asarray(1, dtype=jnp.int8),
            )

        setup_complete = countdown_state.check_setup_steps_remaining <= 0
        setup_state = _replace_state(
            moved_state,
            game_phase=jnp.where(
                setup_complete,
                jnp.asarray(GAME_PHASE_AWAITING_CHECK, dtype=jnp.int8),
                jnp.asarray(GAME_PHASE_CHECK_SETUP, dtype=jnp.int8),
            ),
            check_steps_remaining=jnp.where(
                setup_complete,
                static.check_deadline_steps.astype(jnp.int32),
                state.check_steps_remaining,
            ),
            check_steps_elapsed=jnp.where(
                setup_complete,
                jnp.asarray(0, dtype=jnp.int32),
                state.check_steps_elapsed,
            ),
            # Retain the serialized field for legacy state compatibility, but
            # defense-only clearance no longer has double-violation retries.
            check_double_violation_count=jnp.asarray(0, dtype=jnp.int32),
        )
        setup_output = _already_done(None)._replace(
            state=setup_state,
            done=jnp.asarray(False),
            check_setup_step=jnp.asarray(1, dtype=jnp.int8),
        )

        def _clearance_setup_output(_):
            return jax.lax.cond(
                setup_complete & defense_inside,
                _defense_space_violation,
                lambda __: setup_output,
                operand=None,
            )

        active_offense_ids = _active_offense_ids_single(static, moved_state, jax)
        offense_positions = positions_after[active_offense_ids]
        on_check = jnp.all(
            offense_positions == check_position[None, :],
            axis=-1,
        )
        picked_up = jnp.any(on_check)
        pickup_slot = jnp.argmax(on_check.astype(jnp.int32))
        pickup_player = active_offense_ids[pickup_slot].astype(jnp.int32)
        check_deadline_expired = moved_state.check_steps_remaining <= 0
        shot_clock_expired = timed_check_pickup & (moved_state.shot_clock <= 0)
        pickup_completed_before_expiration = picked_up & (~shot_clock_expired)
        expired = shot_clock_expired | ((~picked_up) & check_deadline_expired)

        def _pickup(_):
            next_state = _replace_state(
                moved_state,
                ball_holder=pickup_player,
                game_phase=jnp.asarray(GAME_PHASE_LIVE, dtype=jnp.int8),
                check_team=jnp.asarray(-1, dtype=jnp.int8),
                check_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
                clearance_achieved=jnp.asarray(1, dtype=jnp.int8),
                check_double_violation_count=jnp.asarray(0, dtype=jnp.int32),
            )
            return base_output._replace(
                state=next_state,
                check_pickup=jnp.asarray(1, dtype=jnp.int8),
                check_pickup_steps=moved_state.check_steps_elapsed.astype(jnp.int32),
            )

        def _violation(_):
            opponent_team = (1 - moved_state.offense_team).astype(jnp.int8)
            point = jnp.asarray(1.0, dtype=jnp.float32)
            deadline_violation = check_deadline_expired
            penalized_state = _replace_state(
                moved_state,
                offense_score=moved_state.offense_score
                + jnp.where(deadline_violation & (opponent_team == TEAM_A), point, 0.0),
                defense_score=moved_state.defense_score
                + jnp.where(deadline_violation & (opponent_team == TEAM_B), point, 0.0),
                team_a_score=moved_state.team_a_score
                + jnp.where(deadline_violation & (opponent_team == TEAM_A), point, 0.0),
                team_b_score=moved_state.team_b_score
                + jnp.where(deadline_violation & (opponent_team == TEAM_B), point, 0.0),
            )
            violation_possession_reason = jnp.where(
                deadline_violation,
                jnp.asarray(POSSESSION_END_CHECK_VIOLATION, dtype=jnp.int32),
                jnp.asarray(POSSESSION_END_TURNOVER, dtype=jnp.int32),
            )
            (
                final_state,
                game_done,
                possession_ended,
                completed_possession_live_steps,
            ) = _finalize_possession_single(
                static,
                penalized_state,
                possession_ended=jnp.asarray(True),
                possession_end_reason=violation_possession_reason,
                next_offense_team=opponent_team,
                requires_inbound=jnp.asarray(True),
                inbound_selection_key=next_check_key,
                jax=jax,
                jnp=jnp,
            )
            return base_output._replace(
                state=final_state,
                done=game_done,
                terminal_episode_steps=jnp.where(
                    game_done,
                    final_state.step_count.astype(jnp.int32),
                    zero_steps,
                ),
                turnover_reason=jnp.where(
                    deadline_violation,
                    jnp.asarray(TURNOVER_REASON_CHECK_TIMEOUT, dtype=jnp.int32),
                    jnp.asarray(TURNOVER_REASON_SHOT_CLOCK, dtype=jnp.int32),
                ),
                possession_ended=possession_ended.astype(jnp.int8),
                possession_end_reason=violation_possession_reason,
                completed_possession_live_steps=completed_possession_live_steps,
                completed_possession_game_clock_seconds=jnp.where(
                    possession_ended.astype(jnp.bool_),
                    moved_state.possession_game_clock_seconds.astype(jnp.int32),
                    zero_steps,
                ),
                check_violation=deadline_violation.astype(jnp.int8),
            )

        check_output = jax.lax.cond(
            (static.check_clearance > 0) & defense_inside,
            _defense_space_violation,
            lambda __: jax.lax.cond(
                pickup_completed_before_expiration,
                _pickup,
                lambda ___: jax.lax.cond(
                    expired,
                    _violation,
                    lambda ____: base_output,
                    operand=None,
                ),
                operand=None,
            ),
            operand=None,
        )
        return jax.lax.cond(
            is_setup,
            lambda _: jax.lax.cond(
                static.check_clearance > 0,
                _clearance_setup_output,
                lambda __: setup_output,
                operand=None,
            ),
            lambda _: check_output,
            operand=None,
        )

    def _awaiting_inbound(_):
        pass_key, interceptor_key, move_key, inbound_selection_key = jax.random.split(key, 4)
        n_players = state.positions.shape[0]
        player_ids = jnp.arange(n_players, dtype=jnp.int32)
        safe_inbounder = jnp.clip(state.inbound_player, 0, n_players - 1)
        countdown_state = _replace_state(
            state,
            step_count=state.step_count + 1,
            # The inbound five-count is independent of the shot clock.  The
            # shot clock starts only once an eligible teammate catches the
            # inbound pass and live possession is established.
            shot_clock=state.shot_clock,
            inbound_steps_remaining=jnp.maximum(
                jnp.asarray(0, dtype=jnp.int32),
                state.inbound_steps_remaining - 1,
            ),
            # Lane clocks are reset at the possession boundary and remain
            # frozen until the inbound pass establishes live play.
            offense_lane_steps=state.offense_lane_steps,
            defense_lane_steps=state.defense_lane_steps,
        )
        inbounder_action = actions[safe_inbounder]
        is_pass = (
            (state.inbound_player >= 0)
            & (inbounder_action >= PASS_ACTION_START)
            & (inbounder_action < PASS_ACTION_END)
        )
        slot_idx = jnp.clip(inbounder_action - PASS_ACTION_START, 0, 5)
        receiver = static.pointer_pass_target_ids[safe_inbounder, slot_idx]
        safe_receiver = jnp.clip(receiver, 0, n_players - 1)
        active_offense_ids = _active_offense_ids_single(
            static,
            countdown_state,
            jax,
        )
        receiver_is_teammate = jnp.any(active_offense_ids == receiver)
        _, receiver_found = _lookup_cell_indices(
            static.cell_coords,
            countdown_state.positions[safe_receiver][None, :],
            jnp,
        )
        valid_release = (
            is_pass
            & (receiver >= 0)
            & receiver_is_teammate
            & receiver_found[0]
        )

        steal_contribs = _pass_steal_contribs_single(
            static,
            countdown_state,
            jnp,
        )
        pass_probs = 1.0 - jnp.prod(1.0 - steal_contribs, axis=-1)
        receiver_slot = jnp.argmax(
            (active_offense_ids == receiver).astype(jnp.int32)
        )
        receiver_safe_slot = jnp.clip(receiver_slot, 0, pass_probs.shape[0] - 1)
        steal_prob = jnp.where(
            valid_release,
            pass_probs[receiver_safe_slot],
            jnp.asarray(0.0, dtype=jnp.float32),
        )
        intercepted = valid_release & (jax.random.uniform(pass_key) < steal_prob)
        completed = valid_release & (~intercepted)

        receiver_steal_contribs = jnp.where(
            valid_release,
            steal_contribs[receiver_safe_slot],
            jnp.zeros_like(steal_contribs[receiver_safe_slot]),
        )
        has_interceptor_weight = jnp.sum(receiver_steal_contribs) > 0.0
        interceptor_logits = jnp.where(
            receiver_steal_contribs > 0.0,
            jnp.log(jnp.maximum(receiver_steal_contribs, 1.0e-8)),
            jnp.asarray(-1.0e9, dtype=jnp.float32),
        )
        sampled_interceptor_idx = jax.random.categorical(
            interceptor_key,
            interceptor_logits,
        ).astype(jnp.int32)
        active_defense_ids = _active_defense_ids_single(
            static,
            countdown_state,
            jax,
        )
        sampled_interceptor = active_defense_ids[
            jnp.clip(
                sampled_interceptor_idx,
                0,
                active_defense_ids.shape[0] - 1,
            )
        ]
        fallback_interceptor = _turnover_to_defense_single(
            static,
            countdown_state,
            countdown_state.positions,
            safe_inbounder,
            jax,
            jnp,
        )
        interceptor = jnp.where(
            has_interceptor_weight,
            sampled_interceptor,
            fallback_interceptor,
        )

        # The inbounder cannot move, shoot, or be stripped while outside.  All
        # other players use ordinary simultaneous movement during the count.
        movement_actions = jnp.where(
            player_ids == safe_inbounder,
            jnp.asarray(ActionType.NOOP.value, dtype=jnp.int32),
            actions,
        )
        positions_after, _, _, _ = _resolve_movement_single(
            static,
            countdown_state,
            movement_actions,
            move_key,
            jax,
            jnp,
        )
        moved_state = _replace_state(
            countdown_state,
            positions=positions_after,
        )

        invalid_release = is_pass & (~valid_release)
        deadline_expired = (
            (~valid_release)
            & (~invalid_release)
            & (countdown_state.inbound_steps_remaining <= 0)
        )
        inbound_violation = invalid_release | deadline_expired
        violation_reason = jnp.where(
            invalid_release,
            jnp.asarray(TURNOVER_REASON_INBOUND_INVALID_PASS, dtype=jnp.int32),
            jnp.asarray(TURNOVER_REASON_INBOUND_TIMEOUT, dtype=jnp.int32),
        )
        event_receiver = jnp.where(is_pass, receiver, no_player)
        base_output = _already_done(None)._replace(
            state=moved_state,
            done=jnp.asarray(False),
            pass_attempt=is_pass.astype(jnp.int8),
            pass_passer=jnp.where(is_pass, safe_inbounder, no_player),
            pass_receiver=event_receiver,
        )

        def _completed_pass(_):
            next_state = _replace_state(
                moved_state,
                ball_holder=safe_receiver,
                game_phase=jnp.asarray(GAME_PHASE_LIVE, dtype=jnp.int8),
                inbound_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
                assist_active=jnp.asarray(1, dtype=jnp.int8),
                assist_passer=safe_inbounder,
                assist_recipient=safe_receiver,
                assist_expires_at=moved_state.step_count
                + static.assist_window.astype(jnp.int32),
            )
            next_state = _apply_clearance_for_current_holder_single(
                static,
                next_state,
                jnp,
            )
            clearance_event = (
                (~state.clearance_achieved.astype(jnp.bool_))
                & next_state.clearance_achieved.astype(jnp.bool_)
            )
            pass_rewards = _offense_team_reward_vector_single(
                static,
                next_state,
                static.pass_reward.astype(jnp.float32),
                jnp,
            )
            return base_output._replace(
                state=next_state,
                rewards=pass_rewards,
                completed_pass=jnp.asarray(1, dtype=jnp.int8),
                clearance_event=clearance_event.astype(jnp.int8),
                clearance_elapsed_steps=jnp.where(
                    clearance_event,
                    jnp.maximum(
                        jnp.asarray(0, dtype=jnp.int32),
                        static.shot_clock_max.astype(jnp.int32)
                        - next_state.shot_clock.astype(jnp.int32)
                        + jnp.asarray(1, dtype=jnp.int32),
                    ),
                    zero_steps,
                ),
            )

        def _intercepted_pass(_):
            turnover_state = _replace_state(
                moved_state,
                ball_holder=interceptor,
            )
            (
                final_state,
                game_done,
                possession_ended,
                completed_possession_live_steps,
            ) = _finalize_possession_single(
                static,
                turnover_state,
                possession_ended=jnp.asarray(True),
                possession_end_reason=jnp.asarray(
                    POSSESSION_END_TURNOVER,
                    dtype=jnp.int32,
                ),
                next_offense_team=1 - moved_state.offense_team,
                requires_inbound=jnp.asarray(False),
                inbound_selection_key=inbound_selection_key,
                jax=jax,
                jnp=jnp,
            )
            clearance_event = (
                (~game_done)
                & (final_state.game_phase == GAME_PHASE_LIVE)
                & final_state.clearance_achieved.astype(jnp.bool_)
            )
            return base_output._replace(
                state=final_state,
                done=game_done,
                turnover=jnp.asarray(1, dtype=jnp.int8),
                terminal_episode_steps=jnp.where(
                    game_done,
                    final_state.step_count.astype(jnp.int32),
                    zero_steps,
                ),
                turnover_player=safe_inbounder,
                turnover_reason=jnp.asarray(
                    TURNOVER_REASON_INTERCEPTED,
                    dtype=jnp.int32,
                ),
                steal_player=interceptor,
                possession_ended=possession_ended.astype(jnp.int8),
                possession_end_reason=jnp.asarray(
                    POSSESSION_END_TURNOVER,
                    dtype=jnp.int32,
                ),
                completed_possession_live_steps=completed_possession_live_steps,
                clearance_event=clearance_event.astype(jnp.int8),
                clearance_elapsed_steps=jnp.where(
                    clearance_event,
                    jnp.maximum(
                        jnp.asarray(0, dtype=jnp.int32),
                        static.shot_clock_max.astype(jnp.int32)
                        - final_state.shot_clock.astype(jnp.int32),
                    ),
                    zero_steps,
                ),
                turnover_before_clearance=(
                    ~state.clearance_achieved.astype(jnp.bool_)
                ).astype(jnp.int8),
            )

        def _inbound_violation(_):
            (
                final_state,
                game_done,
                possession_ended,
                completed_possession_live_steps,
            ) = _finalize_possession_single(
                static,
                moved_state,
                possession_ended=jnp.asarray(True),
                possession_end_reason=jnp.asarray(
                    POSSESSION_END_INBOUND_VIOLATION,
                    dtype=jnp.int32,
                ),
                next_offense_team=1 - moved_state.offense_team,
                requires_inbound=jnp.asarray(True),
                inbound_selection_key=inbound_selection_key,
                jax=jax,
                jnp=jnp,
            )
            return base_output._replace(
                state=final_state,
                done=game_done,
                turnover=jnp.asarray(1, dtype=jnp.int8),
                terminal_episode_steps=jnp.where(
                    game_done,
                    final_state.step_count.astype(jnp.int32),
                    zero_steps,
                ),
                turnover_player=safe_inbounder,
                turnover_reason=violation_reason,
                possession_ended=possession_ended.astype(jnp.int8),
                possession_end_reason=jnp.asarray(
                    POSSESSION_END_INBOUND_VIOLATION,
                    dtype=jnp.int32,
                ),
                completed_possession_live_steps=completed_possession_live_steps,
                turnover_before_clearance=(
                    ~state.clearance_achieved.astype(jnp.bool_)
                ).astype(jnp.int8),
            )

        return jax.lax.cond(
            intercepted,
            _intercepted_pass,
            lambda __: jax.lax.cond(
                completed,
                _completed_pass,
                lambda ___: jax.lax.cond(
                    inbound_violation,
                    _inbound_violation,
                    lambda ____: base_output,
                    operand=None,
                ),
                operand=None,
            ),
            operand=None,
        )

    def _run_active(_):
        (
            pressure_key,
            pressure_recipient_key,
            action_key,
            move_key,
            inbound_selection_key,
        ) = jax.random.split(key, 5)
        next_state = _replace_state(
            state,
            step_count=state.step_count + 1,
            shot_clock=state.shot_clock
            - (
                static.episode_end_mode
                == jnp.asarray(EPISODE_END_GAME_CLOCK, dtype=jnp.int8)
            ).astype(jnp.int32),
            live_possession_steps=state.live_possession_steps + jnp.asarray(1, dtype=jnp.int32),
            possession_game_clock_seconds=(
                state.possession_game_clock_seconds
                + (
                    static.episode_end_mode
                    == jnp.asarray(EPISODE_END_GAME_CLOCK, dtype=jnp.int8)
                ).astype(jnp.int32)
            ),
            episode_ended=jnp.asarray(0, dtype=state.episode_ended.dtype),
        )
        next_state = advance_intent_clock_single(static, next_state, jnp)

        pressure_probs, total_pressure_prob = _pressure_turnover_probs_single(static, next_state, jax, jnp)
        next_state = _replace_state(
            next_state,
            pressure_exposure=next_state.pressure_exposure + jnp.maximum(0.0, total_pressure_prob),
        )
        pressure_draws = jax.random.uniform(pressure_key, shape=pressure_probs.shape)
        pressure_success = pressure_draws < pressure_probs
        pressure_turnover = jnp.any(pressure_success)
        # Once a pressure turnover occurs, choose its recipient independently
        # of roster order.  ``pressure_probs`` is the current per-defender
        # pressure strength; categorical sampling from their log values is a
        # softmax over those strengths.  This is deliberately separate from
        # the compound event draw above, preserving the established aggregate
        # turnover probability while making future player-specific steal skill
        # a natural addition to the selection logits.
        pressure_logits = jnp.where(
            pressure_probs > 0.0,
            jnp.log(pressure_probs),
            -jnp.inf,
        )
        pressure_def_idx = jax.random.categorical(
            pressure_recipient_key,
            pressure_logits,
        )
        pressure_holder = _active_defense_ids_single(static, next_state, jax)[pressure_def_idx]

        def _pressure_done(_):
            pressure_turnover_player = jnp.clip(next_state.ball_holder, 0, next_state.positions.shape[0] - 1)
            redistribution_enabled = static.enable_rebound_reward_redistribution.astype(jnp.bool_)
            pressure_reward_settlement = jnp.where(
                redistribution_enabled,
                -next_state.rebound_reward_advance_paid.astype(jnp.float32),
                zero_float,
            )
            pressure_base_rewards = _offense_team_reward_vector_single(
                static, next_state, pressure_reward_settlement, jnp
            )
            pressure_state = _replace_state(
                next_state,
                ball_holder=pressure_holder,
                rebound_reward_advance_paid=zero_float,
            )
            (
                pressure_state,
                pressure_game_done,
                pressure_possession_ended,
                pressure_completed_possession_live_steps,
            ) = _finalize_possession_single(
                static,
                pressure_state,
                possession_ended=jnp.asarray(True),
                possession_end_reason=jnp.asarray(POSSESSION_END_TURNOVER, dtype=jnp.int32),
                next_offense_team=1 - next_state.offense_team,
                # A defender-pressure turnover is a live-ball steal.  The
                # selected defender already controls the ball, so the new
                # offense continues from that location and must clear unless
                # the holder is already beyond the arc.
                requires_inbound=jnp.asarray(False),
                inbound_selection_key=inbound_selection_key,
                jax=jax,
                jnp=jnp,
            )
            pressure_done = jnp.where(
                static.enable_multi_possession.astype(jnp.bool_),
                pressure_game_done,
                jnp.asarray(True),
            )
            pressure_state = _replace_state(
                pressure_state,
                episode_ended=pressure_done.astype(pressure_state.episode_ended.dtype),
            )
            pressure_rewards = pressure_base_rewards
            phi_r_shape = zero_float
            phi_prev = zero_float
            phi_next = zero_float
            phi_beta = zero_float
            pressure_clearance_event = (
                static.enable_multi_possession.astype(jnp.bool_)
                & (~pressure_done)
                & (pressure_state.game_phase == GAME_PHASE_LIVE)
                & pressure_state.clearance_achieved.astype(jnp.bool_)
            )
            return StepBatchOutput(
                shot_suppression_before_resistance=zero_float,
                shot_suppression_after_resistance=zero_float,
                shot_blocked=zero_flag,
                shot_blocker=no_player,
                shot_is_finish=zero_flag,
                shot_contested=zero_flag,
                shot_perimeter_contest_candidates=zero_flag.astype(jnp.int32),
                shot_rim_contest_candidates=zero_flag.astype(jnp.int32),
                shot_open_probability=zero_float,
                shot_conditional_probability=zero_float,
                shot_block_probability=zero_float,
                state=pressure_state,
                rewards=pressure_rewards,
                done=pressure_done,
                pass_attempt=zero_flag,
                pass_passer=no_player,
                pass_receiver=no_player,
                completed_pass=zero_flag,
                assist=zero_flag,
                turnover=jnp.asarray(1, dtype=jnp.int8),
                terminal_episode_steps=jnp.where(
                    pressure_done,
                    pressure_state.step_count.astype(jnp.int32),
                    zero_steps,
                ),
                shot_attempt=zero_flag,
                shot_success=zero_flag,
                shot_shooter=no_player,
                shot_value=zero_float,
                shot_expected_points=zero_float,
                shot_distance=zero_float,
                shot_type=jnp.asarray(SHOT_TYPE_NONE, dtype=jnp.int32),
                shot_q=zero_steps,
                shot_r=zero_steps,
                potential_assist=zero_flag,
                assist_passer=no_player,
                turnover_player=jnp.where(next_state.ball_holder >= 0, pressure_turnover_player, no_player),
                turnover_reason=jnp.asarray(TURNOVER_REASON_DEFENDER_PRESSURE, dtype=jnp.int32),
                steal_player=pressure_holder.astype(jnp.int32),
                offensive_three_seconds=zero_flag,
                defensive_lane_violation=zero_flag,
                defensive_lane_violation_player=no_player,
                rebound_attempt=zero_flag,
                offensive_rebound=zero_flag,
                defensive_rebound=zero_flag,
                rebound_counterfactual_advantages=jnp.zeros((state.positions.shape[0],), dtype=jnp.float32),
                rebound_counterfactual_mask=jnp.zeros((state.positions.shape[0],), dtype=jnp.int8),
                rebound_target_cell=no_player,
                rebound_winner=no_player,
                rebound_global_contest=zero_flag,
                shot_clock_reset_14=zero_flag,
                rebound_reward_advance=zero_float,
                rebound_reward_settlement=pressure_reward_settlement,
                phi_r_shape=phi_r_shape,
                phi_prev=phi_prev,
                phi_next=phi_next,
                phi_beta=phi_beta,
                game_reward=zero_rewards,
                winner_reward=zero_rewards,
                auxiliary_reward=zero_rewards,
                team_a_score_delta=zero_float,
                team_b_score_delta=zero_float,
                rebound_diagnostics=zero_rebound_diagnostics,
                possession_ended=pressure_possession_ended.astype(jnp.int8),
                possession_end_reason=jnp.asarray(POSSESSION_END_TURNOVER, dtype=jnp.int32),
                completed_possession_live_steps=pressure_completed_possession_live_steps,
                completed_possession_game_clock_seconds=jnp.where(
                    pressure_possession_ended.astype(jnp.bool_),
                    next_state.possession_game_clock_seconds.astype(jnp.int32),
                    zero_steps,
                ),
                clearance_event=pressure_clearance_event.astype(jnp.int8),
                clearance_elapsed_steps=jnp.where(
                    pressure_clearance_event,
                    jnp.maximum(
                        jnp.asarray(0, dtype=jnp.int32),
                        static.shot_clock_max.astype(jnp.int32)
                        - pressure_state.shot_clock.astype(jnp.int32),
                    ),
                    zero_steps,
                ),
                turnover_before_clearance=(
                    static.enable_multi_possession.astype(jnp.bool_)
                    & (~state.clearance_achieved.astype(jnp.bool_))
                ).astype(jnp.int8),
                check_opportunity=zero_flag,
                check_setup_opportunity=zero_flag,
                check_setup_step=zero_flag,
                check_pickup=zero_flag,
                check_violation=zero_flag,
                check_space_offense_violation=zero_flag,
                check_space_defense_violation=zero_flag,
                check_space_double_violation=zero_flag,
                check_space_random_resolution=zero_flag,
                check_pickup_steps=zero_steps,
                truncated=zero_flag,
                truncation_reason=jnp.asarray(
                    TRUNCATION_REASON_NONE, dtype=jnp.int32
                ),
            )

        def _normal_step(_):
            shot_clock_state = _replace_state(
                next_state,
                shot_clock=next_state.shot_clock
                - (
                    static.episode_end_mode
                    == jnp.asarray(EPISODE_END_POSSESSIONS, dtype=jnp.int8)
                ).astype(jnp.int32),
            )
            ball_holder = shot_clock_state.ball_holder
            safe_holder = jnp.clip(ball_holder, 0, actions.shape[0] - 1)
            holder_action = actions[safe_holder]
            holder_has_ball = ball_holder >= 0
            is_shot = holder_has_ball & (holder_action == ActionType.SHOOT.value)
            clearance_violation = (
                is_shot
                & static.enable_multi_possession.astype(jnp.bool_)
                & (
                    (~shot_clock_state.clearance_achieved.astype(jnp.bool_))
                    | (
                        static.require_all_offense_clear
                        & (
                            ~_team_clearance_satisfied_single(
                                static, shot_clock_state, jnp
                            )
                        )
                    )
                )
            )
            is_pass = holder_has_ball & (holder_action >= PASS_ACTION_START) & (holder_action < PASS_ACTION_END)
            pass_attempt = is_pass.astype(jnp.int8)

            shot_key, pass_key, rebound_target_key, rebound_winner_key = jax.random.split(action_key, 4)
            positions_after = shot_clock_state.positions
            ball_holder_after = shot_clock_state.ball_holder
            assist_active = shot_clock_state.assist_active
            assist_passer = shot_clock_state.assist_passer
            assist_recipient = shot_clock_state.assist_recipient
            assist_expires_at = shot_clock_state.assist_expires_at
            rewards = zero_rewards
            shot_active = jnp.asarray(False)
            shot_success = jnp.asarray(False)
            shot_expected_points = jnp.asarray(0.0, dtype=jnp.float32)
            shot_shooter = safe_holder
            turnover_from_action = jnp.asarray(False)
            pass_success = jnp.asarray(False)

            if_state = _single_state_to_batched(shot_clock_state, jnp)
            shot_profile = build_shot_profile_batch(static, if_state, jnp)
            shot_values = shot_profile["shot_value"][0]
            shot_ep_all = shot_profile["expected_points"][0]
            shot_distances = shot_profile["distance"][0]

            def _do_clearance_violation(_):
                return (
                    ball_holder_after,
                    assist_active,
                    assist_passer,
                    assist_recipient,
                    assist_expires_at,
                    jnp.asarray(False),
                    jnp.asarray(False),
                    jnp.asarray(0.0, dtype=jnp.float32),
                    jnp.asarray(0.0, dtype=jnp.float32),
                    jnp.asarray(0.0, dtype=jnp.float32),
                    jnp.asarray(True),
                    jnp.asarray(False),
                    jnp.asarray(TURNOVER_REASON_CLEARANCE_VIOLATION, dtype=jnp.int32),
                    no_player,
                    no_player,
                )

            block_draw = jax.random.uniform(jax.random.fold_in(shot_key, 84))
            blocked = block_draw < shot_profile["block_probability"][0, safe_holder]
            blocker_candidates = shot_profile["blocker_candidates"][0, safe_holder]
            blocker = jax.random.categorical(
                jax.random.fold_in(shot_key, 85),
                jnp.where(blocker_candidates, 0.0, -jnp.inf),
            ).astype(jnp.int32)

            def _do_shot(_):
                draw = jax.random.uniform(shot_key)
                success = (~blocked) & (draw < shot_profile["conditional_probability"][0, safe_holder])
                new_holder = jnp.where(success, ball_holder_after, jnp.asarray(-1, dtype=jnp.int32))
                return (
                    new_holder,
                    assist_active,
                    assist_passer,
                    assist_recipient,
                    assist_expires_at,
                    jnp.asarray(True),
                    success,
                    shot_values[safe_holder],
                    shot_ep_all[safe_holder],
                    shot_distances[safe_holder].astype(jnp.float32),
                    jnp.asarray(False),
                    jnp.asarray(False),
                    no_reason,
                    no_player,
                    no_player,
                )

            def _do_pass(_):
                slot_idx = holder_action - PASS_ACTION_START
                receiver = static.pointer_pass_target_ids[safe_holder, jnp.clip(slot_idx, 0, 5)]
                interceptor_key = jax.random.fold_in(pass_key, 1)
                steal_contribs = _pass_steal_contribs_single(static, shot_clock_state, jnp)
                pass_probs = 1.0 - jnp.prod(1.0 - steal_contribs, axis=-1)
                pass_draw = jax.random.uniform(pass_key)
                active_offense_ids = _active_offense_ids_single(static, shot_clock_state, jax)
                receiver_slot = jnp.argmax((active_offense_ids == receiver).astype(jnp.int32))
                receiver_safe_slot = jnp.clip(receiver_slot, 0, pass_probs.shape[0] - 1)
                receiver_is_teammate = jnp.any(active_offense_ids == receiver)
                safe_receiver = jnp.clip(receiver, 0, actions.shape[0] - 1)
                _, receiver_found = _lookup_cell_indices(
                    static.cell_coords,
                    shot_clock_state.positions[safe_receiver][None, :],
                    jnp,
                )
                receiver_valid = (
                    (receiver >= 0)
                    & receiver_is_teammate
                    & receiver_found[0]
                )
                steal_prob = jnp.where(
                    receiver_valid,
                    pass_probs[receiver_safe_slot],
                    0.0,
                )
                theft = (~receiver_valid) | (pass_draw < steal_prob)
                receiver_steal_contribs = jnp.where(
                    receiver_valid,
                    steal_contribs[receiver_safe_slot],
                    jnp.zeros_like(steal_contribs[receiver_safe_slot]),
                )
                has_interceptor_weight = jnp.sum(receiver_steal_contribs) > 0.0
                interceptor_logits = jnp.where(
                    receiver_steal_contribs > 0.0,
                    jnp.log(jnp.maximum(receiver_steal_contribs, 1.0e-8)),
                    jnp.asarray(-1.0e9, dtype=jnp.float32),
                )
                sampled_interceptor_idx = jax.random.categorical(interceptor_key, interceptor_logits).astype(jnp.int32)
                active_defense_ids = _active_defense_ids_single(static, shot_clock_state, jax)
                sampled_steal_holder = active_defense_ids[
                    jnp.clip(sampled_interceptor_idx, 0, active_defense_ids.shape[0] - 1)
                ]
                fallback_steal_holder = _turnover_to_defense_single(
                    static, shot_clock_state, shot_clock_state.positions, safe_holder, jax, jnp
                )
                steal_holder = jnp.where(has_interceptor_weight, sampled_steal_holder, fallback_steal_holder)
                new_holder = jnp.where(theft, steal_holder, receiver)
                new_assist_active = jnp.where(theft, jnp.asarray(0, dtype=jnp.int8), jnp.asarray(1, dtype=jnp.int8))
                new_assist_passer = jnp.where(theft, jnp.asarray(-1, dtype=jnp.int32), safe_holder)
                new_assist_recipient = jnp.where(theft, jnp.asarray(-1, dtype=jnp.int32), receiver)
                new_assist_expires = jnp.where(
                    theft,
                    jnp.asarray(-1, dtype=jnp.int32),
                    shot_clock_state.step_count + static.assist_window.astype(jnp.int32),
                )
                turnover_reason = jnp.where(
                    ~receiver_valid,
                    jnp.asarray(TURNOVER_REASON_PASS_OUT_OF_BOUNDS, dtype=jnp.int32),
                    jnp.asarray(TURNOVER_REASON_INTERCEPTED, dtype=jnp.int32),
                )
                return (
                    new_holder,
                    new_assist_active,
                    new_assist_passer,
                    new_assist_recipient,
                    new_assist_expires,
                    jnp.asarray(False),
                    jnp.asarray(False),
                    jnp.asarray(0.0, dtype=jnp.float32),
                    jnp.asarray(0.0, dtype=jnp.float32),
                    jnp.asarray(0.0, dtype=jnp.float32),
                    theft,
                    ~theft,
                    turnover_reason,
                    receiver.astype(jnp.int32),
                    jnp.where(receiver_valid & theft, steal_holder.astype(jnp.int32), no_player),
                )

            (
                ball_holder_after,
                assist_active,
                assist_passer,
                assist_recipient,
                assist_expires_at,
                shot_active,
                shot_success,
                shot_value,
                shot_expected_points,
                shot_distance,
                turnover_from_action,
                pass_success,
                action_turnover_reason,
                pass_receiver,
                action_steal_player,
            ) = jax.lax.cond(
                clearance_violation,
                _do_clearance_violation,
                lambda _: jax.lax.cond(
                    is_shot,
                    _do_shot,
                    lambda __: jax.lax.cond(
                        is_pass,
                        _do_pass,
                        lambda ___: (
                            ball_holder_after,
                            assist_active,
                            assist_passer,
                            assist_recipient,
                            assist_expires_at,
                            jnp.asarray(False),
                            jnp.asarray(False),
                            jnp.asarray(0.0, dtype=jnp.float32),
                            jnp.asarray(0.0, dtype=jnp.float32),
                            jnp.asarray(0.0, dtype=jnp.float32),
                            jnp.asarray(False),
                            jnp.asarray(False),
                            no_reason,
                            no_player,
                            no_player,
                        ),
                        operand=None,
                    ),
                    operand=None,
                ),
                operand=None,
            )

            player_indices = jnp.arange(actions.shape[0], dtype=jnp.int32)
            shooter_fixed_actions = jnp.where(
                shot_active & (player_indices == safe_holder),
                jnp.asarray(ActionType.NOOP.value, dtype=jnp.int32),
                actions,
            )
            non_holder_pass = (player_indices != safe_holder) & (actions >= PASS_ACTION_START) & (actions < PASS_ACTION_END)
            movement_actions = jnp.where(
                shot_active & non_holder_pass,
                jnp.asarray(ActionType.NOOP.value, dtype=jnp.int32),
                shooter_fixed_actions,
            )
            movement_skipped = turnover_from_action
            positions_after, ball_holder_after, movement_turnover, movement_turnover_player = jax.lax.cond(
                movement_skipped,
                lambda _: (positions_after, ball_holder_after, jnp.asarray(False), no_player),
                lambda _: _resolve_movement_single(
                    static,
                    _replace_state(shot_clock_state, positions=positions_after, ball_holder=ball_holder_after),
                    movement_actions,
                    move_key,
                    jax,
                    jnp,
                ),
                operand=None,
            )

            shot_type = jnp.where(
                shot_active,
                shot_profile["shot_type"][0, safe_holder],
                jnp.asarray(SHOT_TYPE_NONE, dtype=jnp.int32),
            )

            final_state = _replace_state(
                shot_clock_state,
                positions=positions_after,
                ball_holder=ball_holder_after,
                assist_active=assist_active,
                assist_passer=assist_passer,
                assist_recipient=assist_recipient,
                assist_expires_at=assist_expires_at,
            )
            final_state = _clear_reentered_inbound_metadata_single(
                static,
                final_state,
                jnp,
            )
            final_state = _apply_clearance_for_current_holder_single(
                static,
                final_state,
                jnp,
            )
            clearance_penalty = (
                clearance_violation & static.require_all_offense_clear
            ).astype(jnp.float32)
            opponent_is_a = state.offense_team == TEAM_B
            final_state = _replace_state(
                final_state,
                team_a_score=final_state.team_a_score
                + clearance_penalty * opponent_is_a,
                team_b_score=final_state.team_b_score
                + clearance_penalty * (~opponent_is_a),
                offense_score=final_state.offense_score
                + clearance_penalty * opponent_is_a,
                defense_score=final_state.defense_score
                + clearance_penalty * (~opponent_is_a),
            )
            shooter_is_team_a = static.role_encoding[shot_shooter] > 0.0
            scored_points = shot_value * shot_success.astype(jnp.float32)
            final_state = _replace_state(
                final_state,
                offense_score=final_state.offense_score + jnp.where(shooter_is_team_a, scored_points, 0.0),
                defense_score=final_state.defense_score + jnp.where(shooter_is_team_a, 0.0, scored_points),
                team_a_score=final_state.team_a_score
                + jnp.where(shooter_is_team_a, scored_points, 0.0),
                team_b_score=final_state.team_b_score
                + jnp.where(shooter_is_team_a, 0.0, scored_points),
            )

            shot_position = shot_clock_state.positions[shot_shooter]
            shot_cell_idx, shot_cell_found = _lookup_cell_indices(static.cell_coords, shot_position, jnp)
            shot_cell_idx = jnp.where(shot_cell_found, shot_cell_idx.astype(jnp.int32), jnp.asarray(0, dtype=jnp.int32))
            missed_shot = shot_active & (~shot_success)
            rebound_enabled = static.enable_rebounds.astype(jnp.bool_)
            rebound_active = rebound_enabled & missed_shot
            raw_rebound_probs = static.rebound_target_probs[
                jnp.clip(shot_type, 0, static.rebound_target_probs.shape[0] - 1),
                jnp.clip(shot_cell_idx, 0, static.rebound_target_probs.shape[1] - 1),
            ]
            uniform_probs = jnp.full_like(raw_rebound_probs, 1.0 / float(raw_rebound_probs.shape[0]))
            mixed_rebound_probs = (
                ((1.0 - static.rebound_target_uniform_mix) * raw_rebound_probs)
                + (static.rebound_target_uniform_mix * uniform_probs)
            )
            target_logits = jnp.log(jnp.maximum(mixed_rebound_probs, 1.0e-8)) / static.rebound_target_temperature
            sampled_rebound_target = jax.random.categorical(rebound_target_key, target_logits).astype(jnp.int32)
            player_cell_idx, player_cell_found = _lookup_cell_indices(static.cell_coords, final_state.positions, jnp)
            safe_player_cell_idx = jnp.where(player_cell_found, player_cell_idx.astype(jnp.int32), jnp.asarray(0, dtype=jnp.int32))
            rebound_distances = static.cell_distance_matrix[
                jnp.clip(safe_player_cell_idx, 0, static.cell_distance_matrix.shape[0] - 1),
                jnp.clip(sampled_rebound_target, 0, static.cell_distance_matrix.shape[1] - 1),
            ].astype(jnp.float32)
            target_basket_distance = static.basket_distance_by_cell[
                jnp.clip(sampled_rebound_target, 0, static.basket_distance_by_cell.shape[0] - 1)
            ].astype(jnp.float32)
            player_basket_distances = static.basket_distance_by_cell[
                jnp.clip(safe_player_cell_idx, 0, static.basket_distance_by_cell.shape[0] - 1)
            ].astype(jnp.float32)
            basket_position_penalty = jnp.maximum(
                jnp.asarray(0.0, dtype=jnp.float32),
                player_basket_distances - target_basket_distance,
            )
            effective_rebound_distances = (
                rebound_distances
                - (static.rebound_skill_weight * final_state.rebound_skill.astype(jnp.float32))
            )
            raw_global_winner_logits = (
                (-static.rebound_winner_distance_weight * effective_rebound_distances)
                - (static.rebound_basket_position_weight * basket_position_penalty)
            ) / static.rebound_winner_temperature
            # Rebounds are resolved after simultaneous movement. A player who
            # entered the court on this shot tick may contend; a still-outside
            # inbounder cannot be assigned a rebound through the safe-cell
            # fallback used for distance-table lookups.
            global_winner_logits = jnp.where(
                player_cell_found,
                raw_global_winner_logits,
                jnp.asarray(-1.0e9, dtype=jnp.float32),
            )
            player_player_distances = static.cell_distance_matrix[
                jnp.clip(safe_player_cell_idx, 0, static.cell_distance_matrix.shape[0] - 1)[:, None],
                jnp.clip(safe_player_cell_idx, 0, static.cell_distance_matrix.shape[1] - 1)[None, :],
            ].astype(jnp.int32)
            local_eligible, _contest_radius_used, contest_fallback_global = _local_rebound_contest_mask_from_distances(
                static,
                rebound_distances.astype(jnp.int32),
                player_player_distances,
                jnp,
                participant_mask=player_cell_found,
            )
            local_winner_logits = jnp.where(
                local_eligible,
                global_winner_logits,
                jnp.asarray(-1.0e9, dtype=jnp.float32),
            )
            use_local_contest = (
                (static.rebound_contest_mode == REBOUND_CONTEST_MODE_LOCAL)
                & (~contest_fallback_global)
            )
            winner_logits = jnp.where(use_local_contest, local_winner_logits, global_winner_logits)
            rebound_global_contest = rebound_active & (~use_local_contest)
            def _counterfactual_positioning_signal(_):
                n_players = final_state.positions.shape[0]
                actual_winner_probs = jax.nn.softmax(winner_logits, axis=-1)
                active_role_encoding = _active_role_encoding_single(static, final_state, jnp)
                offense_mask = (active_role_encoding > 0.0).astype(jnp.float32)
                actual_offense_mass = jnp.sum(actual_winner_probs * offense_mask)
                actual_team_mass = jnp.where(
                    active_role_encoding > 0.0,
                    actual_offense_mass,
                    1.0 - actual_offense_mass,
                )
                counterfactual_positions = jnp.broadcast_to(
                    final_state.positions[None, :, :],
                    (n_players, n_players, final_state.positions.shape[-1]),
                )
                counterfactual_positions = jnp.where(
                    jnp.eye(n_players, dtype=jnp.bool_)[:, :, None],
                    jnp.broadcast_to(
                        shot_clock_state.positions[None, :, :],
                        counterfactual_positions.shape,
                    ),
                    counterfactual_positions,
                )
                counterfactual_logits, _counterfactual_local_eligible, _counterfactual_use_local = (
                    _rebound_winner_logits_for_positions(
                        static,
                        counterfactual_positions,
                        final_state.rebound_skill,
                        sampled_rebound_target,
                        jnp,
                    )
                )
                counterfactual_winner_probs = jax.nn.softmax(counterfactual_logits, axis=-1)
                counterfactual_offense_mass = jnp.sum(
                    counterfactual_winner_probs * offense_mask[None, :],
                    axis=-1,
                )
                counterfactual_team_mass = jnp.where(
                    active_role_encoding > 0.0,
                    counterfactual_offense_mass,
                    1.0 - counterfactual_offense_mass,
                )
                moved = jnp.any(
                    final_state.positions != shot_clock_state.positions,
                    axis=-1,
                )
                eligible_for_credit = jnp.where(
                    use_local_contest,
                    local_eligible,
                    player_cell_found,
                )
                signal_mask = (
                    rebound_active
                    & moved
                    & eligible_for_credit
                ).astype(jnp.int8)
                return (
                    (actual_team_mass - counterfactual_team_mass).astype(jnp.float32),
                    signal_mask,
                )

            def _no_counterfactual_positioning_signal(_):
                return (
                    jnp.zeros((final_state.positions.shape[0],), dtype=jnp.float32),
                    jnp.zeros((final_state.positions.shape[0],), dtype=jnp.int8),
                )

            (
                rebound_counterfactual_advantages,
                rebound_counterfactual_mask,
            ) = jax.lax.cond(
                static.rebound_counterfactual_positioning_enabled.astype(jnp.bool_),
                _counterfactual_positioning_signal,
                _no_counterfactual_positioning_signal,
                operand=None,
            )
            rebound_diagnostics = build_rebound_diagnostics(
                rebound_active=rebound_active,
                role_encoding=_active_role_encoding_single(static, final_state, jnp),
                rebound_skill=final_state.rebound_skill,
                rebound_distances=rebound_distances,
                basket_position_penalty=basket_position_penalty,
                distance_weight=static.rebound_winner_distance_weight,
                basket_weight=static.rebound_basket_position_weight,
                skill_weight=static.rebound_skill_weight,
                temperature=static.rebound_winner_temperature,
                global_winner_logits=raw_global_winner_logits,
                winner_logits=winner_logits,
                use_local_contest=use_local_contest,
                local_eligible=local_eligible,
                participant_mask=player_cell_found,
                jax=jax,
                jnp=jnp,
            )
            sampled_rebound_winner = jax.random.categorical(rebound_winner_key, winner_logits).astype(jnp.int32)
            rebound_winner_is_offense = _active_role_encoding_single(
                static, final_state, jnp
            )[jnp.clip(sampled_rebound_winner, 0, static.role_encoding.shape[0] - 1)] > 0.0
            offensive_rebound = rebound_active & rebound_winner_is_offense
            defensive_rebound = rebound_active & (~rebound_winner_is_offense)
            shot_clock_reset_14 = offensive_rebound & (final_state.shot_clock < static.offensive_rebound_shot_clock_reset)
            final_state = _replace_state(
                final_state,
                ball_holder=jnp.where(rebound_active, sampled_rebound_winner, final_state.ball_holder),
                shot_clock=jnp.where(
                    offensive_rebound,
                    jnp.maximum(final_state.shot_clock, static.offensive_rebound_shot_clock_reset),
                    final_state.shot_clock,
                ),
                offense_lane_steps=jnp.where(
                    offensive_rebound,
                    jnp.zeros_like(final_state.offense_lane_steps),
                    final_state.offense_lane_steps,
                ),
                defense_lane_steps=jnp.where(
                    offensive_rebound,
                    jnp.zeros_like(final_state.defense_lane_steps),
                    final_state.defense_lane_steps,
                ),
            )
            redistribution_enabled = static.enable_rebound_reward_redistribution.astype(jnp.bool_)
            advance_available = (
                (~static.rebound_reward_once_per_possession.astype(jnp.bool_))
                | (final_state.rebound_reward_advance_paid <= 0.0)
            )
            rebound_reward_advance = jnp.where(
                redistribution_enabled & offensive_rebound & advance_available,
                static.offensive_rebound_reward_advance.astype(jnp.float32),
                zero_float,
            )
            final_state = _replace_state(
                final_state,
                rebound_reward_advance_paid=(
                    final_state.rebound_reward_advance_paid + rebound_reward_advance
                ),
            )
            rewards = rewards + _offense_team_reward_vector_single(
                static, final_state, rebound_reward_advance, jnp
            )

            per_team_pass = static.pass_reward / static.offense_ids.shape[0]
            offense_mask = _active_role_encoding_single(static, final_state, jnp) > 0.0
            rewards = rewards + (
                jnp.where(offense_mask, per_team_pass, -per_team_pass) * pass_success.astype(jnp.float32)
            )

            shot_terminal = shot_active & (shot_success | (~rebound_enabled) | defensive_rebound)
            done = turnover_from_action | movement_turnover | shot_terminal
            use_rebound_terminal_ep = (
                rebound_enabled
                & (
                    static.rebound_terminal_reward_mode
                    == jnp.asarray(REBOUND_TERMINAL_REWARD_LAST_SHOT_EP_ON_DEFENSIVE_REBOUND, dtype=jnp.int32)
                )
            )
            use_rebound_last_shot_ep = (
                rebound_enabled
                & (
                    static.rebound_terminal_reward_mode
                    == jnp.asarray(REBOUND_TERMINAL_REWARD_LAST_SHOT_EP, dtype=jnp.int32)
                )
            )
            rebound_actual_reward = scored_points
            rebound_terminal_ep_reward = jnp.where(
                shot_success,
                scored_points,
                jnp.where(defensive_rebound, shot_expected_points, jnp.asarray(0.0, dtype=jnp.float32)),
            )
            rebound_last_shot_ep_reward = jnp.where(
                shot_terminal,
                shot_expected_points,
                jnp.asarray(0.0, dtype=jnp.float32),
            )
            rebound_reward_value = jnp.where(
                use_rebound_last_shot_ep,
                rebound_last_shot_ep_reward,
                jnp.where(
                    use_rebound_terminal_ep,
                    rebound_terminal_ep_reward,
                    rebound_actual_reward,
                ),
            )
            shot_reward_value = jnp.where(rebound_enabled, rebound_reward_value, shot_expected_points)
            per_team_shot = shot_reward_value / static.offense_ids.shape[0]
            rewards = rewards + (
                jnp.where(offense_mask, per_team_shot, -per_team_shot) * shot_active.astype(jnp.float32)
            )
            assist_valid = (
                final_state.assist_active.astype(jnp.bool_)
                & (final_state.assist_recipient == shot_shooter)
                & (final_state.step_count <= final_state.assist_expires_at)
            )
            assist_event = (assist_valid & shot_active & shot_success).astype(jnp.int8)
            potential_amt = static.potential_assist_pct * shot_expected_points
            full_amt = static.full_assist_bonus_pct * shot_expected_points
            rewards = rewards + (
                jnp.where(
                    offense_mask,
                    potential_amt / static.offense_ids.shape[0],
                    -potential_amt / static.offense_ids.shape[0],
                )
                * (assist_valid & shot_active).astype(jnp.float32)
            )
            rewards = rewards + (
                jnp.where(
                    offense_mask,
                    full_amt / static.offense_ids.shape[0],
                    -full_amt / static.offense_ids.shape[0],
                )
                * (assist_valid & shot_active & shot_success).astype(jnp.float32)
            )
            final_state = _replace_state(
                final_state,
                assist_active=jnp.where(shot_active, jnp.asarray(0, dtype=jnp.int8), final_state.assist_active),
                assist_passer=jnp.where(shot_active, jnp.asarray(-1, dtype=jnp.int32), final_state.assist_passer),
                assist_recipient=jnp.where(
                    shot_active,
                    jnp.asarray(-1, dtype=jnp.int32),
                    final_state.assist_recipient,
                ),
                assist_expires_at=jnp.where(
                    shot_active,
                    jnp.asarray(-1, dtype=jnp.int32),
                    final_state.assist_expires_at,
                ),
            )

            (
                final_state,
                offensive_three_seconds_turnover,
                offensive_three_seconds_player,
            ) = jax.lax.cond(
                shot_active | turnover_from_action,
                lambda _: (
                    final_state,
                    jnp.asarray(False),
                    no_player,
                ),
                lambda _: _apply_offensive_three_seconds_single(
                    static,
                    final_state,
                    actions,
                    jax,
                    jnp,
                ),
                operand=None,
            )
            (
                final_state,
                defensive_lane_violation,
                defensive_lane_violation_player,
            ) = jax.lax.cond(
                clearance_violation & static.require_all_offense_clear,
                lambda _: (
                    final_state,
                    jnp.asarray(False),
                    no_player,
                ),
                lambda _: _apply_defensive_lane_rule_single(
                    static,
                    final_state,
                    shot_active=shot_active,
                    jax=jax,
                    jnp=jnp,
                ),
                operand=None,
            )
            per_team_violation = static.violation_reward / static.offense_ids.shape[0]
            # The defensive technical controls this tick's restart. Its
            # interrupted pass must not also count as a completion, failed
            # pass, turnover, or steal in training/evaluation statistics.
            rewards = rewards - (
                jnp.where(offense_mask, per_team_pass, -per_team_pass)
                * (defensive_lane_violation & pass_success).astype(jnp.float32)
            )
            pass_success = pass_success & (~defensive_lane_violation)
            is_pass = is_pass & (~defensive_lane_violation)
            pass_attempt = is_pass.astype(jnp.int8)
            offensive_three_seconds_turnover = (
                offensive_three_seconds_turnover & (~defensive_lane_violation)
            )
            rewards = rewards + (
                jnp.where(offense_mask, per_team_violation, -per_team_violation)
                * defensive_lane_violation.astype(jnp.float32)
            )

            shot_clock_turnover = (final_state.shot_clock <= 0) & (~shot_active)
            done = done | offensive_three_seconds_turnover
            turnover_event = (
                (
                    turnover_from_action
                    | movement_turnover
                    | offensive_three_seconds_turnover
                    | shot_clock_turnover
                )
                & (~defensive_lane_violation)
            ).astype(jnp.int8)
            turnover_player = jnp.where(
                turnover_from_action,
                safe_holder,
                jnp.where(
                    movement_turnover,
                    movement_turnover_player,
                    jnp.where(
                        offensive_three_seconds_turnover,
                        offensive_three_seconds_player,
                        jnp.where(shot_clock_turnover, safe_holder, no_player),
                    ),
                ),
            )
            turnover_reason = jnp.where(
                turnover_from_action,
                action_turnover_reason,
                jnp.where(
                    movement_turnover,
                    jnp.asarray(TURNOVER_REASON_MOVE_OUT_OF_BOUNDS, dtype=jnp.int32),
                    jnp.where(
                        offensive_three_seconds_turnover,
                        jnp.asarray(TURNOVER_REASON_OFFENSIVE_THREE_SECONDS, dtype=jnp.int32),
                        jnp.where(
                            shot_clock_turnover,
                            jnp.asarray(TURNOVER_REASON_SHOT_CLOCK, dtype=jnp.int32),
                            no_reason,
                        ),
                    ),
                ),
            )
            turnover_player = jnp.where(turnover_event.astype(jnp.bool_), turnover_player, no_player)
            turnover_reason = jnp.where(turnover_event.astype(jnp.bool_), turnover_reason, no_reason)
            possession_ended = (done | shot_clock_turnover) & (~defensive_lane_violation)
            possession_end_reason = jnp.where(
                turnover_event.astype(jnp.bool_),
                jnp.asarray(POSSESSION_END_TURNOVER, dtype=jnp.int32),
                jnp.where(
                    defensive_lane_violation,
                    jnp.asarray(POSSESSION_END_DEFENSIVE_VIOLATION, dtype=jnp.int32),
                    jnp.where(
                        shot_active & shot_success,
                        jnp.asarray(POSSESSION_END_MADE_BASKET, dtype=jnp.int32),
                        jnp.where(
                            shot_terminal,
                            jnp.asarray(POSSESSION_END_DEFENSIVE_REBOUND, dtype=jnp.int32),
                            jnp.asarray(POSSESSION_END_NONE, dtype=jnp.int32),
                        ),
                    ),
                ),
            )
            rebound_reward_settlement = jnp.where(
                redistribution_enabled & possession_ended,
                -final_state.rebound_reward_advance_paid.astype(jnp.float32),
                zero_float,
            )
            rewards = rewards + _offense_team_reward_vector_single(
                static, final_state, rebound_reward_settlement, jnp
            )
            final_state = _replace_state(
                final_state,
                rebound_reward_advance_paid=jnp.where(
                    possession_ended, zero_float, final_state.rebound_reward_advance_paid
                ),
            )
            next_offense_team = jnp.where(
                defensive_lane_violation,
                final_state.offense_team,
                1 - final_state.offense_team,
            ).astype(jnp.int8)
            dead_ball_turnover = turnover_event.astype(jnp.bool_) & (
                (turnover_reason == jnp.asarray(TURNOVER_REASON_PASS_OUT_OF_BOUNDS, dtype=jnp.int32))
                | (turnover_reason == jnp.asarray(TURNOVER_REASON_MOVE_OUT_OF_BOUNDS, dtype=jnp.int32))
                | (turnover_reason == jnp.asarray(TURNOVER_REASON_SHOT_CLOCK, dtype=jnp.int32))
                | (turnover_reason == jnp.asarray(TURNOVER_REASON_OFFENSIVE_THREE_SECONDS, dtype=jnp.int32))
                | (turnover_reason == jnp.asarray(TURNOVER_REASON_CLEARANCE_VIOLATION, dtype=jnp.int32))
            )
            requires_inbound = (
                (possession_end_reason == jnp.asarray(POSSESSION_END_MADE_BASKET, dtype=jnp.int32))
                | dead_ball_turnover
                # Without rebound mechanics, a missed terminal shot has no
                # live winner to carry forward, so retain the safe dead-ball
                # boundary used by the legacy environment.
                | (
                    (possession_end_reason == jnp.asarray(POSSESSION_END_DEFENSIVE_REBOUND, dtype=jnp.int32))
                    & (~rebound_enabled)
                )
            )
            def _restart_after_technical(_):
                return (
                    _restart_after_defensive_technical_single(
                        static,
                        _replace_state(
                            final_state,
                            # Locate the restart from the interrupted offense,
                            # not the nullified interception's new holder.
                            ball_holder=shot_clock_state.ball_holder,
                            clearance_achieved=state.clearance_achieved,
                        ),
                        shot_clock_before_interruption=state.shot_clock,
                        inbound_selection_key=inbound_selection_key,
                        jax=jax,
                        jnp=jnp,
                    ),
                    jnp.asarray(False),
                    jnp.asarray(False),
                    zero_steps,
                )

            def _finalize_normal_possession(_):
                return _finalize_possession_single(
                    static,
                    final_state,
                    possession_ended=possession_ended,
                    possession_end_reason=possession_end_reason,
                    next_offense_team=next_offense_team,
                    requires_inbound=requires_inbound,
                    inbound_selection_key=inbound_selection_key,
                    jax=jax,
                    jnp=jnp,
                )

            (
                final_state,
                multi_game_done,
                possession_ended,
                completed_possession_live_steps,
            ) = jax.lax.cond(
                defensive_lane_violation,
                _restart_after_technical,
                _finalize_normal_possession,
                operand=None,
            )
            done = jnp.where(
                static.enable_multi_possession.astype(jnp.bool_),
                multi_game_done,
                possession_ended,
            )
            final_state = _replace_state(
                final_state,
                episode_ended=done.astype(final_state.episode_ended.dtype),
            )
            phi_r_shape = zero_float
            phi_prev = zero_float
            phi_next = zero_float
            phi_beta = zero_float
            potential_assist_event = (assist_valid & shot_active).astype(jnp.int8)
            event_assist_passer = jnp.where(potential_assist_event.astype(jnp.bool_), assist_passer, no_player)
            offense_switched = final_state.offense_team != state.offense_team
            clearance_event = (
                static.enable_multi_possession.astype(jnp.bool_)
                & final_state.clearance_achieved.astype(jnp.bool_)
                & (
                    (
                        (~possession_ended.astype(jnp.bool_))
                        & (~state.clearance_achieved.astype(jnp.bool_))
                    )
                    | (
                        possession_ended.astype(jnp.bool_)
                        & (~done.astype(jnp.bool_))
                        & offense_switched
                        & (final_state.game_phase == GAME_PHASE_LIVE)
                    )
                )
            )
            return StepBatchOutput(
                shot_suppression_before_resistance=jnp.where(shot_active, shot_profile["suppression_before_resistance"][0, safe_holder], zero_float),
                shot_suppression_after_resistance=jnp.where(shot_active, shot_profile["suppression_after_resistance"][0, safe_holder], zero_float),
                shot_blocked=(shot_active & blocked).astype(jnp.int8),
                shot_blocker=jnp.where(shot_active & blocked, blocker, no_player),
                shot_is_finish=(shot_active & shot_profile["is_finish"][0, safe_holder]).astype(jnp.int8),
                shot_contested=(shot_active & shot_profile["contested"][0, safe_holder]).astype(jnp.int8),
                shot_perimeter_contest_candidates=jnp.where(shot_active, shot_profile["perimeter_contest_candidates"][0, safe_holder], jnp.int32(0)),
                shot_rim_contest_candidates=jnp.where(shot_active, shot_profile["rim_contest_candidates"][0, safe_holder], jnp.int32(0)),
                shot_open_probability=jnp.where(shot_active, shot_profile["base_probability"][0, safe_holder], zero_float),
                shot_conditional_probability=jnp.where(shot_active, shot_profile["conditional_probability"][0, safe_holder], zero_float),
                shot_block_probability=jnp.where(shot_active, shot_profile["block_probability"][0, safe_holder], zero_float),
                state=final_state,
                rewards=rewards,
                done=done,
                pass_attempt=pass_attempt,
                pass_passer=jnp.where(is_pass, safe_holder.astype(jnp.int32), no_player),
                pass_receiver=jnp.where(is_pass, pass_receiver.astype(jnp.int32), no_player),
                completed_pass=pass_success.astype(jnp.int8),
                assist=assist_event,
                turnover=turnover_event,
                terminal_episode_steps=jnp.where(
                    done,
                    final_state.step_count.astype(jnp.int32),
                    jnp.asarray(0, dtype=jnp.int32),
                ),
                shot_attempt=shot_active.astype(jnp.int8),
                shot_success=shot_success.astype(jnp.int8),
                shot_shooter=jnp.where(shot_active, shot_shooter.astype(jnp.int32), no_player),
                shot_value=jnp.where(shot_active, shot_value, zero_float),
                shot_expected_points=jnp.where(shot_active, shot_expected_points, zero_float),
                shot_distance=jnp.where(shot_active, shot_distance, zero_float),
                shot_type=shot_type,
                shot_q=jnp.where(shot_active, shot_position[0], zero_steps),
                shot_r=jnp.where(shot_active, shot_position[1], zero_steps),
                potential_assist=potential_assist_event,
                assist_passer=event_assist_passer,
                turnover_player=turnover_player,
                turnover_reason=turnover_reason,
                steal_player=jnp.where(
                    turnover_event.astype(jnp.bool_)
                    & (turnover_reason == jnp.asarray(TURNOVER_REASON_INTERCEPTED, dtype=jnp.int32)),
                    action_steal_player.astype(jnp.int32),
                    no_player,
                ),
                offensive_three_seconds=offensive_three_seconds_turnover.astype(jnp.int8),
                defensive_lane_violation=defensive_lane_violation.astype(jnp.int8),
                defensive_lane_violation_player=defensive_lane_violation_player,
                rebound_attempt=rebound_active.astype(jnp.int8),
                offensive_rebound=offensive_rebound.astype(jnp.int8),
                defensive_rebound=defensive_rebound.astype(jnp.int8),
                rebound_counterfactual_advantages=rebound_counterfactual_advantages,
                rebound_counterfactual_mask=rebound_counterfactual_mask,
                rebound_target_cell=jnp.where(rebound_active, sampled_rebound_target.astype(jnp.int32), no_player),
                rebound_winner=jnp.where(rebound_active, sampled_rebound_winner.astype(jnp.int32), no_player),
                rebound_global_contest=rebound_global_contest.astype(jnp.int8),
                shot_clock_reset_14=shot_clock_reset_14.astype(jnp.int8),
                rebound_reward_advance=rebound_reward_advance,
                rebound_reward_settlement=rebound_reward_settlement,
                phi_r_shape=phi_r_shape,
                phi_prev=phi_prev,
                phi_next=phi_next,
                phi_beta=phi_beta,
                game_reward=zero_rewards,
                winner_reward=zero_rewards,
                auxiliary_reward=zero_rewards,
                team_a_score_delta=zero_float,
                team_b_score_delta=zero_float,
                rebound_diagnostics=rebound_diagnostics,
                possession_ended=possession_ended.astype(jnp.int8),
                possession_end_reason=possession_end_reason,
                completed_possession_live_steps=completed_possession_live_steps,
                completed_possession_game_clock_seconds=jnp.where(
                    possession_ended.astype(jnp.bool_),
                    shot_clock_state.possession_game_clock_seconds.astype(jnp.int32),
                    zero_steps,
                ),
                clearance_event=clearance_event.astype(jnp.int8),
                clearance_elapsed_steps=jnp.where(
                    clearance_event,
                    jnp.maximum(
                        jnp.asarray(0, dtype=jnp.int32),
                        static.shot_clock_max.astype(jnp.int32)
                        - final_state.shot_clock.astype(jnp.int32),
                    ),
                    zero_steps,
                ),
                turnover_before_clearance=(
                    static.enable_multi_possession.astype(jnp.bool_)
                    & turnover_event.astype(jnp.bool_)
                    & (~state.clearance_achieved.astype(jnp.bool_))
                ).astype(jnp.int8),
                check_opportunity=zero_flag,
                check_setup_opportunity=zero_flag,
                check_setup_step=zero_flag,
                check_pickup=zero_flag,
                check_violation=zero_flag,
                check_space_offense_violation=zero_flag,
                check_space_defense_violation=zero_flag,
                check_space_double_violation=zero_flag,
                check_space_random_resolution=zero_flag,
                check_pickup_steps=zero_steps,
                truncated=zero_flag,
                truncation_reason=jnp.asarray(
                    TRUNCATION_REASON_NONE, dtype=jnp.int32
                ),
            )

        return jax.lax.cond(pressure_turnover, _pressure_done, _normal_step, operand=None)

    raw_output = jax.lax.cond(
        state.episode_ended.astype(jnp.bool_),
        _already_done,
        lambda _: jax.lax.cond(
            state.game_phase == GAME_PHASE_AWAITING_INBOUND,
            _awaiting_inbound,
            lambda __: jax.lax.cond(
                (state.game_phase == GAME_PHASE_CHECK_SETUP)
                | (state.game_phase == GAME_PHASE_AWAITING_CHECK),
                _check_phase,
                _run_active,
                operand=None,
            ),
            operand=None,
        ),
        operand=None,
    )
    raw_output = raw_output._replace(
        state=jax.lax.cond(
            state.episode_ended.astype(jnp.bool_),
            lambda _: raw_output.state,
            lambda _: _latch_offense_clearance_single(static, raw_output.state, jnp),
            operand=None,
        )
    )
    clock_output = (
        _apply_game_clock_single(static, state, raw_output, jax, jnp)
        if apply_game_clock
        else raw_output
    )
    return _finalize_step_rewards_single(static, state, clock_output, jnp)


def step_batch_minimal(static: KernelStatic, state: KernelState, actions, rng_keys, jax, jnp):
    # Direct environment/tests pass a concrete mode. Avoid tracing the much
    # larger timed-period transition graph for possession games. Existing
    # compiled rollout runners pass a tracer here and remain possession-only
    # until #64 selects the explicit clock entry point below per run.
    mode_is_traced = isinstance(static.episode_end_mode, jax.core.Tracer)
    apply_game_clock = (not mode_is_traced) and (
        int(np.asarray(static.episode_end_mode)) == EPISODE_END_GAME_CLOCK
    )
    return _step_batch_with_clock_mode(
        static,
        state,
        actions,
        rng_keys,
        jax,
        jnp,
        apply_game_clock=apply_game_clock,
    )


def step_batch_game_clock(
    static: KernelStatic,
    state: KernelState,
    actions,
    rng_keys,
    jax,
    jnp,
):
    """Step a timed game inside a compiled runner specialized for clock mode."""
    return _step_batch_with_clock_mode(
        static,
        state,
        actions,
        rng_keys,
        jax,
        jnp,
        apply_game_clock=True,
    )


def _step_batch_with_clock_mode(
    static: KernelStatic,
    state: KernelState,
    actions,
    rng_keys,
    jax,
    jnp,
    *,
    apply_game_clock: bool,
):
    per_state = lambda state_single, action_single, key_single: _step_single_minimal(
        static,
        state_single,
        action_single,
        key_single,
        jax,
        jnp,
        apply_game_clock=apply_game_clock,
    )
    return jax.vmap(per_state)(state, actions, rng_keys)


def resolve_team_player_ids(static, jax, jnp):
    is_training_offense = static.training_role_flag > 0.0
    training_ids = jax.lax.cond(
        is_training_offense,
        lambda _: static.offense_ids,
        lambda _: static.defense_ids,
        operand=None,
    )
    opponent_ids = jax.lax.cond(
        is_training_offense,
        lambda _: static.defense_ids,
        lambda _: static.offense_ids,
        operand=None,
    )
    return training_ids.astype(jnp.int32), opponent_ids.astype(jnp.int32)


def masked_categorical_actions_jax(logits, action_mask, sample_key, jax, jnp):
    legal = action_mask > 0
    has_legal = jnp.any(legal, axis=-1, keepdims=True)
    noop_mask = jnp.zeros_like(legal)
    noop_mask = noop_mask.at[..., 0].set(True)
    effective_legal = jnp.where(has_legal, legal, noop_mask)
    masked_logits = jnp.where(effective_legal, logits, jnp.full_like(logits, -1.0e9))
    sampled = jax.random.categorical(sample_key, masked_logits, axis=-1).astype(jnp.int32)
    deterministic = jnp.argmax(masked_logits, axis=-1).astype(jnp.int32)
    return sampled, deterministic, masked_logits


def sample_uniform_legal_actions_jax(action_mask, sample_key, jax, jnp):
    zero_logits = jnp.zeros(action_mask.shape, dtype=jnp.float32)
    sampled, _, _ = masked_categorical_actions_jax(
        zero_logits,
        action_mask,
        sample_key,
        jax,
        jnp,
    )
    return sampled


def assemble_full_actions_jax(training_actions, opponent_actions, training_ids, opponent_ids, n_players: int, jnp):
    batch_size = training_actions.shape[0]
    full_actions = jnp.zeros((batch_size, int(n_players)), dtype=jnp.int32)
    full_actions = full_actions.at[:, training_ids].set(training_actions)
    full_actions = full_actions.at[:, opponent_ids].set(opponent_actions)
    return full_actions


def replace_done_states(next_state: KernelState, reset_state: KernelState, done, jnp):
    done_bool = done.astype(jnp.bool_)
    replaced = []
    for current_value, reset_value in zip(next_state, reset_state):
        if getattr(current_value, "ndim", 0) <= 1:
            replaced.append(jnp.where(done_bool, reset_value, current_value))
        else:
            expand_shape = (done_bool.shape[0],) + (1,) * (current_value.ndim - 1)
            done_expand = done_bool.reshape(expand_shape)
            replaced.append(jnp.where(done_expand, reset_value, current_value))
    return KernelState(*replaced)


def set_offense_intent_state_batch(
    static: KernelStatic,
    state: KernelState,
    intent_index,
    intent_active,
    jnp,
) -> KernelState:
    """Batch equivalent of the Python env's set_offense_intent_state helper."""
    enabled = static.enable_intent_learning.astype(jnp.bool_)
    active = enabled & jnp.asarray(intent_active).astype(jnp.bool_)
    safe_index = jnp.clip(
        jnp.asarray(intent_index, dtype=jnp.int32),
        0,
        static.num_intents.astype(jnp.int32) - 1,
    )
    return _replace_state(
        state,
        intent_index=jnp.where(active, safe_index, jnp.asarray(0, dtype=jnp.int32)),
        intent_active=active.astype(jnp.int8),
        intent_age=jnp.zeros_like(state.intent_age, dtype=jnp.int32),
        intent_commitment_remaining=jnp.where(
            active,
            static.intent_commitment_steps.astype(jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        ),
    )


def _sample_index_from_mask(mask, key, jax, jnp):
    mask_bool = mask.astype(jnp.bool_)
    logits = jnp.where(mask_bool, jnp.zeros(mask_bool.shape, dtype=jnp.float32), -jnp.inf)
    return jax.random.categorical(key, logits, axis=-1).astype(jnp.int32)


def _sample_unique_indices_from_mask(mask, count: int, key, jax, jnp):
    gumbels = jax.random.gumbel(key, shape=mask.shape, dtype=jnp.float32)
    masked_scores = jnp.where(mask.astype(jnp.bool_), gumbels, -jnp.inf)
    _, indices = jax.lax.top_k(masked_scores, int(count))
    return indices.astype(jnp.int32)


def _defender_spawn_candidate_mask(static: KernelStatic, offense_cell_idx, taken_mask, jnp):
    offense_dist = static.basket_distance_by_cell[offense_cell_idx].astype(jnp.float32)
    dist_to_offense = static.cell_distance_matrix[:, offense_cell_idx].astype(jnp.float32)
    non_basket_available = static.non_basket_cell_mask.astype(jnp.bool_) & (~taken_mask)
    within_max = jnp.where(
        static.max_spawn_distance_enabled.astype(jnp.bool_),
        static.basket_distance_by_cell.astype(jnp.float32) <= static.max_spawn_distance,
        jnp.ones_like(static.basket_distance_by_cell, dtype=jnp.bool_),
    )
    strict_mask = (
        non_basket_available
        & within_max
        & (static.basket_distance_by_cell.astype(jnp.float32) < offense_dist)
        & (static.basket_distance_by_cell.astype(jnp.float32) >= static.defense_min_spawn_distance)
        & (jnp.abs(dist_to_offense - static.defender_spawn_distance) <= 1.0)
    )
    closer_mask = (
        non_basket_available
        & within_max
        & (static.basket_distance_by_cell.astype(jnp.float32) < offense_dist)
        & (static.basket_distance_by_cell.astype(jnp.float32) >= static.defense_min_spawn_distance)
    )
    ranged_mask = (
        non_basket_available
        & within_max
        & (static.basket_distance_by_cell.astype(jnp.float32) >= static.defense_min_spawn_distance)
    )
    fallback_mask = non_basket_available
    return jnp.where(
        jnp.sum(strict_mask.astype(jnp.int32)) >= 2,
        strict_mask,
        jnp.where(
            jnp.any(closer_mask),
            closer_mask,
            jnp.where(jnp.any(ranged_mask), ranged_mask, fallback_mask),
        ),
    )


def _sample_clamped_probabilities(mean, std, shape, key, jax, jnp):
    std_scalar = jnp.asarray(std, dtype=jnp.float32)
    mean_scalar = jnp.asarray(mean, dtype=jnp.float32)
    sampled = mean_scalar + (std_scalar * jax.random.normal(key, shape=shape, dtype=jnp.float32))
    deterministic = jnp.full(shape, mean_scalar, dtype=jnp.float32)
    return jnp.clip(
        jnp.where(std_scalar > 0.0, sampled, deterministic),
        0.01,
        0.99,
    )


def _sample_reset_positions_single(static: KernelStatic, key, jax, jnp):
    """Sample the legacy single-possession opening formation.

    The configured offense spawn and defender-matching rules are intentionally
    retained here. Continuous multi-possession games use the separate neutral
    opening sampler below.
    """
    offense_count = int(static.offense_ids.shape[0])
    cell_count = int(static.cell_coords.shape[0])
    offense_key, match_key, defense_key = jax.random.split(key, 3)
    offense_cell_indices = _sample_unique_indices_from_mask(
        static.offense_spawn_candidate_mask,
        offense_count,
        offense_key,
        jax,
        jnp,
    )

    taken_mask = jnp.zeros((cell_count,), dtype=jnp.bool_)
    taken_mask = taken_mask.at[offense_cell_indices].set(True)
    offense_match_order = jax.random.permutation(match_key, jnp.arange(offense_count, dtype=jnp.int32))
    defense_choice_keys = jax.random.split(defense_key, offense_count)
    defense_cell_indices = jnp.full((offense_count,), -1, dtype=jnp.int32)

    for idx in range(offense_count):
        offense_slot = offense_match_order[idx]
        offense_cell_idx = offense_cell_indices[offense_slot]
        dist_to_offense = static.cell_distance_matrix[:, offense_cell_idx].astype(jnp.float32)
        candidate_mask = _defender_spawn_candidate_mask(
            static,
            offense_cell_idx,
            taken_mask,
            jnp,
        )
        masked_distance = jnp.where(candidate_mask, dist_to_offense, jnp.full((cell_count,), jnp.inf, dtype=jnp.float32))
        min_distance = jnp.min(masked_distance)
        closest_mask = candidate_mask & (dist_to_offense == min_distance)
        chosen_cell_idx = _sample_index_from_mask(closest_mask, defense_choice_keys[idx], jax, jnp)
        defense_cell_indices = defense_cell_indices.at[idx].set(chosen_cell_idx)
        taken_mask = taken_mask.at[chosen_cell_idx].set(True)

    positions = jnp.zeros((int(static.role_encoding.shape[0]), 2), dtype=jnp.int32)
    positions = positions.at[static.offense_ids].set(static.cell_coords[offense_cell_indices])
    positions = positions.at[static.defense_ids].set(static.cell_coords[defense_cell_indices])
    return positions


def _sample_neutral_opening_positions_single(static: KernelStatic, key, jax, jnp):
    """Sample a non-overlapping layout before either team has possession.

    A continuous half-court game begins with a simulated jump ball.  There is
    no offense or defense while those opening locations are drawn, so this
    deliberately ignores the legacy offensive-distance and defender-matching
    spawn rules. The basket cell remains excluded just as it is in normal
    reset placement. A tiny custom court falls back to all playable cells.
    """
    n_players = int(static.role_encoding.shape[0])
    cell_count = int(static.cell_coords.shape[0])
    non_basket_mask = static.non_basket_cell_mask.astype(jnp.bool_)
    legal_mask = jnp.where(
        jnp.sum(non_basket_mask.astype(jnp.int32)) >= n_players,
        non_basket_mask,
        jnp.ones((cell_count,), dtype=jnp.bool_),
    )
    cell_indices = _sample_unique_indices_from_mask(
        legal_mask,
        n_players,
        key,
        jax,
        jnp,
    )
    return static.cell_coords[cell_indices]


def _sample_start_template_positions_single(static: KernelStatic, template_index, key, jax, jnp):
    """Resolve one sampled template variant on-device.

    Template rows are stored as offense entries followed by defense entries.
    Each reset re-samples team slot assignment and each entry's jittered cell.
    """
    n_players = int(static.role_encoding.shape[0])
    offense_count = int(static.offense_ids.shape[0])
    cell_count = int(static.cell_coords.shape[0])
    entry_count = int(static.start_template_entry_anchors.shape[1])
    offense_perm_key, defense_perm_key, placement_key = jax.random.split(key, 3)

    offense_assignment = jax.random.permutation(offense_perm_key, static.offense_ids)
    defense_assignment = jax.random.permutation(defense_perm_key, static.defense_ids)
    entry_player_ids = jnp.concatenate(
        [
            offense_assignment,
            defense_assignment,
        ],
        axis=0,
    ).astype(jnp.int32)
    anchors = static.start_template_entry_anchors[template_index]
    radii = static.start_template_entry_jitter_radii[template_index].astype(jnp.int32)
    has_ball = static.start_template_entry_has_ball[template_index].astype(jnp.bool_)
    order = jnp.argsort((radii * (n_players + 1)) + entry_player_ids)
    placement_keys = jax.random.split(placement_key, entry_count)

    positions = jnp.zeros((n_players, 2), dtype=jnp.int32)
    taken_mask = jnp.zeros((cell_count,), dtype=jnp.bool_)
    base_cell_available = jnp.where(
        static.allow_dunks.astype(jnp.bool_),
        jnp.ones((cell_count,), dtype=jnp.bool_),
        static.non_basket_cell_mask.astype(jnp.bool_),
    )

    for slot in range(entry_count):
        entry_idx = order[slot]
        anchor = anchors[entry_idx]
        radius = radii[entry_idx]
        player_id = entry_player_ids[entry_idx]
        available_mask = base_cell_available & (~taken_mask)
        distances = _hex_distance(static.cell_coords, anchor, jnp).astype(jnp.int32)
        in_radius_mask = available_mask & (distances <= radius)
        masked_distance = jnp.where(
            available_mask,
            distances,
            jnp.full((cell_count,), 1_000_000, dtype=jnp.int32),
        )
        nearest_distance = jnp.min(masked_distance)
        nearest_mask = available_mask & (distances == nearest_distance)
        candidate_mask = jnp.where(jnp.any(in_radius_mask), in_radius_mask, nearest_mask)
        chosen_cell_idx = _sample_index_from_mask(
            candidate_mask,
            placement_keys[slot],
            jax,
            jnp,
        )
        positions = positions.at[player_id].set(static.cell_coords[chosen_cell_idx])
        taken_mask = taken_mask.at[chosen_cell_idx].set(True)

    ball_entry_idx = jnp.argmax(has_ball.astype(jnp.int32)).astype(jnp.int32)
    ball_holder = jnp.where(
        jnp.any(has_ball),
        entry_player_ids[ball_entry_idx],
        jnp.asarray(-1, dtype=jnp.int32),
    )
    return positions, ball_holder


def _sample_role_intent_single(static: KernelStatic, enabled, null_prob, key, jax, jnp):
    draw_key, index_key = jax.random.split(key)
    enabled_bool = enabled.astype(jnp.bool_)
    active = enabled_bool & (jax.random.uniform(draw_key) >= null_prob)
    sampled_index = jax.random.randint(
        index_key,
        shape=(),
        minval=0,
        maxval=jnp.maximum(static.num_intents, jnp.asarray(1, dtype=jnp.int32)),
        dtype=jnp.int32,
    )
    return {
        "index": jnp.where(active, sampled_index, jnp.asarray(0, dtype=jnp.int32)),
        "active": active.astype(jnp.int8),
        "age": jnp.asarray(0, dtype=jnp.int32),
        "commitment_remaining": jnp.where(
            active,
            static.intent_commitment_steps.astype(jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        ),
    }


def _reset_single_minimal(static: KernelStatic, key, jax, jnp):
    n_players = int(static.role_encoding.shape[0])
    offense_count = int(static.offense_ids.shape[0])
    (
        shot_clock_key,
        layup_key,
        three_key,
        dunk_key,
        positions_key,
        template_key,
        holder_key,
        offense_intent_key,
        defense_intent_key,
        intent_visible_key,
        rebound_skill_key,
    ) = jax.random.split(key, 11)
    # Derive new episode-skill streams without changing any of the established
    # reset subkeys above. This preserves seed-for-seed legacy behavior when
    # all new effect weights are zero.
    pressure_skill_key = jax.random.fold_in(key, 101)
    steal_skill_key = jax.random.fold_in(key, 102)
    ball_handling_skill_key = jax.random.fold_in(key, 103)
    passing_skill_key = jax.random.fold_in(key, 104)
    shot_contest_skill_key = jax.random.fold_in(key, 105)
    episode_overtime_seed = jax.random.fold_in(key, 106)

    # Folded keys add Team B skill draws for multi-possession games without
    # perturbing legacy reset sampling or its reproducibility.
    defense_layup_key = jax.random.fold_in(layup_key, TEAM_B)
    defense_three_key = jax.random.fold_in(three_key, TEAM_B)
    defense_dunk_key = jax.random.fold_in(dunk_key, TEAM_B)
    starting_team_key = jax.random.fold_in(shot_clock_key, TEAM_B)

    sampled_shot_clock = jax.random.randint(
        shot_clock_key,
        shape=(),
        minval=static.shot_clock_min,
        maxval=static.shot_clock_max + 1,
        dtype=jnp.int32,
    )
    # A continuous game begins with a fresh full possession, matching every
    # later possession boundary. Keep the legacy random opening clock in
    # single-possession mode (and still consume its key for reproducibility).
    shot_clock = jnp.where(
        static.enable_multi_possession.astype(jnp.bool_),
        static.shot_clock_max.astype(jnp.int32),
        sampled_shot_clock,
    )
    layup_samples = _sample_clamped_probabilities(
        static.base_layup_pct,
        static.layup_std,
        (offense_count,),
        layup_key,
        jax,
        jnp,
    )
    three_samples = _sample_clamped_probabilities(
        static.base_three_pt_pct,
        static.three_pt_std,
        (offense_count,),
        three_key,
        jax,
        jnp,
    )
    dunk_samples = _sample_clamped_probabilities(
        static.base_dunk_pct,
        static.dunk_std,
        (offense_count,),
        dunk_key,
        jax,
        jnp,
    )
    defense_layup_samples = _sample_clamped_probabilities(
        static.base_layup_pct,
        static.layup_std,
        (offense_count,),
        defense_layup_key,
        jax,
        jnp,
    )
    defense_three_samples = _sample_clamped_probabilities(
        static.base_three_pt_pct,
        static.three_pt_std,
        (offense_count,),
        defense_three_key,
        jax,
        jnp,
    )
    defense_dunk_samples = _sample_clamped_probabilities(
        static.base_dunk_pct,
        static.dunk_std,
        (offense_count,),
        defense_dunk_key,
        jax,
        jnp,
    )
    layup_pct = jnp.full((n_players,), static.base_layup_pct, dtype=jnp.float32)
    layup_pct = layup_pct.at[static.offense_ids].set(layup_samples)
    layup_pct = layup_pct.at[static.defense_ids].set(
        jnp.where(static.enable_multi_possession.astype(jnp.bool_), defense_layup_samples, static.base_layup_pct)
    )
    three_pt_pct = jnp.full((n_players,), static.base_three_pt_pct, dtype=jnp.float32)
    three_pt_pct = three_pt_pct.at[static.offense_ids].set(three_samples)
    three_pt_pct = three_pt_pct.at[static.defense_ids].set(
        jnp.where(static.enable_multi_possession.astype(jnp.bool_), defense_three_samples, static.base_three_pt_pct)
    )
    dunk_pct = jnp.full((n_players,), static.base_dunk_pct, dtype=jnp.float32)
    dunk_pct = dunk_pct.at[static.offense_ids].set(dunk_samples)
    dunk_pct = dunk_pct.at[static.defense_ids].set(
        jnp.where(static.enable_multi_possession.astype(jnp.bool_), defense_dunk_samples, static.base_dunk_pct)
    )
    rebound_skill_noise_key, rebound_skill_offense_key, rebound_skill_defense_key = jax.random.split(
        rebound_skill_key,
        3,
    )
    gaussian_rebound_skill = (
        jax.random.normal(rebound_skill_noise_key, shape=(n_players,), dtype=jnp.float32)
        * static.rebound_skill_std
    )
    gaussian_rebound_skill = jnp.where(
        static.rebound_skill_std > 0.0,
        gaussian_rebound_skill,
        jnp.zeros((n_players,), dtype=jnp.float32),
    )
    gaussian_rebound_skill_specialist = jnp.zeros((n_players,), dtype=jnp.float32)

    defense_count = int(static.defense_ids.shape[0])
    offense_high_slot = jax.random.randint(
        rebound_skill_offense_key,
        shape=(),
        minval=0,
        maxval=max(1, offense_count),
        dtype=jnp.int32,
    )
    defense_high_slot = jax.random.randint(
        rebound_skill_defense_key,
        shape=(),
        minval=0,
        maxval=max(1, defense_count),
        dtype=jnp.int32,
    )
    high_player_ids = jnp.stack(
        [
            static.offense_ids[jnp.minimum(offense_high_slot, offense_count - 1)],
            static.defense_ids[jnp.minimum(defense_high_slot, defense_count - 1)],
        ],
        axis=0,
    )
    player_ids = jnp.arange(n_players, dtype=jnp.int32)
    one_high_specialist_mask = jnp.any(player_ids[:, None] == high_player_ids[None, :], axis=1)
    active_player_mask = static.role_encoding != 0.0
    one_high_rebound_skill = jnp.where(
        active_player_mask,
        jnp.full((n_players,), static.rebound_skill_low, dtype=jnp.float32),
        jnp.zeros((n_players,), dtype=jnp.float32),
    )
    one_high_rebound_skill = jnp.where(
        one_high_specialist_mask,
        jnp.full((n_players,), static.rebound_skill_high, dtype=jnp.float32),
        one_high_rebound_skill,
    )
    one_high_rebound_skill_specialist = one_high_specialist_mask.astype(jnp.float32)
    use_one_high_rebound_skill = (
        static.rebound_skill_sampling_mode == REBOUND_SKILL_SAMPLING_ONE_HIGH_PER_TEAM
    )
    rebound_skill = jnp.where(
        use_one_high_rebound_skill,
        one_high_rebound_skill,
        gaussian_rebound_skill,
    )
    rebound_skill_specialist = jnp.where(
        use_one_high_rebound_skill,
        one_high_rebound_skill_specialist,
        gaussian_rebound_skill_specialist,
    )
    pressure_skill = static.pressure_skill_mean + (
        jax.random.normal(pressure_skill_key, shape=(n_players,), dtype=jnp.float32)
        * static.pressure_skill_std
    )
    steal_skill = static.steal_skill_mean + (
        jax.random.normal(steal_skill_key, shape=(n_players,), dtype=jnp.float32)
        * static.steal_skill_std
    )
    ball_handling_skill = static.ball_handling_skill_mean + (
        jax.random.normal(ball_handling_skill_key, shape=(n_players,), dtype=jnp.float32)
        * static.ball_handling_skill_std
    )
    passing_skill = static.passing_skill_mean + (
        jax.random.normal(passing_skill_key, shape=(n_players,), dtype=jnp.float32)
        * static.passing_skill_std
    )
    shot_contest_skill = static.shot_contest_skill_mean + (
        jax.random.normal(
            shot_contest_skill_key,
            shape=(n_players,),
            dtype=jnp.float32,
        )
        * static.shot_contest_skill_std
    )

    # Continuous games sample neutral positions first, then use the 50/50
    # draw to decide which stable team won the simulated jump ball. The legacy
    # offense/defense reset formation remains unchanged.
    positions = jax.lax.cond(
        static.enable_multi_possession.astype(jnp.bool_),
        lambda _: _sample_neutral_opening_positions_single(static, positions_key, jax, jnp),
        lambda _: _sample_reset_positions_single(
            static,
            positions_key,
            jax,
            jnp,
        ),
        operand=None,
    )
    sampled_starting_team = jnp.where(
        jax.random.bernoulli(starting_team_key),
        jnp.asarray(TEAM_B, dtype=jnp.int8),
        jnp.asarray(TEAM_A, dtype=jnp.int8),
    )
    offense_team = jnp.where(
        static.enable_multi_possession.astype(jnp.bool_),
        sampled_starting_team,
        jnp.asarray(TEAM_A, dtype=jnp.int8),
    )
    holder_offset = jax.random.randint(holder_key, shape=(), minval=0, maxval=offense_count, dtype=jnp.int32)
    starting_ids = jnp.where(
        offense_team == TEAM_A,
        static.offense_ids,
        static.defense_ids,
    )
    ball_holder = starting_ids[holder_offset]
    template_draw_key, template_index_key, template_resolve_key = jax.random.split(template_key, 3)
    template_weights = jnp.maximum(static.start_template_weights.astype(jnp.float32), 0.0)
    template_weight_sum = jnp.sum(template_weights)
    template_count = static.start_template_weights.shape[0]
    safe_template_weights = jnp.where(
        template_weight_sum > 0.0,
        template_weights / template_weight_sum,
        jnp.ones_like(template_weights, dtype=jnp.float32) / float(template_count),
    )
    template_cdf = jnp.cumsum(safe_template_weights)
    template_draw = jax.random.uniform(template_index_key)
    template_index = jnp.argmax((template_draw <= template_cdf).astype(jnp.int32)).astype(jnp.int32)
    use_template = (
        static.start_template_enabled.astype(jnp.bool_)
        & (~static.enable_multi_possession.astype(jnp.bool_))
        & (jax.random.uniform(template_draw_key) < static.start_template_prob)
    )
    template_positions, template_ball_holder = _sample_start_template_positions_single(
        static,
        template_index,
        template_resolve_key,
        jax,
        jnp,
    )
    template_shot_clock = static.start_template_shot_clocks[template_index]
    positions = jnp.where(use_template, template_positions, positions)
    ball_holder = jnp.where(
        use_template & (template_ball_holder >= 0),
        template_ball_holder,
        ball_holder,
    )
    shot_clock = jnp.where(
        use_template & (template_shot_clock >= 0),
        template_shot_clock,
        shot_clock,
    )
    offense_intent = _sample_role_intent_single(
        static,
        static.enable_intent_learning,
        static.intent_null_prob,
        offense_intent_key,
        jax,
        jnp,
    )
    defense_intent = _sample_role_intent_single(
        static,
        static.enable_defense_intent_learning,
        static.defense_intent_null_prob,
        defense_intent_key,
        jax,
        jnp,
    )
    intent_visible_to_defense = (
        static.enable_intent_learning.astype(jnp.bool_)
        & (jax.random.uniform(intent_visible_key) < static.intent_visible_to_defense_prob)
    )
    rim_protection_skill = rim_skill_from_block_sample(
        static.rim_protection_block_distribution_max * jax.random.beta(
            jax.random.fold_in(key, 107), static.rim_protection_beta_alpha,
            static.rim_protection_beta_beta, shape=(n_players,), dtype=jnp.float32,
        ), static.rim_protection_skill_block_reference, jnp,
    )
    contested_shooting_skill = static.contested_shooting_skill_mean + static.contested_shooting_skill_std * jax.random.normal(
        jax.random.fold_in(key, 108), shape=(n_players,), dtype=jnp.float32,
    )
    initial_state = KernelState(
        roster_selection_probability=jnp.asarray(0., dtype=jnp.float32),
        roster_assignment_update=jnp.asarray(0, dtype=jnp.int32),
        roster_rng=jnp.zeros((2,), dtype=jnp.uint32),
        roster_ids=jnp.full((2,), -1, dtype=jnp.int32),
        roster_counts=jnp.zeros((3,), dtype=jnp.int32),
        roster_seen=jnp.zeros((0 if static.league_pool is None else static.league_pool.skills.shape[0],), dtype=jnp.bool_),
        contested_shooting_skill=contested_shooting_skill,
        rim_protection_skill=rim_protection_skill,
        positions=positions,
        ball_holder=ball_holder,
        shot_clock=shot_clock,
        step_count=jnp.asarray(0, dtype=jnp.int32),
        episode_ended=jnp.asarray(0, dtype=jnp.int8),
        pressure_exposure=jnp.asarray(0.0, dtype=jnp.float32),
        offense_lane_steps=jnp.zeros((n_players,), dtype=jnp.float32),
        defense_lane_steps=jnp.zeros((n_players,), dtype=jnp.float32),
        cached_phi=jnp.asarray(0.0, dtype=jnp.float32),
        offense_score=jnp.asarray(0.0, dtype=jnp.float32),
        defense_score=jnp.asarray(0.0, dtype=jnp.float32),
        assist_active=jnp.asarray(0, dtype=jnp.int8),
        assist_passer=jnp.asarray(-1, dtype=jnp.int32),
        assist_recipient=jnp.asarray(-1, dtype=jnp.int32),
        assist_expires_at=jnp.asarray(-1, dtype=jnp.int32),
        intent_index=offense_intent["index"],
        intent_active=offense_intent["active"],
        intent_age=offense_intent["age"],
        intent_commitment_remaining=offense_intent["commitment_remaining"],
        intent_visible_to_defense=intent_visible_to_defense.astype(jnp.int8),
        defense_intent_index=defense_intent["index"],
        defense_intent_active=defense_intent["active"],
        defense_intent_age=defense_intent["age"],
        defense_intent_commitment_remaining=defense_intent["commitment_remaining"],
        layup_pct=layup_pct,
        three_pt_pct=three_pt_pct,
        dunk_pct=dunk_pct,
        rebound_skill=rebound_skill,
        rebound_skill_specialist=rebound_skill_specialist,
        pressure_skill=pressure_skill,
        steal_skill=steal_skill,
        ball_handling_skill=ball_handling_skill,
        passing_skill=passing_skill,
        shot_contest_skill=shot_contest_skill,
        rebound_reward_advance_paid=jnp.asarray(0.0, dtype=jnp.float32),
        offense_team=offense_team,
        starting_offense_team=offense_team,
        team_a_completed_possessions=jnp.asarray(0, dtype=jnp.int32),
        team_b_completed_possessions=jnp.asarray(0, dtype=jnp.int32),
        completed_possessions=jnp.asarray(0, dtype=jnp.int32),
        episode_possession_limit=static.multi_possession_limit.astype(jnp.int32),
        episode_overtime_round_cap=jnp.where(
            static.multi_possession_overtime_round_cap > 0,
            static.multi_possession_overtime_round_cap,
            static.multi_possession_limit,
        ).astype(jnp.int32),
        overtime_round=jnp.asarray(0, dtype=jnp.int32),
        overtime_possessions_completed=jnp.asarray(0, dtype=jnp.int32),
        overtime_starting_team=jnp.asarray(-1, dtype=jnp.int8),
        episode_end_mode=static.episode_end_mode.astype(jnp.int8),
        game_clock_remaining=jnp.where(
            static.episode_end_mode
            == jnp.asarray(EPISODE_END_GAME_CLOCK, dtype=jnp.int8),
            static.game_clock_seconds.astype(jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        ),
        elapsed_game_clock_seconds=jnp.asarray(0, dtype=jnp.int32),
        period_elapsed_game_clock_seconds=jnp.asarray(0, dtype=jnp.int32),
        possession_game_clock_seconds=jnp.asarray(0, dtype=jnp.int32),
        episode_overtime_seed=episode_overtime_seed.astype(jnp.uint32),
        overtime_pair_inversion=jnp.asarray(0, dtype=jnp.int8),
        episode_truncated=jnp.asarray(0, dtype=jnp.int8),
        truncation_reason=jnp.asarray(TRUNCATION_REASON_NONE, dtype=jnp.int32),
        live_possession_steps=jnp.asarray(0, dtype=jnp.int32),
        game_phase=jnp.asarray(GAME_PHASE_LIVE, dtype=jnp.int8),
        team_a_score=jnp.asarray(0.0, dtype=jnp.float32),
        team_b_score=jnp.asarray(0.0, dtype=jnp.float32),
        inbound_team=jnp.asarray(-1, dtype=jnp.int8),
        inbound_player=jnp.asarray(-1, dtype=jnp.int32),
        inbound_reason=jnp.asarray(POSSESSION_END_NONE, dtype=jnp.int32),
        inbound_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
        check_team=jnp.asarray(-1, dtype=jnp.int8),
        check_ball_position=static.check_position.astype(jnp.int32),
        check_double_violation_count=jnp.asarray(0, dtype=jnp.int32),
        check_setup_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
        check_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
        check_steps_elapsed=jnp.asarray(0, dtype=jnp.int32),
        # This is finalized below from the jump-ball winner's actual cell.
        # Keep the provisional value valid for the legacy mode as well.
        clearance_achieved=jnp.asarray(1, dtype=jnp.int8),
        offense_clearance=jnp.zeros((positions.shape[0],), dtype=jnp.int8),
    )
    # Opening possession follows the same clearance invariant as a live
    # change of possession: the jump-ball winner must clear if they control
    # the ball inside the arc, while a winner already beyond the arc is
    # genuinely clear. Legacy single-possession resets do not use clearance.
    opening_holder_cleared = _holder_controls_three_point_single(
        static,
        initial_state,
        offense_team,
        jnp,
    )
    return _replace_state(
        initial_state,
        offense_clearance=_offense_clearance_at_positions_single(
            static, initial_state, jnp
        ),
        clearance_achieved=jnp.where(
            static.enable_multi_possession.astype(jnp.bool_),
            opening_holder_cleared.astype(jnp.int8),
            jnp.asarray(1, dtype=jnp.int8),
        ),
    )


def reset_batch_minimal(static: KernelStatic, rng_keys, jax, jnp, roster_state=None, opponent_modes=None):
    state = jax.vmap(lambda key: _reset_single_minimal(static, key, jax, jnp))(rng_keys)
    if static.league_pool is None:
        return state
    from basketworld_jax.roster_sampling import assign_rosters
    keys = (jax.vmap(lambda k: jax.random.fold_in(k, 8701))(rng_keys)
            if roster_state is None else roster_state.roster_rng)
    counts = state.roster_counts if roster_state is None else roster_state.roster_counts
    seen = state.roster_seen if roster_state is None else roster_state.roster_seen
    modes = jnp.zeros(rng_keys.shape[0], dtype=jnp.int32) if opponent_modes is None else opponent_modes
    return jax.vmap(lambda s, k, c, v, m: assign_rosters(static, s, k, c, v, jax, jnp, m))(state, keys, counts, seen, modes)


def sample_state_batch(args, xp) -> tuple[KernelStatic, KernelState]:
    import jax as _jax

    config = JaxEnvironmentConfig.from_args(args)
    static = build_kernel_static_from_config(config, xp=xp)
    state = reset_batch_minimal(
        static,
        _jax.random.split(
            _jax.random.PRNGKey(int(args.sample_reset_seed)),
            int(args.kernel_batch_size),
        ),
        _jax,
        xp,
    )
    return static, state
