from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence


@dataclass(frozen=True)
class TrainerConfig:
    kernel_batch_size: int
    rollout_horizon: int
    num_updates: int
    gamma: float
    gae_lambda: float
    ppo_clip_range: float
    value_coef: float
    entropy_coef: float
    learning_rate: float
    policy_update_epochs: int
    ppo_minibatches: int = 1
    single_episode_rollouts: bool = False
    ppo_completed_episodes_only: bool = False
    rebound_critic_policy_coef: float = 0.0
    rebound_critic_value_coef: float = 0.0
    rebound_counterfactual_positioning_coef: float = 0.0


class TrajectoryBatch(NamedTuple):
    active_mask: Any
    episode_start: Any
    flat_obs: Any
    policy_intent_index: Any
    policy_intent_gate: Any
    training_role: Any
    action_mask: Any
    actions: Any
    action_order: Any
    full_actions: Any
    opponent_assignment: Any
    opponent_deterministic_episode: Any
    selected_log_probs: Any
    values: Any
    rebound_values: Any
    rebound_aux_targets: Any
    rebound_aux_mask: Any
    rebound_positioning_mask: Any
    rebound_counterfactual_advantages: Any
    rebound_counterfactual_mask: Any
    rewards: Any
    dones: Any
    truncated: Any
    truncation_reason: Any
    truncation_bootstrap_values: Any
    game_rewards: Any
    winner_rewards: Any
    auxiliary_rewards: Any
    team_a_score_delta: Any
    team_b_score_delta: Any
    phi_r_shape: Any
    phi_prev: Any
    phi_next: Any
    phi_beta: Any
    spatial_live_steps: Any
    spatial_all_player_pair_distance: Any
    spatial_offense_teammate_pair_distance: Any
    spatial_defense_teammate_pair_distance: Any
    spatial_boundary_player_fraction: Any
    spatial_corner_player_fraction: Any
    spatial_ball_handler_samples: Any
    spatial_ball_handler_nearest_defender_distance: Any
    spatial_ball_handler_pressured: Any
    spatial_offense_nearest_defender_distance: Any
    spatial_unguarded_offense_fraction: Any
    spatial_team_centroid_distance: Any
    pass_attempts: Any
    completed_passes: Any
    assists: Any
    turnovers: Any
    pressure_opportunities: Any
    pressure_expected_turnovers: Any
    pass_interception_opportunities: Any
    pass_expected_interceptions: Any
    learner_turnovers: Any
    opponent_turnovers: Any
    turnover_pass_out_of_bounds: Any
    turnover_intercepted: Any
    turnover_defender_pressure: Any
    turnover_move_out_of_bounds: Any
    turnover_shot_clock: Any
    turnover_offensive_three_seconds: Any
    turnover_clearance_violation: Any
    clearance_events: Any
    clearance_elapsed_steps: Any
    turnovers_before_clearance: Any
    check_opportunities: Any
    check_setup_opportunities: Any
    check_setup_steps: Any
    check_pickups: Any
    check_violations: Any
    check_space_offense_violations: Any
    check_space_defense_violations: Any
    check_space_double_violations: Any
    check_space_random_resolutions: Any
    check_pickup_steps: Any
    possession_ended: Any
    completed_possession_live_steps: Any
    completed_possession_game_clock_seconds: Any
    elapsed_game_clock_seconds: Any
    game_clock_seconds_remaining: Any
    clock_period_index: Any
    regulation_clock_segment: Any
    regulation_completed: Any
    overtime_period_started: Any
    terminal_overtime_periods: Any
    terminal_game_clock_seconds_remaining: Any
    terminal_completed_possessions: Any
    shot_attempts: Any
    shot_makes: Any
    shot_dunks: Any
    shot_twos: Any
    shot_threes: Any
    learner_shot_attempts: Any
    learner_shot_makes: Any
    learner_shot_dunks: Any
    learner_shot_twos: Any
    learner_shot_threes: Any
    opponent_shot_attempts: Any
    opponent_shot_makes: Any
    opponent_shot_dunks: Any
    opponent_shot_twos: Any
    opponent_shot_threes: Any
    rebound_attempts: Any
    offensive_rebounds: Any
    defensive_rebounds: Any
    rebound_target_cells: Any
    rebound_winners: Any
    rebound_global_contests: Any
    shot_clock_reset_14: Any
    rebound_reward_advances: Any
    rebound_reward_settlements: Any
    intent_index: Any
    intent_active: Any
    intent_age: Any
    intent_commitment_remaining: Any
    intent_visible_to_defense: Any
    defense_intent_index: Any
    defense_intent_active: Any
    defense_intent_age: Any
    defense_intent_commitment_remaining: Any
    selector_used: Any
    selector_applied: Any
    selector_fallback_used: Any
    selector_boundary_episode_start: Any
    selector_boundary_possession_start: Any
    selector_boundary_commitment_timeout: Any
    selector_boundary_completed_pass: Any
    selector_boundary_offensive_rebound: Any
    selector_intent_index: Any
    selector_old_log_prob: Any
    selector_value: Any
    selector_entropy: Any
    selector_max_prob: Any
    offensive_three_seconds: Any
    defensive_lane_violations: Any
    terminal_episode_steps: Any
    offense_score_delta: Any
    defense_score_delta: Any
    terminal_learner_score: Any = None
    terminal_opponent_score: Any = None
    learner_started_with_possession: Any = None
    terminal_learner_win_score: Any = None
    roster_diagnostics: Any = None
    shot_defense_diagnostics: Any = None
    pressure_diagnostics: Any = None
    learner_check_opportunities: Any = None
    opponent_check_opportunities: Any = None
    learner_check_pickups: Any = None
    opponent_check_pickups: Any = None
    opponent_training: Any = None
    opponent_behavior_version: Any = None


class RolloutOutput(NamedTuple):
    trajectory: TrajectoryBatch
    final_state: Any
    bootstrap_values: Any
    final_selector_values: Any
    final_flat_obs: Any
    final_action_mask: Any
    final_opponent_assignment: Any = None
    final_opponent_deterministic_episode: Any = None
    rebound_diagnostic_totals: Any = None
    rebound_diagnostic_argmax_totals: Any = None
    rebound_diagnostic_sampled_totals: Any = None
    opponent_bootstrap_values: Any = None


class PPOBatch(NamedTuple):
    flat_obs: Any
    policy_intent_index: Any
    policy_intent_gate: Any
    action_mask: Any
    actions: Any
    action_order: Any
    old_selected_log_probs: Any
    old_values: Any
    advantages: Any
    task_advantages: Any
    intent_advantages: Any
    intent_active_mask: Any
    returns: Any
    rebound_values: Any
    rebound_advantages: Any
    rebound_aux_targets: Any
    rebound_aux_mask: Any
    rebound_positioning_mask: Any
    rebound_counterfactual_advantages: Any
    rebound_counterfactual_raw_advantages: Any
    rebound_counterfactual_mask: Any
    active_mask: Any
    loss_weights: Any
    loss_denominator: Any


class SelectorBatch(NamedTuple):
    flat_obs: Any
    chosen_intents: Any
    old_log_probs: Any
    old_values: Any
    advantages: Any
    returns: Any
    active_mask: Any


class EvalTrace(NamedTuple):
    positions: Any
    ball_holder: Any
    shot_clock: Any
    full_actions: Any
    rewards: Any
    dones: Any
    truncated: Any
    truncation_reason: Any
    game_rewards: Any
    winner_rewards: Any
    auxiliary_rewards: Any
    team_a_score_delta: Any
    team_b_score_delta: Any
    pass_attempts: Any
    completed_passes: Any
    assists: Any
    turnovers: Any
    clearance_events: Any
    clearance_elapsed_steps: Any
    turnovers_before_clearance: Any
    check_opportunities: Any
    check_setup_opportunities: Any
    check_setup_steps: Any
    check_pickups: Any
    check_violations: Any
    check_space_offense_violations: Any
    check_space_defense_violations: Any
    check_space_double_violations: Any
    check_space_random_resolutions: Any
    check_pickup_steps: Any
    possession_ended: Any
    completed_possession_live_steps: Any
    shot_attempts: Any
    shot_makes: Any
    shot_dunks: Any
    shot_twos: Any
    shot_threes: Any
    learner_shot_attempts: Any
    learner_shot_makes: Any
    learner_shot_dunks: Any
    learner_shot_twos: Any
    learner_shot_threes: Any
    opponent_shot_attempts: Any
    opponent_shot_makes: Any
    opponent_shot_dunks: Any
    opponent_shot_twos: Any
    opponent_shot_threes: Any
    rebound_attempts: Any
    offensive_rebounds: Any
    defensive_rebounds: Any
    rebound_target_cells: Any
    rebound_winners: Any
    rebound_global_contests: Any
    shot_clock_reset_14: Any
    rebound_reward_advances: Any
    rebound_reward_settlements: Any
    intent_index: Any
    intent_active: Any
    intent_age: Any
    intent_commitment_remaining: Any
    intent_visible_to_defense: Any
    defense_intent_index: Any
    defense_intent_active: Any
    defense_intent_age: Any
    defense_intent_commitment_remaining: Any
    offensive_three_seconds: Any
    defensive_lane_violations: Any
    terminal_episode_steps: Any
    offense_score: Any
    defense_score: Any
    shot_defense_diagnostics: Any = None
    pressure_diagnostics: Any = None
    learner_check_opportunities: Any = None
    opponent_check_opportunities: Any = None
    learner_check_pickups: Any = None
    opponent_check_pickups: Any = None
    opponent_training: Any = None
    opponent_behavior_version: Any = None


class DeployEvalTotals(NamedTuple):
    active_steps: Any
    completed_episode_steps: Any
    offense_reward: Any
    defense_reward: Any
    game_reward: Any
    winner_reward: Any
    auxiliary_reward: Any
    team_a_score_delta: Any
    team_b_score_delta: Any
    pass_attempts: Any
    completed_passes: Any
    assists: Any
    turnovers: Any
    turnover_pass_out_of_bounds: Any
    turnover_intercepted: Any
    turnover_defender_pressure: Any
    turnover_move_out_of_bounds: Any
    turnover_shot_clock: Any
    turnover_offensive_three_seconds: Any
    turnover_clearance_violation: Any
    clearance_events: Any
    clearance_elapsed_steps: Any
    turnovers_before_clearance: Any
    check_opportunities: Any
    check_setup_opportunities: Any
    check_setup_steps: Any
    check_pickups: Any
    check_violations: Any
    check_space_offense_violations: Any
    check_space_defense_violations: Any
    check_space_double_violations: Any
    check_space_random_resolutions: Any
    check_pickup_steps: Any
    completed_possessions: Any
    completed_possession_live_steps: Any
    spatial_live_steps: Any
    spatial_all_player_pair_distance: Any
    spatial_offense_teammate_pair_distance: Any
    spatial_defense_teammate_pair_distance: Any
    spatial_boundary_player_fraction: Any
    spatial_corner_player_fraction: Any
    spatial_ball_handler_samples: Any
    spatial_ball_handler_nearest_defender_distance: Any
    spatial_ball_handler_pressured: Any
    spatial_offense_nearest_defender_distance: Any
    spatial_unguarded_offense_fraction: Any
    spatial_team_centroid_distance: Any
    shot_attempts: Any
    shot_makes: Any
    shot_dunks: Any
    shot_twos: Any
    shot_threes: Any
    rebound_attempts: Any
    offensive_rebounds: Any
    defensive_rebounds: Any
    rebound_global_contests: Any
    shot_clock_reset_14: Any
    rebound_reward_advance_count: Any
    rebound_reward_advance_total: Any
    rebound_reward_settlement_total: Any
    offensive_three_seconds: Any
    defensive_lane_violations: Any
    selector_applied: Any
    selector_boundary_episode_start: Any
    selector_boundary_possession_start: Any
    selector_boundary_commitment_timeout: Any
    selector_boundary_completed_pass: Any
    selector_boundary_offensive_rebound: Any
    elapsed_game_clock_seconds: Any = 0.0
    completed_possession_game_clock_seconds: Any = 0.0
    team_a_completed_offensive_possessions: Any = 0.0
    team_b_completed_offensive_possessions: Any = 0.0
    regulation_completions: Any = 0.0
    overtime_period_starts: Any = 0.0
    terminal_overtime_periods: Any = 0.0
    terminal_game_clock_seconds_remaining: Any = 0.0
    terminal_completed_possessions: Any = 0.0
    regulation_segment_1_team_a_points: Any = 0.0
    regulation_segment_1_team_b_points: Any = 0.0
    regulation_segment_2_team_a_points: Any = 0.0
    regulation_segment_2_team_b_points: Any = 0.0
    regulation_segment_3_team_a_points: Any = 0.0
    regulation_segment_3_team_b_points: Any = 0.0
    regulation_segment_4_team_a_points: Any = 0.0
    regulation_segment_4_team_b_points: Any = 0.0
    overtime_team_a_points: Any = 0.0
    overtime_team_b_points: Any = 0.0
    shot_defense_diagnostics: Any = None
    pressure_diagnostics: Any = None
    learner_check_opportunities: Any = 0.0
    opponent_check_opportunities: Any = 0.0
    learner_check_pickups: Any = 0.0
    opponent_check_pickups: Any = 0.0


class DeployEvalOutput(NamedTuple):
    final_state: Any
    totals: DeployEvalTotals
    rebound_diagnostic_totals: Any
    block_metric_totals: Any = None


def compute_gae_and_returns(
    rewards,
    values,
    dones,
    bootstrap_values,
    *,
    gamma: float,
    gae_lambda: float,
    jax,
    jnp,
    truncation_bootstrap_values=None,
):
    gamma_t = jnp.asarray(gamma, dtype=jnp.float32)
    gae_lambda_t = jnp.asarray(gae_lambda, dtype=jnp.float32)
    next_values = jnp.concatenate([values[1:], bootstrap_values[None, :]], axis=0)
    not_done = 1.0 - dones.astype(jnp.float32)
    if truncation_bootstrap_values is None:
        truncation_bootstrap_values = jnp.zeros_like(values, dtype=jnp.float32)
    deltas = rewards + (
        gamma_t
        * (
            (next_values * not_done)
            + truncation_bootstrap_values.astype(jnp.float32)
        )
    ) - values

    def _scan_step(carry, scan_inputs):
        delta_t, not_done_t = scan_inputs
        advantage = delta_t + (gamma_t * gae_lambda_t * not_done_t * carry)
        return advantage, advantage

    _, advantages_rev = jax.lax.scan(
        _scan_step,
        jnp.zeros_like(bootstrap_values, dtype=jnp.float32),
        (deltas[::-1], not_done[::-1]),
    )
    advantages = advantages_rev[::-1]
    returns = advantages + values
    return advantages, returns


def compute_intent_segment_advantages(
    trajectory: TrajectoryBatch,
    intent_bonus,
    training_mask,
    *,
    gamma: float,
    jax,
    jnp,
):
    """Return intrinsic returns whose credit cannot cross intent segments.

    Task GAE intentionally spans an entire continuous game. Intent diversity is
    different: a bonus earned under one latent must not train actions taken for
    a later latent or while the learner is defending.  This scan therefore
    treats every selector, possession/role, gate, and game boundary as terminal
    for the intrinsic component only.
    """
    bonus = intent_bonus.astype(jnp.float32)
    active = (
        (trajectory.policy_intent_gate.astype(jnp.float32) > 0.5)
        & (trajectory.training_role.astype(jnp.float32) > 0.0)
        & (training_mask.astype(jnp.float32) > 0.5)
    )
    next_active = jnp.concatenate(
        [active[1:], jnp.zeros_like(active[:1])],
        axis=0,
    )
    labels = trajectory.policy_intent_index.astype(jnp.int32)
    next_labels = jnp.concatenate([labels[1:], labels[-1:]], axis=0)
    roles = trajectory.training_role.astype(jnp.float32)
    next_roles = jnp.concatenate([roles[1:], roles[-1:]], axis=0)
    next_selector_applied = jnp.concatenate(
        [
            trajectory.selector_applied[1:].astype(jnp.bool_),
            jnp.ones_like(trajectory.selector_applied[-1:], dtype=jnp.bool_),
        ],
        axis=0,
    )
    continuation = (
        active
        & next_active
        & (labels == next_labels)
        & (roles == next_roles)
        & (~next_selector_applied)
        & (~trajectory.possession_ended.astype(jnp.bool_))
        & (~trajectory.dones.astype(jnp.bool_))
    )
    gamma_t = jnp.asarray(float(gamma), dtype=jnp.float32)

    def _scan_step(carry, scan_inputs):
        bonus_t, continue_t, active_t = scan_inputs
        intrinsic_return = jnp.where(
            active_t,
            bonus_t + (gamma_t * continue_t.astype(jnp.float32) * carry),
            jnp.zeros_like(carry),
        )
        return intrinsic_return, intrinsic_return

    initial = jnp.zeros_like(bonus[0], dtype=jnp.float32)
    _, returns_rev = jax.lax.scan(
        _scan_step,
        initial,
        (bonus[::-1], continuation[::-1], active[::-1]),
    )
    return returns_rev[::-1], active.astype(jnp.float32), continuation.astype(jnp.float32)


def build_trajectory_training_masks(trajectory: TrajectoryBatch, trainer_config: TrainerConfig, jax, jnp):
    active_mask = trajectory.active_mask.astype(jnp.float32)
    if not bool(getattr(trainer_config, "ppo_completed_episodes_only", False)):
        return active_mask, active_mask, jnp.sum(active_mask).astype(jnp.float32)

    active_bool = active_mask > 0.5
    starts = trajectory.episode_start.astype(jnp.bool_) & active_bool
    dones = trajectory.dones.astype(jnp.bool_) & active_bool

    def _forward_started(carry, start_t):
        next_carry = carry | start_t
        return next_carry, next_carry

    _, has_started = jax.lax.scan(
        _forward_started,
        jnp.zeros_like(starts[0], dtype=jnp.bool_),
        starts,
    )

    def _reverse_complete(carry, scan_inputs):
        done_t, start_t = scan_inputs
        complete_t = carry | done_t
        prev_carry = jnp.where(start_t, jnp.zeros_like(complete_t), complete_t)
        return prev_carry, complete_t

    _, complete_rev = jax.lax.scan(
        _reverse_complete,
        jnp.zeros_like(dones[0], dtype=jnp.bool_),
        (dones[::-1], starts[::-1]),
    )
    completed_episode_mask = active_bool & has_started & complete_rev[::-1]

    completed_episode_count = jnp.sum((dones & completed_episode_mask).astype(jnp.float32))
    loss_weights = jnp.where(
        completed_episode_mask,
        jnp.ones_like(active_mask),
        jnp.zeros_like(active_mask),
    )
    return (
        completed_episode_mask.astype(jnp.float32),
        loss_weights.astype(jnp.float32),
        completed_episode_count.astype(jnp.float32),
    )

def build_ppo_batch(
    rollout: RolloutOutput,
    trainer_config: TrainerConfig,
    jax,
    jnp,
    *,
    intent_bonus=None,
    eligibility_mask=None,
) -> PPOBatch:
    task_advantages, returns = compute_gae_and_returns(
        rollout.trajectory.rewards,
        rollout.trajectory.values,
        rollout.trajectory.dones,
        rollout.bootstrap_values,
        gamma=float(trainer_config.gamma),
        gae_lambda=float(trainer_config.gae_lambda),
        jax=jax,
        jnp=jnp,
        truncation_bootstrap_values=rollout.trajectory.truncation_bootstrap_values,
    )
    active_mask, loss_weights, loss_denominator = build_trajectory_training_masks(
        rollout.trajectory,
        trainer_config,
        jax,
        jnp,
    )
    if eligibility_mask is not None:
        active_mask = active_mask * eligibility_mask
        loss_weights = loss_weights * eligibility_mask
        loss_denominator = (jnp.sum(active_mask * rollout.trajectory.dones)
                            if trainer_config.ppo_completed_episodes_only else jnp.sum(active_mask))
    flat_advantages = task_advantages.reshape(-1)
    flat_active_mask = active_mask.reshape(-1).astype(jnp.float32)
    flat_loss_weights = loss_weights.reshape(-1).astype(jnp.float32)
    adv_norm_den = jnp.maximum(jnp.sum(flat_active_mask), 1.0)
    adv_mean = jnp.sum(flat_advantages * flat_active_mask) / adv_norm_den
    adv_var = jnp.sum(jnp.square(flat_advantages - adv_mean) * flat_active_mask) / adv_norm_den
    normalized_task_advantages = (task_advantages - adv_mean) / jnp.sqrt(jnp.maximum(adv_var, 1.0e-8))
    normalized_task_advantages = jnp.where(
        active_mask.astype(jnp.bool_),
        normalized_task_advantages,
        jnp.zeros_like(normalized_task_advantages),
    )
    if intent_bonus is None:
        intent_advantages = jnp.zeros_like(normalized_task_advantages, dtype=jnp.float32)
        intent_active_mask = jnp.zeros_like(active_mask, dtype=jnp.float32)
    else:
        intent_advantages, intent_active_mask, _ = compute_intent_segment_advantages(
            rollout.trajectory,
            intent_bonus,
            active_mask,
            gamma=float(trainer_config.gamma),
            jax=jax,
            jnp=jnp,
        )
    combined_advantages = normalized_task_advantages + intent_advantages
    rebound_aux_mask = (
        rollout.trajectory.rebound_aux_mask.astype(jnp.float32)
        * active_mask.astype(jnp.float32)
    )
    rebound_raw_advantages = (
        rollout.trajectory.rebound_aux_targets.astype(jnp.float32)
        - rollout.trajectory.rebound_values.astype(jnp.float32)
    )
    rebound_adv_norm_den = jnp.maximum(jnp.sum(rebound_aux_mask), 1.0)
    rebound_adv_mean = (
        jnp.sum(rebound_raw_advantages * rebound_aux_mask) / rebound_adv_norm_den
    )
    rebound_adv_var = (
        jnp.sum(jnp.square(rebound_raw_advantages - rebound_adv_mean) * rebound_aux_mask)
        / rebound_adv_norm_den
    )
    normalized_rebound_advantages = (
        (rebound_raw_advantages - rebound_adv_mean)
        / jnp.sqrt(jnp.maximum(rebound_adv_var, 1.0e-8))
    )
    normalized_rebound_advantages = jnp.where(
        rebound_aux_mask.astype(jnp.bool_),
        normalized_rebound_advantages,
        jnp.zeros_like(normalized_rebound_advantages),
    )
    rebound_counterfactual_mask = (
        rollout.trajectory.rebound_counterfactual_mask.astype(jnp.float32)
        * active_mask[..., None].astype(jnp.float32)
    )
    rebound_counterfactual_raw_advantages = (
        rollout.trajectory.rebound_counterfactual_advantages.astype(jnp.float32)
    )
    rebound_counterfactual_denominator = jnp.maximum(
        jnp.sum(rebound_counterfactual_mask), 1.0
    )
    rebound_counterfactual_rms = jnp.sqrt(
        jnp.maximum(
            jnp.sum(
                jnp.square(rebound_counterfactual_raw_advantages)
                * rebound_counterfactual_mask
            ) / rebound_counterfactual_denominator,
            1.0e-8,
        )
    )
    normalized_rebound_counterfactual_advantages = jnp.where(
        rebound_counterfactual_mask.astype(jnp.bool_),
        rebound_counterfactual_raw_advantages / rebound_counterfactual_rms,
        jnp.zeros_like(rebound_counterfactual_raw_advantages),
    )
    return PPOBatch(
        flat_obs=rollout.trajectory.flat_obs.reshape(
            -1,
            int(rollout.trajectory.flat_obs.shape[-1]),
        ),
        policy_intent_index=rollout.trajectory.policy_intent_index.reshape(-1),
        policy_intent_gate=rollout.trajectory.policy_intent_gate.reshape(-1),
        action_mask=rollout.trajectory.action_mask.reshape(
            -1,
            int(rollout.trajectory.action_mask.shape[-2]),
            int(rollout.trajectory.action_mask.shape[-1]),
        ),
        actions=rollout.trajectory.actions.reshape(
            -1,
            int(rollout.trajectory.actions.shape[-1]),
        ),
        action_order=rollout.trajectory.action_order.reshape(
            -1,
            int(rollout.trajectory.action_order.shape[-1]),
        ),
        old_selected_log_probs=rollout.trajectory.selected_log_probs.reshape(
            -1,
            int(rollout.trajectory.selected_log_probs.shape[-1]),
        ),
        old_values=rollout.trajectory.values.reshape(-1),
        advantages=combined_advantages.reshape(-1),
        task_advantages=normalized_task_advantages.reshape(-1),
        intent_advantages=intent_advantages.reshape(-1),
        intent_active_mask=intent_active_mask.reshape(-1),
        returns=returns.reshape(-1),
        rebound_values=rollout.trajectory.rebound_values.reshape(-1),
        rebound_advantages=normalized_rebound_advantages.reshape(-1),
        rebound_aux_targets=rollout.trajectory.rebound_aux_targets.reshape(-1),
        rebound_aux_mask=rebound_aux_mask.reshape(-1),
        rebound_positioning_mask=(
            rollout.trajectory.rebound_positioning_mask.astype(jnp.float32)
            * rebound_aux_mask[..., None]
        ).reshape(
            -1,
            int(rollout.trajectory.rebound_positioning_mask.shape[-1]),
        ),
        rebound_counterfactual_advantages=(
            normalized_rebound_counterfactual_advantages.reshape(
                -1,
                int(rollout.trajectory.rebound_counterfactual_advantages.shape[-1]),
            )
        ),
        rebound_counterfactual_raw_advantages=(
            rebound_counterfactual_raw_advantages.reshape(
                -1,
                int(rollout.trajectory.rebound_counterfactual_advantages.shape[-1]),
            )
        ),
        rebound_counterfactual_mask=rebound_counterfactual_mask.reshape(
            -1,
            int(rollout.trajectory.rebound_counterfactual_mask.shape[-1]),
        ),
        active_mask=flat_active_mask,
        loss_weights=flat_loss_weights,
        loss_denominator=jnp.full_like(flat_loss_weights, loss_denominator.astype(jnp.float32)),
    )


def compute_discounted_returns(rewards, dones, bootstrap_values, *, gamma: float, jax, jnp):
    gamma_t = jnp.asarray(gamma, dtype=jnp.float32)

    def _scan_step(carry, scan_inputs):
        reward_t, done_t = scan_inputs
        next_return = reward_t + (gamma_t * carry * (1.0 - done_t.astype(jnp.float32)))
        return next_return, next_return

    _, returns_rev = jax.lax.scan(
        _scan_step,
        bootstrap_values.astype(jnp.float32),
        (rewards[::-1], dones[::-1]),
    )
    return returns_rev[::-1]
def compute_selector_segment_returns(rollout: RolloutOutput, trainer_config: TrainerConfig, jax, jnp):
    rewards = rollout.trajectory.rewards.astype(jnp.float32)
    dones = rollout.trajectory.dones.astype(jnp.float32)
    selector_used = rollout.trajectory.selector_used.astype(jnp.bool_)
    selector_values = rollout.trajectory.selector_value.astype(jnp.float32)
    gamma_t = jnp.asarray(float(trainer_config.gamma), dtype=jnp.float32)
    next_selector_used = jnp.concatenate(
        [
            selector_used[1:],
            jnp.zeros_like(selector_used[:1], dtype=jnp.bool_),
        ],
        axis=0,
    )
    next_selector_values = jnp.concatenate(
        [
            selector_values[1:],
            rollout.final_selector_values[None, :].astype(jnp.float32),
        ],
        axis=0,
    )

    def _scan_step(carry, scan_inputs):
        reward_t, done_t, next_selector_t, next_value_t = scan_inputs
        continuation = jnp.where(next_selector_t, next_value_t, carry)
        return_t = reward_t + (gamma_t * continuation * (1.0 - done_t.astype(jnp.float32)))
        return return_t, return_t

    _, returns_rev = jax.lax.scan(
        _scan_step,
        rollout.final_selector_values.astype(jnp.float32),
        (rewards[::-1], dones[::-1], next_selector_used[::-1], next_selector_values[::-1]),
    )
    return returns_rev[::-1]


def build_selector_batch(
    rollout: RolloutOutput,
    trainer_config: TrainerConfig,
    jax,
    jnp,
    *,
    max_samples_per_update: int = 0,
) -> SelectorBatch:
    selector_returns = compute_selector_segment_returns(
        rollout,
        trainer_config,
        jax=jax,
        jnp=jnp,
    )
    training_mask, _, _ = build_trajectory_training_masks(
        rollout.trajectory,
        trainer_config,
        jax,
        jnp,
    )
    flat_mask = (
        rollout.trajectory.selector_used.reshape(-1).astype(jnp.bool_)
        & (training_mask.reshape(-1).astype(jnp.float32) > 0.5)
    )
    max_samples = int(max_samples_per_update)
    if max_samples > 0:
        flat_order = jnp.cumsum(flat_mask.astype(jnp.int32))
        flat_mask = flat_mask & (flat_order <= max_samples)

    flat_returns = selector_returns.reshape(-1)
    flat_old_values = rollout.trajectory.selector_value.reshape(-1)
    raw_advantages = flat_returns - flat_old_values
    mask_f = flat_mask.astype(jnp.float32)
    sample_count = jnp.maximum(jnp.sum(mask_f), 1.0)
    adv_mean = jnp.sum(raw_advantages * mask_f) / sample_count
    adv_var = jnp.sum(jnp.square(raw_advantages - adv_mean) * mask_f) / sample_count
    normalized_advantages = (raw_advantages - adv_mean) / jnp.sqrt(jnp.maximum(adv_var, 1.0e-8))
    normalized_advantages = jnp.where(flat_mask, normalized_advantages, jnp.zeros_like(normalized_advantages))

    return SelectorBatch(
        flat_obs=rollout.trajectory.flat_obs.reshape(
            -1,
            int(rollout.trajectory.flat_obs.shape[-1]),
        ),
        chosen_intents=rollout.trajectory.selector_intent_index.reshape(-1).astype(jnp.int32),
        old_log_probs=rollout.trajectory.selector_old_log_prob.reshape(-1).astype(jnp.float32),
        old_values=flat_old_values.astype(jnp.float32),
        advantages=normalized_advantages.astype(jnp.float32),
        returns=flat_returns.astype(jnp.float32),
        active_mask=flat_mask.astype(jnp.float32),
    )


def concatenate_ppo_batches(batches: Sequence[PPOBatch], jnp) -> PPOBatch:
    if not batches:
        raise ValueError("At least one PPO batch is required.")
    loss_denominator = jnp.sum(
        jnp.stack([jnp.max(batch.loss_denominator) for batch in batches]).astype(jnp.float32)
    )
    concatenated = {
        field: jnp.concatenate([getattr(batch, field) for batch in batches], axis=0)
        for field in PPOBatch._fields
        if field != "loss_denominator"
    }
    concatenated["loss_denominator"] = jnp.full_like(
        concatenated["loss_weights"],
        loss_denominator,
    )
    return PPOBatch(
        **concatenated
    )


def concatenate_selector_batches(batches: Sequence[SelectorBatch], jnp) -> SelectorBatch:
    if not batches:
        raise ValueError("At least one selector batch is required.")
    return SelectorBatch(
        *(
            jnp.concatenate([getattr(batch, field) for batch in batches], axis=0)
            for field in SelectorBatch._fields
        )
    )


def limit_selector_batch_samples(batch: SelectorBatch, jnp, *, max_samples: int) -> SelectorBatch:
    max_count = int(max_samples)
    if max_count <= 0:
        return batch
    active_mask = batch.active_mask.astype(jnp.bool_)
    active_count = jnp.sum(active_mask.astype(jnp.int32))
    valid_count = jnp.minimum(active_count, jnp.asarray(max_count, dtype=jnp.int32))
    indices = jnp.nonzero(active_mask, size=max_count, fill_value=0)[0]
    valid_rows = jnp.arange(max_count, dtype=jnp.int32) < valid_count

    def _take_active(field):
        selected = jnp.take(field, indices, axis=0)
        mask_shape = (max_count,) + (1,) * max(0, int(selected.ndim) - 1)
        return jnp.where(valid_rows.reshape(mask_shape), selected, jnp.zeros_like(selected))

    return SelectorBatch(
        flat_obs=_take_active(batch.flat_obs),
        chosen_intents=_take_active(batch.chosen_intents).astype(jnp.int32),
        old_log_probs=_take_active(batch.old_log_probs).astype(jnp.float32),
        old_values=_take_active(batch.old_values).astype(jnp.float32),
        advantages=_take_active(batch.advantages).astype(jnp.float32),
        returns=_take_active(batch.returns).astype(jnp.float32),
        active_mask=valid_rows.astype(jnp.float32),
    )
