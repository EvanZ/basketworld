from __future__ import annotations
from basketworld_jax.roster_sampling import roster_transition

from basketworld_jax.block_metrics import (
    empty_block_metric_state, advance_block_metrics, summarize_block_metrics,
)

from basketworld_jax.shot_defense_metrics import SHOT_DEFENSE_SHAPE, build_shot_defense_diagnostics, summarize_shot_defense_diagnostics

from functools import partial
from time import perf_counter_ns
from typing import Any, Sequence

import numpy as np

from basketworld_jax.scoring_metrics import (
    summarize_self_play_scoring,
    separate_scoring_diagnostics,
    retired_scoring_metric,
)

from basketworld_jax.train.pressure_metrics import (
    PRESSURE_SHAPE, build_pressure_diagnostics, summarize_pressure_diagnostics,
)

from basketworld_jax.env import (
    SHOT_TYPE_DUNK,
    SHOT_TYPE_THREE,
    SHOT_TYPE_TWO,
    assemble_full_actions_jax,
    build_action_masks_batch,
    build_aggregated_reward_batch,
    build_pass_steal_probabilities_batch,
    build_opponent_role_flags_batch,
    build_policy_intent_context_batch,
    build_policy_intent_context_batch_with_role_flag,
    build_policy_observation_batch,
    build_policy_observation_batch_with_role_flag,
    build_turnover_probabilities_batch,
    build_training_role_flags_batch,
    replace_done_states,
    reset_batch_minimal,
    resolve_team_player_ids,
    sample_uniform_legal_actions_jax,
    set_offense_intent_state_batch,
    step_batch_game_clock,
    step_batch_minimal,
)
from basketworld_jax.env.minimal import (
    GAME_PHASE_LIVE,
    TEAM_A,
    TEAM_B,
    POSSESSION_END_DEFENSIVE_REBOUND,
    POSSESSION_END_DEFENSIVE_VIOLATION,
    POSSESSION_END_CHECK_VIOLATION,
    POSSESSION_END_INBOUND_VIOLATION,
    POSSESSION_END_MADE_BASKET,
    POSSESSION_END_TURNOVER,
    ReboundDiagnosticTotals,
    TURNOVER_REASON_CLEARANCE_VIOLATION,
    TURNOVER_REASON_CHECK_TIMEOUT,
    TURNOVER_REASON_DEFENDER_PRESSURE,
    TURNOVER_REASON_INBOUND_INVALID_PASS,
    TURNOVER_REASON_INBOUND_TIMEOUT,
    TURNOVER_REASON_INTERCEPTED,
    TURNOVER_REASON_MOVE_OUT_OF_BOUNDS,
    TURNOVER_REASON_OFFENSIVE_THREE_SECONDS,
    TURNOVER_REASON_PASS_OUT_OF_BOUNDS,
    TURNOVER_REASON_SHOT_CLOCK,
    build_spatial_diagnostics_batch,
    zero_rebound_diagnostic_totals_like,
)
from basketworld_jax.models import (
    TEAM_ACTION_MODE_AUTOREGRESSIVE,
    ActorCriticSpec,
    actor_critic_forward,
    apply_action_mask,
    run_actor_critic,
)
from basketworld_jax.optim import build_adam_transform, global_norm, optimizer_update
from basketworld_jax.train.types import (
    DeployEvalOutput,
    DeployEvalTotals,
    EvalTrace,
    PPOBatch,
    RolloutOutput,
    SelectorBatch,
    TrajectoryBatch,
    TrainerConfig,
)


_SELECTOR_UPDATE_PARAM_NAMES = frozenset(
    {
        "intent_selector_head_0",
        "intent_selector_head_out",
        "intent_selector_value_head_0",
        "intent_selector_value_head_out",
    }
)


HISTORICAL_MATCH_DIAGNOSTIC_KEYS = (
    "active_steps",
    "completed_possessions",
    "completed_possession_live_steps",
    "completed_possession_game_clock_seconds",
    "elapsed_game_clock_seconds",
    "candidate_completed_offensive_possessions",
    "opponent_completed_offensive_possessions",
    "regulation_completions",
    "overtime_period_starts",
    "terminal_overtime_periods",
    "terminal_game_clock_seconds_remaining",
    "terminal_completed_possessions",
    "regulation_segment_1_candidate_points",
    "regulation_segment_1_opponent_points",
    "regulation_segment_2_candidate_points",
    "regulation_segment_2_opponent_points",
    "regulation_segment_3_candidate_points",
    "regulation_segment_3_opponent_points",
    "regulation_segment_4_candidate_points",
    "regulation_segment_4_opponent_points",
    "overtime_candidate_points",
    "overtime_opponent_points",
    "check_opportunities",
    "check_setup_opportunities",
    "check_setup_steps",
    "check_pickups",
    "check_violations",
    "check_space_offense_violations",
    "check_space_defense_violations",
    "check_space_double_violations",
    "check_space_random_resolutions",
    "check_pickup_steps",
    "spatial_live_steps",
    "spatial_all_player_pair_distance",
    "candidate_spatial_teammate_pair_distance",
    "opponent_spatial_teammate_pair_distance",
    "spatial_boundary_player_fraction",
    "spatial_corner_player_fraction",
    "spatial_ball_handler_samples",
    "spatial_ball_handler_nearest_defender_distance",
    "spatial_ball_handler_pressured",
    "spatial_offense_nearest_defender_distance",
    "spatial_unguarded_offense_fraction",
    "spatial_team_centroid_distance",
    "rebound_attempts",
    "candidate_pass_attempts",
    "candidate_completed_passes",
    "candidate_assists",
    "candidate_turnovers",
    "candidate_steals",
    "opponent_pass_attempts",
    "opponent_completed_passes",
    "opponent_assists",
    "opponent_turnovers",
    "opponent_steals",
    "candidate_shot_attempts",
    "candidate_shot_makes",
    "candidate_shot_dunk_attempts",
    "candidate_shot_two_attempts",
    "candidate_shot_three_attempts",
    "opponent_shot_attempts",
    "opponent_shot_makes",
    "opponent_shot_dunk_attempts",
    "opponent_shot_two_attempts",
    "opponent_shot_three_attempts",
    "candidate_rebounds",
    "candidate_offensive_rebounds",
    "candidate_defensive_rebounds",
    "opponent_rebounds",
    "opponent_offensive_rebounds",
    "opponent_defensive_rebounds",
    "candidate_clearance_events",
    "candidate_clearance_elapsed_steps",
    "candidate_turnovers_before_clearance",
    "opponent_clearance_events",
    "opponent_clearance_elapsed_steps",
    "opponent_turnovers_before_clearance",
    "candidate_inbound_pass_attempts",
    "candidate_inbound_completed_passes",
    "candidate_inbound_turnovers",
    "opponent_inbound_pass_attempts",
    "opponent_inbound_completed_passes",
    "opponent_inbound_turnovers",
    "candidate_offensive_three_seconds",
    "candidate_defensive_lane_violations",
    "opponent_offensive_three_seconds",
    "opponent_defensive_lane_violations",
)

HISTORICAL_MATCH_FLOAT_DIAGNOSTIC_KEYS = frozenset(
    {
        "spatial_all_player_pair_distance",
        "candidate_spatial_teammate_pair_distance",
        "opponent_spatial_teammate_pair_distance",
        "spatial_boundary_player_fraction",
        "spatial_corner_player_fraction",
        "spatial_ball_handler_samples",
        "spatial_ball_handler_nearest_defender_distance",
        "spatial_ball_handler_pressured",
        "spatial_offense_nearest_defender_distance",
        "spatial_unguarded_offense_fraction",
        "spatial_team_centroid_distance",
        "completed_possession_game_clock_seconds",
        "elapsed_game_clock_seconds",
        "terminal_game_clock_seconds_remaining",
        "regulation_segment_1_candidate_points",
        "regulation_segment_1_opponent_points",
        "regulation_segment_2_candidate_points",
        "regulation_segment_2_opponent_points",
        "regulation_segment_3_candidate_points",
        "regulation_segment_3_opponent_points",
        "regulation_segment_4_candidate_points",
        "regulation_segment_4_opponent_points",
        "overtime_candidate_points",
        "overtime_opponent_points",
    }
)

_DEPLOY_EVAL_PER_EPISODE_CLOCK_FIELDS = frozenset(
    {
        "elapsed_game_clock_seconds",
        "completed_possession_game_clock_seconds",
        "team_a_completed_offensive_possessions",
        "team_b_completed_offensive_possessions",
        "regulation_completions",
        "overtime_period_starts",
        "terminal_overtime_periods",
        "terminal_game_clock_seconds_remaining",
        "terminal_completed_possessions",
        "regulation_segment_1_team_a_points",
        "regulation_segment_1_team_b_points",
        "regulation_segment_2_team_a_points",
        "regulation_segment_2_team_b_points",
        "regulation_segment_3_team_a_points",
        "regulation_segment_3_team_b_points",
        "regulation_segment_4_team_a_points",
        "regulation_segment_4_team_b_points",
        "overtime_team_a_points",
        "overtime_team_b_points",
    }
)

for _side in ("candidate", "opponent"):
    for _reason in (
        "pass_out_of_bounds",
        "intercepted",
        "defender_pressure",
        "move_out_of_bounds",
        "shot_clock",
        "offensive_three_seconds",
        "inbound_timeout",
        "inbound_invalid_pass",
        "clearance_violation",
        "check_timeout",
    ):
        HISTORICAL_MATCH_DIAGNOSTIC_KEYS += (f"{_side}_turnover_{_reason}",)
    for _reason in (
        "made_basket",
        "defensive_rebound",
        "turnover",
        "defensive_violation",
        "inbound_violation",
        "check_violation",
    ):
        HISTORICAL_MATCH_DIAGNOSTIC_KEYS += (f"{_side}_possession_end_{_reason}",)


def _tree_path_key_names(path) -> tuple[str, ...]:
    names = []
    for item in path:
        key = getattr(item, "key", item)
        names.append(str(key))
    return tuple(names)


def _is_selector_update_param_path(path) -> bool:
    return any(name in _SELECTOR_UPDATE_PARAM_NAMES for name in _tree_path_key_names(path))


def _selector_tree_map(jax, selector_fn, fallback_fn, tree, *rest):
    def _map(path, value, *others):
        if _is_selector_update_param_path(path):
            return selector_fn(value, *others)
        return fallback_fn(value, *others)

    return jax.tree_util.tree_map_with_path(_map, tree, *rest)


def _mask_selector_update_grads(grads, sample_count, jax, jnp):
    def _keep_selector_grad(grad):
        return jnp.where(sample_count > 0.0, grad, jnp.zeros_like(grad))

    return _selector_tree_map(
        jax,
        _keep_selector_grad,
        lambda grad: jnp.zeros_like(grad),
        grads,
    )


def _merge_selector_update_params(original_params, candidate_params, jax):
    return _selector_tree_map(
        jax,
        lambda original, candidate: candidate,
        lambda original, candidate: original,
        original_params,
        candidate_params,
    )


def _apply_selector_update_param_scope(original_params, candidate_params, sample_count, jax, jnp):
    selector_only_params = _merge_selector_update_params(original_params, candidate_params, jax)
    return jax.tree_util.tree_map(
        lambda original, candidate: jnp.where(sample_count > 0.0, candidate, original),
        original_params,
        selector_only_params,
    )


def training_player_ids_from_static(static) -> np.ndarray:
    mask = np.asarray(static.training_player_mask, dtype=np.float32)
    return np.flatnonzero(mask > 0.5).astype(np.int32)


def _concatenate_namedtuple_batch(items, jnp, *, axis: int):
    if not items:
        raise ValueError("At least one item is required.")
    from jax import tree_util

    # Optional diagnostics are pytrees (or None), while their leaves share
    # the same batch axis as the surrounding trajectory/state.
    return tree_util.tree_map(
        lambda *arrays: jnp.concatenate(arrays, axis=axis), *items
    )


def concatenate_rollout_outputs(rollouts: Sequence[RolloutOutput], jnp) -> RolloutOutput:
    if not rollouts:
        raise ValueError("At least one rollout output is required.")
    rebound_diagnostic_totals = _sum_rebound_diagnostic_totals(
        [rollout.rebound_diagnostic_totals for rollout in rollouts],
        jnp,
    )
    rebound_diagnostic_argmax_totals = _sum_rebound_diagnostic_totals(
        [rollout.rebound_diagnostic_argmax_totals for rollout in rollouts],
        jnp,
    )
    rebound_diagnostic_sampled_totals = _sum_rebound_diagnostic_totals(
        [rollout.rebound_diagnostic_sampled_totals for rollout in rollouts],
        jnp,
    )
    return RolloutOutput(
        trajectory=_concatenate_namedtuple_batch(
            [rollout.trajectory for rollout in rollouts],
            jnp,
            axis=1,
        ),
        final_state=_concatenate_namedtuple_batch(
            [rollout.final_state for rollout in rollouts],
            jnp,
            axis=0,
        ),
        bootstrap_values=jnp.concatenate(
            [rollout.bootstrap_values for rollout in rollouts],
            axis=0,
        ),
        final_selector_values=jnp.concatenate(
            [rollout.final_selector_values for rollout in rollouts],
            axis=0,
        ),
        final_flat_obs=jnp.concatenate(
            [rollout.final_flat_obs for rollout in rollouts],
            axis=0,
        ),
        final_action_mask=jnp.concatenate(
            [rollout.final_action_mask for rollout in rollouts],
            axis=0,
        ),
        final_opponent_assignment=jnp.concatenate(
            [rollout.final_opponent_assignment for rollout in rollouts],
            axis=0,
        ),
        final_opponent_deterministic_episode=jnp.concatenate(
            [rollout.final_opponent_deterministic_episode for rollout in rollouts],
            axis=0,
        ),
        rebound_diagnostic_totals=rebound_diagnostic_totals,
        rebound_diagnostic_argmax_totals=rebound_diagnostic_argmax_totals,
        rebound_diagnostic_sampled_totals=rebound_diagnostic_sampled_totals,
    )


def _sum_rebound_diagnostic_totals(totals: Sequence[Any], jnp):
    present = [total for total in totals if total is not None]
    if not present:
        return None
    return ReboundDiagnosticTotals(
        *(
            sum(getattr(total, field) for total in present)
            for field in ReboundDiagnosticTotals._fields
        )
    )


def _accumulate_rebound_diagnostic_totals(total, step_diagnostics, active_step, jnp):
    active = active_step.astype(jnp.float32)
    return ReboundDiagnosticTotals(
        *(
            getattr(total, field) + jnp.sum(getattr(step_diagnostics, field) * active)
            for field in ReboundDiagnosticTotals._fields
        )
    )


def summarize_rebound_diagnostics(totals) -> dict[str, float]:
    summary = {
        "rebound_avg_eligible_players": 0.0,
        "rebound_avg_eligible_players_offense": 0.0,
        "rebound_avg_eligible_players_defense": 0.0,
        "rebound_avg_eligible_skill": 0.0,
        "rebound_avg_eligible_skill_offense": 0.0,
        "rebound_avg_eligible_skill_defense": 0.0,
        "rebound_avg_target_logit_offense": 0.0,
        "rebound_avg_target_logit_defense": 0.0,
        "rebound_avg_basket_logit_offense": 0.0,
        "rebound_avg_basket_logit_defense": 0.0,
        "rebound_avg_skill_logit_offense": 0.0,
        "rebound_avg_skill_logit_defense": 0.0,
        "rebound_avg_total_logit_offense": 0.0,
        "rebound_avg_total_logit_defense": 0.0,
        "rebound_softmax_win_rate_offense": 0.0,
        "rebound_softmax_win_rate_defense": 0.0,
        "rebound_local_offense_only_rate": 0.0,
        "rebound_local_defense_only_rate": 0.0,
    }
    if totals is None:
        return summary

    values = {
        field: float(np.asarray(getattr(totals, field), dtype=np.float32))
        for field in ReboundDiagnosticTotals._fields
    }

    def _ratio(num: str, denom: str) -> float:
        denominator = values[denom]
        if denominator <= 0.0:
            return 0.0
        return float(values[num] / denominator)

    summary.update(
        {
            "rebound_avg_eligible_players": _ratio("eligible_players", "attempts"),
            "rebound_avg_eligible_players_offense": _ratio("eligible_offense_players", "attempts"),
            "rebound_avg_eligible_players_defense": _ratio("eligible_defense_players", "attempts"),
            "rebound_avg_eligible_skill": _ratio("eligible_skill", "eligible_players"),
            "rebound_avg_eligible_skill_offense": _ratio(
                "eligible_offense_skill",
                "eligible_offense_players",
            ),
            "rebound_avg_eligible_skill_defense": _ratio(
                "eligible_defense_skill",
                "eligible_defense_players",
            ),
            "rebound_avg_target_logit_offense": _ratio("offense_target_logit", "eligible_offense_players"),
            "rebound_avg_target_logit_defense": _ratio("defense_target_logit", "eligible_defense_players"),
            "rebound_avg_basket_logit_offense": _ratio("offense_basket_logit", "eligible_offense_players"),
            "rebound_avg_basket_logit_defense": _ratio("defense_basket_logit", "eligible_defense_players"),
            "rebound_avg_skill_logit_offense": _ratio("offense_skill_logit", "eligible_offense_players"),
            "rebound_avg_skill_logit_defense": _ratio("defense_skill_logit", "eligible_defense_players"),
            "rebound_avg_total_logit_offense": _ratio("offense_total_logit", "eligible_offense_players"),
            "rebound_avg_total_logit_defense": _ratio("defense_total_logit", "eligible_defense_players"),
            "rebound_softmax_win_rate_offense": _ratio("offense_winner_prob", "winner_prob_attempts"),
            "rebound_softmax_win_rate_defense": _ratio("defense_winner_prob", "winner_prob_attempts"),
            "rebound_local_offense_only_rate": _ratio("local_offense_only", "attempts"),
            "rebound_local_defense_only_rate": _ratio("local_defense_only", "attempts"),
        }
    )
    return summary


def summarize_learner_rebound_metrics(
    offense_rollout: RolloutOutput,
    defense_rollout: RolloutOutput,
    *,
    include_opponent_mode_split: bool = False,
) -> dict[str, float | int]:
    """Summarize only the learner-controlled side of each role rollout.

    The offense rollout has the learner on offense, while the defense rollout
    has the learner on defense. Opponent values remain relevant inside the
    winner softmax and local-contest eligibility, but they are never included
    in learner skill, logit, eligibility, or empirical win-rate numerators.
    """

    offense_diag = summarize_rebound_diagnostics(
        offense_rollout.rebound_diagnostic_totals
    )
    defense_diag = summarize_rebound_diagnostics(
        defense_rollout.rebound_diagnostic_totals
    )

    def _trajectory_total(
        rollout: RolloutOutput,
        field: str,
        mask: np.ndarray | None = None,
    ) -> float:
        values = np.asarray(
            getattr(rollout.trajectory, field),
            dtype=np.float32,
        )
        if mask is not None:
            values = values * mask
        return float(values.sum())

    def _rate(numerator: float, denominator: float) -> float:
        if denominator <= 0.0:
            return 0.0
        return float(numerator / denominator)

    offense_attempts = _trajectory_total(offense_rollout, "rebound_attempts")
    defense_attempts = _trajectory_total(defense_rollout, "rebound_attempts")
    learner_offensive_rebounds = _trajectory_total(
        offense_rollout,
        "offensive_rebounds",
    )
    learner_defensive_rebounds = _trajectory_total(
        defense_rollout,
        "defensive_rebounds",
    )
    offense_global_contests = _trajectory_total(
        offense_rollout,
        "rebound_global_contests",
    )
    defense_global_contests = _trajectory_total(
        defense_rollout,
        "rebound_global_contests",
    )
    learner_offensive_rebound_rate = _rate(
        learner_offensive_rebounds,
        offense_attempts,
    )
    learner_defensive_rebound_rate = _rate(
        learner_defensive_rebounds,
        defense_attempts,
    )
    learner_softmax_win_rate_offense = offense_diag[
        "rebound_softmax_win_rate_offense"
    ]
    learner_softmax_win_rate_defense = defense_diag[
        "rebound_softmax_win_rate_defense"
    ]

    metrics: dict[str, float | int] = {
        "rebound_learner_offense_attempts": int(offense_attempts),
        "rebound_learner_defense_attempts": int(defense_attempts),
        "rebound_learner_offensive_rebounds": int(learner_offensive_rebounds),
        "rebound_learner_defensive_rebounds": int(learner_defensive_rebounds),
        "rebound_learner_offensive_rebound_rate": learner_offensive_rebound_rate,
        "rebound_learner_defensive_rebound_rate": learner_defensive_rebound_rate,
        "rebound_learner_avg_eligible_players_offense": offense_diag[
            "rebound_avg_eligible_players_offense"
        ],
        "rebound_learner_avg_eligible_players_defense": defense_diag[
            "rebound_avg_eligible_players_defense"
        ],
        "rebound_learner_avg_eligible_skill_offense": offense_diag[
            "rebound_avg_eligible_skill_offense"
        ],
        "rebound_learner_avg_eligible_skill_defense": defense_diag[
            "rebound_avg_eligible_skill_defense"
        ],
        "rebound_learner_avg_target_logit_offense": offense_diag[
            "rebound_avg_target_logit_offense"
        ],
        "rebound_learner_avg_target_logit_defense": defense_diag[
            "rebound_avg_target_logit_defense"
        ],
        "rebound_learner_avg_basket_logit_offense": offense_diag[
            "rebound_avg_basket_logit_offense"
        ],
        "rebound_learner_avg_basket_logit_defense": defense_diag[
            "rebound_avg_basket_logit_defense"
        ],
        "rebound_learner_avg_skill_logit_offense": offense_diag[
            "rebound_avg_skill_logit_offense"
        ],
        "rebound_learner_avg_skill_logit_defense": defense_diag[
            "rebound_avg_skill_logit_defense"
        ],
        "rebound_learner_avg_total_logit_offense": offense_diag[
            "rebound_avg_total_logit_offense"
        ],
        "rebound_learner_avg_total_logit_defense": defense_diag[
            "rebound_avg_total_logit_defense"
        ],
        "rebound_learner_softmax_win_rate_offense": learner_softmax_win_rate_offense,
        "rebound_learner_softmax_win_rate_defense": learner_softmax_win_rate_defense,
        "rebound_learner_win_rate_gap_offense": (
            learner_offensive_rebound_rate - learner_softmax_win_rate_offense
        ),
        "rebound_learner_win_rate_gap_defense": (
            learner_defensive_rebound_rate - learner_softmax_win_rate_defense
        ),
        "rebound_global_contest_rate_offense": _rate(
            offense_global_contests,
            offense_attempts,
        ),
        "rebound_global_contest_rate_defense": _rate(
            defense_global_contests,
            defense_attempts,
        ),
        "rebound_local_learner_only_rate_offense": offense_diag[
            "rebound_local_offense_only_rate"
        ],
        "rebound_local_learner_only_rate_defense": defense_diag[
            "rebound_local_defense_only_rate"
        ],
        "rebound_local_opponent_only_rate_offense": offense_diag[
            "rebound_local_defense_only_rate"
        ],
        "rebound_local_opponent_only_rate_defense": defense_diag[
            "rebound_local_offense_only_rate"
        ],
    }
    if not include_opponent_mode_split:
        return metrics

    def _append_opponent_mode_metrics(
        rollout: RolloutOutput,
        diagnostic_totals,
        *,
        deterministic: bool,
        side: str,
        mode: str,
    ) -> None:
        deterministic_steps = np.asarray(
            rollout.trajectory.opponent_deterministic_episode,
            dtype=np.float32,
        ) > 0.5
        mode_mask = deterministic_steps if deterministic else ~deterministic_steps
        attempts = _trajectory_total(rollout, "rebound_attempts", mode_mask)
        metrics[f"rebound_learner_{side}_attempts_vs_{mode}"] = int(attempts)
        if attempts <= 0.0:
            return

        diagnostic_summary = summarize_rebound_diagnostics(diagnostic_totals)
        if side == "offense":
            rebound_field = "offensive_rebounds"
            rebound_name = "offensive_rebounds"
            rate_name = "offensive_rebound_rate"
        else:
            rebound_field = "defensive_rebounds"
            rebound_name = "defensive_rebounds"
            rate_name = "defensive_rebound_rate"
        rebounds = _trajectory_total(rollout, rebound_field, mode_mask)
        empirical_rate = _rate(rebounds, attempts)
        softmax_rate = diagnostic_summary[f"rebound_softmax_win_rate_{side}"]

        metrics.update(
            {
                f"rebound_learner_{rebound_name}_vs_{mode}": int(rebounds),
                f"rebound_learner_{rate_name}_vs_{mode}": empirical_rate,
                f"rebound_learner_avg_eligible_players_{side}_vs_{mode}": diagnostic_summary[
                    f"rebound_avg_eligible_players_{side}"
                ],
                f"rebound_learner_avg_target_logit_{side}_vs_{mode}": diagnostic_summary[
                    f"rebound_avg_target_logit_{side}"
                ],
                f"rebound_learner_avg_basket_logit_{side}_vs_{mode}": diagnostic_summary[
                    f"rebound_avg_basket_logit_{side}"
                ],
                f"rebound_learner_avg_skill_logit_{side}_vs_{mode}": diagnostic_summary[
                    f"rebound_avg_skill_logit_{side}"
                ],
                f"rebound_learner_avg_total_logit_{side}_vs_{mode}": diagnostic_summary[
                    f"rebound_avg_total_logit_{side}"
                ],
                f"rebound_learner_softmax_win_rate_{side}_vs_{mode}": softmax_rate,
                f"rebound_learner_win_rate_gap_{side}_vs_{mode}": (
                    empirical_rate - softmax_rate
                ),
            }
        )

    for deterministic, mode, totals_field in (
        (True, "argmax", "rebound_diagnostic_argmax_totals"),
        (False, "sampled", "rebound_diagnostic_sampled_totals"),
    ):
        _append_opponent_mode_metrics(
            offense_rollout,
            getattr(offense_rollout, totals_field, None),
            deterministic=deterministic,
            side="offense",
            mode=mode,
        )
        _append_opponent_mode_metrics(
            defense_rollout,
            getattr(defense_rollout, totals_field, None),
            deterministic=deterministic,
            side="defense",
            mode=mode,
        )
    return metrics


def build_jitted_actor_critic_runner(jax, jnp, spec: ActorCriticSpec):
    @jax.jit
    def _runner(
        params,
        flat_obs,
        action_mask,
        intent_context,
        sample_key,
        ball_holder,
        controlled_player_ids,
    ):
        return run_actor_critic(
            params,
            flat_obs,
            action_mask,
            spec,
            sample_key,
            jax,
            jnp,
            intent_context=intent_context,
            ball_holder=ball_holder,
            controlled_player_ids=controlled_player_ids,
        )

    return _runner


def _build_shot_type_transition_metrics(static, env_out, jnp) -> dict[str, Any]:
    shot_attempt = env_out.shot_attempt.astype(jnp.int8)
    shot_attempt_bool = shot_attempt.astype(jnp.bool_)
    shot_make = env_out.shot_success.astype(jnp.int8)
    shot_dunk = (shot_attempt_bool & (env_out.shot_type == SHOT_TYPE_DUNK)).astype(jnp.int8)
    shot_three = (shot_attempt_bool & (env_out.shot_type == SHOT_TYPE_THREE)).astype(jnp.int8)
    shot_two = (shot_attempt_bool & (env_out.shot_type == SHOT_TYPE_TWO)).astype(jnp.int8)

    safe_shooter = jnp.clip(env_out.shot_shooter, 0, int(static.role_encoding.shape[0]) - 1)
    learner_shot = shot_attempt_bool & (static.training_player_mask[safe_shooter] > 0.5)
    opponent_shot = shot_attempt_bool & (~learner_shot)
    return {
        "shot_attempts": shot_attempt,
        "shot_makes": shot_make,
        "shot_dunks": shot_dunk,
        "shot_twos": shot_two,
        "shot_threes": shot_three,
        "learner_shot_attempts": learner_shot.astype(jnp.int8),
        "learner_shot_makes": (learner_shot & shot_make.astype(jnp.bool_)).astype(jnp.int8),
        "learner_shot_dunks": (learner_shot & shot_dunk.astype(jnp.bool_)).astype(jnp.int8),
        "learner_shot_twos": (learner_shot & shot_two.astype(jnp.bool_)).astype(jnp.int8),
        "learner_shot_threes": (learner_shot & shot_three.astype(jnp.bool_)).astype(jnp.int8),
        "opponent_shot_attempts": opponent_shot.astype(jnp.int8),
        "opponent_shot_makes": (opponent_shot & shot_make.astype(jnp.bool_)).astype(jnp.int8),
        "opponent_shot_dunks": (opponent_shot & shot_dunk.astype(jnp.bool_)).astype(jnp.int8),
        "opponent_shot_twos": (opponent_shot & shot_two.astype(jnp.bool_)).astype(jnp.int8),
        "opponent_shot_threes": (opponent_shot & shot_three.astype(jnp.bool_)).astype(jnp.int8),
    }


def _build_rebound_transition_metrics(env_out, jnp) -> dict[str, Any]:
    return {
        "rebound_attempts": env_out.rebound_attempt.astype(jnp.int8),
        "offensive_rebounds": env_out.offensive_rebound.astype(jnp.int8),
        "defensive_rebounds": env_out.defensive_rebound.astype(jnp.int8),
        "rebound_target_cells": env_out.rebound_target_cell.astype(jnp.int32),
        "rebound_winners": env_out.rebound_winner.astype(jnp.int32),
        "rebound_global_contests": env_out.rebound_global_contest.astype(jnp.int8),
        "shot_clock_reset_14": env_out.shot_clock_reset_14.astype(jnp.int8),
        "rebound_reward_advances": env_out.rebound_reward_advance.astype(jnp.float32),
        "rebound_reward_settlements": env_out.rebound_reward_settlement.astype(jnp.float32),
    }


def _mask_rebound_transition_metrics(metrics: dict[str, Any], active_step, jnp) -> dict[str, Any]:
    masked: dict[str, Any] = {}
    for key, value in metrics.items():
        fallback = -1 if key in {"rebound_target_cells", "rebound_winners"} else 0
        masked[key] = jnp.where(active_step, value, fallback)
    return masked


def _build_rebound_auxiliary_transition(
    static,
    env_out,
    training_ids,
    policy_out,
    active_step,
    jnp,
) -> dict[str, Any]:
    """Targets only learner positioning actions on transitions that resolve a rebound."""
    rebound_event = active_step.astype(jnp.bool_) & env_out.rebound_attempt.astype(jnp.bool_)
    safe_winner = jnp.clip(env_out.rebound_winner, 0, int(static.role_encoding.shape[0]) - 1)
    learner_won = static.training_player_mask[safe_winner] > 0.5
    rebound_targets = jnp.where(learner_won, 1.0, -1.0).astype(jnp.float32)
    rebound_targets = jnp.where(rebound_event, rebound_targets, 0.0)
    shooter_is_learner = training_ids[None, :] == env_out.shot_shooter[:, None]
    positioning_mask = (rebound_event[:, None] & (~shooter_is_learner)).astype(jnp.float32)
    return {
        "rebound_values": jnp.where(
            active_step,
            policy_out["rebound_values"].astype(jnp.float32),
            jnp.zeros_like(policy_out["rebound_values"].astype(jnp.float32)),
        ),
        "rebound_aux_targets": rebound_targets,
        "rebound_aux_mask": rebound_event.astype(jnp.float32),
        "rebound_positioning_mask": positioning_mask,
    }

def _build_rebound_counterfactual_transition(
    env_out,
    training_ids,
    active_step,
    jnp,
) -> dict[str, Any]:
    """Select learner-specific rebound positioning advantages from an env transition."""
    advantages = jnp.take(
        env_out.rebound_counterfactual_advantages.astype(jnp.float32),
        training_ids,
        axis=1,
    )
    mask = jnp.take(
        env_out.rebound_counterfactual_mask.astype(jnp.float32),
        training_ids,
        axis=1,
    )
    mask = mask * active_step[:, None].astype(jnp.float32)
    return {
        "rebound_counterfactual_advantages": advantages * mask,
        "rebound_counterfactual_mask": mask,
    }


def _build_turnover_transition_metrics(static, env_out, jnp) -> dict[str, Any]:
    turnover = env_out.turnover.astype(jnp.int8)
    turnover_bool = turnover.astype(jnp.bool_)
    safe_player = jnp.clip(env_out.turnover_player, 0, int(static.role_encoding.shape[0]) - 1)
    valid_player = env_out.turnover_player >= 0
    learner_turnover = turnover_bool & valid_player & (static.training_player_mask[safe_player] > 0.5)
    opponent_turnover = turnover_bool & valid_player & (~learner_turnover)

    def _reason_flag(reason: int):
        return (turnover_bool & (env_out.turnover_reason == int(reason))).astype(jnp.int8)

    return {
        "learner_turnovers": learner_turnover.astype(jnp.int8),
        "opponent_turnovers": opponent_turnover.astype(jnp.int8),
        "turnover_pass_out_of_bounds": _reason_flag(TURNOVER_REASON_PASS_OUT_OF_BOUNDS),
        "turnover_intercepted": _reason_flag(TURNOVER_REASON_INTERCEPTED),
        "turnover_defender_pressure": _reason_flag(TURNOVER_REASON_DEFENDER_PRESSURE),
        "turnover_move_out_of_bounds": _reason_flag(TURNOVER_REASON_MOVE_OUT_OF_BOUNDS),
        "turnover_shot_clock": _reason_flag(TURNOVER_REASON_SHOT_CLOCK),
        "turnover_offensive_three_seconds": _reason_flag(TURNOVER_REASON_OFFENSIVE_THREE_SECONDS),
        "turnover_clearance_violation": _reason_flag(TURNOVER_REASON_CLEARANCE_VIOLATION),
    }


def _build_check_transition_metrics(static, env_out, active_step, jnp) -> dict[str, Any]:
    """Split role-neutral check events by the team receiving the possession."""
    learner_is_team_a = static.training_player_mask[static.offense_ids[0]] > 0.5
    learner_is_offense = jnp.where(
        env_out.state.offense_team == TEAM_A,
        learner_is_team_a,
        ~learner_is_team_a,
    )
    active = active_step.astype(jnp.bool_)
    opportunity = active & env_out.check_opportunity.astype(jnp.bool_)
    pickup = active & env_out.check_pickup.astype(jnp.bool_)
    return {
        "learner_check_opportunities": (opportunity & learner_is_offense).astype(jnp.int8),
        "opponent_check_opportunities": (opportunity & (~learner_is_offense)).astype(jnp.int8),
        "learner_check_pickups": (pickup & learner_is_offense).astype(jnp.int8),
        "opponent_check_pickups": (pickup & (~learner_is_offense)).astype(jnp.int8),
    }


def _build_skill_calibration_transition_metrics(static, state, env_out, jnp) -> dict[str, Any]:
    pressure_risks = build_turnover_probabilities_batch(static, state, jnp)
    pressure_expected = jnp.max(pressure_risks, axis=1).astype(jnp.float32)
    pass_risks = build_pass_steal_probabilities_batch(static, state, jnp)
    active_offense_ids = jnp.where(
        (state.offense_team == 0)[:, None],
        jnp.broadcast_to(static.offense_ids[None, :], pass_risks.shape),
        jnp.broadcast_to(static.defense_ids[None, :], pass_risks.shape),
    )
    receiver_matches = active_offense_ids == env_out.pass_receiver[:, None]
    receiver_slot = jnp.argmax(receiver_matches.astype(jnp.int32), axis=1)
    selected_pass_risk = jnp.take_along_axis(
        pass_risks,
        receiver_slot[:, None],
        axis=1,
    )[:, 0]
    valid_pass = env_out.pass_attempt.astype(jnp.bool_) & jnp.any(
        receiver_matches, axis=1
    )
    return {
        "pressure_opportunities": (pressure_expected > 0.0).astype(jnp.int8),
        "pressure_expected_turnovers": pressure_expected,
        "pass_interception_opportunities": valid_pass.astype(jnp.int8),
        "pass_expected_interceptions": jnp.where(
            valid_pass,
            selected_pass_risk,
            jnp.asarray(0.0, dtype=jnp.float32),
        ),
    }


def _build_intent_transition_metrics(state) -> dict[str, Any]:
    return {
        "intent_index": state.intent_index.astype(state.intent_index.dtype),
        "intent_active": state.intent_active.astype(state.intent_active.dtype),
        "intent_age": state.intent_age.astype(state.intent_age.dtype),
        "intent_commitment_remaining": state.intent_commitment_remaining.astype(
            state.intent_commitment_remaining.dtype
        ),
        "intent_visible_to_defense": state.intent_visible_to_defense.astype(
            state.intent_visible_to_defense.dtype
        ),
        "defense_intent_index": state.defense_intent_index.astype(state.defense_intent_index.dtype),
        "defense_intent_active": state.defense_intent_active.astype(state.defense_intent_active.dtype),
        "defense_intent_age": state.defense_intent_age.astype(state.defense_intent_age.dtype),
        "defense_intent_commitment_remaining": state.defense_intent_commitment_remaining.astype(
            state.defense_intent_commitment_remaining.dtype
        ),
    }


def _build_spatial_step_metrics(static, state, active_step, jnp) -> dict[str, Any]:
    """Keep geometry diagnostics only for active, in-court live-play ticks."""
    live_step = (
        active_step.astype(jnp.bool_)
        & (state.game_phase == GAME_PHASE_LIVE)
    )
    diagnostics = build_spatial_diagnostics_batch(static, state, jnp)
    return {
        "spatial_live_steps": live_step.astype(jnp.float32),
        **{
            key: jnp.where(live_step, value, jnp.zeros_like(value))
            for key, value in diagnostics.items()
        },
    }


def _terminal_scoring_diagnostics(static, state, jnp):
    learner_a = static.training_player_mask[static.offense_ids[0]] > 0.5
    # Scores are captured before automatic reset, never reconstructed from a rollout fragment.
    return {
        "terminal_learner_score": jnp.where(
            learner_a, state.team_a_score, state.team_b_score
        ),
        "terminal_opponent_score": jnp.where(
            learner_a, state.team_b_score, state.team_a_score
        ),
        "learner_started_with_possession": state.starting_offense_team
        == jnp.where(learner_a, 0, 1),
    }


def _terminal_learner_win_score(static, state, jnp):
    learner_team_a = static.training_player_mask[static.offense_ids[0]] > 0.5
    difference = jnp.where(learner_team_a, state.team_a_score - state.team_b_score,
                           state.team_b_score - state.team_a_score)
    return jnp.where(difference > 0, 1.0, jnp.where(difference < 0, 0.0, 0.5))


def _zero_selector_transition_metrics(state, jnp) -> dict[str, Any]:
    batch_shape = state.intent_index.shape
    return {
        "selector_used": jnp.zeros(batch_shape, dtype=jnp.int8),
        "selector_applied": jnp.zeros(batch_shape, dtype=jnp.int8),
        "selector_fallback_used": jnp.zeros(batch_shape, dtype=jnp.int8),
        "selector_boundary_episode_start": jnp.zeros(batch_shape, dtype=jnp.int8),
        "selector_boundary_possession_start": jnp.zeros(batch_shape, dtype=jnp.int8),
        "selector_boundary_commitment_timeout": jnp.zeros(batch_shape, dtype=jnp.int8),
        "selector_boundary_completed_pass": jnp.zeros(batch_shape, dtype=jnp.int8),
        "selector_boundary_offensive_rebound": jnp.zeros(batch_shape, dtype=jnp.int8),
        "selector_intent_index": jnp.full(batch_shape, -1, dtype=jnp.int32),
        "selector_old_log_prob": jnp.zeros(batch_shape, dtype=jnp.float32),
        "selector_value": jnp.zeros(batch_shape, dtype=jnp.float32),
        "selector_entropy": jnp.zeros(batch_shape, dtype=jnp.float32),
        "selector_max_prob": jnp.zeros(batch_shape, dtype=jnp.float32),
    }


def _where_state(mask, selected_state, fallback_state, jnp):
    replaced = []
    for selected_value, fallback_value in zip(selected_state, fallback_state):
        if getattr(selected_value, "ndim", 0) <= 1:
            replaced.append(jnp.where(mask, selected_value, fallback_value))
        else:
            expand_shape = (mask.shape[0],) + (1,) * (selected_value.ndim - 1)
            replaced.append(jnp.where(mask.reshape(expand_shape), selected_value, fallback_value))
    return type(fallback_state)(*replaced)


def _selector_segment_application_masks(
    state,
    *,
    alpha_used,
    multiselect_enabled,
    completed_pass_boundary,
    offensive_rebound_boundary,
    selector_min_play_steps,
    jnp,
):
    active = state.intent_active.astype(jnp.bool_)
    live_phase = (
        getattr(
            state,
            "game_phase",
            jnp.full_like(state.intent_age, GAME_PHASE_LIVE),
        )
        == GAME_PHASE_LIVE
    )
    segment_start = active & (state.intent_age == 0) & live_phase
    # Game and possession starts both initialize a new offensive intent. Keep
    # them separate in metrics: continuous games create many possession
    # starts without ending the underlying episode.
    game_start = segment_start & (state.step_count == 0)
    possession_start = segment_start & (state.step_count > 0)
    commitment_timeout = (
        multiselect_enabled
        & active
        & live_phase
        & (state.intent_age > 0)
        & (state.intent_commitment_remaining <= 0)
    )
    completed_pass = (
        multiselect_enabled
        & active
        & live_phase
        & jnp.asarray(completed_pass_boundary).astype(jnp.bool_)
        & (state.intent_age >= jnp.asarray(selector_min_play_steps, dtype=jnp.int32))
    )
    offensive_rebound = (
        multiselect_enabled
        & active
        & live_phase
        & jnp.asarray(offensive_rebound_boundary).astype(jnp.bool_)
        & (state.intent_age >= jnp.asarray(selector_min_play_steps, dtype=jnp.int32))
    )
    eligible = segment_start | commitment_timeout | completed_pass | offensive_rebound
    used = eligible & alpha_used
    # Exploration already happens through epsilon-mixed selector probabilities. A random
    # segment fallback makes multiselect active during warmup and mostly random when
    # selector alpha is below 1.0, which is not the intended learned-selector behavior.
    fallback_used = jnp.zeros_like(used, dtype=jnp.bool_)
    applied = used
    return (
        game_start,
        possession_start,
        commitment_timeout,
        completed_pass,
        offensive_rebound,
        used,
        applied,
        fallback_used,
    )


def _renew_unselected_intent_timeout(static, state, commitment_timeout, applied, jnp):
    """Keep the current latent active when a timeout does not invoke the selector."""
    renew = commitment_timeout.astype(jnp.bool_) & (~applied.astype(jnp.bool_))
    return state._replace(
        intent_active=jnp.where(
            renew,
            jnp.ones_like(state.intent_active),
            state.intent_active,
        ),
        intent_commitment_remaining=jnp.where(
            renew,
            jnp.maximum(
                jnp.asarray(1, dtype=jnp.int32),
                static.intent_commitment_steps.astype(jnp.int32),
            ),
            state.intent_commitment_remaining,
        ),
    )


def _maybe_apply_selector_segment_start(
    static,
    state,
    params,
    flat_obs,
    selector_key,
    selector_alpha,
    selector_eps,
    selector_multiselect_enabled,
    completed_pass_boundary,
    offensive_rebound_boundary,
    selector_min_play_steps,
    jax,
    jnp,
    spec: ActorCriticSpec,
):
    metrics = _zero_selector_transition_metrics(state, jnp)
    if not bool(spec.intent_selector_enabled):
        return state, metrics

    alpha = jnp.clip(jnp.asarray(selector_alpha, dtype=jnp.float32), 0.0, 1.0)
    multiselect_enabled = jnp.asarray(selector_multiselect_enabled).astype(jnp.bool_)
    should_run = static.enable_intent_learning.astype(jnp.bool_) & (alpha > 0.0)
    live_commitment_timeout = (
        multiselect_enabled
        & state.intent_active.astype(jnp.bool_)
        & (state.game_phase == GAME_PHASE_LIVE)
        & (state.intent_age > 0)
        & (state.intent_commitment_remaining <= 0)
    )

    def _disabled(_):
        return (
            _renew_unselected_intent_timeout(
                static,
                state,
                live_commitment_timeout,
                jnp.zeros_like(live_commitment_timeout, dtype=jnp.bool_),
                jnp,
            ),
            metrics,
        )

    def _enabled(_):
        batch_size = int(state.intent_index.shape[0])
        neutral_context = {
            "intent_index": jnp.zeros((batch_size,), dtype=jnp.int32),
            "intent_gate": jnp.zeros((batch_size,), dtype=jnp.float32),
        }
        selector_out = actor_critic_forward(
            params,
            flat_obs,
            spec,
            jnp,
            intent_context=neutral_context,
        )
        logits = selector_out["selector_logits"]
        raw_probs = jax.nn.softmax(logits, axis=-1)
        eps = jnp.clip(jnp.asarray(selector_eps, dtype=jnp.float32), 0.0, 1.0)
        uniform = jnp.full_like(raw_probs, 1.0 / float(max(1, int(spec.num_intents))))
        probs = ((1.0 - eps) * raw_probs) + (eps * uniform)
        log_probs = jnp.log(jnp.maximum(probs, 1.0e-8))
        sample_key, alpha_key = jax.random.split(selector_key, 2)
        sampled_intent = jax.random.categorical(sample_key, log_probs, axis=-1).astype(jnp.int32)
        sampled_log_prob = jnp.take_along_axis(
            log_probs,
            sampled_intent[:, None],
            axis=-1,
        )[:, 0]
        entropy = -jnp.sum(probs * log_probs, axis=-1)
        max_prob = jnp.max(probs, axis=-1)
        training_is_offense = build_training_role_flags_batch(static, state, jnp) > 0.0
        alpha_used = (
            jax.random.uniform(alpha_key, shape=(batch_size,)) < alpha
        ) & training_is_offense
        (
            game_start,
            possession_start,
            commitment_timeout,
            completed_pass,
            offensive_rebound,
            used,
            applied,
            fallback_used,
        ) = _selector_segment_application_masks(
            state,
            alpha_used=alpha_used,
            multiselect_enabled=multiselect_enabled,
            completed_pass_boundary=completed_pass_boundary,
            offensive_rebound_boundary=offensive_rebound_boundary,
            selector_min_play_steps=selector_min_play_steps,
            jnp=jnp,
        )
        selected_state = set_offense_intent_state_batch(
            static,
            state,
            sampled_intent,
            jnp.ones((batch_size,), dtype=jnp.int8),
            jnp,
        )
        next_state = _where_state(applied, selected_state, state, jnp)
        next_state = _renew_unselected_intent_timeout(
            static,
            next_state,
            commitment_timeout,
            applied,
            jnp,
        )
        return next_state, {
            "selector_used": used.astype(jnp.int8),
            "selector_applied": applied.astype(jnp.int8),
            "selector_fallback_used": fallback_used.astype(jnp.int8),
            "selector_boundary_episode_start": (applied & game_start).astype(jnp.int8),
            "selector_boundary_possession_start": (applied & possession_start).astype(jnp.int8),
            "selector_boundary_commitment_timeout": (applied & commitment_timeout).astype(jnp.int8),
            "selector_boundary_completed_pass": (applied & completed_pass & (~commitment_timeout)).astype(jnp.int8),
            "selector_boundary_offensive_rebound": (
                applied & offensive_rebound & (~commitment_timeout)
            ).astype(jnp.int8),
            "selector_intent_index": jnp.where(used, sampled_intent, jnp.asarray(-1, dtype=jnp.int32)),
            "selector_old_log_prob": jnp.where(used, sampled_log_prob, jnp.asarray(0.0, dtype=jnp.float32)),
            "selector_value": jnp.where(used, selector_out["selector_values"], jnp.asarray(0.0, dtype=jnp.float32)),
            "selector_entropy": jnp.where(used, entropy, jnp.asarray(0.0, dtype=jnp.float32)),
            "selector_max_prob": jnp.where(used, max_prob, jnp.asarray(0.0, dtype=jnp.float32)),
        }

    return jax.lax.cond(should_run, _enabled, _disabled, operand=None)


def _maybe_apply_deterministic_selector_segment_start_for_role(
    static,
    state,
    params,
    flat_obs,
    role_flags,
    selector_active,
    selector_multiselect_enabled,
    completed_pass_boundary,
    offensive_rebound_boundary,
    selector_min_play_steps,
    jax,
    jnp,
    spec: ActorCriticSpec,
):
    metrics = _zero_selector_transition_metrics(state, jnp)
    if not bool(spec.intent_selector_enabled):
        return state, metrics

    # Selector activation is policy-internal.  Each policy side receives its
    # own schedule value and must remain inactive before its alpha is nonzero.
    should_run = (
        static.enable_intent_learning.astype(jnp.bool_)
        & jnp.asarray(selector_active).astype(jnp.bool_)
    )

    def _disabled(_):
        return state, metrics

    def _enabled(_):
        batch_size = int(state.intent_index.shape[0])
        neutral_context = {
            "intent_index": jnp.zeros((batch_size,), dtype=jnp.int32),
            "intent_gate": jnp.zeros((batch_size,), dtype=jnp.float32),
        }
        selector_out = actor_critic_forward(
            params,
            flat_obs,
            spec,
            jnp,
            intent_context=neutral_context,
        )
        logits = selector_out["selector_logits"]
        probs = jax.nn.softmax(logits, axis=-1)
        chosen_intent = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        chosen_log_prob = jnp.log(
            jnp.maximum(
                jnp.take_along_axis(probs, chosen_intent[:, None], axis=-1)[:, 0],
                1.0e-8,
            )
        )
        entropy = -jnp.sum(probs * jnp.log(jnp.maximum(probs, 1.0e-8)), axis=-1)
        active_episode = (
            ~state.episode_ended.astype(jnp.bool_)
        ) & (jnp.asarray(role_flags, dtype=jnp.float32) > 0.0)
        (
            game_start,
            possession_start,
            commitment_timeout,
            completed_pass,
            offensive_rebound,
            used,
            applied,
            fallback_used,
        ) = _selector_segment_application_masks(
            state,
            alpha_used=active_episode,
            multiselect_enabled=jnp.asarray(selector_multiselect_enabled).astype(jnp.bool_),
            completed_pass_boundary=completed_pass_boundary,
            offensive_rebound_boundary=offensive_rebound_boundary,
            selector_min_play_steps=selector_min_play_steps,
            jnp=jnp,
        )
        selected_state = set_offense_intent_state_batch(
            static,
            state,
            chosen_intent,
            jnp.ones((batch_size,), dtype=jnp.int8),
            jnp,
        )
        next_state = _where_state(applied, selected_state, state, jnp)
        return next_state, {
            "selector_used": used.astype(jnp.int8),
            "selector_applied": applied.astype(jnp.int8),
            "selector_fallback_used": fallback_used.astype(jnp.int8),
            "selector_boundary_episode_start": (applied & game_start).astype(jnp.int8),
            "selector_boundary_possession_start": (applied & possession_start).astype(jnp.int8),
            "selector_boundary_commitment_timeout": (applied & commitment_timeout).astype(jnp.int8),
            "selector_boundary_completed_pass": (
                applied & completed_pass & (~commitment_timeout)
            ).astype(jnp.int8),
            "selector_boundary_offensive_rebound": (
                applied & offensive_rebound & (~commitment_timeout)
            ).astype(jnp.int8),
            "selector_intent_index": jnp.where(
                used,
                chosen_intent,
                jnp.asarray(-1, dtype=jnp.int32),
            ),
            "selector_old_log_prob": jnp.where(
                used,
                chosen_log_prob,
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
            "selector_value": jnp.where(
                used,
                selector_out["selector_values"],
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
            "selector_entropy": jnp.where(
                used,
                entropy,
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
            "selector_max_prob": jnp.where(
                used,
                jnp.max(probs, axis=-1),
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
        }

    return jax.lax.cond(should_run, _enabled, _disabled, operand=None)


def _maybe_apply_deterministic_selector_segment_start(
    static,
    state,
    params,
    flat_obs,
    selector_active,
    selector_multiselect_enabled,
    completed_pass_boundary,
    offensive_rebound_boundary,
    selector_min_play_steps,
    jax,
    jnp,
    spec: ActorCriticSpec,
):
    """Apply the deterministic selector for the static training team."""
    return _maybe_apply_deterministic_selector_segment_start_for_role(
        static,
        state,
        params,
        flat_obs,
        build_training_role_flags_batch(static, state, jnp),
        selector_active,
        selector_multiselect_enabled,
        completed_pass_boundary,
        offensive_rebound_boundary,
        selector_min_play_steps,
        jax,
        jnp,
        spec,
    )


def _compute_final_selector_values(params, flat_obs, spec: ActorCriticSpec, jnp):
    if not bool(spec.intent_selector_enabled):
        return jnp.zeros((flat_obs.shape[0],), dtype=jnp.float32)
    batch_size = int(flat_obs.shape[0])
    neutral_context = {
        "intent_index": jnp.zeros((batch_size,), dtype=jnp.int32),
        "intent_gate": jnp.zeros((batch_size,), dtype=jnp.float32),
    }
    return actor_critic_forward(
        params,
        flat_obs,
        spec,
        jnp,
        intent_context=neutral_context,
    )["selector_values"]


def _mask_step_metrics(metrics: dict[str, Any], active_mask, jnp) -> dict[str, Any]:
    return {
        key: jnp.where(active_mask, value, jnp.zeros_like(value))
        for key, value in metrics.items()
    }


def update_pinned_opponent_episode_state(
    current_assignment,
    current_deterministic_mode,
    reset_done,
    sampled_assignment,
    sampled_deterministic_mode,
    jnp,
):
    """Change opponent identity/action mode only at a real game reset."""
    return (
        jnp.where(reset_done, sampled_assignment, current_assignment),
        jnp.where(
            reset_done,
            sampled_deterministic_mode,
            current_deterministic_mode,
        ),
    )


def sample_pinned_opponent_assignment(probabilities, next_modes, key, jax, jnp):
    """Select an opponent conditional on the next game's action mode."""
    if probabilities.ndim == 2:
        conditional = probabilities[next_modes.astype(jnp.int32)]
        logits = jnp.where(conditional > 0, jnp.log(conditional), -jnp.inf)
    else:
        # Preserve the legacy recency runner's exact logits/RNG behavior.
        logits = jnp.log(jnp.maximum(probabilities, 1.0e-12))
    sampled = jax.random.categorical(
        key,
        logits,
        shape=next_modes.shape,
    ).astype(jnp.int32)
    if probabilities.ndim == 2:
        # An empty fixed-capacity cache keeps legal-random opponents until a
        # real reset after the first admission. Unused slots have exact zero.
        return jnp.where(jnp.sum(conditional, axis=-1) > 0, sampled, -1)
    return sampled


def _truncation_bootstrap_values(
    static,
    final_state,
    truncated,
    params,
    spec,
    *,
    game_clock_mode: bool,
    jnp,
):
    """Value the final pre-reset state only for time-limit truncations."""
    if not game_clock_mode:
        return jnp.zeros_like(truncated, dtype=jnp.float32)
    final_obs = build_policy_observation_batch(
        static,
        final_state,
        jnp,
        model_type=spec.model_type,
        rebound_win_prob_features=bool(spec.rebound_win_prob_features),
        rebound_target_observation_features=bool(
            getattr(spec, "rebound_target_observation_features", True)
        ),
        multi_possession_features=bool(
            getattr(spec, "multi_possession_features", False)
        ),
        shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
        team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
        check_clearance_features=(
            int(getattr(spec, "observation_schema_version", 1)) >= 5
        ),
    )
    final_values = actor_critic_forward(
        params,
        final_obs,
        spec,
        jnp,
        intent_context=build_policy_intent_context_batch(static, final_state, jnp),
    )["values"]
    return jnp.where(
        truncated.astype(jnp.bool_),
        final_values.astype(jnp.float32),
        jnp.zeros_like(final_values, dtype=jnp.float32),
    )


def _game_clock_transition_metrics(
    static,
    policy_state,
    env_out,
    active_step,
    *,
    game_clock_mode: bool,
    jnp,
):
    zero = jnp.zeros_like(active_step, dtype=jnp.int32)
    inactive_period = jnp.full_like(zero, -1, dtype=jnp.int32)
    if not game_clock_mode:
        return {
            "game_clock_seconds_remaining": zero,
            "clock_period_index": inactive_period,
            "regulation_clock_segment": inactive_period,
            "regulation_completed": zero,
            "overtime_period_started": zero,
            "terminal_overtime_periods": zero,
            "terminal_game_clock_seconds_remaining": zero,
            "terminal_completed_possessions": zero,
        }

    completed_game = env_out.done.astype(jnp.bool_) & (
        ~env_out.truncated.astype(jnp.bool_)
    )
    regulation_completed = (policy_state.overtime_round == 0) & (
        (env_out.state.overtime_round > 0) | completed_game
    )
    overtime_started = env_out.state.overtime_round > policy_state.overtime_round
    regulation_seconds = jnp.maximum(
        static.game_clock_seconds.astype(jnp.int32),
        jnp.asarray(1, dtype=jnp.int32),
    )
    regulation_elapsed = jnp.maximum(
        regulation_seconds - policy_state.game_clock_remaining.astype(jnp.int32),
        0,
    )
    regulation_segment = jnp.minimum(
        (regulation_elapsed * jnp.asarray(4, dtype=jnp.int32))
        // regulation_seconds,
        jnp.asarray(3, dtype=jnp.int32),
    )
    regulation_segment = jnp.where(
        policy_state.overtime_round == 0,
        regulation_segment,
        inactive_period,
    )
    return {
        "game_clock_seconds_remaining": jnp.where(
            active_step,
            policy_state.game_clock_remaining.astype(jnp.int32),
            0,
        ),
        "clock_period_index": jnp.where(
            active_step,
            policy_state.overtime_round.astype(jnp.int32),
            -1,
        ),
        "regulation_clock_segment": jnp.where(
            active_step,
            regulation_segment,
            -1,
        ),
        "regulation_completed": jnp.where(
            active_step,
            regulation_completed.astype(jnp.int32),
            0,
        ),
        "overtime_period_started": jnp.where(
            active_step,
            overtime_started.astype(jnp.int32),
            0,
        ),
        "terminal_overtime_periods": jnp.where(
            active_step & completed_game,
            env_out.state.overtime_round.astype(jnp.int32),
            0,
        ),
        "terminal_game_clock_seconds_remaining": jnp.where(
            active_step & completed_game,
            env_out.state.game_clock_remaining.astype(jnp.int32),
            0,
        ),
        "terminal_completed_possessions": jnp.where(
            active_step & completed_game,
            (
                env_out.state.team_a_completed_possessions
                + env_out.state.team_b_completed_possessions
            ).astype(jnp.int32),
            0,
        ),
    }


def build_compiled_rollout_runner(
    jax, jnp, spec: ActorCriticSpec, *, game_clock_mode: bool = False
):
    step_batch = step_batch_game_clock if game_clock_mode else step_batch_minimal

    def _runner(
        static,
        initial_state,
        params,
        rollout_key,
        horizon: int,
        selector_alpha=0.0,
        selector_eps=0.0,
        selector_multiselect_enabled=False,
        selector_min_play_steps=3,
        single_episode_rollout=False,
    ):
        training_ids, opponent_ids = resolve_team_player_ids(static, jax, jnp)
        n_players = int(static.role_encoding.shape[0])

        def _scan_step(carry, _):
            state, key, completed_pass_boundary, offensive_rebound_boundary, rebound_diagnostic_totals = carry
            key, selector_key, policy_key, opponent_key, env_key, reset_key = jax.random.split(key, 6)
            active_step = (~state.episode_ended.astype(jnp.bool_))
            flat_obs = build_policy_observation_batch(
                static,
                state,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(getattr(spec, "rebound_target_observation_features", True)),
                multi_possession_features=bool(getattr(spec, "multi_possession_features", False)),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            policy_state, selector_metrics = _maybe_apply_selector_segment_start(
                static,
                state,
                params,
                flat_obs,
                selector_key,
                selector_alpha,
                selector_eps,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )
            policy_state = _where_state(active_step, policy_state, state, jnp)
            selector_metrics = _mask_step_metrics(selector_metrics, active_step, jnp)
            policy_intent_context = build_policy_intent_context_batch(static, policy_state, jnp)
            full_action_mask = build_action_masks_batch(static, policy_state, jnp)
            training_action_mask = full_action_mask[:, training_ids, :]
            opponent_action_mask = full_action_mask[:, opponent_ids, :]

            policy_out = run_actor_critic(
                params,
                flat_obs,
                training_action_mask,
                spec,
                policy_key,
                jax,
                jnp,
                intent_context=policy_intent_context,
                include_rebound_critic=bool(spec.rebound_critic_enabled),
                ball_holder=policy_state.ball_holder,
                controlled_player_ids=training_ids,
                generate_deterministic_actions=False,
            )
            opponent_actions = sample_uniform_legal_actions_jax(
                opponent_action_mask,
                opponent_key,
                jax,
                jnp,
            )
            full_actions = assemble_full_actions_jax(
                policy_out["sampled_actions"],
                opponent_actions,
                training_ids,
                opponent_ids,
                n_players,
                jnp,
            )
            env_keys = jax.random.split(env_key, initial_state.positions.shape[0])
            env_out = step_batch(
                static,
                policy_state,
                full_actions,
                env_keys,
                jax,
                jnp,
            )
            truncation_bootstrap_values = _truncation_bootstrap_values(
                static,
                env_out.state,
                env_out.truncated,
                params,
                spec,
                game_clock_mode=game_clock_mode,
                jnp=jnp,
            )
            game_clock_metrics = _game_clock_transition_metrics(
                static,
                policy_state,
                env_out,
                active_step,
                game_clock_mode=game_clock_mode,
                jnp=jnp,
            )
            reset_keys = jax.random.split(reset_key, initial_state.positions.shape[0])
            reset_state = reset_batch_minimal(static, reset_keys, jax, jnp, roster_state=env_out.state)
            reset_done = env_out.done & (~jnp.asarray(single_episode_rollout).astype(jnp.bool_))
            next_state = replace_done_states(env_out.state, reset_state, reset_done, jnp)
            aggregated_reward = build_aggregated_reward_batch(static, env_out.rewards, jnp)
            shot_metrics = _build_shot_type_transition_metrics(static, env_out, jnp)
            turnover_metrics = _build_turnover_transition_metrics(static, env_out, jnp)
            skill_calibration_metrics = _build_skill_calibration_transition_metrics(
                static, policy_state, env_out, jnp
            )
            rebound_metrics = _mask_rebound_transition_metrics(
                _build_rebound_transition_metrics(env_out, jnp),
                active_step,
                jnp,
            )
            rebound_auxiliary = _build_rebound_auxiliary_transition(
                static,
                env_out,
                training_ids,
                policy_out,
                active_step,
                jnp,
            )
            rebound_counterfactual = _build_rebound_counterfactual_transition(
                env_out,
                training_ids,
                active_step,
                jnp,
            )
            turnover_metrics = _mask_step_metrics(turnover_metrics, active_step, jnp)
            skill_calibration_metrics = _mask_step_metrics(
                skill_calibration_metrics, active_step, jnp
            )
            intent_metrics = _mask_step_metrics(
                _build_intent_transition_metrics(policy_state),
                active_step,
                jnp,
            )
            masked_reward = jnp.where(active_step, aggregated_reward, jnp.zeros_like(aggregated_reward))
            masked_done = jnp.where(
                active_step,
                env_out.done.astype(jnp.int8),
                jnp.zeros_like(env_out.done.astype(jnp.int8)),
            )
            transition = TrajectoryBatch(
                roster_diagnostics=roster_transition(static, policy_state, reset_state, reset_done, jnp.zeros_like(active_step), active_step, jnp),
                shot_defense_diagnostics=build_shot_defense_diagnostics(static, env_out, active_step, jnp),
                pressure_diagnostics=build_pressure_diagnostics(static, policy_state, active_step, jnp),
                **_terminal_scoring_diagnostics(static, env_out.state, jnp),
                terminal_learner_win_score=_terminal_learner_win_score(static, env_out.state, jnp),
                active_mask=active_step.astype(jnp.float32),
                episode_start=(active_step & (policy_state.step_count == 0)).astype(jnp.int8),
                flat_obs=flat_obs,
                policy_intent_index=policy_intent_context["intent_index"],
                policy_intent_gate=policy_intent_context["intent_gate"],
                training_role=build_training_role_flags_batch(
                    static, policy_state, jnp
                ),
                action_mask=training_action_mask,
                actions=policy_out["sampled_actions"],
                action_order=policy_out["action_order"],
                full_actions=full_actions,
                opponent_assignment=jnp.full(
                    active_step.shape, -1, dtype=jnp.int32
                ),
                opponent_deterministic_episode=jnp.zeros_like(active_step, dtype=jnp.float32),
                selected_log_probs=policy_out["selected_log_probs"],
                values=policy_out["values"],
                **rebound_auxiliary,
                **rebound_counterfactual,
                rewards=masked_reward,
                dones=masked_done,
                truncated=jnp.where(
                    active_step, env_out.truncated.astype(jnp.int8), 0
                ),
                truncation_reason=jnp.where(
                    active_step, env_out.truncation_reason.astype(jnp.int32), 0
                ),
                truncation_bootstrap_values=jnp.where(
                    active_step, truncation_bootstrap_values, 0.0
                ),
                game_rewards=jnp.where(
                    active_step,
                    jnp.sum(
                        env_out.game_reward * static.training_player_mask[None, :],
                        axis=1,
                    ),
                    0.0,
                ),
                winner_rewards=jnp.where(
                    active_step,
                    jnp.sum(
                        env_out.winner_reward * static.training_player_mask[None, :],
                        axis=1,
                    ),
                    0.0,
                ),
                auxiliary_rewards=jnp.where(
                    active_step,
                    jnp.sum(
                        env_out.auxiliary_reward * static.training_player_mask[None, :],
                        axis=1,
                    ),
                    0.0,
                ),
                team_a_score_delta=jnp.where(active_step, env_out.team_a_score_delta, 0.0),
                team_b_score_delta=jnp.where(active_step, env_out.team_b_score_delta, 0.0),
                phi_r_shape=jnp.where(active_step, env_out.phi_r_shape.astype(jnp.float32), 0.0),
                phi_prev=jnp.where(active_step, env_out.phi_prev.astype(jnp.float32), 0.0),
                phi_next=jnp.where(active_step, env_out.phi_next.astype(jnp.float32), 0.0),
                phi_beta=jnp.where(active_step, env_out.phi_beta.astype(jnp.float32), 0.0),
                **_build_spatial_step_metrics(static, policy_state, active_step, jnp),
                pass_attempts=jnp.where(active_step, env_out.pass_attempt.astype(jnp.int8), 0),
                completed_passes=jnp.where(active_step, env_out.completed_pass.astype(jnp.int8), 0),
                assists=jnp.where(active_step, env_out.assist.astype(jnp.int8), 0),
                turnovers=jnp.where(active_step, env_out.turnover.astype(jnp.int8), 0),
                **skill_calibration_metrics,
                clearance_events=jnp.where(active_step, env_out.clearance_event.astype(jnp.int8), 0),
                clearance_elapsed_steps=jnp.where(
                    active_step,
                    env_out.clearance_elapsed_steps.astype(jnp.int32),
                    0,
                ),
                turnovers_before_clearance=jnp.where(
                    active_step,
                    env_out.turnover_before_clearance.astype(jnp.int8),
                    0,
                ),
                check_opportunities=jnp.where(active_step, env_out.check_opportunity.astype(jnp.int8), 0),
                check_setup_opportunities=jnp.where(active_step, env_out.check_setup_opportunity.astype(jnp.int8), 0),
                check_setup_steps=jnp.where(active_step, env_out.check_setup_step.astype(jnp.int8), 0),
                check_pickups=jnp.where(active_step, env_out.check_pickup.astype(jnp.int8), 0),
                **_build_check_transition_metrics(static, env_out, active_step, jnp),
                check_violations=jnp.where(active_step, env_out.check_violation.astype(jnp.int8), 0),
                check_space_offense_violations=jnp.where(active_step, env_out.check_space_offense_violation.astype(jnp.int8), 0),
                check_space_defense_violations=jnp.where(active_step, env_out.check_space_defense_violation.astype(jnp.int8), 0),
                check_space_double_violations=jnp.where(active_step, env_out.check_space_double_violation.astype(jnp.int8), 0),
                check_space_random_resolutions=jnp.where(active_step, env_out.check_space_random_resolution.astype(jnp.int8), 0),
                check_pickup_steps=jnp.where(active_step, env_out.check_pickup_steps.astype(jnp.int32), 0),
                possession_ended=jnp.where(
                    active_step,
                    env_out.possession_ended.astype(jnp.int8),
                    0,
                ),
                completed_possession_live_steps=jnp.where(
                    active_step,
                    env_out.completed_possession_live_steps.astype(jnp.int32),
                    0,
                ),
                completed_possession_game_clock_seconds=jnp.where(
                    active_step,
                    env_out.completed_possession_game_clock_seconds.astype(jnp.int32),
                    0,
                ),
                elapsed_game_clock_seconds=jnp.where(
                    active_step,
                    (
                        env_out.state.elapsed_game_clock_seconds
                        - policy_state.elapsed_game_clock_seconds
                    ).astype(jnp.int32),
                    0,
                ),
                **game_clock_metrics,
                **turnover_metrics,
                **shot_metrics,
                **rebound_metrics,
                **intent_metrics,
                **selector_metrics,
                offensive_three_seconds=jnp.where(
                    active_step,
                    env_out.offensive_three_seconds.astype(jnp.int8),
                    0,
                ),
                defensive_lane_violations=jnp.where(
                    active_step,
                    env_out.defensive_lane_violation.astype(jnp.int8),
                    0,
                ),
                terminal_episode_steps=jnp.where(
                    active_step,
                    env_out.terminal_episode_steps.astype(jnp.int32),
                    0,
                ),
                offense_score_delta=jnp.where(
                    active_step,
                    (env_out.state.offense_score - policy_state.offense_score).astype(jnp.float32),
                    0.0,
                ),
                defense_score_delta=jnp.where(
                    active_step,
                    (env_out.state.defense_score - policy_state.defense_score).astype(jnp.float32),
                    0.0,
                ),
            )
            next_completed_pass_boundary = (
                active_step
                & env_out.completed_pass.astype(jnp.bool_)
                & (~env_out.done.astype(jnp.bool_))
            )
            next_offensive_rebound_boundary = (
                active_step
                & env_out.offensive_rebound.astype(jnp.bool_)
                & (~env_out.done.astype(jnp.bool_))
            )
            next_rebound_diagnostic_totals = _accumulate_rebound_diagnostic_totals(
                rebound_diagnostic_totals,
                env_out.rebound_diagnostics,
                active_step,
                jnp,
            )
            return (
                next_state,
                key,
                next_completed_pass_boundary,
                next_offensive_rebound_boundary,
                next_rebound_diagnostic_totals,
            ), transition

        initial_completed_pass_boundary = jnp.zeros(
            (int(initial_state.positions.shape[0]),),
            dtype=jnp.bool_,
        )
        initial_offensive_rebound_boundary = jnp.zeros_like(
            initial_completed_pass_boundary
        )
        initial_rebound_diagnostic_totals = zero_rebound_diagnostic_totals_like(
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp,
        )
        (final_state, _, _, _, rebound_diagnostic_totals), trajectory = jax.lax.scan(
            _scan_step,
            (
                initial_state,
                rollout_key,
                initial_completed_pass_boundary,
                initial_offensive_rebound_boundary,
                initial_rebound_diagnostic_totals,
            ),
            xs=None,
            length=int(horizon),
        )
        final_flat_obs = build_policy_observation_batch(
            static,
            final_state,
            jnp,
            model_type=spec.model_type,
            rebound_win_prob_features=bool(spec.rebound_win_prob_features),
            rebound_target_observation_features=bool(
                getattr(spec, "rebound_target_observation_features", True)
            ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
        final_intent_context = build_policy_intent_context_batch(static, final_state, jnp)
        final_action_mask = build_action_masks_batch(static, final_state, jnp)[:, training_ids, :]
        final_forward = actor_critic_forward(
            params,
            final_flat_obs,
            spec,
            jnp,
            intent_context=final_intent_context,
        )
        bootstrap_values = final_forward["values"]
        final_selector_values = _compute_final_selector_values(
            params,
            final_flat_obs,
            spec,
            jnp,
        )
        return RolloutOutput(
            trajectory=trajectory,
            final_state=final_state,
            bootstrap_values=bootstrap_values,
            final_selector_values=final_selector_values,
            final_flat_obs=final_flat_obs,
            final_action_mask=final_action_mask,
            final_opponent_assignment=jnp.full(
                final_state.episode_ended.shape, -1, dtype=jnp.int32
            ),
            final_opponent_deterministic_episode=jnp.zeros_like(
                final_state.episode_ended, dtype=jnp.bool_
            ),
            rebound_diagnostic_totals=rebound_diagnostic_totals,
        )

    return jax.jit(_runner, static_argnums=(4,))


def _grouped_court_inference(run_one, bank, slots, inputs, slot_count, jax, jnp):
    """Share a policy's weights across up to eight courts, preserving input RNG keys."""
    courts = slots.size
    width = 8
    order = jnp.argsort(slots, stable=True)
    counts = jnp.bincount(slots, length=slot_count)
    starts = jnp.cumsum(counts) - counts
    blocks = (counts + width - 1) // width
    block_starts = jnp.cumsum(blocks) - blocks
    owners = slots[order]
    packed = block_starts[owners] * width + jnp.arange(courts) - starts[owners]

    # Each occupied slot wastes at most width - 1 positions in its last block.
    max_blocks = (courts + min(slot_count, courts) * (width - 1)) // width
    indices = jnp.zeros(max_blocks * width, jnp.int32).at[packed].set(order)
    court_groups = indices.reshape(max_blocks, width)
    weights = jax.tree.map(lambda x: x[slots[court_groups[:, 0]]], bank)
    group_inputs = jax.tree.map(lambda x: x[court_groups], inputs)
    shared_forward = jax.vmap(run_one, in_axes=(None,) + (0,) * len(inputs))
    predictions = jax.vmap(shared_forward)(weights, *group_inputs)
    original_order = jnp.zeros_like(order).at[order].set(packed)
    return jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:])[original_order], predictions)


def _reset_finished_courts(static, state, keys, modes, done, jax, jnp):
    """Keep each finished court's original reset key and roster sampling history."""
    courts = done.size
    limit = min(8, courts)

    def sparse(_):
        indices = jnp.nonzero(done, size=limit, fill_value=courts)[0]
        safe = jnp.minimum(indices, courts - 1)
        previous = jax.tree.map(lambda x: x[safe], state)
        reset = reset_batch_minimal(static, keys[safe], jax, jnp, roster_state=previous, opponent_modes=modes[safe])
        return jax.tree.map(lambda x, y: x.at[indices].set(y, mode="drop"), state, reset)

    def dense(_):
        reset = reset_batch_minimal(static, keys, jax, jnp, roster_state=state, opponent_modes=modes)
        return replace_done_states(state, reset, done, jnp)

    count = jnp.sum(done)
    return jax.lax.cond(
        count == 0, lambda _: state,
        lambda _: jax.lax.cond(count <= limit, sparse, dense, operand=None),
        operand=None,
    )


def build_compiled_frozen_opponent_rollout_runner(
    jax, jnp, spec: ActorCriticSpec, *, game_clock_mode: bool = False, train_opponents: bool = False
):
    step_batch = step_batch_game_clock if game_clock_mode else step_batch_minimal

    def _runner(
        static,
        initial_state,
        params,
        opponent_params_by_candidate,
        initial_opponent_assignment,
        initial_opponent_deterministic_episode,
        opponent_candidate_probs,
        rollout_key,
        horizon: int,
        selector_alpha=0.0,
        selector_eps=0.0,
        selector_multiselect_enabled=False,
        selector_min_play_steps=3,
        single_episode_rollout=False,
        opponent_deterministic_episode_prob=0.0,
        opponent_versions=None,
    ):
        training_ids, opponent_ids = resolve_team_player_ids(static, jax, jnp)
        n_players = int(static.role_encoding.shape[0])
        batch_size = int(initial_state.positions.shape[0])
        opponent_deterministic_episode_prob = jnp.clip(
            jnp.asarray(opponent_deterministic_episode_prob, dtype=jnp.float32),
            0.0,
            1.0,
        )
        candidate_count = int(opponent_candidate_probs.shape[-1])

        def _sample_candidate_opponent_actions(
            opponent_flat_obs,
            opponent_action_mask,
            opponent_intent_context,
            opponent_assignment,
            deterministic_episode,
            ball_holder,
            key,
        ):
            safe_assignment = jnp.clip(opponent_assignment, 0, candidate_count - 1)
            env_keys = jax.random.split(key, batch_size)

            def _run_one(
                candidate_params,
                obs,
                mask,
                intent_index,
                intent_gate,
                state_ball_holder,
                env_key,
                *,
                generate_greedy=not train_opponents,
            ):
                out = run_actor_critic(
                    candidate_params,
                    obs[None, :],
                    mask[None, :, :],
                    spec,
                    env_key,
                    jax,
                    jnp,
                    intent_context={
                        "intent_index": intent_index[None],
                        "intent_gate": intent_gate[None],
                    },
                    ball_holder=state_ball_holder[None],
                    controlled_player_ids=opponent_ids,
                    include_rebound_critic=train_opponents and bool(spec.rebound_critic_enabled),
                    generate_deterministic_actions=generate_greedy,
                )
                if train_opponents:
                    return {name: out[name][0] for name in (
                        "sampled_actions", "deterministic_actions", "selected_log_probs",
                        "action_order", "values", "rebound_values")}
                return out["sampled_actions"][0], out["deterministic_actions"][0]

            inputs = (
                opponent_flat_obs,
                opponent_action_mask,
                opponent_intent_context["intent_index"],
                opponent_intent_context["intent_gate"],
                ball_holder,
                env_keys,
            )
            if train_opponents and batch_size >= 8:
                return _grouped_court_inference(
                    _run_one, opponent_params_by_candidate, safe_assignment, inputs, candidate_count, jax, jnp
                )
            weights = jax.tree.map(lambda leaf: leaf[safe_assignment], opponent_params_by_candidate)
            if not train_opponents and spec.team_action_mode == TEAM_ACTION_MODE_AUTOREGRESSIVE:
                # A deterministic court needs its own greedy autoregressive sequence.
                # When all policy opponents sample, the second decode is unused.
                return jax.lax.cond(
                    jnp.any(deterministic_episode & (opponent_assignment >= 0)),
                    lambda _: jax.vmap(_run_one)(weights, *inputs),
                    lambda _: jax.vmap(partial(_run_one, generate_greedy=False))(weights, *inputs),
                    operand=None,
                )
            return jax.vmap(_run_one)(weights, *inputs)

        def _scan_step(carry, _):
            (
                state,
                key,
                completed_pass_boundary,
                offensive_rebound_boundary,
                opponent_assignment,
                opponent_deterministic_episode,
                rebound_diagnostic_totals,
                rebound_diagnostic_argmax_totals,
                rebound_diagnostic_sampled_totals,
            ) = carry
            (
                key,
                selector_key,
                policy_key,
                opponent_key,
                uniform_opponent_key,
                env_key,
                reset_key,
                opponent_assignment_key,
                opponent_det_key,
            ) = jax.random.split(key, 9)
            active_step = (~state.episode_ended.astype(jnp.bool_))
            flat_obs = build_policy_observation_batch(
                static,
                state,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(getattr(spec, "rebound_target_observation_features", True)),
                multi_possession_features=bool(getattr(spec, "multi_possession_features", False)),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            policy_state, selector_metrics = _maybe_apply_selector_segment_start(
                static,
                state,
                params,
                flat_obs,
                selector_key,
                selector_alpha,
                selector_eps,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )
            policy_state = _where_state(active_step, policy_state, state, jnp)
            selector_metrics = _mask_step_metrics(selector_metrics, active_step, jnp)
            opponent_flat_obs = build_policy_observation_batch_with_role_flag(
                static,
                policy_state,
                build_opponent_role_flags_batch(static, policy_state, jnp),
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(
                    getattr(spec, "rebound_target_observation_features", True)
                ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            policy_intent_context = build_policy_intent_context_batch(static, policy_state, jnp)
            opponent_intent_context = build_policy_intent_context_batch_with_role_flag(
                static,
                policy_state,
                build_opponent_role_flags_batch(static, policy_state, jnp),
                jnp,
            )
            full_action_mask = build_action_masks_batch(static, policy_state, jnp)
            training_action_mask = full_action_mask[:, training_ids, :]
            opponent_action_mask = full_action_mask[:, opponent_ids, :]

            policy_out = run_actor_critic(
                params,
                flat_obs,
                training_action_mask,
                spec,
                policy_key,
                jax,
                jnp,
                intent_context=policy_intent_context,
                include_rebound_critic=bool(spec.rebound_critic_enabled),
                ball_holder=policy_state.ball_holder,
                controlled_player_ids=training_ids,
                generate_deterministic_actions=False,
            )
            opponent_out = _sample_candidate_opponent_actions(
                opponent_flat_obs, opponent_action_mask, opponent_intent_context,
                opponent_assignment, opponent_deterministic_episode, policy_state.ball_holder, opponent_key,
            )
            if train_opponents:
                sampled_candidate_actions = opponent_out["sampled_actions"]
                deterministic_candidate_actions = opponent_out["deterministic_actions"]
            else:
                sampled_candidate_actions, deterministic_candidate_actions = opponent_out
            uniform_opponent_actions = sample_uniform_legal_actions_jax(
                opponent_action_mask,
                uniform_opponent_key,
                jax,
                jnp,
            )
            candidate_actions = jnp.where(
                opponent_deterministic_episode[:, None],
                deterministic_candidate_actions,
                sampled_candidate_actions,
            )
            opponent_actions = jnp.where(
                (opponent_assignment >= 0)[:, None],
                candidate_actions,
                uniform_opponent_actions,
            )
            full_actions = assemble_full_actions_jax(
                policy_out["sampled_actions"],
                opponent_actions,
                training_ids,
                opponent_ids,
                n_players,
                jnp,
            )
            env_keys = jax.random.split(env_key, initial_state.positions.shape[0])
            env_out = step_batch(
                static,
                policy_state,
                full_actions,
                env_keys,
                jax,
                jnp,
            )
            def learner_truncation(_):
                return _truncation_bootstrap_values(
                    static, env_out.state, env_out.truncated, params, spec,
                    game_clock_mode=game_clock_mode, jnp=jnp,
                )

            def zero_bootstrap(_):
                return jnp.zeros_like(env_out.truncated, dtype=jnp.float32)

            if game_clock_mode:
                truncation_bootstrap_values = jax.lax.cond(
                    jnp.any(env_out.truncated), learner_truncation, zero_bootstrap, operand=None
                )
            else:
                truncation_bootstrap_values = learner_truncation(None)
            game_clock_metrics = _game_clock_transition_metrics(
                static,
                policy_state,
                env_out,
                active_step,
                game_clock_mode=game_clock_mode,
                jnp=jnp,
            )
            reset_keys = jax.random.split(reset_key, initial_state.positions.shape[0])
            next_opponent_deterministic_episode_sample = jax.random.bernoulli(
                opponent_det_key,
                opponent_deterministic_episode_prob,
                (batch_size,),
            )
            reset_done = env_out.done & (~jnp.asarray(single_episode_rollout).astype(jnp.bool_))
            next_state = _reset_finished_courts(
                static, env_out.state, reset_keys, next_opponent_deterministic_episode_sample,
                reset_done, jax, jnp,
            )
            # PFSP distributions are conditional on the mode pinned for the
            # NEXT game. A one-dimensional legacy distribution is unchanged.
            sampled_assignment = sample_pinned_opponent_assignment(
                opponent_candidate_probs, next_opponent_deterministic_episode_sample,
                opponent_assignment_key, jax, jnp,
            )
            (
                next_opponent_assignment,
                next_opponent_deterministic_episode,
            ) = update_pinned_opponent_episode_state(
                opponent_assignment,
                opponent_deterministic_episode,
                reset_done,
                sampled_assignment,
                next_opponent_deterministic_episode_sample,
                jnp,
            )
            aggregated_reward = build_aggregated_reward_batch(static, env_out.rewards, jnp)
            shot_metrics = _build_shot_type_transition_metrics(static, env_out, jnp)
            turnover_metrics = _build_turnover_transition_metrics(static, env_out, jnp)
            skill_calibration_metrics = _build_skill_calibration_transition_metrics(
                static, policy_state, env_out, jnp
            )
            shot_metrics = _mask_step_metrics(shot_metrics, active_step, jnp)
            rebound_metrics = _mask_rebound_transition_metrics(
                _build_rebound_transition_metrics(env_out, jnp),
                active_step,
                jnp,
            )
            rebound_auxiliary = _build_rebound_auxiliary_transition(
                static,
                env_out,
                training_ids,
                policy_out,
                active_step,
                jnp,
            )
            rebound_counterfactual = _build_rebound_counterfactual_transition(
                env_out,
                training_ids,
                active_step,
                jnp,
            )
            turnover_metrics = _mask_step_metrics(turnover_metrics, active_step, jnp)
            skill_calibration_metrics = _mask_step_metrics(
                skill_calibration_metrics, active_step, jnp
            )
            intent_metrics = _mask_step_metrics(
                _build_intent_transition_metrics(policy_state),
                active_step,
                jnp,
            )
            masked_reward = jnp.where(active_step, aggregated_reward, jnp.zeros_like(aggregated_reward))
            masked_done = jnp.where(
                active_step,
                env_out.done.astype(jnp.int8),
                jnp.zeros_like(env_out.done.astype(jnp.int8)),
            )
            transition = TrajectoryBatch(
                roster_diagnostics=roster_transition(static, policy_state, next_state, reset_done, next_opponent_deterministic_episode_sample, active_step, jnp),
                shot_defense_diagnostics=build_shot_defense_diagnostics(static, env_out, active_step, jnp),
                pressure_diagnostics=build_pressure_diagnostics(static, policy_state, active_step, jnp),
                **_terminal_scoring_diagnostics(static, env_out.state, jnp),
                terminal_learner_win_score=_terminal_learner_win_score(static, env_out.state, jnp),
                active_mask=active_step.astype(jnp.float32),
                episode_start=(active_step & (policy_state.step_count == 0)).astype(jnp.int8),
                flat_obs=flat_obs,
                policy_intent_index=policy_intent_context["intent_index"],
                policy_intent_gate=policy_intent_context["intent_gate"],
                training_role=build_training_role_flags_batch(
                    static, policy_state, jnp
                ),
                action_mask=training_action_mask,
                actions=policy_out["sampled_actions"],
                action_order=policy_out["action_order"],
                full_actions=full_actions,
                opponent_assignment=jnp.where(
                    active_step,
                    opponent_assignment,
                    jnp.asarray(-1, dtype=jnp.int32),
                ),
                opponent_deterministic_episode=jnp.where(
                    active_step,
                    opponent_deterministic_episode.astype(jnp.float32),
                    0.0,
                ),
                selected_log_probs=policy_out["selected_log_probs"],
                **rebound_auxiliary,
                **rebound_counterfactual,
                values=policy_out["values"],
                rewards=masked_reward,
                dones=masked_done,
                truncated=jnp.where(
                    active_step, env_out.truncated.astype(jnp.int8), 0
                ),
                truncation_reason=jnp.where(
                    active_step, env_out.truncation_reason.astype(jnp.int32), 0
                ),
                truncation_bootstrap_values=jnp.where(
                    active_step, truncation_bootstrap_values, 0.0
                ),
                game_rewards=jnp.where(
                    active_step,
                    jnp.sum(
                        env_out.game_reward * static.training_player_mask[None, :],
                        axis=1,
                    ),
                    0.0,
                ),
                winner_rewards=jnp.where(
                    active_step,
                    jnp.sum(
                        env_out.winner_reward * static.training_player_mask[None, :],
                        axis=1,
                    ),
                    0.0,
                ),
                auxiliary_rewards=jnp.where(
                    active_step,
                    jnp.sum(
                        env_out.auxiliary_reward * static.training_player_mask[None, :],
                        axis=1,
                    ),
                    0.0,
                ),
                team_a_score_delta=jnp.where(active_step, env_out.team_a_score_delta, 0.0),
                team_b_score_delta=jnp.where(active_step, env_out.team_b_score_delta, 0.0),
                phi_r_shape=jnp.where(active_step, env_out.phi_r_shape.astype(jnp.float32), 0.0),
                phi_prev=jnp.where(active_step, env_out.phi_prev.astype(jnp.float32), 0.0),
                phi_next=jnp.where(active_step, env_out.phi_next.astype(jnp.float32), 0.0),
                phi_beta=jnp.where(active_step, env_out.phi_beta.astype(jnp.float32), 0.0),
                **_build_spatial_step_metrics(static, policy_state, active_step, jnp),
                pass_attempts=jnp.where(active_step, env_out.pass_attempt.astype(jnp.int8), 0),
                completed_passes=jnp.where(active_step, env_out.completed_pass.astype(jnp.int8), 0),
                assists=jnp.where(active_step, env_out.assist.astype(jnp.int8), 0),
                turnovers=jnp.where(active_step, env_out.turnover.astype(jnp.int8), 0),
                **skill_calibration_metrics,
                clearance_events=jnp.where(active_step, env_out.clearance_event.astype(jnp.int8), 0),
                clearance_elapsed_steps=jnp.where(
                    active_step,
                    env_out.clearance_elapsed_steps.astype(jnp.int32),
                    0,
                ),
                turnovers_before_clearance=jnp.where(
                    active_step,
                    env_out.turnover_before_clearance.astype(jnp.int8),
                    0,
                ),
                check_opportunities=jnp.where(active_step, env_out.check_opportunity.astype(jnp.int8), 0),
                check_setup_opportunities=jnp.where(active_step, env_out.check_setup_opportunity.astype(jnp.int8), 0),
                check_setup_steps=jnp.where(active_step, env_out.check_setup_step.astype(jnp.int8), 0),
                check_pickups=jnp.where(active_step, env_out.check_pickup.astype(jnp.int8), 0),
                **_build_check_transition_metrics(static, env_out, active_step, jnp),
                check_violations=jnp.where(active_step, env_out.check_violation.astype(jnp.int8), 0),
                check_space_offense_violations=jnp.where(active_step, env_out.check_space_offense_violation.astype(jnp.int8), 0),
                check_space_defense_violations=jnp.where(active_step, env_out.check_space_defense_violation.astype(jnp.int8), 0),
                check_space_double_violations=jnp.where(active_step, env_out.check_space_double_violation.astype(jnp.int8), 0),
                check_space_random_resolutions=jnp.where(active_step, env_out.check_space_random_resolution.astype(jnp.int8), 0),
                check_pickup_steps=jnp.where(active_step, env_out.check_pickup_steps.astype(jnp.int32), 0),
                possession_ended=jnp.where(
                    active_step,
                    env_out.possession_ended.astype(jnp.int8),
                    0,
                ),
                completed_possession_live_steps=jnp.where(
                    active_step,
                    env_out.completed_possession_live_steps.astype(jnp.int32),
                    0,
                ),
                completed_possession_game_clock_seconds=jnp.where(
                    active_step,
                    env_out.completed_possession_game_clock_seconds.astype(jnp.int32),
                    0,
                ),
                elapsed_game_clock_seconds=jnp.where(
                    active_step,
                    (
                        env_out.state.elapsed_game_clock_seconds
                        - policy_state.elapsed_game_clock_seconds
                    ).astype(jnp.int32),
                    0,
                ),
                **game_clock_metrics,
                **turnover_metrics,
                **shot_metrics,
                **rebound_metrics,
                **intent_metrics,
                **selector_metrics,
                offensive_three_seconds=jnp.where(
                    active_step,
                    env_out.offensive_three_seconds.astype(jnp.int8),
                    0,
                ),
                defensive_lane_violations=jnp.where(
                    active_step,
                    env_out.defensive_lane_violation.astype(jnp.int8),
                    0,
                ),
                terminal_episode_steps=jnp.where(
                    active_step,
                    env_out.terminal_episode_steps.astype(jnp.int32),
                    0,
                ),
                offense_score_delta=jnp.where(
                    active_step,
                    (env_out.state.offense_score - policy_state.offense_score).astype(jnp.float32),
                    0.0,
                ),
                defense_score_delta=jnp.where(
                    active_step,
                    (env_out.state.defense_score - policy_state.defense_score).astype(jnp.float32),
                    0.0,
                ),
            )
            if train_opponents:
                opponent_static = static._replace(training_player_mask=1 - static.training_player_mask, training_role_flag=-static.training_role_flag)
                opponent_rebound = _build_rebound_auxiliary_transition(
                    opponent_static, env_out, opponent_ids, opponent_out, active_step, jnp)
                opponent_counterfactual = _build_rebound_counterfactual_transition(
                    env_out, opponent_ids, active_step, jnp)

                def opponent_truncation_values(_):
                    def one_court(weights, state, truncated):
                        return _truncation_bootstrap_values(
                            opponent_static, jax.tree.map(lambda x: x[None], state), truncated[None],
                            weights, spec, game_clock_mode=game_clock_mode, jnp=jnp,
                        )[0]

                    weights = jax.tree.map(lambda x: x[jnp.maximum(opponent_assignment, 0)], opponent_params_by_candidate)
                    return jax.vmap(one_court)(weights, env_out.state, env_out.truncated)

                opponent_truncation = jax.lax.cond(
                    jnp.any(env_out.truncated), opponent_truncation_values, zero_bootstrap, operand=None
                ) if game_clock_mode else zero_bootstrap(None)
                transition = transition._replace(
                    opponent_behavior_version=jnp.take(opponent_versions, jnp.maximum(opponent_assignment, 0)),
                    opponent_training={
                    "flat_obs": opponent_flat_obs,
                    "policy_intent_index": opponent_intent_context["intent_index"],
                    "policy_intent_gate": opponent_intent_context["intent_gate"],
                    "training_role": build_opponent_role_flags_batch(static, policy_state, jnp),
                    "action_mask": opponent_action_mask,
                    "actions": opponent_out["sampled_actions"],
                    "action_order": opponent_out["action_order"],
                    "selected_log_probs": opponent_out["selected_log_probs"],
                    "values": opponent_out["values"],
                    "rewards": jnp.where(active_step, build_aggregated_reward_batch(opponent_static, env_out.rewards, jnp), 0.),
                    "truncation_bootstrap_values": jnp.where(active_step, opponent_truncation, 0.),
                    **opponent_rebound, **opponent_counterfactual,
                })
            next_completed_pass_boundary = (
                active_step
                & env_out.completed_pass.astype(jnp.bool_)
                & (~env_out.done.astype(jnp.bool_))
            )
            next_offensive_rebound_boundary = (
                active_step
                & env_out.offensive_rebound.astype(jnp.bool_)
                & (~env_out.done.astype(jnp.bool_))
            )
            next_rebound_diagnostic_totals = _accumulate_rebound_diagnostic_totals(
                rebound_diagnostic_totals,
                env_out.rebound_diagnostics,
                active_step,
                jnp,
            )
            next_rebound_diagnostic_argmax_totals = _accumulate_rebound_diagnostic_totals(
                rebound_diagnostic_argmax_totals,
                env_out.rebound_diagnostics,
                active_step & opponent_deterministic_episode,
                jnp,
            )
            next_rebound_diagnostic_sampled_totals = _accumulate_rebound_diagnostic_totals(
                rebound_diagnostic_sampled_totals,
                env_out.rebound_diagnostics,
                active_step & (~opponent_deterministic_episode),
                jnp,
            )
            return (
                next_state,
                key,
                next_completed_pass_boundary,
                next_offensive_rebound_boundary,
                next_opponent_assignment,
                next_opponent_deterministic_episode,
                next_rebound_diagnostic_totals,
                next_rebound_diagnostic_argmax_totals,
                next_rebound_diagnostic_sampled_totals,
            ), transition

        scan_key = rollout_key
        initial_completed_pass_boundary = jnp.zeros(
            (batch_size,),
            dtype=jnp.bool_,
        )
        initial_offensive_rebound_boundary = jnp.zeros_like(
            initial_completed_pass_boundary
        )
        initial_rebound_diagnostic_totals = zero_rebound_diagnostic_totals_like(
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp,
        )
        initial_rebound_diagnostic_argmax_totals = zero_rebound_diagnostic_totals_like(
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp,
        )
        initial_rebound_diagnostic_sampled_totals = zero_rebound_diagnostic_totals_like(
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp,
        )
        (
            final_state,
            _,
            _,
            _,
            final_opponent_assignment,
            final_opponent_deterministic_episode,
            rebound_diagnostic_totals,
            rebound_diagnostic_argmax_totals,
            rebound_diagnostic_sampled_totals,
        ), trajectory = jax.lax.scan(
            _scan_step,
            (
                initial_state,
                scan_key,
                initial_completed_pass_boundary,
                initial_offensive_rebound_boundary,
                initial_opponent_assignment,
                initial_opponent_deterministic_episode,
                initial_rebound_diagnostic_totals,
                initial_rebound_diagnostic_argmax_totals,
                initial_rebound_diagnostic_sampled_totals,
            ),
            xs=None,
            length=int(horizon),
        )
        final_flat_obs = build_policy_observation_batch(
            static,
            final_state,
            jnp,
            model_type=spec.model_type,
            rebound_win_prob_features=bool(spec.rebound_win_prob_features),
            rebound_target_observation_features=bool(
                getattr(spec, "rebound_target_observation_features", True)
            ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
        final_intent_context = build_policy_intent_context_batch(static, final_state, jnp)
        final_action_mask = build_action_masks_batch(static, final_state, jnp)[:, training_ids, :]
        final_forward = actor_critic_forward(
            params,
            final_flat_obs,
            spec,
            jnp,
            intent_context=final_intent_context,
        )
        bootstrap_values = final_forward["values"]
        final_selector_values = _compute_final_selector_values(
            params,
            final_flat_obs,
            spec,
            jnp,
        )
        opponent_bootstrap = None
        if train_opponents:
            opponent_static = static._replace(training_player_mask=1 - static.training_player_mask, training_role_flag=-static.training_role_flag)
            opponent_bootstrap = jax.vmap(lambda weights, one_state:
                _truncation_bootstrap_values(
                    opponent_static, jax.tree_util.tree_map(lambda x: x[None], one_state),
                    jnp.ones((1,), dtype=jnp.bool_), weights, spec,
                    game_clock_mode=True, jnp=jnp)[0]
            )(jax.tree_util.tree_map(lambda x: x[jnp.maximum(final_opponent_assignment, 0)], opponent_params_by_candidate), final_state)
        return RolloutOutput(
            trajectory=trajectory,
            opponent_bootstrap_values=opponent_bootstrap,
            final_state=final_state,
            bootstrap_values=bootstrap_values,
            final_selector_values=final_selector_values,
            final_flat_obs=final_flat_obs,
            final_action_mask=final_action_mask,
            final_opponent_assignment=final_opponent_assignment,
            final_opponent_deterministic_episode=final_opponent_deterministic_episode,
            rebound_diagnostic_totals=rebound_diagnostic_totals,
            rebound_diagnostic_argmax_totals=rebound_diagnostic_argmax_totals,
            rebound_diagnostic_sampled_totals=rebound_diagnostic_sampled_totals,
        )

    return jax.jit(_runner, static_argnums=(8,))


def build_compiled_grouped_opponent_rollout_runner(
    jax, jnp, spec: ActorCriticSpec, *, game_clock_mode: bool = False
):
    step_batch = step_batch_game_clock if game_clock_mode else step_batch_minimal

    def _runner(
        static,
        initial_state,
        params,
        opponent_params_by_group,
        rollout_key,
        horizon: int,
        opponent_group_count: int,
        selector_alpha=0.0,
        selector_eps=0.0,
        selector_multiselect_enabled=False,
        selector_min_play_steps=3,
        single_episode_rollout=False,
        opponent_deterministic_episode_prob=0.0,
    ):
        training_ids, opponent_ids = resolve_team_player_ids(static, jax, jnp)
        n_players = int(static.role_encoding.shape[0])
        group_count = int(opponent_group_count)
        batch_size = int(initial_state.positions.shape[0])
        group_size = batch_size // group_count
        group_assignment = jnp.repeat(
            jnp.arange(group_count, dtype=jnp.int32),
            group_size,
        )
        opponent_deterministic_episode_prob = jnp.clip(
            jnp.asarray(opponent_deterministic_episode_prob, dtype=jnp.float32),
            0.0,
            1.0,
        )

        def _sample_grouped_opponent_actions(
            opponent_flat_obs,
            opponent_action_mask,
            opponent_intent_context,
            ball_holder,
            key,
        ):
            grouped_obs = opponent_flat_obs.reshape(
                group_count,
                group_size,
                int(opponent_flat_obs.shape[-1]),
            )
            grouped_mask = opponent_action_mask.reshape(
                group_count,
                group_size,
                int(opponent_action_mask.shape[-2]),
                int(opponent_action_mask.shape[-1]),
            )
            grouped_intent_context = {
                name: value.reshape(group_count, group_size)
                for name, value in opponent_intent_context.items()
            }
            grouped_ball_holder = ball_holder.reshape(group_count, group_size)
            group_keys = jax.random.split(key, group_count)

            def _run_group(
                group_params,
                group_obs,
                group_mask,
                group_intent_context,
                group_ball_holder,
                group_key,
            ):
                group_out = run_actor_critic(
                    group_params,
                    group_obs,
                    group_mask,
                    spec,
                    group_key,
                    jax,
                    jnp,
                    intent_context=group_intent_context,
                    ball_holder=group_ball_holder,
                    controlled_player_ids=opponent_ids,
                )
                return group_out["sampled_actions"], group_out["deterministic_actions"]

            grouped_sampled_actions, grouped_deterministic_actions = jax.vmap(_run_group)(
                opponent_params_by_group,
                grouped_obs,
                grouped_mask,
                grouped_intent_context,
                grouped_ball_holder,
                group_keys,
            )
            return (
                grouped_sampled_actions.reshape(
                    batch_size,
                    int(spec.training_player_count),
                ),
                grouped_deterministic_actions.reshape(
                    batch_size,
                    int(spec.training_player_count),
                ),
        )

        def _scan_step(carry, _):
            (
                state,
                key,
                completed_pass_boundary,
                offensive_rebound_boundary,
                opponent_deterministic_episode,
                rebound_diagnostic_totals,
                rebound_diagnostic_argmax_totals,
                rebound_diagnostic_sampled_totals,
            ) = carry
            key, selector_key, policy_key, opponent_key, env_key, reset_key, opponent_det_key = jax.random.split(key, 7)
            active_step = (~state.episode_ended.astype(jnp.bool_))
            flat_obs = build_policy_observation_batch(
                static,
                state,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(getattr(spec, "rebound_target_observation_features", True)),
                multi_possession_features=bool(getattr(spec, "multi_possession_features", False)),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            policy_state, selector_metrics = _maybe_apply_selector_segment_start(
                static,
                state,
                params,
                flat_obs,
                selector_key,
                selector_alpha,
                selector_eps,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )
            policy_state = _where_state(active_step, policy_state, state, jnp)
            selector_metrics = _mask_step_metrics(selector_metrics, active_step, jnp)
            opponent_flat_obs = build_policy_observation_batch_with_role_flag(
                static,
                policy_state,
                build_opponent_role_flags_batch(static, policy_state, jnp),
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(getattr(spec, "rebound_target_observation_features", True)),
                multi_possession_features=bool(getattr(spec, "multi_possession_features", False)),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            policy_intent_context = build_policy_intent_context_batch(static, policy_state, jnp)
            opponent_intent_context = build_policy_intent_context_batch_with_role_flag(
                static,
                policy_state,
                build_opponent_role_flags_batch(static, policy_state, jnp),
                jnp,
            )
            full_action_mask = build_action_masks_batch(static, policy_state, jnp)
            training_action_mask = full_action_mask[:, training_ids, :]
            opponent_action_mask = full_action_mask[:, opponent_ids, :]

            policy_out = run_actor_critic(
                params,
                flat_obs,
                training_action_mask,
                spec,
                policy_key,
                jax,
                jnp,
                intent_context=policy_intent_context,
                include_rebound_critic=bool(spec.rebound_critic_enabled),
                ball_holder=policy_state.ball_holder,
                controlled_player_ids=training_ids,
                generate_deterministic_actions=False,
            )
            sampled_opponent_actions, deterministic_opponent_actions = _sample_grouped_opponent_actions(
                opponent_flat_obs,
                opponent_action_mask,
                opponent_intent_context,
                policy_state.ball_holder,
                opponent_key,
            )
            opponent_actions = jnp.where(
                opponent_deterministic_episode[:, None],
                deterministic_opponent_actions,
                sampled_opponent_actions,
            )
            full_actions = assemble_full_actions_jax(
                policy_out["sampled_actions"],
                opponent_actions,
                training_ids,
                opponent_ids,
                n_players,
                jnp,
            )
            env_keys = jax.random.split(env_key, initial_state.positions.shape[0])
            env_out = step_batch(
                static,
                policy_state,
                full_actions,
                env_keys,
                jax,
                jnp,
            )
            truncation_bootstrap_values = _truncation_bootstrap_values(
                static,
                env_out.state,
                env_out.truncated,
                params,
                spec,
                game_clock_mode=game_clock_mode,
                jnp=jnp,
            )
            game_clock_metrics = _game_clock_transition_metrics(
                static,
                policy_state,
                env_out,
                active_step,
                game_clock_mode=game_clock_mode,
                jnp=jnp,
            )
            reset_keys = jax.random.split(reset_key, initial_state.positions.shape[0])
            next_opponent_deterministic_episode_sample = jax.random.bernoulli(
                opponent_det_key,
                opponent_deterministic_episode_prob,
                (batch_size,),
            )
            reset_state = reset_batch_minimal(static, reset_keys, jax, jnp, roster_state=env_out.state, opponent_modes=next_opponent_deterministic_episode_sample)
            reset_done = env_out.done & (~jnp.asarray(single_episode_rollout).astype(jnp.bool_))
            next_state = replace_done_states(env_out.state, reset_state, reset_done, jnp)
            next_opponent_deterministic_episode = jnp.where(
                reset_done,
                next_opponent_deterministic_episode_sample,
                opponent_deterministic_episode,
            )
            aggregated_reward = build_aggregated_reward_batch(static, env_out.rewards, jnp)
            shot_metrics = _build_shot_type_transition_metrics(static, env_out, jnp)
            turnover_metrics = _build_turnover_transition_metrics(static, env_out, jnp)
            skill_calibration_metrics = _build_skill_calibration_transition_metrics(
                static, policy_state, env_out, jnp
            )
            shot_metrics = _mask_step_metrics(shot_metrics, active_step, jnp)
            rebound_auxiliary = _build_rebound_auxiliary_transition(
                static,
                env_out,
                training_ids,
                policy_out,
                active_step,
                jnp,
            )
            rebound_counterfactual = _build_rebound_counterfactual_transition(
                env_out,
                training_ids,
                active_step,
                jnp,
            )
            rebound_metrics = _mask_rebound_transition_metrics(
                _build_rebound_transition_metrics(env_out, jnp),
                active_step,
                jnp,
            )
            turnover_metrics = _mask_step_metrics(turnover_metrics, active_step, jnp)
            skill_calibration_metrics = _mask_step_metrics(
                skill_calibration_metrics, active_step, jnp
            )
            intent_metrics = _mask_step_metrics(
                _build_intent_transition_metrics(policy_state),
                active_step,
                jnp,
            )
            masked_reward = jnp.where(active_step, aggregated_reward, jnp.zeros_like(aggregated_reward))
            masked_done = jnp.where(
                active_step,
                env_out.done.astype(jnp.int8),
                jnp.zeros_like(env_out.done.astype(jnp.int8)),
            )
            transition = TrajectoryBatch(
                roster_diagnostics=roster_transition(static, policy_state, reset_state, reset_done, next_opponent_deterministic_episode_sample, active_step, jnp),
                shot_defense_diagnostics=build_shot_defense_diagnostics(static, env_out, active_step, jnp),
                pressure_diagnostics=build_pressure_diagnostics(static, policy_state, active_step, jnp),
                **_terminal_scoring_diagnostics(static, env_out.state, jnp),
                terminal_learner_win_score=_terminal_learner_win_score(static, env_out.state, jnp),
                active_mask=active_step.astype(jnp.float32),
                episode_start=(active_step & (policy_state.step_count == 0)).astype(jnp.int8),
                flat_obs=flat_obs,
                policy_intent_index=policy_intent_context["intent_index"],
                policy_intent_gate=policy_intent_context["intent_gate"],
                training_role=build_training_role_flags_batch(
                    static, policy_state, jnp
                ),
                action_mask=training_action_mask,
                actions=policy_out["sampled_actions"],
                action_order=policy_out["action_order"],
                full_actions=full_actions,
                opponent_assignment=group_assignment,
                opponent_deterministic_episode=jnp.where(
                    active_step,
                    opponent_deterministic_episode.astype(jnp.float32),
                    0.0,
                ),
                **rebound_auxiliary,
                **rebound_counterfactual,
                selected_log_probs=policy_out["selected_log_probs"],
                values=policy_out["values"],
                rewards=masked_reward,
                dones=masked_done,
                truncated=jnp.where(
                    active_step, env_out.truncated.astype(jnp.int8), 0
                ),
                truncation_reason=jnp.where(
                    active_step, env_out.truncation_reason.astype(jnp.int32), 0
                ),
                truncation_bootstrap_values=jnp.where(
                    active_step, truncation_bootstrap_values, 0.0
                ),
                game_rewards=jnp.where(
                    active_step,
                    jnp.sum(
                        env_out.game_reward * static.training_player_mask[None, :],
                        axis=1,
                    ),
                    0.0,
                ),
                winner_rewards=jnp.where(
                    active_step,
                    jnp.sum(
                        env_out.winner_reward * static.training_player_mask[None, :],
                        axis=1,
                    ),
                    0.0,
                ),
                auxiliary_rewards=jnp.where(
                    active_step,
                    jnp.sum(
                        env_out.auxiliary_reward * static.training_player_mask[None, :],
                        axis=1,
                    ),
                    0.0,
                ),
                team_a_score_delta=jnp.where(active_step, env_out.team_a_score_delta, 0.0),
                team_b_score_delta=jnp.where(active_step, env_out.team_b_score_delta, 0.0),
                phi_r_shape=jnp.where(active_step, env_out.phi_r_shape.astype(jnp.float32), 0.0),
                phi_prev=jnp.where(active_step, env_out.phi_prev.astype(jnp.float32), 0.0),
                phi_next=jnp.where(active_step, env_out.phi_next.astype(jnp.float32), 0.0),
                phi_beta=jnp.where(active_step, env_out.phi_beta.astype(jnp.float32), 0.0),
                **_build_spatial_step_metrics(static, policy_state, active_step, jnp),
                pass_attempts=jnp.where(active_step, env_out.pass_attempt.astype(jnp.int8), 0),
                completed_passes=jnp.where(active_step, env_out.completed_pass.astype(jnp.int8), 0),
                assists=jnp.where(active_step, env_out.assist.astype(jnp.int8), 0),
                turnovers=jnp.where(active_step, env_out.turnover.astype(jnp.int8), 0),
                **skill_calibration_metrics,
                clearance_events=jnp.where(active_step, env_out.clearance_event.astype(jnp.int8), 0),
                clearance_elapsed_steps=jnp.where(
                    active_step,
                    env_out.clearance_elapsed_steps.astype(jnp.int32),
                    0,
                ),
                turnovers_before_clearance=jnp.where(
                    active_step,
                    env_out.turnover_before_clearance.astype(jnp.int8),
                    0,
                ),
                check_opportunities=jnp.where(active_step, env_out.check_opportunity.astype(jnp.int8), 0),
                check_setup_opportunities=jnp.where(active_step, env_out.check_setup_opportunity.astype(jnp.int8), 0),
                check_setup_steps=jnp.where(active_step, env_out.check_setup_step.astype(jnp.int8), 0),
                check_pickups=jnp.where(active_step, env_out.check_pickup.astype(jnp.int8), 0),
                **_build_check_transition_metrics(static, env_out, active_step, jnp),
                check_violations=jnp.where(active_step, env_out.check_violation.astype(jnp.int8), 0),
                check_space_offense_violations=jnp.where(active_step, env_out.check_space_offense_violation.astype(jnp.int8), 0),
                check_space_defense_violations=jnp.where(active_step, env_out.check_space_defense_violation.astype(jnp.int8), 0),
                check_space_double_violations=jnp.where(active_step, env_out.check_space_double_violation.astype(jnp.int8), 0),
                check_space_random_resolutions=jnp.where(active_step, env_out.check_space_random_resolution.astype(jnp.int8), 0),
                check_pickup_steps=jnp.where(active_step, env_out.check_pickup_steps.astype(jnp.int32), 0),
                possession_ended=jnp.where(
                    active_step,
                    env_out.possession_ended.astype(jnp.int8),
                    0,
                ),
                completed_possession_live_steps=jnp.where(
                    active_step,
                    env_out.completed_possession_live_steps.astype(jnp.int32),
                    0,
                ),
                completed_possession_game_clock_seconds=jnp.where(
                    active_step,
                    env_out.completed_possession_game_clock_seconds.astype(jnp.int32),
                    0,
                ),
                elapsed_game_clock_seconds=jnp.where(
                    active_step,
                    (
                        env_out.state.elapsed_game_clock_seconds
                        - policy_state.elapsed_game_clock_seconds
                    ).astype(jnp.int32),
                    0,
                ),
                **game_clock_metrics,
                **turnover_metrics,
                **shot_metrics,
                **rebound_metrics,
                **intent_metrics,
                **selector_metrics,
                offensive_three_seconds=jnp.where(
                    active_step,
                    env_out.offensive_three_seconds.astype(jnp.int8),
                    0,
                ),
                defensive_lane_violations=jnp.where(
                    active_step,
                    env_out.defensive_lane_violation.astype(jnp.int8),
                    0,
                ),
                terminal_episode_steps=jnp.where(
                    active_step,
                    env_out.terminal_episode_steps.astype(jnp.int32),
                    0,
                ),
                offense_score_delta=jnp.where(
                    active_step,
                    (env_out.state.offense_score - policy_state.offense_score).astype(jnp.float32),
                    0.0,
                ),
                defense_score_delta=jnp.where(
                    active_step,
                    (env_out.state.defense_score - policy_state.defense_score).astype(jnp.float32),
                    0.0,
                ),
            )
            next_completed_pass_boundary = (
                active_step
                & env_out.completed_pass.astype(jnp.bool_)
                & (~env_out.done.astype(jnp.bool_))
            )
            next_offensive_rebound_boundary = (
                active_step
                & env_out.offensive_rebound.astype(jnp.bool_)
                & (~env_out.done.astype(jnp.bool_))
            )
            next_rebound_diagnostic_totals = _accumulate_rebound_diagnostic_totals(
                rebound_diagnostic_totals,
                env_out.rebound_diagnostics,
                active_step,
                jnp,
            )
            next_rebound_diagnostic_argmax_totals = _accumulate_rebound_diagnostic_totals(
                rebound_diagnostic_argmax_totals,
                env_out.rebound_diagnostics,
                active_step & opponent_deterministic_episode,
                jnp,
            )
            next_rebound_diagnostic_sampled_totals = _accumulate_rebound_diagnostic_totals(
                rebound_diagnostic_sampled_totals,
                env_out.rebound_diagnostics,
                active_step & (~opponent_deterministic_episode),
                jnp,
            )
            return (
                next_state,
                key,
                next_completed_pass_boundary,
                next_offensive_rebound_boundary,
                next_opponent_deterministic_episode,
                next_rebound_diagnostic_totals,
                next_rebound_diagnostic_argmax_totals,
                next_rebound_diagnostic_sampled_totals,
            ), transition

        scan_key, opponent_det_init_key = jax.random.split(rollout_key)
        initial_completed_pass_boundary = jnp.zeros(
            (batch_size,),
            dtype=jnp.bool_,
        )
        initial_offensive_rebound_boundary = jnp.zeros_like(
            initial_completed_pass_boundary
        )
        initial_opponent_deterministic_episode = jax.random.bernoulli(
            opponent_det_init_key,
            opponent_deterministic_episode_prob,
            (batch_size,),
        )
        initial_rebound_diagnostic_totals = zero_rebound_diagnostic_totals_like(
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp,
        )
        initial_rebound_diagnostic_argmax_totals = zero_rebound_diagnostic_totals_like(
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp,
        )
        initial_rebound_diagnostic_sampled_totals = zero_rebound_diagnostic_totals_like(
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp,
        )
        (
            final_state,
            _,
            _,
            _,
            final_opponent_deterministic_episode,
            rebound_diagnostic_totals,
            rebound_diagnostic_argmax_totals,
            rebound_diagnostic_sampled_totals,
        ), trajectory = jax.lax.scan(
            _scan_step,
            (
                initial_state,
                scan_key,
                initial_completed_pass_boundary,
                initial_offensive_rebound_boundary,
                initial_opponent_deterministic_episode,
                initial_rebound_diagnostic_totals,
                initial_rebound_diagnostic_argmax_totals,
                initial_rebound_diagnostic_sampled_totals,
            ),
            xs=None,
            length=int(horizon),
        )
        final_flat_obs = build_policy_observation_batch(
            static,
            final_state,
            jnp,
            model_type=spec.model_type,
            rebound_win_prob_features=bool(spec.rebound_win_prob_features),
            rebound_target_observation_features=bool(getattr(spec, "rebound_target_observation_features", True)),
                multi_possession_features=bool(getattr(spec, "multi_possession_features", False)),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
        final_intent_context = build_policy_intent_context_batch(static, final_state, jnp)
        final_action_mask = build_action_masks_batch(static, final_state, jnp)[:, training_ids, :]
        final_forward = actor_critic_forward(
            params,
            final_flat_obs,
            spec,
            jnp,
            intent_context=final_intent_context,
        )
        bootstrap_values = final_forward["values"]
        final_selector_values = _compute_final_selector_values(
            params,
            final_flat_obs,
            spec,
            jnp,
        )
        return RolloutOutput(
            trajectory=trajectory,
            final_state=final_state,
            bootstrap_values=bootstrap_values,
            final_selector_values=final_selector_values,
            final_flat_obs=final_flat_obs,
            final_action_mask=final_action_mask,
            final_opponent_assignment=group_assignment,
            final_opponent_deterministic_episode=final_opponent_deterministic_episode,
            rebound_diagnostic_totals=rebound_diagnostic_totals,
            rebound_diagnostic_argmax_totals=rebound_diagnostic_argmax_totals,
            rebound_diagnostic_sampled_totals=rebound_diagnostic_sampled_totals,
        )

    return jax.jit(_runner, static_argnums=(5, 6))


def build_compiled_eval_runner(
    jax, jnp, spec: ActorCriticSpec, *, game_clock_mode: bool = False
):
    step_batch = step_batch_game_clock if game_clock_mode else step_batch_minimal

    def _runner(
        static,
        initial_state,
        params,
        rollout_key,
        horizon: int,
        selector_active: bool,
        selector_multiselect_enabled: bool,
        selector_min_play_steps: int,
    ):
        training_ids, opponent_ids = resolve_team_player_ids(static, jax, jnp)
        n_players = int(static.role_encoding.shape[0])
        initial_completed_pass_boundary = jnp.zeros(
            initial_state.episode_ended.shape,
            dtype=jnp.bool_,
        )
        initial_offensive_rebound_boundary = jnp.zeros_like(
            initial_completed_pass_boundary
        )

        def _scan_step(carry, _):
            (
                state,
                key,
                completed_pass_boundary,
                offensive_rebound_boundary,
            ) = carry
            key, opponent_key, env_key = jax.random.split(key, 3)
            policy_key = jax.random.fold_in(key, 101)
            training_role_flags = build_training_role_flags_batch(static, state, jnp)
            selector_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                training_role_flags,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(
                    getattr(spec, "rebound_target_observation_features", True)
                ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            state, _ = _maybe_apply_deterministic_selector_segment_start_for_role(
                static,
                state,
                params,
                selector_obs,
                training_role_flags,
                selector_active,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )
            full_action_mask = build_action_masks_batch(static, state, jnp)
            training_action_mask = full_action_mask[:, training_ids, :]
            opponent_action_mask = full_action_mask[:, opponent_ids, :]
            policy_intent_context = build_policy_intent_context_batch(static, state, jnp)

            policy_out = run_actor_critic(
                params,
                build_policy_observation_batch(
                    static,
                    state,
                    jnp,
                    model_type=spec.model_type,
                    rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                    rebound_target_observation_features=bool(
                        getattr(spec, "rebound_target_observation_features", True)
                    ),
                    multi_possession_features=bool(
                        getattr(spec, "multi_possession_features", False)
                    ),
                    shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                    team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                    check_clearance_features=(
                        int(getattr(spec, "observation_schema_version", 1)) >= 5
                    ),
                ),
                training_action_mask,
                spec,
                policy_key,
                jax,
                jnp,
                intent_context=policy_intent_context,
                ball_holder=state.ball_holder,
                controlled_player_ids=training_ids,
            )
            opponent_actions = sample_uniform_legal_actions_jax(
                opponent_action_mask,
                opponent_key,
                jax,
                jnp,
            )
            full_actions = assemble_full_actions_jax(
                policy_out["deterministic_actions"],
                opponent_actions,
                training_ids,
                opponent_ids,
                n_players,
                jnp,
            )
            env_keys = jax.random.split(env_key, initial_state.positions.shape[0])
            env_out = step_batch(
                static,
                state,
                full_actions,
                env_keys,
                jax,
                jnp,
            )
            shot_metrics = _build_shot_type_transition_metrics(static, env_out, jnp)
            rebound_metrics = _build_rebound_transition_metrics(env_out, jnp)
            trace = EvalTrace(
                shot_defense_diagnostics=build_shot_defense_diagnostics(static, env_out, ~state.episode_ended.astype(jnp.bool_), jnp),
                pressure_diagnostics=build_pressure_diagnostics(static, state, ~state.episode_ended.astype(jnp.bool_), jnp),
                positions=state.positions,
                ball_holder=state.ball_holder,
                shot_clock=state.shot_clock,
                full_actions=full_actions,
                rewards=build_aggregated_reward_batch(static, env_out.rewards, jnp),
                dones=env_out.done.astype(jnp.int8),
                truncated=env_out.truncated.astype(jnp.int8),
                truncation_reason=env_out.truncation_reason.astype(jnp.int32),
                game_rewards=jnp.sum(
                    env_out.game_reward * static.training_player_mask[None, :], axis=1
                ),
                winner_rewards=jnp.sum(
                    env_out.winner_reward * static.training_player_mask[None, :], axis=1
                ),
                auxiliary_rewards=jnp.sum(
                    env_out.auxiliary_reward * static.training_player_mask[None, :], axis=1
                ),
                team_a_score_delta=env_out.team_a_score_delta.astype(jnp.float32),
                team_b_score_delta=env_out.team_b_score_delta.astype(jnp.float32),
                pass_attempts=env_out.pass_attempt.astype(jnp.int8),
                completed_passes=env_out.completed_pass.astype(jnp.int8),
                assists=env_out.assist.astype(jnp.int8),
                turnovers=env_out.turnover.astype(jnp.int8),
                clearance_events=env_out.clearance_event.astype(jnp.int8),
                clearance_elapsed_steps=env_out.clearance_elapsed_steps.astype(jnp.int32),
                turnovers_before_clearance=env_out.turnover_before_clearance.astype(jnp.int8),
                check_opportunities=env_out.check_opportunity.astype(jnp.int8),
                check_setup_opportunities=env_out.check_setup_opportunity.astype(jnp.int8),
                check_setup_steps=env_out.check_setup_step.astype(jnp.int8),
                check_pickups=env_out.check_pickup.astype(jnp.int8),
                **_build_check_transition_metrics(
                    static, env_out, ~state.episode_ended.astype(jnp.bool_), jnp
                ),
                check_violations=env_out.check_violation.astype(jnp.int8),
                check_space_offense_violations=env_out.check_space_offense_violation.astype(jnp.int8),
                check_space_defense_violations=env_out.check_space_defense_violation.astype(jnp.int8),
                check_space_double_violations=env_out.check_space_double_violation.astype(jnp.int8),
                check_space_random_resolutions=env_out.check_space_random_resolution.astype(jnp.int8),
                check_pickup_steps=env_out.check_pickup_steps.astype(jnp.int32),
                possession_ended=env_out.possession_ended.astype(jnp.int8),
                completed_possession_live_steps=(
                    env_out.completed_possession_live_steps.astype(jnp.int32)
                ),
                **shot_metrics,
                **rebound_metrics,
                **_build_intent_transition_metrics(state),
                offensive_three_seconds=env_out.offensive_three_seconds.astype(jnp.int8),
                defensive_lane_violations=env_out.defensive_lane_violation.astype(jnp.int8),
                terminal_episode_steps=env_out.terminal_episode_steps.astype(jnp.int32),
                offense_score=env_out.state.offense_score,
                defense_score=env_out.state.defense_score,
            )
            active_step = ~state.episode_ended.astype(jnp.bool_)
            next_completed_pass_boundary = (
                active_step
                & (~env_out.done.astype(jnp.bool_))
                & env_out.completed_pass.astype(jnp.bool_)
            )
            next_offensive_rebound_boundary = (
                active_step
                & (~env_out.done.astype(jnp.bool_))
                & env_out.offensive_rebound.astype(jnp.bool_)
            )
            return (
                env_out.state,
                key,
                next_completed_pass_boundary,
                next_offensive_rebound_boundary,
            ), trace

        (final_state, _, _, _), trace = jax.lax.scan(
            _scan_step,
            (
                initial_state,
                rollout_key,
                initial_completed_pass_boundary,
                initial_offensive_rebound_boundary,
            ),
            xs=None,
            length=int(horizon),
        )
        return final_state, trace

    return jax.jit(_runner, static_argnums=(4, 6, 7))


def build_compiled_frozen_opponent_eval_runner(
    jax, jnp, spec: ActorCriticSpec, *, game_clock_mode: bool = False
):
    step_batch = step_batch_game_clock if game_clock_mode else step_batch_minimal

    def _runner(
        static,
        initial_state,
        params,
        opponent_params,
        rollout_key,
        horizon: int,
        candidate_selector_active: bool,
        opponent_selector_active: bool,
        selector_multiselect_enabled: bool,
        selector_min_play_steps: int,
    ):
        training_ids, opponent_ids = resolve_team_player_ids(static, jax, jnp)
        n_players = int(static.role_encoding.shape[0])
        initial_completed_pass_boundary = jnp.zeros(
            initial_state.episode_ended.shape,
            dtype=jnp.bool_,
        )
        initial_offensive_rebound_boundary = jnp.zeros_like(
            initial_completed_pass_boundary
        )

        def _scan_step(carry, _):
            (
                state,
                key,
                completed_pass_boundary,
                offensive_rebound_boundary,
            ) = carry
            key, opponent_key, env_key = jax.random.split(key, 3)
            policy_key = jax.random.fold_in(key, 101)
            training_role_flags = build_training_role_flags_batch(static, state, jnp)
            training_selector_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                training_role_flags,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(
                    getattr(spec, "rebound_target_observation_features", True)
                ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            state, _ = _maybe_apply_deterministic_selector_segment_start_for_role(
                static,
                state,
                params,
                training_selector_obs,
                training_role_flags,
                candidate_selector_active,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )
            opponent_role_flags = build_opponent_role_flags_batch(static, state, jnp)
            opponent_selector_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                opponent_role_flags,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(
                    getattr(spec, "rebound_target_observation_features", True)
                ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            state, _ = _maybe_apply_deterministic_selector_segment_start_for_role(
                static,
                state,
                opponent_params,
                opponent_selector_obs,
                opponent_role_flags,
                opponent_selector_active,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )
            full_action_mask = build_action_masks_batch(static, state, jnp)
            training_action_mask = full_action_mask[:, training_ids, :]
            opponent_action_mask = full_action_mask[:, opponent_ids, :]
            policy_intent_context = build_policy_intent_context_batch(static, state, jnp)
            opponent_intent_context = build_policy_intent_context_batch_with_role_flag(
                static,
                state,
                build_opponent_role_flags_batch(static, state, jnp),
                jnp,
            )

            policy_out = run_actor_critic(
                params,
                build_policy_observation_batch(
                    static,
                    state,
                    jnp,
                    model_type=spec.model_type,
                    rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                    rebound_target_observation_features=bool(
                        getattr(spec, "rebound_target_observation_features", True)
                    ),
                    multi_possession_features=bool(
                        getattr(spec, "multi_possession_features", False)
                    ),
                    shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                    team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                    check_clearance_features=(
                        int(getattr(spec, "observation_schema_version", 1)) >= 5
                    ),
                ),
                training_action_mask,
                spec,
                policy_key,
                jax,
                jnp,
                intent_context=policy_intent_context,
                ball_holder=state.ball_holder,
                controlled_player_ids=training_ids,
            )
            opponent_out = run_actor_critic(
                opponent_params,
                build_policy_observation_batch_with_role_flag(
                    static,
                    state,
                    build_opponent_role_flags_batch(static, state, jnp),
                    jnp,
                    model_type=spec.model_type,
                    rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                    rebound_target_observation_features=bool(
                        getattr(spec, "rebound_target_observation_features", True)
                    ),
                    multi_possession_features=bool(
                        getattr(spec, "multi_possession_features", False)
                    ),
                    shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                    team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                    check_clearance_features=(
                        int(getattr(spec, "observation_schema_version", 1)) >= 5
                    ),
                ),
                opponent_action_mask,
                spec,
                opponent_key,
                jax,
                jnp,
                intent_context=opponent_intent_context,
                ball_holder=state.ball_holder,
                controlled_player_ids=opponent_ids,
            )
            full_actions = assemble_full_actions_jax(
                policy_out["deterministic_actions"],
                opponent_out["sampled_actions"],
                training_ids,
                opponent_ids,
                n_players,
                jnp,
            )
            env_keys = jax.random.split(env_key, initial_state.positions.shape[0])
            env_out = step_batch(
                static,
                state,
                full_actions,
                env_keys,
                jax,
                jnp,
            )
            shot_metrics = _build_shot_type_transition_metrics(static, env_out, jnp)
            rebound_metrics = _build_rebound_transition_metrics(env_out, jnp)
            trace = EvalTrace(
                shot_defense_diagnostics=build_shot_defense_diagnostics(static, env_out, ~state.episode_ended.astype(jnp.bool_), jnp),
                pressure_diagnostics=build_pressure_diagnostics(static, state, ~state.episode_ended.astype(jnp.bool_), jnp),
                positions=state.positions,
                ball_holder=state.ball_holder,
                shot_clock=state.shot_clock,
                full_actions=full_actions,
                rewards=build_aggregated_reward_batch(static, env_out.rewards, jnp),
                dones=env_out.done.astype(jnp.int8),
                truncated=env_out.truncated.astype(jnp.int8),
                truncation_reason=env_out.truncation_reason.astype(jnp.int32),
                game_rewards=jnp.sum(
                    env_out.game_reward * static.training_player_mask[None, :], axis=1
                ),
                winner_rewards=jnp.sum(
                    env_out.winner_reward * static.training_player_mask[None, :], axis=1
                ),
                auxiliary_rewards=jnp.sum(
                    env_out.auxiliary_reward * static.training_player_mask[None, :], axis=1
                ),
                team_a_score_delta=env_out.team_a_score_delta.astype(jnp.float32),
                team_b_score_delta=env_out.team_b_score_delta.astype(jnp.float32),
                pass_attempts=env_out.pass_attempt.astype(jnp.int8),
                completed_passes=env_out.completed_pass.astype(jnp.int8),
                assists=env_out.assist.astype(jnp.int8),
                turnovers=env_out.turnover.astype(jnp.int8),
                clearance_events=env_out.clearance_event.astype(jnp.int8),
                clearance_elapsed_steps=env_out.clearance_elapsed_steps.astype(jnp.int32),
                turnovers_before_clearance=env_out.turnover_before_clearance.astype(jnp.int8),
                check_opportunities=env_out.check_opportunity.astype(jnp.int8),
                check_setup_opportunities=env_out.check_setup_opportunity.astype(jnp.int8),
                check_setup_steps=env_out.check_setup_step.astype(jnp.int8),
                check_pickups=env_out.check_pickup.astype(jnp.int8),
                **_build_check_transition_metrics(
                    static, env_out, ~state.episode_ended.astype(jnp.bool_), jnp
                ),
                check_violations=env_out.check_violation.astype(jnp.int8),
                check_space_offense_violations=env_out.check_space_offense_violation.astype(jnp.int8),
                check_space_defense_violations=env_out.check_space_defense_violation.astype(jnp.int8),
                check_space_double_violations=env_out.check_space_double_violation.astype(jnp.int8),
                check_space_random_resolutions=env_out.check_space_random_resolution.astype(jnp.int8),
                check_pickup_steps=env_out.check_pickup_steps.astype(jnp.int32),
                possession_ended=env_out.possession_ended.astype(jnp.int8),
                completed_possession_live_steps=(
                    env_out.completed_possession_live_steps.astype(jnp.int32)
                ),
                **shot_metrics,
                **rebound_metrics,
                **_build_intent_transition_metrics(state),
                offensive_three_seconds=env_out.offensive_three_seconds.astype(jnp.int8),
                defensive_lane_violations=env_out.defensive_lane_violation.astype(jnp.int8),
                terminal_episode_steps=env_out.terminal_episode_steps.astype(jnp.int32),
                offense_score=env_out.state.offense_score,
                defense_score=env_out.state.defense_score,
            )
            active_step = ~state.episode_ended.astype(jnp.bool_)
            next_completed_pass_boundary = (
                active_step
                & (~env_out.done.astype(jnp.bool_))
                & env_out.completed_pass.astype(jnp.bool_)
            )
            next_offensive_rebound_boundary = (
                active_step
                & (~env_out.done.astype(jnp.bool_))
                & env_out.offensive_rebound.astype(jnp.bool_)
            )
            return (
                env_out.state,
                key,
                next_completed_pass_boundary,
                next_offensive_rebound_boundary,
            ), trace

        (final_state, _, _, _), trace = jax.lax.scan(
            _scan_step,
            (
                initial_state,
                rollout_key,
                initial_completed_pass_boundary,
                initial_offensive_rebound_boundary,
            ),
            xs=None,
            length=int(horizon),
        )
        return final_state, trace

    return jax.jit(_runner, static_argnums=(5, 8, 9))


def _zero_historical_match_diagnostics(state, jnp) -> dict[str, Any]:
    return {
        key: jnp.zeros(state.episode_ended.shape, dtype=jnp.float32)
        for key in HISTORICAL_MATCH_DIAGNOSTIC_KEYS
    }


def _build_historical_match_step_diagnostics(
    static,
    state,
    env_out,
    candidate_role_flags,
    active_step,
    game_clock_mode: bool,
    jnp,
) -> dict[str, Any]:
    """Collect compact per-episode gameplay counters for historical matches."""
    active_step = active_step.astype(jnp.bool_)
    candidate_is_offense = candidate_role_flags > 0.0
    inbound_active = state.inbound_player >= 0
    rebound_winner = jnp.clip(
        env_out.rebound_winner,
        0,
        int(static.role_encoding.shape[0]) - 1,
    )
    candidate_rebound = (
        env_out.rebound_attempt.astype(jnp.bool_)
        & (static.training_player_mask[rebound_winner] > 0.5)
    )
    candidate_steal = (
        env_out.steal_player >= 0
    ) & (
        static.training_player_mask[
            jnp.clip(
                env_out.steal_player,
                0,
                int(static.role_encoding.shape[0]) - 1,
            )
        ]
        > 0.5
    )
    shot_metrics = _build_shot_type_transition_metrics(static, env_out, jnp)

    def _count(value):
        return (
            active_step
            & jnp.asarray(value, dtype=jnp.bool_)
        ).astype(jnp.float32)

    def _split_offense(value, name: str, output: dict[str, Any]) -> None:
        event = _count(value)
        output[f"candidate_{name}"] = event * candidate_is_offense.astype(jnp.float32)
        output[f"opponent_{name}"] = event * (~candidate_is_offense).astype(jnp.float32)

    counters = _zero_historical_match_diagnostics(state, jnp)
    counters["active_steps"] = active_step.astype(jnp.float32)
    counters["completed_possessions"] = _count(env_out.possession_ended)
    counters["completed_possession_live_steps"] = jnp.where(
        active_step,
        env_out.completed_possession_live_steps.astype(jnp.float32),
        0.0,
    )
    possession_ended = active_step & env_out.possession_ended.astype(jnp.bool_)
    counters["candidate_completed_offensive_possessions"] = (
        possession_ended & candidate_is_offense
    ).astype(jnp.float32)
    counters["opponent_completed_offensive_possessions"] = (
        possession_ended & (~candidate_is_offense)
    ).astype(jnp.float32)
    if game_clock_mode:
        completed_game = env_out.done.astype(jnp.bool_) & (
            ~env_out.truncated.astype(jnp.bool_)
        )
        counters["completed_possession_game_clock_seconds"] = jnp.where(
            active_step,
            env_out.completed_possession_game_clock_seconds.astype(jnp.float32),
            0.0,
        )
        counters["elapsed_game_clock_seconds"] = jnp.where(
            active_step,
            (
                env_out.state.elapsed_game_clock_seconds
                - state.elapsed_game_clock_seconds
            ).astype(jnp.float32),
            0.0,
        )
        counters["regulation_completions"] = (
            active_step
            & (state.overtime_round == 0)
            & ((env_out.state.overtime_round > 0) | completed_game)
        ).astype(jnp.float32)
        counters["overtime_period_starts"] = (
            active_step & (env_out.state.overtime_round > state.overtime_round)
        ).astype(jnp.float32)
        counters["terminal_overtime_periods"] = jnp.where(
            active_step & completed_game,
            env_out.state.overtime_round.astype(jnp.float32),
            0.0,
        )
        counters["terminal_game_clock_seconds_remaining"] = jnp.where(
            active_step & completed_game,
            env_out.state.game_clock_remaining.astype(jnp.float32),
            0.0,
        )
        counters["terminal_completed_possessions"] = jnp.where(
            active_step & completed_game,
            (
                env_out.state.team_a_completed_possessions
                + env_out.state.team_b_completed_possessions
            ).astype(jnp.float32),
            0.0,
        )
        regulation_seconds = jnp.maximum(
            static.game_clock_seconds.astype(jnp.int32),
            jnp.asarray(1, dtype=jnp.int32),
        )
        segment = jnp.minimum(
            (
                jnp.maximum(
                    regulation_seconds - state.game_clock_remaining.astype(jnp.int32),
                    0,
                )
                * 4
            )
            // regulation_seconds,
            3,
        )
        candidate_is_team_a = static.training_player_mask[static.offense_ids[0]] > 0.5
        candidate_score_delta = jnp.where(
            candidate_is_team_a,
            env_out.team_a_score_delta,
            env_out.team_b_score_delta,
        ).astype(jnp.float32)
        opponent_score_delta = jnp.where(
            candidate_is_team_a,
            env_out.team_b_score_delta,
            env_out.team_a_score_delta,
        ).astype(jnp.float32)
        for segment_index in range(4):
            in_segment = (
                active_step
                & (state.overtime_round == 0)
                & (segment == segment_index)
            )
            counters[
                f"regulation_segment_{segment_index + 1}_candidate_points"
            ] = jnp.where(in_segment, candidate_score_delta, 0.0)
            counters[
                f"regulation_segment_{segment_index + 1}_opponent_points"
            ] = jnp.where(in_segment, opponent_score_delta, 0.0)
        in_overtime = active_step & (state.overtime_round > 0)
        counters["overtime_candidate_points"] = jnp.where(
            in_overtime, candidate_score_delta, 0.0
        )
        counters["overtime_opponent_points"] = jnp.where(
            in_overtime, opponent_score_delta, 0.0
        )
    counters["check_opportunities"] = _count(env_out.check_opportunity)
    counters["check_setup_opportunities"] = _count(env_out.check_setup_opportunity)
    counters["check_setup_steps"] = _count(env_out.check_setup_step)
    counters["check_pickups"] = _count(env_out.check_pickup)
    counters["check_violations"] = _count(env_out.check_violation)
    counters["check_space_offense_violations"] = _count(
        env_out.check_space_offense_violation
    )
    counters["check_space_defense_violations"] = _count(
        env_out.check_space_defense_violation
    )
    counters["check_space_double_violations"] = _count(
        env_out.check_space_double_violation
    )
    counters["check_space_random_resolutions"] = _count(
        env_out.check_space_random_resolution
    )
    counters["check_pickup_steps"] = jnp.where(
        active_step,
        env_out.check_pickup_steps.astype(jnp.float32),
        0.0,
    )
    spatial_metrics = _build_spatial_step_metrics(static, state, active_step, jnp)
    counters["spatial_live_steps"] = spatial_metrics["spatial_live_steps"]
    counters["spatial_all_player_pair_distance"] = spatial_metrics[
        "spatial_all_player_pair_distance"
    ]
    counters["candidate_spatial_teammate_pair_distance"] = jnp.where(
        candidate_is_offense,
        spatial_metrics["spatial_offense_teammate_pair_distance"],
        spatial_metrics["spatial_defense_teammate_pair_distance"],
    )
    counters["opponent_spatial_teammate_pair_distance"] = jnp.where(
        candidate_is_offense,
        spatial_metrics["spatial_defense_teammate_pair_distance"],
        spatial_metrics["spatial_offense_teammate_pair_distance"],
    )
    counters["spatial_boundary_player_fraction"] = spatial_metrics[
        "spatial_boundary_player_fraction"
    ]
    counters["spatial_corner_player_fraction"] = spatial_metrics[
        "spatial_corner_player_fraction"
    ]
    for key in (
        "spatial_ball_handler_samples",
        "spatial_ball_handler_nearest_defender_distance",
        "spatial_ball_handler_pressured",
        "spatial_offense_nearest_defender_distance",
        "spatial_unguarded_offense_fraction",
        "spatial_team_centroid_distance",
    ):
        counters[key] = spatial_metrics[key]
    counters["rebound_attempts"] = _count(env_out.rebound_attempt)

    _split_offense(env_out.pass_attempt, "pass_attempts", counters)
    _split_offense(env_out.completed_pass, "completed_passes", counters)
    _split_offense(env_out.assist, "assists", counters)
    _split_offense(env_out.turnover, "turnovers", counters)
    _split_offense(shot_metrics["shot_attempts"], "shot_attempts", counters)
    _split_offense(shot_metrics["shot_makes"], "shot_makes", counters)
    _split_offense(shot_metrics["shot_dunks"], "shot_dunk_attempts", counters)
    _split_offense(shot_metrics["shot_twos"], "shot_two_attempts", counters)
    _split_offense(shot_metrics["shot_threes"], "shot_three_attempts", counters)
    _split_offense(env_out.clearance_event, "clearance_events", counters)
    _split_offense(env_out.turnover_before_clearance, "turnovers_before_clearance", counters)
    _split_offense(env_out.offensive_three_seconds, "offensive_three_seconds", counters)

    clearance_steps = jnp.where(
        active_step,
        env_out.clearance_elapsed_steps.astype(jnp.float32),
        0.0,
    )
    counters["candidate_clearance_elapsed_steps"] = clearance_steps * candidate_is_offense.astype(jnp.float32)
    counters["opponent_clearance_elapsed_steps"] = clearance_steps * (~candidate_is_offense).astype(jnp.float32)

    candidate_rebound_count = _count(candidate_rebound)
    opponent_rebound_count = _count(
        env_out.rebound_attempt.astype(jnp.bool_) & (~candidate_rebound)
    )
    counters["candidate_rebounds"] = candidate_rebound_count
    counters["opponent_rebounds"] = opponent_rebound_count
    counters["candidate_offensive_rebounds"] = candidate_rebound_count * env_out.offensive_rebound.astype(jnp.float32)
    counters["candidate_defensive_rebounds"] = candidate_rebound_count * env_out.defensive_rebound.astype(jnp.float32)
    counters["opponent_offensive_rebounds"] = opponent_rebound_count * env_out.offensive_rebound.astype(jnp.float32)
    counters["opponent_defensive_rebounds"] = opponent_rebound_count * env_out.defensive_rebound.astype(jnp.float32)
    counters["candidate_steals"] = _count(candidate_steal)
    counters["opponent_steals"] = _count(
        (env_out.steal_player >= 0) & (~candidate_steal)
    )

    inbound_pass = inbound_active & env_out.pass_attempt.astype(jnp.bool_)
    inbound_completed_pass = inbound_active & env_out.completed_pass.astype(jnp.bool_)
    inbound_turnover = inbound_active & env_out.turnover.astype(jnp.bool_)
    _split_offense(inbound_pass, "inbound_pass_attempts", counters)
    _split_offense(inbound_completed_pass, "inbound_completed_passes", counters)
    _split_offense(inbound_turnover, "inbound_turnovers", counters)

    candidate_is_defense = ~candidate_is_offense
    defensive_lane = _count(env_out.defensive_lane_violation)
    counters["candidate_defensive_lane_violations"] = defensive_lane * candidate_is_defense.astype(jnp.float32)
    counters["opponent_defensive_lane_violations"] = defensive_lane * (~candidate_is_defense).astype(jnp.float32)

    turnover_reasons = {
        "pass_out_of_bounds": TURNOVER_REASON_PASS_OUT_OF_BOUNDS,
        "intercepted": TURNOVER_REASON_INTERCEPTED,
        "defender_pressure": TURNOVER_REASON_DEFENDER_PRESSURE,
        "move_out_of_bounds": TURNOVER_REASON_MOVE_OUT_OF_BOUNDS,
        "shot_clock": TURNOVER_REASON_SHOT_CLOCK,
        "offensive_three_seconds": TURNOVER_REASON_OFFENSIVE_THREE_SECONDS,
        "inbound_timeout": TURNOVER_REASON_INBOUND_TIMEOUT,
        "inbound_invalid_pass": TURNOVER_REASON_INBOUND_INVALID_PASS,
        "clearance_violation": TURNOVER_REASON_CLEARANCE_VIOLATION,
        "check_timeout": TURNOVER_REASON_CHECK_TIMEOUT,
    }
    for reason_name, reason in turnover_reasons.items():
        _split_offense(
            env_out.turnover.astype(jnp.bool_) & (env_out.turnover_reason == reason),
            f"turnover_{reason_name}",
            counters,
        )

    possession_end_reasons = {
        "made_basket": POSSESSION_END_MADE_BASKET,
        "defensive_rebound": POSSESSION_END_DEFENSIVE_REBOUND,
        "turnover": POSSESSION_END_TURNOVER,
        "defensive_violation": POSSESSION_END_DEFENSIVE_VIOLATION,
        "inbound_violation": POSSESSION_END_INBOUND_VIOLATION,
        "check_violation": POSSESSION_END_CHECK_VIOLATION,
    }
    for reason_name, reason in possession_end_reasons.items():
        _split_offense(
            env_out.possession_ended.astype(jnp.bool_)
            & (env_out.possession_end_reason == reason),
            f"possession_end_{reason_name}",
            counters,
        )
    return counters


def build_compiled_historical_match_eval_runner(
    jax, jnp, spec: ActorCriticSpec, *, game_clock_mode: bool = False
):
    step_batch = step_batch_game_clock if game_clock_mode else step_batch_minimal

    """Build deterministic candidate-versus-checkpoint match evaluation.

    ``static.training_player_mask`` chooses whether the candidate controls
    Team A or Team B.  Running the returned function once with each static
    training role makes a matchup team-assignment balanced without changing
    the game's independent jump-ball randomness.
    """

    def _runner(
        static,
        initial_state,
        candidate_params,
        opponent_params,
        rollout_key,
        horizon: int,
        candidate_selector_active: bool,
        opponent_selector_active: bool,
        selector_multiselect_enabled: bool,
        selector_min_play_steps: int,
    ):
        candidate_ids, opponent_ids = resolve_team_player_ids(static, jax, jnp)
        n_players = int(static.role_encoding.shape[0])
        initial_completed_pass_boundary = jnp.zeros(
            initial_state.episode_ended.shape,
            dtype=jnp.bool_,
        )
        initial_offensive_rebound_boundary = jnp.zeros_like(
            initial_completed_pass_boundary
        )
        initial_diagnostics = _zero_historical_match_diagnostics(
            initial_state,
            jnp,
        )

        def _scan_step(carry, _):
            (
                state,
                key,
                completed_pass_boundary,
                offensive_rebound_boundary,
                diagnostics,
            ) = carry
            key, env_key = jax.random.split(key, 2)
            candidate_key = jax.random.fold_in(key, 101)
            opponent_key = jax.random.fold_in(key, 202)

            candidate_role_flags = build_training_role_flags_batch(static, state, jnp)
            candidate_selector_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                candidate_role_flags,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(
                    getattr(spec, "rebound_target_observation_features", True)
                ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            state, _ = _maybe_apply_deterministic_selector_segment_start_for_role(
                static,
                state,
                candidate_params,
                candidate_selector_obs,
                candidate_role_flags,
                candidate_selector_active,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )

            opponent_role_flags = build_opponent_role_flags_batch(static, state, jnp)
            opponent_selector_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                opponent_role_flags,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(
                    getattr(spec, "rebound_target_observation_features", True)
                ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            state, _ = _maybe_apply_deterministic_selector_segment_start_for_role(
                static,
                state,
                opponent_params,
                opponent_selector_obs,
                opponent_role_flags,
                opponent_selector_active,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )

            full_action_mask = build_action_masks_batch(static, state, jnp)
            candidate_action_mask = full_action_mask[:, candidate_ids, :]
            opponent_action_mask = full_action_mask[:, opponent_ids, :]
            candidate_role_flags = build_training_role_flags_batch(static, state, jnp)
            opponent_role_flags = build_opponent_role_flags_batch(static, state, jnp)
            candidate_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                candidate_role_flags,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(
                    getattr(spec, "rebound_target_observation_features", True)
                ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            opponent_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                opponent_role_flags,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(
                    getattr(spec, "rebound_target_observation_features", True)
                ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            candidate_out = run_actor_critic(
                candidate_params,
                candidate_obs,
                candidate_action_mask,
                spec,
                candidate_key,
                jax,
                jnp,
                intent_context=build_policy_intent_context_batch_with_role_flag(
                    static,
                    state,
                    candidate_role_flags,
                    jnp,
                ),
                ball_holder=state.ball_holder,
                controlled_player_ids=candidate_ids,
            )
            opponent_out = run_actor_critic(
                opponent_params,
                opponent_obs,
                opponent_action_mask,
                spec,
                opponent_key,
                jax,
                jnp,
                intent_context=build_policy_intent_context_batch_with_role_flag(
                    static,
                    state,
                    opponent_role_flags,
                    jnp,
                ),
                ball_holder=state.ball_holder,
                controlled_player_ids=opponent_ids,
            )
            full_actions = assemble_full_actions_jax(
                candidate_out["deterministic_actions"],
                opponent_out["deterministic_actions"],
                candidate_ids,
                opponent_ids,
                n_players,
                jnp,
            )
            env_keys = jax.random.split(env_key, initial_state.positions.shape[0])
            env_out = step_batch(
                static,
                state,
                full_actions,
                env_keys,
                jax,
                jnp,
            )
            active_step = ~state.episode_ended.astype(jnp.bool_)
            step_diagnostics = _build_historical_match_step_diagnostics(
                static,
                state,
                env_out,
                candidate_role_flags,
                active_step,
                game_clock_mode,
                jnp,
            )
            next_diagnostics = {
                name: diagnostics[name] + step_diagnostics[name]
                for name in HISTORICAL_MATCH_DIAGNOSTIC_KEYS
            }
            next_completed_pass_boundary = (
                active_step
                & (~env_out.done.astype(jnp.bool_))
                & env_out.completed_pass.astype(jnp.bool_)
            )
            next_offensive_rebound_boundary = (
                active_step
                & (~env_out.done.astype(jnp.bool_))
                & env_out.offensive_rebound.astype(jnp.bool_)
            )
            candidate_is_team_a = (
                static.training_player_mask[static.offense_ids[0]] > 0.5
            )
            clock_event_trace = {
                "clock_event_active": active_step.astype(jnp.int8),
                "clock_event_period_index": jnp.where(
                    active_step,
                    state.overtime_round.astype(jnp.int32),
                    -1,
                ),
                "clock_event_seconds_remaining": jnp.where(
                    active_step,
                    state.game_clock_remaining.astype(jnp.int32),
                    0,
                ),
                "clock_event_candidate_score_delta": jnp.where(
                    candidate_is_team_a,
                    env_out.team_a_score_delta,
                    env_out.team_b_score_delta,
                ).astype(jnp.float32),
                "clock_event_opponent_score_delta": jnp.where(
                    candidate_is_team_a,
                    env_out.team_b_score_delta,
                    env_out.team_a_score_delta,
                ).astype(jnp.float32),
                "clock_event_possession_ended": env_out.possession_ended.astype(
                    jnp.int8
                ),
                "clock_event_possession_end_reason": (
                    env_out.possession_end_reason.astype(jnp.int32)
                ),
                "clock_event_done": env_out.done.astype(jnp.int8),
                "clock_event_safety_truncated": env_out.truncated.astype(jnp.int8),
            }
            return (
                env_out.state,
                key,
                next_completed_pass_boundary,
                next_offensive_rebound_boundary,
                next_diagnostics,
            ), clock_event_trace

        (
            final_state,
            _,
            _,
            _,
            diagnostics,
        ), clock_event_trace = jax.lax.scan(
            _scan_step,
            (
                initial_state,
                rollout_key,
                initial_completed_pass_boundary,
                initial_offensive_rebound_boundary,
                initial_diagnostics,
            ),
            xs=None,
            length=int(horizon),
        )
        diagnostics = {**diagnostics, **clock_event_trace}
        return final_state, diagnostics

    return jax.jit(_runner, static_argnums=(5, 8, 9))


def build_compiled_grouped_opponent_eval_runner(
    jax, jnp, spec: ActorCriticSpec, *, game_clock_mode: bool = False
):
    step_batch = step_batch_game_clock if game_clock_mode else step_batch_minimal

    def _runner(
        static,
        initial_state,
        params,
        opponent_params_by_group,
        rollout_key,
        horizon: int,
        opponent_group_count: int,
        candidate_selector_active: bool,
        opponent_selector_active_by_group,
        selector_multiselect_enabled: bool,
        selector_min_play_steps: int,
    ):
        training_ids, opponent_ids = resolve_team_player_ids(static, jax, jnp)
        n_players = int(static.role_encoding.shape[0])
        group_count = int(opponent_group_count)
        batch_size = int(initial_state.positions.shape[0])
        group_size = batch_size // group_count
        initial_completed_pass_boundary = jnp.zeros(
            initial_state.episode_ended.shape,
            dtype=jnp.bool_,
        )
        initial_offensive_rebound_boundary = jnp.zeros_like(
            initial_completed_pass_boundary
        )

        def _sample_grouped_opponent_actions(
            opponent_flat_obs,
            opponent_action_mask,
            opponent_intent_context,
            ball_holder,
            key,
        ):
            grouped_obs = opponent_flat_obs.reshape(
                group_count,
                group_size,
                int(opponent_flat_obs.shape[-1]),
            )
            grouped_mask = opponent_action_mask.reshape(
                group_count,
                group_size,
                int(opponent_action_mask.shape[-2]),
                int(opponent_action_mask.shape[-1]),
            )
            grouped_intent_context = {
                name: value.reshape(group_count, group_size)
                for name, value in opponent_intent_context.items()
            }
            grouped_ball_holder = ball_holder.reshape(group_count, group_size)
            group_keys = jax.random.split(key, group_count)

            def _run_group(
                group_params,
                group_obs,
                group_mask,
                group_intent_context,
                group_ball_holder,
                group_key,
            ):
                group_out = run_actor_critic(
                    group_params,
                    group_obs,
                    group_mask,
                    spec,
                    group_key,
                    jax,
                    jnp,
                    intent_context=group_intent_context,
                    ball_holder=group_ball_holder,
                    controlled_player_ids=opponent_ids,
                )
                return group_out["sampled_actions"]

            grouped_actions = jax.vmap(_run_group)(
                opponent_params_by_group,
                grouped_obs,
                grouped_mask,
                grouped_intent_context,
                grouped_ball_holder,
                group_keys,
            )
            return grouped_actions.reshape(
                batch_size,
                int(spec.training_player_count),
            )

        def _apply_grouped_opponent_selector(
            state,
            completed_pass_boundary,
            offensive_rebound_boundary,
        ):
            opponent_role_flags = build_opponent_role_flags_batch(static, state, jnp)
            grouped_state = jax.tree_util.tree_map(
                lambda value: value.reshape(
                    (group_count, group_size) + value.shape[1:]
                ),
                state,
            )
            grouped_role_flags = opponent_role_flags.reshape(group_count, group_size)
            grouped_completed_pass = completed_pass_boundary.reshape(
                group_count,
                group_size,
            )
            grouped_offensive_rebound = offensive_rebound_boundary.reshape(
                group_count,
                group_size,
            )

            def _apply_one_group(
                group_params,
                group_state,
                group_role_flags,
                group_completed_pass,
                group_offensive_rebound,
                group_selector_active,
            ):
                group_obs = build_policy_observation_batch_with_role_flag(
                    static,
                    group_state,
                    group_role_flags,
                    jnp,
                    model_type=spec.model_type,
                    rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                    rebound_target_observation_features=bool(
                        getattr(spec, "rebound_target_observation_features", True)
                    ),
                    multi_possession_features=bool(
                        getattr(spec, "multi_possession_features", False)
                    ),
                    shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                    team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                    check_clearance_features=(
                        int(getattr(spec, "observation_schema_version", 1)) >= 5
                    ),
                )
                selected_state, _ = _maybe_apply_deterministic_selector_segment_start_for_role(
                    static,
                    group_state,
                    group_params,
                    group_obs,
                    group_role_flags,
                    group_selector_active,
                    selector_multiselect_enabled,
                    group_completed_pass,
                    group_offensive_rebound,
                    selector_min_play_steps,
                    jax,
                    jnp,
                    spec,
                )
                return selected_state

            selected_grouped_state = jax.vmap(_apply_one_group)(
                opponent_params_by_group,
                grouped_state,
                grouped_role_flags,
                grouped_completed_pass,
                grouped_offensive_rebound,
                opponent_selector_active_by_group,
            )
            return jax.tree_util.tree_map(
                lambda value: value.reshape((batch_size,) + value.shape[2:]),
                selected_grouped_state,
            )

        def _scan_step(carry, _):
            (
                state,
                key,
                completed_pass_boundary,
                offensive_rebound_boundary,
            ) = carry
            key, opponent_key, env_key = jax.random.split(key, 3)
            policy_key = jax.random.fold_in(key, 101)
            training_role_flags = build_training_role_flags_batch(static, state, jnp)
            training_selector_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                training_role_flags,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(
                    getattr(spec, "rebound_target_observation_features", True)
                ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            state, _ = _maybe_apply_deterministic_selector_segment_start_for_role(
                static,
                state,
                params,
                training_selector_obs,
                training_role_flags,
                candidate_selector_active,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )
            state = _apply_grouped_opponent_selector(
                state,
                completed_pass_boundary,
                offensive_rebound_boundary,
            )
            full_action_mask = build_action_masks_batch(static, state, jnp)
            training_action_mask = full_action_mask[:, training_ids, :]
            opponent_action_mask = full_action_mask[:, opponent_ids, :]
            policy_intent_context = build_policy_intent_context_batch(static, state, jnp)
            opponent_intent_context = build_policy_intent_context_batch_with_role_flag(
                static,
                state,
                build_opponent_role_flags_batch(static, state, jnp),
                jnp,
            )

            policy_out = run_actor_critic(
                params,
                build_policy_observation_batch(
                    static,
                    state,
                    jnp,
                    model_type=spec.model_type,
                    rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                    rebound_target_observation_features=bool(
                        getattr(spec, "rebound_target_observation_features", True)
                    ),
                    multi_possession_features=bool(
                        getattr(spec, "multi_possession_features", False)
                    ),
                    shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                    team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                    check_clearance_features=(
                        int(getattr(spec, "observation_schema_version", 1)) >= 5
                    ),
                ),
                training_action_mask,
                spec,
                policy_key,
                jax,
                jnp,
                intent_context=policy_intent_context,
                ball_holder=state.ball_holder,
                controlled_player_ids=training_ids,
            )
            opponent_actions = _sample_grouped_opponent_actions(
                build_policy_observation_batch_with_role_flag(
                    static,
                    state,
                    build_opponent_role_flags_batch(static, state, jnp),
                    jnp,
                    model_type=spec.model_type,
                    rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                    rebound_target_observation_features=bool(
                        getattr(spec, "rebound_target_observation_features", True)
                    ),
                    multi_possession_features=bool(
                        getattr(spec, "multi_possession_features", False)
                    ),
                    shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                    team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                    check_clearance_features=(
                        int(getattr(spec, "observation_schema_version", 1)) >= 5
                    ),
                ),
                opponent_action_mask,
                opponent_intent_context,
                state.ball_holder,
                opponent_key,
            )
            full_actions = assemble_full_actions_jax(
                policy_out["deterministic_actions"],
                opponent_actions,
                training_ids,
                opponent_ids,
                n_players,
                jnp,
            )
            env_keys = jax.random.split(env_key, initial_state.positions.shape[0])
            env_out = step_batch(
                static,
                state,
                full_actions,
                env_keys,
                jax,
                jnp,
            )
            shot_metrics = _build_shot_type_transition_metrics(static, env_out, jnp)
            rebound_metrics = _build_rebound_transition_metrics(env_out, jnp)
            trace = EvalTrace(
                shot_defense_diagnostics=build_shot_defense_diagnostics(static, env_out, ~state.episode_ended.astype(jnp.bool_), jnp),
                pressure_diagnostics=build_pressure_diagnostics(static, state, ~state.episode_ended.astype(jnp.bool_), jnp),
                positions=state.positions,
                ball_holder=state.ball_holder,
                shot_clock=state.shot_clock,
                full_actions=full_actions,
                rewards=build_aggregated_reward_batch(static, env_out.rewards, jnp),
                dones=env_out.done.astype(jnp.int8),
                truncated=env_out.truncated.astype(jnp.int8),
                truncation_reason=env_out.truncation_reason.astype(jnp.int32),
                game_rewards=jnp.sum(
                    env_out.game_reward * static.training_player_mask[None, :], axis=1
                ),
                winner_rewards=jnp.sum(
                    env_out.winner_reward * static.training_player_mask[None, :], axis=1
                ),
                auxiliary_rewards=jnp.sum(
                    env_out.auxiliary_reward * static.training_player_mask[None, :], axis=1
                ),
                team_a_score_delta=env_out.team_a_score_delta.astype(jnp.float32),
                team_b_score_delta=env_out.team_b_score_delta.astype(jnp.float32),
                pass_attempts=env_out.pass_attempt.astype(jnp.int8),
                completed_passes=env_out.completed_pass.astype(jnp.int8),
                assists=env_out.assist.astype(jnp.int8),
                turnovers=env_out.turnover.astype(jnp.int8),
                clearance_events=env_out.clearance_event.astype(jnp.int8),
                clearance_elapsed_steps=env_out.clearance_elapsed_steps.astype(jnp.int32),
                turnovers_before_clearance=env_out.turnover_before_clearance.astype(jnp.int8),
                check_opportunities=env_out.check_opportunity.astype(jnp.int8),
                check_setup_opportunities=env_out.check_setup_opportunity.astype(jnp.int8),
                check_setup_steps=env_out.check_setup_step.astype(jnp.int8),
                check_pickups=env_out.check_pickup.astype(jnp.int8),
                **_build_check_transition_metrics(
                    static, env_out, ~state.episode_ended.astype(jnp.bool_), jnp
                ),
                check_violations=env_out.check_violation.astype(jnp.int8),
                check_space_offense_violations=env_out.check_space_offense_violation.astype(jnp.int8),
                check_space_defense_violations=env_out.check_space_defense_violation.astype(jnp.int8),
                check_space_double_violations=env_out.check_space_double_violation.astype(jnp.int8),
                check_space_random_resolutions=env_out.check_space_random_resolution.astype(jnp.int8),
                check_pickup_steps=env_out.check_pickup_steps.astype(jnp.int32),
                possession_ended=env_out.possession_ended.astype(jnp.int8),
                completed_possession_live_steps=(
                    env_out.completed_possession_live_steps.astype(jnp.int32)
                ),
                **shot_metrics,
                **rebound_metrics,
                **_build_intent_transition_metrics(state),
                offensive_three_seconds=env_out.offensive_three_seconds.astype(jnp.int8),
                defensive_lane_violations=env_out.defensive_lane_violation.astype(jnp.int8),
                terminal_episode_steps=env_out.terminal_episode_steps.astype(jnp.int32),
                offense_score=env_out.state.offense_score,
                defense_score=env_out.state.defense_score,
            )
            active_step = ~state.episode_ended.astype(jnp.bool_)
            next_completed_pass_boundary = (
                active_step
                & (~env_out.done.astype(jnp.bool_))
                & env_out.completed_pass.astype(jnp.bool_)
            )
            next_offensive_rebound_boundary = (
                active_step
                & (~env_out.done.astype(jnp.bool_))
                & env_out.offensive_rebound.astype(jnp.bool_)
            )
            return (
                env_out.state,
                key,
                next_completed_pass_boundary,
                next_offensive_rebound_boundary,
            ), trace

        (final_state, _, _, _), trace = jax.lax.scan(
            _scan_step,
            (
                initial_state,
                rollout_key,
                initial_completed_pass_boundary,
                initial_offensive_rebound_boundary,
            ),
            xs=None,
            length=int(horizon),
        )
        return final_state, trace

    return jax.jit(_runner, static_argnums=(5, 6, 9, 10))


def build_compiled_deploy_eval_runner(
    jax, jnp, spec: ActorCriticSpec, *, game_clock_mode: bool = False
):
    step_batch = step_batch_game_clock if game_clock_mode else step_batch_minimal

    """Build fixed-seed, same-policy, sampled-action deploy evaluation."""

    def _runner(
        static,
        initial_state,
        params,
        rollout_key,
        horizon: int,
        selector_active: bool,
        selector_multiselect_enabled: bool,
        selector_min_play_steps: int,
    ):
        offense_ids, defense_ids = resolve_team_player_ids(static, jax, jnp)
        n_players = int(static.role_encoding.shape[0])
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        initial_totals = DeployEvalTotals(
            *(
                jnp.zeros(SHOT_DEFENSE_SHAPE, dtype=jnp.float32)
                if field == "shot_defense_diagnostics" else
                jnp.zeros(PRESSURE_SHAPE, dtype=jnp.float32)
                if field == "pressure_diagnostics" else
                jnp.zeros(initial_state.episode_ended.shape, dtype=jnp.float32)
                if field in _DEPLOY_EVAL_PER_EPISODE_CLOCK_FIELDS
                else zero
                for field in DeployEvalTotals._fields
            )
        )
        initial_block_metrics = empty_block_metric_state(initial_state.episode_ended.shape[0], jnp)
        initial_rebound_totals = zero_rebound_diagnostic_totals_like(zero, jnp)
        initial_completed_pass_boundary = jnp.zeros(
            initial_state.episode_ended.shape,
            dtype=jnp.bool_,
        )
        initial_offensive_rebound_boundary = jnp.zeros_like(
            initial_completed_pass_boundary
        )

        def _scan_step(carry, _):
            (
                state,
                key,
                completed_pass_boundary,
                offensive_rebound_boundary,
                totals,
                rebound_totals,
                block_metrics,
            ) = carry
            key, env_key = jax.random.split(key, 2)
            offense_key = jax.random.fold_in(key, 101)
            defense_key = jax.random.fold_in(key, 202)
            active_step = ~state.episode_ended.astype(jnp.bool_)
            training_role_flags = build_training_role_flags_batch(static, state, jnp)
            selector_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                training_role_flags,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(getattr(spec, "rebound_target_observation_features", True)),
                multi_possession_features=bool(getattr(spec, "multi_possession_features", False)),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            state, training_selector_metrics = _maybe_apply_deterministic_selector_segment_start_for_role(
                static,
                state,
                params,
                selector_obs,
                training_role_flags,
                selector_active,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )
            opponent_role_flags = build_opponent_role_flags_batch(static, state, jnp)
            opponent_selector_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                opponent_role_flags,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(
                    getattr(spec, "rebound_target_observation_features", True)
                ),
                multi_possession_features=bool(
                    getattr(spec, "multi_possession_features", False)
                ),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            state, opponent_selector_metrics = _maybe_apply_deterministic_selector_segment_start_for_role(
                static,
                state,
                params,
                opponent_selector_obs,
                opponent_role_flags,
                selector_active,
                selector_multiselect_enabled,
                completed_pass_boundary,
                offensive_rebound_boundary,
                selector_min_play_steps,
                jax,
                jnp,
                spec,
            )
            selector_metrics = {
                name: training_selector_metrics[name] + opponent_selector_metrics[name]
                for name in training_selector_metrics
            }

            full_action_mask = build_action_masks_batch(static, state, jnp)
            offense_action_mask = full_action_mask[:, offense_ids, :]
            defense_action_mask = full_action_mask[:, defense_ids, :]
            offense_obs = build_policy_observation_batch(
                static,
                state,
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(getattr(spec, "rebound_target_observation_features", True)),
                multi_possession_features=bool(getattr(spec, "multi_possession_features", False)),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            defense_obs = build_policy_observation_batch_with_role_flag(
                static,
                state,
                build_opponent_role_flags_batch(static, state, jnp),
                jnp,
                model_type=spec.model_type,
                rebound_win_prob_features=bool(spec.rebound_win_prob_features),
                rebound_target_observation_features=bool(getattr(spec, "rebound_target_observation_features", True)),
                multi_possession_features=bool(getattr(spec, "multi_possession_features", False)),
                shooting_skill_features=int(getattr(spec, 'observation_schema_version', 1)) >= 7,
                team_clearance_features=(int(getattr(spec, "observation_schema_version", 1)) >= 6),
                check_clearance_features=(
                    int(getattr(spec, "observation_schema_version", 1)) >= 5
                ),
            )
            offense_out = run_actor_critic(
                params,
                offense_obs,
                offense_action_mask,
                spec,
                offense_key,
                jax,
                jnp,
                intent_context=build_policy_intent_context_batch(static, state, jnp),
                ball_holder=state.ball_holder,
                controlled_player_ids=offense_ids,
            )
            defense_out = run_actor_critic(
                params,
                defense_obs,
                defense_action_mask,
                spec,
                defense_key,
                jax,
                jnp,
                intent_context=build_policy_intent_context_batch_with_role_flag(
                    static,
                    state,
                    build_opponent_role_flags_batch(static, state, jnp),
                    jnp,
                ),
                ball_holder=state.ball_holder,
                controlled_player_ids=defense_ids,
            )
            full_actions = assemble_full_actions_jax(
                offense_out["sampled_actions"],
                defense_out["sampled_actions"],
                offense_ids,
                defense_ids,
                n_players,
                jnp,
            )
            env_keys = jax.random.split(env_key, initial_state.positions.shape[0])
            env_out = step_batch(
                static,
                state,
                full_actions,
                env_keys,
                jax,
                jnp,
            )
            turnover_metrics = _build_turnover_transition_metrics(static, env_out, jnp)
            shot_metrics = _build_shot_type_transition_metrics(static, env_out, jnp)
            spatial_metrics = _build_spatial_step_metrics(static, state, active_step, jnp)
            check_role_metrics = _build_check_transition_metrics(
                static, env_out, active_step, jnp
            )

            def _active_sum(value):
                value = jnp.asarray(value, dtype=jnp.float32)
                return jnp.sum(jnp.where(active_step, value, jnp.zeros_like(value)))

            def _active_vector(value):
                value = jnp.asarray(value, dtype=jnp.float32)
                return jnp.where(active_step, value, jnp.zeros_like(value))

            clock_transition = _game_clock_transition_metrics(
                static,
                state,
                env_out,
                active_step,
                game_clock_mode=game_clock_mode,
                jnp=jnp,
            )
            clock_segment = clock_transition["regulation_clock_segment"]
            in_overtime = clock_transition["clock_period_index"] > 0

            shot_defense_step = build_shot_defense_diagnostics(static, env_out, active_step, jnp)
            next_block_metrics = advance_block_metrics(
                block_metrics, shot_defense_step, active=active_step,
                episode_start=state.step_count == 0,
                possession_ended=env_out.possession_ended.astype(jnp.bool_),
                done=env_out.done.astype(jnp.bool_),
                truncated=env_out.truncated.astype(jnp.bool_),
                training_role=training_role_flags, xp=jnp,
            )
            step_totals = DeployEvalTotals(
                shot_defense_diagnostics=jnp.sum(shot_defense_step, axis=0),
                pressure_diagnostics=jnp.sum(build_pressure_diagnostics(static, state, active_step, jnp), axis=0),
                active_steps=jnp.sum(active_step.astype(jnp.float32)),
                completed_episode_steps=_active_sum(env_out.terminal_episode_steps),
                offense_reward=_active_sum(jnp.sum(env_out.rewards[:, offense_ids], axis=1)),
                defense_reward=_active_sum(jnp.sum(env_out.rewards[:, defense_ids], axis=1)),
                game_reward=_active_sum(jnp.sum(env_out.game_reward[:, offense_ids], axis=1)),
                winner_reward=_active_sum(
                    jnp.sum(env_out.winner_reward[:, offense_ids], axis=1)
                ),
                auxiliary_reward=_active_sum(
                    jnp.sum(env_out.auxiliary_reward[:, offense_ids], axis=1)
                ),
                team_a_score_delta=_active_sum(env_out.team_a_score_delta),
                team_b_score_delta=_active_sum(env_out.team_b_score_delta),
                pass_attempts=_active_sum(env_out.pass_attempt),
                completed_passes=_active_sum(env_out.completed_pass),
                assists=_active_sum(env_out.assist),
                turnovers=_active_sum(env_out.turnover),
                turnover_pass_out_of_bounds=_active_sum(
                    turnover_metrics["turnover_pass_out_of_bounds"]
                ),
                turnover_intercepted=_active_sum(turnover_metrics["turnover_intercepted"]),
                turnover_defender_pressure=_active_sum(
                    turnover_metrics["turnover_defender_pressure"]
                ),
                turnover_move_out_of_bounds=_active_sum(
                    turnover_metrics["turnover_move_out_of_bounds"]
                ),
                turnover_shot_clock=_active_sum(turnover_metrics["turnover_shot_clock"]),
                turnover_offensive_three_seconds=_active_sum(
                    turnover_metrics["turnover_offensive_three_seconds"]
                ),
                turnover_clearance_violation=_active_sum(
                    turnover_metrics["turnover_clearance_violation"]
                ),
                clearance_events=_active_sum(env_out.clearance_event),
                clearance_elapsed_steps=_active_sum(env_out.clearance_elapsed_steps),
                turnovers_before_clearance=_active_sum(
                    env_out.turnover_before_clearance
                ),
                check_opportunities=_active_sum(env_out.check_opportunity),
                check_setup_opportunities=_active_sum(env_out.check_setup_opportunity),
                check_setup_steps=_active_sum(env_out.check_setup_step),
                check_pickups=_active_sum(env_out.check_pickup),
                check_violations=_active_sum(env_out.check_violation),
                check_space_offense_violations=_active_sum(env_out.check_space_offense_violation),
                check_space_defense_violations=_active_sum(env_out.check_space_defense_violation),
                check_space_double_violations=_active_sum(env_out.check_space_double_violation),
                check_space_random_resolutions=_active_sum(env_out.check_space_random_resolution),
                check_pickup_steps=_active_sum(env_out.check_pickup_steps),
                completed_possessions=_active_sum(env_out.possession_ended),
                completed_possession_live_steps=_active_sum(
                    env_out.completed_possession_live_steps
                ),
                spatial_live_steps=_active_sum(spatial_metrics["spatial_live_steps"]),
                spatial_all_player_pair_distance=_active_sum(
                    spatial_metrics["spatial_all_player_pair_distance"]
                ),
                spatial_offense_teammate_pair_distance=_active_sum(
                    spatial_metrics["spatial_offense_teammate_pair_distance"]
                ),
                spatial_defense_teammate_pair_distance=_active_sum(
                    spatial_metrics["spatial_defense_teammate_pair_distance"]
                ),
                spatial_boundary_player_fraction=_active_sum(
                    spatial_metrics["spatial_boundary_player_fraction"]
                ),
                spatial_corner_player_fraction=_active_sum(
                    spatial_metrics["spatial_corner_player_fraction"]
                ),
                spatial_ball_handler_samples=_active_sum(
                    spatial_metrics["spatial_ball_handler_samples"]
                ),
                spatial_ball_handler_nearest_defender_distance=_active_sum(
                    spatial_metrics["spatial_ball_handler_nearest_defender_distance"]
                ),
                spatial_ball_handler_pressured=_active_sum(
                    spatial_metrics["spatial_ball_handler_pressured"]
                ),
                spatial_offense_nearest_defender_distance=_active_sum(
                    spatial_metrics["spatial_offense_nearest_defender_distance"]
                ),
                spatial_unguarded_offense_fraction=_active_sum(
                    spatial_metrics["spatial_unguarded_offense_fraction"]
                ),
                spatial_team_centroid_distance=_active_sum(
                    spatial_metrics["spatial_team_centroid_distance"]
                ),
                shot_attempts=_active_sum(shot_metrics["shot_attempts"]),
                shot_makes=_active_sum(shot_metrics["shot_makes"]),
                shot_dunks=_active_sum(shot_metrics["shot_dunks"]),
                shot_twos=_active_sum(shot_metrics["shot_twos"]),
                shot_threes=_active_sum(shot_metrics["shot_threes"]),
                rebound_attempts=_active_sum(env_out.rebound_attempt),
                offensive_rebounds=_active_sum(env_out.offensive_rebound),
                defensive_rebounds=_active_sum(env_out.defensive_rebound),
                rebound_global_contests=_active_sum(env_out.rebound_global_contest),
                shot_clock_reset_14=_active_sum(env_out.shot_clock_reset_14),
                rebound_reward_advance_count=_active_sum(
                    jnp.abs(env_out.rebound_reward_advance) > 0.0
                ),
                rebound_reward_advance_total=_active_sum(env_out.rebound_reward_advance),
                rebound_reward_settlement_total=_active_sum(
                    env_out.rebound_reward_settlement
                ),
                offensive_three_seconds=_active_sum(env_out.offensive_three_seconds),
                defensive_lane_violations=_active_sum(env_out.defensive_lane_violation),
                selector_applied=_active_sum(selector_metrics["selector_applied"]),
                selector_boundary_episode_start=_active_sum(
                    selector_metrics["selector_boundary_episode_start"]
                ),
                selector_boundary_possession_start=_active_sum(
                    selector_metrics["selector_boundary_possession_start"]
                ),
                selector_boundary_commitment_timeout=_active_sum(
                    selector_metrics["selector_boundary_commitment_timeout"]
                ),
                selector_boundary_completed_pass=_active_sum(
                    selector_metrics["selector_boundary_completed_pass"]
                ),
                selector_boundary_offensive_rebound=_active_sum(
                    selector_metrics["selector_boundary_offensive_rebound"]
                ),
                elapsed_game_clock_seconds=_active_vector(
                    env_out.state.elapsed_game_clock_seconds
                    - state.elapsed_game_clock_seconds
                ) if game_clock_mode else _active_vector(0.0),
                completed_possession_game_clock_seconds=_active_vector(
                    env_out.completed_possession_game_clock_seconds
                ) if game_clock_mode else _active_vector(0.0),
                team_a_completed_offensive_possessions=_active_vector(
                    env_out.possession_ended.astype(jnp.bool_)
                    & (state.offense_team == TEAM_A)
                ),
                team_b_completed_offensive_possessions=_active_vector(
                    env_out.possession_ended.astype(jnp.bool_)
                    & (state.offense_team == TEAM_B)
                ),
                regulation_completions=clock_transition["regulation_completed"].astype(jnp.float32),
                overtime_period_starts=clock_transition["overtime_period_started"].astype(jnp.float32),
                terminal_overtime_periods=clock_transition["terminal_overtime_periods"].astype(jnp.float32),
                terminal_game_clock_seconds_remaining=clock_transition[
                    "terminal_game_clock_seconds_remaining"
                ].astype(jnp.float32),
                terminal_completed_possessions=clock_transition[
                    "terminal_completed_possessions"
                ].astype(jnp.float32),
                regulation_segment_1_team_a_points=jnp.where(
                    clock_segment == 0, env_out.team_a_score_delta, 0.0
                ).astype(jnp.float32),
                regulation_segment_1_team_b_points=jnp.where(
                    clock_segment == 0, env_out.team_b_score_delta, 0.0
                ).astype(jnp.float32),
                regulation_segment_2_team_a_points=jnp.where(
                    clock_segment == 1, env_out.team_a_score_delta, 0.0
                ).astype(jnp.float32),
                regulation_segment_2_team_b_points=jnp.where(
                    clock_segment == 1, env_out.team_b_score_delta, 0.0
                ).astype(jnp.float32),
                regulation_segment_3_team_a_points=jnp.where(
                    clock_segment == 2, env_out.team_a_score_delta, 0.0
                ).astype(jnp.float32),
                regulation_segment_3_team_b_points=jnp.where(
                    clock_segment == 2, env_out.team_b_score_delta, 0.0
                ).astype(jnp.float32),
                regulation_segment_4_team_a_points=jnp.where(
                    clock_segment == 3, env_out.team_a_score_delta, 0.0
                ).astype(jnp.float32),
                regulation_segment_4_team_b_points=jnp.where(
                    clock_segment == 3, env_out.team_b_score_delta, 0.0
                ).astype(jnp.float32),
                overtime_team_a_points=jnp.where(
                    in_overtime, env_out.team_a_score_delta, 0.0
                ).astype(jnp.float32),
                overtime_team_b_points=jnp.where(
                    in_overtime, env_out.team_b_score_delta, 0.0
                ).astype(jnp.float32),
                learner_check_opportunities=_active_sum(
                    check_role_metrics["learner_check_opportunities"]
                ),
                opponent_check_opportunities=_active_sum(
                    check_role_metrics["opponent_check_opportunities"]
                ),
                learner_check_pickups=_active_sum(
                    check_role_metrics["learner_check_pickups"]
                ),
                opponent_check_pickups=_active_sum(
                    check_role_metrics["opponent_check_pickups"]
                ),
            )
            next_totals = DeployEvalTotals(
                *(
                    getattr(totals, field) + getattr(step_totals, field)
                    for field in DeployEvalTotals._fields
                )
            )
            next_rebound_totals = _accumulate_rebound_diagnostic_totals(
                rebound_totals,
                env_out.rebound_diagnostics,
                active_step,
                jnp,
            )
            next_completed_pass_boundary = (
                active_step
                & (~env_out.done.astype(jnp.bool_))
                & env_out.completed_pass.astype(jnp.bool_)
            )
            next_offensive_rebound_boundary = (
                active_step
                & (~env_out.done.astype(jnp.bool_))
                & env_out.offensive_rebound.astype(jnp.bool_)
            )
            return (
                env_out.state,
                key,
                next_completed_pass_boundary,
                next_offensive_rebound_boundary,
                next_totals,
                next_rebound_totals,
                next_block_metrics,
            ), None

        (final_state, _, _, _, totals, rebound_totals, block_metrics), _ = jax.lax.scan(
            _scan_step,
            (
                initial_state,
                rollout_key,
                initial_completed_pass_boundary,
                initial_offensive_rebound_boundary,
                initial_totals,
                initial_rebound_totals,
                initial_block_metrics,
            ),
            xs=None,
            length=int(horizon),
        )
        return DeployEvalOutput(
            final_state=final_state,
            totals=totals,
            rebound_diagnostic_totals=rebound_totals,
            block_metric_totals=block_metrics.totals,
        )

    return jax.jit(_runner, static_argnums=(4, 6, 7))


def summarize_deploy_eval_outputs(
    outputs: Sequence[DeployEvalOutput],
    *,
    batch_size: int,
) -> dict[str, float | int]:
    if not outputs:
        raise ValueError("At least one deploy eval output is required.")

    totals = {
        field: float(
            sum(
                float(
                    np.asarray(
                        getattr(output.totals, field), dtype=np.float64
                    ).sum()
                )
                for output in outputs
            )
        )
        for field in DeployEvalTotals._fields
    }
    rebound_totals = ReboundDiagnosticTotals(
        *(
            sum(
                float(
                    np.asarray(
                        getattr(output.rebound_diagnostic_totals, field),
                        dtype=np.float64,
                    )
                )
                for output in outputs
            )
            for field in ReboundDiagnosticTotals._fields
        )
    )
    episode_count = int(len(outputs) * int(batch_size))
    ended_count = int(
        sum(
            int(np.asarray(output.final_state.episode_ended, dtype=np.int32).sum())
            for output in outputs
        )
    )
    safety_truncated_count = int(
        sum(
            int(
                np.asarray(
                    getattr(
                        output.final_state,
                        "episode_truncated",
                        np.zeros_like(output.final_state.episode_ended),
                    ),
                    dtype=np.int32,
                ).sum()
            )
            for output in outputs
        )
    )
    safety_truncated_steps = float(
        sum(
            float(
                (
                    np.asarray(
                        getattr(
                            output.final_state,
                            "episode_truncated",
                            np.zeros_like(output.final_state.episode_ended),
                        ),
                        dtype=np.float64,
                    )
                    * np.asarray(
                        getattr(
                            output.final_state,
                            "step_count",
                            np.zeros_like(output.final_state.episode_ended),
                        ),
                        dtype=np.float64,
                    )
                ).sum()
            )
            for output in outputs
        )
    )
    completed_episode_count = int(ended_count - safety_truncated_count)
    horizon_truncated_count = int(episode_count - ended_count)
    def _rate(numerator: float, denominator: float) -> float:
        return float(numerator / denominator) if denominator > 0.0 else 0.0

    def _per_episode(value: float) -> float:
        return _rate(value, float(episode_count))

    rebound_attempts = totals["rebound_attempts"]
    offensive_rebound_rate = _rate(totals["offensive_rebounds"], rebound_attempts)
    defensive_rebound_rate = _rate(totals["defensive_rebounds"], rebound_attempts)
    shot_attempts = totals["shot_attempts"]
    pass_attempts = totals["pass_attempts"]
    turnovers = totals["turnovers"]
    metrics: dict[str, float | int] = {
        "batch_count": int(len(outputs)),
        "batch_size": int(batch_size),
        "episode_count": episode_count,
        "completed_episode_count": completed_episode_count,
        "truncated_episode_count": int(
            safety_truncated_count + horizon_truncated_count
        ),
        "safety_truncated_episode_count": safety_truncated_count,
        "horizon_truncated_episode_count": horizon_truncated_count,
        "completion_rate": _rate(completed_episode_count, episode_count),
        "active_step_count": int(totals["active_steps"]),
        "mean_steps_per_episode": _per_episode(totals["active_steps"]),
        "mean_completed_episode_length": _rate(
            totals["completed_episode_steps"] - safety_truncated_steps,
            completed_episode_count,
        ),
        "completed_possession_count": int(totals["completed_possessions"]),
        "completed_possession_live_steps": int(
            totals["completed_possession_live_steps"]
        ),
        "mean_live_steps_per_completed_possession": _rate(
            totals["completed_possession_live_steps"],
            totals["completed_possessions"],
        ),
        "spatial_live_step_count": int(totals["spatial_live_steps"]),
        "mean_live_all_player_pair_distance": _rate(
            totals["spatial_all_player_pair_distance"],
            totals["spatial_live_steps"],
        ),
        "mean_live_offense_teammate_pair_distance": _rate(
            totals["spatial_offense_teammate_pair_distance"],
            totals["spatial_live_steps"],
        ),
        "mean_live_defense_teammate_pair_distance": _rate(
            totals["spatial_defense_teammate_pair_distance"],
            totals["spatial_live_steps"],
        ),
        "mean_live_boundary_player_fraction": _rate(
            totals["spatial_boundary_player_fraction"],
            totals["spatial_live_steps"],
        ),
        "mean_live_corner_player_fraction": _rate(
            totals["spatial_corner_player_fraction"],
            totals["spatial_live_steps"],
        ),
        "mean_live_ball_handler_nearest_defender_distance": _rate(
            totals["spatial_ball_handler_nearest_defender_distance"],
            totals["spatial_ball_handler_samples"],
        ),
        "live_ball_handler_pressure_rate": _rate(
            totals["spatial_ball_handler_pressured"],
            totals["spatial_ball_handler_samples"],
        ),
        "mean_live_offense_nearest_defender_distance": _rate(
            totals["spatial_offense_nearest_defender_distance"],
            totals["spatial_live_steps"],
        ),
        "mean_live_unguarded_offense_fraction": _rate(
            totals["spatial_unguarded_offense_fraction"],
            totals["spatial_live_steps"],
        ),
        "mean_live_team_centroid_distance": _rate(
            totals["spatial_team_centroid_distance"],
            totals["spatial_live_steps"],
        ),
        "mean_offense_reward_per_episode": _per_episode(totals["offense_reward"]),
        "mean_defense_reward_per_episode": _per_episode(totals["defense_reward"]),
        "game_reward_total": totals["game_reward"],
        "mean_game_reward_per_episode": _per_episode(totals["game_reward"]),
        "winner_reward_total": totals["winner_reward"],
        "mean_winner_reward_per_episode": _per_episode(totals["winner_reward"]),
        "auxiliary_reward_total": totals["auxiliary_reward"],
        "team_a_score_delta_total": totals["team_a_score_delta"],
        "team_b_score_delta_total": totals["team_b_score_delta"],
        "pass_attempts": int(pass_attempts),
        "completed_passes": int(totals["completed_passes"]),
        "assists": int(totals["assists"]),
        "pass_completion_rate": _rate(totals["completed_passes"], pass_attempts),
        "assist_per_completed_pass_rate": _rate(
            totals["assists"], totals["completed_passes"]
        ),
        "passes_per_episode": _per_episode(pass_attempts),
        "completed_passes_per_episode": _per_episode(totals["completed_passes"]),
        "assists_per_episode": _per_episode(totals["assists"]),
        "turnovers": int(turnovers),
        "turnovers_per_episode": _per_episode(turnovers),
        "check_opportunity_count": int(totals["check_opportunities"]),
        "check_setup_opportunity_count": int(totals["check_setup_opportunities"]),
        "check_setup_steps_total": int(totals["check_setup_steps"]),
        "check_setup_mean_executed_steps": _rate(
            totals["check_setup_steps"], totals["check_setup_opportunities"]
        ),
        "check_pickup_count": int(totals["check_pickups"]),
        "check_violation_count": int(totals["check_violations"]),
        "check_space_offense_violation_count": int(
            totals["check_space_offense_violations"]
        ),
        "check_space_defense_violation_count": int(
            totals["check_space_defense_violations"]
        ),
        "check_space_double_violation_count": int(
            totals["check_space_double_violations"]
        ),
        "check_space_random_resolution_count": int(
            totals["check_space_random_resolutions"]
        ),
        "check_space_defense_violation_rate": _rate(
            totals["check_space_defense_violations"],
            totals["check_setup_opportunities"],
        ),
        "check_pickup_rate": _rate(
            totals["check_pickups"], totals["check_opportunities"]
        ),
        "check_mean_pickup_steps": _rate(
            totals["check_pickup_steps"], totals["check_pickups"]
        ),
        "shot_attempts": int(shot_attempts),
        "shot_makes": int(totals["shot_makes"]),
        "shot_make_rate": _rate(totals["shot_makes"], shot_attempts),
        "shot_dunk_attempts": int(totals["shot_dunks"]),
        "shot_two_attempts": int(totals["shot_twos"]),
        "shot_three_attempts": int(totals["shot_threes"]),
        "shot_dunk_share": _rate(totals["shot_dunks"], shot_attempts),
        "shot_two_share": _rate(totals["shot_twos"], shot_attempts),
        "shot_three_share": _rate(totals["shot_threes"], shot_attempts),
        "shots_per_episode": _per_episode(shot_attempts),
        "rebound_attempts": int(rebound_attempts),
        "offensive_rebounds": int(totals["offensive_rebounds"]),
        "defensive_rebounds": int(totals["defensive_rebounds"]),
        "offensive_rebound_rate": offensive_rebound_rate,
        "defensive_rebound_rate": defensive_rebound_rate,
        "rebound_global_contest_count": int(totals["rebound_global_contests"]),
        "rebound_global_contest_rate": _rate(
            totals["rebound_global_contests"], rebound_attempts
        ),
        "shot_clock_reset_14_count": int(totals["shot_clock_reset_14"]),
        "rebound_reward_advance_count": int(totals["rebound_reward_advance_count"]),
        "rebound_reward_advance_total": totals["rebound_reward_advance_total"],
        "rebound_reward_settlement_total": totals["rebound_reward_settlement_total"],
        "offensive_three_seconds": int(totals["offensive_three_seconds"]),
        "defensive_lane_violations": int(totals["defensive_lane_violations"]),
        "selector_applied_count": int(totals["selector_applied"]),
        "selector_applied_per_episode": _per_episode(totals["selector_applied"]),
        "selector_boundary_episode_start_count": int(
            totals["selector_boundary_episode_start"]
        ),
        "selector_boundary_possession_start_count": int(
            totals["selector_boundary_possession_start"]
        ),
        "selector_boundary_commitment_timeout_count": int(
            totals["selector_boundary_commitment_timeout"]
        ),
        "selector_boundary_completed_pass_count": int(
            totals["selector_boundary_completed_pass"]
        ),
        "selector_boundary_offensive_rebound_count": int(
            totals["selector_boundary_offensive_rebound"]
        ),
    }
    metrics.update(
        summarize_check_pickup_metrics(
            totals["check_opportunities"],
            totals["check_pickups"],
            totals["learner_check_opportunities"],
            totals["learner_check_pickups"],
            totals["opponent_check_opportunities"],
            totals["opponent_check_pickups"],
        )
    )
    reason_fields = {
        "pass_out_of_bounds": "turnover_pass_out_of_bounds",
        "intercepted": "turnover_intercepted",
        "defender_pressure": "turnover_defender_pressure",
        "move_out_of_bounds": "turnover_move_out_of_bounds",
        "shot_clock": "turnover_shot_clock",
        "offensive_three_seconds": "turnover_offensive_three_seconds",
        "clearance_violation": "turnover_clearance_violation",
    }
    for reason, field in reason_fields.items():
        metrics[f"turnover_{reason}_count"] = int(totals[field])
        metrics[f"turnover_{reason}_share"] = _rate(totals[field], turnovers)

    metrics.update(summarize_rebound_diagnostics(rebound_totals))
    metrics["rebound_softmax_empirical_gap_offense"] = float(
        offensive_rebound_rate - metrics["rebound_softmax_win_rate_offense"]
    )
    metrics["rebound_softmax_empirical_gap_defense"] = float(
        defensive_rebound_rate - metrics["rebound_softmax_win_rate_defense"]
    )

    def _masked_clock_total(field: str, *, completed: bool) -> float:
        total = 0.0
        for output in outputs:
            ended = np.asarray(output.final_state.episode_ended, dtype=bool).reshape(-1)
            truncated = np.asarray(
                getattr(
                    output.final_state,
                    "episode_truncated",
                    np.zeros_like(ended),
                ),
                dtype=bool,
            ).reshape(-1)
            completed_mask = ended & (~truncated)
            mask = completed_mask if completed else ~completed_mask
            values = np.asarray(getattr(output.totals, field), dtype=np.float64).reshape(-1)
            if values.size == 1 and mask.size != 1:
                values = np.broadcast_to(values, mask.shape)
            total += float(values[mask].sum())
        return total

    def _masked_final_score(field: str, *, completed: bool) -> float:
        total = 0.0
        for output in outputs:
            ended = np.asarray(output.final_state.episode_ended, dtype=bool).reshape(-1)
            truncated = np.asarray(
                getattr(
                    output.final_state,
                    "episode_truncated",
                    np.zeros_like(ended),
                ),
                dtype=bool,
            ).reshape(-1)
            completed_mask = ended & (~truncated)
            mask = completed_mask if completed else ~completed_mask
            fallback_field = (
                "offense_score" if field == "team_a_score" else "defense_score"
            )
            values = np.asarray(
                getattr(
                    output.final_state,
                    field,
                    getattr(output.final_state, fallback_field),
                ),
                dtype=np.float64,
            ).reshape(-1)
            total += float(values[mask].sum())
        return total

    completed_elapsed_seconds = _masked_clock_total(
        "elapsed_game_clock_seconds", completed=True
    )
    completed_team_a_possessions = _masked_clock_total(
        "team_a_completed_offensive_possessions", completed=True
    )
    completed_team_b_possessions = _masked_clock_total(
        "team_b_completed_offensive_possessions", completed=True
    )
    completed_possession_clock_seconds = _masked_clock_total(
        "completed_possession_game_clock_seconds", completed=True
    )
    completed_team_a_points = _masked_final_score("team_a_score", completed=True)
    completed_team_b_points = _masked_final_score("team_b_score", completed=True)
    completed_overtime_periods = _masked_clock_total(
        "terminal_overtime_periods", completed=True
    )
    overtime_game_count = 0
    for output in outputs:
        ended = np.asarray(output.final_state.episode_ended, dtype=bool).reshape(-1)
        truncated = np.asarray(
            getattr(output.final_state, "episode_truncated", np.zeros_like(ended)),
            dtype=bool,
        ).reshape(-1)
        overtime_round = np.asarray(
            getattr(output.final_state, "overtime_round", np.zeros_like(ended)),
            dtype=np.int32,
        ).reshape(-1)
        overtime_game_count += int(((ended & (~truncated)) & (overtime_round > 0)).sum())

    completed_possession_count_clock = (
        completed_team_a_possessions + completed_team_b_possessions
    )
    metrics.update(
        {
            "clock_elapsed_game_clock_seconds_completed_games": completed_elapsed_seconds,
            "clock_completed_possessions_per_completed_game": _rate(
                completed_possession_count_clock, completed_episode_count
            ),
            "clock_team_a_offensive_efficiency_points_per_possession": _rate(
                completed_team_a_points, completed_team_a_possessions
            ),
            "clock_team_b_offensive_efficiency_points_per_possession": _rate(
                completed_team_b_points, completed_team_b_possessions
            ),
            "clock_team_a_pace_completed_offensive_possessions_per_game_minute": _rate(
                completed_team_a_possessions, completed_elapsed_seconds / 60.0
            ),
            "clock_team_b_pace_completed_offensive_possessions_per_game_minute": _rate(
                completed_team_b_possessions, completed_elapsed_seconds / 60.0
            ),
            "clock_mean_completed_possession_game_clock_seconds": _rate(
                completed_possession_clock_seconds, completed_possession_count_clock
            ),
            "clock_regulation_completion_count": int(
                _masked_clock_total("regulation_completions", completed=True)
            ),
            "clock_overtime_game_count": int(overtime_game_count),
            "clock_mean_overtime_periods": _rate(
                completed_overtime_periods, overtime_game_count
            ),
            "clock_mean_terminal_game_clock_seconds_remaining": _rate(
                _masked_clock_total(
                    "terminal_game_clock_seconds_remaining", completed=True
                ),
                completed_episode_count,
            ),
            "clock_elapsed_game_clock_seconds_truncated_games": _masked_clock_total(
                "elapsed_game_clock_seconds", completed=False
            ),
            "clock_completed_possessions_truncated_games": (
                _masked_clock_total(
                    "team_a_completed_offensive_possessions", completed=False
                )
                + _masked_clock_total(
                    "team_b_completed_offensive_possessions", completed=False
                )
            ),
        }
    )
    for segment in range(1, 5):
        team_a_points = _masked_clock_total(
            f"regulation_segment_{segment}_team_a_points", completed=True
        )
        team_b_points = _masked_clock_total(
            f"regulation_segment_{segment}_team_b_points", completed=True
        )
        metrics[f"clock_regulation_segment_{segment}_team_a_points"] = team_a_points
        metrics[f"clock_regulation_segment_{segment}_team_b_points"] = team_b_points
        metrics[
            f"clock_regulation_segment_{segment}_team_a_point_differential"
        ] = team_a_points - team_b_points
    overtime_team_a_points = _masked_clock_total(
        "overtime_team_a_points", completed=True
    )
    overtime_team_b_points = _masked_clock_total(
        "overtime_team_b_points", completed=True
    )
    metrics["clock_overtime_team_a_points"] = overtime_team_a_points
    metrics["clock_overtime_team_b_points"] = overtime_team_b_points
    metrics["clock_overtime_team_a_point_differential"] = (
        overtime_team_a_points - overtime_team_b_points
    )
    block_totals = [output.block_metric_totals for output in outputs
                    if output.block_metric_totals is not None]
    if block_totals:
        metrics.update(summarize_block_metrics(np.asarray(block_totals).sum(axis=0), combined=True))
    shot_defense_totals = [output.totals.shot_defense_diagnostics for output in outputs
                           if output.totals.shot_defense_diagnostics is not None]
    if shot_defense_totals:
        metrics.update(summarize_shot_defense_diagnostics(np.asarray(shot_defense_totals)))
    pressure_totals = [output.totals.pressure_diagnostics for output in outputs
                       if output.totals.pressure_diagnostics is not None]
    if pressure_totals:
        metrics.update(summarize_pressure_diagnostics(np.asarray(pressure_totals)))
    metrics.update(summarize_self_play_scoring(
        completed_team_a_points, completed_team_b_points,
        completed_team_a_possessions, completed_team_b_possessions,
        completed_episode_count, safety_truncated_count + horizon_truncated_count,
    ))
    metrics = separate_scoring_diagnostics(metrics)
    return metrics


def build_jitted_ppo_update_runner(
    jax, jnp, spec: ActorCriticSpec, trainer_config: TrainerConfig, *,
    variable_batch_sizes=False, report_metrics=True,
):
    import optax

    clip_range = jnp.asarray(trainer_config.ppo_clip_range, dtype=jnp.float32)
    value_coef = jnp.asarray(trainer_config.value_coef, dtype=jnp.float32)
    default_entropy_coef = jnp.asarray(trainer_config.entropy_coef, dtype=jnp.float32)
    rebound_critic_policy_coef = jnp.asarray(
        trainer_config.rebound_critic_policy_coef,
        dtype=jnp.float32,
    )
    rebound_critic_value_coef = jnp.asarray(
        trainer_config.rebound_critic_value_coef,
        dtype=jnp.float32,
    )
    rebound_counterfactual_positioning_coef = jnp.asarray(
        trainer_config.rebound_counterfactual_positioning_coef,
        dtype=jnp.float32,
    )
    epochs = int(trainer_config.policy_update_epochs)
    configured_minibatches = max(1, int(getattr(trainer_config, "ppo_minibatches", 1)))
    transform = build_adam_transform(
        optax,
        learning_rate=float(trainer_config.learning_rate),
    )

    def _loss_fn(params, batch: PPOBatch, entropy_coef):
        forward_out = actor_critic_forward(
            params,
            batch.flat_obs,
            spec,
            jnp,
            intent_context={
                "intent_index": batch.policy_intent_index,
                "intent_gate": batch.policy_intent_gate,
            },
            include_rebound_critic=bool(spec.rebound_critic_enabled),
            action_order=batch.action_order,
            teacher_actions=batch.actions,
        )
        masked_out = apply_action_mask(
            forward_out["flat_policy_logits"],
            batch.action_mask,
            spec,
            jax,
            jnp,
        )
        new_selected_log_probs = jnp.take_along_axis(
            masked_out["log_probs"],
            batch.actions[..., None],
            axis=-1,
        )[..., 0]
        old_log_prob_state = jnp.sum(batch.old_selected_log_probs, axis=-1)
        new_log_prob_state = jnp.sum(new_selected_log_probs, axis=-1)
        log_ratio = new_log_prob_state - old_log_prob_state
        ratio = jnp.exp(log_ratio)
        clipped_ratio = jnp.clip(ratio, 1.0 - clip_range, 1.0 + clip_range)
        active_mask = batch.active_mask.astype(jnp.float32)
        loss_weights = batch.loss_weights.astype(jnp.float32)
        loss_denominator = batch.loss_denominator.astype(jnp.float32)
        weight_den = jnp.maximum(jnp.max(loss_denominator), 1.0)

        def _masked_mean(values):
            return jnp.sum(values * loss_weights) / weight_den

        policy_loss = -_masked_mean(
            jnp.minimum(
                ratio * batch.advantages,
                clipped_ratio * batch.advantages,
            )
        )
        value_loss = _masked_mean(jnp.square(forward_out["values"] - batch.returns))
        entropy_bonus = _masked_mean(jnp.mean(masked_out["entropy"], axis=-1))
        # Report mean action entropy independently of the legacy loss scaling.
        # A minibatch retains the full PPO batch's loss denominator, so its
        # entropy_bonus is a contribution to that objective, not a sample mean.
        entropy_weight = jnp.sum(loss_weights)
        policy_entropy = jnp.sum(
            jnp.mean(masked_out["entropy"], axis=-1) * loss_weights
        ) / jnp.maximum(entropy_weight, 1.0)
        approx_kl = _masked_mean((ratio - 1.0) - log_ratio)
        clip_fraction = _masked_mean((jnp.abs(ratio - 1.0) > clip_range).astype(jnp.float32))
        mean_abs_log_ratio = _masked_mean(jnp.abs(log_ratio))
        max_abs_log_ratio = jnp.max(
            jnp.where(active_mask > 0.0, jnp.abs(log_ratio), jnp.zeros_like(log_ratio))
        )
        rebound_aux_mask = batch.rebound_aux_mask.astype(jnp.float32)
        rebound_aux_denominator = jnp.maximum(jnp.sum(rebound_aux_mask), 1.0)
        rebound_positioning_mask = batch.rebound_positioning_mask.astype(jnp.float32)
        old_rebound_log_prob = jnp.sum(
            batch.old_selected_log_probs * rebound_positioning_mask,
            axis=-1,
        )
        new_rebound_log_prob = jnp.sum(
            new_selected_log_probs * rebound_positioning_mask,
            axis=-1,
        )
        rebound_log_ratio = new_rebound_log_prob - old_rebound_log_prob
        rebound_ratio = jnp.exp(rebound_log_ratio)
        rebound_clipped_ratio = jnp.clip(
            rebound_ratio,
            1.0 - clip_range,
            1.0 + clip_range,
        )
        rebound_policy_loss = -(
            jnp.sum(
                jnp.minimum(
                    rebound_ratio * batch.rebound_advantages,
                    rebound_clipped_ratio * batch.rebound_advantages,
                )
                * rebound_aux_mask
            )
            / rebound_aux_denominator
        )
        rebound_value_loss = (
            jnp.sum(
                jnp.square(forward_out["rebound_values"] - batch.rebound_aux_targets)
                * rebound_aux_mask
            )
            / rebound_aux_denominator
        )
        rebound_counterfactual_mask = batch.rebound_counterfactual_mask.astype(jnp.float32)
        rebound_counterfactual_denominator = jnp.maximum(
            jnp.sum(rebound_counterfactual_mask), 1.0
        )
        rebound_counterfactual_log_ratio = (
            new_selected_log_probs - batch.old_selected_log_probs
        )
        rebound_counterfactual_ratio = jnp.exp(rebound_counterfactual_log_ratio)
        rebound_counterfactual_clipped_ratio = jnp.clip(
            rebound_counterfactual_ratio,
            1.0 - clip_range,
            1.0 + clip_range,
        )
        rebound_counterfactual_policy_loss = -(
            jnp.sum(
                jnp.minimum(
                    rebound_counterfactual_ratio * batch.rebound_counterfactual_advantages,
                    rebound_counterfactual_clipped_ratio * batch.rebound_counterfactual_advantages,
                )
                * rebound_counterfactual_mask
            )
            / rebound_counterfactual_denominator
        )
        total_loss = (
            policy_loss
            + (value_coef * value_loss)
            - (entropy_coef * entropy_bonus)
            + (rebound_critic_policy_coef * rebound_policy_loss)
            + (rebound_critic_value_coef * rebound_value_loss)
            + (
                rebound_counterfactual_positioning_coef
                * rebound_counterfactual_policy_loss
            )
        )
        metrics = {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy_bonus": entropy_bonus,
            "policy_entropy": policy_entropy,
            "entropy_coef": entropy_coef,
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
            "mean_abs_log_ratio": mean_abs_log_ratio,
            "max_abs_log_ratio": max_abs_log_ratio,
            "ppo_active_sample_count": jnp.sum(active_mask),
            "ppo_active_sample_fraction": jnp.mean(active_mask),
            "ppo_loss_weight_sum": jnp.sum(loss_weights),
            "ppo_loss_denominator": weight_den,
            "rebound_aux_policy_loss": rebound_policy_loss,
            "rebound_aux_value_loss": rebound_value_loss,
            "rebound_aux_policy_coef": rebound_critic_policy_coef,
            "rebound_aux_value_coef": rebound_critic_value_coef,
            "rebound_aux_sample_count": jnp.sum(rebound_aux_mask),
            "rebound_aux_positioning_player_count": jnp.sum(rebound_positioning_mask),
            "rebound_aux_target_mean": (
                jnp.sum(batch.rebound_aux_targets * rebound_aux_mask)
                / rebound_aux_denominator
            ),
            "rebound_aux_value_mean": (
                jnp.sum(forward_out["rebound_values"] * rebound_aux_mask)
                / rebound_aux_denominator
            ),
            "rebound_aux_approx_kl": (
                jnp.sum(((rebound_ratio - 1.0) - rebound_log_ratio) * rebound_aux_mask)
                / rebound_aux_denominator
            ),
            "rebound_counterfactual_positioning_coef": rebound_counterfactual_positioning_coef,
            "rebound_counterfactual_policy_loss": rebound_counterfactual_policy_loss,
            "rebound_counterfactual_player_count": jnp.sum(rebound_counterfactual_mask),
            "rebound_counterfactual_raw_advantage_mean": (
                jnp.sum(
                    batch.rebound_counterfactual_raw_advantages
                    * rebound_counterfactual_mask
                ) / rebound_counterfactual_denominator
            ),
            "rebound_counterfactual_raw_advantage_abs_mean": (
                jnp.sum(
                    jnp.abs(batch.rebound_counterfactual_raw_advantages)
                    * rebound_counterfactual_mask
                ) / rebound_counterfactual_denominator
            ),
            "rebound_counterfactual_normalized_advantage_mean": (
                jnp.sum(
                    batch.rebound_counterfactual_advantages * rebound_counterfactual_mask
                ) / rebound_counterfactual_denominator
            ),
            "rebound_counterfactual_normalized_advantage_abs_mean": (
                jnp.sum(
                    jnp.abs(batch.rebound_counterfactual_advantages)
                    * rebound_counterfactual_mask
                ) / rebound_counterfactual_denominator
            ),
            "rebound_counterfactual_approx_kl": (
                jnp.sum(
                    ((rebound_counterfactual_ratio - 1.0) - rebound_counterfactual_log_ratio)
                    * rebound_counterfactual_mask
                ) / rebound_counterfactual_denominator
            ),
        }
        return total_loss, metrics

    def _nonempty_epoch(params, opt_state, batch, entropy_coef):
        (_, _), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
            params,
            batch,
            entropy_coef,
        )
        new_params, new_opt_state = optimizer_update(
            params,
            grads,
            opt_state,
            transform=transform,
            optax=optax,
        )
        if not report_metrics:
            return new_params, new_opt_state, {}
        grad_norm = global_norm(grads, optax)
        post_update_loss, metrics = _loss_fn(new_params, batch, entropy_coef)
        metrics = {
            **metrics,
            "grad_norm": grad_norm,
            "total_loss": post_update_loss,
        }
        return new_params, new_opt_state, metrics

    def _single_epoch(params, opt_state, batch, entropy_coef):
        def empty_epoch(_):
            if not report_metrics:
                return params, opt_state, {}
            _, metrics = _loss_fn(params, batch, entropy_coef)
            return params, opt_state, {**metrics, "grad_norm": jnp.asarray(0., dtype=jnp.float32)}

        return jax.lax.cond(
            jnp.sum(batch.active_mask) > 0,
            lambda _: _nonempty_epoch(params, opt_state, batch, entropy_coef),
            empty_epoch, operand=None,
        )

    def _mean_metrics(metric_steps):
        if not report_metrics:
            return {}
        metrics = {
            name: jnp.mean(values)
            for name, values in metric_steps.items()
        }
        # Minibatches can contain different numbers of eligible transitions.
        # Weight the reported entropy by those counts, including empty batches.
        weights = metric_steps["ppo_loss_weight_sum"]
        metrics["policy_entropy"] = jnp.sum(
            metric_steps["policy_entropy"] * weights
        ) / jnp.maximum(jnp.sum(weights), 1.0)
        return metrics

    def _take_minibatch(batch: PPOBatch, indices):
        return PPOBatch(
            *(
                jnp.take(getattr(batch, field), indices, axis=0)
                for field in PPOBatch._fields
            )
        )

    def _full_batch_runner(params, opt_state, batch, update_key, entropy_coef):
        del update_key

        def _epoch_step(carry, _):
            epoch_params, epoch_opt_state = carry
            next_params, next_opt_state, metrics = _single_epoch(
                epoch_params,
                epoch_opt_state,
                batch,
                entropy_coef,
            )
            return (next_params, next_opt_state), metrics

        (next_params, next_opt_state), metrics = jax.lax.scan(
            _epoch_step,
            (params, opt_state),
            xs=None,
            length=epochs,
        )
        final_metrics = {name: values[-1] for name, values in metrics.items()}
        return next_params, next_opt_state, final_metrics

    def _build_minibatch_runner(batch_size: int, minibatches: int):
        if minibatches <= 1:
            return _full_batch_runner
        if minibatches > batch_size:
            raise ValueError(
                "PPO minibatch count must not exceed the compiled PPO batch size: "
                f"batch_size={batch_size}, ppo_minibatches={minibatches}."
            )
        if batch_size % minibatches != 0:
            raise ValueError(
                "PPO minibatch count must evenly divide the compiled PPO batch size: "
                f"batch_size={batch_size}, ppo_minibatches={minibatches}."
            )
        minibatch_count = int(minibatches)
        minibatch_size = batch_size // minibatch_count

        def _minibatch_runner(params, opt_state, batch, update_key, entropy_coef):
            def _epoch_step(carry, epoch_index):
                epoch_params, epoch_opt_state, epoch_key = carry
                epoch_key = jax.random.fold_in(epoch_key, epoch_index)
                permutation = jax.random.permutation(
                    epoch_key,
                    jnp.arange(batch_size, dtype=jnp.int32),
                )
                minibatch_indices = permutation.reshape(minibatch_count, minibatch_size)

                def _minibatch_step(mini_carry, indices):
                    mini_params, mini_opt_state = mini_carry
                    minibatch = _take_minibatch(batch, indices)
                    next_params, next_opt_state, metrics = _single_epoch(
                        mini_params,
                        mini_opt_state,
                        minibatch,
                        entropy_coef,
                    )
                    return (next_params, next_opt_state), metrics

                (next_params, next_opt_state), minibatch_metrics = jax.lax.scan(
                    _minibatch_step,
                    (epoch_params, epoch_opt_state),
                    minibatch_indices,
                )
                return (next_params, next_opt_state, epoch_key), _mean_metrics(minibatch_metrics)

            (next_params, next_opt_state, _), epoch_metrics = jax.lax.scan(
                _epoch_step,
                (params, opt_state, update_key),
                jnp.arange(epochs, dtype=jnp.int32),
            )
            final_metrics = {name: values[-1] for name, values in epoch_metrics.items()}
            return next_params, next_opt_state, final_metrics

        return _minibatch_runner

    runners_by_size = {}
    compiled_batch_size: int | None = None
    compiled_runner = None

    def _runner(params, opt_state, batch, update_key, entropy_coef=None):
        nonlocal compiled_batch_size, compiled_runner
        batch_size = int(batch.flat_obs.shape[0])
        entropy_coef_t = (
            default_entropy_coef
            if entropy_coef is None
            else jnp.asarray(entropy_coef, dtype=jnp.float32)
        )
        if variable_batch_sizes:
            if batch_size not in runners_by_size:
                runners_by_size[batch_size] = jax.jit(_build_minibatch_runner(batch_size, configured_minibatches))
            return runners_by_size[batch_size](params, opt_state, batch, update_key, entropy_coef_t)
        if compiled_batch_size is None:
            compiled_batch_size = batch_size
            compiled_runner = jax.jit(
                _build_minibatch_runner(batch_size, configured_minibatches)
            )
        elif compiled_batch_size != batch_size:
            raise ValueError(
                "PPO update runner was called with a different batch size than it was compiled for: "
                f"expected {compiled_batch_size}, got {batch_size}."
            )
        return compiled_runner(params, opt_state, batch, update_key, entropy_coef_t)

    return _runner, transform


def build_grouped_opponent_update_runner(jax, jnp, spec, trainer_config):
    """Batch equal-sized branches while keeping their parameters, keys and optimizers separate."""
    update, _ = build_jitted_ppo_update_runner(
        jax, jnp, spec, trainer_config, variable_batch_sizes=True, report_metrics=False
    )

    @jax.jit
    def grouped(members, entropy):
        inputs = jax.tree.map(lambda *values: jnp.stack(values), *members)
        params, optimizers, _ = jax.vmap(update, in_axes=(0, 0, 0, 0, None))(*inputs, entropy)
        return tuple(jax.tree.map(lambda x: x[i], (params, optimizers)) for i in range(len(members)))

    def run(members, entropy):
        if len(members) == 1:
            return (update(*members[0], entropy)[:2],)
        return grouped(members, entropy)

    return run


def build_jitted_selector_update_runner(
    jax,
    jnp,
    spec: ActorCriticSpec,
    trainer_config: TrainerConfig,
    *,
    selector_value_coef: float,
    selector_entropy_coef: float,
    selector_usage_reg_coef: float,
    selector_learning_rate: float | None = None,
):
    import optax

    clip_range = jnp.asarray(trainer_config.ppo_clip_range, dtype=jnp.float32)
    value_coef = jnp.asarray(selector_value_coef, dtype=jnp.float32)
    entropy_coef = jnp.asarray(selector_entropy_coef, dtype=jnp.float32)
    usage_reg_coef = jnp.asarray(selector_usage_reg_coef, dtype=jnp.float32)
    transform = build_adam_transform(
        optax,
        learning_rate=(
            float(trainer_config.learning_rate)
            if selector_learning_rate is None
            else float(selector_learning_rate)
        ),
    )

    def _masked_mean(values, mask):
        return jnp.sum(values * mask) / jnp.maximum(jnp.sum(mask), 1.0)

    def _loss_fn(params, batch: SelectorBatch, selector_eps):
        batch_size = int(batch.flat_obs.shape[0])
        neutral_context = {
            "intent_index": jnp.zeros((batch_size,), dtype=jnp.int32),
            "intent_gate": jnp.zeros((batch_size,), dtype=jnp.float32),
        }
        forward_out = actor_critic_forward(
            params,
            batch.flat_obs,
            spec,
            jnp,
            intent_context=neutral_context,
        )
        raw_probs = jax.nn.softmax(forward_out["selector_logits"], axis=-1)
        eps = jnp.clip(jnp.asarray(selector_eps, dtype=jnp.float32), 0.0, 1.0)
        uniform = jnp.full_like(raw_probs, 1.0 / float(max(1, int(spec.num_intents))))
        probs = ((1.0 - eps) * raw_probs) + (eps * uniform)
        log_probs = jnp.log(jnp.maximum(probs, 1.0e-8))
        safe_intents = jnp.clip(batch.chosen_intents, 0, int(spec.num_intents) - 1)
        new_log_probs = jnp.take_along_axis(
            log_probs,
            safe_intents[:, None],
            axis=-1,
        )[:, 0]
        mask = batch.active_mask.astype(jnp.float32)
        log_ratio = new_log_probs - batch.old_log_probs
        ratio = jnp.exp(log_ratio)
        clipped_ratio = jnp.clip(ratio, 1.0 - clip_range, 1.0 + clip_range)
        policy_loss = -_masked_mean(
            jnp.minimum(ratio * batch.advantages, clipped_ratio * batch.advantages),
            mask,
        )
        values = forward_out["selector_values"]
        value_loss = _masked_mean(jnp.square(values - batch.returns), mask)
        entropy = _masked_mean(-jnp.sum(probs * log_probs, axis=-1), mask)
        sample_count = jnp.maximum(jnp.sum(mask), 1.0)
        mean_raw_probs = jnp.sum(raw_probs * mask[:, None], axis=0) / sample_count
        uniform_prob = jnp.asarray(1.0 / float(max(1, int(spec.num_intents))), dtype=jnp.float32)
        usage_kl_uniform = jnp.sum(
            mean_raw_probs
            * (jnp.log(jnp.maximum(mean_raw_probs, 1.0e-8)) - jnp.log(uniform_prob))
        )
        approx_kl = _masked_mean((ratio - 1.0) - log_ratio, mask)
        clip_fraction = _masked_mean((jnp.abs(ratio - 1.0) > clip_range).astype(jnp.float32), mask)
        total_loss = (
            policy_loss
            + (value_coef * value_loss)
            - (entropy_coef * entropy)
            + (usage_reg_coef * usage_kl_uniform)
        )
        metrics = {
            "selector_train_loss": total_loss,
            "selector_train_policy_loss": policy_loss,
            "selector_train_value_loss": value_loss,
            "selector_train_entropy": entropy,
            "selector_train_usage_kl_uniform": usage_kl_uniform,
            "selector_train_approx_kl": approx_kl,
            "selector_train_clip_fraction": clip_fraction,
            "selector_train_sample_count": jnp.sum(mask),
            "selector_train_return_mean": _masked_mean(batch.returns, mask),
            "selector_train_advantage_mean": _masked_mean(batch.advantages, mask),
            "selector_train_value_mean": _masked_mean(values, mask),
        }
        for intent_idx in range(int(spec.num_intents)):
            metrics[f"selector_train_usage_by_intent/{intent_idx}"] = _masked_mean(
                (safe_intents == int(intent_idx)).astype(jnp.float32),
                mask,
            )
            metrics[f"selector_train_prob_by_intent/{intent_idx}"] = mean_raw_probs[int(intent_idx)]
        return total_loss, metrics

    @jax.jit
    def _runner(params, opt_state, batch: SelectorBatch, update_key, selector_eps):
        del update_key
        (_, loss_metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
            params,
            batch,
            selector_eps,
        )
        sample_count = loss_metrics["selector_train_sample_count"]
        effective_grads = _mask_selector_update_grads(grads, sample_count, jax, jnp)
        grad_norm = global_norm(effective_grads, optax)
        candidate_params, new_opt_state = optimizer_update(
            params,
            effective_grads,
            opt_state,
            transform=transform,
            optax=optax,
        )
        new_params = _apply_selector_update_param_scope(
            params,
            candidate_params,
            sample_count,
            jax,
            jnp,
        )
        post_update_loss, metrics = _loss_fn(new_params, batch, selector_eps)
        metrics = {
            **metrics,
            "selector_train_loss": post_update_loss,
            "selector_train_grad_norm": jnp.where(
                sample_count > 0.0,
                grad_norm,
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
        }
        return new_params, new_opt_state, metrics

    return _runner, transform


def block_until_ready_tree(value):
    if isinstance(value, dict):
        for item in value.values():
            block_until_ready_tree(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            block_until_ready_tree(item)
        return
    blocker = getattr(value, "block_until_ready", None)
    if callable(blocker):
        blocker()


def benchmark_compiled_rollout(jax, runner, static, state, params, rollout_key, *, batch_size: int, horizon: int, iterations: int, progress=None):
    final_out = None
    timed_ns = 0
    for idx in range(int(iterations)):
        iter_key = jax.random.fold_in(rollout_key, idx)
        start_ns = perf_counter_ns()
        final_out = runner(static, state, params, iter_key, int(horizon))
        block_until_ready_tree(final_out)
        timed_ns += perf_counter_ns() - start_ns
        if progress is not None:
            progress.update(1)
            progress.set_postfix_str("rollout", refresh=False)
    total_states = int(batch_size) * int(horizon) * int(iterations)
    total_seconds = max(timed_ns / 1e9, 1e-12)
    return {
        "states_per_sec": float(total_states / total_seconds),
        "mean_rollout_latency_ms": float((timed_ns / 1e6) / max(1, int(iterations))),
        "total_states": int(total_states),
        "elapsed_sec": float(total_seconds),
    }, final_out


def benchmark_update_runner(jax, runner, params, opt_state, batch, update_key, *, iterations: int, progress=None):
    timed_ns = 0
    final_params = params
    final_opt_state = opt_state
    final_metrics = None
    for idx in range(int(iterations)):
        iter_key = jax.random.fold_in(update_key, idx)
        start_ns = perf_counter_ns()
        final_params, final_opt_state, final_metrics = runner(
            final_params,
            final_opt_state,
            batch,
            iter_key,
        )
        block_until_ready_tree((final_params, final_opt_state, final_metrics))
        timed_ns += perf_counter_ns() - start_ns
        if progress is not None:
            progress.update(1)
            progress.set_postfix_str("update", refresh=False)
    total_seconds = max(timed_ns / 1e9, 1e-12)
    return {
        "updates_per_sec": float(int(iterations) / total_seconds),
        "mean_update_latency_ms": float((timed_ns / 1e6) / max(1, int(iterations))),
        "elapsed_sec": float(total_seconds),
        "final_metrics": {
            key: float(np.asarray(value))
            for key, value in (final_metrics or {}).items()
        },
    }, final_params, final_opt_state


def summarize_episode_events(
    dones,
    terminal_episode_steps,
    pass_attempts,
    completed_passes,
    assists,
    turnovers,
    shot_attempts=None,
) -> dict[str, float]:
    done_arr = np.asarray(dones, dtype=np.float32)
    terminal_steps_arr = np.asarray(terminal_episode_steps, dtype=np.int32)
    pass_attempts_arr = np.asarray(pass_attempts, dtype=np.float32)
    completed_passes_arr = np.asarray(completed_passes, dtype=np.float32)
    assists_arr = np.asarray(assists, dtype=np.float32)
    turnovers_arr = np.asarray(turnovers, dtype=np.float32)
    shot_attempts_arr = (
        np.asarray(shot_attempts, dtype=np.float32)
        if shot_attempts is not None
        else None
    )

    completed_episodes = int((terminal_steps_arr > 0).sum())
    completed_episode_steps = int(terminal_steps_arr.sum())
    denom = float(completed_episodes) if completed_episodes > 0 else 0.0

    def _mean_per_episode(total: float) -> float:
        return float(total / denom) if denom > 0.0 else 0.0

    total_pass_attempts = float(pass_attempts_arr.sum())
    total_completed_passes = float(completed_passes_arr.sum())
    total_assists = float(assists_arr.sum())
    total_turnovers = float(turnovers_arr.sum())
    total_shot_attempts = float(shot_attempts_arr.sum()) if shot_attempts_arr is not None else None

    metrics = {
        "completed_episodes": int(completed_episodes),
        "completed_episode_steps": int(completed_episode_steps),
        "mean_completed_episode_length": (
            float(completed_episode_steps / denom) if denom > 0.0 else 0.0
        ),
        "total_pass_attempts": total_pass_attempts,
        "total_completed_passes": total_completed_passes,
        "total_assists": total_assists,
        "total_turnovers": total_turnovers,
        "mean_pass_attempts_per_completed_episode": _mean_per_episode(total_pass_attempts),
        "mean_completed_passes_per_completed_episode": _mean_per_episode(total_completed_passes),
        "mean_assists_per_completed_episode": _mean_per_episode(total_assists),
        "mean_turnovers_per_completed_episode": _mean_per_episode(total_turnovers),
    }
    if total_shot_attempts is not None:
        metrics["total_shot_attempts"] = total_shot_attempts
        metrics["shots_per_completed_episode"] = _mean_per_episode(total_shot_attempts)
    return metrics


def summarize_completed_possession_pace(
    possession_ended,
    completed_possession_live_steps,
) -> dict[str, float | int]:
    """Summarize live ticks reported at completed possession boundaries.

    Because the kernel emits the duration only at the boundary, this remains
    exact when a rollout ends partway through the following possession.
    """
    completed = np.asarray(possession_ended, dtype=np.float32)
    live_steps = np.asarray(completed_possession_live_steps, dtype=np.float32)
    completed_count = int(completed.sum())
    total_live_steps = int(live_steps.sum())
    return {
        "completed_possession_count": completed_count,
        "completed_possession_live_steps": total_live_steps,
        "mean_live_steps_per_completed_possession": (
            float(total_live_steps / completed_count)
            if completed_count > 0
            else 0.0
        ),
    }


def summarize_shot_type_metrics(
    prefix: str,
    *,
    shot_attempts,
    shot_makes,
    shot_dunks,
    shot_twos,
    shot_threes,
    completed_episodes: int | float | None = None,
) -> dict[str, float]:
    attempts = float(np.asarray(shot_attempts, dtype=np.float32).sum())
    makes = float(np.asarray(shot_makes, dtype=np.float32).sum())
    dunks = float(np.asarray(shot_dunks, dtype=np.float32).sum())
    twos = float(np.asarray(shot_twos, dtype=np.float32).sum())
    threes = float(np.asarray(shot_threes, dtype=np.float32).sum())
    safe_attempts = attempts if attempts > 0.0 else 0.0

    def _rate(value: float) -> float:
        return float(value / safe_attempts) if safe_attempts > 0.0 else 0.0

    completed_denom = float(completed_episodes or 0.0)

    def _per_completed_episode(value: float) -> float:
        return float(value / completed_denom) if completed_denom > 0.0 else 0.0

    metrics = {
        f"{prefix}_shot_attempts": attempts,
        f"{prefix}_shot_makes": makes,
        f"{prefix}_shot_make_rate": _rate(makes),
        f"{prefix}_shot_dunk_attempts": dunks,
        f"{prefix}_shot_two_attempts": twos,
        f"{prefix}_shot_three_attempts": threes,
        f"{prefix}_shot_dunk_share": _rate(dunks),
        f"{prefix}_shot_two_share": _rate(twos),
        f"{prefix}_shot_three_share": _rate(threes),
    }
    if completed_episodes is not None:
        metrics.update(
            {
                f"{prefix}_shot_makes_per_completed_episode": _per_completed_episode(makes),
                f"{prefix}_shot_dunks_per_completed_episode": _per_completed_episode(dunks),
                f"{prefix}_shot_twos_per_completed_episode": _per_completed_episode(twos),
                f"{prefix}_shot_threes_per_completed_episode": _per_completed_episode(threes),
            }
        )
        if prefix != "all" and not prefix.endswith("_all"):
            metrics[f"{prefix}_shots_per_completed_episode"] = _per_completed_episode(attempts)
    return metrics


def summarize_turnover_diagnostics(
    *,
    terminal_episode_steps,
    learner_turnovers,
    opponent_turnovers,
    turnover_pass_out_of_bounds,
    turnover_intercepted,
    turnover_defender_pressure,
    turnover_move_out_of_bounds,
    turnover_shot_clock,
    turnover_offensive_three_seconds,
    turnover_clearance_violation,
) -> dict[str, float]:
    terminal_steps_arr = np.asarray(terminal_episode_steps, dtype=np.int32)
    completed_episodes = int((terminal_steps_arr > 0).sum())
    denom = float(completed_episodes) if completed_episodes > 0 else 0.0

    def _total(values) -> float:
        return float(np.asarray(values, dtype=np.float32).sum())

    def _mean_per_episode(total: float) -> float:
        return float(total / denom) if denom > 0.0 else 0.0

    metrics: dict[str, float] = {}
    role_items = {
        "learner": _total(learner_turnovers),
        "opponent": _total(opponent_turnovers),
    }
    for name, total in role_items.items():
        metrics[f"total_{name}_turnovers"] = total
        metrics[f"mean_{name}_turnovers_per_completed_episode"] = _mean_per_episode(total)

    reason_items = {
        "pass_out_of_bounds": _total(turnover_pass_out_of_bounds),
        "intercepted": _total(turnover_intercepted),
        "defender_pressure": _total(turnover_defender_pressure),
        "move_out_of_bounds": _total(turnover_move_out_of_bounds),
        "shot_clock": _total(turnover_shot_clock),
        "offensive_three_seconds": _total(turnover_offensive_three_seconds),
        "clearance_violation": _total(turnover_clearance_violation),
    }
    for reason, total in reason_items.items():
        metrics[f"total_turnovers_reason_{reason}"] = total
        metrics[f"mean_turnovers_reason_{reason}_per_completed_episode"] = _mean_per_episode(total)
    return metrics


def summarize_ppo_eligible_episode_metrics(
    prefix: str,
    trajectory: TrajectoryBatch,
    training_mask,
    *,
    metric_mask=None,
    completion_mask=None,
    include_learner_shots: bool = True,
    include_opponent_shots: bool = True,
    role: str | None = None,
) -> dict[str, float]:
    """Summarize PPO-eligible events, optionally restricted to one live role.

    ``metric_mask`` selects the events attributed to this metric (for example,
    only timesteps when the learner is the active offense).  Completed-game
    denominators deliberately use ``completion_mask`` instead: a game ending
    during a defensive possession is still a completed game for an
    offense-only diagnostic, and vice versa.
    """
    eligible_mask = np.asarray(training_mask, dtype=np.float32)
    if metric_mask is None:
        mask = eligible_mask
    else:
        mask = eligible_mask * np.asarray(metric_mask, dtype=np.float32)
    if completion_mask is None:
        episode_mask = eligible_mask
    else:
        episode_mask = eligible_mask * np.asarray(completion_mask, dtype=np.float32)
    terminal_steps = np.asarray(trajectory.terminal_episode_steps, dtype=np.int32)
    terminal_mask = ((terminal_steps > 0) & (episode_mask > 0.5)).astype(np.float32)
    completed_episodes = int(terminal_mask.sum())
    completed_denom = float(completed_episodes) if completed_episodes > 0 else 0.0
    step_count = float(mask.sum())

    def _masked_total(values, event_mask) -> float:
        return float((np.asarray(values, dtype=np.float32) * event_mask).sum())

    def _per_completed_episode(total: float) -> float:
        return float(total / completed_denom) if completed_denom > 0.0 else 0.0

    def _per_step(total: float) -> float:
        return float(total / step_count) if step_count > 0.0 else 0.0

    reward_total = _masked_total(trajectory.rewards, mask)
    offense_points_total = _masked_total(trajectory.offense_score_delta, mask)
    defense_points_total = _masked_total(trajectory.defense_score_delta, mask)
    completed_episode_steps = _masked_total(terminal_steps, terminal_mask)
    metrics: dict[str, float] = {
        f"{prefix}_active_step_count": step_count,
        f"{prefix}_completed_episodes": float(completed_episodes),
        f"{prefix}_completed_episode_steps": completed_episode_steps,
        f"{prefix}_completed_episode_count": float(completed_episodes),
        f"{prefix}_completed_active_step_count": completed_episode_steps,
        f"{prefix}_mean_completed_episode_length": _per_completed_episode(completed_episode_steps),
        f"{prefix}_reward_total": reward_total,
        f"{prefix}_reward_per_step": _per_step(reward_total),
        f"{prefix}_reward_per_completed_episode": _per_completed_episode(reward_total),
        f"{prefix}_offense_points_total": offense_points_total,
        f"{prefix}_offense_points_per_step": _per_step(offense_points_total),
        f"{prefix}_defense_points_total": defense_points_total,
        f"{prefix}_defense_points_per_step": _per_step(defense_points_total),
    }
    if role == "offense":
        learner_points_total = offense_points_total
        opponent_points_total = defense_points_total
    elif role == "defense":
        learner_points_total = defense_points_total
        opponent_points_total = offense_points_total
    else:
        learner_points_total = None
        opponent_points_total = None
    if learner_points_total is not None and opponent_points_total is not None:
        metrics.update(
            {
                f"{prefix}_learner_points_total": learner_points_total,
                f"{prefix}_learner_points_per_step": _per_step(learner_points_total),
                f"{prefix}_opponent_points_total": opponent_points_total,
                f"{prefix}_opponent_points_per_step": _per_step(opponent_points_total),
            }
        )

    step_event_items = {
        "pass_attempts": trajectory.pass_attempts,
        "completed_passes": trajectory.completed_passes,
        "assists": trajectory.assists,
        "turnovers": trajectory.turnovers,
        "clearance_events": trajectory.clearance_events,
        "turnovers_before_clearance": trajectory.turnovers_before_clearance,
        "check_opportunities": trajectory.check_opportunities,
        "check_setup_opportunities": trajectory.check_setup_opportunities,
        "check_setup_steps": trajectory.check_setup_steps,
        "check_pickups": trajectory.check_pickups,
        "check_violations": trajectory.check_violations,
        "check_space_offense_violations": trajectory.check_space_offense_violations,
        "check_space_defense_violations": trajectory.check_space_defense_violations,
        "check_space_double_violations": trajectory.check_space_double_violations,
        "check_space_random_resolutions": trajectory.check_space_random_resolutions,
        "learner_turnovers": trajectory.learner_turnovers,
        "opponent_turnovers": trajectory.opponent_turnovers,
        "offensive_three_seconds": trajectory.offensive_three_seconds,
        "defensive_lane_violations": trajectory.defensive_lane_violations,
        "shot_attempts": trajectory.shot_attempts,
        "shot_makes": trajectory.shot_makes,
        "shot_dunks": trajectory.shot_dunks,
        "shot_twos": trajectory.shot_twos,
        "shot_threes": trajectory.shot_threes,
    }
    if include_learner_shots:
        step_event_items.update(
            {
                "learner_shot_attempts": trajectory.learner_shot_attempts,
                "learner_shot_makes": trajectory.learner_shot_makes,
                "learner_shot_dunks": trajectory.learner_shot_dunks,
                "learner_shot_twos": trajectory.learner_shot_twos,
                "learner_shot_threes": trajectory.learner_shot_threes,
            }
        )
    if include_opponent_shots:
        step_event_items.update(
            {
                "opponent_shot_attempts": trajectory.opponent_shot_attempts,
                "opponent_shot_makes": trajectory.opponent_shot_makes,
                "opponent_shot_dunks": trajectory.opponent_shot_dunks,
                "opponent_shot_twos": trajectory.opponent_shot_twos,
                "opponent_shot_threes": trajectory.opponent_shot_threes,
            }
        )
    shot_event_names = {
        "shot_attempts",
        "shot_makes",
        "shot_dunks",
        "shot_twos",
        "shot_threes",
        "learner_shot_attempts",
        "learner_shot_makes",
        "learner_shot_dunks",
        "learner_shot_twos",
        "learner_shot_threes",
        "opponent_shot_attempts",
        "opponent_shot_makes",
        "opponent_shot_dunks",
        "opponent_shot_twos",
        "opponent_shot_threes",
    }
    for name, values in step_event_items.items():
        total = _masked_total(values, mask)
        metrics[f"{prefix}_{name}_total"] = total
        metrics[f"{prefix}_{name}_per_step"] = _per_step(total)
        if name.endswith("shot_attempts"):
            alias = name.replace("shot_attempts", "shots")
            metrics[f"{prefix}_{alias}_per_completed_episode"] = _per_completed_episode(total)
        else:
            metrics[f"{prefix}_{name}_per_completed_episode"] = _per_completed_episode(total)

    clearance_count = _masked_total(trajectory.clearance_events, mask)
    clearance_elapsed_total = _masked_total(
        trajectory.clearance_elapsed_steps,
        mask * np.asarray(trajectory.clearance_events, dtype=np.float32),
    )
    metrics[f"{prefix}_clearance_elapsed_steps_total"] = clearance_elapsed_total
    metrics[f"{prefix}_clearance_elapsed_steps_mean"] = float(
        clearance_elapsed_total / max(1.0, clearance_count)
    )

    terminal_reason_items = {
        "shot": trajectory.shot_attempts,
        "turnover": trajectory.turnovers,
        "learner_turnover": trajectory.learner_turnovers,
        "opponent_turnover": trajectory.opponent_turnovers,
        "turnover_pass_out_of_bounds": trajectory.turnover_pass_out_of_bounds,
        "turnover_intercepted": trajectory.turnover_intercepted,
        "turnover_defender_pressure": trajectory.turnover_defender_pressure,
        "turnover_move_out_of_bounds": trajectory.turnover_move_out_of_bounds,
        "turnover_shot_clock": trajectory.turnover_shot_clock,
        "turnover_offensive_three_seconds": trajectory.turnover_offensive_three_seconds,
        "turnover_clearance_violation": trajectory.turnover_clearance_violation,
        "offensive_three_seconds": trajectory.offensive_three_seconds,
        "defensive_lane_violation": trajectory.defensive_lane_violations,
        "shot_make": trajectory.shot_makes,
        "shot_dunk": trajectory.shot_dunks,
        "shot_two": trajectory.shot_twos,
        "shot_three": trajectory.shot_threes,
    }
    for name, values in terminal_reason_items.items():
        total = _masked_total(values, terminal_mask)
        metrics[f"{prefix}_terminal_{name}_episodes"] = total
        metrics[f"{prefix}_terminal_{name}_share"] = _per_completed_episode(total)

    metrics = {key: value for key, value in metrics.items() if not retired_scoring_metric(key)}
    return metrics


def summarize_ppo_eligible_reward_component_metrics(
    prefix: str,
    trajectory: TrajectoryBatch,
    training_mask,
    *,
    task_rewards,
    phi_rewards,
    intent_bonus_rewards,
    metric_mask=None,
    completion_mask=None,
) -> dict[str, float]:
    """Summarize PPO reward components on the same role-aware denominator."""
    eligible_mask = np.asarray(training_mask, dtype=np.float32)
    if metric_mask is None:
        mask = eligible_mask
    else:
        mask = eligible_mask * np.asarray(metric_mask, dtype=np.float32)
    if completion_mask is None:
        episode_mask = eligible_mask
    else:
        episode_mask = eligible_mask * np.asarray(completion_mask, dtype=np.float32)
    terminal_steps = np.asarray(trajectory.terminal_episode_steps, dtype=np.int32)
    terminal_mask = ((terminal_steps > 0) & (episode_mask > 0.5)).astype(np.float32)
    completed_episodes = int(terminal_mask.sum())
    completed_denom = float(completed_episodes) if completed_episodes > 0 else 0.0
    step_count = float(mask.sum())

    def _masked_total(values) -> float:
        return float((np.asarray(values, dtype=np.float32) * mask).sum())

    def _per_completed_episode(total: float) -> float:
        return float(total / completed_denom) if completed_denom > 0.0 else 0.0

    def _per_step(total: float) -> float:
        return float(total / step_count) if step_count > 0.0 else 0.0

    component_items = {
        "task_reward": task_rewards,
        "phi_reward": phi_rewards,
        "intent_bonus": intent_bonus_rewards,
    }
    metrics: dict[str, float] = {}
    for name, values in component_items.items():
        total = _masked_total(values)
        metrics[f"{prefix}_{name}_total"] = total
        metrics[f"{prefix}_{name}_per_step"] = _per_step(total)
        metrics[f"{prefix}_{name}_per_completed_episode"] = _per_completed_episode(total)

    composed = np.asarray(trajectory.rewards, dtype=np.float32)
    residual = composed - (
        np.asarray(task_rewards, dtype=np.float32)
        + np.asarray(phi_rewards, dtype=np.float32)
        + np.asarray(intent_bonus_rewards, dtype=np.float32)
    )
    residual_total = _masked_total(residual)
    composed_total = _masked_total(composed)
    intent_total = metrics[f"{prefix}_intent_bonus_total"]
    phi_total = metrics[f"{prefix}_phi_reward_total"]
    metrics[f"{prefix}_reward_component_residual_total"] = residual_total
    metrics[f"{prefix}_reward_component_residual_per_step"] = _per_step(residual_total)
    metrics[f"{prefix}_reward_component_residual_per_completed_episode"] = (
        _per_completed_episode(residual_total)
    )
    metrics[f"{prefix}_intent_bonus_abs_share_of_reward"] = (
        float(abs(intent_total) / max(abs(composed_total), 1.0e-8))
    )
    metrics[f"{prefix}_phi_reward_abs_share_of_reward"] = (
        float(abs(phi_total) / max(abs(composed_total), 1.0e-8))
    )
    return metrics


def summarize_reward_by_intent_metrics(
    prefix: str,
    trajectory: TrajectoryBatch,
    *,
    num_intents: int,
    training_mask=None,
) -> dict[str, float]:
    """Attribute completed episode reward to the intent active at episode start."""
    rewards = np.asarray(trajectory.rewards, dtype=np.float32)
    intent_index = np.asarray(trajectory.policy_intent_index, dtype=np.int32)
    episode_start = np.asarray(trajectory.episode_start, dtype=np.float32) > 0.5
    terminal_steps = np.asarray(trajectory.terminal_episode_steps, dtype=np.int32)
    active_mask = np.asarray(trajectory.active_mask, dtype=np.float32) > 0.5
    if training_mask is not None:
        active_mask = active_mask & (np.asarray(training_mask, dtype=np.float32) > 0.5)

    if rewards.ndim != 2:
        raise ValueError("trajectory rewards must have shape [time, batch].")

    intent_count = max(1, int(num_intents))
    reward_totals = np.zeros((intent_count,), dtype=np.float64)
    episode_counts = np.zeros((intent_count,), dtype=np.float64)
    time_steps, batch_size = rewards.shape
    for env_idx in range(batch_size):
        current_intent = int(np.clip(intent_index[0, env_idx], 0, intent_count - 1))
        episode_reward = 0.0
        for step_idx in range(time_steps):
            if not bool(active_mask[step_idx, env_idx]):
                continue
            if bool(episode_start[step_idx, env_idx]):
                current_intent = int(np.clip(intent_index[step_idx, env_idx], 0, intent_count - 1))
                episode_reward = 0.0
            episode_reward += float(rewards[step_idx, env_idx])
            if int(terminal_steps[step_idx, env_idx]) > 0:
                reward_totals[current_intent] += episode_reward
                episode_counts[current_intent] += 1.0
                episode_reward = 0.0

    metrics: dict[str, float] = {}
    for intent_idx in range(intent_count):
        count = float(episode_counts[intent_idx])
        total = float(reward_totals[intent_idx])
        metrics[f"{prefix}_completed_episodes_by_intent/{intent_idx}"] = count
        metrics[f"{prefix}_reward_per_completed_episode_by_intent/{intent_idx}"] = (
            float(total / count) if count > 0.0 else 0.0
        )
    return metrics


def summarize_lane_violation_metrics(
    *,
    terminal_episode_steps,
    offensive_three_seconds,
    defensive_lane_violations,
) -> dict[str, float]:
    terminal_steps_arr = np.asarray(terminal_episode_steps, dtype=np.int32)
    completed_episodes = int((terminal_steps_arr > 0).sum())
    denom = float(completed_episodes) if completed_episodes > 0 else 0.0
    offensive_total = float(np.asarray(offensive_three_seconds, dtype=np.float32).sum())
    defensive_total = float(np.asarray(defensive_lane_violations, dtype=np.float32).sum())
    step_count = float(np.asarray(offensive_three_seconds, dtype=np.float32).size)

    def _per_episode(total: float) -> float:
        return float(total / denom) if denom > 0.0 else 0.0

    def _per_step(total: float) -> float:
        return float(total / step_count) if step_count > 0.0 else 0.0

    return {
        "total_offensive_three_seconds": offensive_total,
        "total_3_second_violations": offensive_total,
        "mean_offensive_three_seconds_per_completed_episode": _per_episode(offensive_total),
        "mean_3_second_violations_per_completed_episode": _per_episode(offensive_total),
        "offensive_three_seconds_rate_per_step": _per_step(offensive_total),
        "three_second_violation_rate_per_step": _per_step(offensive_total),
        "total_defensive_lane_violations": defensive_total,
        "mean_defensive_lane_violations_per_completed_episode": _per_episode(defensive_total),
        "defensive_lane_violation_rate_per_step": _per_step(defensive_total),
    }


def summarize_intent_metrics(
    prefix: str,
    *,
    intent_index,
    intent_active,
    intent_age,
    intent_commitment_remaining,
    intent_visible_to_defense=None,
) -> dict[str, float]:
    index_arr = np.asarray(intent_index, dtype=np.int32)
    active_arr = np.asarray(intent_active, dtype=np.float32)
    age_arr = np.asarray(intent_age, dtype=np.float32)
    remaining_arr = np.asarray(intent_commitment_remaining, dtype=np.float32)
    active_count = float(active_arr.sum())
    total_count = float(active_arr.size)
    active_bool = active_arr > 0.5
    metrics = {
        f"{prefix}_intent_active_rate": float(active_count / total_count) if total_count > 0.0 else 0.0,
        f"{prefix}_intent_active_count": active_count,
        f"{prefix}_intent_mean_age": float(age_arr[active_bool].mean()) if np.any(active_bool) else 0.0,
        f"{prefix}_intent_mean_commitment_remaining": (
            float(remaining_arr[active_bool].mean()) if np.any(active_bool) else 0.0
        ),
        f"{prefix}_intent_mean_index": (
            float(index_arr[active_bool].mean()) if np.any(active_bool) else 0.0
        ),
    }
    if intent_visible_to_defense is not None:
        visible_arr = np.asarray(intent_visible_to_defense, dtype=np.float32)
        metrics[f"{prefix}_intent_visible_to_defense_rate"] = (
            float(visible_arr.mean()) if visible_arr.size else 0.0
        )
    if np.any(active_bool):
        active_indices, counts = np.unique(index_arr[active_bool], return_counts=True)
        for raw_index, raw_count in zip(active_indices, counts, strict=True):
            idx = int(raw_index)
            count = float(raw_count)
            metrics[f"{prefix}_intent_usage_count/{idx}"] = count
            metrics[f"{prefix}_intent_usage_share/{idx}"] = float(count / active_count) if active_count > 0.0 else 0.0
    return metrics


def summarize_check_pickup_metrics(
    check_opportunities,
    check_pickups,
    learner_check_opportunities=None,
    learner_check_pickups=None,
    opponent_check_opportunities=None,
    opponent_check_pickups=None,
) -> dict[str, float | int]:
    """Summarize combined and policy-role check pickup outcomes."""
    def _total(values) -> float:
        if values is None:
            return 0.0
        return float(np.asarray(values, dtype=np.float32).sum())

    combined_opportunities = _total(check_opportunities)
    combined_pickups = _total(check_pickups)
    learner_opportunities = _total(learner_check_opportunities)
    learner_pickups = _total(learner_check_pickups)
    opponent_opportunities = _total(opponent_check_opportunities)
    opponent_pickups = _total(opponent_check_pickups)

    def _rate(pickups: float, opportunities: float) -> float:
        return float(pickups / max(1.0, opportunities))

    return {
        "check_opportunity_count": int(combined_opportunities),
        "check_pickup_count": int(combined_pickups),
        "check_pickup_rate": _rate(combined_pickups, combined_opportunities),
        "learner_check_opportunity_count": int(learner_opportunities),
        "learner_check_pickup_count": int(learner_pickups),
        "learner_check_pickup_rate": _rate(learner_pickups, learner_opportunities),
        "opponent_check_opportunity_count": int(opponent_opportunities),
        "opponent_check_pickup_count": int(opponent_pickups),
        "opponent_check_pickup_rate": _rate(opponent_pickups, opponent_opportunities),
    }


def summarize_training_step(
    rollout_out: RolloutOutput,
    ppo_batch: PPOBatch,
    update_metrics: dict[str, float],
    rollout_elapsed_ns: int,
    update_elapsed_ns: int,
    *,
    batch_size: int,
    horizon: int,
    update_index: int,
    policy_update_epochs: int = 1,
    ppo_minibatches: int = 1,
) -> dict[str, Any]:
    total_states = int(batch_size) * int(horizon)
    ppo_batch_size = int(ppo_batch.flat_obs.shape[0])
    rollout_sec = max(rollout_elapsed_ns / 1e9, 1e-12)
    update_sec = max(update_elapsed_ns / 1e9, 1e-12)
    end_to_end_sec = max((rollout_elapsed_ns + update_elapsed_ns) / 1e9, 1e-12)
    rollout_time_fraction = float(rollout_sec / end_to_end_sec)
    update_time_fraction = float(update_sec / end_to_end_sec)
    optimizer_sample_count = int(ppo_batch_size * max(1, int(policy_update_epochs)))
    minibatch_count = max(1, int(ppo_minibatches))
    minibatch_size = int(ppo_batch_size // minibatch_count) if ppo_batch_size % minibatch_count == 0 else 0
    rollout_active = np.asarray(rollout_out.trajectory.active_mask, dtype=np.float32)
    ppo_active = np.asarray(ppo_batch.active_mask, dtype=np.float32)
    ppo_loss_weights = np.asarray(ppo_batch.loss_weights, dtype=np.float32)
    ppo_loss_denominator = np.asarray(ppo_batch.loss_denominator, dtype=np.float32)
    active_count = float(rollout_active.sum())
    active_ppo_count = float(ppo_active.sum())
    ppo_loss_weight_sum = float(ppo_loss_weights.sum())
    ppo_loss_denominator_value = float(ppo_loss_denominator.max()) if ppo_loss_denominator.size else 0.0
    spatial_live_mask = np.asarray(
        rollout_out.trajectory.spatial_live_steps,
        dtype=np.float32,
    )
    spatial_live_step_count = float(spatial_live_mask.sum())

    def _active_mean(values, mask) -> float:
        denom = float(mask.sum())
        if denom <= 0.0:
            return 0.0
        return float((np.asarray(values, dtype=np.float32) * mask).sum() / denom)

    def _spatial_live_mean(values) -> float:
        return _active_mean(values, spatial_live_mask)

    reward_mean = _active_mean(rollout_out.trajectory.rewards, rollout_active)
    phi_r_shape_mean = _active_mean(rollout_out.trajectory.phi_r_shape, rollout_active)
    phi_r_shape_abs_mean = _active_mean(
        np.abs(np.asarray(rollout_out.trajectory.phi_r_shape, dtype=np.float32)),
        rollout_active,
    )
    phi_prev_mean = _active_mean(rollout_out.trajectory.phi_prev, rollout_active)
    phi_next_mean = _active_mean(rollout_out.trajectory.phi_next, rollout_active)
    phi_beta_mean = _active_mean(rollout_out.trajectory.phi_beta, rollout_active)
    game_reward_mean = _active_mean(
        rollout_out.trajectory.game_rewards,
        rollout_active,
    )
    auxiliary_reward_mean = _active_mean(
        rollout_out.trajectory.auxiliary_rewards,
        rollout_active,
    )
    team_a_score_delta_total = float(
        (
            np.asarray(rollout_out.trajectory.team_a_score_delta, dtype=np.float32)
            * rollout_active
        ).sum()
    )
    team_b_score_delta_total = float(
        (
            np.asarray(rollout_out.trajectory.team_b_score_delta, dtype=np.float32)
            * rollout_active
        ).sum()
    )
    all_dones = np.asarray(rollout_out.trajectory.dones, dtype=bool)
    truncated = np.asarray(rollout_out.trajectory.truncated, dtype=bool)
    completed_dones = all_dones & (~truncated)
    done_rate = _active_mean(completed_dones, rollout_active)
    truncation_rate = _active_mean(truncated, rollout_active)
    opponent_deterministic_episode_rate = _active_mean(
        rollout_out.trajectory.opponent_deterministic_episode,
        rollout_active,
    )
    advantage_std = (
        float(np.asarray(ppo_batch.advantages)[ppo_active.astype(bool)].std())
        if active_ppo_count > 0.0
        else 0.0
    )
    return_mean = _active_mean(ppo_batch.returns, ppo_active)
    value_mean = _active_mean(rollout_out.trajectory.values, rollout_active)
    episode_metrics = summarize_episode_events(
        completed_dones,
        np.where(
            completed_dones,
            np.asarray(rollout_out.trajectory.terminal_episode_steps),
            0,
        ),
        rollout_out.trajectory.pass_attempts,
        rollout_out.trajectory.completed_passes,
        rollout_out.trajectory.assists,
        rollout_out.trajectory.turnovers,
        rollout_out.trajectory.shot_attempts,
    )
    summary = {
        "update_index": int(update_index),
        "steps_per_update": int(total_states),
        "ppo_batch_size": int(ppo_batch_size),
        "ppo_active_sample_count": int(active_ppo_count),
        "ppo_active_sample_fraction": float(active_ppo_count / max(1, int(ppo_batch_size))),
        "ppo_loss_weight_sum": float(ppo_loss_weight_sum),
        "ppo_loss_denominator": float(ppo_loss_denominator_value),
        "rollout_active_step_count": int(active_count),
        "rollout_active_step_fraction": float(active_count / max(1, int(total_states))),
        "ppo_update_epochs": int(max(1, int(policy_update_epochs))),
        "ppo_update_minibatches": int(minibatch_count),
        "ppo_update_minibatch_size": int(minibatch_size),
        "ppo_update_optimizer_samples": int(optimizer_sample_count),
        "end_to_end_latency_ms": float((rollout_elapsed_ns + update_elapsed_ns) / 1e6),
        "rollout_elapsed_sec": float(rollout_sec),
        "ppo_update_elapsed_sec": float(update_sec),
        "end_to_end_elapsed_sec": float(end_to_end_sec),
        "rollout_time_fraction": rollout_time_fraction,
        "ppo_update_time_fraction": update_time_fraction,
        "rollout_time_pct": float(100.0 * rollout_time_fraction),
        "ppo_update_time_pct": float(100.0 * update_time_fraction),
        "rollout_states_per_sec": float(total_states / rollout_sec),
        "end_to_end_steps_per_sec": float(total_states / end_to_end_sec),
        "active_rollout_steps_per_sec": float(active_count / rollout_sec),
        "active_end_to_end_steps_per_sec": float(active_count / end_to_end_sec),
        "rollout_latency_ms": float(rollout_elapsed_ns / 1e6),
        "update_steps_per_sec": float(1.0 / update_sec),
        "update_latency_ms": float(update_elapsed_ns / 1e6),
        "ppo_update_rollout_samples_per_sec": float(ppo_batch_size / update_sec),
        "ppo_update_optimizer_samples_per_sec": float(optimizer_sample_count / update_sec),
        "mean_reward": reward_mean,
        "truncated_episode_count": int((truncated * rollout_active.astype(bool)).sum()),
        "truncation_rate": truncation_rate,
        "phi_r_shape_mean": phi_r_shape_mean,
        "phi_r_shape_abs_mean": phi_r_shape_abs_mean,
        "phi_prev_mean": phi_prev_mean,
        "phi_next_mean": phi_next_mean,
        "phi_beta_mean": phi_beta_mean,
        "game_reward_mean": game_reward_mean,
        "auxiliary_reward_mean": auxiliary_reward_mean,
        "spatial_live_step_count": int(spatial_live_step_count),
        "mean_live_all_player_pair_distance": _spatial_live_mean(
            rollout_out.trajectory.spatial_all_player_pair_distance
        ),
        "mean_live_offense_teammate_pair_distance": _spatial_live_mean(
            rollout_out.trajectory.spatial_offense_teammate_pair_distance
        ),
        "mean_live_defense_teammate_pair_distance": _spatial_live_mean(
            rollout_out.trajectory.spatial_defense_teammate_pair_distance
        ),
        "mean_live_boundary_player_fraction": _spatial_live_mean(
            rollout_out.trajectory.spatial_boundary_player_fraction
        ),
        "mean_live_corner_player_fraction": _spatial_live_mean(
            rollout_out.trajectory.spatial_corner_player_fraction
        ),
        "mean_live_ball_handler_nearest_defender_distance": _active_mean(
            rollout_out.trajectory.spatial_ball_handler_nearest_defender_distance,
            np.asarray(
                rollout_out.trajectory.spatial_ball_handler_samples,
                dtype=np.float32,
            ),
        ),
        "live_ball_handler_pressure_rate": _active_mean(
            rollout_out.trajectory.spatial_ball_handler_pressured,
            np.asarray(
                rollout_out.trajectory.spatial_ball_handler_samples,
                dtype=np.float32,
            ),
        ),
        "mean_live_offense_nearest_defender_distance": _spatial_live_mean(
            rollout_out.trajectory.spatial_offense_nearest_defender_distance
        ),
        "mean_live_unguarded_offense_fraction": _spatial_live_mean(
            rollout_out.trajectory.spatial_unguarded_offense_fraction
        ),
        "mean_live_team_centroid_distance": _spatial_live_mean(
            rollout_out.trajectory.spatial_team_centroid_distance
        ),
        "team_a_score_delta_total": team_a_score_delta_total,
        "team_b_score_delta_total": team_b_score_delta_total,
        "done_rate": done_rate,
        "opponent_deterministic_episode_rate": opponent_deterministic_episode_rate,
        "mean_return": return_mean,
        "mean_value": value_mean,
        "advantage_std": advantage_std,
    }
    summary.update(episode_metrics)
    summary.update(summarize_shot_defense_diagnostics(getattr(rollout_out.trajectory, "shot_defense_diagnostics", None)))
    summary.update(summarize_pressure_diagnostics(getattr(rollout_out.trajectory, "pressure_diagnostics", None)))
    summary.update(
        summarize_completed_possession_pace(
            rollout_out.trajectory.possession_ended,
            rollout_out.trajectory.completed_possession_live_steps,
        )
    )
    summary["completed_episode_count"] = int(episode_metrics["completed_episodes"])
    summary["completed_active_step_count"] = int(episode_metrics["completed_episode_steps"])
    summary.update(
        summarize_lane_violation_metrics(
            terminal_episode_steps=rollout_out.trajectory.terminal_episode_steps,
            offensive_three_seconds=rollout_out.trajectory.offensive_three_seconds,
            defensive_lane_violations=rollout_out.trajectory.defensive_lane_violations,
        )
    )
    rebound_attempts = float(np.asarray(rollout_out.trajectory.rebound_attempts, dtype=np.float32).sum())
    offensive_rebounds = float(np.asarray(rollout_out.trajectory.offensive_rebounds, dtype=np.float32).sum())
    defensive_rebounds = float(np.asarray(rollout_out.trajectory.defensive_rebounds, dtype=np.float32).sum())
    rebound_global_contests = float(np.asarray(rollout_out.trajectory.rebound_global_contests, dtype=np.float32).sum())
    shot_clock_resets = float(np.asarray(rollout_out.trajectory.shot_clock_reset_14, dtype=np.float32).sum())
    rebound_reward_advances = float(
        np.asarray(rollout_out.trajectory.rebound_reward_advances, dtype=np.float32).sum()
    )
    rebound_reward_settlements = float(
        np.asarray(rollout_out.trajectory.rebound_reward_settlements, dtype=np.float32).sum()
    )
    rebound_reward_advance_count = int(
        (np.asarray(rollout_out.trajectory.rebound_reward_advances, dtype=np.float32) > 0.0).sum()
    )
    summary.update(
        {
            "rebound_attempts": int(rebound_attempts),
            "offensive_rebounds": int(offensive_rebounds),
            "defensive_rebounds": int(defensive_rebounds),
            "offensive_rebound_rate": float(offensive_rebounds / max(1.0, rebound_attempts)),
            "defensive_rebound_rate": float(defensive_rebounds / max(1.0, rebound_attempts)),
            "rebound_global_contest_count": int(rebound_global_contests),
            "rebound_global_contest_rate": float(rebound_global_contests / max(1.0, rebound_attempts)),
            "shot_clock_reset_14_count": int(shot_clock_resets),
            "rebound_reward_advance_count": rebound_reward_advance_count,
            "rebound_reward_advance_total": rebound_reward_advances,
            "rebound_reward_settlement_total": rebound_reward_settlements,
            "rebound_reward_net_total": rebound_reward_advances + rebound_reward_settlements,
        }
    )
    clearance_events = float(
        np.asarray(rollout_out.trajectory.clearance_events, dtype=np.float32).sum()
    )
    clearance_elapsed_total = float(
        np.asarray(
            rollout_out.trajectory.clearance_elapsed_steps,
            dtype=np.float32,
        ).sum()
    )
    turnovers_before_clearance = float(
        np.asarray(
            rollout_out.trajectory.turnovers_before_clearance,
            dtype=np.float32,
        ).sum()
    )
    check_opportunities = float(
        np.asarray(rollout_out.trajectory.check_opportunities, dtype=np.float32).sum()
    )
    check_setup_opportunities = float(
        np.asarray(
            rollout_out.trajectory.check_setup_opportunities,
            dtype=np.float32,
        ).sum()
    )
    check_setup_steps = float(
        np.asarray(rollout_out.trajectory.check_setup_steps, dtype=np.float32).sum()
    )
    check_pickups = float(
        np.asarray(rollout_out.trajectory.check_pickups, dtype=np.float32).sum()
    )
    check_violations = float(
        np.asarray(rollout_out.trajectory.check_violations, dtype=np.float32).sum()
    )
    check_space_offense_violations = float(
        np.asarray(
            rollout_out.trajectory.check_space_offense_violations,
            dtype=np.float32,
        ).sum()
    )
    check_space_defense_violations = float(
        np.asarray(
            rollout_out.trajectory.check_space_defense_violations,
            dtype=np.float32,
        ).sum()
    )
    check_space_double_violations = float(
        np.asarray(
            rollout_out.trajectory.check_space_double_violations,
            dtype=np.float32,
        ).sum()
    )
    check_space_random_resolutions = float(
        np.asarray(
            rollout_out.trajectory.check_space_random_resolutions,
            dtype=np.float32,
        ).sum()
    )
    check_pickup_steps = float(
        np.asarray(rollout_out.trajectory.check_pickup_steps, dtype=np.float32).sum()
    )
    summary.update(
        {
            "clearance_event_count": int(clearance_events),
            "clearance_elapsed_steps_total": clearance_elapsed_total,
            "clearance_elapsed_steps_mean": float(
                clearance_elapsed_total / max(1.0, clearance_events)
            ),
            "turnovers_before_clearance_count": int(turnovers_before_clearance),
            "check_opportunity_count": int(check_opportunities),
            "check_setup_opportunity_count": int(check_setup_opportunities),
            "check_setup_steps_total": int(check_setup_steps),
            "check_setup_mean_executed_steps": float(
                check_setup_steps / max(1.0, check_setup_opportunities)
            ),
            "check_pickup_count": int(check_pickups),
            "check_violation_count": int(check_violations),
            "check_space_offense_violation_count": int(
                check_space_offense_violations
            ),
            "check_space_defense_violation_count": int(
                check_space_defense_violations
            ),
            "check_space_double_violation_count": int(
                check_space_double_violations
            ),
            "check_space_random_resolution_count": int(
                check_space_random_resolutions
            ),
            "check_space_defense_violation_rate": float(
                check_space_defense_violations
                / max(1.0, check_setup_opportunities)
            ),
            "check_pickup_rate": float(
                check_pickups / max(1.0, check_opportunities)
            ),
            "check_mean_pickup_steps": float(
                check_pickup_steps / max(1.0, check_pickups)
            ),
        }
    )
    summary.update(
        summarize_check_pickup_metrics(
            rollout_out.trajectory.check_opportunities,
            rollout_out.trajectory.check_pickups,
            getattr(rollout_out.trajectory, "learner_check_opportunities", None),
            getattr(rollout_out.trajectory, "learner_check_pickups", None),
            getattr(rollout_out.trajectory, "opponent_check_opportunities", None),
            getattr(rollout_out.trajectory, "opponent_check_pickups", None),
        )
    )
    summary.update(
        summarize_turnover_diagnostics(
            terminal_episode_steps=rollout_out.trajectory.terminal_episode_steps,
            learner_turnovers=rollout_out.trajectory.learner_turnovers,
            opponent_turnovers=rollout_out.trajectory.opponent_turnovers,
            turnover_pass_out_of_bounds=rollout_out.trajectory.turnover_pass_out_of_bounds,
            turnover_intercepted=rollout_out.trajectory.turnover_intercepted,
            turnover_defender_pressure=rollout_out.trajectory.turnover_defender_pressure,
            turnover_move_out_of_bounds=rollout_out.trajectory.turnover_move_out_of_bounds,
            turnover_shot_clock=rollout_out.trajectory.turnover_shot_clock,
            turnover_offensive_three_seconds=rollout_out.trajectory.turnover_offensive_three_seconds,
            turnover_clearance_violation=rollout_out.trajectory.turnover_clearance_violation,
        )
    )
    summary.update(
        summarize_shot_type_metrics(
            "all",
            shot_attempts=rollout_out.trajectory.shot_attempts,
            shot_makes=rollout_out.trajectory.shot_makes,
            shot_dunks=rollout_out.trajectory.shot_dunks,
            shot_twos=rollout_out.trajectory.shot_twos,
            shot_threes=rollout_out.trajectory.shot_threes,
            completed_episodes=episode_metrics["completed_episodes"],
        )
    )
    summary.update(
        summarize_shot_type_metrics(
            "learner",
            shot_attempts=rollout_out.trajectory.learner_shot_attempts,
            shot_makes=rollout_out.trajectory.learner_shot_makes,
            shot_dunks=rollout_out.trajectory.learner_shot_dunks,
            shot_twos=rollout_out.trajectory.learner_shot_twos,
            shot_threes=rollout_out.trajectory.learner_shot_threes,
            completed_episodes=episode_metrics["completed_episodes"],
        )
    )
    summary.update(
        summarize_shot_type_metrics(
            "opponent",
            shot_attempts=rollout_out.trajectory.opponent_shot_attempts,
            shot_makes=rollout_out.trajectory.opponent_shot_makes,
            shot_dunks=rollout_out.trajectory.opponent_shot_dunks,
            shot_twos=rollout_out.trajectory.opponent_shot_twos,
            shot_threes=rollout_out.trajectory.opponent_shot_threes,
            completed_episodes=episode_metrics["completed_episodes"],
        )
    )
    summary.update(
        summarize_intent_metrics(
            "offense",
            intent_index=rollout_out.trajectory.intent_index,
            intent_active=rollout_out.trajectory.intent_active,
            intent_age=rollout_out.trajectory.intent_age,
            intent_commitment_remaining=rollout_out.trajectory.intent_commitment_remaining,
            intent_visible_to_defense=rollout_out.trajectory.intent_visible_to_defense,
        )
    )
    summary.update(
        summarize_intent_metrics(
            "defense",
            intent_index=rollout_out.trajectory.defense_intent_index,
            intent_active=rollout_out.trajectory.defense_intent_active,
            intent_age=rollout_out.trajectory.defense_intent_age,
            intent_commitment_remaining=rollout_out.trajectory.defense_intent_commitment_remaining,
        )
    )
    summary.update({key: float(value) for key, value in update_metrics.items()})
    return summary


def serialize_eval_trace(
    trace: EvalTrace,
    final_state,
    *,
    env_index: int,
    update_index: int,
) -> dict[str, Any]:
    positions = np.asarray(trace.positions)
    ball_holder = np.asarray(trace.ball_holder)
    shot_clock = np.asarray(trace.shot_clock)
    full_actions = np.asarray(trace.full_actions)
    rewards = np.asarray(trace.rewards)
    dones = np.asarray(trace.dones)
    truncated = np.asarray(trace.truncated)
    truncation_reason = np.asarray(trace.truncation_reason)
    pass_attempts = np.asarray(trace.pass_attempts)
    completed_passes = np.asarray(trace.completed_passes)
    assists = np.asarray(trace.assists)
    turnovers = np.asarray(trace.turnovers)
    shot_attempts = np.asarray(trace.shot_attempts)
    shot_makes = np.asarray(trace.shot_makes)
    shot_dunks = np.asarray(trace.shot_dunks)
    shot_twos = np.asarray(trace.shot_twos)
    shot_threes = np.asarray(trace.shot_threes)
    rebound_attempts = np.asarray(trace.rebound_attempts)
    offensive_rebounds = np.asarray(trace.offensive_rebounds)
    defensive_rebounds = np.asarray(trace.defensive_rebounds)
    rebound_target_cells = np.asarray(trace.rebound_target_cells)
    rebound_winners = np.asarray(trace.rebound_winners)
    rebound_global_contests = np.asarray(trace.rebound_global_contests)
    shot_clock_reset_14 = np.asarray(trace.shot_clock_reset_14)
    intent_index = np.asarray(trace.intent_index)
    intent_active = np.asarray(trace.intent_active)
    intent_age = np.asarray(trace.intent_age)
    intent_commitment_remaining = np.asarray(trace.intent_commitment_remaining)
    intent_visible_to_defense = np.asarray(trace.intent_visible_to_defense)
    defense_intent_index = np.asarray(trace.defense_intent_index)
    defense_intent_active = np.asarray(trace.defense_intent_active)
    defense_intent_age = np.asarray(trace.defense_intent_age)
    defense_intent_commitment_remaining = np.asarray(trace.defense_intent_commitment_remaining)
    offensive_three_seconds = np.asarray(trace.offensive_three_seconds)
    defensive_lane_violations = np.asarray(trace.defensive_lane_violations)
    terminal_episode_steps = np.asarray(trace.terminal_episode_steps)
    offense_score = np.asarray(trace.offense_score)
    defense_score = np.asarray(trace.defense_score)
    final_offense = np.asarray(final_state.offense_score)
    final_defense = np.asarray(final_state.defense_score)
    return {
        "update_index": int(update_index),
        "env_index": int(env_index),
        "trajectory_length": int(positions.shape[0]),
        "positions": positions[:, env_index].astype(np.int32),
        "ball_holder": ball_holder[:, env_index].astype(np.int32),
        "shot_clock": shot_clock[:, env_index].astype(np.int32),
        "full_actions": full_actions[:, env_index].astype(np.int32),
        "rewards": rewards[:, env_index].astype(np.float32),
        "dones": dones[:, env_index].astype(np.int8),
        "truncated": truncated[:, env_index].astype(np.int8),
        "truncation_reason": truncation_reason[:, env_index].astype(np.int32),
        "pass_attempts": pass_attempts[:, env_index].astype(np.int8),
        "completed_passes": completed_passes[:, env_index].astype(np.int8),
        "assists": assists[:, env_index].astype(np.int8),
        "turnovers": turnovers[:, env_index].astype(np.int8),
        "shot_attempts": shot_attempts[:, env_index].astype(np.int8),
        "shot_makes": shot_makes[:, env_index].astype(np.int8),
        "shot_dunks": shot_dunks[:, env_index].astype(np.int8),
        "shot_twos": shot_twos[:, env_index].astype(np.int8),
        "shot_threes": shot_threes[:, env_index].astype(np.int8),
        "rebound_attempts": rebound_attempts[:, env_index].astype(np.int8),
        "offensive_rebounds": offensive_rebounds[:, env_index].astype(np.int8),
        "defensive_rebounds": defensive_rebounds[:, env_index].astype(np.int8),
        "rebound_target_cells": rebound_target_cells[:, env_index].astype(np.int32),
        "rebound_winners": rebound_winners[:, env_index].astype(np.int32),
        "rebound_global_contests": rebound_global_contests[:, env_index].astype(np.int8),
        "shot_clock_reset_14": shot_clock_reset_14[:, env_index].astype(np.int8),
        "intent_index": intent_index[:, env_index].astype(np.int32),
        "intent_active": intent_active[:, env_index].astype(np.int8),
        "intent_age": intent_age[:, env_index].astype(np.int32),
        "intent_commitment_remaining": intent_commitment_remaining[:, env_index].astype(np.int32),
        "intent_visible_to_defense": intent_visible_to_defense[:, env_index].astype(np.int8),
        "defense_intent_index": defense_intent_index[:, env_index].astype(np.int32),
        "defense_intent_active": defense_intent_active[:, env_index].astype(np.int8),
        "defense_intent_age": defense_intent_age[:, env_index].astype(np.int32),
        "defense_intent_commitment_remaining": defense_intent_commitment_remaining[:, env_index].astype(np.int32),
        "offensive_three_seconds": offensive_three_seconds[:, env_index].astype(np.int8),
        "defensive_lane_violations": defensive_lane_violations[:, env_index].astype(np.int8),
        "terminal_episode_steps": terminal_episode_steps[:, env_index].astype(np.int32),
        "offense_score": offense_score[:, env_index].astype(np.float32),
        "defense_score": defense_score[:, env_index].astype(np.float32),
        "final_offense_score": float(final_offense[env_index]),
        "final_defense_score": float(final_defense[env_index]),
    }
