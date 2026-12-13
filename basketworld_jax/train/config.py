import argparse

from basketworld_jax.shot_defense import SHOT_DEFENSE_DEFAULTS


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PPO models using self-play.")
    parser.add_argument("--train-opponents", action="store_true", help="Train opponents too: independently update sampled policies in the bounded pool.")
    parser.add_argument(
        "--grid-size", type=int, default=12, help="The size of the grid."
    )
    parser.add_argument(
        "--court-rows",
        dest="court_rows",
        type=int,
        default=None,
        help="Number of rows in the court (defaults to grid-size if None).",
    )
    parser.add_argument(
        "--court-cols",
        dest="court_cols",
        type=int,
        default=None,
        help="Number of columns in the court (defaults to grid-size if None).",
    )
    parser.add_argument(
        "--layup-pct", type=float, default=0.60, help="Percentage of layups."
    )
    parser.add_argument(
        "--layup-std",
        type=float,
        default=0.0,
        help="Std dev for per-player layup percentage sampling.",
    )
    parser.add_argument(
        "--three-pt-pct", type=float, default=0.37, help="Percentage of three-pointers."
    )
    parser.add_argument(
        "--three-pt-std",
        type=float,
        default=0.0,
        help="Std dev for per-player three-point percentage sampling.",
    )
    parser.add_argument(
        "--three-point-distance",
        type=float,
        default=4.0,
        help="Hex distance defining the three-point line.",
    )
    parser.add_argument(
        "--three-point-short-distance",
        type=float,
        default=None,
        help="Optional short corner distance for 3pt line (like NBA). If None, uses circular arc.",
    )
    parser.add_argument(
        "--three-pt-extra-hex-decay",
        type=float,
        default=0.05,
        help=(
            "Absolute FG% decay applied per hex beyond (three_point_distance + 1). "
            "Example: 0.05 = minus 5 percentage points per extra hex."
        ),
    )
    parser.add_argument(
        "--players", type=int, default=2, help="Number of players per side."
    )
    parser.add_argument(
        "--shot-clock", type=int, default=20, help="Steps in the shot clock."
    )
    parser.add_argument(
        "--min-shot-clock",
        dest="min_shot_clock",
        type=int,
        default=10,
        help="Minimum steps for randomly initialized shot clock at reset.",
    )
    parser.add_argument(
        "--alternations",
        type=int,
        default=10,
        help="Number of times to alternate training.",
    )
    parser.add_argument(
        "--steps-per-alternation",
        type=int,
        default=1,
        help="Starting timesteps to train each policy per alternation (or constant if no end specified).",
    )
    parser.add_argument(
        "--steps-per-alternation-end",
        type=int,
        default=None,
        help="Ending timesteps per alternation. If specified, steps will be scheduled from start to end.",
    )
    parser.add_argument(
        "--steps-per-alternation-schedule",
        type=str,
        default="linear",
        choices=["linear", "log", "constant"],
        help="Schedule type for steps-per-alternation: 'linear' interpolates linearly, 'log' uses logarithmic curve (slower increase early, faster late), 'constant' uses start value only.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=2048,
        help="PPO hyperparameter: Number of steps to run for each environment per update.",
    )
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.025,
        help="PPO hyperparameter: Target KL divergence for early stopping.",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=10,
        help="PPO hyperparameter: Number of epochs when optimizing the surrogate.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="PPO hyperparameter: Discount factor for future rewards.",
    )
    parser.add_argument(
        "--vf-coef",
        type=float,
        default=0.5,
        help="PPO hyperparameter: Weight for value function loss.",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0,
        help="PPO hyperparameter: Weight for entropy loss.",
    )
    # Optional entropy schedule across training (or an explicit decay horizon).
    parser.add_argument(
        "--ent-coef-start",
        type=float,
        default=None,
        help="If set, start entropy coefficient at this value and decay linearly.",
    )
    parser.add_argument(
        "--ent-coef-end",
        type=float,
        default=None,
        help="If set with --ent-coef-start, end entropy coefficient at this value.",
    )
    parser.add_argument(
        "--ent-schedule",
        type=str,
        choices=["linear", "exp"],
        default="linear",
        help="Entropy schedule type when start/end are provided.",
    )
    parser.add_argument(
        "--entropy-decay-updates",
        type=int,
        default=None,
        help=(
            "Optional update at which the entropy schedule reaches --ent-coef-end. "
            "Afterward it remains at the end value. The default null uses the full "
            "--num-updates horizon, preserving the existing behavior."
        ),
    )
    parser.add_argument(
        "--ent-bump-updates",
        type=int,
        default=0,
        help="If >0 with schedule, number of PPO updates to multiply entropy at start of each segment.",
    )
    parser.add_argument(
        "--ent-bump-rollouts",
        type=int,
        default=0,
        help="Deprecated alias of --ent-bump-updates; counted as updates.",
    )
    parser.add_argument(
        "--ent-bump-multiplier",
        type=float,
        default=1.0,
        help="Multiplier applied to entropy during bump rollouts (>=1.0).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="PPO hyperparameter: Minibatch size."
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2.5e-4,
        help="Learning rate for PPO optimizers.",
    )
    parser.add_argument(
        "--net-arch",
        type=int,
        nargs="+",
        default=None,
        help="The size of the neural network layers (e.g., 128 128).",
    )
    parser.add_argument(
        "--net-arch-pi",
        type=int,
        nargs="+",
        default=[64, 64],
        help="Actor (policy) MLP hidden sizes, e.g. 64 64. Ignored if --net-arch is set.",
    )
    parser.add_argument(
        "--net-arch-vf",
        type=int,
        nargs="+",
        default=[64, 64],
        help="Critic (value) MLP hidden sizes, e.g. 64 64. Ignored if --net-arch is set.",
    )
    parser.add_argument(
        "--use-dual-critic",
        action="store_true",
        default=False,
        help="Use separate value networks for offense and defense (recommended for zero-sum self-play).",
    )
    parser.add_argument(
        "--use-dual-policy",
        action="store_true",
        default=False,
        help="Use separate action networks for offense and defense. Enables distinct strategies for each role. Implies --use-dual-critic.",
    )
    parser.add_argument(
        "--set-embed-dim",
        type=int,
        default=64,
        help="Set-attention token embedding dimension.",
    )
    parser.add_argument(
        "--set-heads",
        type=int,
        default=4,
        help="Number of attention heads for set-attention policy.",
    )
    parser.add_argument(
        "--set-token-mlp-dim",
        type=int,
        default=64,
        help="Hidden dimension for the set-attention token MLP.",
    )
    parser.add_argument(
        "--set-token-activation",
        type=str,
        choices=["tanh", "relu", "gelu", "silu"],
        default="relu",
        help="Activation function for the set-attention token MLP.",
    )
    parser.add_argument(
        "--set-head-activation",
        type=str,
        choices=["tanh", "relu", "gelu", "silu"],
        default="tanh",
        help="Activation function for the post-attention head MLP.",
    )
    parser.add_argument(
        "--set-cls-tokens",
        type=int,
        default=2,
        help="Number of CLS tokens for set-attention policy (2 for dual critics).",
    )
    parser.add_argument(
        "--set-intent-embedding-enabled",
        dest="set_intent_embedding_enabled",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help=(
            "Enable explicit learned intent embedding in set-attention extractor "
            "(applies only when intent globals are present)."
        ),
    )
    parser.add_argument(
        "--set-intent-embedding-dim",
        dest="set_intent_embedding_dim",
        type=int,
        default=16,
        help="Embedding dimension for latent intent conditioning in set-attention extractor.",
    )
    parser.add_argument(
        "--mirror-episode-prob",
        type=float,
        default=0.0,
        help="Probability of mirroring observations/actions for an entire episode (set-obs only).",
    )
    parser.add_argument(
        "--init-critic-from-run",
        type=str,
        default=None,
        help="MLflow run_id to initialize critic weights from (transfer learning). Only value heads are transferred.",
    )
    parser.add_argument(
        "--continue-run-id",
        type=str,
        default=None,
        help="If set, load latest offense/defense policies from this MLflow run and continue training. Also appends new artifacts using continued alternation indices.",
    )
    parser.add_argument(
        "--continue-schedule-mode",
        type=str,
        choices=["extend", "constant", "restart"],
        default="extend",
        help=(
            "How to handle schedules when continuing training: "
            "'extend' (default) - continue schedules from where they left off, adding more training to the original total; "
            "'constant' - use the final schedule values (where the previous run ended) as constants; "
            "'restart' - restart schedules from scratch using new parameters."
        ),
    )
    parser.add_argument(
        "--restart-entropy-on-continue",
        dest="restart_entropy_on_continue",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="DEPRECATED: Use --continue-schedule-mode=restart instead. When continuing from a run, reset num_timesteps and reinitialize ent_coef to the schedule start.",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=2,
        help="Run evaluation every N alternations. Set to 0 to disable.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=10,
        help="Number of episodes to run for each evaluation.",
    )
    parser.add_argument(
        "--defender-pressure-distance",
        type=int,
        default=1,
        help="Distance at which defender pressure is applied.",
    )
    parser.add_argument(
        "--defender-pressure-turnover-chance",
        type=float,
        default=0.05,
        help="Chance of a defender pressure turnover.",
    )
    parser.add_argument(
        "--defender-pressure-decay-lambda",
        type=float,
        default=1.0,
        help="Exponential decay rate for defender pressure.",
    )
    parser.add_argument("--pressure-skill-mean", type=float, default=0.0, help="Mean episode-stable defender pressure skill.")
    parser.add_argument("--pressure-skill-std", type=float, default=0.0, help="Stddev of episode-stable defender pressure skill.")
    parser.add_argument("--shot-contest-skill-mean", type=float, default=0.0, help="Mean episode-stable defensive shot-contest skill.")
    parser.add_argument("--shot-contest-skill-std", type=float, default=0.0, help="Stddev of episode-stable defensive shot-contest skill.")
    parser.add_argument("--ball-handling-skill-mean", type=float, default=0.0, help="Mean episode-stable offensive ball-handling skill.")
    parser.add_argument("--ball-handling-skill-std", type=float, default=0.0, help="Stddev of episode-stable offensive ball-handling skill.")
    parser.add_argument(
        "--pressure-skill-effect-weight",
        type=float,
        default=0.0,
        help="Logit-space weight on pressure skill minus ball-handling skill. Zero preserves legacy pressure probabilities.",
    )
    parser.add_argument(
        "--shot-contest-skill-effect-weight",
        type=float,
        default=0.0,
        help="Logit-space weight applied to each eligible defender's geometric shot-contest reduction. Zero preserves legacy shot pressure exactly.",
    )
    parser.add_argument(
        "--tensorboard-path",
        type=str,
        default=None,
        help="Path to save TensorBoard logs (set to None if using MLflow).",
    )
    parser.add_argument(
        "--mlflow-experiment-name",
        type=str,
        default="BasketWorld_Training",
        help="Name of the MLflow experiment.",
    )
    parser.add_argument(
        "--mlflow-run-name", type=str, default=None, help="Name of the MLflow run."
    )
    parser.add_argument(
        "--mlflow-resume-run-id",
        type=str,
        default="",
        help="Existing MLflow run ID to reopen when resuming an app-managed worker.",
    )
    parser.add_argument(
        "--mlflow-episode-log-every-rollouts",
        type=int,
        default=10,
        help="Log episode-aggregate metrics to MLflow every N rollouts (default: 10).",
    )
    parser.add_argument(
        "--mlflow-gradnorm-log-every-rollouts",
        type=int,
        default=10,
        help="Log gradient norm diagnostics every N rollouts (default: 10).",
    )
    parser.add_argument(
        "--mlflow-schedule-log-every-rollouts",
        type=int,
        default=10,
        help="Log scheduled scalar metrics (pass bias/curriculum) every N rollouts (default: 10).",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=8,
        help="Number of parallel environments to run for each policy during training.",
    )
    parser.add_argument(
        "--use-vec-normalize",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="(DEPRECATED - no longer used) Previously used VecNormalize wrapper. "
        "Kept for MLflow compatibility.",
    )
    parser.add_argument(
        "--shot-pressure-enabled",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Enable defender shot pressure model.",
    )
    parser.add_argument(
        "--shot-pressure-max",
        type=float,
        default=0.5,
        help="Max multiplicative reduction at distance 1 (e.g., 0.5 -> up to -50%).",
    )
    parser.add_argument(
        "--shot-pressure-lambda",
        type=float,
        default=1.0,
        help="Exponential decay rate per hex for shot pressure.",
    )
    parser.add_argument(
        "--shot-pressure-arc-degrees",
        type=float,
        default=60.0,
        help="Arc width centered toward basket for pressure eligibility.",
    )
    parser.add_argument(
        "--enable-env-profiling",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Enable timing instrumentation inside the environment and log averages to MLflow after each alternation.",
    )
    parser.add_argument(
        "--profiling-sample-rate",
        type=float,
        default=1.0,
        help="Fraction of episodes to profile when profiling is enabled (0.0-1.0). Lower values reduce overhead. Default: 1.0 (profile all episodes).",
    )
    parser.add_argument(
        "--spawn-distance",
        type=int,
        default=3,
        help="minimum distance from basket at which players spawn.",
    )
    parser.add_argument(
        "--max-spawn-distance",
        dest="max_spawn_distance",
        type=lambda v: None if v == "" or str(v).lower() == "none" else int(v),
        default=None,
        help="maximum distance from basket at which players spawn (None = unlimited). Use with --spawn-distance for curriculum learning.",
    )
    parser.add_argument(
        "--defender-spawn-distance",
        dest="defender_spawn_distance",
        type=int,
        default=0,
        help="randomize defender spawn distance from matched offense player (0 = spawn adjacent; N = spawn 1-N hexes away).",
    )
    parser.add_argument(
        "--defender-guard-distance",
        dest="defender_guard_distance",
        type=int,
        default=1,
        help=(
            "Hex distance (N) within which a defender reset their lane counter if guarding "
            "an offensive player while in the lane. 0 disables guarding resets."
        ),
    )
    parser.add_argument(
        "--offense-spawn-boundary-margin",
        dest="offense_spawn_boundary_margin",
        type=int,
        default=0,
        help=(
            "Number of hex rings to keep offense spawns away from the court boundary "
            "(0 = no restriction)."
        ),
    )
    parser.add_argument(
        "--start-template-enabled",
        dest="start_template_enabled",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Enable optional start-template curriculum for structured reset formations.",
    )
    parser.add_argument(
        "--start-template-library",
        dest="start_template_library",
        type=lambda v: None if v == "" or str(v).lower() == "none" else str(v),
        default=None,
        help="Path to a JSON or YAML start-template library file.",
    )
    parser.add_argument(
        "--start-template-prob",
        dest="start_template_prob",
        type=float,
        default=0.0,
        help="Probability that a reset uses a sampled start template instead of default spawning.",
    )
    parser.add_argument(
        "--start-template-jitter-scale",
        dest="start_template_jitter_scale",
        type=float,
        default=1.0,
        help="Global multiplier applied to per-player template jitter radii.",
    )
    parser.add_argument(
        "--start-template-mirror-prob",
        dest="start_template_mirror_prob",
        type=float,
        default=0.5,
        help="Probability of mirroring a mirrorable start template left/right.",
    )
    parser.add_argument(
        "--start-template-strict",
        dest="start_template_strict",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Fail fast on invalid or unreadable start-template libraries instead of disabling the feature.",
    )
    parser.add_argument(
        "--deterministic-opponent",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Use deterministic opponent actions.",
    )
    parser.add_argument(
        "--opponent-pool-size",
        type=int,
        default=10,
        help="Cache capacity with snapshot cadence > 0; legacy recent sampling window otherwise.",
    )
    parser.add_argument(
        "--opponent-snapshot-every-updates",
        type=int,
        default=0,
        help="Capture weight-only opponents at U1, then every N updates (recommended 50); "
        "0 preserves legacy checkpoint-based pooling. Independent of disk/Elo schedules.",
    )
    parser.add_argument("--opponent-pool-sampling", choices=("recency", "pfsp"), default="recency",
                        help="Opponent sampler: legacy recency or opt-in blended PFSP over all eligible checkpoints.")
    parser.add_argument("--opponent-pfsp-exponent", type=float, default=1.0,
                        help="Competitive checkpoint weighting exponent: 1 preserves existing behavior; larger values favor closer matchups. Hard-opponent weighting is unchanged. Must be finite and positive.")
    parser.add_argument("--opponent-pfsp-alpha", type=float, default=0.5,
                        help="PFSP blend in [0,1]: 0 favors even matches; 1 favors hard opponents.")
    parser.add_argument("--opponent-pfsp-epsilon", type=float, default=0.1,
                        help="PFSP uniform exploration fraction over the eligible archive, in [0,1].")
    parser.add_argument(
        "--opponent-pool-beta",
        type=float,
        default=0.7,
        help="Geometric decay factor for opponent sampling (0=uniform, 1=most recent only).",
    )
    parser.add_argument(
        "--opponent-pool-exploration",
        type=float,
        default=0.15,
        help="Probability of sampling from ALL history instead of just recent pool (0-1).",
    )
    parser.add_argument(
        "--per-env-opponent-sampling",
        action="store_true",
        help="Sample different opponents for each parallel environment using geometric distribution (prevents forgetting). Each of the --num-envs workers independently samples from last K checkpoints with recency bias. Default: single opponent per alternation.",
    )
    parser.add_argument(
        "--allow-dunks",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Allow players to enter basket hex and enable dunk shots from basket cell.",
    )
    parser.add_argument(
        "--dunk-pct",
        type=float,
        default=0.90,
        help="Probability of a dunk (shot from basket cell).",
    )
    parser.add_argument(
        "--dunk-std",
        type=float,
        default=0.0,
        help="Std dev for per-player dunk percentage sampling.",
    )
    parser.add_argument(
        "--use-egocentric-obs",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="[DEPRECATED] Observations now use absolute coordinates. This flag is ignored.",
    )
    parser.add_argument(
        "--egocentric-rotate-to-hoop",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="[DEPRECATED] Rotation is no longer used with absolute coordinates. This flag is ignored.",
    )
    parser.add_argument(
        "--include-hoop-vector",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Append hoop position vector (absolute coordinates) to observation.",
    )
    parser.add_argument(
        "--normalize-obs",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Normalize relative coordinates to roughly [-1,1].",
    )
    parser.add_argument(
        "--use-set-obs",
        dest="use_set_obs",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Expose set-based token observations under 'players' and 'globals' "
        "(keeps existing obs keys).",
    )
    parser.add_argument(
        "--enable-intent-learning",
        dest="enable_intent_learning",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Enable latent intent state/features for emergent play learning.",
    )
    parser.add_argument(
        "--num-intents",
        dest="num_intents",
        type=int,
        default=8,
        help="Number of latent intent categories when intent learning is enabled.",
    )
    parser.add_argument(
        "--intent-commitment-steps",
        dest="intent_commitment_steps",
        type=int,
        default=4,
        help="Commitment horizon (steps) for an active intent state.",
    )
    parser.add_argument(
        "--intent-null-prob",
        dest="intent_null_prob",
        type=float,
        default=0.2,
        help="Probability of sampling no active intent for an episode.",
    )
    parser.add_argument(
        "--intent-visible-to-defense-prob",
        dest="intent_visible_to_defense_prob",
        type=float,
        default=0.0,
        help="Probability that defense-visible intent is exposed in an episode.",
    )
    parser.add_argument(
        "--enable-defense-intent-learning",
        dest="enable_defense_intent_learning",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Enable a separate latent intent state for the defense policy.",
    )
    parser.add_argument(
        "--defense-intent-null-prob",
        dest="defense_intent_null_prob",
        type=float,
        default=1.0,
        help="Probability of sampling no active defense intent for an episode.",
    )
    parser.add_argument(
        "--intent-null-prob-end",
        dest="intent_null_prob_end",
        type=float,
        default=None,
        help=(
            "Optional target for scheduling intent null probability over training. "
            "If omitted, intent_null_prob remains constant."
        ),
    )
    parser.add_argument(
        "--intent-visible-to-defense-prob-end",
        dest="intent_visible_to_defense_prob_end",
        type=float,
        default=None,
        help=(
            "Optional target for scheduling defense-visible intent probability over training. "
            "If omitted, intent_visible_to_defense_prob remains constant."
        ),
    )
    parser.add_argument(
        "--intent-obs-mode",
        dest="intent_obs_mode",
        type=str,
        choices=["private_offense", "public", "hidden"],
        default="private_offense",
        help="Intent observability mode for role-conditioned observations.",
    )
    parser.add_argument(
        "--intent-diversity-enabled",
        dest="intent_diversity_enabled",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Enable DIAYN-style diversity bonus for latent intent learning.",
    )
    parser.add_argument(
        "--intent-diversity-beta-target",
        dest="intent_diversity_beta_target",
        type=float,
        default=0.05,
        help="Target scale for intent diversity bonus.",
    )
    parser.add_argument(
        "--intent-diversity-warmup-steps",
        dest="intent_diversity_warmup_steps",
        type=int,
        default=1_000_000,
        help="Number of timesteps before diversity bonus starts.",
    )
    parser.add_argument(
        "--intent-diversity-ramp-steps",
        dest="intent_diversity_ramp_steps",
        type=int,
        default=1_000_000,
        help="Timesteps to ramp diversity beta from 0 to target after warmup.",
    )
    parser.add_argument(
        "--intent-diversity-clip",
        dest="intent_diversity_clip",
        type=float,
        default=2.0,
        help="Clip range for normalized intent bonus.",
    )
    parser.add_argument(
        "--task-reward-scale-start",
        dest="task_reward_scale_start",
        type=float,
        default=None,
        help=(
            "Initial scale applied to aggregated environment task reward returned to PPO. "
            "Use values below 1.0 for DIAYN-first curricula."
        ),
    )
    parser.add_argument(
        "--task-reward-scale-end",
        dest="task_reward_scale_end",
        type=float,
        default=None,
        help="Final scale applied to aggregated environment task reward returned to PPO.",
    )
    parser.add_argument(
        "--task-reward-scale-warmup-steps",
        dest="task_reward_scale_warmup_steps",
        type=int,
        default=0,
        help="Timesteps to hold task reward at the start scale before ramping.",
    )
    parser.add_argument(
        "--task-reward-scale-ramp-steps",
        dest="task_reward_scale_ramp_steps",
        type=int,
        default=1,
        help="Timesteps to ramp task reward scale from start to end after warmup.",
    )
    parser.add_argument(
        "--intent-disc-lr",
        dest="intent_disc_lr",
        type=float,
        default=3e-4,
        help="Learning rate for intent discriminator.",
    )
    parser.add_argument(
        "--intent-disc-batch-size",
        dest="intent_disc_batch_size",
        type=int,
        default=256,
        help="Batch size for intent discriminator updates.",
    )
    parser.add_argument(
        "--intent-disc-updates-per-rollout",
        dest="intent_disc_updates_per_rollout",
        type=int,
        default=2,
        help="Number of discriminator updates at each rollout end.",
    )
    parser.add_argument(
        "--intent-disc-hidden-dim",
        dest="intent_disc_hidden_dim",
        type=int,
        default=128,
        help="Hidden dimension for MLP discriminator.",
    )
    parser.add_argument(
        "--intent-disc-encoder-type",
        dest="intent_disc_encoder_type",
        choices=["mlp_mean", "gru", "set_step"],
        default="mlp_mean",
        help="Encoder type for intent discriminator.",
    )
    parser.add_argument(
        "--intent-disc-step-dim",
        dest="intent_disc_step_dim",
        type=int,
        default=64,
        help="Per-step embedding dimension for GRU discriminator.",
    )
    parser.add_argument(
        "--intent-disc-console-log-every-rollouts",
        dest="intent_disc_console_log_every_rollouts",
        type=int,
        default=0,
        help="Print discriminator pass summary every N rollouts. 0 disables console tracing.",
    )
    parser.add_argument(
        "--intent-disc-dropout",
        dest="intent_disc_dropout",
        type=float,
        default=0.1,
        help="Dropout for discriminator MLP.",
    )
    parser.add_argument(
        "--intent-disc-max-obs-dim",
        dest="intent_disc_max_obs_dim",
        type=int,
        default=256,
        help="Max flattened observation features used by discriminator input.",
    )
    parser.add_argument(
        "--intent-disc-max-action-dim",
        dest="intent_disc_max_action_dim",
        type=int,
        default=16,
        help="Max flattened action features used by discriminator input.",
    )
    parser.add_argument(
        "--intent-disc-include-shot-clock",
        dest="intent_disc_include_shot_clock",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Include shot_clock in set-step discriminator globals.",
    )
    parser.add_argument(
        "--intent-disc-include-pressure-exposure",
        dest="intent_disc_include_pressure_exposure",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Include pressure_exposure in set-step discriminator globals.",
    )
    parser.add_argument(
        "--disc-eval-batch-output",
        dest="disc_eval_batch_output",
        nargs="?",
        const=True,
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help=(
            "Export discriminator eval batches alongside alternation checkpoints. "
            "Can be passed as a bare flag or with an explicit true/false value."
        ),
    )
    parser.add_argument(
        "--intent-disc-eval-holdout-fraction",
        dest="intent_disc_eval_holdout_fraction",
        type=float,
        default=0.25,
        help=(
            "Fraction of completed intent episodes reserved for discriminator holdout "
            "metrics each rollout. 0 disables the split and falls back to train-batch eval."
        ),
    )
    parser.add_argument(
        "--intent-disc-current-policy-only",
        dest="intent_disc_current_policy_only",
        nargs="?",
        const=True,
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help=(
            "Train/evaluate the intent discriminator only on offense episodes "
            "generated by the current training-side policy. Disable to include "
            "frozen-opponent offense episodes from defense-training envs too."
        ),
    )
    parser.add_argument(
        "--intent-selector-enabled",
        dest="intent_selector_enabled",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Enable a learned high-level selector mu(z|s) for offense intent at possession start.",
    )
    parser.add_argument(
        "--intent-selector-mode",
        dest="intent_selector_mode",
        choices=["integrated"],
        default="integrated",
        help="Selector implementation path.",
    )
    parser.add_argument(
        "--intent-selector-hidden-dim",
        dest="intent_selector_hidden_dim",
        type=int,
        default=64,
        help="Hidden width for the intent selector head.",
    )
    parser.add_argument(
        "--intent-selector-alpha-start",
        dest="intent_selector_alpha_start",
        type=float,
        default=0.0,
        help="Initial probability of using the learned selector instead of uniform intent sampling.",
    )
    parser.add_argument(
        "--intent-selector-alpha-end",
        dest="intent_selector_alpha_end",
        type=float,
        default=1.0,
        help="Final probability of using the learned selector instead of uniform intent sampling.",
    )
    parser.add_argument(
        "--intent-selector-alpha-warmup-steps",
        dest="intent_selector_alpha_warmup_steps",
        type=int,
        default=0,
        help="Timesteps to wait before ramping selector-driven play calling.",
    )
    parser.add_argument(
        "--intent-selector-alpha-ramp-steps",
        dest="intent_selector_alpha_ramp_steps",
        type=int,
        default=1,
        help="Timesteps over which selector influence ramps from alpha-start to alpha-end.",
    )
    parser.add_argument(
        "--intent-selector-eps-start",
        dest="intent_selector_eps_start",
        type=float,
        default=0.0,
        help="Initial uniform-exploration floor mixed into selector sampling when the selector branch is used.",
    )
    parser.add_argument(
        "--intent-selector-eps-end",
        dest="intent_selector_eps_end",
        type=float,
        default=0.0,
        help="Final uniform-exploration floor mixed into selector sampling when the selector branch is used.",
    )
    parser.add_argument(
        "--intent-selector-eps-warmup-steps",
        dest="intent_selector_eps_warmup_steps",
        type=int,
        default=0,
        help="Timesteps to wait before ramping the selector exploration floor.",
    )
    parser.add_argument(
        "--intent-selector-eps-ramp-steps",
        dest="intent_selector_eps_ramp_steps",
        type=int,
        default=1,
        help="Timesteps over which selector exploration floor ramps from eps-start to eps-end.",
    )
    parser.add_argument(
        "--intent-selector-entropy-coef",
        dest="intent_selector_entropy_coef",
        type=float,
        default=0.01,
        help="Entropy regularization coefficient for the high-level intent selector.",
    )
    parser.add_argument(
        "--intent-selector-usage-reg-coef",
        dest="intent_selector_usage_reg_coef",
        type=float,
        default=0.01,
        help="KL-to-uniform regularization coefficient to keep selector intent usage broad during ramp-in.",
    )
    parser.add_argument(
        "--intent-selector-value-coef",
        dest="intent_selector_value_coef",
        type=float,
        default=0.5,
        help="Value loss coefficient for the integrated selector critic.",
    )
    parser.add_argument(
        "--intent-selector-template-metrics-log-every-rollouts",
        dest="intent_selector_template_metrics_log_every_rollouts",
        type=int,
        default=8,
        help=(
            "How often to log per-template selector MLflow metrics. "
            "Global selector metrics still log every rollout."
        ),
    )
    parser.add_argument(
        "--intent-selector-train-every-rollouts",
        dest="intent_selector_train_every_rollouts",
        type=int,
        default=1,
        help=(
            "Train the integrated selector every N rollouts instead of every rollout. "
            "Selector samples accumulate between updates."
        ),
    )
    parser.add_argument(
        "--intent-selector-max-samples-per-update",
        dest="intent_selector_max_samples_per_update",
        type=int,
        default=0,
        help=(
            "Cap the number of selector samples used in one selector update. "
            "0 means use all accumulated samples."
        ),
    )
    parser.add_argument(
        "--intent-selector-multiselect-enabled",
        dest="intent_selector_multiselect_enabled",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Allow integrated selector reselection on completed pass boundaries within a possession.",
    )
    parser.add_argument(
        "--intent-selector-min-play-steps",
        dest="intent_selector_min_play_steps",
        type=int,
        default=3,
        help="Minimum segment length before a completed pass can trigger selector reselection.",
    )
    parser.add_argument(
        "--intent-disc-lambda-shot",
        dest="intent_disc_lambda_shot",
        type=float,
        default=0.0,
        help="Auxiliary BCE weight for discriminator shot-end prior.",
    )
    parser.add_argument(
        "--intent-disc-lambda-q",
        dest="intent_disc_lambda_q",
        type=float,
        default=0.0,
        help="Auxiliary MSE weight for discriminator shot-quality prior.",
    )
    parser.add_argument(
        "--intent-policy-sensitivity-enabled",
        dest="intent_policy_sensitivity_enabled",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Log diagnostic metrics for policy sensitivity to latent intent.",
    )
    parser.add_argument(
        "--intent-policy-sensitivity-sample-states",
        dest="intent_policy_sensitivity_sample_states",
        type=int,
        default=32,
        help="Reservoir sample size of offense states per rollout for intent sensitivity diagnostics.",
    )
    parser.add_argument(
        "--intent-policy-sensitivity-log-every-rollouts",
        dest="intent_policy_sensitivity_log_every_rollouts",
        type=int,
        default=4,
        help="How often to log intent policy-sensitivity metrics.",
    )
    parser.add_argument(
        "--mask-occupied-moves",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Disallow moves into currently occupied neighboring hexes.",
    )
    parser.add_argument(
        "--enable-pass-gating",
        dest="enable_pass_gating",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Mask out pass actions that don't have a teammate in the arc. "
        "This prevents learning to avoid passing due to OOB turnovers.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use for training ('cuda', 'cpu', or 'auto').",
    )
    parser.add_argument(
        "--three-second-lane-width",
        type=int,
        default=1,
        help="Width of the lane in hexes (shared by offense and defense). 1 = 1 hex on each side of center line.",
    )
    parser.add_argument(
        "--three-second-lane-height",
        type=int,
        default=3,
        help="Height of the lane in hexes (shared by offense and defense). 1 = 1 hex on each side of center line.",
    )
    parser.add_argument(
        "--three-second-max-steps",
        type=int,
        default=3,
        help="Maximum steps a player can stay in the lane (shared by offense and defense).",
    )
    parser.add_argument(
        "--illegal-defense-enabled",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Enable illegal defense (defensive 3-second) rule.",
    )
    parser.add_argument(
        "--offensive-three-seconds",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Enable offensive 3-second violation rule.",
    )
    parser.add_argument(
        "--pass-reward",
        dest="pass_reward",
        type=float,
        default=0.0,
        help="Reward for successful pass (team-averaged).",
    )
    parser.add_argument(
        "--turnover-penalty",
        dest="turnover_penalty",
        type=float,
        default=0.0,
        help="Penalty for turnover (team-averaged).",
    )
    parser.add_argument(
        "--made-shot-reward-inside",
        dest="made_shot_reward_inside",
        type=float,
        default=2.0,
        help="Reward for made 2pt (team-averaged).",
    )
    parser.add_argument(
        "--made-shot-reward-three",
        dest="made_shot_reward_three",
        type=float,
        default=3.0,
        help="Reward for made 3pt (team-averaged).",
    )
    parser.add_argument(
        "--violation-reward",
        dest="violation_reward",
        type=float,
        default=1.0,
        help="Reward for violation (team-averaged).",
    )
    parser.add_argument(
        "--missed-shot-penalty",
        dest="missed_shot_penalty",
        type=float,
        default=0.0,
        help="Penalty for missed shot (team-averaged).",
    )
    parser.add_argument(
        "--potential-assist-reward",
        dest="potential_assist_reward",
        type=float,
        default=0,
        help="Reward for potential assist within window (team-averaged).",
    )
    parser.add_argument(
        "--full-assist-bonus",
        dest="full_assist_bonus",
        type=float,
        default=0,
        help="Additional reward for made shot within assist window (team-averaged).",
    )
    parser.add_argument(
        "--assist-window",
        dest="assist_window",
        type=int,
        default=3,
        help="Steps after pass that count toward assist window.",
    )
    parser.add_argument(
        "--potential-assist-pct",
        dest="potential_assist_pct",
        type=float,
        default=0,
        help="Potential assist reward as % of shot reward.",
    )
    parser.add_argument(
        "--full-assist-bonus-pct",
        dest="full_assist_bonus_pct",
        type=float,
        default=0,
        help="Full assist bonus as % of shot reward.",
    )
    parser.add_argument(
        "--rebound-terminal-reward-mode",
        dest="rebound_terminal_reward_mode",
        choices=("actual_points", "last_shot_ep_on_defensive_rebound", "last_shot_ep"),
        default="actual_points",
        help=(
            "Terminal possession reward used when rebounds are enabled. actual_points uses only sampled made-shot points; "
            "last_shot_ep pays terminal-shot EP; last_shot_ep_on_defensive_rebound is legacy and biased high relative to PPP."
        ),
    )
    parser.add_argument(
        "--base-steal-rate",
        dest="base_steal_rate",
        type=float,
        default=0.35,
        help="Base steal rate when defender is directly on pass line.",
    )
    parser.add_argument(
        "--steal-perp-decay",
        dest="steal_perp_decay",
        type=float,
        default=1.5,
        help="Exponential decay rate for steal chance perpendicular to pass line.",
    )
    parser.add_argument(
        "--steal-distance-factor",
        dest="steal_distance_factor",
        type=float,
        default=0.08,
        help="Factor by which pass distance increases steal chance.",
    )
    parser.add_argument(
        "--steal-position-weight-min",
        dest="steal_position_weight_min",
        type=float,
        default=0.3,
        help="Minimum steal weight for defenders near passer (1.0 at receiver). Defenders closer to receiver are more dangerous.",
    )
    parser.add_argument(
        "--pass-interception-model",
        dest="pass_interception_model",
        choices=("line", "lob_aware", "reaction"),
        default="line",
        help="Pass interception model: line keeps legacy line-of-sight risk; lob_aware adds passer/receiver pressure and softens lane risk for near-rim lob receivers; reaction uses the speed/reaction receiver-pressure model.",
    )
    parser.add_argument(
        "--pass-passer-pressure-weight",
        dest="pass_passer_pressure_weight",
        type=float,
        default=0.0,
        help="Additional lob-aware risk from defenders near the passer and aligned with the pass direction.",
    )
    parser.add_argument(
        "--pass-receiver-pressure-weight",
        dest="pass_receiver_pressure_weight",
        type=float,
        default=0.0,
        help="Additional lob-aware risk from defenders near the receiver and aligned with the catch path.",
    )
    parser.add_argument(
        "--pass-lob-lane-multiplier",
        dest="pass_lob_lane_multiplier",
        type=float,
        default=0.35,
        help="Multiplier applied to lane-interception risk for lob-aware passes to receivers near the rim.",
    )
    parser.add_argument(
        "--pass-lob-receiver-distance",
        dest="pass_lob_receiver_distance",
        type=float,
        default=1.0,
        help="Receiver hex distance from basket at or below which lob-aware lane-risk reduction applies.",
    )
    parser.add_argument(
        "--pass-speed",
        dest="pass_speed",
        type=float,
        default=3.5,
        help="Reaction pass model: pass speed in hexes per decision step.",
    )
    parser.add_argument(
        "--defender-reaction-time",
        dest="defender_reaction_time",
        type=float,
        default=0.35,
        help="Reaction pass model: defender reaction delay before moving toward the catch point.",
    )
    parser.add_argument(
        "--defender-speed",
        dest="defender_speed",
        type=float,
        default=1.25,
        help="Reaction pass model: defender closing speed in hexes per decision step.",
    )
    parser.add_argument(
        "--defender-reach-radius",
        dest="defender_reach_radius",
        type=float,
        default=0.65,
        help="Reaction pass model: extra catch-point contest radius.",
    )
    parser.add_argument(
        "--reaction-softness",
        dest="reaction_softness",
        type=float,
        default=0.55,
        help="Reaction pass model: sigmoid softness for reachable catch-point pressure.",
    )
    parser.add_argument(
        "--base-passer-risk",
        dest="base_passer_risk",
        type=float,
        default=0.06,
        help="Reaction pass model: base passer-side pressure hazard per nearby defender.",
    )
    parser.add_argument(
        "--passer-pressure-decay",
        dest="passer_pressure_decay",
        type=float,
        default=1.35,
        help="Reaction pass model: exponential decay for passer-side pressure with defender distance.",
    )
    parser.add_argument(
        "--base-receiver-risk",
        dest="base_receiver_risk",
        type=float,
        default=0.35,
        help="Reaction pass model: base receiver-side hazard multiplier per reacting defender.",
    )
    parser.add_argument(
        "--receiver-alignment-min",
        dest="receiver_alignment_min",
        type=float,
        default=0.35,
        help="Reaction pass model: minimum receiver pressure alignment multiplier.",
    )
    parser.add_argument(
        "--receiver-alignment-width",
        dest="receiver_alignment_width",
        type=float,
        default=2.0,
        help="Reaction pass model: perpendicular distance where receiver alignment fades to its floor.",
    )
    parser.add_argument(
        "--max-receiver-hazard",
        dest="max_receiver_hazard",
        type=float,
        default=0.85,
        help="Reaction pass model: maximum per-defender receiver-side hazard.",
    )
    parser.add_argument(
        "--lane-weight",
        dest="lane_weight",
        type=float,
        default=0.0,
        help="Reaction pass model: weight on the legacy line lane-risk term.",
    )
    parser.add_argument("--steal-skill-mean", type=float, default=0.0, help="Mean episode-stable defender interception skill.")
    parser.add_argument("--steal-skill-std", type=float, default=0.0, help="Stddev of episode-stable defender interception skill.")
    parser.add_argument("--passing-skill-mean", type=float, default=0.0, help="Mean episode-stable offensive passing skill.")
    parser.add_argument("--passing-skill-std", type=float, default=0.0, help="Stddev of episode-stable offensive passing skill.")
    parser.add_argument(
        "--steal-skill-effect-weight",
        type=float,
        default=0.0,
        help="Logit-space weight on steal skill minus passing skill. Zero preserves legacy interception probabilities.",
    )
    parser.add_argument(
        "--episode-sample-prob",
        dest="episode_sample_prob",
        type=float,
        default=1e-2,
        help="Probability of sampling an episode for logging.",
    )
    parser.add_argument(
        "--log-episode-artifacts",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Log episode CSVs as MLflow artifacts during training. Set to False to reduce I/O overhead and keep timing charts clean. Episodes are still tracked internally.",
    )
    parser.add_argument(
        "--enable-phi-shaping",
        dest="enable_phi_shaping",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=True,
        help="Enable potential-based reward shaping using best current shot quality.",
    )
    parser.add_argument(
        "--reward-shaping-gamma",
        dest="reward_shaping_gamma",
        type=float,
        default=None,
        help="Discount gamma used inside shaping term (should match PPO gamma).",
    )
    parser.add_argument(
        "--phi-use-ball-handler-only",
        dest="phi_use_ball_handler_only",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Use only ball-handler make prob for Phi instead of team best.",
    )
    parser.add_argument(
        "--phi-blend-weight",
        dest="phi_blend_weight",
        type=float,
        default=0.0,
        help="Blend weight w in [0,1] for Phi=(1-w)*aggregate_EP + w*ball_EP (ignored if ball-handler-only).",
    )
    parser.add_argument(
        "--phi-aggregation-mode",
        dest="phi_aggregation_mode",
        type=str,
        choices=[
            "team_best",
            "teammates_best",
            "teammates_avg",
            "team_avg",
            "team_worst",
            "teammates_worst",
        ],
        default="team_best",
        help="How to aggregate teammate EPs: 'team_best' (max including ball), 'teammates_best' (max excluding ball), 'teammates_avg' (mean excluding ball), 'team_avg' (mean including ball), 'team_worst' (min including ball), 'teammates_worst' (min excluding ball).",
    )
    parser.add_argument(
        "--phi-beta-start",
        dest="phi_beta_start",
        type=float,
        default=0.0,
        help="Initial beta multiplier for Phi shaping.",
    )
    parser.add_argument(
        "--phi-beta-end",
        dest="phi_beta_end",
        type=float,
        default=0.0,
        help="Final beta multiplier for Phi shaping (decays to this).",
    )
    parser.add_argument(
        "--phi-bump-updates",
        dest="phi_bump_updates",
        type=int,
        default=0,
        help="Number of PPO updates to bump phi_beta at start of each segment.",
    )
    parser.add_argument(
        "--phi-bump-multiplier",
        dest="phi_bump_multiplier",
        type=float,
        default=1.0,
        help="Multiplier applied to phi_beta during bump updates (>=1.0).",
    )
    parser.add_argument(
        "--pass-arc-start",
        dest="pass_arc_start",
        type=float,
        default=60,
        help="Initial passing arc degrees (e.g., 120).",
    )
    parser.add_argument(
        "--pass-arc-end",
        dest="pass_arc_end",
        type=float,
        default=60,
        help="Final passing arc degrees (e.g., 60).",
    )
    parser.add_argument(
        "--pass-oob-turnover-prob-start",
        dest="pass_oob_turnover_prob_start",
        type=float,
        default=1,
        help="Initial probability that pass without receiver is OOB turnover (e.g., 0.1).",
    )
    parser.add_argument(
        "--pass-oob-turnover-prob-end",
        dest="pass_oob_turnover_prob_end",
        type=float,
        default=1,
        help="Final OOB turnover probability when no receiver (e.g., 1.0).",
    )
    parser.add_argument(
        "--pass-arc-power",
        dest="pass_arc_power",
        type=float,
        default=1.0,
        help="Power applied to arc curriculum progress for steeper initial decay (default: 2.0, use 1.0 for linear).",
    )
    parser.add_argument(
        "--pass-oob-power",
        dest="pass_oob_power",
        type=float,
        default=1.0,
        help="Power applied to OOB curriculum progress for steeper initial decay (default: 2.0, use 1.0 for linear).",
    )
    parser.add_argument(
        "--pass-logit-bias-enabled",
        dest="pass_logit_bias_enabled",
        type=lambda v: str(v).lower() in ["1", "true", "yes", "y", "t"],
        default=False,
        help="Enable additive pass-logit bias.",
    )
    parser.add_argument(
        "--pass-logit-bias-start",
        dest="pass_logit_bias_start",
        type=float,
        default=None,
        help="Initial additive bias added to PASS action logits (e.g., 0.8).",
    )
    parser.add_argument(
        "--pass-logit-bias-end",
        dest="pass_logit_bias_end",
        type=float,
        default=None,
        help="Final additive bias (0 to disable at end).",
    )
    parser.add_argument(
        "--pass-prob-min",
        dest="pass_prob_min",
        type=float,
        default=None,
        help="Minimum total probability mass assigned to pass actions per player.",
    )
    parser.add_argument(
        "--pass-mode",
        dest="pass_mode",
        type=str,
        choices=["directional", "pointer_targeted"],
        default="directional",
        help="Passing mode. 'directional' uses pass direction resolution; 'pointer_targeted' supports explicit teammate targets.",
    )
    for key, default in SHOT_DEFENSE_DEFAULTS.items():
        option = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(option, action=argparse.BooleanOptionalAction, default=default,
                                help="Opt-in trained shot-defense rule; legacy models remain disabled.")
        else:
            parser.add_argument(option, type=float, default=default,
                                help="Shot-defense sampling or mechanics parameter; stored in the trained rule contract.")
    return parser


def get_args(argv=None):
    return get_parser().parse_args(argv)
