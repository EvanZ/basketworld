# Roster PFSP (#89)

Roster matchmaking is an opt-in training setting for published leagues. In the
trainer's new-run form select **League + fresh teams**, a published league version,
and **Roster matchmaking → PFSP**. Existing runs remain Uniform. The initial
experiment is a newly created 48-team league with **League team probability = 90%**;
existing leagues are never resized and existing run settings are not rewritten.

Each side independently draws league versus fresh at the configured probability.
At 90%, expected game proportions are 81% league/league, 18% mixed, and 1%
fresh/fresh. Fresh player distributions still come from the selected league.
Learner league rosters are uniform. When both sides are persistent, the opponent
roster uses PFSP. Mixed matchups retain uniform selection of the persistent side.
Mirrored rosters are allowed and retain separate game state.

The existing checkpoint PFSP selects the opponent policy independently. Roster
PFSP pools outcomes across policy versions for each ordered learner/opponent
roster pair, separately for sampled and deterministic opponent actions. There
are no checkpoint bands or snapshot windows. Outcomes against a roster under
different policies contribute to the same recent estimate. This targets the
overall training opponent mixture rather than a particular checkpoint matchup.

For decay-weighted score sum S and game count N, p = (S+1)/(N+2). A valid completed
game contributes 1 for a win, 0.5 for a tie, or 0 for a loss. The two prior
pseudo-games are neutral; unseen pairs start at 50%. Truncated games are excluded.
Evidence loses half its weight every 500 learner updates and is proportionally
capped at 256 effective games per pair and opponent mode. Decay applies to actual
evidence, not the prior. Competitive weights `[p(1-p)]**roster_pfsp_exponent`
are normalized, then mixed
with 10% uniform exploration. Zero-total weights fall back to uniform.

## Controls

- `roster_matchmaking`: `uniform` (compatibility default) or `pfsp`.
- `roster_pfsp_exponent`: positive finite competitive weighting exponent, default 1.0.
- `roster_pfsp_epsilon`: uniform exploration fraction, default 0.10.
- `roster_pfsp_half_life_updates`: positive finite update half-life, default 500.
- `roster_pfsp_max_effective_games`: positive finite evidence cap, default 256.

The last four appear under **Advanced roster matchmaking**. CLI names replace
underscores with hyphens. League probability and league creation's team count
remain separate controls. PFSP requires a compatible saved league. At 0% league
probability it has no eligible matchups. Legacy grouped opponent sampling changes
policy/mode during games and is incompatible: disable `grouped_opponent_sampling`
and use game-pinned opponents. This does not change the existing checkpoint PFSP
weights, action selection, evaluation modes, rewards, or PPO cadence.

Settings are fixed for a run. Resume, failed-run recovery, and extension restore
exact roster assignments, RNG, estimator state, and diagnostics. Copy as new run
preserves editable configuration but starts with neutral matchup evidence.
Old uniform checkpoints retain uniform behavior; enabling PFSP requires a new
run. No completed season or player skill regression seeds these estimates.

## Inspecting the runtime

**Run detail → Roster matchmaking → Training team rankings** ranks each roster
as the learner by its mean current PFSP win-score estimate across all opposing
league rosters, equally weighted (including mirror matchups). It uses the selected
opponent action mode. This prevents frequently sampled matchups from dominating
the aggregate, but does not remove differences in historical policy strength.
It is a training-performance diagnostic, not a season or an isolated team-strength
rating. Ranking does not affect training or matchmaking.

The sortable table includes cumulative learner-side wins, losses, ties, games,
opponent coverage, and summed decay-weighted evidence. These records include only
league-versus-league games for that mode. Unseen matchups contribute the neutral
50% estimate; a roster with no completed games remains unranked. Ranking uses
recent decayed estimates, so it can disagree with cumulative W–L–T. No additional
training metrics, stored game records, or evaluations are required.

Open **Run detail → Roster matchmaking**. Select a learner roster and opponent
action mode. Columns show estimated win score, raw cumulative completed games,
decay-weighted evidence (excluding the prior), current selection probability,
and expected/actual assignments over the last 100 updates. Columns are sortable.
The learner exposure list includes persistent learners against either source.

Expected selections sum the probabilities used at the actual selection times.
They are not the current probability multiplied by past games. Sampling noise
will cause differences between expected and actual counts. Prior-only rows are
marked explicitly; weighted evidence is not a formal independent sample size.

The latest 100 completed games across the run show actual roster identities,
opponent policy, action mode, selection probability, assignment/completion
updates, and result. This rolling sample is separate from official season
records. The report refreshes every 10 training updates and displays its update
and timestamp; the browser polls for that report. Checkpoint boundaries also
flush the report. In-flight games preserve their selected probabilities.

Diagnostics live in `roster_matchmaking.json` beside the run's training log.
Checkpoint metadata persists compact matchup aggregates, bounded selection
history, and the recent sample under `opponent_pool_state.roster_pfsp_state`.
No new MLflow metrics or per-team time series are introduced. The 100-update
selection window and 100-game sample never truncate estimator history.

Approximately 43 weighted games per pair was the planning estimate for the
48-team, 90%-league experiment at the observed throughput with one action mode.
It is a steady-state average, not a cumulative total at 30,000 updates. Actual
throughput, game lengths, action-mode mixture, and PFSP exposure affect counts.
Use the inspector to check evidence rather than assuming the estimate holds.


## Sharper competition experiment (approved 2026-11-30)

For a new run copied from the baseline, set `roster_pfsp_exponent=4.0` under
Advanced roster matchmaking and `opponent_pfsp_exponent=4.0` in the pinned
Opponent sampling controls. Both exponents are also pinned and searchable by
name in All training configs, without enabling Show internal. Keep the same published league, seed, and other
settings; compare through U7000. Both samplers must be set to PFSP. Copying
starts fresh weights and neutral matchup evidence; do not use Continue/Resume
for this experiment.

Both defaults remain 1.0, including when absent in legacy checkpoints. Larger
values concentrate the competitive component near estimated 50% learner win
scores. Checkpoint PFSP retains its separate hard-opponent component, alpha
blend, and epsilon exploration. Roster and checkpoint selection remain
independent, so this does not guarantee close games for every learner roster.
Changing both exponents tests the combined intervention, not their individual
effects. No extra MLflow metric series are added.
