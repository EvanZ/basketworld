# League seasons (#88)

Seasons evaluate every team in one published league using one saved JAX
checkpoint for both sides. Each pair plays twice with swapped team slots;
each real team opens one game. A 64-team league has 4,032 games and 126 games
per team. Seasons support 3v3, 4v4, and 5v5.

For the separate fixed-opponent training experiment, see
[Exploiter experiments](exploiter_experiments.md).

## Trainer workflow

1. Open **Leagues**, select a league, and use its **Seasons** section.
2. Choose **New season**, a published version, training run, numbered checkpoint,
   action mode, and seed. Sampled actions are the default. New seasons receive
   an editable generated seed; reruns reuse the original seed by default.
3. **Preview season** checks checkpoint compatibility and shows the game budget.
   **Create season** saves a ready season; **Start season** begins evaluation.
4. Pause training before starting. Training and seasons share one active CPU
   worker slot; neither automatically pauses the other.
5. **Stop season** waits for the current compilation/chunk, saves completed games,
   and discards unfinished games. **Resume season** reruns unfinished games from
   their original seeds. A failed worker's completed games remain available.
6. **Rerun as new season** prefills the original inputs and creates separate
   records. It does not extend or overwrite the earlier season.

Duration, shot clock, clearance, overtime, and tie rules come from the
checkpoint. Its autoregressive mode and offensive/defensive action orders are
also preserved. There are no season overrides for those rules.
As in native full-game evaluation, historical fixed-offense intent selectors
remain disabled for dynamic offensive/defensive roles. Their saved settings and
the runtime reason are recorded in the manifest.

Only local numbered checkpoints from the selected run are offered. Season
metadata saves the exact path, update, source run, and content hash. Checkpoints
are referenced, never copied or protected from deletion. Removing a checkpoint
leaves saved season results readable; resume then reports the missing file.

## Results

Standings show W–L–T records, with shared ranks for equal
`(wins + 0.5 × ties) / games`. Player and team tables show the app's box-score
statistics, plus **PER CON** (perimeter contests) and **RIM CON** (rim contests). These
contest columns also appear in the live dev app box score.
Click any standings or box-score column header to sort; click again to reverse.
Player sorting covers all pages. Shooting columns sort by percentage, unavailable
values stay last, and game team totals stay at the bottom. The 95% interval
column sorts by its lower bound. After the season completes, standings can also
be sorted by team strength; record rank continues to describe win percentage.

Click a player name in season statistics or an individual game box score to
expand a player card with their team, jersey number, and saved skills. Cards use
the season’s immutable league snapshot, so later draft edits do not change them.

A contest is credited only when a shot attempt actually receives the relevant
defensive suppression. Credit goes to the strongest applicable defender; ties
are selected uniformly with a separate reproducible attribution stream. A
blocked finish can credit both a block and a rim contest. Attribution never
consumes gameplay randomness. Team-only violation points and unattributed
turnovers remain team events rather than being assigned to a player.

The totals/per-game toggle divides by each team's or player's completed games.
Shooting percentages always use total makes divided by total attempts; no
attempts displays an unavailable percentage. Select a completed game to inspect
both teams' individual box scores.

## Team strength

After all games finish, an unregularized regression estimates zero-centered
team strength in net points per 100 possessions:

```
100 × (points_A / possessions_A - points_B / possessions_B)
    = strength_A - strength_B + opening_advantage × opening_sign + error
```

Each completed game has equal weight. Possessions are each team's completed
offensive possessions. The opening-possession coefficient is a nuisance
adjustment, not a displayed statistic. The balanced two-leg schedule makes its
column orthogonal to team differences; the implementation uses the equivalent
Laplacian normal equations to keep memory bounded.

The 95% intervals use 2,000 bootstrap resamples of matchup pairs, keeping both
games together. An interval requires at least three distinct original pairs
and identifiable fits in at least 90% of the resamples. Two-team leagues have
point estimates but no bootstrap intervals. Invalid possession denominators or
an unidentifiable fit leave ratings unavailable without discarding game records.

## Skill effects and player rankings

The season results also show **Three factors**, calculated from completed game
box scores without replaying games. This uses the skill-study OLS scenario
method: own and opponent eFG%, turnover%, and offensive rebound% predict the
game's point margin, and favorable one-standard-deviation changes are grouped
into factor shares. The two games in each matchup stay together in a seeded
80/20 training/validation split. Team-only turnovers are included. Free-throw
rate is unavailable because the environment does not model fouls or free
throws. Results are associations, not causal estimates. A complete season is
required; older completed seasons are calculated from their existing results.

New seasons automatically calculate a separate skill regression after all games
finish. Existing completed seasons offer **Calculate skill ratings**. This reads
saved results and skills; it does not replay games or require the checkpoint.
The **Skill effects and player ratings** section shows coefficients and 95%
intervals. Click **Skill rating** or **League rank** in the player table to sort
across all pages. Player cards show the rating, interval, rank, and per-skill
contributions in both season and individual-game views.

New seasons also calculate **Win-score skill effects**. This is a separate
ridge regression on matchup win score (win = 100%, tie = 50%, loss = 0%),
averaging the two oriented games in each matchup. Effects are percentage-point
changes in win score for a one-player, one-league-standard-deviation skill
improvement, holding teammates and the opposing roster fixed. The additive
model is not constrained to predict between 0% and 100%; effects are
associations, not causal claims. It uses the same team-held-out validation and
team bootstrap as the net-points regression and stores a separate immutable
`skill_win_score_v1.json` artifact. For an older completed season, use
**Calculate win-score effects**; it uses saved games without replaying them.

A player rating is predicted net points per 100 possessions above an average
player in this saved league. A +2 rating means the additive model predicts a
two-point improvement when replacing an average player, holding teammates fixed.
It is conditional on this checkpoint, action mode, and rules, not player APM or
a causal estimate. Neighboring ranks can be uncertain. The existing unregularized
team-strength regression is unchanged.

The skill regression averages the two canonically oriented game net ratings of
each matchup; balanced opening possessions cancel. It fits roster-average skill
differences with ridge, using player-population standard deviations for scaling.
The objective is mean squared error plus `alpha * sum(beta**2)`, with 13 candidate
alphas log-spaced from 0.0001 to 100. Ties favor stronger regularization. Up to five
seeded team folds train and validate on disjoint teams (both endpoints must be
inside their respective split). Scaling is fitted only on training players.
Nested team-held-out validation selects alpha inside each outer training fold
before measuring predictive RMSE and R² relative to predicting zero. The final
alpha is selected using team folds over the full league. Fold identities, grid
losses, and selected penalties are saved.

There must be at least `max(8, varying_skill_count + 3)` teams and full rank in
the original skill design. Constant roster-mean skills are explicitly unavailable
and omitted from predictions. Rank-deficient designs or invalid possession
counts leave skill ratings unavailable while preserving standings and team
ratings. There are only as many roster compositions as teams, even with thousands
of games.

The skill-effects table reports the contribution of a one-SD improvement to one
player. Raw coefficients are saved too. Player contribution for skill k is
`raw_beta[k] * (player_skill[k] - league_player_mean[k]) / team_size`. Contributions
sum to player ratings; roster player ratings sum to skill-predicted team strength.
Ranks use unrounded estimates; exact ties share rank. UI numbers are rounded for
display, so displayed equal values can have different ranks.

Approximate 95% intervals use 2,000 seeded team bootstrap samples. Team
multiplicities weight each original matchup by their product; both games remain
together. Each draw refits scaling and coefficients, with the selected ridge
penalty fixed. Predictions are recentered on the actual saved league. At least
90% of draws must have an identifiable design; otherwise only point estimates
are shown. Intervals are conditional on the selected penalty and additive model;
they do not incorporate penalty-selection uncertainty or give exact rank confidence.

New manifests pin `skill_estimator` settings. Older manifests use the versioned
estimator defaults without changing their original inputs. Results are cached in
`skill_ratings_v1.json`, including input hashes, checkpoint and code provenance,
normalization, diagnostics, coefficients, intervals, and player contributions.
Refresh never refits; calculating this artifact does not overwrite game records
or the original `ratings.json`. No new MLflow metrics are created.

## Storage and deletion

The existing trainer DuckDB stores `seasons`, `season_games`, and
`season_player_stats`. Local files live under
`<trainer-data>/seasons/<season_id>/`: immutable league, schedule, and manifest;
completed game files; ratings; worker status/control files; and a log.

Workers atomically publish durable game files and never write DuckDB. The
trainer validates and ingests them transactionally. Duplicate identical results
are no-ops; conflicting results fail without overwriting history. Restart
recovery ingests completed files before finding the remaining schedule.

Inactive seasons can be deleted with name confirmation. League deletion also
removes all its seasons and result files; its confirmation states this cascade.
Active seasons must finish stopping first. Deletion never follows the saved
checkpoint reference or removes the source training run.

Season evaluation adds no MLflow runs, metrics, or artifacts. It does not record
per-game training statistics. Tournament/playoff formats, schedule extensions,
and comparison/export UI remain outside this slice.

## Developer checks

The shared implementation is in `basketworld_jax/eval/season*.py` and
`basketworld_jax/box_score.py`; trainer adapters are in
`app/training_backend/season*.py`. The CLI for a prepared season is:

```sh
JAX_PLATFORMS=cpu .env/bin/python -m basketworld_jax.eval.season /path/to/season
```

Focused tests cover schedules and metadata, CPU execution, stop/resume equality,
ratings, contest credit, storage recovery, API contracts, worker exclusion,
and deletion cascades:

```sh
.env/bin/python -m pytest tests/test_jax_season_*.py app/training_backend/tests/test_season_*.py -q
```

The approved scope and acceptance criteria are in
[issue #88](https://github.com/EvanZ/basketworld/issues/88), under
[league tracker #85](https://github.com/EvanZ/basketworld/issues/85).

### Bounded CPU verification (2026-11-28)

The isolated real-checkpoint checks exercise 3v3 independent sampled actions,
4v4 autoregressive argmax (with saved random/ball-handler-last orders), and
5v5 sampled game-clock games with rim protection and contested shooting. They
include uninterrupted/stop/resume equality, identical seeded reruns, and a
padded final batch. No production training run or MLflow data is used.
The final 5v5 six-game test, including a deliberate guard-failure check,
passed in 144.58 seconds on two pinned CPU cores with 4.56 GiB peak process
RSS (cold JAX compilation included). These use tiny initialized policies and
short test games, so this is not a production-season throughput estimate.

The browser smoke check passed preview/create, refresh persistence, rerun
prefill, deletion, standings sorting, per-game statistics, and individual game
box scores with no browser errors. Both frontend production builds passed.
Backend checks cover detached-worker completion, PID/start-token recovery,
shared worker exclusion through the rating phase, transactional ingestion and
rollback, deletion cascades, and checkpoint removal. The live trainer's
read-only preview also accepted its active run's 4v4 AR checkpoint and the
64-team / 4,032-game budget; no live season was created or launched.

For the rating stage alone, a synthetic 64-team / 4,032-game dataset with 2,000
pair bootstrap fits completed in 0.817 seconds with 77.9 MiB peak process RSS
on this host (OpenBLAS/OMP threads set to one). This measures rating overhead,
not the time needed to simulate a full 64-team season.
