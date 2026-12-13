# BasketWorld training application

The training application is a standalone local control plane. It is separate from the gameplay/self-play application and uses its own FastAPI backend, Vue/Vite frontend, ports, and DuckDB database.

## Install

```bash
.env/bin/pip install -r app/training_backend/requirements.txt
npm --prefix app/training_frontend install
```

## Run

Development, with separate Vite and FastAPI processes:

```bash
scripts/start_training_app.sh
```

To restart this alongside MLflow and the gameplay development application, use:

```bash
scripts/restart_dev_services.sh
```

That script owns the trainer API and Vite process groups, but it deliberately
does not stop detached training workers.

- Frontend: <http://localhost:5174>
- API documentation: <http://localhost:8090/docs>
- DuckDB database: `var/training_app/training.duckdb`
- Per-run logs, control files, status, and local checkpoints: `var/training_app/runs/<run-id>/`

Production-style local serving, with FastAPI serving the built frontend:

```bash
scripts/start_training_app_prod.sh
```

The combined production-style application is available at <http://localhost:8090>.

Closing the browser or stopping the frontend does not stop a training worker. The backend launches each worker in a new process session and records its PID plus Linux process-start token to guard against PID reuse.

The **Experiments** list shows **Training time** and **Est. remaining** for each
run, refreshed automatically. Training time totals active worker sessions across
resumes, including evaluation and checkpoint work, and excludes paused time.
Remaining time uses average active time per completed update and the remaining
update count. It shows **Calculating** until progress is available; later
evaluations or changes in throughput can change the estimate. The same timing
is available in Run detail.
Use the **Status** filter to show runs in a particular state (running, paused,
failed, and so on), or **All statuses** to show every listed run. The selection
stays in place during automatic refresh and while opening and returning from
Run detail.
Each row also displays the full MLflow run ID and the full Git commit from the
latest worker launch, alongside its clean/dirty tracked worktree state. These
identifiers can be selected and copied; missing historical values show
**Unavailable**.
The Elo badge shows the latest evaluated checkpoint's deterministic historical
Elo and update number, refreshed when evaluation results change. It uses the
same rating as Run detail, relative to checkpoints within that run. **Elo pending**
means no completed matchups are available yet; **Elo unavailable** indicates an
evaluation read/calculation error. Hover over the badge for details and any
evaluation warnings.

Historical evaluation JSON now contains compact matchup summaries: all outcomes,
counts, histograms, clock aggregates (including truncations), rules, seeds, and
checkpoint provenance are retained. Per-step `clock_events` and per-episode
`episode_diagnostics` are stored once in each update's `.full.json.gz` companion,
referenced by `full_results_artifact`. Both files are uploaded for new evaluations.
The cumulative index and in-memory history no longer duplicate these raw rows.
Elo and the trainer UI read only the small summaries; their calculations are unchanged.
Running workers need a pause/resume to adopt this storage format.

To compact existing **local** trainer artifacts, first preview:

```bash
.env/bin/python scripts/compact_historical_evaluations.py var/training_app/runs
```

Add `--apply` to convert, or `--indices-only` to limit conversion to cumulative
indices. Conversion retains each exact original in a hash-named `.gz` sibling,
verifies its SHA-256 after decompression, and atomically replaces only the summary.
It refuses to replace a source changed by a live writer during conversion.
Already compact summaries are skipped. Existing remote MLflow artifacts are not changed.

For a nonzero check-clearance radius, checks use one deterministic safe anchor
by default. **Randomize check location** is an opt-in that samples each check
uniformly from safe outside-arc pickup tiles; either setting retains the same
clearance mechanics and policy observation schema.

For a positive check-clearance radius, the clearance rule is active from the
first update and evaluation uses that same rule. Setup gives the defense the
configured full setup period to clear the protected disk; the offense may set
up freely but cannot pick up until the countdown ends.

## v0 lifecycle

- **Checkpoint** writes a request file that the JAX trainer consumes after its current PPO update.
- **Pause** finishes the current update, writes a complete checkpoint, acknowledges the request, and exits normally.
- **Resume** launches the same absolute-update target from the local `latest` checkpoint without resetting environment or intent-discriminator state, and reopens the original MLflow run so metrics and artifacts continue in one history. Before launch, the app validates checkpoint schema, policy/action/observation metadata, and resolved training settings.
- While **paused**, use **Add Elo checkpoints** to append future absolute updates (for example `15000, 20000, 25000`), then **Resume**. The same option is available for stopped-run recovery. Additions must be after the current and saved-checkpoint updates, at or below the existing training target, and absent from the saved schedule. The UI previews the merged schedule; leaving the field blank preserves it. Existing milestones, evaluations, checkpoints, and the MLflow run ID are retained. Additions are saved only after restore preflight succeeds and are recorded in the run events. Running workers do not reload schedule edits; pause before adding evaluations.
- **Continue** extends a completed run from its latest checkpoint in the same MLflow run. The update target changes, but checkpoint-compatible training settings do not.
- **Stop** sends SIGTERM to the verified worker process group. It is distinct from pause and does not promise a fresh checkpoint. A stopped run can be deliberately recovered from its last validated checkpoint.

Every durable JAX checkpoint records its Git commit, tracked-worktree cleanliness, and (when dirty) a SHA-256 fingerprint of the tracked diff. The trainer app compares that record with the current checkout before Resume, Recover, or Continue. An exact match proceeds normally; a mismatch or unavailable Git metadata requires explicit confirmation. Non-JAX checkpoints are rejected. This provenance is diagnostic only—it does not guarantee dependency or runtime compatibility.

For check-based made-basket restarts, the trainer configuration exposes **Pre-check setup steps**, **Check pickup seconds**, and **Check-clearance rings**. New configurations use five seconds for setup and five seconds for pickup. A nonzero clearance uses a deterministic eligible pickup anchor outside the clearance arc by default; **Randomize check location** is an opt-in that instead samples an eligible tile. In either mode, the protected disk, plus one inbounds ring, must fit on the court. During setup, the offense may position freely but cannot pick up; defenders outside the disk cannot enter it, and defenders inside must use unoccupied outward moves whenever available. The defense receives the entire setup period to clear, and only a defender remaining inside at the final setup boundary is penalized. During pickup, defenders cannot enter the disk until the offense collects the ball. A defensive violation awards the offense one point and restarts the same possession with a defensive technical. Nonzero-clearance policies use the check-clearance observation schema and should train from scratch.

The combined `check_pickup_rate` remains available for continuity. Training, policy-versus-opponent evaluation, and deploy summaries also report learner and opponent pickup opportunities, completed pickups, and pickup rates separately; ownership follows the team receiving the checked possession, independent of Team A/Team B assignment. In same-policy deploy evaluation, both labeled sides still use the same policy parameters.

Run detail shows the full Git commit and worktree state captured for the most
recent worker launch. For a resumed or continued run, these fields describe the
latest launch. Runs created before launch provenance was recorded show the
values as unavailable.

DuckDB stores control-plane state only. MLflow remains the source of truth for training metrics, parameters, and uploaded artifacts.

Every launch explicitly records an MLflow tracking URI and experiment name.
The form defaults to `http://localhost:5000` and
`halfcourt_multi_possessions`; both values can be changed before launch and
are persisted with the run configuration and resolved worker environment.

## Configuration and cloning

The launch form reads its full configuration schema from the JAX trainer's
argparse definitions and applies an application-owned halfcourt preset. The
**All training configs** section shows the application-preset value, parser
default, value type, choices, help annotation, and whether each setting is
editable, internal, or frozen. Any setting can be pinned to the top of the form.
Pinned choices persist in the browser. Frozen and internal settings are hidden
from the full browser by default and can be displayed with independent filters;
an explicitly pinned setting remains visible regardless of those filters.
The application launches the Python trainer directly; it does not execute the
command-line training shell script.

The shot-contest controls are pinned in the launch form by default:
`shot_contest_skill_mean`, `shot_contest_skill_std`, and
`shot_contest_skill_effect_weight`. They map directly to the trainer's
`--shot-contest-skill-mean`, `--shot-contest-skill-std`, and
`--shot-contest-skill-effect-weight` arguments and are included explicitly in
the resolved command for new runs.

`entropy_decay_updates` optionally decouples the entropy schedule from the
overall run length. When it is null, entropy reaches `ent_coef_end` on the last
configured update, preserving the original behavior. When it is set, entropy
reaches the end coefficient at that update and remains there for the rest of
the run.

Use `jax/train/policy_entropy` to monitor mean action-policy entropy in nats.
It averages legal-action-masked entropy across the controlled players and
eligible training transitions, weighting minibatches by their eligible sample
counts. Forced actions contribute zero; this is not normalized by the number
of legal actions. With no eligible samples the reported value is zero.
It is measured after optimizer steps (the last PPO epoch), so minibatched
training aggregates measurements from the successive updated policies.

The existing `jax/train/entropy_bonus` retains its historical loss normalization;
it is not the ordinary sample mean when using minibatches or completed-episode
weighting. Neither that metric nor the training objective has changed.
`entropy_coef` remains the weight applied to the legacy entropy loss term.
The new metric is available in both logging profiles and the Run detail metric
picker after it is first logged. Pause and then Resume launches a new worker
that picks up this code and continues the same MLflow run; confirm the source
provenance change if prompted. Historical points are not rewritten or backfilled.

The default `mlflow_metric_profile=core` logs a compact set of aggregate PPO,
episode, spatial, intent, selector, opponent-pool, and deploy-evaluation metrics.
It intentionally omits per-intent, per-action, raw-count, and duplicate metric
families so MLflow does not create hundreds of charts or exhaust browser local
storage. Set the profile to `full` when a diagnostic run needs every scalar;
the profile never changes training logic or the JSON/checkpoint artifacts.

The core profile includes deploy game-clock diagnostics under
`jax/eval_deploy/clock_*`, including
`clock_team_a_pace_completed_offensive_possessions_per_game_minute` and its
`team_b` counterpart. Pace is each stable team's completed offensive possessions
divided by elapsed game-clock minutes, including overtime, using completed games
only. Truncated-game time and possession counts are logged separately. Select
these metrics in the Run detail metric picker after a deploy evaluation logs
them. With no completed games or no elapsed clock time, pace is zero; check
`completed_episode_count` and the truncation counters before interpreting it.

The application schema excludes retired arguments that the JAX
trainer does not consume. For example, use `rollout_horizon` rather than
`n_steps`, `policy_update_epochs` rather than `n_epochs`, `kernel_batch_size`
rather than `num_envs`, and the JAX evaluation cadence fields rather than
`eval_freq`. This prevents a launch from accepting a setting that has no effect.

Use **Copy as new run** on an application run to duplicate its launch config.
When the copied run's update target changes, the form drops historical
evaluation milestones beyond the new target. If the source schedule evaluated
at its final update, that final milestone moves to the new target.
To copy an MLflow run, paste its run ID in **Copy an MLflow run**. Runs created
after this feature include `metadata/resolved_training_config.json` and can be
reconstructed exactly. Older runs are reconstructed from their logged MLflow
parameters; the UI reports how many fields were recovered so a partial legacy
import is never presented as exact.

### Optional team arc clearance

**Require all offense to clear the arc** is a visible trainer boolean, disabled by
default (`--require-all-offense-clear` / `--no-require-all-offense-clear` in the
JAX CLI). It applies in both possession and game-clock episodes. Each offensive
player must visit the existing arc-clearance region once per possession; players
already there count immediately. Flags accumulate during setup, pickup, and live
play. Players may cut back inside after clearing, and may handle, pass, catch,
and rebound before clearing. Offensive rebounds and same-possession restarts
preserve clearance; a new possession initializes fresh flags.

SHOOT remains selectable. If either team clearance or the existing ball-clearance
requirement is unmet, attempting to shoot causes a violation, turnover, and
**one point for the opponent**, with no shot resolved. Shooting resolves before
movement, so the final teammate's crossing only permits a valid shot at the next
decision. Setup deadlines and clocks do not wait for clearance.

The setting is saved with runs, copies, and checkpoints. Enabled runs use
observation schema 6 and must train from scratch; resuming preserves partially
completed player clearance. Existing runs default to the option off and retain
their original behavior. The Observations tab shows `offense_cleared` per player
(defenders are zero) and `clearance_ready_to_shoot` for the team. The board shows
**Team Clearance Required** while the live offense has uncleared players.

This rule differs from ball-handler clearance and from `check_clearance`, which
protects the check-ball area from defenders. It may slow possessions and increase
the coordination needed to get a shot. Use the existing pace metrics to assess
that effect; no new time-to-clearance metric is added.

## Leagues, rosters, and players (#86)

Open **Leagues → Create league**. Choose a name, 3v3/4v4/5v5 format, team
count (64 by default, configurable from 2–512), generation seed, and skill rules.
Expand **Player generation settings** to change each supported distribution.
Shooting distributions use the trainer recipe: layup mean 0.60/std 0.05,
three-point mean 0.37/std 0.05, and dunk mean 0.60/std 0.30. Other normally
sampled skills default to standard deviation 1. Means follow the trainer
recipe where available, with shared skill-registry defaults otherwise. Changing
skill rules preserves entered generation settings. Rim protection uses the existing scaled-beta
logit sampler; other skills use the existing fixed-pool normal sampler, clipped
to a skill's supported bounds. Rebounding uses that pool sampler's Gaussian
mode; specialist roster construction is not part of this slice.

Generating a league creates its players once and randomly assigns complete
rosters. Curated place/nickname combinations generate unique team names. A
separate seeded cosmetic RNG samples unique first/last-name combinations and
jerseys from 0–99 without changing skill draws. The supported maximum 2,560-player
league fits within the name vocabulary; generation has no duplicate full names.
Manual duplicate player names are allowed. Identity always comes from the ID.

Select a league, then a roster, then a player. Edit names, jersey numbers, roster
assignments, and all supported skill values. Changes automatically save after a
short typing pause; wait for **All changes saved**. The browser warns before
leaving with pending edits. Invalid edits show an error and remain unsaved until
corrected. Another tab's newer draft produces a conflict instead of overwriting
it; reload the league before retrying. Rule and generation settings are fixed
when a league is created; individual skill edits are recorded as overrides to
original generated values. An independently disabled new skill is shown as
inactive, and legacy leagues have only the original nine skills.

Drafts may have incomplete/overfull rosters or unassigned players. **Publish
version** requires exactly the configured players per roster, every player
assigned once, unique team names, and unique integer jerseys within each team.
Publication saves an immutable numbered snapshot. **Published versions** lets
you inspect old versions read-only and return to the current editable draft.
Neither draft edits nor a later publication changes an earlier version.

Archive leagues or individual published versions to hide them from normal
browsing and new-run selection. **Show archived leagues and versions** reveals
restore controls. **Delete league…** requires typing the exact league name and
removes unused leagues and their published versions permanently. Leagues with
active or paused run references cannot be deleted. Stopped, completed, and failed
runs permit deletion if their pinned league snapshots are valid; their snapshots
and checkpoints are preserved. Orphaned run snapshots block deletion.
Duplication is deferred.
Stable IDs and membership-scoped jersey numbers leave room for future trades
and drafts without rewriting history.

### Training availability and lifecycle

In **New run**, choose **Roster source → League + fresh teams**, select a
published version, and set **League team probability (%)** (75% by default).
**Random teams** retains existing training behavior. League mode independently
chooses a source for each side at every game reset. Uniformly sampled league
teams may face themselves. Saved roster membership order maps to player slots;
player skills and identity stay with their stable side across possessions.

Fresh teams use the league version's saved generation distributions, including
its means/stds and rim-protection beta settings. Manual skill overrides affect
only saved players. Trainer skill-distribution fields do not control fresh draws
in league mode. At 0% both teams are fresh; at 100% both are persistent.

Copying a run retains its other configuration, including gameplay effect weights.
After selecting a league, that published version supplies saved player skills and
fresh-player distributions; copied sampling values are inactive and marked
**league-controlled**. Expand **Fresh-team skill distributions** to inspect the
values that will be used. Team size and gameplay skill rules must still be compatible.

Saved configuration uses `roster_source` (`random` or `league`),
`league_team_probability` (0–1), and `league_reference`. The CLI equivalents are
`--roster-source`, `--league-team-probability`, and `--league-snapshot-path` for
the published JSON file. The trainer pins that file automatically. Source,
probability, and league version cannot change on resume or extension. Use a new
run to change them. Old checkpoints without roster state remain random-only.
For CLI continuation, use `--continue-preserve-env-state`; league resumes reject
`--resume-reset-env-state` because it would discard roster assignments and RNG.

Deploy, historical/Elo, and enabled offense/defense evaluations use fresh teams
from the same league distributions. Historical comparisons use matched seeded
rosters across checkpoints and side assignments. These are not official league
standings; no training-game box scores or W–L records are stored.

Four chartable metrics use the interval since the previous log:

- `jax/train/roster_persistent_persistent_pct`: newly assigned games with two
  league teams divided by all newly assigned games, times 100.
- `jax/train/roster_mixed_pct`: the same denominator, with exactly one league team.
- `jax/train/roster_fresh_fresh_pct`: the same denominator, with two fresh teams.
- `jax/train/roster_pool_coverage_pct`: distinct persistent teams selected on
  either side divided by the league's team count, times 100.

The first three are unavailable if no games were assigned; coverage is zero
when no persistent team was selected. These describe assignments, not completed
games, possessions, or cumulative run totals. The first three have expected
values 56.25%, 37.5%, and 6.25% at the default probability. No per-team/per-player
MLflow series are added.

The integration contract stores `league_reference = {league_id, version,
sha256}` in run configuration and the exact selected snapshot at
`runs/<run-id>/league.json` before launch. Each training checkpoint also includes
`league.json`; saved kernel state includes per-lane roster IDs, separate roster
RNG keys, and pending interval counters/coverage. Roster IDs index the snapshot
roster list; fresh sides use -1. Player IDs follow each roster's ordered members. Run copies
retain the source's exact reference, not the library's latest version; users may
explicitly select another compatible version before launching. Resume and
extension load only the pinned run artifact and fail on missing, corrupt or
incompatible data. They never regenerate skills. Archiving does not prevent
existing runs from loading their snapshots. Ordinary training never populates
competition records; season/tournament evaluation follows in #85 slices 3/5.

### Storage and reusable artifact contract

Drafts, revision numbers, archive flags, and version metadata live in the existing
trainer DuckDB database (`BW_TRAINING_DB_PATH`). Published snapshots live at
`<BW_TRAINING_DATA_DIR>/leagues/<league-id>/v<version>.json`; the defaults are under
`var/training_app/`. Back up both the database and configured data directory.
Backend restarts and page refreshes preserve these records. Database schema 3
adds the league tables without modifying existing runs.

Artifact schema 1 includes:

- Stable `league_id`, roster IDs, and league-owned player IDs.
- `team_size`, `team_count`, explicit roster `members` with `player_id` and
  `jersey_number`, and exact player skill dictionaries.
- `generated_skills`, `skill_overrides`, source pool/player provenance, seed,
  resolved sampling settings, and cosmetic name-set version.
- The registry's `skill_schema_version`, `skill_schema_hash`, skill descriptors,
  and complete versioned shot-defense rule contract.
- Publication version, draft revision, timestamp, and SHA-256 of canonical JSON
  excluding its own `sha256` field.

`basketworld_jax.leagues.load_league_snapshot(path, reference=..., environment=...)`
is the shared loader for future training, evaluation and play-UI consumers. It
validates complete membership, skill domains/schema, checksum/reference, team
size (`environment['players']`), and the saved shot-defense contract. Other
simulation settings, such as court dimensions or clock duration, belong to the
consumer's environment and are not fixed by this player library. Consumers must
use stable IDs and these exact skills, never regenerate from the seed. Player
IDs are league-owned; a future cross-league copy must use a new ID and retain
source provenance.

Trainer endpoints are under `/api/v1/leagues`: GET collection/options/detail,
POST collection (generate), PUT `/{id}/draft` (revision-checked update), POST
`/{id}/versions` (publish at a given revision), GET `/{id}/versions/{version}`,
DELETE `/{id}` (revision and name confirmation), and POST `/{id}/archive` or `/{id}/versions/{version}/archive` with an `archived`
boolean. No endpoint edits or overwrites a published artifact.

For browser workflow verification, start a separate trainer API with temporary
`BW_TRAINING_DATA_DIR` and `BW_TRAINING_DB_PATH`, then run
`node app/training_frontend/tests/league-workflow.browser.mjs` with
`LEAGUE_TEST_API_URL` set to that isolated API origin and `TRAINER_UI_URL` set to
the trainer frontend. Supply `PLAYWRIGHT_MODULE` if Playwright is not installed
in the normal Node resolution path and `CHROME_BIN` if needed. This test creates
leagues only in the explicitly supplied test API; never point it at a user
library. Backend coverage lives in `app/training_backend/tests/test_leagues.py`.

### Evolving training opponents

In **New run**, enable **Train opponents too** to train both sides of the same games.
The main policy learns in every game; the selected pool opponent learns from its own
team's experience. New runs start from scratch, including when using **Copy config**.
The initial pool contains one copy of the main policy. Later members copy the main
policy and its optimizer at `opponent_snapshot_every_updates`, up to
`opponent_pool_size` opponents (the main policy is additional).

Use a positive snapshot interval, pool size of at least two, multi-possession games,
and sampled, game-pinned opponents. The initial implementation requires intent
learning and the intent selector to be disabled. Incompatible copied settings are
reported during launch preview rather than silently changed.

The learner is called **main**. Pool members are displayed as **ckpt0**, **ckpt50**,
**ckpt100**, and so on, using the main update at which they branched. These names
stay fixed while their weights continue learning.

Each opponent keeps its own learned weights and optimizer. PPO settings are shared,
and schedules follow the main run's update clock. Games keep their assigned branch
and rosters; policy weights can update between rollouts. Run detail shows each
branch's source update, completed games, actual win percentage, training steps,
learning updates, and most recent training update.

Pause/resume restores the complete evolving pool. A retired branch keeps its summary,
but its final weights are not permanently archived. **Elo continues to evaluate
against fixed historical main-policy checkpoints**, never the changing training pool.

### Restart from scratch

On a paused, stopped, failed, or completed run, **Restart from scratch** launches
and opens a new linked run using the current code. It keeps the saved training
settings, seed, evaluation schedule, and exact pinned league snapshot. Training
starts at U0 with fresh policy/optimizer/opponent state and a new MLflow run.
The previous run's results, logs, checkpoints, and Elo history remain available;
the new run has a **Restarted from** link back to it.

Restart becomes available once the previous worker has exited and the worker slot
is free. It launches directly without going through the Copy config form. Use
**Copy as new run** when you want to edit settings before launch; use **Resume** or
**Recover checkpoint** when you want to continue learning from saved weights.

## Fast Mode checkpoint preparation

Checkpoint saves automatically prepare CPU executables for game reset,
observation construction and single-court Fast Mode steps before publishing the
checkpoint. The first checkpoint for an environment/observation configuration
pays the compilation cost. Later saves reuse the preparation.
A cache failure is reported in the training log and checkpoint saving continues.

The executables are stored locally in `var/jax_compilation_cache/`. Training and
the UI share this directory. Set `BASKETWORLD_JAX_CACHE_DIR` to choose another
local directory, or use JAX's existing `JAX_COMPILATION_CACHE_DIR` setting, which
takes precedence. The cache is separate from checkpoint and MLflow artifacts.

The UI loads the prepared reset and observation functions when initializing a
game, and prepares the Fast Mode step function in the background. Initial policy
diagnostics reuse the same observation function. Reset still samples from the
requested seed, and observations are recomputed from the current board; the
cache stores executable code, not player skills, positions or model outputs.
Compatibility checks include simulator source, static rules and rebound tables,
input shapes and dtypes, observation features, JAX versions, CPU features and
compilation settings.
Changes that invalidate an executable trigger preparation of a new one.
Random player skills and positions do not require new executables when their
shapes and dtypes are unchanged. A corrupt cache is rebuilt automatically.

To prepare an existing checkpoint on the UI machine, run from the repository root:

```bash
.env/bin/python -m basketworld_jax.fast_mode /path/to/checkpoint
```

The command reads the checkpoint metadata and prepares all three functions using a
temporary state. It leaves checkpoint contents intact. Checkpoints trained on a
different machine may need preparation on the UI machine because compiled
executables depend on the local hardware and software.
