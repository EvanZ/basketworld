# Situation mode

Situation mode is a session-wide tool in the dev UI for investigating the loaded
JAX checkpoint with its current players. It does not change training or run a
Skill Ratings study.

1. During a live possession, click **Situation** above the court (or first click
   **⏸ Pause** on the self-play control). Playback pauses
   after any in-flight step finishes, and the court switches to 3D.
2. Click an avatar (or choose **Selected player**), then click an empty hex.
   Selection and placement work with either Orbit or Pan selected. Dragging
   still operates the camera. A yellow arrow above the head and a yellow floor
   ring identify the selected player. A red hex is an invalid destination.
3. Set the offense, ball handler, shot clock, game clock, and clearance flags.
   Only controls supported by the loaded checkpoint are available. Game-clock
   values are seconds; a single-possession checkpoint has fixed team roles.
4. Policies, legal actions, shot chances, values, observations and available
   attention update automatically after each edit (with a short debounce).
   The selected player's policy appears on the court; **Show Policies** adds
   everyone else. Use other tabs to inspect the same draft. **Environment** still
   shows the same players' sampled skills. While a newer edit is being evaluated,
   the UI shows “Updating policies and diagnostics” and hides outdated values.
   In 3D, every player also has a **REB%** label, independent of policy visibility.
   The court summary shows the attacking team's **ORB%** and defending team's
   **DRB%**. These are probabilities **given a miss**, with players fixed at their
   current draft positions, averaged over every rebound landing cell using the
   loaded environment's target table, rebound skills, and contest rules. They
   update with the same automatic preview; no refresh or Apply is needed.
   They do not include movement before a shot, turnover risk, or later rebounds.
5. Click **Apply** when ready to **Step** or **Play**. Apply saves the reset point;
   it is not required to inspect policy responses to edits.

**Cancel** restores the pre-edit paused state. **Reset situation** restores the
applied basketball state and statistics baseline with fresh game/policy RNG,
without resampling skills or appearance. Repeated attempts have separate replay
and play-by-play histories. **Edit** revises the setup; **Exit** keeps the current
live state and returns to ordinary play. Replay and video export use the existing
recorded-state renderer.

Changing the checkpoint, rosters, sampled skills, environment rules, or starting
a new game clears an incompatible situation. Visiting another tab does not.
The mode is held in the current session, not saved across a browser/server restart.

## Stepping through live recordings

The controls beside Play/Pause include **Step backward** (left arrow key) and
**Step forward** (right arrow key). Back pauses playback and shows the state at
the start of the preceding recorded step. Forward and Play replay the saved
outcomes while earlier in the recording; they do not reroll the game. At the live
edge, Forward runs one new policy step. Play automatically continues into live
self-play when it reaches the original pause point, without loading a new start
template or applying old action selections. Finished games and imported recordings
stop at their recorded end.

Open **Situation** on a recorded live-possession frame to analyze its exact
state, including hidden history and RNG. Comparisons and optional simulated play
use a separate branch. Canceling the initial draft, or exiting an applied
historical Situation, returns to the original recording at the same frame; the
original future remains intact. Dead-ball and terminal frames can be replayed
but must not be silently converted into live situations.

Normal and Fast Mode both record these snapshots in memory for the current game.
They contain no model-weight copies and share append-only recording logs. They
are cleared by a new game/model or backend restart. Older recordings and imported
videos/replays without snapshots remain viewable but cannot be analyzed as exact
historical states. New play must be recorded after this feature is loaded.

## State rules

- Positions must be distinct valid court cells, and the holder must be on offense.
- Initial editing accepts live possessions only. Complete an inbound/check first;
  dead-ball and terminal states are never silently converted to live play.
- Clocks must remain positive and within the current shot-clock/period limit.
  Game-clock edits recompute elapsed time in the current period, including overtime.
- Clearance is historical state: a player can be inside the arc after having
  cleared. Per-player flags are available only with team-wide clearance enabled.
- An unchanged draft preserves the exact live kernel state in previews, action
  comparisons, and Apply, including possession history. Selecting a player alone
  is not an edit; undoing all draft changes also preserves the original state.
  To analyze in-game play, stop self-play during a live possession, open Situation,
  select a player, and Compare actions without changing the setup. Apply is optional.
- Actual edits reset accumulated pressure, lane counters, assist eligibility,
  possession-local timers, restart counters and reward-potential caches. Scores,
  possession totals, and player box-score totals remain at their current baseline.
- Current intent identities/gates remain in place with fresh commitment clocks;
  edited geometry does not silently disable intent conditioning.
- Draft/application operations are atomic under the JAX episode lock. Tokens and
  recording IDs fence stale playback requests. Failed validation or diagnostics
  restore the prior state rather than leaving half-applied geometry.
- Automatic previews restore state and RNG after inference, preserving the
  recording and saved reset point. At most one preview is in flight; rapid edits
  coalesce, and a response for an older draft never replaces newer diagnostics.

## Verification

Backend: `.env/bin/python -m pytest -q app/backend/tests/test_situations.py`.

For isolated end-to-end verification (no MLflow or live game required):

1. Start `.env/bin/python -m uvicorn app.backend.tests.situation_server:app --port 8093`.
2. In `app/frontend`, run `npm run dev -- --config tests/situation-vite.config.js --host 127.0.0.1 --port 5182 --strictPort`.
3. Run `node app/frontend/tests/situations-browser.mjs` with Playwright installed
   (or set `PLAYWRIGHT_MODULE` to its module path; `CHROME_PATH` is also supported).
   Run `node app/frontend/tests/situation-live-preview-browser.mjs` for automatic
   diagnostics, rapid edits, stale responses, validation recovery and cancellation.

The browser check exercises the actual App and JAX endpoints, placement, camera
gestures, tab persistence, Apply/Step/Reset/Cancel/Exit, and a 3D export frame.
It writes screenshots to `/tmp/bw-situation-editor.png` and
`/tmp/bw-situation-export.png`. Stop both test services afterward.

Saved situations, exact-RNG replay controls, forced first actions, and aggregate
multi-attempt comparisons remain follow-ups to #91.

## Compare actions (#92)

Below the court, **Situation action comparisons** evaluates every legal first
choice for the selected player. Open Situation mode, select a player, optionally
edit the board, then click **Compare actions**. Apply is not required. The default
is 512 rollouts per action; eight legal actions therefore request 4,096 rollouts.
The seed and per-action budget are configurable.

Choose **One-step critic** to compare actions without playing out a possession.
It defaults to 32 matched samples per legal action. **Raw %** is the selected
player’s policy probability when decoded first, as on the court. **Critic
estimate** averages the selected team’s scaled training reward for the step
plus the checkpoint discount times its value of the resulting board. A change
of possession switches the value head for that same team. A true episode end
contributes only the immediate reward. The interval measures sampling variation
across simulated steps. The **Possession rollout** report also shows a sortable
**First-step critic** column beside **Point differential**. Both means use the
same completed, matched rollout seeds. The critic evaluates the actual first
transition of each rollout and can value later possessions. Point differential
stops at the end of the current possession. Compare their rankings to see
where the critic and possession outcomes agree.

Only the selected player's first action is forced. Other players follow their
loaded policies, and all later actions are policy-controlled through the current
possession, including offensive rebounds. This is equal-budget Monte Carlo
evaluation, not MCTS. The two teams use their current UI sampled/deterministic
settings. Autoregressive decoding inserts the forced action during decoding, so
later teammates condition on it. Learned intent-selector checkpoints currently
fail preflight explicitly; they are never simulated with selector state omitted.

The sortable table ranks mean points scored minus conceded from the selected
player's stable-team perspective, including violation points. Advantage compares
against the highest-probability legal policy action. For autoregressive policies,
probabilities and the reference come from one reproducible unforced decoding
context; that seed is saved, and probabilities can differ from a separately
sampled live preview. They are conditional probabilities, not marginal averages
over every possible earlier teammate action.

Expand an action row to see player and team box-score means: points, shooting
makes/attempts and percentages, ORB/DRB/REB, assists, steals, blocks, turnovers,
and perimeter/rim contests. These are additional events from the captured state
through the possession-ending transition, not full-game totals. Team points also
include unattributed violation points. Counts are fractional means; a mean of
0.4 rebounds does not necessarily mean a 40% chance of a rebound.

Candidate actions share starting seeds at each rollout index. Reported 95%
intervals use the normal approximation, `mean ± 1.95996 * sample_sd / sqrt(n)`;
advantage intervals use within-seed differences. These are individual comparison
intervals, not a multiple-comparison guarantee that the top-ranked action is
optimal. With fewer than two completed samples the interval is unavailable.
A 256-step safety limit or kernel truncation is not treated as a completed
possession. Estimates use the common set of seed indices completed for every
action; counts and truncations are shown. This keeps budgets paired but results
with truncations should not be interpreted as unbiased full-possession estimates.

Analysis uses one background worker on CPU, in small batches. Initial compilation
can be slower than later batches. Progress advances after each batch. Cancel is
checked between simulator steps/batches; an in-flight JAX call cannot be interrupted.
Canceled jobs are marked canceled and do not publish partial rankings. Editing
or playing changes the current situation and marks the captured analysis stale;
it never automatically reruns the job. Tab navigation is safe.

Completed analyses save automatically under `var/situation_analyses/<id>/`
(override with `BASKETWORLD_SITUATION_ANALYSES_DIR`). Each immutable analysis has
`manifest.json`, the exact kernel arrays in `state.npz`, and `result.json` with
per-rollout outcomes, aggregate statistics, seeds and checkpoint/configuration
identity. Files are local and ignored by Git; there is no MLflow logging. Use
**Saved analyses** in the game view to reopen results after a page refresh or
server restart. The panel is hidden during model selection. Viewing saved results neither reloads a model
nor applies that situation to the game. Reproducing simulations requires the
original compatible checkpoint files; weights are not duplicated in each result.
A server restart marks unfinished jobs interrupted; it does not silently resume
or publish them as complete.

Verification without browser automation:

```bash
.env/bin/python -m pytest -q tests/test_jax_forced_policy_action.py app/backend/tests/test_situation_analysis.py
node --test app/frontend/tests/situation-analysis.test.mjs
cd app/frontend && npm run build
```
