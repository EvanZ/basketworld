# Situation mode

Situation mode is a session-wide tool in the dev UI for investigating the loaded
JAX checkpoint with its current players. It does not change training or run a
Skill Ratings study.

1. During a live possession, click **Situation** above the court. Playback pauses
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

## State rules

- Positions must be distinct valid court cells, and the holder must be on offense.
- Initial editing accepts live possessions only. Complete an inbound/check first;
  dead-ball and terminal states are never silently converted to live play.
- Clocks must remain positive and within the current shot-clock/period limit.
  Game-clock edits recompute elapsed time in the current period, including overtime.
- Clearance is historical state: a player can be inside the arc after having
  cleared. Per-player flags are available only with team-wide clearance enabled.
- Applying resets accumulated pressure, lane counters, assist eligibility,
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
