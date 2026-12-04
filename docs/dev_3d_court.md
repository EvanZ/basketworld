# Dev UI 3D court (#90)

Choose **Court → 3D** above the court after loading a game. This changes only the
presentation; the model, roster, history, active player and game remain loaded.
Choose **2D** for shot maps and position editing. Placement and
heatmap tools temporarily show their existing 2D view. The public/playable UI
keeps its existing board.

Avatars use sculpted chest/waist profiles, rounded shoulders, tapered upper arms
and forearms, shaped thighs/calves, and separate shorts legs that bend with the
thighs. Rounded wrists and shoes soften the joint transitions. These are surface
changes around the existing skeleton: sampled height, reach, bone lengths, and
the jersey's curved name/location printing retain their existing rules. Shared
body geometry continues to use instanced rendering.

Use **Orbit** to rotate the court or **Pan** to drag the entire court within the
viewport (also works with one finger on touchscreens). Right-drag pans in either
mode. Scroll to zoom; **Overhead** / **Reset camera** recenter the court. Panning
preserves the viewing angle and zoom, carries across game steps, and is retained
in video exports. Switch back to **Orbit** to click players.
Hex outlines and last-name/jersey labels start visible. Clicking an avatar selects
that player and toggles their policy labels. Hiding 3D stops its animation loop; returning preserves its camera.
WebGL failure shows an explanation and the existing 2D board.

A clock unit above the backboard shows the game clock in amber and the shot
clock in red, on front and rear faces. It uses the scoreboard's recorded game
clock formatting, including overtime, and the state's shot clock. It never
counts down independently between simulation steps. Replay, pause and exports
therefore retain the same times as the scoreboard. Possession-based games show
`--:--` for the unused game clock. LED segments are drawn directly into a cached
texture, so display/export does not wait for a font to load.

The backboard's **EST. PPS** strip shows the current ball handler's expected
points per shot to two decimal places. It uses the state's backend-computed
`ep_by_player` value, including shot value, defensive suppression, and blocks.
It is an estimate for shooting from the current position, not an average of past
shots. Missing estimates or no ball holder show a dash. Replay and exports use
the recorded estimate.

On a made basket, the backboard target square flashes amber with a dark **2** or **3**
as the ball reaches the rim. The flash uses the recorded shot result and the
animation timeline, so misses/blocks never trigger it and pause/replay/export
keep the same timing. It remains visible at the animation endpoint for paused or
manual stepping and clears when the next action starts.

A suspended four-sided **Jumbotron** sits beyond the halfcourt edge, clear of
on-court shot paths. Its side faces show the same blue/red team nicknames,
scores, game clock, and shot clock as the scoreboard. The front and rear faces
each show both teams' surnames and PTS / REB / AST from the live box score.
Missing player statistics appear as dashes. All four faces follow recorded state
in live play, replay, and exports. Use the **Jumbotron** checkbox to hide it; it
also hides automatically near overhead viewing angles so the court stays visible.
Reset camera frames the court and visible display together.

In 3D, **FG%** is always painted in front of the ball handler's feet when the
backend-calculated shot percentage is available. It is the chance of making a
shot from the current position, not the player's game shooting average. The
text shows only the percentage (for example, **44%**) in white with a thin black
outline, close to the feet outside the location circle. It is a transparent
textured plane lying on the floor, with court perspective and normal occlusion,
like a painted court advertisement. It follows the player's
position but stays on the ground during jumps; its orientation stays aligned with
the court when the camera rotates. It is included in exported frames. Policy
toggles do not hide it.

**Show Policies** works in both court views. The 3D view uses the same live or
recorded probabilities as 2D. Labels show directional Move/Pass probabilities,
Stay, and the ball handler's Shoot probability (the chance of choosing to shoot).
Illegal actions are omitted; unavailable diagnostics are not invented as zeros.
Player names/jersey numbers identify the labels. A transparent screen-space
canvas keeps them readable during camera orbit/zoom and moves overlapping labels
apart with leader lines to their court anchors. It does not intercept player or
camera interaction. Labels are included in PNG/GIF/MP4 frames when enabled.
Click individual avatars to reduce clutter, or use Show Policies to hide all
action-policy labels while retaining the floor FG%.

## Animation contract

`src/three/presentation.js` adapts authoritative pre/post state and action results.
All player positions end at the recorded axial coordinates. A visual matchup is
only a facing hint; it never changes a player's position, policy or outcome.

Nearby defenders face the ball handler; off-ball defenders track a nearby unique
attacker and the ball. Assignments retain a 1.25-world-unit hysteresis margin.
Recovery travel over 2.7 units faces the destination. Body heading blends over the
first 35% of the step, and heads track within 60 degrees independently. Local
velocity distinguishes forward (<45 degrees), lateral and backward (>135 degrees)
movement; foot motion blends the forward and lateral components.

Pass style is deterministically hashed from event identity. Chest/bounce variants
never consume environment RNG. Steals use the recorded interceptor. Shots use the
recorded dunk flag, distance and outcome. Layups raise the basket-side hand; dunks
raise both hands. Block animations use the recorded blocker, then the recorded
loose-ball target and rebound winner. A block by itself does not confer possession.
Missing optional legacy event fields omit the corresponding gesture rather than
inventing a participant.

On shot attempts, only the recorded contest defender raises both hands through
release and then lowers them as the ball reaches the rim. Consecutive box-score
snapshots identify the credited defender, including the game's tie-break. On a
blocked shot, the recorded blocker takes priority. Older replays lacking contest
stats select one strongest eligible defender instead. Eligibility uses pre-action positions
(the JAX shot resolves before movement): perimeter defense uses the configured
shot-pressure arc and shooter-to-basket range; enabled rim protection uses all
adjacent defenders for layups/dunks. Historical models without rim protection
retain their original perimeter rule. Made and missed attempts use the same
defender selection; an explicitly recorded absence of a contest raises no hands.
The recorded block/rebound gesture takes priority over this ordinary contest.

Nearby defenders facing the live ball handler spread their arms at shoulder
height. Within roughly one hex, they occasionally reach toward the ball with
the near hand while leaving the other arm extended. A reach and recovery takes
about 560 ms, on a staggered 4.7–6.8 second cycle per player. Swipes are cosmetic,
do not move the ball, and stop during shots, passes, rebounds and dead balls.
They use the continuous presentation clock, so pausing freezes them and exports
reproduce them. Arm posing respects each sampled skeleton's reach.

`ThreeCourt.vue` owns a single cancellable animation clock. The renderer samples
an explicit normalized timestamp; capture does not wait for wall-clock animations.
Pause stops the clock, replay/step supplies a new transition, and historical
matchup/facing state is rebuilt from the same ordered history when seeking.
Live self-play uses the selected self-play interval for movement. Passes have a
1.2–2.2 second minimum action beat and shots 2.2–3.32 seconds, increasing with
distance; rebound sequences get at least 3.2 seconds. Slower selected durations
still apply. Live self-play and replay wait for the renderer to finish each beat
before advancing, and exports use the same duration function.
Roster-label updates share the history watcher so they cannot skip interpolation.
When another live response arrives early, the new transition blends from the
currently displayed pose. Browser stalls advance animation by at most 100 ms per
frame. These live continuity adjustments do not alter recorded/export timelines.
Dribbling uses a separate continuous 600 ms bounce cycle. It keeps running while
the holder is stationary between steps, freezes on pause, and yields to passes,
shots, rebounds and dead-ball phases. The dribbling hand follows the ball near
waist height and releases it for the lower part of the bounce. Exports use
absolute presentation time, including preceding states' variable durations, so
the rhythm does not restart at frame boundaries or change with encoding speed.

The view uses the demo's orthographic tabletop camera, seeded parquet texture,
warm key/cool fill lighting, glass backboard and articulated uniformed figures.
Hardware graphics use dynamic soft shadows. CPU graphics use vertex lighting
and soft contact shadows to avoid a second scene render for every shadow frame.

## Exports

Use the existing **Save MP4** / **Save GIF** controls, frame range, output width,
animation detail and optional audio settings. Pause live self-play first. The
export freezes camera/grid/name controls and captures the actual WebGL canvas
along with the shared scoreboard, clocks and outcome banners. Fast/Standard/Smooth
3D sampling uses 12/20/30 frames per second with the existing event durations.
Frames upload in the existing bounded eight-frame batches. **Cancel export**
cleans up the encoder session and restores the prior history and replay pause
state. A renderer failure or view change fails the export explicitly; it never
substitutes a 2D video.

The 2D capture path remains shared. Canvas pixels and image assets are embedded
before the styled DOM is serialized; hidden analysis nodes are skipped.

## Verification

Pure adapter checks:

```sh
node --test app/frontend/tests/three-presentation.test.mjs \
  app/frontend/tests/renderable-state.test.mjs \
  app/frontend/tests/episode-export.test.mjs
```

Use the existing capture Vite configuration and isolated media encoder described
in `app/frontend/tests/README.md`. `/tests/three-court.html` mounts the real board
with synthetic recorded-event fixtures; it never initializes or steps a game.
The fixture covers movement, passes, interceptions, jump shots, layups, dunks,
blocks, and offensive/defensive rebounds. Its `threeTest` helper exposes explicit
sampling, pause, team sizes and MP4/GIF export for browser regression checks.

The full `App.vue` Save Episode test uses `/tests/save-episode.html` and the
`BW_CAPTURE_SEED_REPLAY=1` test-only bootstrap, with a recorded replay or intercepted
fixture response. Keep the test encoder separate from the live game backend.

Visual limitations: these are procedural stylized avatars, not motion-captured
characters. Long discrete moves and possession resets must still reach their
recorded destinations within one UI step. Full 2D analysis-overlay parity is not
part of this initial view. No training settings or checkpoint schema changed.

### Local results (2026-12-01)

- The focused adapter, canonical-state and export test files pass; the production
  frontend builds successfully. Three.js is pinned at 0.160.1 and loaded only with
  the 3D component (about 132 KB compressed).
- Isolated Chrome checks pass for 3v3/4v4/5v5, paused-pose stability, exact final
  positions, live in-place history appends, empty-history resets, view switching
  without history changes, mobile layout, and explicit
  WebGL failure fallback. Six representative states from a real 382-state replay
  also match the recorded endpoints and ball holder. That replay contains no
  blocks; block coverage uses the explicit recorded-event fixture.
- MP4 (H.264/AAC) and GIF files were encoded through the existing backend and
  decoded for visual inspection, including passes, shots, blocks and rebounds.
  The full dev App Save MP4 handler and cancellation path were also exercised
  with fixture replay data and no live-game mutations.
- After the visual revision, software WebGL (headless Chrome/SwiftShader,
  1250×1000 browser viewport) measured 55.7 ms mean / 76.7 ms p95 for 4v4 and
  53.5 ms / 75.8 ms for 5v5 in the explicit-frame capture harness. This remains
  below the initial 30 FPS aim; it is not a measurement of the user's browser.
  Instanced avatar primitives reduce draw calls; software graphics use a 0.85
  live pixel ratio. Export renders separately at the requested output resolution.
- Cancellation is available while generating/uploading frames. Once encoding
  begins, the cancel control is disabled until the existing backend encoder
  finishes. This avoids claiming to cancel an encoder that cannot be interrupted.

The existing large-chunk build warning remains; the 3D renderer is a separate
lazy chunk. The initial implementation remains open for visual tuning and the
software-rendering performance target.

### Player physiques (2026-12-02)

Open **Player physiques** below the 3D camera controls. Adjust mean height,
height variation, weight at the mean height, pounds per extra inch, build
variation, extra reach and its variation, plus each skill's three correlations.
Click **Sample both rosters** to replace all current cosmetic measurements.
The table shows height, weight, wingspan, arm/inseam length, hip-to-shoulder
torso height and shoulder width grouped by team. Valid settings are
saved in browser local storage; editing does not change the current sample until
sampling, or loading a new roster/player profile. Invalid correlation columns
(sum of squared coefficients greater than one) block sampling. Reset settings
restores the proposed defaults; sample afterward to apply them to current players.

New roster identities or random skill profiles receive an automatic sample.
Samples are cached by roster identity and skills for this mounted court, so
movement, possession switches, replay and video capture keep the same bodies.
Mirrored league players have identical measurements. Browser-only random seeds
never affect environment randomness, skills, actions or training. Settings persist
across page loads; sampled bodies currently persist only for the court session.

New dev-game states expose read-only `player_skill_distributions`: normal skills
use their configured means/SDs and rim protection uses its beta percentile after
undoing the centered logit transform. Disabled skills contribute zero. Older
states without metadata (including an already-loaded game) work immediately using
tie-aware percentile ranks within the loaded rosters; the panel identifies this
fallback. Specialist rebound mixtures also use ranks. Standardized scores are
bounded to ±3 and physical dimensions have the display limits stated in the UI.
Correlations are targets for independent standardized skills, not guarantees
after clipping or when skills are correlated.

Bodies use a constrained skeleton with one fixed conversion (1.9 world units
per 78 inches), not uniform per-player scaling. In inches:

- Shoulder width = reference shoulder width × (weight / 220) × (78 / height).
  This approximates weight through torso width at fixed torso depth.
- Shoulder-to-fingertip arm length = (wingspan − shoulder width) / 2.
- Inseam = arm length; hip joint height = inseam + pelvis offset.
- Shoulder height = height − head height − neck height.
- Torso height = shoulder height − hip joint height.

**Body proportions and limits** exposes reference shoulder width (19 in), fixed
torso depth (10 in), head height (9.5 in), neck height (3.5 in), pelvis offset
(6 in), hand length (8 in), and minimum/maximum torso heights (18–34 in).
Existing saved sampling settings gain these defaults without losing custom
distributions or correlations. Heads, hands, feet and limb thickness do not
scale with the entire body. Upper arm/forearm divide the length remaining after
the hand 54/46; thigh/lower leg divide hip-to-ankle length 52/48. These are
tunable visual approximations, not a validated anatomical or mass model.

Sampling rejects torso heights outside the configured range, shoulder widths
outside 16–34% of height, inseams outside 32–52%, or arms leaving less than
8 inches after the hand. Each player gets at most 128 attempts. If manual
sampling fails, the whole current roster sample stays intact and an error is
shown. On automatic sampling for a new roster, failure uses default physique
settings and explicitly shows that fallback. Rejection can alter the requested
skill correlations and measurement distributions.

The renderer positions each joint from these dimensions. Two-bone posing keeps
arm/leg segment lengths fixed while bending; hand size is included in wingspan.
Pass, shot, rebound, block and dribble targets use the resulting skeleton.
Hands have a flattened palm, mirrored thumb and four fingers, with two segments
per digit. Running uses relaxed curls, guarding/catching/blocking use open palms,
and contact with the ball uses a cupped grip. Palms face the ball during contact;
dribbling uses an open hand above the bounce. Shared low-poly geometry remains
instanced. Poses depend only on the recorded animation frame, so replay and video
capture reproduce them without an independent animation clock.
Faces include a small nose, closed mouth and ears. Blond players have blue eyes
with dark pupils. Hair adds volume over the scalp, tapering at the hairline with
coverage behind the ears and down to the nape. Alternating player slots wear
short beards and mustaches matching their hair color, giving half of each
matchup facial hair without resampling during playback.
Exports retain the sample and crop out the editor regardless of whether it is
expanded. These are visual dimensions, not new mechanics or checkpoint settings.

Focused checks: `physique.test.mjs`, `physique-browser.mjs`, `three-hands-browser.mjs`, existing
`three-live-browser.mjs`, and backend `test_appearance_distributions.py`.

During check setup and while awaiting a check, a striped-shirt referee holds the
ball above the recorded check location. The official is cosmetic and is not a
roster player or policy target. A completed check animates the ball into the
recorded player's hands before dribbling resumes; the referee then disappears.
The same normalized timeline drives live playback, replay scrubbing and exports.
Made baskets tug and ripple the net; unblocked misses briefly shake the rim and
net together. Both effects settle before the next action.

The basketball uses orange pebbled leather with curved dark surface channels,
plus a bump map for grain and recessed seams. Its procedural textures are built
once per scene and reused during playback and exports; appearance updates can
replace the ball without resetting the loaded game.
