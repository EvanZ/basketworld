# Board/GIF visual regression check

With the dev backend on port 8080:

```sh
cd app/frontend
npm run dev -- --config tests/capture-vite.config.js --port 5174
```

Open `http://localhost:5174/tests/capture.html`.

The page mounts the real `GameBoard` and uses its public `renderStateToPng`
method plus the real GIF encoder. It reads the recorded replay when one is
available and otherwise starts from a synthetic display-only state. It never
initializes, resets, or steps the user's game. Nothing in this test entry point
is included in the production app.

1. Capture a recorded state; compare the live board and decoded GIF. Check the
   blue/red panels, scores, active possession light, clock, banners, and court.
2. Check a shot/rebound state and the final End Game state.
3. Check the explicitly labeled inbound fixture (double-digit scores, inbound
   countdown, and lit lane-warning lights), the legacy-clock fixture, and all
   four game-clock fixtures. The clock fixtures cover regulation running,
   stopped check setup, stopped inbound, and overtime. These vary the recorded
   state for display testing; they are not simulated plays.
4. Click **Check stable banner layout**. This measures court position and frame
   bounds through every recorded state and explicit clearance, shot/rebound,
   steal, turnover, inbound, game-clock phase, and end-game fixtures, at both
   640px and 440px board widths, with live animations and export mode. It also verifies that the
   scoreboard scales down with the board, stays inside it, and export banners
   are fully opaque. Repeat captures at compact width; nothing should crop.
5. Export the full recorded episode. This captures every recorded state and
   asserts the decoded GIF canvas covers the largest frame. Banner changes
   should no longer change the frame dimensions or move the court. Compare the
   scoreboard glows in the lossless PNG and decoded GIF. This harness samples
   one settled frame per step, not the main app's movement interpolation.

`BW_CAPTURE_MEDIA_URL` can point the encoder request to an isolated test server
while replay data continues to come from the existing backend on port 8080.

Backend regressions cover both GIF endpoints, variable frame dimensions,
padding, and the one-second final-frame hold:

```sh
app/backend/.env/bin/python -m pytest app/backend/tests/test_media_routes.py -q
```

## Full Save Episode integration (including animation subframes)

The settled-frame comparison above is not a full Save Episode test. To exercise
the actual `App.vue` Save Episode button, start a GIF-only server from the repo
root in a fresh temporary directory:

```sh
export_test_dir=$(mktemp -d /tmp/basketworld-export-test-XXXXXX)
app/backend/.env/bin/python -m app.backend.tests.gif_export_server "$export_test_dir"
```

In another terminal:

```sh
cd app/frontend
BW_CAPTURE_SEED_REPLAY=1 BW_CAPTURE_MEDIA_URL=http://localhost:8081 \
VITE_API_BASE_URL=http://localhost:5174 \
npm run dev -- --config tests/capture-vite.config.js --port 5174
```

Open `http://localhost:5174/tests/save-episode.html` and click **Save Episode**.
This test-only Vite configuration restores the recorded replay into the real
application instead of initializing a new game. All capture timing,
interpolation, frame uploads, completion, and state restoration use the real
application handler. The status at the top displays its success/error alert.

The isolated server saves GIFs under the temporary directory. Its
`/test/export_stats` endpoint reports total bytes, largest request, active export
count, and saved paths. Verify the GIF decodes every expected animation frame,
has a consistent canvas, retains the scoreboard, and holds the final frame for
one second. Active exports should return to zero after success or failure.

The browser upload regression exercises more than the JavaScript maximum string
length cumulatively, without ever constructing such a string:

```sh
node --test app/frontend/tests/episode-export.test.mjs
```

## 3D court

`three-clock-browser.mjs` checks the basket-mounted game/shot clocks against the
scoreboard, overtime, zero, possession mode, replay and captured frames.

`three-live-browser.mjs` reproduces the App's per-step roster-label updates and
asserts intermediate poses, pause/resume, and deterministic capture after live
playback. With the isolated fixture server on port 5181, run
`node tests/three-live-browser.mjs`. Set `PLAYWRIGHT_MODULE` to an installed
Playwright module path and `CHROME_PATH` to Chrome if they are not available
through the usual package/browser installation. `THREE_TEST_URL` overrides the
fixture server URL. This check never steps or resets the live game.

`three-presentation.test.mjs` also checks shot-contest eligibility, pre-shot team
and position handling, and cosmetic swipe timing. `three-defense-browser.mjs`
checks actual hand positions for contests, spread arms and one-arm swipes, plus
repeatable geometry and exported PNGs, using the same isolated fixture server.

`three-policy.test.mjs` checks policy label values, action masks, missing data,
and collision layout. `three-policy-browser.mjs` uses the same isolated server
to check live versus recorded probabilities, shooting percentages, global and
per-avatar toggles, paused camera movement, and captured overlay frames.

Open `/tests/three-court.html` on the isolated capture Vite server. Select
**Court → 3D**; its event buttons exercise the real board without a game backend.
The `threeTest` browser helper provides `set(kind, playerCount)`, `advance(t)`,
`pause(boolean)`, `state()`, `load(recordedStates)` and `export('mp4' | 'gif')`.
Use an isolated media server for exports. See `docs/dev_3d_court.md` for the state
contract, exact verification scope and measured rendering limitations.
