# Issue #89 verification

Validation date: 2026-11-29. All exercises used temporary test data, CPU execution,
and no MLflow logging. No existing league or training run was changed.

## Focused checks

- `tests/test_jax_roster_pfsp.py`: 13 passed. Covers estimator/prior/decay/cap,
  action-mode separation, pooled policy results, stable learner sides, truncated
  games, assignment-time expected counts, diagnostic retention, restore,
  validation, and zero-weight fallback. Compiled 3v3/4v4/5v5 resets check exact
  saved skill arrays, independent 90% source draws, uniform learner exposure,
  mirror matchups, sampled/deterministic opponent selection, weighted empirical
  frequencies, and roster RNG continuation.
- Existing league sampling plus host PFSP checks: 12 passed before the additional
  concatenation/fallback assertions. Existing uniform behavior remains covered.
- Trainer backend roster/config/preset/job tests: 51 passed. Includes preview
  configuration, copy defaults, incompatible grouped sampling, and local-report
  endpoint behavior.
- Existing checkpoint PFSP tests (`tests/test_jax_pfsp.py`): 23 passed, covering
  its estimator, sampling/configuration, checkpoint payloads, and attribution.
- Frontend production build passed. Browser checks exercised controls in a
  copied-run form, preview persistence, sortable inspector rows, opponent-mode
  selection, and sample provenance. The inspector used a synthetic report fixture;
  the browser did not launch or mutate a run. No browser JavaScript errors.
- Rollout concatenation now handles optional nested diagnostics and disabled
  diagnostics, with a regression test for both cases.
- `tests/test_jax_roster_pfsp_training.py`: passed in 383.68 seconds, including
  CPU compilation. A real 3v3 PPO run with both checkpoint and roster PFSP saved
  10 completed games at update 3. Two independent resumes to update 4 each
  produced 15 completed games and identical estimator payloads, roster IDs,
  roster RNG, selected probabilities, and assignment updates. The actual local
  reports contained completed-game scores and opponent-policy provenance across
  a snapshot-cache change. Training losses were finite. This is a small MLP
  integration exercise, not a production-size learning benchmark.

## Bounded CPU measurements

Reset-only benchmark: 48 teams, 4v4, 512 parallel environments, 90% league
probability, 20 timed repetitions after compilation and warmup.

- Uniform reset median: 19.06 ms; PFSP: 21.00 ms.
- Compiled temporary buffers: 2,516,752 bytes uniform; 2,515,280 bytes PFSP.
- Output buffers: 405,616 bytes for either mode.
- At 100 retained assignment updates, estimator/checkpoint JSON: 3,910,457 bytes;
  inspector JSON: 237,198 bytes. Serializing both took 106.83 ms. This fixture had
  no recent-game rows; the additional recent-game sample is capped at 100 rows.

These are local reset/storage measurements, not whole-training throughput or
process peak memory. Other workloads were active on the CPU. Dense assignment
history scales with the square of league size and is bounded to 100 updates;
the reported storage figures apply to 48 teams. Game archives are not stored.

## Scope and remaining experiment

Roster PFSP requires full multi-possession games and game-pinned opponents.
The legacy grouped-opponent runner can change policy/mode during a game and is
rejected when roster PFSP is selected.

The initial 48-team/90%-league experiment has not been launched. A matched-budget
Uniform-versus-PFSP training/evaluation comparison remains necessary before any
claim of improved learning. Existing checkpoints remain linked to their original
settings; new runs start with neutral roster evidence.

## Competitive exponents — 2026-11-30

Added `roster_pfsp_exponent` and `opponent_pfsp_exponent`, finite/positive with
compatibility defaults of 1.0. The approved new-run experiment uses 4.0 for
both. Only the competitive checkpoint component is sharpened; hard-opponent
weights, alpha, and epsilon are unchanged. No new metric series were added.

Validation: 112 focused sampler/config/preset/resume tests passed (three
unrelated compiled roster-size tests deselected). Checked exponent formulas,
large-exponent stability, unchanged hard weighting, saved configuration and
legacy missing-field defaults, and rejection of changed resume settings.
Trainer production build passed with output outside the live dev source tree.
An isolated browser copied the paused baseline, verified both defaults were 1,
edited both to 4, and verified the preview passed both flags to a fresh PFSP
training command. No browser errors, run launch, or durable run mutation occurred.
The running backend exposes both schema entries; the baseline remained paused
at U7250. Full PPO training was not rerun for this host-side weighting change.
