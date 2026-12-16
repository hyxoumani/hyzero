# Review: 7b53e5d^..bde4f9b (elo-promotion feature)

Scope (non-doc/non-log/non-fmt): 7b53e5d (elo.rs), 9ddee3a (pool.rs),
2a38e77 (opponent InferenceServer plumbing), a93b077 (eval task refactor),
0c35f8f (env vars + startup notices), 9450e38 (baseline score).

Files touched: src/selfplay/elo.rs (new), src/selfplay/pool.rs (new),
src/selfplay/mod.rs, src/selfplay/evaluation.rs, src/bin/selfplay.rs,
scripts/run_baseline.sh.

## Bugs

No high- or medium-severity bugs found. The Elo math, pool enumeration,
per-opponent loop, env-var parsing, and baseline extractor all check out
against the invariants they document. Details below for the areas I
checked and the low-severity / sharp-edge items.

### [LOW] `opp_handle.lock().unwrap()` is a std::sync::Mutex blocking lock held across a PyO3 call inside an async fn
- File: src/selfplay/evaluation.rs:397 (and the `#[ignore]` test at :972)
- Symptom: future stalls the tokio worker for the duration of
  `load_weights`, and a panic while the lock is held (e.g., from a
  future refactor) would poison the mutex and make the next
  `lock().unwrap()` panic the whole eval task.
- Why: production has exactly one holder (the eval task itself), so
  contention is nil today — this is a brittleness note, not a live bug.
- Repro: add a second holder, or trigger a panic inside the `Python::attach`
  block while the guard is held.

### [LOW] `.expect(...)` chain in opponent server construction panics the whole selfplay process on any PyO3 setup error
- File: src/bin/selfplay.rs (opponent InferenceServer block in commit 2a38e77, ~lines 356-405 of the current file)
- Symptom: a missing `hyzero.inference.server` module or a bad config key aborts the binary after the training backend and champion batcher have already spawned, likely leaving the Python training thread running until the process actually exits.
- Why: mirrors the same `.expect()` pattern used for the champion server (pre-existing), so not a regression per se — just more of it.

### [LOW] Pool enumeration silently swallows per-entry `read_dir` errors
- File: src/selfplay/pool.rs:27 (`dir.flatten()`)
- Symptom: a transient I/O error on a single DirEntry (e.g. permission flap, bad symlink) drops that candidate opponent silently; pool size can be smaller than archive_depth without any warning.
- Why: `Iterator::flatten` on `Result` items discards errors.

### [LOW] `HYZERO_POOL_SIZE` can exceed hard-coded `archive_depth=5`
- File: src/bin/selfplay.rs:490 (`ChampionStore::new_with_version(_, 5, _)`)
- Symptom: pool_size > 5 can never be filled because ChampionStore prunes to 5 total archives, and the current champion is excluded — so the effective max is 4 opponents regardless of env.
- Why: archive_depth is not plumbed from `RunConfig`. Not a crash — just a silent cap on an env-driven knob.

### [LOW] `HYZERO_PROMOTION_ELO_DELTA` and `HYZERO_ELO_K_FACTOR` accept negative values
- File: src/bin/selfplay.rs (`run_config_from_env`)
- Symptom: delta < 0 lets any 1500-rated candidate pass the gate (auto-promote every cycle); K<0 inverts Elo updates.
- Why: `v.parse::<f32>().ok()` accepts negatives; no bounds check.

### [LOW] `std::env::remove_var`/`set_var` in the new unit tests are `unsafe` on Rust 2024; tests guard with a serial Mutex but any other test that touches env without that lock will race
- File: src/bin/selfplay.rs tests `clear_elo_env`, `from_env_parses_pool_size_override`, `from_env_parses_elo_delta_override`
- Already noted in-code (`SAFETY: protected by elo_env_lock() at all call sites`). Flagged only because it's easy to add another env-touching test and forget the lock.

### [LOW] Both InferenceServers share the same CUDA device without opting out
- File: src/bin/selfplay.rs (opponent server uses `device.as_str()` — same env var as champion)
- Symptom: on small GPUs the second server can OOM at startup; champion/train/opponent all co-resident.
- Why: no `HYZERO_OPPONENT_DEVICE` escape hatch; design decision, not a bug.

## Clean (areas checked, no bugs found)

- Elo math (src/selfplay/elo.rs): expected_score uses standard
  1/(1+10^((B-A)/400)); update_rating adds K*(score-expected); constants
  INITIAL_RATING=1500 / K_FACTOR=32 are correct; 7 unit tests cover
  win/loss/draw/sequence and the "loss-when-favored" asymmetry.
- Pool enumeration determinism (src/selfplay/pool.rs): newest-first sort,
  exclude-version, truncate-to-k, empty on missing dir — all covered by
  6 unit tests.
- Candidate/opponent sign conventions in evaluation.rs: White-side games
  use `game_outcome` directly; Black-side uses `-game_outcome` then maps
  to {1.0, 0.5, 0.0}. Draws count as 0.5 in both ladder_draws
  accumulation and Elo update. Color is balanced per opponent (gps
  White + gps Black).
- Per-opponent cadence: load_weights is awaited before any game against
  that opponent, and `play_game_dual(..).await` completes all inference
  for the game before returning, so there is no in-flight request
  across a weight swap. Only one game is in flight at a time (sequential
  for-loop), so the shared opponent batcher never interleaves
  mid-opponent.
- Py<PyAny> ownership: `clone_ref` + move-into-PyO3Backend gives two
  handles to the same Python InferenceServer, which is the intent.
- `total_games > 0` guard prevents the win_rate division-by-zero when
  every pool load_weights fails.
- `candidate_elo` is reset to `opponent_initial_elo` at the start of
  every cycle (documented per-cycle semantics).
- Promotion gate is evaluated once, after the pool loop — no mid-cycle
  short-circuit possible.
- `cooldown_ok` short-circuits correctly when `promotion_cooldown_games == 0`.
- Bootstrap vs. Elo branching: pool.is_empty() is the single switch;
  bootstrap preserves the pre-feature path verbatim (same gate, same
  2*gps structure, same PGN labels).
- Log format: `[eval] ... ladder_match` keeps all prior keys and
  appends candidate_elo / pool_size / opponents / pool_score before
  the terminal token. `promoted` line gains candidate_elo for
  traceability. awk extractors in run_baseline.sh are keyed on the
  new tokens.
- baseline script extractor: inner awk defaults `elo="1500.0"` per
  match, so pre-feature ladder_match lines read as 1500 (no −1500
  penalty) when logs are mixed; the `else EVAL_CYCLES=0` branch also
  pins LAST_CANDIDATE_ELO=1500.0, so the signed Elo score term can
  never take a spurious negative starting value.

## Notes

- The pool-based gate deliberately excludes the current champion
  (`latest_archive_versions(dir, champion_version, k)`). That means a
  candidate can be promoted on the strength of being better than *past*
  archives even while being weaker than the *current* live champion —
  this is the documented design, worth flagging only because the
  reviewer's checklist asked about it.
- Within a cycle, `candidate_elo` compounds across opponents, so the
  ordering of pool members (newest-first) is load-bearing for the final
  value. Since every opponent is pinned at `opponent_initial_elo`,
  final-vs-threshold sensitivity to ordering is small but nonzero.
- Pool bootstrap transition: after the FIRST promotion with no prior
  archives, the next cycle sees exactly one archive (the just-promoted
  current champion), which is then excluded — so the pool stays empty
  for one more cycle and the bootstrap gate fires again. This is
  intended but subtle enough that it may surprise someone reading the
  commit message in isolation.
- Opponent server starts with randomly-initialized weights; it is never
  queried before `load_weights` has been called, because the bootstrap
  path uses the champion server and the Elo path always calls
  `load_weights` before `play_game_dual`.
- `champion_score_weight` is preserved in `EvaluationConfig` for
  run_baseline.sh compatibility only — it is never read inside
  `evaluation.rs`.
- `#[ignore]`-gated `opponent_load_weights_changes_root_setup_output`
  is the only CI-reachable test for the opponent reload path; the full
  ladder loop with real PyO3 opponents has no non-ignored coverage.
