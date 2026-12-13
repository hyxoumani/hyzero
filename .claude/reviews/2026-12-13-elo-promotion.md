# Review 2026-12-13 — elo-promotion feature

Range: `7b53e5d^..924f6be` plus `aff97fb`, `7b5dd87` at repo HEAD `bde4f9b`.

## Findings (most severe first)

1. **[BUG]** `scripts/run_baseline.sh:251` — composite score uses literal `(last_candidate_elo - 1500.0) * elo_score_weight`, but `HYZERO_OPPONENT_INITIAL_ELO` is env-configurable (default 1500). Setting it to e.g. 1300 makes `candidate_elo` reset to 1300 per cycle (`evaluation.rs:264`); score silently subtracts ~10 pts per baseline, swamping real signal. Baseline must read the same env value or use 0 as origin.

2. **[BUG]** `src/bin/selfplay.rs:21-37` `find_latest_archive_version()` hardcodes `"checkpoints"` while `EvaluationTask` reads archives from `config.checkpoints_dir` (`evaluation.rs:247`). Any override of `checkpoints_dir` desynchronizes resume-boot and ladder pool. Latent today (no env wires it), but should share a helper.

3. **[HAZARD]** `src/selfplay/evaluation.rs:396-404` — `Python::attach(|py| { lock().unwrap(); call_method1(py, "load_weights", ...) })` runs full weight-deserialize while holding GIL + std::sync::Mutex on a tokio worker thread. Hundreds of ms stall for inference batcher, training thread, and other PyO3 users. Move to `tokio::task::spawn_blocking`; drop the mutex (GIL already serializes).

4. **[HAZARD]** `src/selfplay/evaluation.rs:385` — `std::fs::read(ckpt_path)` is blocking I/O on the async worker; multi-hundred-MB checkpoints block the full disk read. Use `tokio::fs::read`.

5. **[HAZARD]** `src/selfplay/evaluation.rs:341-376` — if `with_opponent()` isn't called but pool is nonempty, loop `continue`s after WARN with no counter update, spamming once per new model version forever. Should assert/panic so a wiring regression surfaces loudly.

6. **[NOTE]** `scripts/run_baseline.sh` exports `HYZERO_LR_COSINE_T_MAX=7000` as a hard constant decoupled from `DURATION`/`HYZERO_GAMES`. Not a defect per se, but cross-duration baseline scores measure schedule alignment, not learning.

7. **[MISSING-TEST]** `src/selfplay/evaluation.rs:336-489` — the pool-nonempty branch (load_weights → 2·gps games per opponent → per-game Elo update → Elo gate) has no test driving `run()`. Only the parallel math helper and an `#[ignore]`-gated weight-swap test exist. Violates `.claude/rules/testing.md`.

8. **[MISSING-TEST]** `src/bin/selfplay.rs:540-602` — `run_config_from_env` tests cover only `HYZERO_POOL_SIZE` and `HYZERO_PROMOTION_ELO_DELTA`. Add tests for `HYZERO_ELO_K_FACTOR` and `HYZERO_OPPONENT_INITIAL_ELO` under the same `elo_env_lock`.

## Status

Review-only. No source touched. Future scheduled runs should skip commits <= `bde4f9b` for this scope and pick up new changes from HEAD.
