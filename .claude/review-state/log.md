# Review Log

Scheduled bug-focused review of recent commits. Each entry records the HEAD sha reviewed up to and a short summary; the next run reviews everything after the most recent entry's sha.

## 2026-11-30 — up to bde4f9b

Range: 7b53e5d..bde4f9b (per-opponent Elo ladder, 9 commits)
Focus: bugs (correctness, concurrency, resource, logic)

No definite bugs. 4 items flagged for the author's eyes:

1. **scripts/run_baseline.sh:219, 231, 251** — baseline score formula and fallback hardcode `1500.0`; `HYZERO_OPPONENT_INITIAL_ELO` is wired into the Rust side but the baseline script ignores it, so overriding the env var produces a constant offset in the composite score. Fix: read `HYZERO_OPPONENT_INITIAL_ELO` (default 1500) in the script and use it in the formula.

2. **src/selfplay/evaluation.rs:277-281** — WARN "pool empty despite champion_version > 0" is described as "unexpected archive deletion" but fires routinely between the 1st and 2nd promotions: when only `best_v001.pt` exists it is excluded by `exclude_version=1`, so the pool is legitimately empty. Spams the log every eval cycle in that window. Fix: suppress the WARN when the only non-returned archive is the excluded version.

3. **src/selfplay/evaluation.rs:531 vs :533** — bootstrap gate uses `win_rate >= threshold` (inclusive) while the Elo gate uses `candidate_elo > initial + delta` (strict). A candidate at exactly `initial + delta` is NOT promoted. Likely intentional, but worth pinning down and commenting.

4. **src/selfplay/evaluation.rs:397 + src/bin/selfplay.rs:439-444** — `opp_handle.lock()` does not actually synchronize against the opponent batcher, which holds its own `Py<PyAny>` clone via `PyO3Backend::new(opponent_server, ...)`. Current flow is safe because `EvaluationTask` awaits all `play_game_dual` futures before the next `load_weights`, but the Mutex is ceremonial — a future change that overlaps inference with `load_weights` would race (`load_state_dict` during an in-flight CUDA forward pass that released the GIL). Either document the invariant or drop the Mutex.

Verified clean:

- elo math module: `expected_score` and `update_rating` match standard Elo (E = 1/(1 + 10^((Rb-Ra)/400))); K-factor OK; draw=0.5; no NaN path.
- archive pool enumeration: missing dir / non-conforming names / exclude / newest-first sort / truncate(0) all handled.
- opponent-server lifecycle: `Py<PyAny>` cloned once into `Arc<Mutex>` + once into backend; both drop on task exit; no leak.
- checkpoint compatibility: `best_v{NNN}.pt` (from `Trainer.save_checkpoint`, dict with h/g/f/optimizer/model_version/eval_metrics/lr_scheduler) is a strict superset of what `InferenceServer.load_weights` reads (only h/g/f). Ladder load path works.
- env-var parsing: all four new vars have sensible defaults and the silent-parse-error fallback matches other vars in the codebase.
- no `.unwrap()` on untrusted input in the new code; no divide-by-zero (total_games > 0 guard present).
