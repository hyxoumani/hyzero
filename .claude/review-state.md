# Code Review State

This file tracks the scheduled `claude code review` routine. Each entry
records a review pass: the commit range reviewed, when it ran, and a
one-line verdict. The next run uses the most recent `HEAD` below as its
base for the next diff.

## Reviews

### 2026-12-22 — aff97fb..bde4f9b

- **HEAD at review:** bde4f9b (logs: refresh baseline, eval, and self-play artifacts)
- **Base:** aff97fb (iter-5: re-apply cosine LR)
- **Commits:** 13 (elo-ladder evaluator + follow-up fmt/env wiring + log refresh + wiki restructure)
- **Verdict:** minor issues — 3 medium reporting/logging bugs, no blocking defects
- **Findings sent via notification.** Key bugs:
  1. `src/selfplay/evaluation.rs` ~378/~416 — PGN game-number collisions across pool opponents within one cycle (game_idx restarts at 0 per opponent).
  2. `src/selfplay/evaluation.rs` ~243–290 & ~548 — `candidate_elo` reported as 1500.0 on bootstrap cycles; `update_rating` never runs on the bootstrap branch.
  3. `src/selfplay/evaluation.rs` ~337–441 — silent whole-pool-unreachable failure mode; WARN per file but no aggregate error surfaced, so a corrupted checkpoints dir reads as a cold streak.
- **Non-blocking notes:** lock().unwrap() latent panic; 30s tokio::sleep in two bootstrap tests; opponent InferenceServer allocated even in bootstrap-only runs; all pool opponents pinned at 1500 Elo by design.
