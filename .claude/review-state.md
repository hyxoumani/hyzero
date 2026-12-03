# Scheduled Bug Review — State

Tracks which commits the recurring "review changes & give feedback" scheduled task
has already examined. The next run should diff from `last_reviewed_sha..HEAD` and
only review new commits. If the file is missing, treat the run as the first and
re-establish the baseline.

## Current state

- last_reviewed_sha: bde4f9b
- last_reviewed_date: 2026-12-03
- last_reviewed_scope: 7b53e5d..bde4f9b (elo-promotion feature block, 10 commits)
- next_run_action: diff bde4f9b..HEAD; if empty, no-op (no notification).

## Review log

### 2026-12-03 — bde4f9b (elo-promotion block)

Findings sent to user (notification):

1. [likely-bug] src/selfplay/evaluation.rs:247 + src/selfplay/pool.rs:33 — pool
   enumeration excludes `champion_version`, but `promote()` writes the new
   archive at `best_v{challenger_version}.pt` AND sets
   `champion_version = challenger_version`, so the just-promoted archive is
   excluded on the next cycle. Elo gate engages only from promotion #2.
2. [likely-bug] src/selfplay/evaluation.rs:537 — `.lock().ok()` on a poisoned
   mutex yields `None`, `promote()` runs with `checkpoint_src=None`, archive
   is never persisted; version bumps in memory only. No warn-log.
3. [likely-bug] src/selfplay/evaluation.rs:397 — `opp_handle.lock().unwrap()`
   panics on poisoned mutex; `tokio::spawn` in `bin/selfplay.rs:533` drops the
   join handle, so the Elo task dies silently.
4. [likely-bug] src/selfplay/evaluation.rs:346 — "pool nonempty but opponent
   unset" branch `continue`s without incrementing
   `total_games_since_last_promotion`; cooldown never flips, promotions
   deadlock forever.
5. [likely-bug] src/selfplay/evaluation.rs:491 — pool-path win-rate denominator
   shrinks when opponents fail to load, so partial-pool scoring can fire a
   promotion on effectively one opponent.
6. [doc inconsistency] docs/wiki/elo-ladder-eval.md:55 claims Elo gate is
   permanent after first archive; per finding #1 that requires ≥ 2 non-champion
   archives.
7. [smell] src/selfplay/evaluation.rs:422 — PGN labels duplicate "Eval Cycle N
   Game K" per opponent in the pool loop.
8. [smell] src/selfplay/pool.rs:21 — `read_dir` errors swallowed as empty Vec
   with no warn-log.

No fixes applied — this is a review-only run.
