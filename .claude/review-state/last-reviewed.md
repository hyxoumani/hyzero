# Scheduled review cursor

The scheduled "review changes & flag bugs" routine advances this cursor on each run. Future runs read `cursor_sha` and review commits in `cursor_sha..HEAD`.

## Current state

- cursor_sha: `bde4f9b`
- cursor_subject: logs: refresh baseline, eval, and self-play artifacts
- branch: `claude/modest-rubin-mc81j5`
- last_run_date: 2026-12-01
- last_run_window: `68b29ef..bde4f9b` (15 commits)

## History

| run_date   | cursor_before | cursor_after | window_size | important | pre_existing | nits | notes                                               |
| ---------- | ------------- | ------------ | ----------- | --------- | ------------ | ---- | --------------------------------------------------- |
| 2026-12-01 | (initial)     | bde4f9b      | 15          | 0         | 0            | 5    | elo-promotion / eval-ladder cluster; see nits below |

## 2026-12-01 nits (not fixed, surfaced for user)

1. `0c35f8f` src/bin/selfplay.rs:145-158 — `HYZERO_POOL_SIZE=0` silently disables the Elo gate (empty pool forces bootstrap path every cycle); no validation.
2. `0c35f8f` src/bin/selfplay.rs:153-156 — `HYZERO_PROMOTION_ELO_DELTA` accepts negative/unbounded values; `-10` would let the starting 1500 Elo pass the gate on cycle 0 with zero games played.
3. `0c35f8f` src/bin/selfplay.rs:145-158 — all four new HYZERO*\* env vars silently fall back on non-numeric values (matches pre-existing pattern for other HYZERO*\* vars, so not new).
4. `a93b077` src/selfplay/evaluation.rs:397 — `opp_handle.lock().unwrap()` on poisoned mutex would crash the eval task; a PyO3 panic inside the Python::attach closure would poison it.
5. `a93b077` src/selfplay/evaluation.rs:267,446,485 — `scored_games: Vec<f32>` allocated but only `.len()` is ever read; `ladder_wins+draws+losses` tracks the same count. Dead state.

All findings were verified with grep+read of the referenced lines. Elo math (`src/selfplay/elo.rs`), pool enumeration (`src/selfplay/archive_pool.rs`), opponent-server plumbing (`2a38e77`), baseline awk extraction (`9450e38`), and iter-2/iter-5 hyperparam tweaks reviewed as clean.
