# Code Review Log

Scheduled bug-focused code reviews. Each entry records the commit range covered and any findings worth action.

## 2026-12-18 — initial baseline

**Scope**: elo-promotion feature series (first and only substantial unreviewed source changes on branch).
**HEAD reviewed**: bde4f9b
**Commits covered**:

- 7b53e5d selfplay: add elo math module
- 9ddee3a selfplay: add archive pool enumeration helper
- 2a38e77 selfplay: plumb opponent inference server for elo ladder
- a93b077 selfplay: refactor eval task to per-opponent elo ladder
- 0c35f8f selfplay: wire elo ladder env vars + startup notices
- 9450e38 baseline: extract candidate_elo from ladder_match and add to score
- 924f6be selfplay: apply cargo fmt to new elo-promotion code
- 7b5dd87 iter-2: enable policy entropy regularization
- aff97fb iter-5: re-apply cosine LR

**Findings**:

1. `src/selfplay/evaluation.rs` (pool loop, around the two `write_pgn_game(..., game_idx + 1, ...)` sites) — **PGN Event-string collision across pool members in the same cycle**.
   Example: pool_size=3, gps=4 → `logs/eval_games.pgn` contains three `[Event "Eval Cycle 1 Game 1"]` entries, one per opponent, distinguished only by White/Black. Any downstream indexer keyed on cycle+game will dedupe or overwrite real games. Suggested fix: offset the game number by `opp_idx * 2 * gps`.

2. `src/selfplay/evaluation.rs` ~L175 — **Spurious WARN "pool empty despite champion_version=N > 0; using win-rate fallback"** every cycle between the first and second promotion.
   After the first promotion only `best_v001.pt` exists; the pool helper excludes v1 → pool.is_empty()=true → bootstrap path logs WARN implying unexpected archive deletion when the state is normal. Operators will chase a non-issue.

3. `src/bin/selfplay.rs run_config_from_env` — **Env var parse errors silently swallowed** for the four new Elo vars (and all pre-existing `HYZERO_*` vars). `HYZERO_POOL_SIZE=five` falls through to the default with no warning. Pre-existing pattern in this file — flagged for consistency, not as a regression.

**Not reported** (deliberately): strict `>` vs `>=` at the 1520.0 promotion gate (f32 equality is measure-zero); redundant `Arc<Mutex<Py<PyAny>>>` wrapping (GIL already serializes, no deadlock path).
