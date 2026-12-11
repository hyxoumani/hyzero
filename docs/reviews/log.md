# Bug-focused review log

Scheduled routine: review new commits on this branch for bugs, notify the user via push when something surfaces. This file tracks the last-reviewed commit so subsequent runs only cover new work.

## State

- **Last reviewed commit:** `bde4f9be00d1c59b648a4f3c8e59d63c9121d99c`
- **Last reviewed at:** 2026-12-11

## How the next run uses this

Compare `HEAD` (and `origin/main`) to the last-reviewed SHA. If equal, there is nothing new — stay silent, do not notify. If ahead, review only the new commits (skip pure docs/logs/format commits as usual) and, after sending the notification, update the state above to the new HEAD in a commit with message `reviews: advance state to <short-sha>`.

## History

### 2026-12-11 — HEAD bde4f9b

**Scope reviewed (code-touching commits since branch creation):**

- `7b53e5d` selfplay: add elo math module
- `9ddee3a` selfplay: add archive pool enumeration helper
- `2a38e77` selfplay: plumb opponent inference server for elo ladder
- `a93b077` selfplay: refactor eval task to per-opponent elo ladder
- `0c35f8f` selfplay: wire elo ladder env vars + startup notices
- `9450e38` baseline: extract candidate_elo from ladder_match and add to score
- `aff97fb` iter-5: re-apply cosine LR
- `7b5dd87` iter-2: enable policy entropy regularization (weight=0.01)
- `68b29ef` bench: dump HYZERO\_\* env vars at startup

**Findings (likely bugs, lower confidence):**

1. **Elo gate off-by-one** — `src/selfplay/evaluation.rs` (pool query around line 243), commits `a93b077` + `9ddee3a`. `latest_archive_versions(dir, champion_version, pool_size)` excludes the current champion, so between the 1st and 2nd promotion the pool is empty and the bootstrap win-rate path fires. The docstring claims the Elo gate takes over "once `best_v001.pt` lands"; in practice it only activates after the 2nd promotion. Fix either the docstring or include the current champion in the pool.

2. **Loose test tolerance** — `src/selfplay/evaluation.rs` test `opponent_load_weights_changes_root_setup_output`, commit `2a38e77`. `np.allclose(..., 1e-6_f64)` passes `1e-6` as the 3rd positional arg, which binds to `rtol`, not `atol`. Test is `#[ignore]` so it does not block CI, but tolerance is far looser than intended.

**Verified correct (no bugs):** Elo math (expected_score, update_rating, fold), per-opponent ladder (W/B flip, score mapping, gate = candidate_elo > opp_initial + delta), env defaults (K=32, pool=3, delta=20, opp_initial=1500), baseline awk extractors, entropy-reg sign (loss += β·Σπ·logπ → −β·H, encourages entropy), cosine LR (T_max=7000, eta_min=1e-5, stepped after optimizer.step).
