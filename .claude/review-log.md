# Automated Code Review Log

Tracks the commit range each scheduled bug-review run covered. The next run resumes from the commit after the last `reviewed_through`.

## Entries

### 2026-12-20 — first run

- range: `7b53e5d^..bde4f9b` (elo-ladder / elo-promotion feature + trailing fmt/doc/log commits)
- reviewed_through: `bde4f9b`
- focus: bugs
- verdict: no bugs found in range
- notes:
  - low-severity nits exist but are not bugs (PGN Event tag collision in `src/selfplay/evaluation.rs` per-opponent path; dead `champion_backend` field; `scored_games` push values unused)
  - one pre-existing latent issue (not touched by this range) flagged for maintainer: `src/bin/selfplay.rs:260-270` — on resume, `champion_store_version` uses `find_latest_archive_version()` while champion weights load from `checkpoints/best.pt`; if `best.pt` is not the newest `best_v{N}.pt`, the version label and pool-exclusion key refer to a different checkpoint than the live champion plays
