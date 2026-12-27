# Handoff

## Latest completed CI run

- PR: #2 (keep open; do not merge).
- Tested PR head: `581a4a32ef4a20671734b346d7ff0d4bfd04e1f0`.
- GitHub Actions run: [52119220176](https://github.com/memorababy/JHDSTest/actions/runs/52119220176), completed with failure on 2026-12-27.
- The PR head is newer than its parent `7f430cfe49f273a884f1f3c156e76304e3509064`; no newer head commit was present when checked.

### Measured results (do not treat as a pass)

| Gate | Result |
|---|---:|
| Main cases | 4/30 (26 failed) |
| Holdout cases | 1/20 (19 failed) |
| Mixed HTTP requests | 0/100 fully correct |
| Average latency | 4,585.69 ms |
| p95 latency | 5,849.01 ms |
| Peak server RSS in timed workload report | 553.4 MB |
| Peak RSS in accuracy/holdout phase | 827.0 MB |
| Concurrent isolation | Failed (one or more concurrent HTTP errors) |
| Marker persistence scan | No SQL/task markers found |
| Offline inference | Failed |

Fresh checkout/model LFS checks, dependency installation, notebook syntax check, and Python unit tests passed. Model inference returned malformed JSON and unscoped UPDATE/DELETE actions; workload latency was several times the 1,000 ms ceiling. RAM stayed below 1 GB in this run, but the higher 827 MB phase peak leaves limited headroom.

## Changes prepared for the next validation

- Shortened the system prompt substantially and raised `MODEL_CONTEXT` from 1,024 to 2,048.
- Added per-inference diagnostics containing only system-token count, user-token count, and retained-row count; no task text, SQL, values, or request identifiers are logged.
- Added a regression assertion for the context budget and compact prompt.
- Updated the synthetic-only Colab notebook to construct examples through the production `_model_context` function and vary task phrasing.
- No acceptance fixture, threshold, model response, or benchmark answer was weakened or hardcoded.

## Remaining work

- Run the full PR CI on the next commit and inspect the token/row diagnostics for every test and workload inference.
- Confirm the larger context does not breach the 1 GB RSS limit; measure latency again.
- Improve model accuracy and latency without mocks or answer hardcoding. The current Qwen3 model has not passed any acceptance run.
- Verify the Colab notebook executes end-to-end, not just syntax-checks.
- Continue reading CI logs, correcting real failures, and rerunning until all acceptance gates pass.
- Update this file after each run with its commit, measured results, remaining issues, and next step.
- Keep PR #2 open and unmerged.
