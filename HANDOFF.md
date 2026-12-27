# Handoff

## Latest completed CI run

- PR #2 remains open and unmerged.
- Commit tested: `22a6d02ed6c936813a1d1e437fb9149a1a997cb8`.
- Workflow [52150649714](https://github.com/memorababy/JHDSTest/actions/runs/52150649714) completed with failure: notebook syntax checker required legacy action names, so SQL transport/pytest and main real-model benchmark were skipped.
- The model-comparison step still ran. Qwen3 at one tested configuration scored 8/30 (26.67%); the second candidate scored 13/30 (43.33%). Both remain below 27/30. The log contains no complete main/holdout report for the full benchmark.
- A separate comparison sub-run reported 52/100 timed requests correct, 816.7 MB peak RSS, average latency approximately 3 seconds per request, and zero data leaks; isolation still had two wrong edits. Another run peaked at 967 MB, so the <1 GB margin is narrow. Timed requests did not meet the 1,000 ms limit. Offline inference was not established.
- The latest full accuracy report visible in the job log was 8/30 main (22 failed). Completion-token metrics averaged 33.7, with 2 length stops and 151 stop completions in that sub-run. Mean generation time was 3,622 ms. Do not treat this as a passing acceptance run.

## Changes in progress from 22a6d02

1. Build action-specific JSON summaries: `added column source`, `deleted duplicate rows`, and `deleted row`; include mutation keys and values.
2. Restore bounded candidate-row retrieval from the in-memory SQLite database. Match task terms against keys and values, prioritize the explicitly requested user_id, and pass up to eight candidates to the model. The model still chooses the action.
3. Add explicit maxLength to action string fields. Multi-type values use anyOf with a bounded string alternative. Increase generation budget to 320 tokens so two inserts can fit; continue logging finish_reason, completion_tokens and rows_kept.
4. Fix notebook syntax checker vocabulary and update synthetic notebook examples to include task-ranked rows.
5. Add regression tests for semantic candidate retrieval, JSON summaries and grammar limits.

## Still required before considering this work complete

- Add and run the deterministic fake-correct-model CI acceptance pass across all 30 main, 20 holdout and 100 workload requests; require 100%, and run it before real-model inference.
- Run pytest, SQL transport and file-isolation tests, then the full real-model benchmark.
- Report main and holdout scores, grouped failures, latency per SQL size, peak RAM, offline and isolation results.
- Recheck 2 vs 4 threads and model comparison after row retrieval and the larger generation budget. Do not change the 27/30, 18/20, 100/100 under 1,000 ms, <1 GB RAM or privacy targets.
- Keep PR #2 open; do not merge.
