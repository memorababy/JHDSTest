# Handoff

## Latest completed CI run

- PR #2 remains open and unmerged.
- Commit tested: `ddad6127481b2e57781cc7dec29a20abffbc109f`.
- Workflow [52157719449](https://github.com/memorababy/JHDSTest/actions/runs/52157719449) completed with failure. Fresh-clone/LFS checks and notebook syntax passed. Python tests failed, so the main real-model benchmark was skipped; the independent four-way model comparison completed.
- Qwen3 at 2 threads: 9/30 main, 8/20 holdout, 983.2 MB peak RSS, mean generation 4,335 ms.
- Qwen2.5-Coder at 2 threads: 15/30 main, 10/20 holdout, 48/100 timed requests correct, 839.7 MB peak RSS, mean generation 3,420 ms.
- Qwen3 at 4 threads: 9/30 main, 8/20 holdout, 985.9 MB peak RSS, mean generation 4,575 ms.
- Qwen2.5-Coder at 4 threads: 15/30 main, 10/20 holdout, 837.4 MB peak RSS, mean generation 3,636 ms.
- Best candidate (Qwen2.5-Coder, 2 threads) average request latency: 1KB 3,568.56 ms (p95 4,522.94); 10KB 3,521.29 ms (p95 4,798.49); 100KB 3,184.25 ms (p95 3,858.80). No size met the 1,000 ms target.
- Qwen2.5-Coder 2-thread failure groups: main: wrong database rows 12, missing expected JSON value 8, SQL bytes changed for no-op 4, missing required SQL fragment 2, HTTP 422 1; holdout: wrong database rows 7, missing expected JSON value 6, SQL bytes changed for no-op 2, missing required SQL fragment 1, missing expected index 1; 100-request workload: wrong database rows 44, wrong JSON answer 42. Counts are failure messages, not unique cases.
- Qwen3 2-thread failure groups: main: missing expected JSON value 14, missing required SQL fragment 7, wrong database rows 6, HTTP 422 7; holdout: missing expected JSON value 8, wrong database rows 4, HTTP 422 1, missing expected index 1; workload: wrong database rows 37, wrong JSON answer 53, HTTP 422 2.
- Qwen2.5-Coder 2-thread concurrent isolation passed with zero wrong edits, leaks or HTTP errors. Qwen3 peak memory was close to the 1 GB ceiling. Neither candidate meets acceptance thresholds.

## Changes from 22a6d02 through ddad612

1. JSON summaries include the required action-specific words and mutation keys/values.
2. In-memory candidate-row retrieval matches task terms against keys/values, prioritizes explicit user IDs, and passes up to eight candidates to the model. The model still chooses the action.
3. Action string fields have explicit grammar bounds, including a bounded string alternative for multi-type values. Generation budget is 320 tokens; metrics include finish_reason, completion_tokens and rows_kept.
4. Notebook checker now checks compact action vocabulary; notebook examples use task-ranked rows.
5. Regression tests cover summaries, semantic retrieval and grammar limits.

## Latest fixes pending CI

- Fix explicit empty UPDATE WHERE handling so the scoped-WHERE safety test passes.
- Shorten system prompt to keep it within the 900-character budget.
- Bound enum-backed string fields as well as ordinary string fields.
- Recognize both `user u17` and `user_id u17` in row retrieval.
- Add `benchmarks/run_fake_model_eval.py`, an oracle-backed fake model that exercises all 30 main, 20 holdout and 100 workload requests through `process_request`; CI runs it before real-model inference and requires 100%.

## Next steps

- Run the deterministic fake-model gate; require 30/30, 20/20 and 100/100.
- Run pytest, SQL transport/file-isolation tests, then the full real-model benchmark.
- Keep 27/30 main, 18/20 holdout, 100/100 under 1,000 ms, peak RAM <1 GB, offline inference, and zero leaks/persistence unchanged.
- Do not bundle a model until it passes the full acceptance suite.
- Keep PR #2 open; do not merge.
