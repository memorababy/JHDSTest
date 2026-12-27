# Handoff

## Latest completed CI run

- PR #2 remains open and unmerged.
- Commit tested: `b35bc0200f32a4ce4ed0fc7fe5ee15267b0dc0c3`.
- Workflow [52163413710](https://github.com/memorababy/JHDSTest/actions/runs/52163413710) completed with failure. Fresh-clone/LFS checks, notebook syntax, and all Python tests passed.
- The new fake-model acceptance gate failed in its oracle setup with an `IndexError`: the fake model tried to select a stored row for a no-op case whose expected JSON value was `unchanged`. No fake-model accuracy result was produced. The real-model benchmark was correctly skipped.
- The independent Qwen2.5-Coder/Qwen3 comparison still ran because its condition allowed execution after earlier failures; it completed successfully. The same four-way candidate comparison on `ddad612` is recorded below.
- No production acceptance claim is made from this run.

## Latest model comparison (commit ddad612)

- Qwen3 at 2 threads: 9/30 main, 8/20 holdout, 983.2 MB peak RSS, mean generation 4,335 ms.
- Qwen2.5-Coder at 2 threads: 15/30 main, 10/20 holdout, 48/100 timed requests correct, 839.7 MB peak RSS, mean generation 3,420 ms.
- Qwen3 at 4 threads: 9/30 main, 8/20 holdout, 985.9 MB peak RSS, mean generation 4,575 ms.
- Qwen2.5-Coder at 4 threads: 15/30 main, 10/20 holdout, 837.4 MB peak RSS, mean generation 3,636 ms.
- Qwen2.5-Coder at 2 threads average request latency: 1KB 3,568.56 ms (p95 4,522.94); 10KB 3,521.29 ms (p95 4,798.49); 100KB 3,184.25 ms (p95 3,858.80).
- Qwen2.5-Coder 2-thread failure groups: main: wrong database rows 12, missing expected JSON value 8, SQL bytes changed for no-op 4, missing required SQL fragment 2, HTTP 422 1; holdout: wrong database rows 7, missing expected JSON value 6, SQL bytes changed for no-op 2, missing required SQL fragment 1, missing expected index 1; workload: wrong database rows 44, wrong JSON answer 42.
- Qwen3 2-thread failure groups: main: missing expected JSON value 14, missing required SQL fragment 7, wrong database rows 6, HTTP 422 7; holdout: missing expected JSON value 8, wrong database rows 4, HTTP 422 1, missing expected index 1; workload: wrong database rows 37, wrong JSON answer 53, HTTP 422 2.
- Neither candidate meets 27/30 main, 18/20 holdout, 100/100 under 1,000 ms, or the offline-inference acceptance check. Qwen2.5-Coder has better accuracy and lower memory, but is not acceptance-ready.

## Implemented changes

1. JSON summaries include action-specific terms and mutation keys/values.
2. In-memory candidate-row retrieval matches task terms against keys/values, prioritizes explicit user IDs, and sends up to eight candidate rows to the model. The model still selects the action.
3. Action strings have grammar bounds, including a bounded string alternative for multi-type values; the generation budget is 320 tokens. Logs include finish_reason, completion_tokens and rows_kept.
4. Notebook checker and row-aware synthetic training examples are updated.
5. Scoped UPDATE rejects an explicitly empty WHERE clause. The system prompt is under the existing character budget.
6. Enum-backed string fields are explicitly typed and bounded.

## Pending validation

- Correct the fake oracle no-op path and rerun it until it reports 30/30, 20/20 and 100/100.
- The CI model comparison now runs only after all preceding gates pass, avoiding wasted inference on failing commits.
- After fake gate passes, run the real-model benchmark and report full main/holdout accuracy, grouped failures, latency, RAM, offline and isolation results.
- Keep all acceptance targets unchanged. Do not bundle a model until it passes.
- Keep PR #2 open; do not merge.
