# Handoff

## Latest completed CI run

- PR #2 remains open and unmerged.
- Commit tested: `6e29a50c2eb8d31da6a2f84b0838ae3d927e66ce`.
- Workflow: [52136404369](https://github.com/memorababy/JHDSTest/actions/runs/52136404369), failed 2026-12-27.
- Runner: AMD EPYC 9V74 80-Core Processor, 4 logical CPUs / 2 physical cores; model threads 4.
- Fresh checkout/LFS, runtime installation, no-persistent-SQL-storage checks, notebook syntax, and Python unit tests passed.
- Main Qwen3 benchmark failed: 4/30 main, 4/20 holdout, 0/100 timed requests correct, ~7.44–7.52 s mean per size, 974.6 MB peak RSS.
- The 100-request latency target also failed by a wide margin. Concurrent isolation had 2 HTTP errors; zero wrong edits and zero cross-request leaks were observed. The sequential probe returned HTTP 422. SQL/task marker scans found no persistence. Offline inference could not be established because requests failed.
- Model logs showed 297 system tokens and 112–454 user-payload tokens. The earlier run did not record finish_reason or completion_tokens, so the 128-token cap could not be directly confirmed. The repeated JSON parser errors strongly indicate output truncation.

## Failure groups from run 52136404369

Messages are grouped by common error class; variable JSON character offsets and row contents are deliberately omitted. Counts are failure messages, not unique test cases.

### Main suite (30 cases; 4 passed, 26 failed; 33 failure messages)

| Error message | Count |
|---|---:|
| Malformed/truncated JSON: unterminated string | 12 |
| Wrong database rows | 7 |
| Missing expected JSON value | 3 |
| Missing required SQL fragment | 3 |
| Malformed JSON: expecting value | 2 |
| SQL bytes changed for no-op | 2 |
| SQL failed in in-memory SQLite | 2 |
| Invalid SQL identifier in structured action | 1 |
| Malformed JSON: expecting property name | 1 |

### Holdout suite (20 cases; 4 passed, 16 failed; 18 failure messages)

| Error message | Count |
|---|---:|
| Malformed/truncated JSON: unterminated string | 10 |
| Wrong database rows | 4 |
| Missing expected JSON value | 3 |
| SQL failed in in-memory SQLite | 1 |

### 100-request workload (0 passed, 100 failed; 101 failure messages)

| Error message | Count |
|---|---:|
| Malformed/truncated JSON: unterminated string | 88 |
| Malformed JSON: expecting property name | 5 |
| Malformed JSON: expecting value | 4 |
| Malformed JSON: expecting comma delimiter | 2 |
| Wrong database rows | 1 |
| Wrong JSON answer | 1 |

No raw task, SQL, or row values are included in these groups.

## Changes prepared for the next commit

1. **Compact model output:** the grammar now contains only `actions`; `json_result`, `value.maxLength`, and `summary.maxLength` are removed. The model emits one or two compact actions.
2. **Database-derived result:** Python builds JSON for read/list/count/none and mutation outcomes using the throwaway SQLite database. The model no longer emits prose or long summaries.
3. **No code-side task interpretation:** `_model_context(db)` exposes schema and row counts only. It no longer tokenizes task words, ranks rows, or puts row values in the prompt.
4. **Output budget:** `MODEL_MAX_TOKENS=64`; `finish_reason` and `completion_tokens` are recorded on every inference.
5. **Stage telemetry:** context-build time, schema-context tokens, prompt-processing time, system/user token counts, generation time, completion tokens, finish reason and thread count are logged as numeric-only metrics. No task or SQL text is emitted.
6. **CPU thread tuning:** default is 2 threads; CI compares Qwen3 and Qwen2.5-Coder at both 2 and 4 threads on the same suite.
7. **Benchmark privacy:** benchmark output no longer includes task text, SQL attachments, expected answer values, or database row contents. It groups sanitized failure messages by count.
8. **Colab notebook:** synthetic examples use production `_model_context(db)`, train compact actions only, vary task phrasing, and cover read/list/count/none, mutations and schema actions.

## Next step

- Commit and push the prepared changes; run the full PR workflow.
- Inspect per-request `finish_reason`, `completion_tokens`, stage timings and failure groups.
- Compare Qwen3 and Qwen2.5-Coder at 2 and 4 threads. Bundle the better model only after the measured comparison and LFS checksum are verified.
- If the 64-token cap is still hit, inspect the action grammar and completion counts before raising it. Do not restore model-generated JSON result prose.
- Keep the 30/20 accuracy, 100-request latency/correctness, 1 GB RAM, offline and isolation targets unchanged.
- After CI completes, update this file with the commit, measured outcomes, outstanding issues and next step. Keep PR #2 open; do not merge.
