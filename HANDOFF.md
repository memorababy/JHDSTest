# Handoff

## Latest completed model and CI state

- PR #2 remains open and unmerged.
- The model-bundling workflow on commit `11c5b099b1448cb8d7df6bc5c1ddd33508828b64` completed successfully and pushed bot commit `0993671f113f8cf28658da3ed6a4b6d4ae340994`.
- Qwen2.5-Coder GGUF is now present as a Git LFS pointer at `models/llm/qwen2.5-coder-0.5b-instruct-q4_0.gguf`, size 428,730,240 bytes, SHA-256 `9739055e046d62a937e5b7879012209ef40ebea8a1569a96028de491f3f091d5`. Qwen3 remains bundled as comparison model.
- The CI run for commit `11c5b099` is still validating the preceding code changes. It started from before the bot LFS commit, so it may only see the older branch snapshot. Do not push the default-model switch until that run completes/fails.
- Previous comparison on `ddad612`: Qwen2.5-Coder at 2 threads scored 15/30 main, 10/20 holdout, 48/100 timed requests correct, peak RSS 839.7 MB, average HTTP latency 3.18–3.57 seconds. Qwen3 scored 9/30, 8/20, peak RSS 983.2 MB. Neither passed.
- Earlier CI [52185085663](https://github.com/memorababy/JHDSTest/actions/runs/52185085663) failed before tests due to a malformed multiline prompt string. Commit `11c5b099` fixes it.

## Implemented from b1adadb

1. Exact per-case oracle fake evaluator replaces keyword guessing.
2. Candidate retrieval filters explicit user IDs in SQL before the 512-row limit; test places target row behind 600 newer distractors.
3. System prompt is shortened below the 900-character budget and retains short generic examples. The no-examples ablation variant now removes the example block using actual newline delimiters.
4. ChatML prefix generation now uses actual newline characters matching llama-cpp-python's formatter byte-for-byte; a unit test verifies this before prefix-only KV caching is enabled. Request-specific KV tokens and stale token IDs are cleared.
5. Prompt tokenization/evaluation are measured separately from generation. Logs include rows_kept, completion_tokens and finish_reason.
6. Generation cap is 128; `finish_reason=length` is treated as truncation.
7. Prompt-example A/B script compares identical main/holdout cases with and without examples.
8. Accuracy report groups main and holdout results by operation type.
9. Qwen2.5-Coder Q4_0 is now bundled in LFS; Qwen3 remains bundled for model comparison.

## Pending

- Complete CI for `11c5b099`; confirm Python tests, 30/30 + 20/20 + 100/100 fake gate, prompt ablation and real-model benchmark.
- Switch default `MODEL_PATH` to Qwen2.5-Coder and update fresh-clone CI model verification to check both LFS files and the Qwen2.5 SHA-256. The model file is now present and verified; default switch is included in the next commit.
- Run a fresh-clone CI against the new default, then report main/holdout, per-operation accuracy, 100-request correctness, latency, peak RAM, prompt/generation timing and finish_reason counts.
- Acceptance remains unchanged: >=27/30 main, >=18/20 holdout, 100/100 requests <=1,000 ms, peak RAM <1 GB, fresh-clone offline inference, zero leaks/persistence.
- Keep PR #2 open; do not merge.
