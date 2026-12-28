# Handoff

## Latest CI state before this change

- PR #2 remains open and unmerged.
- Current branch head before this patch: `b7331b22551d7d2c27d6b8c9ed261062cd6f5ba6`.
- The latest workflow [52186381126](https://github.com/memorababy/JHDSTest/actions/runs/52186381126) failed in the Python tests: 62 passed, one failed. The only failure was `test_model_context_budget_leaves_room_for_rows_and_generation`: the system prompt was 908 characters, eight over the 900-character limit. The fake-model gate, prompt A/B and real-model benchmark were skipped.
- The Qwen2.5-Coder 0.5B Q4_0 model is the configured default and is bundled in LFS at `models/llm/qwen2.5-coder-0.5b-instruct-q4_0.gguf` (428,730,240 bytes; SHA-256 `9739055e046d62a937e5b7879012209ef40ebea8a1569a96028de491f3f091d5`). Qwen3 remains bundled for comparison.
- Previous valid model comparison remains: Qwen2.5-Coder at 2 threads 15/30 main, 10/20 holdout, 48/100 timed requests correct, peak RSS 839.7 MB; Qwen3 at 2 threads 9/30, 8/20, peak RSS 983.2 MB. Neither meets acceptance.

## Changes in this patch

1. Replace the fake-model evaluator with the supplied explicit action oracle for every main, holdout and 100-request case. It no longer guesses actions from task keywords.
2. Trim the system prompt by eight characters to restore the 900-character budget without removing examples.
3. Add a 100 KB end-to-end SQL regression: 600 newer distractor-user rows precede the requested user's older row; assert SQL-side user filtering returns that row to the model before the 512-row cap.
4. Restrict model comparison to successful preceding CI gates.

## Existing implementation verified from branch

- Candidate retrieval uses `WHERE lower(user_id) IN (...)` before `ORDER BY ... LIMIT 512`, then ranks matching rows and logs `rows_kept`.
- Fixed system-prefix KV tokens are retained between requests; request-specific tokens are evicted, so user task/context data is not retained in the prefix cache.
- Prompt processing (tokenization and first prompt evaluation) is measured separately from generation.
- The generation limit is 128 tokens and `finish_reason=length` is treated as truncation.
- The prompt includes generic action examples, with an A/B ablation step in CI.
- The default model is Qwen2.5-Coder, selected as the better accuracy/RAM candidate, not as a passing model.

## Next validation

- Confirm all Python tests, including the 100 KB retrieval regression.
- Require fake evaluator output of 30/30 main, 20/20 holdout and 100/100 timed requests before any real-model benchmark.
- Report real-model accuracy by operation type, main and holdout totals, 100-request correctness, latency by SQL size, peak RAM, prompt/generation timing, finish reasons, isolation and offline results.
- Keep acceptance unchanged: >=27/30 main, >=18/20 holdout, all 100 requests correct and <=1,000 ms, peak RAM <1 GB, fresh-clone offline inference, zero leaks and no persistent request data.
- Do not merge PR #2.
