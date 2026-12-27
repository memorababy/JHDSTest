# Handoff

## Latest completed CI

- PR #2 remains open and unmerged.
- Commit `119f7c086cc7286e507e3428311195c93f2be232` workflow [52185085663](https://github.com/memorababy/JHDSTest/actions/runs/52185085663) failed in the fresh-clone/static verification step before tests. The root cause was an invalid multiline Python string in the newly expanded system prompt. Runtime install succeeded. No fake-model or real-model result was produced by that run.
- The previous completed model comparison on `ddad612`: Qwen2.5-Coder at 2 threads scored 15/30 main and 10/20 holdout, 48/100 timed requests correct, peak RSS 839.7 MB; Qwen3 scored 9/30, 8/20, peak RSS 983.2 MB. Qwen2.5-Coder average HTTP latency was 3.18–3.57 seconds by SQL size. Neither candidate met acceptance.
- Qwen3 is still the current bundled default at this point. The Qwen2.5-Coder GGUF was not yet in LFS. A bundling workflow update is prepared to download the pinned Qwen2.5-Coder GGUF and commit it to LFS on the next push. Switch the default only after that bot commit is present and verified in a fresh clone.

## Fixes prepared after 119f7c0

1. Replaced the previous keyword-guessing fake evaluator with the exact oracle-backed file supplied by the user. It maps each of the 30 main and 20 holdout cases by case ID, and drives the 100 mixed-size requests through production `process_request`.
2. Retrieval now filters explicit user IDs in SQL before applying `LIMIT 512`; a regression test inserts 600 newer rows for other users and ensures the older target row is still returned.
3. Fixed the invalid system-prompt literal using a multiline Python string.
4. Retain only the fixed ChatML system prefix in the KV cache; remove request-specific KV tokens and zero stale token IDs after each call. Added unit tests for both normal trim and incomplete-prefix cleanup.
5. Measure prompt tokenization and prompt evaluation separately from generation. Log rows kept, prompt metrics, generation metrics, completion tokens and finish reason.
6. Reduce generation cap to 128 and reject `finish_reason=length` as truncation.
7. Add short generic examples and an A/B prompt-example ablation script, toggling examples without changing the cases or model. CI runs it after the deterministic fake gate.
8. Report main/holdout and per-operation accuracy in the real-model report.
9. Update the model-bundling workflow to fetch the pinned Qwen2.5-Coder Q4_0 GGUF and commit it to Git LFS. The current config remains Qwen3 until the LFS object is committed.

## Next steps

- Push the fixes after the failed CI run is complete; then verify the oracle gate prints 30/30, 20/20 and 100/100.
- Run the prompt-example ablation and full real-model benchmark; report per-operation accuracy, main and holdout scores, 100-request correctness, latency, peak RAM, finish-reason counts, prompt/generation timings, offline and isolation.
- Wait for the model-bundling workflow's bot commit. Verify the Qwen2.5-Coder LFS pointer and binary size/hash on a fresh clone, then switch `MODEL_PATH` and CI checks to Qwen2.5-Coder.
- Re-run full CI after switching the default. Do not claim acceptance unless all targets pass.
- Targets remain unchanged: >=27/30 main, >=18/20 holdout, 100/100 requests <=1,000 ms, peak RAM <1 GB, fresh-clone offline inference, and zero data leaks/persistence.
- Keep PR #2 open; do not merge.
