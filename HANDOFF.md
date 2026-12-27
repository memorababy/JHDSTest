# Handoff

## Latest CI and status

- PR #2 remains open and unmerged.
- Starting point: `b1adadb24b5cea396325d69c161b8d974b6a4708`.
- CI [52168951936](https://github.com/memorababy/JHDSTest/actions/runs/52168951936) passed all 58 Python tests but failed the previous keyword-guessing fake model at `list-keys`. It did not reach real-model benchmark.
- Earlier model comparison on `ddad612`: Qwen2.5-Coder at 15/30 main, 10/20 holdout, 839.7 MB peak RAM and 3.18–3.57s average HTTP latency at 2 threads; Qwen3 at 9/30, 8/20, 983.2 MB. Neither met targets.
- Qwen2.5-Coder GGUF is not currently in repository LFS; the only bundled LFS asset is Qwen3. The candidate model binary was fetched inside the prior comparison job only. The repository connector cannot upload an LFS object. Do not switch the offline default to an absent model file or claim Qwen2.5 is bundled. It needs an LFS upload before default selection.

## Changes from b1adadb

1. Replaced keyword-guessing fake-model evaluator with the user's explicit per-case oracle actions, including all 30 main, 20 holdout and 100 mixed-size requests.
2. Candidate retrieval now filters explicit user IDs in SQLite SQL before LIMIT 512, rather than selecting the newest 512 globally then filtering in Python. Added a regression test with 600 newer distractor rows and an older target row.
3. Cache now retains only the fixed ChatML system prefix. After generation, request-specific KV tokens are removed and stale token IDs zeroed; next prompt can reuse the prefix.
4. Prompt tokenization and prompt evaluation are measured separately from token generation. Metrics include rows_kept, finish_reason and completion_tokens.
5. Generation cap reduced to 128. finish_reason=length is treated as truncation, not a valid answer.
6. Added generic short examples to the system prompt and operation-type accuracy reporting.
7. Updated Colab fine-tuning base model to Qwen2.5-Coder-0.5B-Instruct. Fine-tuning is still experimental.

## Required validation and next work

- CI must pass the exact oracle fake run: 30/30, 20/20, 100/100. The fake runner stubs only the model; it exercises production process_request and SQL compilation/execution.
- Then run real Qwen3 acceptance and report main/holdout, per-operation accuracy, 100-request correctness, latency and peak RAM.
- Test prompt-cache reuse by confirming system prefix tokens are retained while no user/task/SQL tokens remain in KV state after each call. Verify two consecutive distinct requests.
- Compare 128-token cut-off counts, prompt processing vs generation timings, and example-prompt effect. Keep finish_reason counts in reports.
- Acceptance remains unchanged: >=27/30 main, >=18/20 holdout, 100/100 under 1,000 ms, RAM <1 GB, fresh-clone offline, zero leaks/persistence.
- Qwen2.5-Coder remains preferred candidate based on measured relative accuracy/RAM, but cannot become default until the actual GGUF is uploaded to LFS and offline fresh-clone checks pass.
- Keep PR #2 open; do not merge.
