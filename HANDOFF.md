# Handoff

## Current state

- PR #2 remains open and unmerged. Do not merge it.
- Branch: `chore/organize-project-structure`.
- Baseline CI run [52271299849](https://github.com/memorababy/JHDSTest/actions/runs/52271299849) completed with failure before the fake or real-model benchmark stages. Fresh-clone/LFS/offline-storage checks and notebook syntax passed. Python tests: 63 passed, 1 failed. The sole failure was the new 100 KB retrieval regression fixture asserting exactly 100,000 bytes; the comment-padding calculation produced 100,001 bytes. The test did not reach its retrieval assertions. Fake-model acceptance, prompt ablation, model accuracy, latency, and RAM were skipped.
- Earlier valid model comparison (not this CI run): Qwen2.5-Coder at 2 threads scored 15/30 main, 10/20 holdout, and 48/100 timed requests; peak RSS 839.7 MB. Qwen3 at 2 threads scored 9/30, 8/20, peak RSS 983.2 MB. Neither meets acceptance. Earlier Qwen2.5-Coder 2-thread client latency means were 3568.56 ms (1 KB), 3521.29 ms (10 KB), and 3184.25 ms (100 KB), with p95 4522.94, 4798.49, and 3858.80 ms respectively. These are historical comparison numbers, not results for the latest prompt.
- Default bundled model remains Qwen2.5-Coder 0.5B Q4_0 at `models/llm/qwen2.5-coder-0.5b-instruct-q4_0.gguf` (428,730,240 bytes; SHA-256 `9739055e046d62a937e5b7879012209ef40ebea8a1569a96028de491f3f091d5`). Qwen3 remains for comparison.

## Changes after the baseline

1. Corrected the fixed ChatML prefix token count to call llama.cpp tokenization with `add_bos=True, special=True`, matching the ChatML handler. This prevents the retained KV-cache prefix from extending into request-specific tokens.
2. Added a real-GGUF integration test. It computes the prefix with the actual loaded model tokenizer, checks context capacity for task tokens, at least 128 row tokens, generation and safety margin, performs a real inference, and asserts the post-request token/KV state contains only the fixed prefix.
3. Replaced rule-like prompt examples with four independent natural-language input to exact JSON action examples (insert, read, delete, count). The examples use synthetic account identifiers and are not copied from acceptance fixtures.
4. Replaced the test's arbitrary prompt-character ceiling with a real-model token-budget assertion that reserves room for retrieved rows, generation and safety margin.
5. Fixed the 100 KB regression fixture padding arithmetic; the previous extra byte came from a two-byte escaped newline suffix.
6. Prompt telemetry now classifies every tokenization/evaluation call before the first sampling step as prompt processing and separates subsequent generation time.
7. Updated the Colab notebook to import the production `SYSTEM_PROMPT`, use the production `_model_context(db, task)` retrieval/context builder, serialize the same task/dialect/context payload, and budget training sequences against `MODEL_CONTEXT - MODEL_MAX_TOKENS - 32`. Its Hugging Face tokenizer is for training only; the bundled GGUF tokenizer remains authoritative for live inference.
8. Existing real-model report emits accuracy grouped by operation type, main and holdout totals, 100-request correctness and latency by SQL size, peak server RSS, prompt processing/tokenization/evaluation time, generation time, finish reasons, isolation and offline checks.

## Current validation status

The changes above have been committed but have not yet passed a fresh CI run. In particular, the real-model cache-retention test, fake-model oracle, prompt ablation and updated real-model benchmark still require CI validation. Do not describe the latest prompt or model as passing.

## Acceptance criteria — unchanged

- At least 27/30 main cases and 18/20 holdout cases.
- All 100 timed requests correct, each no slower than 1,000 ms.
- Peak server RAM below 1 GB.
- Fresh clone runs offline with bundled open-weight GGUF; no model download at inference.
- No user/request data retained in database, file, cache, or logs; concurrent requests isolated.
- Original SQL bytes preserved and changes appended.
- Keep the PR open and unmerged; do not weaken acceptance thresholds.

## Colab run instructions

1. Open `benchmarks/colab_lora_finetune.ipynb` from the PR branch in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or better), then **Runtime → Run all**.
3. The notebook clones `chore/organize-project-structure`, imports the live prompt and context builder, generates synthetic-only training data, and trains the QLoRA adapter.
4. Let the merge/export cells finish. The GGUF is written to `/content/jhdstest-lora-q4_0.gguf`.
5. The final cell runs `scripts/install_runtime.sh` and `benchmarks/run_model_eval.py` against that GGUF. Keep all acceptance thresholds unchanged; do not replace the bundled model unless every gate passes.

## Next validation

- Run the full CI workflow after these changes. Confirm the real-model cache test actually performs inference and that the prefix token IDs and KV cache contain no request-specific suffix.
- Confirm the 100 KB regression reaches and passes its row-retrieval assertions.
- Require fake oracle results of 30/30 main, 20/20 holdout and 100/100 synthetic timed requests.
- Report real-model main/holdout accuracy and per-operation breakdown; 100/100 correctness; 1/10/100 KB average, p95 and max latency; peak RSS; prompt processing/tokenization/evaluation and generation timing; finish reasons; isolation and offline results.
- If the model remains below target, keep the prompt examples and schema/context contract stable while iterating; do not weaken targets or merge.


## Run history update — 2026-12-28

- CI run [52275638211](https://github.com/memorababy/JHDSTest/actions/runs/52275638211) on commit `0aa6991` completed with failure: 64 passed, 1 failed. The failing 100 KB SQL retrieval fixture encoded literal backslash-n sequences in the schema, INSERT terminator and padding comment, so SQLite raised `unrecognized token: "\\"` before retrieval assertions. The real-GGUF fixed-prefix cache test passed. Fresh-clone/LFS integrity, offline-storage scan, CLI help and notebook syntax passed. Fake-model acceptance, prompt ablation and real-model benchmarking were skipped.
- Corrected the fixture to use actual newline characters and `padding - 3`; retained the exact 100,000-byte assertion and retrieval oracle. Expanded prompt examples from four to six: insert, update, read, list, delete and count. Each example uses the live task/dialect/`sql_context.candidate_rows` shape with synthetic account data. Added regression assertions for update, list and candidate rows.
- Changes are committed on the PR branch; no benchmark result is available yet for the expanded prompt. The new full CI run must validate the fixture and model token budget before accuracy, latency or RAM can be reported.

## Real-model CI results — run 52288793258 — 2026-12-28

- Run: [52288793258](https://github.com/memorababy/JHDSTest/actions/runs/52288793258), commit `6569222`, Qwen2.5-Coder 0.5B Instruct Q4_0, 2 model threads. Overall workflow **failed** because the real-model benchmark step exited 1 after producing its report. The report artifact is `stateless-memory-model-benchmark` (artifact ID `18048631055`).
- Step outcomes: checkout + LFS **PASS**; Python 3.11 setup **PASS**; runtime/test dependency install **PASS**; fresh checkout/LFS/offline-storage verification **PASS**; Colab notebook syntax **PASS**; Python unit tests **PASS (66 passed, 3.02 s)**; deterministic fake-model acceptance (50 cases/100 requests) **PASS**; prompt-example ablation **PASS**; real-model accuracy/timing/isolation/offline benchmark **FAIL**; Qwen2.5-Coder vs Qwen3 comparison **SKIPPED**; benchmark artifact upload **PASS**; post-job Python setup **SKIPPED**; post-job checkout **PASS**; complete job **PASS** (cleanup status only; workflow conclusion remains failure).
- Real model: main **20/30 (66.7%)**; holdout **16/20 (80.0%)**; timed workload **75/100 correct**, 25 failed. All 100 requests were **not** under 1,000 ms.
- Client-observed localhost HTTP round-trip latency (request transfer, in-memory SQL execution/context extraction, inference, validation and streamed response):
  | SQL size | Requests | Average | p95 | Max |
  | --- | ---: | ---: | ---: | ---: |
  | 1 KB | 34 | 1,248.76 ms | 1,429.61 ms | 1,438.76 ms |
  | 10 KB | 33 | 1,264.49 ms | 1,443.37 ms | 1,502.01 ms |
  | 100 KB | 33 | 1,244.46 ms | 1,430.95 ms | 1,436.02 ms |
- Peak server RSS: **855.1 MB** (below the 1 GB limit); RSS after requests: **841.3 MB**.
- Average rows per inference event: **0.935 retrieved**, **0.935 kept** (153 inference metric records; no retrieved rows were trimmed in the aggregate).
- Accuracy by operation (passed/cases, main + holdout combined):
  | Operation | Main | Holdout | Combined |
  | --- | ---: | ---: | ---: |
  | insert | 4/10 | 5/5 | 9/15 |
  | update | 3/3 | 3/3 | 6/6 |
  | delete | 1/1 | 1/1 | 2/2 |
  | delete_duplicates | 0/1 | 0/1 | 0/2 |
  | read | 6/6 | 3/3 | 9/9 |
  | list | 0/2 | 1/2 | 1/4 |
  | count | 0/1 | 0/1 | 0/2 |
  | none | 4/4 | 2/2 | 6/6 |
  | schema | 2/2 | 1/2 | 3/4 |
- Prompt ablation (same model and same 30 main/20 holdout cases; examples toggle only):
  | Prompt | Main | Holdout |
  | --- | ---: | ---: |
  | Without generic examples | 6/30 (20.0%) | 7/20 (35.0%) |
  | With six generic examples | 20/30 (66.7%) | 16/20 (80.0%) |
  With examples, mean generation time was 568.061 ms versus 1,540.071 ms without examples; mean prompt processing was 524.632 ms versus 423.856 ms. Ablation row means were 0.82 retrieved and 0.82 kept in both variants.
- Isolation and statelessness checks passed: simultaneous requests isolated, zero wrong edits/data leaks/HTTP errors, and marker scan found no persisted SQL/task marker. Fresh checkout inference completed with outbound network blocked except loopback.
- Acceptance assessment: peak RSS and isolation/offline gates passed. Main, holdout and timed correctness/latency gates **did not pass**. Keep PR #2 open and unmerged; do not weaken thresholds.

