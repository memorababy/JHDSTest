# Handoff

## Latest completed CI run

- PR: #2; keep open and do not merge.
- Commit tested: `5f83204ec173c5629ec0f4e724f72e17f2376c93`.
- Workflow: [52130605940](https://github.com/memorababy/JHDSTest/actions/runs/52130605940), completed with failure on 2026-12-27.
- Runner: Intel Xeon Platinum 8573C, 4 logical CPUs / 2 physical cores, model threads 4.
- Setup, fresh GitHub checkout/LFS, no-persistent-storage checks, notebook syntax check, and all Python tests passed.

### Qwen3-0.6B Q4_0 at 2,048 context

| Gate | Result |
|---|---:|
| Main cases | 4/30 |
| Holdout cases | 4/20 |
| Mixed 100 requests | 0/100 correct |
| Average latency by 1/10/100 KB | 8,141 / 8,166 / 8,126 ms |
| p95 latency by 1/10/100 KB | 9,081 / 9,055 / 8,945 ms |
| Peak server RSS | 1,086.8 MB (fails 1 GB) |
| Concurrent isolation | Failed; 2 HTTP errors, no cross-request marker leak |
| Sequential no-persistence probe | Failed due HTTP 422 |
| Marker persistence scan | No SQL/task markers found |
| Fresh checkout / outbound network blocked | Passed |
| Inference without external network | Failed |

The larger context materially worsened latency and exceeded the RAM cap. Do not retain 2,048 as the default.

### Same-run alternative model comparison

| Model | Main | Holdout | Average latency | Peak RAM | Concurrent isolation | Mixed requests |
|---|---:|---:|---:|---:|---|---:|
| Qwen2.5-Coder-0.5B Q4_0 | 8/30 | 4/20 | 2,984–3,033 ms | 832.1 MB | Pass | 0/100 |
| SmolLM2-360M Q8_0 | 0/30 | 0/20 | 5,552–5,616 ms | 589.9 MB | Fail | 0/100 |

Qwen2.5-Coder is the best measured candidate so far, but still fails accuracy, latency, and the 100-request correctness gate. It is not bundled as the production model.

## Changes in commit 5f83204

- Shortened the system prompt.
- Raised context to 2,048 (now measured to be an unacceptable RAM/latency trade-off).
- Added numeric-only token/row diagnostics in the model code. The benchmark did not print the captured server lines into CI logs, so the requested per-case diagnostics were not visible in this run.
- Added a context budget regression test.
- The notebook import was adjusted, but inspection found the example builder still did not call production `_model_context`; that fix is prepared for the next commit.

## Prepared next changes (not yet pushed)

- Revert `MODEL_CONTEXT` to 1,024 while keeping the shorter prompt; use the next CI run's per-inference metrics to establish how many rows actually survive.
- Print captured numeric-only `MODEL_CONTEXT_METRICS` lines from the benchmark so every inference's system tokens, user tokens, and retained rows are visible in CI.
- Correct the Colab data builder to create a throwaway SQLite DB and call production `_model_context(db, task)`; vary task phrasing with meaning-preserving variants.
- Correct stale README model comparison figures.
- No acceptance cases, scoring thresholds, expected answers, or model outputs are weakened or hardcoded.

## Remaining work / next step

1. Commit the prepared benchmark diagnostics, real-context notebook fix, 1,024 context reversion, README corrections, and this handoff update.
2. Run the full PR CI; inspect all per-inference token/row diagnostics, accuracy, 100 request correctness/latency, RAM, offline inference, and isolation.
3. If rows are being cut, tune prompt length/context in measured increments without exceeding RAM; do not return to 2,048 without a passing memory/latency measurement.
4. Improve/fine-tune the real bundled open-weight model. Current best comparison candidate is Qwen2.5-Coder-0.5B, but 8/30 and 4/20 are far below target.
5. Resolve the measured CPU latency gap (current best is ~3.0 seconds on 4 logical / 2 physical Xeon cores; target is 1 second) without assuming GPU hardware or inventing performance claims.
6. Run CI again after each material change and update this file with commit, results, remaining issues, and next step.
7. Update the PR description and README after final verified results. Keep PR #2 open and unmerged.
