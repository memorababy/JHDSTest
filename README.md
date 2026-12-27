# Stateless SQL Memory API

A local-model SQL memory service. Each request supplies its current SQL file and a task; the service returns the caller's SQL file and a JSON result. The server does not retain memory between requests. To continue a memory, the caller sends the latest returned SQL file with the next request.

## Data handling

- The HTTP server does not persist request SQL or JSON to disk, a durable database, or application logs. llama-cpp-python imports diskcache as a runtime dependency, but this API never creates a disk-cache instance; only the fixed system prompt remains in the model KV cache.
- SQLite requests are processed in a throwaway `:memory:` connection. ATTACH/DETACH, PRAGMA, virtual tables, extension loading, and file functions are denied. The connection closes before the response is sent.
- The model receives the task and a bounded schema-only summary. Application code does not extract keywords from the task or rank database rows; read/list/count actions select rows after inference. The original SQL bytes are retained separately and returned unchanged when no change is needed.
- The model emits compact structured actions only (insert/update/delete/read/list/count/none and schema changes), never SQL text or a JSON result. Application code compiles SQL and builds JSON from in-memory database rows. Application code validates identifiers, quotes scalar values, requires scoped memory mutations, compiles SQL, rejects placeholders, and executes it in the same isolated in-memory SQLite connection before the response.
- Responses stream `memory.sql` and `memory.json` as binary multipart attachments without base64 expansion or temporary files.
- After each inference, the model KV cache is reset; task, schema and generated tokens are not retained between requests. HTTP responses use `Cache-Control: no-store`.
- The server loads the local model once at startup. There are no hosted inference APIs or model downloads at runtime.

## Model

**Qwen2.5-Coder-0.5B Q4_0**, Apache-2.0, GGUF weights: 428,970,080 bytes. The GGUF file carries the model tokenizer; prompt sizing uses llama.cpp tokenization directly, avoiding a duplicate tokenizer asset and parser in memory. Model source: [ggml-org/Qwen3-0.6B-GGUF](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF).

| Candidate | Quantized size | License | SQL/coding fit | Evidence |
|---|---:|---|---|---|
| Qwen2.5-Coder-0.5B-Instruct Q4_0 | 428,730,240 bytes | Apache-2.0 | Code-specialized | Legacy full-result protocol only; compact-action 2/4-thread comparison pending |
| SmolLM2-360M-Instruct Q8_0 | 386 MB | Apache-2.0 | Small general instruction model | Removed from the current comparison; prior full-result comparison was not competitive |
| Qwen3-0.6B Q4_0 | 428,970,080 bytes | Apache-2.0 | Newer instruction-following and coding/reasoning | Retained pending compact-action comparison; 1,024-token full-result run was 4/30 main and 4/20 holdout |
| Qwen2.5-1.5B-Instruct Q2_K | 753 MB | Apache-2.0 | Larger general model, aggressively quantized | More compute/RAM; Q4_0 weights alone exceed 1 GB |

Model cards: [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF), [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF), [Qwen3](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF), [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF).

The default inference thread count is 2; set `MODEL_THREADS=4` to compare 4 threads. The model reports per-request schema-context tokens, prompt tokens, completion tokens, finish reason and context/prompt/generation timings without logging task or SQL text. The 1,000 ms and 1 GB requirements are acceptance tests, not claims. CI runs 30 fixed SQL cases plus 20 held-out cases and 100 mixed insert/update/delete/read HTTP requests split across 1 KB, 10 KB and 100 KB SQL files. The benchmark checks each returned SQL state and JSON answer, scans SQL and task markers for persistence, probes a subsequent clean request for prior-request state, and reports concurrent wrong edits separately from cross-request data leaks. CI compares Qwen2.5-Coder-0.5B and Qwen3 under the compact-action protocol at 2 and 4 inference threads.

## Fresh clone and setup

Requirements: Python 3.11+, Git LFS, a C/C++ compiler, CMake and Ninja.

```bash
git lfs install
git clone https://github.com/memorababy/JHDSTest.git
cd JHDSTest
git lfs pull
python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/install_runtime.sh
```

The installer detects AVX, AVX2, FMA and F16C separately, disables AVX-512, and compiles llama.cpp from source for the current CPU. It does not use prebuilt llama.cpp wheels. Setup requires package access. After setup and model checkout, inference runs from local files; CI blocks outbound socket connections during the inference benchmark.

## CLI

```bash
stateless-memory --sql ./current-memory.sql --task "Remember that user u17 prefers dark mode" --sql-out ./next-memory.sql --json-out ./result.json --dialect sqlite
```

The CLI deliberately writes output files: by default memory.sql and memory.json in the current directory, overridable with --sql-out and --json-out. The no-persistence guarantee applies to HTTP request handling, not CLI output files. Set MEMORY_MODEL_PATH to evaluate a different local GGUF.

## HTTP server

```bash
uvicorn memory_engine.server:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

```bash
curl --fail-with-body -X POST http://127.0.0.1:8000/memory \
  -H 'Content-Type: application/sql' \
  -H 'X-SQL-Dialect: sqlite' \
  -H 'X-Memory-Task: Remember that user u17 prefers dark mode' \
  --data-binary @current-memory.sql --output response.multipart
```

The multipart response contains `memory.sql` and `memory.json`; extract both with a MIME-aware parser.

## Tests and benchmark

```bash
python -m pytest -v tests/python/
python benchmarks/run_model_eval.py
```

The benchmark reports SQL-state and JSON correctness, holdout accuracy, 100-request average/p95/slowest latency by size, process peak RSS, CPU model/core count, a real request/response, separate concurrent wrong-edit and data-leak counts, measured fresh-checkout/offline-inference checks, and SQL/task marker scans across the repository, temporary directories and logs.

Alternative-model results are written to `model-comparison.json`. A synthetic-only LoRA/QLoRA Colab workflow is provided at [`benchmarks/colab_lora_finetune.ipynb`](benchmarks/colab_lora_finetune.ipynb); it generates training examples in a separate namespace and does not load the 50 acceptance cases.
