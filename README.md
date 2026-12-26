# Stateless SQL Memory API

A local-model service that accepts one SQL file and one task, then returns a SQL file and JSON result. The service has no server-side memory database: send the returned SQL file with the next request to continue that memory.

## Runtime contract

- The Qwen2.5-Coder-0.5B-Instruct Q4_0 GGUF and tokenizer are bundled in `models/llm/`.
- Model loading happens once at server startup. Inference uses llama.cpp; there are no hosted inference APIs or runtime model downloads.
- Request bodies, generated SQL, and JSON are held in process memory. The server does not write request data to a database, cache, temporary file, or application log.
- Responses contain `memory.sql` and `memory.json` as attachments in one `multipart/mixed` response.
- When no SQL change is needed, the original SQL bytes are returned unchanged.
- New SQL is appended, parsed, and restricted to supported statement types. UPDATE, DELETE, INSERT, and DDL are appended as SQL statements; the service does not execute them.
- Each request is isolated. The caller owns the returned SQL file and must supply it on the next request.
- The HTTP server disables access logging and sends `Cache-Control: no-store`.

The project does **not** claim a universal 1,000 ms latency or sub-1 GB whole-process memory guarantee. Those are hardware- and input-dependent and must be checked using the benchmark on the intended deployment machine. The model context and SQL request limits are bounded.

## Requirements

- Python 3.11+
- Git LFS
- A C/C++ toolchain, CMake and Ninja to compile llama.cpp for the current CPU

## Fresh clone and setup

```bash
git lfs install
git clone https://github.com/memorababy/JHDSTest.git
cd JHDSTest
git lfs pull
python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/install_runtime.sh
```

The installer detects AVX2 and builds llama.cpp from source for the machine. It avoids prebuilt llama.cpp wheels that may contain unsupported CPU instructions. Setup requires package access. After setup and model checkout, inference is local and can run with outbound internet disabled:

```bash
env -u HF_TOKEN -u HUGGINGFACE_HUB_TOKEN \
  python -c "from memory_engine.llm import LocalMemoryModel; m=LocalMemoryModel(); print('local model loaded'); m.close()"
```

For a strict offline test, disable network access at the operating-system/container level after setup; this project does not attempt any runtime downloads.

## CLI

```bash
stateless-memory \
  --sql ./current-memory.sql \
  --task "Remember that user u17 prefers dark mode" \
  --sql-out ./next-memory.sql \
  --json-out ./result.json \
  --dialect sqlite
```

The CLI writes the two requested output files. The no-disk-storage guarantee applies to the HTTP server's handling of request data; the CLI deliberately writes its output files to the paths supplied by the caller.

## HTTP server

```bash
uvicorn memory_engine.server:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Example request:

```bash
curl --fail-with-body -X POST http://127.0.0.1:8000/memory \
  -H 'Content-Type: application/sql' \
  -H 'X-SQL-Dialect: sqlite' \
  -H 'X-Memory-Task: Remember that user u17 prefers dark mode' \
  --data-binary @current-memory.sql \
  --output response.multipart
```

The response is multipart and contains `memory.sql` and `memory.json`. Use a MIME-aware multipart parser to extract the parts; do not treat the entire multipart body as a SQL file.

## Tests and benchmark

```bash
python -m pytest -v tests/python/
python benchmarks/run_model_eval.py
```

The benchmark loads the real local model, runs the task cases, exercises the HTTP path, and reports timing and process memory for the machine where it runs. A benchmark result is valid only for its recorded model files, CPU, RAM, request sizes, and runtime build. It does not prove internet transit latency.

## Model

Qwen2.5-Coder-0.5B-Instruct, quantized to GGUF Q4_0. Model card and license: [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct). The repository's model files are tracked with Git LFS.
