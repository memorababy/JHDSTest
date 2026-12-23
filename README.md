# Associative Memory Engine

A lightweight, offline-capable, single-file SQLite associative long-term memory system for AI agents.

## Repository Layout

```text
.
├── memory_engine/          # Python memory engine package and CLI
├── src/                    # React + TypeScript web workbench
│   ├── components/          # Recall, ingest, inspector, and navigation UI
│   └── utils/               # API client and display/data formatters
├── tests/
│   ├── python/              # Memory engine tests
│   └── frontend/            # TypeScript API and formatter tests
├── benchmarks/              # Reproducible performance/recall benchmarks
├── .github/workflows/       # CI and manual fine-tuning workflows
├── server.ts                # Express API host and Python worker launcher
├── index.html               # Vite application entry document
└── requirements.txt         # Pinned Python dependencies
```

## Architecture & Pinned Stack

- **Runtime**: Python 3.11 (single long-lived local process so models load once in RAM)
- **Database**: Single `.db` file per memory via SQLite (`sqlite3` + WAL checkpointing on every write)
  - `fts_words`: SQLite FTS5 (`unicode61`) for BM25 keyword retrieval
  - `fts_trigram`: SQLite FTS5 (`trigram`) for partial words & typo tolerance
  - `vec_chunks`: `sqlite-vec==0.1.6` (`vec0`, cosine distance)
  - Graph tables: `entities`, `entity_terms`, `mentions`, `links`, `facts`, `sources`, `chunks`, `meta`
- **Embeddings**:
  - Default: `Xenova/bge-small-en-v1.5` (`onnx/model_quantized.onnx`, INT8, 384d, MIT License) via `onnxruntime==1.32.0` + `tokenizers==1.0.0`
  - Optional: `onnx-community/embeddinggemma-2-ONNX` (`onnx/model_q4.onnx`, MRL 256d, Apache-2.0 License)
- **Local LLM**: `LiquidAI/LFM2.5-350M-GGUF` (`LFM2.5-350M-QAD-Q4_0.gguf`, LFM Open License v1.0) via `llama-cpp-python==0.3.38`, `temperature=0.0`, forced JSON schema grammar

## Embedding Model Benchmark & Trade-Off

Per project instructions, we benchmarked **EmbeddingGemma 2** (`onnx-community/embeddinggemma-2-ONNX`, `model_q4.onnx`) vs **`bge-small-en-v1.5`** (`Xenova/bge-small-en-v1.5`, `model_quantized.onnx`) on a 4-core CPU:

| Metric | `embeddinggemma-2` (q4 ONNX) | `bge-small-en-v1.5` (q8 ONNX) |
|---|---:|---:|
| Single 50-word embed latency | 85.48 ms | **7.96 ms** |
| Embedder RSS alone | 517.5 MB | **221.3 MB** |
| Combined RSS (+ LFM2.5-350M) | 908.2 MB | **605.4 MB** |
| Languages | 100+ languages | English only |

`embeddinggemma-2` alone consumes 85.48 ms to embed 50 words—leaving too little budget inside the 100 ms fast-retrieve p95 target—and puts combined RAM at 908 MB before loading SQLite indexes. Switching the default backend to `bge-small-en-v1.5` keeps peak RAM well under 1 GB and fast retrieve well under 100 ms, with the trade-off that it is English-only. `embeddinggemma-2` remains supported via `MEMORY_EMBEDDING_MODEL=embeddinggemma-2`.

## Measured Benchmarks (4-Core CPU, `bge-small-en-v1.5`)

- **Models loaded RSS** (Embedder + LFM2.5-350M): **579.91 MB**
- **Peak RSS with 10,065 chunks + full retrieval**: **637.46 MB** (< 1 GB limit)
- **Fast retrieve (<= 50 words, 10,000 chunks)**:
  - p50: **13.02 ms**
  - p95: **24.35 ms** (<= 100 ms target)
  - p99: **26.36 ms**
- **Fast retrieve (> 120 words, 10,000 chunks)**: p95 **83.66 ms**
- **50 hidden facts among 10,000 noisy chunks** (35 paraphrases + 15 two-hop entity links): **50/50 (100.0% Recall@10)**
- **100,000-chunk fast retrieve** (flat `vec0` scan): p50 **546.24 ms**, p95 **601.38 ms**, RSS **768.24 MB**
- **JSON Schema validation**: **0 failures (100% pass)**

## Python Usage

```python
from memory_engine import MemoryEngine

mem = MemoryEngine()

# 1. Remember (retrieves related memories first, then ingests)
res1 = mem.remember("my friend Sara has a dog called Milo, he ate her shoe lol", db_path="memory.db")

# 2. Fast retrieve (<= 100 ms, no LLM)
res2 = mem.retrieve("Whose pet chewed footwear?", db_path="memory.db", mode="fast")

# 3. Deep retrieve (LFM2.5-350M ranks top 20 candidates & connects possibilities)
res3 = mem.retrieve("What happened to Sara's shoe?", db_path="memory.db", mode="deep")

# 4. Deferred enrichment (when ingest(..., enrich=False))
mem.ingest("Jordan plays basketball in Chicago.", db_path="memory.db", enrich=False)
mem.enrich("memory.db")
```

## CLI Usage

```bash
PYTHONPATH=. python -m memory_engine.cli ingest "Sara has a dog called Milo." --db memory.db
PYTHONPATH=. python -m memory_engine.cli retrieve "Whose dog is Milo?" --db memory.db --mode fast
PYTHONPATH=. python -m memory_engine.cli remember "Milo loves peanut butter." --db memory.db
```

## Running Tests, Benchmarks & Web Workbench

```bash
# Python unit, schema, byte-for-byte, fuzz, and LLM tests
PYTHONPATH=. python -m pytest -v tests/python/

# TypeScript API and formatter tests
npm run test:frontend

# Type-check and build the web workbench
npm run lint
npm run build

# Full 10k & 100k benchmarks
PYTHONPATH=. python benchmarks/run_benchmarks.py

# Web workbench on port 3000
npm run dev
```
