# Associative Memory Engine

A headless, local-first memory store for AI applications. It stores original text, builds lexical and vector indexes, extracts structured facts and entity relationships, and retrieves relevant memories from a caller-supplied SQLite file.

There is no web UI, Node server, React app, or frontend build. The primary interface is a small Python API and CLI.

## Public API

~~~python
from memory_engine import initialize, ingest, retrieve, wrapped, stats, close

# Call once when starting a long-lived application. Warm models before timing.
initialize(load_llm=True)

# Create a new standalone memory file. Ingest returns only its Path.
memory_file = ingest(
    "My friend Sara has a dog called Milo. Milo ate her favourite shoe.",
    effort="high",  # "medium" or "high"
)

# Retrieve requires BOTH the memory file and the query text.
result = retrieve(
    data_file=memory_file,
    text="What happened to Sara's footwear?",
    top_k=10,       # any positive integer; None uses the relevance threshold
)

# Wrapped / remember: retrieve prior matches first, then ingest the new text.
updated = wrapped(
    text="Sara bought Milo a new toy.",
    data_file=memory_file,
    effort="medium",
    top_k=5,
)

print(result["results"])
print(stats(memory_file))
close()
~~~

### Ingest effort

| Effort | Synchronous work | Background work |
|---|---|---|
| medium | Preserve source, chunk it, build word/trigram indexes and chunk embeddings | None |
| high | Hash the input and durably append one SQLite ingest-queue row | The unchanged full pipeline: chunking, lexical indexes, embeddings, deterministic facts/entities/links, then optional local-LLM enrichment |

High effort returns the data-file path as soon as the original text is durably queued. The text becomes searchable as the background indexer completes; check stats(data_file)["pending_ingest_jobs"] to see queued indexing work and pending_chunks for later LLM enrichment. The queue lives inside the SQLite file, so unfinished work can resume after a process restart. A long-lived library process is recommended. The one-shot CLI explicitly waits for indexing before it exits.

Omit data_file to create a new database. Pass an existing .db path to append to it. Exact duplicate source text increments its seen count instead of creating another source record.

### Retrieve

retrieve(data_file, text, top_k=10) has one retrieval mode. It requires an existing SQLite data file and query text. Candidate retrieval combines:

1. SQLite FTS5 word matching with BM25 ranking.
2. Trigram matching for partial words and spelling variation.
3. Semantic similarity over chunk and fact embeddings.
4. Entity and alias matches.
5. Two-hop entity-graph traversal.
6. A short-query fallback that asks the local LLM for related terms only when a multiword query produces no candidates.
7. A bounded local-LLM rerank over the strongest five candidates, when the local LLM is installed and available.

**Latency behavior:** retrieval returns the deterministic hybrid ranking first. A single background worker then performs the optional LLM query expansion or candidate reranking and upgrades the cached result. The first call therefore reports `llm_reranked: false`; a later identical call can return the LLM-refined cache with `llm_reranked: true`. The queue is bounded to four in-flight follow-ups so a burst of unique queries cannot create unbounded work. LLM refinement is best-effort and does not delay the initial result.

The deterministic ranker remains available when the optional LLM cannot load. The LLM only reorders retrieved candidates or supplies search expansion terms; it does not create new memory facts during retrieval. `top_k` is a maximum, not a request to pad with weak matches. `None` returns results above the configured relevance threshold.

### Wrapped / remember

wrapped(text, data_file=None, effort="medium", top_k=10) is an alias for remember(). When a file already exists, retrieval always occurs before ingestion, so the incoming text cannot retrieve itself. With no file, a new memory database is created and the initial results list is empty.

## CLI

Install the package and dependencies, then run:

~~~bash
# Create a Medium-effort memory file; prints only its path.
python -m memory_engine.cli ingest "Sara has a dog called Milo." --effort medium

# Append High-effort information to an existing file.
python -m memory_engine.cli ingest "Milo likes tennis balls." \
  --data-file data/sara.db --effort high

# Retrieve from an explicit file.
python -m memory_engine.cli retrieve data/sara.db "What does Milo like?" --top-k 10

# Retrieve first, then append; prints the JSON result.
python -m memory_engine.cli remember "Sara bought Milo a new toy." \
  --data-file data/sara.db --effort high --top-k 5

# Inspect counts and process RSS.
python -m memory_engine.cli stats data/sara.db
~~~

Install:

~~~bash
python -m pip install -r requirements.txt
# or install as a package:
python -m pip install '.[llm]'
~~~

For library use, keep one MemoryEngine process alive so ONNX and local LLM models remain loaded. Warm models before timing requests with initialize(load_llm=True).

## Data layout

Each memory is a portable SQLite database file. Tables include:

- sources: byte-for-byte original text, deduplication hash and source timestamp.
- chunks: offsets into original source text.
- facts: atomic extracted statements and update status.
- entities, entity_terms, mentions, links: the associative entity graph.
- fts_words, fts_trigram: lexical indexes.
- vec_chunks, vec_facts: disk-backed sqlite-vec vector indexes.
- fact_vectors: compatibility storage for fact embeddings.

Older database files with the previous fact_vectors-only layout get a bounded first-batch migration on initial retrieval. Remaining legacy fact vectors are migrated during a High-effort enrichment pass; new files index fact vectors directly at ingest.

Vector lookups query the SQLite vector tables directly; the engine no longer copies every chunk and fact embedding into a full in-memory NumPy matrix for each database. This materially reduces RAM growth as memory files get larger. Vector lookup is still an exact KNN scan with the current sqlite-vec index, so CPU time may grow with corpus size; this implementation does not promise constant-time search for arbitrarily large files.

## Models and RAM

- Default embedding backend: Xenova/bge-small-en-v1.5, 384-dimensional ONNX vectors.
- Optional alternative embedding backend: onnx-community/embeddinggemma-2-ONNX.
- Local rerank/enrichment model: LiquidAI/LFM2.5-350M-GGUF through llama-cpp-python.

One long-lived engine process shares its loaded model memory across all data files it opens. The file's vectors are stored on disk, not copied into a per-file RAM matrix. Actual process RSS still includes the ONNX model, optional LLM, SQLite page cache, query buffers, and in-flight work. Measure it on the target machine with stats(data_file)["process_rss_mb"] or the benchmark scripts. Earlier measurements from the previous in-memory-index implementation reported roughly 580 MB for loaded models, but that is a historical reference, not a measured result for this disk-backed revision. A strict under-1-GB guarantee has not yet been established for every workload or concurrent request pattern.

## Performance and accuracy expectations

The API warms models separately from per-operation timing when initialize() is called. Cold model downloads/loads are not included in warm latency figures.

The requested latency goals are treated as targets to measure, not guarantees:

- Medium ingest: synchronous indexing; latency scales with text length.
- High ingest: the API return path only hashes and durably queues the original text. The full deterministic extraction, entity/graph linking and embedding pipeline runs asynchronously without dropping stages. The under-300-ms API-return goal is measured separately from background indexing completion; hardware and SQLite storage still affect it.
- Retrieve: the target is under 1,000 ms on measured workloads. The current exact vector scan cannot guarantee that for arbitrary database sizes, particularly millions of chunks.
- Wrapped: includes both retrieve and ingest, so its time is their combined work.

A million-token input cannot realistically be guaranteed below one second on a general CPU: tokenization, chunking, model inference/embedding, and SQLite writes all process input-dependent work. Very large imports should be batched. The benchmark reports p50/p95/p99 latency, Recall@10, schema failures and process RSS instead of declaring targets met without measurements.

## Tests and benchmarks

~~~bash
# Unit, extraction, graph, update, API contract and fuzz tests
PYTHONPATH=. python -m pytest -v tests/python/

# Existing retrieval latency, Recall@10 and 10k/100k corpus benchmark
PYTHONPATH=. python benchmarks/run_benchmarks.py

# Full input-size benchmark: 10k, 100k and 1m tokenizer tokens, both efforts
# Disable optional LLM enrichment; benchmark measures the durable API return path,
# then separately waits for full indexing before checking retrieval quality.
PYTHONPATH=. python benchmarks/run_scale_benchmarks.py --tokens 10000 100000 1000000 --efforts medium high --skip-warm-llm --disable-background-llm
~~~

The API tests cover Medium/High ingest, required file + query retrieval, top-k limits, wrapped retrieve-before-ingest behavior, LLM reranking and RSS reporting. The retrieval benchmark measures Recall@10, p50/p95/p99 latency and RSS on 10k/100k-item corpora. CI runs the scale benchmark at 10k, 100k and 1m exact tokenizer tokens in both effort modes. For High, it records the API return latency separately, waits for the durable queue to drain, and then checks retrieval results so speed cannot be achieved by skipping indexing. Optional LLM enrichment is disabled only for that throughput pass; separate tests cover the enrichment and reranking paths. Run it on the hardware and model configuration you intend to deploy; latency and RAM numbers are not portable across CPUs.
