"""Configuration, pinned model specifications, and runtime defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass

SCHEMA_VERSION = "1.1.0"

# Pinned model configurations verified against Hugging Face model cards.
EMBEDDING_MODELS = {
    "bge-small-en-v1.5": {
        "repo_id": "Xenova/bge-small-en-v1.5",
        "onnx_file": "onnx/model_quantized.onnx",
        "onnx_data_file": None,
        "tokenizer_file": "tokenizer.json",
        "vector_size": 384,
        "max_tokens": 512,
        "pooling": "cls",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
        "license": "MIT",
        "languages": "English",
    },
    "embeddinggemma-2": {
        "repo_id": "onnx-community/embeddinggemma-2-ONNX",
        "onnx_file": "onnx/model_q4.onnx",
        "onnx_data_file": "onnx/model_q4.onnx_data",
        "tokenizer_file": "tokenizer.json",
        "vector_size": 256,  # MRL truncation from 768d -> 256d + L2 re-norm
        "max_tokens": 2048,
        "pooling": "sentence_embedding",
        "query_prefix": "task: search result | query: ",
        "doc_prefix": "title: none | text: ",
        "license": "Apache-2.0",
        "languages": "100+ languages",
    },
}

LLM_MODEL = {
    "name": "Qwen2.5-Coder-0.5B-Instruct-Q4_0",
    "repo_id": "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
    "gguf_file": "qwen2.5-coder-0.5b-instruct-q4_0.gguf",
    "local_path": "models/llm/qwen2.5-coder-0.5b-instruct-q4_0.gguf",
    "tokenizer_path": "models/llm/tokenizer.json",
    "license": "Apache-2.0",
    "n_ctx": 2048,
    "n_batch": 128,
}

DEFAULT_EMBEDDING_BACKEND = os.environ.get("MEMORY_EMBEDDING_MODEL", "bge-small-en-v1.5")
DEFAULT_CPU_THREADS = min(4, max(1, os.cpu_count() or 4))

# Retrieval tuning constants
RRF_K = 40
CANDIDATE_POOL_PER_SIGNAL = 40
MAX_RETURNED_RESULTS = 50
DEFAULT_RELEVANCE_THRESHOLD = 0.24

# Chunking constants
SHORT_CHUNK_WORDS = 55
WINDOW_WORDS = 55
WINDOW_OVERLAP_WORDS = 20
MIN_SENTENCE_WORDS = 6
MAX_SENTENCE_WORDS = 60


@dataclass(frozen=True)
class RuntimeConfig:
    embedding_backend: str = DEFAULT_EMBEDDING_BACKEND
    cpu_threads: int = DEFAULT_CPU_THREADS
    offline: bool = os.environ.get("MEMORY_OFFLINE", "0") == "1"
    models_cache_dir: str | None = os.environ.get("MEMORY_MODELS_DIR") or None
