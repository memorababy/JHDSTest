"""ONNX Runtime CPU embedder supporting bge-small-en-v1.5 (default) and embeddinggemma-2."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
import tokenizers
from huggingface_hub import hf_hub_download

from .config import DEFAULT_CPU_THREADS, DEFAULT_EMBEDDING_BACKEND, EMBEDDING_MODELS


def _download_with_offline_fallback(
    repo_id: str,
    filename: str,
    cache_dir: str | None,
    offline: bool,
) -> str:
    kwargs: dict[str, object] = {"repo_id": repo_id, "filename": filename}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if offline:
        return hf_hub_download(**kwargs, local_files_only=True)  # type: ignore[arg-type]
    try:
        return hf_hub_download(**kwargs, local_files_only=True)  # type: ignore[arg-type]
    except Exception:
        return hf_hub_download(**kwargs)  # type: ignore[arg-type]


class TextEmbedder:
    """Thread-safe CPU-only ONNX text embedder with low RAM footprint."""

    def __init__(
        self,
        backend: str = DEFAULT_EMBEDDING_BACKEND,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        cache_dir: str | None = None,
        offline: bool = False,
    ) -> None:
        if backend not in EMBEDDING_MODELS:
            raise ValueError(f"Unsupported embedding backend: {backend}")
        self.backend = backend
        self.spec = EMBEDDING_MODELS[backend]
        self.vector_size = int(self.spec["vector_size"])
        self.max_tokens = int(self.spec["max_tokens"])

        repo = str(self.spec["repo_id"])
        tok_path = _download_with_offline_fallback(repo, str(self.spec["tokenizer_file"]), cache_dir, offline)
        onnx_path = _download_with_offline_fallback(repo, str(self.spec["onnx_file"]), cache_dir, offline)
        data_file = self.spec.get("onnx_data_file")
        if data_file:
            _download_with_offline_fallback(repo, str(data_file), cache_dir, offline)

        # Ensure tokenizer runs cleanly offline without remote calls
        raw_tok = tokenizers.Tokenizer.from_file(tok_path)
        self._tokenizer = raw_tok.compile()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, cpu_threads)
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            onnx_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._empty_mm = np.zeros((0, 512), dtype=np.float32)
        self._cache_lock = threading.Lock()
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._doc_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def encode_documents(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.vector_size), dtype=np.float32)
        prefix = str(self.spec["doc_prefix"])
        return self._encode_cached(texts, prefix, self._doc_cache, batch_size=batch_size)

    def encode_queries(self, texts: Sequence[str], batch_size: int = 8) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.vector_size), dtype=np.float32)
        prefix = str(self.spec["query_prefix"])
        return self._encode_cached(texts, prefix, self._query_cache, batch_size=batch_size)

    def _encode_cached(
        self,
        texts: Sequence[str],
        prefix: str,
        cache: OrderedDict[str, np.ndarray],
        batch_size: int,
    ) -> np.ndarray:
        keys = [t if t else " " for t in texts]
        results: list[np.ndarray | None] = [None] * len(keys)
        missing_indices: list[int] = []
        missing_inputs: list[str] = []
        with self._cache_lock:
            for idx, k in enumerate(keys):
                cached = cache.get(k)
                if cached is not None:
                    cache.move_to_end(k)
                    results[idx] = cached
                else:
                    missing_indices.append(idx)
                    missing_inputs.append(prefix + k)

        if missing_inputs:
            computed = self._encode(missing_inputs, batch_size=batch_size)
            with self._cache_lock:
                for pos, orig_idx in enumerate(missing_indices):
                    vec = computed[pos]
                    k = keys[orig_idx]
                    cache[k] = vec
                    cache.move_to_end(k)
                    results[orig_idx] = vec
                    if len(cache) > 512:
                        cache.popitem(last=False)

        return np.vstack([r for r in results if r is not None])

    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.vector_size), dtype=np.float32)

        all_vecs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encodings = self._tokenizer.encode_batch(batch)
            truncated_ids = [e.ids[: self.max_tokens] or [0] for e in encodings]
            max_len = max(len(ids) for ids in truncated_ids)
            bsz = len(truncated_ids)

            input_ids = np.zeros((bsz, max_len), dtype=np.int64)
            attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
            for idx, ids in enumerate(truncated_ids):
                n = len(ids)
                input_ids[idx, :n] = ids
                attention_mask[idx, :n] = 1

            if self.backend == "bge-small-en-v1.5":
                token_type_ids = np.zeros((bsz, max_len), dtype=np.int64)
                outputs = self._session.run(
                    None,
                    {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "token_type_ids": token_type_ids,
                    },
                )
                # CLS pooling for BGE v1.5
                vecs = outputs[0][:, 0, :].astype(np.float32)
            else:
                outputs = self._session.run(
                    ["sentence_embedding"],
                    {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "image_features": self._empty_mm,
                        "video_features": self._empty_mm,
                        "audio_features": self._empty_mm,
                    },
                )
                # MRL truncation + mandatory L2 re-normalization
                vecs = outputs[0][:, : self.vector_size].astype(np.float32)

            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            vecs = vecs / norms
            all_vecs.append(vecs)

        return np.vstack(all_vecs)
