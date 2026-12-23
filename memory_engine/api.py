"""Small, headless public API for the associative memory engine.

The database file is the portable memory artifact. Ingest returns its Path,
retrieve returns JSON-serializable search results, and remember performs a
retrieve-before-ingest operation and returns both the path and prior matches.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

from .engine import MemoryEngine

Effort = Literal["medium", "high"]

_DEFAULT_ENGINE: MemoryEngine | None = None


def get_default_engine() -> MemoryEngine:
    """Return the process-wide engine; load heavyweight models only when needed.

    High ingest only hashes and durably queues raw text, so creating the engine
    must not synchronously download or load an embedding model. Call initialize()
    at application startup to warm models for retrieval and background indexing.
    """
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = MemoryEngine()
    return _DEFAULT_ENGINE


def initialize(*, load_llm: bool = True) -> MemoryEngine:
    """Warm the embedding model and, optionally, the local LLM before serving calls.

    Call once when starting a long-lived application. Model startup/download time
    is deliberately outside the per-operation latency measurement.
    """
    engine = get_default_engine()
    engine.preload(load_llm=load_llm)
    return engine


def close() -> None:
    """Close the process-wide engine and release model/database resources."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is not None:
        _DEFAULT_ENGINE.close()
        _DEFAULT_ENGINE = None


def _normalize_effort(effort: str) -> Effort:
    value = str(effort).strip().lower()
    if value not in {"medium", "high"}:
        raise ValueError("effort must be either 'medium' or 'high'")
    return value  # type: ignore[return-value]


def _resolve_data_file(data_file: str | Path | None) -> Path:
    if data_file is None:
        directory = Path.cwd() / "data"
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return directory / f"memory_{stamp}_{uuid.uuid4().hex[:8]}.db"

    path = Path(data_file).expanduser()
    if path.exists() and path.is_dir():
        raise IsADirectoryError(f"data_file must be a SQLite file, not a directory: {path}")
    if not path.suffix:
        path = path.with_suffix(".db")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _load_ok(raw: str, operation: str) -> dict:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{operation} returned invalid JSON") from exc
    if payload.get("status") != "ok":
        raise RuntimeError(payload.get("error", f"{operation} failed"))
    return payload


def ingest(
    text: str,
    data_file: str | Path | None = None,
    effort: Effort = "medium",
) -> Path:
    """Ingest text and return only the SQLite data-file path.

    Medium stores and indexes the text synchronously. High durably queues the
    original text and returns before chunking, extraction, embeddings, graph
    linking and LLM enrichment; those unchanged quality stages run in background.
    Pass an existing data_file to append to that memory; omit it to create a new
    standalone database. High-ingested text becomes searchable as indexing finishes.
    """
    level = _normalize_effort(effort)
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    path = _resolve_data_file(data_file)
    high = level == "high"
    engine = get_default_engine()
    if high:
        # Only hashing + one durable SQLite queue insert is on the API path.
        # Chunking, extraction, embeddings, graph linking and LLM enrichment keep
        # running through the existing pipeline on the background worker.
        payload = _load_ok(
            engine.ingest_fast(text=text, db_path=str(path), effort="high"),
            "ingest",
        )
    else:
        payload = _load_ok(
            engine.ingest(
                text=text,
                db_path=str(path),
                enrich=False,
                async_enrich=False,
            ),
            "ingest",
        )
    if payload.get("db_path") is None or not path.exists():
        raise RuntimeError("ingest did not create the requested data file")
    return path


def retrieve(
    data_file: str | Path,
    text: str,
    top_k: int | None = 10,
) -> dict:
    """Retrieve memories from a required SQLite data file using the unified ranker.

    The search combines word/BM25, trigram, chunk and fact vectors, entity matches,
    graph traversal and local-LLM reranking when the LLM is installed and available.
    top_k is a maximum result count; None uses the relevance threshold.
    """
    if data_file is None:
        raise TypeError("retrieve requires both data_file and text")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if top_k is not None and (isinstance(top_k, bool) or int(top_k) <= 0):
        raise ValueError("top_k must be a positive integer or None")

    path = Path(data_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"memory data file does not exist: {path}")

    started = time.perf_counter()
    engine = get_default_engine()
    engine.resume_ingest_jobs(str(path))
    payload = _load_ok(
        engine.retrieve(
            text=text,
            db_path=str(path),
            top_k=int(top_k) if top_k is not None else None,
        ),
        "retrieve",
    )
    return {
        "status": "ok",
        "data_file": str(path),
        "results": payload.get("results", []),
        "llm_reranked": bool(payload.get("llm_reranked", False)),
        "took_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def remember(
    text: str,
    data_file: str | Path | None = None,
    effort: Effort = "medium",
    top_k: int | None = 10,
) -> dict:
    """Retrieve from an existing file, then ingest text, returning JSON results.

    With no data_file, a new memory database is created and the initial results
    array is empty. With an existing file, retrieval always happens before ingest
    so the incoming text cannot retrieve itself.
    """
    level = _normalize_effort(effort)
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if top_k is not None and (isinstance(top_k, bool) or int(top_k) <= 0):
        raise ValueError("top_k must be a positive integer or None")

    path = _resolve_data_file(data_file)
    high = level == "high"
    engine = get_default_engine()
    if high:
        # Wrapped preserves retrieve-before-ingest semantics. Wait only for
        # earlier queued writes so their old memories are searchable; the new
        # High-ingest payload itself is queued and returned immediately.
        results = []
        llm_reranked = False
        if path.is_file():
            engine.resume_ingest_jobs(str(path))
            if not engine.wait_for_ingest_jobs(str(path), timeout=300.0):
                raise RuntimeError("previous High-ingest jobs did not finish successfully")
            prior = _load_ok(
                engine.retrieve(
                    text=text,
                    db_path=str(path),
                    top_k=int(top_k) if top_k is not None else None,
                ),
                "remember/retrieve",
            )
            results = prior.get("results", [])
            llm_reranked = bool(prior.get("llm_reranked", False))
        payload = _load_ok(
            engine.ingest_fast(text=text, db_path=str(path), effort="high"),
            "remember/ingest",
        )
    else:
        payload = _load_ok(
            engine.remember(
                text=text,
                db_path=str(path),
                top_k=int(top_k) if top_k is not None else None,
                enrich=False,
                async_enrich=False,
            ),
            "remember",
        )
        results = payload.get("results", [])
        llm_reranked = bool(payload.get("llm_reranked", False))
    return {
        "status": "ok",
        "data_file": str(path),
        "effort": level,
        "results": results,
        "llm_reranked": llm_reranked,
        "took_ms": round(float(payload.get("took_ms", 0.0)), 2),
    }


def stats(data_file: str | Path) -> dict:
    """Return database counts and the engine's current process RSS."""
    import psutil

    path = Path(data_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"memory data file does not exist: {path}")
    engine = get_default_engine()
    engine.resume_ingest_jobs(str(path))
    payload = _load_ok(engine.stats(str(path)), "stats")
    payload["data_file"] = str(path)
    payload["process_rss_mb"] = round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    return payload


def wrapped(
    text: str,
    data_file: str | Path | None = None,
    effort: Effort = "medium",
    top_k: int | None = 10,
) -> dict:
    """Alias for remember(): retrieve prior matches, ingest the new text, and return JSON."""
    return remember(text=text, data_file=data_file, effort=effort, top_k=top_k)
