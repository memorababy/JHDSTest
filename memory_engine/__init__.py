"""Lightweight Associative AI Memory Engine."""

from __future__ import annotations

from .config import RuntimeConfig
from .engine import MemoryEngine

__all__ = [
    "MemoryEngine",
    "RuntimeConfig",
    "ingest",
    "enrich",
    "retrieve",
    "remember",
    "get_default_engine",
]

_DEFAULT_ENGINE: MemoryEngine | None = None


def get_default_engine() -> MemoryEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = MemoryEngine()
    return _DEFAULT_ENGINE


def ingest(text: str, db_path: str | None = None, enrich: bool = True) -> str:
    return get_default_engine().ingest(text=text, db_path=db_path, enrich=enrich)


def enrich(db_path: str, limit: int | None = None) -> str:
    return get_default_engine().enrich(db_path=db_path, limit=limit)


def retrieve(
    text: str,
    db_path: str | None,
    top_k: int | None = None,
    mode: str = "fast",
) -> str:
    return get_default_engine().retrieve(text=text, db_path=db_path, top_k=top_k, mode=mode)


def remember(
    text: str,
    db_path: str | None = None,
    top_k: int | None = None,
    mode: str = "fast",
    enrich: bool = True,
) -> str:
    return get_default_engine().remember(
        text=text, db_path=db_path, top_k=top_k, mode=mode, enrich=enrich
    )
