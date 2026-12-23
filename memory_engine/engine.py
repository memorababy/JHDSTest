"""Core Associative Memory Engine implementing ingest, enrich, retrieve, and remember."""

from __future__ import annotations

import json
import math
import queue
import re
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from sqlite_vec import serialize_float32

from .config import (
    CANDIDATE_POOL_PER_SIGNAL,
    DEFAULT_RELEVANCE_THRESHOLD,
    EMBEDDING_MODELS,
    MAX_RETURNED_RESULTS,
    RRF_K,
    RuntimeConfig,
)
from .db import (
    VALID_ENTITY_TYPES,
    checkpoint_db,
    get_db_stats,
    get_meta,
    open_db,
    parse_aliases,
    transaction,
    utc_now_iso,
)
from .embedder import TextEmbedder
from .extractor import (
    decompose_chunk_intelligently,
    detect_document_subject,
    detect_query_intents,
    extract_conversational_cues,
    fact_utility_adjustment,
    select_focused_answer,
)
from .llm import LocalLLM
from .text_utils import (
    build_fts_trigram_query,
    build_fts_typo_trigram_query,
    build_fts_word_query,
    chunk_text,
    compute_context_signature,
    content_hash,
    content_tokens,
    extract_query_ngrams,
    is_valid_entity_name,
    normalize_search_text,
    split_query_chunks,
    tokenize_words,
)

_MUTABLE_RELATIONS = frozenset({
    "lives_in",
    "works_at",
    "role_is",
    "age_is",
    "birthday_is",
    "favorite_game_is",
    "favorite_book_is",
    "favorite_food_is",
    "uses_database",
})

_SIGNAL_WEIGHTS = {
    "vector": 1.65,
    "entity": 1.25,
    "word": 1.05,
    "link": 1.15,
    "trigram": 0.55,
}

# Max theoretical RRF sum when a chunk ranks #1 in top signals
_MAX_RRF_NORM = sum(w / (RRF_K + 1) for w in _SIGNAL_WEIGHTS.values())

# Generic conversational verbs/time/filler words that should carry less weight than topic-specific words
_GENERIC_QUERY_WORDS = frozenset({
    "about", "after", "again", "almost", "already", "also", "always", "another",
    "anyone", "anything", "around", "back", "because", "before", "being", "better",
    "called", "could", "current", "currently", "details", "earlier", "even", "every",
    "everything", "feel", "felt", "find", "first", "former", "found", "getting",
    "give", "going", "good", "great", "happened", "have", "having", "help", "here",
    "keep", "know", "last", "later", "like", "little", "long", "look", "looking",
    "made", "make", "making", "many", "maybe", "memory", "memories", "might", "more",
    "most", "much", "need", "never", "new", "next", "note", "notes", "often", "old",
    "only", "other", "part", "past", "people", "person", "place", "please", "previous",
    "previously", "prior", "really", "recall", "recent", "recently", "remember",
    "remembering", "review", "right", "said", "same", "scratch", "several", "should",
    "show", "since", "small", "some", "something", "sometimes", "soon", "start",
    "started", "starting", "still", "story", "stuff", "such", "sure", "take", "tell",
    "than", "that", "their", "them", "then", "there", "these", "they", "thing",
    "things", "think", "thinking", "this", "those", "time", "today", "told",
    "tomorrow", "trying", "used", "usually", "very", "want", "wanted", "wanting",
    "well", "went", "were", "what", "when", "where", "which", "while", "will",
    "with", "would", "year", "years", "yesterday",
})

# Zero-latency concept synonym lookup (<0.05ms) replacing 2-second LLM query expansion
_LOCAL_CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "mobile": ("phone", "cellphone", "smartphone", "telephone", "calls"),
    "cell": ("phone", "mobile", "smartphone", "cellular"),
    "cellphone": ("phone", "mobile", "smartphone"),
    "smartphone": ("phone", "mobile", "cellphone"),
    "telephone": ("phone", "calls", "mobile"),
    "footwear": ("shoe", "shoes", "boots", "sneakers"),
    "sneakers": ("shoe", "shoes", "footwear"),
    "hobby": ("piano", "guitar", "music", "instrument", "learning", "creative"),
    "musical": ("piano", "guitar", "music", "chords", "keyboard", "instrument"),
    "instrument": ("piano", "guitar", "violin", "cello", "keyboard", "music"),
    "mistake": ("error", "miscalculation", "miscalculated", "wrong", "fault", "bug"),
    "error": ("mistake", "fault", "bug", "failure"),
    "automobile": ("car", "vehicle", "driving", "truck"),
    "car": ("vehicle", "automobile", "driving"),
    "pet": ("dog", "cat", "puppy", "kitten", "bird", "animal"),
    "dog": ("pet", "puppy", "hound", "greyhound", "retriever"),
    "cat": ("pet", "kitten", "feline"),
    "job": ("work", "company", "role", "engineer", "career", "employer"),
    "employer": ("company", "work", "job", "labs"),
    "residence": ("live", "lives", "city", "house", "apartment", "home"),
}


class _VectorIndex:
    """Disk-backed sqlite-vec search adapter; avoids a corpus-sized RAM copy."""

    def __init__(self, conn: sqlite3.Connection, dim: int) -> None:
        self.conn = conn
        self.dim = dim
        self.fact_vec_by_stmt: dict[str, np.ndarray] = {}

    def search_chunks(self, q_vecs: np.ndarray, top_k: int) -> tuple[dict[int, float], dict[int, int]]:
        sim_map: dict[int, float] = {}
        cue_map: dict[int, int] = {}
        if len(q_vecs) == 0:
            return sim_map, cue_map
        k = max(1, int(top_k))
        for cue_idx, q_vec in enumerate(q_vecs):
            rows = self.conn.execute(
                """
                SELECT chunk_id, distance
                FROM vec_chunks
                WHERE embedding MATCH ? AND k = ?
                ORDER BY distance
                """,
                (serialize_float32(np.asarray(q_vec, dtype=np.float32).tolist()), k),
            ).fetchall()
            for row in rows:
                chunk_id = int(row["chunk_id"])
                similarity = 1.0 - float(row["distance"])
                if chunk_id not in sim_map or similarity > sim_map[chunk_id]:
                    sim_map[chunk_id] = similarity
                    cue_map[chunk_id] = cue_idx
        return sim_map, cue_map

    def search_facts(self, q_vecs: np.ndarray, top_k: int) -> dict[int, float]:
        chunk_best: dict[int, float] = {}
        if len(q_vecs) == 0:
            return chunk_best
        k = max(1, int(top_k) * 2)
        for q_vec in q_vecs:
            rows = self.conn.execute(
                """
                SELECT chunk_id, distance
                FROM vec_facts
                WHERE embedding MATCH ? AND k = ?
                ORDER BY distance
                """,
                (serialize_float32(np.asarray(q_vec, dtype=np.float32).tolist()), k),
            ).fetchall()
            for row in rows:
                chunk_id = int(row["chunk_id"])
                similarity = 1.0 - float(row["distance"])
                if chunk_id not in chunk_best or similarity > chunk_best[chunk_id]:
                    chunk_best[chunk_id] = similarity
        return chunk_best


def _json_dumps(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


def _error_response(message: str, db_path: str | None, started: float) -> str:
    return _json_dumps({
        "status": "error",
        "error": message,
        "db_path": db_path,
        "took_ms": round((time.perf_counter() - started) * 1000.0, 2),
    })


class MemoryEngine:
    """Long-lived associative memory process keeping models loaded once in RAM."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig()
        self._lock = threading.RLock()
        self._embedders: dict[str, TextEmbedder] = {}
        self._llm: LocalLLM | None = None
        self._llm_lock = threading.Lock()
        self._conns: dict[str, sqlite3.Connection] = {}
        self._vec_indexes: dict[str, _VectorIndex] = {}
        self._db_versions: dict[str, int] = {}
        self._retrieve_cache: OrderedDict[tuple[Any, ...], list[dict[str, Any]]] = OrderedDict()
        self._retrieve_llm_cache: set[tuple[Any, ...]] = set()
        self._llm_followup_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._llm_followup_thread: threading.Thread | None = None
        self._llm_followup_lock = threading.Lock()
        self._llm_followup_inflight: set[tuple[Any, ...]] = set()
        self._bg_queue: queue.Queue[str | None] = queue.Queue()
        self._bg_queued_dbs: set[str] = set()
        self._bg_lock = threading.Lock()
        self._bg_thread: threading.Thread | None = None
        self._index_queue: queue.Queue[str | None] = queue.Queue()
        self._index_queue_lock = threading.Lock()
        self._index_queued_dbs: set[str] = set()
        self._index_thread: threading.Thread | None = None
        self._index_worker_engine: MemoryEngine | None = None
        self._closed = False

    def _bump_db_version(self, resolved_db: str) -> None:
        self._db_versions[resolved_db] = self._db_versions.get(resolved_db, 0) + 1
        self._vec_indexes.pop(resolved_db, None)
        stale_keys = [
            k for k in self._retrieve_cache
            if isinstance(k[0], tuple) and k[0] and k[0][0] == resolved_db
        ]
        for k in stale_keys:
            self._retrieve_cache.pop(k, None)
            self._retrieve_llm_cache.discard(k)

    def _backfill_vec_facts(self, conn: sqlite3.Connection, limit: int = 2000) -> int:
        """Copy one bounded batch of legacy fact vectors into the disk-backed vec0 index."""
        rows = conn.execute(
            """
            SELECT fv.fact_id, f.chunk_id, fv.embedding
            FROM fact_vectors fv
            JOIN facts f ON f.id = fv.fact_id
            LEFT JOIN vec_facts vf ON vf.fact_id = fv.fact_id
            WHERE vf.fact_id IS NULL
              AND COALESCE(f.status, 'active') = 'active'
            ORDER BY fv.fact_id
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
        if not rows:
            return 0
        with transaction(conn):
            conn.executemany(
                "INSERT OR IGNORE INTO vec_facts(fact_id, embedding, chunk_id) VALUES (?, ?, ?)",
                [
                    (int(row["fact_id"]), row["embedding"], int(row["chunk_id"]))
                    for row in rows
                ],
            )
        return len(rows)

    def _get_vec_index(
        self,
        conn: sqlite3.Connection,
        resolved_db: str,
        embedder: TextEmbedder,
    ) -> _VectorIndex:
        idx = self._vec_indexes.get(resolved_db)
        if idx is not None:
            return idx

        # Migrate a small first batch inline so existing memory files remain useful
        # immediately. Queue the rest for background indexing instead of loading the
        # entire legacy fact-vector corpus into RAM or delaying the first retrieval.
        self._backfill_vec_facts(conn, limit=2000)

        v_idx = _VectorIndex(conn, embedder.vector_size)
        self._vec_indexes[resolved_db] = v_idx
        return v_idx

    def _get_embedder(self, backend: str | None = None) -> TextEmbedder:
        name = backend or self.config.embedding_backend
        if name not in self._embedders:
            self._embedders[name] = TextEmbedder(
                backend=name,
                cpu_threads=self.config.cpu_threads,
                cache_dir=self.config.models_cache_dir,
                offline=self.config.offline,
            )
        return self._embedders[name]

    def _get_llm(self) -> LocalLLM:
        with self._llm_lock:
            if self._llm is None:
                self._llm = LocalLLM(
                    cpu_threads=self.config.cpu_threads,
                    cache_dir=self.config.models_cache_dir,
                    offline=self.config.offline,
                )
            return self._llm

    def _get_conn(self, db_path: str | Path, create: bool = True) -> sqlite3.Connection:
        resolved = str(Path(db_path).expanduser().resolve())
        if resolved in self._conns:
            return self._conns[resolved]
        if not create and not Path(resolved).exists():
            raise FileNotFoundError(f"Database not found: {db_path}")
        spec = EMBEDDING_MODELS[self.config.embedding_backend]
        conn = open_db(
            resolved,
            vector_size=int(spec["vector_size"]),
            embedding_model=self.config.embedding_backend,
        )
        # Non-destructive hygiene: heal false intra-source 'updated' flags created by earlier versions
        # (legitimate updates always cross distinct source_ids).
        bad_same_src = conn.execute(
            """
            SELECT ol.id, ol.chunk_id
            FROM links ol
            JOIN chunks oc ON oc.id = ol.chunk_id
            JOIN links nl ON nl.id = ol.superseded_by
            JOIN chunks nc ON nc.id = nl.chunk_id
            WHERE ol.status = 'updated' AND oc.source_id = nc.source_id
            """
        ).fetchall()
        if bad_same_src:
            bad_lids = [(int(r["id"]),) for r in bad_same_src]
            bad_cids = list({int(r["chunk_id"]) for r in bad_same_src})
            with transaction(conn):
                conn.executemany(
                    "UPDATE links SET status = 'active', superseded_by = NULL, weight = MAX(weight, 0.8) WHERE id = ?",
                    bad_lids,
                )
                cph = ",".join("?" for _ in bad_cids)
                conn.execute(
                    f"UPDATE facts SET status = 'active' WHERE chunk_id IN ({cph}) AND status = 'updated' AND superseded_by IS NULL",
                    bad_cids,
                )
        self._conns[resolved] = conn
        return conn

    def enqueue_enrich(self, db_path: str) -> None:
        """Schedule asynchronous LFM2.5 enrichment on a background daemon thread."""
        resolved = str(Path(db_path).expanduser().resolve())
        with self._bg_lock:
            if self._closed:
                return
            if self._bg_thread is None or not self._bg_thread.is_alive():
                self._bg_thread = threading.Thread(
                    target=self._background_enrich_loop,
                    name="memory-enrich-worker",
                    daemon=True,
                )
                self._bg_thread.start()
            if resolved not in self._bg_queued_dbs:
                self._bg_queued_dbs.add(resolved)
                self._bg_queue.put(resolved)

    def _background_enrich_loop(self) -> None:
        while not self._closed:
            try:
                item = self._bg_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None or self._closed:
                break
            with self._bg_lock:
                self._bg_queued_dbs.discard(item)
            try:
                # Brief yield so immediate post-ingest retrieval runs with zero CPU contention
                time.sleep(0.25)
                if not self._closed:
                    self.enrich(db_path=item, limit=None)
            except Exception:
                pass

    def _get_index_worker_engine(self) -> MemoryEngine:
        """Create an isolated SQLite worker while sharing the process-wide models."""
        with self._index_queue_lock:
            if self._index_worker_engine is None:
                worker = MemoryEngine(self.config)
                # Reuse the already loaded embedding/LLM objects: the worker gets
                # its own lock and SQLite connections, not a second model copy.
                worker._embedders = self._embedders
                worker._get_embedder = self._get_embedder  # type: ignore[method-assign]
                worker._get_llm = self._get_llm  # type: ignore[method-assign]
                # High-quality deterministic indexing happens on the worker;
                # optional LLM enrichment remains on the owning engine's queue.
                worker.enqueue_enrich = self.enqueue_enrich  # type: ignore[method-assign]
                self._index_worker_engine = worker
            return self._index_worker_engine

    def _schedule_ingest_jobs(self, db_path: str) -> None:
        """Schedule durable High-ingest jobs without doing document work inline."""
        resolved = str(Path(db_path).expanduser().resolve())
        with self._index_queue_lock:
            if self._closed or resolved in self._index_queued_dbs:
                return
            self._index_queued_dbs.add(resolved)
            if self._index_thread is None or not self._index_thread.is_alive():
                self._index_thread = threading.Thread(
                    target=self._ingest_worker_loop,
                    name="memory-ingest-worker",
                    daemon=True,
                )
                self._index_thread.start()
            self._index_queue.put(resolved)

    def _has_pending_ingest_jobs(self, db_path: str) -> bool:
        try:
            with self._lock:
                conn = self._get_conn(db_path, create=False)
                row = conn.execute(
                    "SELECT 1 FROM ingest_jobs WHERE attempts < 3 LIMIT 1"
                ).fetchone()
                return row is not None
        except Exception:
            return False

    def resume_ingest_jobs(self, db_path: str) -> None:
        """Resume persisted jobs when a memory file is opened by a new process."""
        if self._has_pending_ingest_jobs(db_path):
            self._schedule_ingest_jobs(db_path)

    def wait_for_ingest_jobs(self, db_path: str, timeout: float = 300.0) -> bool:
        """Wait for durable indexing jobs; intended for CLI shutdown and benchmarks."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            self.resume_ingest_jobs(db_path)
            with self._lock:
                conn = self._get_conn(db_path, create=False)
                pending = int(conn.execute(
                    "SELECT COUNT(*) FROM ingest_jobs WHERE attempts < 3"
                ).fetchone()[0])
                failed = int(conn.execute(
                    "SELECT COUNT(*) FROM ingest_jobs WHERE attempts >= 3"
                ).fetchone()[0])
            if pending == 0:
                return failed == 0
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def _ingest_worker_loop(self) -> None:
        while True:
            try:
                db_path = self._index_queue.get(timeout=0.5)
            except queue.Empty:
                if self._closed:
                    return
                continue
            if db_path is None:
                return
            try:
                self._process_ingest_jobs(db_path)
            except Exception:
                # The durable row remains available for a later resume/retry.
                pass
            finally:
                with self._index_queue_lock:
                    self._index_queued_dbs.discard(db_path)
                # Close the tiny race where a new job is committed just as this
                # worker finishes draining the file's queue.
                if self._has_pending_ingest_jobs(db_path) and not self._closed:
                    self._schedule_ingest_jobs(db_path)

    def _process_ingest_jobs(self, db_path: str) -> None:
        worker = self._get_index_worker_engine()
        with worker._lock:
            conn = worker._get_conn(db_path, create=False)

        while True:
            with worker._lock:
                job = conn.execute(
                    """
                    SELECT id, raw_text, effort
                    FROM ingest_jobs
                    WHERE attempts < 3
                    ORDER BY id ASC
                    LIMIT 1
                    """
                ).fetchone()
            if job is None:
                break

            job_id = int(job["id"])
            try:
                result = json.loads(worker.ingest(
                    text=str(job["raw_text"]),
                    db_path=db_path,
                    enrich=str(job["effort"]).lower() == "high",
                    async_enrich=str(job["effort"]).lower() == "high",
                ))
                if result.get("status") != "ok":
                    raise RuntimeError(str(result.get("error", "background ingest failed")))
                with worker._lock:
                    with transaction(conn):
                        conn.execute("DELETE FROM ingest_jobs WHERE id = ?", (job_id,))
            except Exception as exc:
                with worker._lock:
                    with transaction(conn):
                        conn.execute(
                            """
                            UPDATE ingest_jobs
                            SET attempts = attempts + 1, last_error = ?
                            WHERE id = ?
                            """,
                            (str(exc)[:1000], job_id),
                        )

    def close(self) -> None:
        # Let the current durable indexing job finish before closing the owner's
        # connections. A timeout is safe: the SQLite queue row survives a restart.
        with self._index_queue_lock:
            index_thread = self._index_thread
            if index_thread is not None and index_thread.is_alive():
                self._index_queue.put(None)
        if index_thread is not None and index_thread.is_alive():
            index_thread.join(timeout=15.0)
        self._closed = True
        with self._bg_lock:
            thread = self._bg_thread
            if thread is not None and thread.is_alive():
                self._bg_queue.put(None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=15.0)
        with self._llm_followup_lock:
            llm_thread = self._llm_followup_thread
            if llm_thread is not None and llm_thread.is_alive():
                self._llm_followup_queue.put(None)
        if llm_thread is not None and llm_thread.is_alive():
            llm_thread.join(timeout=1.0)
        with self._lock:
            for conn in self._conns.values():
                try:
                    checkpoint_db(conn)
                    conn.close()
                except Exception:
                    pass
            self._conns.clear()
            self._llm = None

        # The indexing worker owns separate connections. Close them only after
        # its thread has stopped; otherwise leave the durable job for restart.
        index_worker = self._index_worker_engine
        if index_worker is not None and (index_thread is None or not index_thread.is_alive()):
            with index_worker._lock:
                for worker_conn in index_worker._conns.values():
                    try:
                        checkpoint_db(worker_conn)
                        worker_conn.close()
                    except Exception:
                        pass
                index_worker._conns.clear()

    def checkpoint(self, db_path: str) -> str:
        t0 = time.perf_counter()
        if not db_path:
            return _error_response("db_path is required", db_path, t0)
        try:
            with self._lock:
                conn = self._get_conn(db_path, create=False)
                checkpoint_db(conn)
            return _json_dumps({
                "status": "ok",
                "db_path": str(db_path),
                "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
        except Exception as exc:
            return _error_response(str(exc), db_path, t0)

    def reset_db(self, db_path: str) -> str:
        """Close, wipe, and re-initialize an empty memory database cleanly."""
        t0 = time.perf_counter()
        if not db_path:
            return _error_response("db_path is required", db_path, t0)
        try:
            resolved = str(Path(db_path).expanduser().resolve())
            with self._lock:
                old_conn = self._conns.pop(resolved, None)
                if old_conn is not None:
                    try:
                        checkpoint_db(old_conn)
                        old_conn.close()
                    except Exception:
                        pass
                self._bump_db_version(resolved)
                p = Path(resolved)
                for suffix in ("", "-wal", "-shm"):
                    target = Path(f"{resolved}{suffix}")
                    if target.exists():
                        target.unlink()
                p.parent.mkdir(parents=True, exist_ok=True)
                conn = self._get_conn(resolved, create=True)
                info = get_db_stats(conn)
            return _json_dumps({
                "status": "ok",
                "db_path": str(Path(db_path)),
                **info,
                "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
        except Exception as exc:
            return _error_response(str(exc), db_path, t0)

    def preload(self, load_llm: bool = False) -> None:
        with self._lock:
            self._get_embedder()
            if load_llm:
                self._get_llm()

    def stats(self, db_path: str) -> str:
        t0 = time.perf_counter()
        if not db_path:
            return _error_response("db_path is required", db_path, t0)
        try:
            with self._lock:
                conn = self._get_conn(db_path, create=False)
                info = get_db_stats(conn)
                return _json_dumps({
                    "status": "ok",
                    "db_path": str(Path(db_path)),
                    **info,
                    "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                })
        except Exception as exc:
            return _error_response(str(exc), db_path, t0)

    def inspect_db(self, db_path: str, limit: int = 50) -> str:
        t0 = time.perf_counter()
        if not db_path:
            return _error_response("db_path is required", db_path, t0)
        try:
            with self._lock:
                conn = self._get_conn(db_path, create=False)
                info = get_db_stats(conn)
                sources = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT id, original_text, created_at, seen_count FROM sources ORDER BY id DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                ]
                entities = [
                    {
                        "id": r["id"],
                        "name": r["name"],
                        "type": r["type"],
                        "aliases": parse_aliases(r["aliases"]),
                    }
                    for r in conn.execute(
                        "SELECT id, name, type, aliases FROM entities ORDER BY id DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                ]
                links = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT l.id, ea.name AS entity_a, eb.name AS entity_b, l.relation, l.weight, l.chunk_id,
                               COALESCE(l.status, 'active') AS status
                        FROM links l
                        JOIN entities ea ON ea.id = l.entity_a
                        JOIN entities eb ON eb.id = l.entity_b
                        ORDER BY l.id DESC LIMIT ?
                        """,
                        (limit,),
                    ).fetchall()
                ]
                facts = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT f.id, f.chunk_id, c.source_id, f.statement, f.kind,
                               COALESCE(f.status, 'active') AS status
                        FROM facts f
                        JOIN chunks c ON c.id = f.chunk_id
                        ORDER BY f.id DESC LIMIT ?
                        """,
                        (limit,),
                    ).fetchall()
                ]
                return _json_dumps({
                    "status": "ok",
                    "db_path": str(Path(db_path)),
                    "stats": info,
                    "sources": sources,
                    "entities": entities,
                    "links": links,
                    "facts": facts,
                    "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                })
        except Exception as exc:
            return _error_response(str(exc), db_path, t0)

    def ingest_fast(
        self,
        text: str,
        db_path: str | None = None,
        effort: str = "high",
    ) -> str:
        """Durably queue High ingestion and return before extraction/embedding/indexing."""
        t0 = time.perf_counter()
        try:
            raw_text = "" if text is None else str(text)
            if not db_path:
                db_path = f"memory_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.db"
            level = str(effort).strip().lower()
            if level not in {"medium", "high"}:
                raise ValueError("effort must be either 'medium' or 'high'")

            with self._lock:
                conn = self._get_conn(db_path, create=True)
                c_hash = content_hash(raw_text)
                existing = conn.execute(
                    "SELECT id, seen_count FROM sources WHERE content_hash = ?",
                    (c_hash,),
                ).fetchone()
                if existing is not None:
                    with transaction(conn):
                        conn.execute(
                            "UPDATE sources SET seen_count = seen_count + 1 WHERE id = ?",
                            (existing["id"],),
                        )
                    return _json_dumps({
                        "status": "ok",
                        "db_path": str(db_path),
                        "source_id": int(existing["id"]),
                        "deduplicated": True,
                        "chunks_added": 0,
                        "facts_added": 0,
                        "pending_ingest_jobs": 0,
                        "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    })

                queued = conn.execute(
                    "SELECT id FROM ingest_jobs WHERE content_hash = ?",
                    (c_hash,),
                ).fetchone()
                with transaction(conn):
                    if queued is None:
                        conn.execute(
                            """
                            INSERT INTO ingest_jobs(content_hash, raw_text, effort, created_at)
                            VALUES (?, ?, ?, ?)
                            """,
                            (c_hash, raw_text, level, utc_now_iso()),
                        )
                    else:
                        conn.execute(
                            "UPDATE ingest_jobs SET attempts = 0, last_error = '' WHERE id = ?",
                            (queued["id"],),
                        )
                pending = int(conn.execute(
                    "SELECT COUNT(*) FROM ingest_jobs WHERE attempts < 3"
                ).fetchone()[0])

            self._schedule_ingest_jobs(str(db_path))
            return _json_dumps({
                "status": "ok",
                "db_path": str(db_path),
                "source_id": None,
                "deduplicated": queued is not None,
                "chunks_added": 0,
                "facts_added": 0,
                "pending_ingest_jobs": pending,
                "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
        except Exception as exc:
            return _error_response(str(exc), db_path, t0)

    def ingest(
        self,
        text: str,
        db_path: str | None = None,
        enrich: bool = True,
        async_enrich: bool = False,
    ) -> str:
        """Store original text byte-for-byte, index words/trigrams/vectors, and optionally extract facts/entities/links."""
        t0 = time.perf_counter()
        try:
            raw_text = "" if text is None else str(text)
            if not db_path:
                db_path = f"memory_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.db"

            chunk_ids: list[int] = []
            with self._lock:
                conn = self._get_conn(db_path, create=True)
                meta = get_meta(conn)
                backend = meta.get("embedding_model", self.config.embedding_backend)
                embedder = self._get_embedder(backend)

                c_hash = content_hash(raw_text)
                existing = conn.execute(
                    "SELECT id, seen_count FROM sources WHERE content_hash = ?",
                    (c_hash,),
                ).fetchone()

                if existing is not None:
                    with transaction(conn):
                        conn.execute(
                            "UPDATE sources SET seen_count = seen_count + 1 WHERE id = ?",
                            (existing["id"],),
                        )
                    checkpoint_db(conn)
                    pending = conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE enriched = 0"
                    ).fetchone()[0]
                    return _json_dumps({
                        "status": "ok",
                        "db_path": str(db_path),
                        "source_id": int(existing["id"]),
                        "deduplicated": True,
                        "seen_count": int(existing["seen_count"]) + 1,
                        "chunks_added": 0,
                        "facts_added": 0,
                        "entities_added": 0,
                        "links_added": 0,
                        "pending_chunks": int(pending),
                        "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    })

                search_full = normalize_search_text(raw_text)
                spans = chunk_text(raw_text)
                chunk_originals = [raw_text[s:e] for s, e in spans]
                chunk_norms = [normalize_search_text(c) for c in chunk_originals]

                created_at = utc_now_iso()
                facts_added = 0
                entities_added = 0
                links_added = 0
                doc_subject = detect_document_subject(raw_text) if enrich else None
                decomposed_per_chunk: list[dict[str, Any]] = []
                all_embed_texts: list[str] = list(chunk_originals)
                fact_embed_slices: list[tuple[int, int]] = []
                if enrich and chunk_originals:
                    cur_sub = doc_subject
                    for co in chunk_originals:
                        dec = decompose_chunk_intelligently(co, global_subject=cur_sub)
                        if dec.get("subject") and not cur_sub:
                            cur_sub = str(dec["subject"])
                        decomposed_per_chunk.append(dec)
                        f_stmts = [str(fo["statement"]) for fo in dec["facts"]]
                        s_i = len(all_embed_texts)
                        all_embed_texts.extend(f_stmts)
                        fact_embed_slices.append((s_i, len(all_embed_texts)))
                    doc_subject = cur_sub

                all_vecs = (
                    embedder.encode_documents(all_embed_texts)
                    if all_embed_texts
                    else np.zeros((0, embedder.vector_size), dtype=np.float32)
                )
                vectors = all_vecs[: len(chunk_originals)]

                resolved_db = str(Path(db_path).expanduser().resolve())
                chunk_lead_entity: dict[int, int] = {}
                with transaction(conn):
                    cur = conn.execute(
                        """
                        INSERT INTO sources(original_text, search_text, content_hash, created_at, seen_count)
                        VALUES (?, ?, ?, ?, 1)
                        """,
                        (raw_text, search_full, c_hash, created_at),
                    )
                    source_id = int(cur.lastrowid)

                    for idx, (s, e) in enumerate(spans):
                        c_cur = conn.execute(
                            "INSERT INTO chunks(source_id, start, end, enriched) VALUES (?, ?, ?, 0)",
                            (source_id, s, e),
                        )
                        cid = int(c_cur.lastrowid)
                        chunk_ids.append(cid)
                        c_norm = chunk_norms[idx]
                        conn.execute(
                            "INSERT INTO fts_words(chunk_id, text) VALUES (?, ?)",
                            (cid, c_norm),
                        )
                        conn.execute(
                            "INSERT INTO fts_trigram(chunk_id, text) VALUES (?, ?)",
                            (cid, c_norm),
                        )
                        conn.execute(
                            "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)",
                            (cid, serialize_float32(vectors[idx].tolist())),
                        )

                        # Thoughtful immediate decomposition into atomic facts, typed entities, and associative links (<5ms)
                        if enrich:
                            decomposed = decomposed_per_chunk[idx]
                            fs_start, _fs_end = fact_embed_slices[idx]
                            ctx_sig = compute_context_signature(
                                c_norm, [ent["name"] for ent in decomposed["entities"]]
                            )
                            added_fact_texts: list[str] = []
                            new_fact_ids: list[tuple[int, str]] = []
                            for f_idx, f_obj in enumerate(decomposed["facts"]):
                                f_cur = conn.execute(
                                    "INSERT INTO facts(chunk_id, statement, kind, status) VALUES (?, ?, 'stated', 'active')",
                                    (cid, f_obj["statement"]),
                                )
                                new_fid = int(f_cur.lastrowid)
                                conn.execute(
                                    "INSERT OR REPLACE INTO fact_vectors(fact_id, embedding) VALUES (?, ?)",
                                    (new_fid, all_vecs[fs_start + f_idx].astype(np.float32).tobytes()),
                                )
                                conn.execute(
                                    "INSERT OR REPLACE INTO vec_facts(fact_id, embedding, chunk_id) VALUES (?, ?, ?)",
                                    (new_fid, serialize_float32(all_vecs[fs_start + f_idx].astype(np.float32).tolist()), cid),
                                )
                                new_fact_ids.append((new_fid, str(f_obj["statement"])))
                                facts_added += 1
                                added_fact_texts.append(f_obj["statement"])
                            if added_fact_texts:
                                conn.execute(
                                    "INSERT INTO fts_words(chunk_id, text) VALUES (?, ?)",
                                    (cid, normalize_search_text(" ".join(added_fact_texts))),
                                )

                            ent_names_seen: set[str] = set()
                            name_to_eid: dict[str, int] = {}
                            ent_list = list(decomposed["entities"])
                            if doc_subject and not any(
                                ent["name"].lower() == doc_subject.lower() for ent in ent_list
                            ):
                                ent_list.append({"name": doc_subject, "type": "person", "aliases": []})
                            peer_names = [x["name"] for x in ent_list]
                            for ent in ent_list:
                                ename = str(ent["name"]).strip()
                                if not ename or ename.lower() in ent_names_seen or not is_valid_entity_name(ename):
                                    continue
                                ent_names_seen.add(ename.lower())
                                eid, created = self._resolve_or_create_entity(
                                    conn=conn,
                                    name=ename,
                                    etype=ent.get("type", "other"),
                                    aliases=ent.get("aliases", []),
                                    context_sig=ctx_sig,
                                    source_id=source_id,
                                    peer_names=peer_names,
                                )
                                if eid <= 0:
                                    continue
                                if created:
                                    entities_added += 1
                                name_to_eid[ename.lower()] = eid
                                if cid not in chunk_lead_entity:
                                    chunk_lead_entity[cid] = eid
                                conn.execute(
                                    "INSERT OR IGNORE INTO mentions(entity_id, chunk_id) VALUES (?, ?)",
                                    (eid, cid),
                                )
                            if doc_subject and doc_subject.lower() in name_to_eid:
                                chunk_lead_entity[cid] = name_to_eid[doc_subject.lower()]

                            # Insert immediate associative links & consolidate updated prior connections
                            for lk in decomposed.get("links", []):
                                ea_name = str(lk["entity_a"]).strip()
                                eb_name = str(lk["entity_b"]).strip()
                                rel = str(lk["relation"]).strip()
                                if not is_valid_entity_name(ea_name) or not is_valid_entity_name(eb_name):
                                    continue
                                ea_id = name_to_eid.get(ea_name.lower())
                                eb_id = name_to_eid.get(eb_name.lower())
                                if ea_id is None:
                                    ea_id, c_a = self._resolve_or_create_entity(
                                        conn, ea_name, "person", [], ctx_sig, source_id, peer_names
                                    )
                                    if ea_id <= 0:
                                        continue
                                    if c_a:
                                        entities_added += 1
                                    name_to_eid[ea_name.lower()] = ea_id
                                    conn.execute(
                                        "INSERT OR IGNORE INTO mentions(entity_id, chunk_id) VALUES (?, ?)",
                                        (ea_id, cid),
                                    )
                                if eb_id is None:
                                    eb_id, c_b = self._resolve_or_create_entity(
                                        conn, eb_name, "other", [], ctx_sig, source_id, peer_names
                                    )
                                    if eb_id <= 0:
                                        continue
                                    if c_b:
                                        entities_added += 1
                                    name_to_eid[eb_name.lower()] = eb_id
                                    conn.execute(
                                        "INSERT OR IGNORE INTO mentions(entity_id, chunk_id) VALUES (?, ?)",
                                        (eb_id, cid),
                                    )
                                if ea_id != eb_id and ea_id > 0 and eb_id > 0:
                                    l_cur = conn.execute(
                                        """
                                        INSERT INTO links(entity_a, entity_b, relation, weight, chunk_id, status, created_at)
                                        VALUES (?, ?, ?, ?, ?, 'active', ?)
                                        """,
                                        (ea_id, eb_id, rel, float(lk.get("weight", 0.9)), cid, created_at),
                                    )
                                    new_link_id = int(l_cur.lastrowid)
                                    links_added += 1
                                    self._consolidate_memory_updates(
                                        conn=conn,
                                        entity_a_id=ea_id,
                                        entity_a_name=ea_name,
                                        relation=rel,
                                        entity_b_id=eb_id,
                                        entity_b_name=eb_name,
                                        new_link_id=new_link_id,
                                        new_chunk_id=cid,
                                        created_at=created_at,
                                    )

                            # Consolidate attribute updates like Birthday / Age across separate ingestions
                            if doc_subject:
                                self._consolidate_attribute_facts(
                                    conn=conn,
                                    subject_name=doc_subject,
                                    new_facts=new_fact_ids,
                                    new_chunk_id=cid,
                                )

                    # Connect new memories to closely related prior memories across sources
                    if enrich and chunk_ids:
                        links_added += self._link_cross_source_memories(
                            conn=conn,
                            source_id=source_id,
                            chunk_ids=chunk_ids,
                            vectors=vectors,
                            chunk_lead_entity=chunk_lead_entity,
                            created_at=created_at,
                        )

                checkpoint_db(conn)
                self._bump_db_version(resolved_db)
                pending = int(
                    conn.execute("SELECT COUNT(*) FROM chunks WHERE enriched = 0").fetchone()[0]
                )

            if enrich and chunk_ids:
                if async_enrich:
                    self.enqueue_enrich(str(db_path))
                else:
                    e_res = self._enrich_chunk_ids(conn, chunk_ids, db_path=resolved_db)
                    facts_added += e_res["facts_added"]
                    entities_added += e_res["entities_added"]
                    links_added += e_res["links_added"]
                    with self._lock:
                        checkpoint_db(conn)
                        pending = int(
                            conn.execute("SELECT COUNT(*) FROM chunks WHERE enriched = 0").fetchone()[0]
                        )

            return _json_dumps({
                "status": "ok",
                "db_path": str(db_path),
                "source_id": source_id,
                "deduplicated": False,
                "seen_count": 1,
                "chunks_added": len(chunk_ids),
                "facts_added": facts_added,
                "entities_added": entities_added,
                "links_added": links_added,
                "pending_chunks": pending,
                "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
        except Exception as exc:
            return _error_response(str(exc), db_path, t0)

    def enrich(self, db_path: str, limit: int | None = None) -> str:
        """Backfill legacy vector rows and enrich any pending chunks with the local LLM."""
        t0 = time.perf_counter()
        if not db_path:
            return _error_response("db_path is required", db_path, t0)
        try:
            resolved_db = str(Path(db_path).expanduser().resolve())
            with self._lock:
                conn = self._get_conn(db_path, create=False)

            # Legacy-file migration is page/batch based and uses the SQLite vec0
            # table directly. This background path never creates a corpus-sized
            # in-memory matrix.
            fact_vectors_indexed = 0
            while not self._closed:
                with self._lock:
                    batch_count = self._backfill_vec_facts(conn, limit=5000)
                fact_vectors_indexed += batch_count
                if batch_count < 5000:
                    break
            if fact_vectors_indexed:
                with self._lock:
                    self._bump_db_version(resolved_db)

            with self._lock:
                sql = "SELECT id FROM chunks WHERE enriched = 0 ORDER BY id ASC"
                params: tuple[Any, ...] = ()
                if limit is not None and limit > 0:
                    sql += " LIMIT ?"
                    params = (int(limit),)
                rows = conn.execute(sql, params).fetchall()
                chunk_ids = [int(r["id"]) for r in rows]

            # Run LLM extraction without holding self._lock so other DB work can continue.
            res = self._enrich_chunk_ids(conn, chunk_ids, db_path=resolved_db)

            with self._lock:
                checkpoint_db(conn)
                remaining = conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE enriched = 0"
                ).fetchone()[0]
                return _json_dumps({
                    "status": "ok",
                    "db_path": str(db_path),
                    "chunks_processed": res["chunks_processed"],
                    "chunks_remaining": int(remaining),
                    "fact_vectors_indexed": fact_vectors_indexed,
                    "facts_added": res["facts_added"],
                    "entities_added": res["entities_added"],
                    "links_added": res["links_added"],
                    "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                })
        except Exception as exc:
            return _error_response(str(exc), db_path, t0)

    def _enrich_chunk_ids(
        self,
        conn: sqlite3.Connection,
        chunk_ids: list[int],
        db_path: str | None = None,
    ) -> dict[str, int]:
        facts_added = 0
        entities_added = 0
        links_added = 0
        processed = 0
        if not chunk_ids:
            return {
                "chunks_processed": 0,
                "facts_added": 0,
                "entities_added": 0,
                "links_added": 0,
            }

        try:
            llm = self._get_llm()
        except Exception:
            # Leave chunks pending if LLM cannot load; ingest remains searchable
            return {
                "chunks_processed": 0,
                "facts_added": 0,
                "entities_added": 0,
                "links_added": 0,
            }

        for cid in chunk_ids:
            if self._closed:
                break
            with self._lock:
                if self._closed:
                    break
                row = conn.execute(
                    """
                    SELECT c.id, c.source_id, c.start, c.end, s.original_text
                    FROM chunks c
                    JOIN sources s ON s.id = c.source_id
                    WHERE c.id = ? AND c.enriched = 0
                    """,
                    (cid,),
                ).fetchone()
                if row is None:
                    continue
                source_id = int(row["source_id"])
                chunk_str = row["original_text"][row["start"] : row["end"]]

            # Run LLM extraction without holding self._lock so fast retrieval stays <30ms
            try:
                extracted = llm.extract(chunk_str)
            except Exception:
                continue
            if self._closed:
                break

            norm_chunk = normalize_search_text(chunk_str)
            entity_names = [e["name"] for e in extracted.get("entities", [])]
            ctx_sig = compute_context_signature(norm_chunk, entity_names)

            with self._lock:
                if self._closed:
                    break
                # Re-check in case another call enriched this chunk concurrently
                still_pending = conn.execute(
                    "SELECT 1 FROM chunks WHERE id = ? AND enriched = 0", (cid,)
                ).fetchone()
                if still_pending is None:
                    continue
                with transaction(conn):
                    existing_stmt_rows = conn.execute(
                        "SELECT statement FROM facts WHERE chunk_id = ?", (cid,)
                    ).fetchall()
                    existing_stmts = {str(r["statement"]).strip().lower() for r in existing_stmt_rows}
                    # Avoid replacing clean decomposed facts with a giant verbatim chunk fallback
                    added_llm_facts: list[str] = []
                    added_llm_fids: list[int] = []
                    for fact in extracted.get("facts", []):
                        stmt = str(fact["statement"]).strip()
                        if not stmt or stmt.lower() in existing_stmts:
                            continue
                        if existing_stmts and len(stmt) >= len(chunk_str.strip()) - 2 and len(stmt.split()) > 16:
                            continue
                        # Skip redundant/near-duplicate facts when existing decomposed facts already capture the claim
                        stmt_stems = {
                            t[:5] for t in content_tokens(normalize_search_text(stmt))
                            if t not in {"user", "users"}
                        }
                        is_near_dup = False
                        for ex in existing_stmts:
                            ex_stems = {
                                t[:5] for t in content_tokens(normalize_search_text(ex))
                                if t not in {"user", "users"}
                            }
                            if stmt_stems and ex_stems:
                                inter = len(stmt_stems & ex_stems)
                                if inter / len(stmt_stems) >= 0.72:
                                    is_near_dup = True
                                    break
                        if is_near_dup:
                            continue
                        existing_stmts.add(stmt.lower())
                        f_cur = conn.execute(
                            "INSERT INTO facts(chunk_id, statement, kind, status) VALUES (?, ?, 'stated', 'active')",
                            (cid, stmt),
                        )
                        added_llm_fids.append(int(f_cur.lastrowid))
                        facts_added += 1
                        added_llm_facts.append(stmt)
                    if added_llm_facts:
                        meta = get_meta(conn)
                        backend = meta.get("embedding_model", self.config.embedding_backend)
                        f_vecs = self._get_embedder(backend).encode_documents(added_llm_facts)
                        conn.executemany(
                            "INSERT OR REPLACE INTO fact_vectors(fact_id, embedding) VALUES (?, ?)",
                            [
                                (fid, f_vecs[i].astype(np.float32).tobytes())
                                for i, fid in enumerate(added_llm_fids)
                            ],
                        )
                        conn.executemany(
                            "INSERT OR REPLACE INTO vec_facts(fact_id, embedding, chunk_id) VALUES (?, ?, ?)",
                            [
                                (fid, serialize_float32(f_vecs[i].astype(np.float32).tolist()), cid)
                                for i, fid in enumerate(added_llm_fids)
                            ],
                        )
                        conn.execute(
                            "INSERT INTO fts_words(chunk_id, text) VALUES (?, ?)",
                            (cid, normalize_search_text(" ".join(added_llm_facts))),
                        )

                    name_to_eid: dict[str, int] = {}
                    for ent in extracted.get("entities", []):
                        ename = str(ent["name"]).strip()
                        if not is_valid_entity_name(ename, norm_chunk):
                            continue
                        eid, created = self._resolve_or_create_entity(
                            conn=conn,
                            name=ename,
                            etype=ent["type"],
                            aliases=ent.get("aliases", []),
                            context_sig=ctx_sig,
                            source_id=source_id,
                            peer_names=entity_names,
                        )
                        if eid <= 0:
                            continue
                        if created:
                            entities_added += 1
                        name_to_eid[ename.lower()] = eid
                        for alias in ent.get("aliases", []):
                            name_to_eid.setdefault(alias.lower(), eid)
                        conn.execute(
                            "INSERT OR IGNORE INTO mentions(entity_id, chunk_id) VALUES (?, ?)",
                            (eid, cid),
                        )

                    for lk in extracted.get("links", []):
                        ea_name = str(lk["entity_a"]).strip()
                        eb_name = str(lk["entity_b"]).strip()
                        if not is_valid_entity_name(ea_name, norm_chunk) or not is_valid_entity_name(eb_name, norm_chunk):
                            continue
                        ea_id = name_to_eid.get(ea_name.lower())
                        eb_id = name_to_eid.get(eb_name.lower())
                        if ea_id is None:
                            ea_id, created_a = self._resolve_or_create_entity(
                                conn=conn,
                                name=ea_name,
                                etype="other",
                                aliases=[],
                                context_sig=ctx_sig,
                                source_id=source_id,
                                peer_names=entity_names,
                            )
                            if ea_id <= 0:
                                continue
                            if created_a:
                                entities_added += 1
                            name_to_eid[ea_name.lower()] = ea_id
                            conn.execute(
                                "INSERT OR IGNORE INTO mentions(entity_id, chunk_id) VALUES (?, ?)",
                                (ea_id, cid),
                            )
                        if eb_id is None:
                            eb_id, created_b = self._resolve_or_create_entity(
                                conn=conn,
                                name=eb_name,
                                etype="other",
                                aliases=[],
                                context_sig=ctx_sig,
                                source_id=source_id,
                                peer_names=entity_names,
                            )
                            if eb_id <= 0:
                                continue
                            if created_b:
                                entities_added += 1
                            name_to_eid[eb_name.lower()] = eb_id
                            conn.execute(
                                "INSERT OR IGNORE INTO mentions(entity_id, chunk_id) VALUES (?, ?)",
                                (eb_id, cid),
                            )
                        if ea_id != eb_id and ea_id > 0 and eb_id > 0:
                            existing_lk = conn.execute(
                                """
                                SELECT id FROM links
                                WHERE entity_a = ? AND entity_b = ? AND relation = ? AND chunk_id = ?
                                LIMIT 1
                                """,
                                (ea_id, eb_id, lk["relation"], cid),
                            ).fetchone()
                            if existing_lk is None:
                                l_cur = conn.execute(
                                    """
                                    INSERT INTO links(entity_a, entity_b, relation, weight, chunk_id, status, created_at)
                                    VALUES (?, ?, ?, ?, ?, 'active', ?)
                                    """,
                                    (ea_id, eb_id, lk["relation"], float(lk["weight"]), cid, utc_now_iso()),
                                )
                                links_added += 1
                                self._consolidate_memory_updates(
                                    conn=conn,
                                    entity_a_id=ea_id,
                                    entity_a_name=lk["entity_a"],
                                    relation=lk["relation"],
                                    entity_b_id=eb_id,
                                    entity_b_name=lk["entity_b"],
                                    new_link_id=int(l_cur.lastrowid),
                                    new_chunk_id=cid,
                                    created_at=utc_now_iso(),
                                )

                    conn.execute("UPDATE chunks SET enriched = 1 WHERE id = ?", (cid,))
                    processed += 1
                    if db_path:
                        self._bump_db_version(db_path)

        return {
            "chunks_processed": processed,
            "facts_added": facts_added,
            "entities_added": entities_added,
            "links_added": links_added,
        }

    def _consolidate_memory_updates(
        self,
        conn: sqlite3.Connection,
        entity_a_id: int,
        entity_a_name: str,
        relation: str,
        entity_b_id: int,
        entity_b_name: str,
        new_link_id: int,
        new_chunk_id: int,
        created_at: str,
    ) -> None:
        """Update older conflicting memories when mutable relations (city, job, age, etc.) change."""
        rel_norm = relation.strip().lower().replace(" ", "_")
        if rel_norm not in _MUTABLE_RELATIONS:
            return
        cur_src_row = conn.execute("SELECT source_id FROM chunks WHERE id = ?", (new_chunk_id,)).fetchone()
        cur_src_id = int(cur_src_row["source_id"]) if cur_src_row is not None else -1
        old_links = conn.execute(
            """
            SELECT l.id, l.entity_b, l.chunk_id, l.weight, eb.name AS old_b_name
            FROM links l
            JOIN entities eb ON eb.id = l.entity_b
            JOIN chunks oc ON oc.id = l.chunk_id
            WHERE l.entity_a = ? AND l.relation = ? AND l.entity_b != ?
              AND l.id != ? AND oc.source_id != ? AND COALESCE(l.status, 'active') = 'active'
            """,
            (entity_a_id, relation, entity_b_id, new_link_id, cur_src_id),
        ).fetchall()
        for old_lk in old_links:
            old_lid = int(old_lk["id"])
            old_cid = int(old_lk["chunk_id"])
            old_b_id = int(old_lk["entity_b"])
            old_b_name = str(old_lk["old_b_name"]).lower()
            new_weight = max(0.2, float(old_lk["weight"]) * 0.45)
            conn.execute(
                "UPDATE links SET status = 'updated', weight = ?, superseded_by = ? WHERE id = ?",
                (new_weight, new_link_id, old_lid),
            )
            # Mark prior conflicting facts on the old chunk as updated (preserving full history)
            old_facts = conn.execute(
                "SELECT id, statement FROM facts WHERE chunk_id = ? AND COALESCE(status, 'active') = 'active'",
                (old_cid,),
            ).fetchall()
            for of in old_facts:
                st_low = str(of["statement"]).lower()
                if old_b_name in st_low and (entity_a_name.lower() in st_low or old_cid != new_chunk_id):
                    conn.execute(
                        "UPDATE facts SET status = 'updated' WHERE id = ?",
                        (int(of["id"]),),
                    )
            # Preserve an explicit historical link ("previously_lives_in" / "previously_works_at")
            hist_rel = f"previously_{rel_norm}"
            has_hist = conn.execute(
                "SELECT 1 FROM links WHERE entity_a = ? AND entity_b = ? AND relation = ? LIMIT 1",
                (entity_a_id, old_b_id, hist_rel),
            ).fetchone()
            if has_hist is None:
                conn.execute(
                    """
                    INSERT INTO links(entity_a, entity_b, relation, weight, chunk_id, status, created_at)
                    VALUES (?, ?, ?, 0.45, ?, 'active', ?)
                    """,
                    (entity_a_id, old_b_id, hist_rel, new_chunk_id, created_at),
                )

    def _consolidate_attribute_facts(
        self,
        conn: sqlite3.Connection,
        subject_name: str,
        new_facts: list[tuple[int, str]],
        new_chunk_id: int,
    ) -> None:
        """Mark older single-value attribute facts (Age:, Birthday:, Email:) as updated when re-ingested."""
        subj_low = subject_name.strip().lower()
        for new_fid, new_stmt in new_facts:
            low = new_stmt.lower()
            for attr in ("age:", "birthday:", "email:"):
                prefix = f"{subj_low} — {attr}"
                if low.startswith(prefix):
                    old_rows = conn.execute(
                        """
                        SELECT id, statement FROM facts
                        WHERE id != ? AND chunk_id != ?
                          AND COALESCE(status, 'active') = 'active'
                          AND LOWER(statement) LIKE ?
                        """,
                        (new_fid, new_chunk_id, f"{prefix}%"),
                    ).fetchall()
                    for r in old_rows:
                        if str(r["statement"]).strip().lower() != low:
                            conn.execute(
                                "UPDATE facts SET status = 'updated', superseded_by = ? WHERE id = ?",
                                (new_fid, int(r["id"])),
                            )

    def _link_cross_source_memories(
        self,
        conn: sqlite3.Connection,
        source_id: int,
        chunk_ids: list[int],
        vectors: np.ndarray,
        chunk_lead_entity: dict[int, int],
        created_at: str,
    ) -> int:
        """Automatically wire associative connections from new memories to closely related prior memories."""
        added = 0
        other_count = int(
            conn.execute("SELECT COUNT(*) FROM sources WHERE id != ?", (source_id,)).fetchone()[0]
        )
        if other_count == 0 or len(vectors) == 0:
            return 0

        sample_indices = list(range(min(len(chunk_ids), 4)))
        for idx in sample_indices:
            cid = chunk_ids[idx]
            ea_id = chunk_lead_entity.get(cid)
            if ea_id is None:
                continue
            v_rows = conn.execute(
                """
                SELECT v.chunk_id, v.distance, c.source_id
                FROM vec_chunks v
                JOIN chunks c ON c.id = v.chunk_id
                WHERE v.embedding MATCH ? AND k = 6
                ORDER BY v.distance
                """,
                (serialize_float32(vectors[idx].tolist()),),
            ).fetchall()
            for vr in v_rows:
                if int(vr["source_id"]) == source_id:
                    continue
                dist = float(vr["distance"])
                if dist > 0.34:
                    continue
                other_cid = int(vr["chunk_id"])
                m_row = conn.execute(
                    "SELECT entity_id FROM mentions WHERE chunk_id = ? LIMIT 1",
                    (other_cid,),
                ).fetchone()
                if m_row is None:
                    continue
                eb_id = int(m_row["entity_id"])
                if eb_id == ea_id:
                    continue
                exists = conn.execute(
                    """
                    SELECT 1 FROM links
                    WHERE ((entity_a = ? AND entity_b = ?) OR (entity_a = ? AND entity_b = ?))
                      AND relation = 'associates_with'
                    LIMIT 1
                    """,
                    (ea_id, eb_id, eb_id, ea_id),
                ).fetchone()
                if exists is None:
                    conn.execute(
                        """
                        INSERT INTO links(entity_a, entity_b, relation, weight, chunk_id, status, created_at)
                        VALUES (?, ?, 'associates_with', ?, ?, 'active', ?)
                        """,
                        (ea_id, eb_id, round(max(0.5, 1.0 - dist), 3), cid, created_at),
                    )
                    added += 1
                    break
        return added

    def _resolve_or_create_entity(
        self,
        conn: sqlite3.Connection,
        name: str,
        etype: str,
        aliases: list[str],
        context_sig: str,
        source_id: int,
        peer_names: list[str],
    ) -> tuple[int, bool]:
        """Resolve entity without destructively merging homonyms from unrelated contexts."""
        norm = normalize_search_text(name).strip()
        if not norm:
            norm = name.lower().strip()
        safe_type = etype if etype in VALID_ENTITY_TYPES else "other"

        if not is_valid_entity_name(name):
            existing_fb = conn.execute(
                "SELECT id FROM entities WHERE norm_name = ? LIMIT 1", (norm,)
            ).fetchone()
            if existing_fb is not None:
                return int(existing_fb["id"]), False
            return -1, False

        candidates = conn.execute(
            "SELECT id, name, norm_name, type, aliases, context_sig FROM entities WHERE norm_name = ?",
            (norm,),
        ).fetchall()

        if norm == "user" and candidates:
            return int(candidates[0]["id"]), False

        peer_set = {normalize_search_text(p) for p in peer_names if normalize_search_text(p) != norm}
        alias_norms = {normalize_search_text(a) for a in aliases if normalize_search_text(a)}

        for cand in candidates:
            if cand["type"] != safe_type and safe_type != "other" and cand["type"] != "other":
                # Different types (e.g. 'Apple' organization vs 'Apple' object) stay separate
                continue
            cand_id = int(cand["id"])
            # Evidence 1: same context signature or same source
            same_source = conn.execute(
                """
                SELECT 1 FROM mentions m
                JOIN chunks c ON c.id = m.chunk_id
                WHERE m.entity_id = ? AND c.source_id = ?
                LIMIT 1
                """,
                (cand_id, source_id),
            ).fetchone()
            if same_source or (context_sig and cand["context_sig"] == context_sig):
                self._append_aliases_non_destructive(conn, cand_id, cand["aliases"], aliases)
                return cand_id, False

            # Evidence 2: shared alias
            existing_aliases = {normalize_search_text(a) for a in parse_aliases(cand["aliases"])}
            if alias_norms & existing_aliases:
                self._append_aliases_non_destructive(conn, cand_id, cand["aliases"], aliases)
                return cand_id, False

            # Evidence 3: shares at least one linked/co-mentioned entity with existing entity
            if peer_set:
                linked_peers = conn.execute(
                    """
                    SELECT DISTINCT e.norm_name FROM links l
                    JOIN entities e ON e.id = CASE WHEN l.entity_a = ? THEN l.entity_b ELSE l.entity_a END
                    WHERE l.entity_a = ? OR l.entity_b = ?
                    """,
                    (cand_id, cand_id, cand_id),
                ).fetchall()
                existing_peers = {r["norm_name"] for r in linked_peers}
                if peer_set & existing_peers:
                    self._append_aliases_non_destructive(conn, cand_id, cand["aliases"], aliases)
                    return cand_id, False

            # Evidence 4: multi-word full person/organization name of matching type (e.g. "Daniel Carter")
            if len(norm.split()) >= 2 and (cand["type"] == safe_type or safe_type == "other" or cand["type"] == "other"):
                self._append_aliases_non_destructive(conn, cand_id, cand["aliases"], aliases)
                return cand_id, False

        # No corroborating evidence -> keep as separate entity (non-destructive)
        cur = conn.execute(
            """
            INSERT INTO entities(name, norm_name, type, aliases, context_sig)
            VALUES (?, ?, ?, ?, ?)
            """,
            (name, norm, safe_type, json.dumps(aliases, ensure_ascii=False), context_sig),
        )
        new_id = int(cur.lastrowid)
        raw_terms = [norm] + [normalize_search_text(a) for a in aliases]
        terms: set[str] = set()
        for rt in raw_terms:
            if rt:
                terms.add(rt)
                folded = " ".join(tokenize_words(rt))
                if folded:
                    terms.add(folded)
        for t in terms:
            conn.execute(
                "INSERT OR IGNORE INTO entity_terms(term, entity_id) VALUES (?, ?)",
                (t, new_id),
            )
        return new_id, True

    def _append_aliases_non_destructive(
        self,
        conn: sqlite3.Connection,
        entity_id: int,
        raw_existing: str,
        new_aliases: list[str],
    ) -> None:
        if not new_aliases:
            return
        existing = parse_aliases(raw_existing)
        seen = {a.lower() for a in existing}
        added = []
        for a in new_aliases:
            if a.lower() not in seen:
                seen.add(a.lower())
                existing.append(a)
                added.append(a)
        if added:
            conn.execute(
                "UPDATE entities SET aliases = ? WHERE id = ?",
                (json.dumps(existing, ensure_ascii=False), entity_id),
            )
            for a in added:
                na = normalize_search_text(a)
                if na:
                    conn.execute(
                        "INSERT OR IGNORE INTO entity_terms(term, entity_id) VALUES (?, ?)",
                        (na, entity_id),
                    )
                    folded = " ".join(tokenize_words(na))
                    if folded:
                        conn.execute(
                            "INSERT OR IGNORE INTO entity_terms(term, entity_id) VALUES (?, ?)",
                            (folded, entity_id),
                        )

    def _expand_local_concepts(self, q_norm: str) -> list[str]:
        """Sub-millisecond concept synonym expansion for short/conceptual queries."""
        toks = content_tokens(q_norm)
        if not (1 <= len(toks) <= 5):
            return []
        out: list[str] = []
        seen: set[str] = set(toks)
        for tok in toks:
            for syn in _LOCAL_CONCEPT_SYNONYMS.get(tok, ()):
                if syn not in seen:
                    seen.add(syn)
                    out.append(syn)
            if len(tok) >= 5:
                for k, syns in _LOCAL_CONCEPT_SYNONYMS.items():
                    if k.startswith(tok[:5]) and k not in seen:
                        for syn in syns[:3]:
                            if syn not in seen:
                                seen.add(syn)
                                out.append(syn)
        return out[:8]

    def retrieve(
        self,
        text: str,
        db_path: str | None,
        top_k: int | None = None,
    ) -> str:
        """Retrieve relevant facts/chunks using hybrid lexical, vector, entity and graph search."""
        t0 = time.perf_counter()
        if not db_path:
            return _error_response("db_path is required", db_path, t0)
        if top_k is not None and top_k <= 0:
            return _error_response("top_k must be a positive integer", db_path, t0)

        try:
            resolved_db = str(Path(db_path).expanduser().resolve())
            with self._lock:
                conn = self._get_conn(db_path, create=False)
                meta = get_meta(conn)
                backend = meta.get("embedding_model", self.config.embedding_backend)
                embedder = self._get_embedder(backend)

                raw_query = "" if text is None else str(text)
                q_norm = normalize_search_text(raw_query)
                if not q_norm.strip():
                    return _json_dumps({
                        "status": "ok",
                        "db_path": str(db_path),
                        "results": [],
                        "llm_reranked": False,
                        "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    })

                sig_row = conn.execute(
                    """
                    SELECT
                        COALESCE((SELECT MAX(id) FROM chunks), 0) AS max_c,
                        COALESCE((SELECT MAX(id) FROM facts), 0) AS max_f,
                        COALESCE((SELECT MAX(id) FROM links), 0) AS max_l
                    """
                ).fetchone()
                if int(sig_row["max_c"]) == 0:
                    return _json_dumps({
                        "status": "ok",
                        "db_path": str(db_path),
                        "results": [],
                        "llm_reranked": False,
                        "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    })

                cache_sig = (
                    resolved_db,
                    self._db_versions.get(resolved_db, 0),
                    int(sig_row["max_c"]),
                    int(sig_row["max_f"]),
                    int(sig_row["max_l"]),
                )
                cache_key = (
                    cache_sig,
                    int(top_k) if top_k is not None else None,
                    raw_query.strip(),
                )
                cached = self._retrieve_cache.get(cache_key)
                if cached is not None:
                    self._retrieve_cache.move_to_end(cache_key)
                    return _json_dumps({
                        "status": "ok",
                        "db_path": str(db_path),
                        "results": [dict(r) for r in cached],
                        "llm_reranked": cache_key in self._retrieve_llm_cache,
                        "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    })

                local_syns = self._expand_local_concepts(q_norm)
                candidates = self._run_five_signal_retrieval(
                    conn=conn,
                    resolved_db=resolved_db,
                    embedder=embedder,
                    backend=backend,
                    raw_query=raw_query,
                    q_norm=q_norm,
                    expanded_terms=local_syns,
                    top_k=top_k,
                )

            # Return the hybrid ranking immediately. A single background worker
            # uses the local LLM to expand missed short queries or rerank candidates,
            # then upgrades this cache entry for subsequent identical requests.
            results = self._finalize_results(candidates, top_k=top_k)
            with self._lock:
                self._retrieve_cache[cache_key] = [dict(r) for r in results]
                if len(self._retrieve_cache) > 256:
                    evicted_key, _ = self._retrieve_cache.popitem(last=False)
                    self._retrieve_llm_cache.discard(evicted_key)

            query_word_count = len(raw_query.split())
            followup_kind = "rerank" if candidates else (
                "expand" if 1 < query_word_count <= 6 else ""
            )
            if followup_kind:
                self._schedule_llm_followup({
                    "kind": followup_kind,
                    "cache_key": cache_key,
                    "db_path": str(Path(db_path).expanduser().resolve()),
                    "backend": backend,
                    "query": raw_query,
                    "q_norm": q_norm,
                    "local_syns": local_syns,
                    "top_k": top_k,
                    "candidates": [dict(c) for c in candidates],
                })

            return _json_dumps({
                "status": "ok",
                "db_path": str(db_path),
                "results": results,
                "llm_reranked": False,
                "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
        except Exception as exc:
            return _error_response(str(exc), db_path, t0)

    def _run_five_signal_retrieval(
        self,
        conn: sqlite3.Connection,
        resolved_db: str,
        embedder: TextEmbedder,
        backend: str,
        raw_query: str,
        q_norm: str,
        expanded_terms: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        pool_size = max(
            CANDIDATE_POOL_PER_SIGNAL,
            int(top_k) if top_k is not None else CANDIDATE_POOL_PER_SIGNAL,
        )
        ranks: dict[str, dict[int, int]] = {
            "word": {},
            "trigram": {},
            "vector": {},
            "entity": {},
            "link": {},
        }
        vec_sims: dict[int, float] = {}
        chunk_vec_sims: dict[int, float] = {}
        fact_vec_sims: dict[int, float] = {}
        best_cue_idx: dict[int, int] = {}
        matched_entity_names: dict[int, list[str]] = {}
        link_paths: dict[int, list[str]] = {}
        hop_chunk_scores: dict[int, float] = {}

        q_trimmed = q_norm.strip()
        q_alnum = "".join(ch for ch in q_trimmed if ch.isalnum())
        is_short_cue = 1 <= len(q_trimmed) <= 3 and len(q_trimmed.split()) == 1
        is_historical_q = any(
            hw in q_trimmed for hw in ("before", "previously", "used to", "former", "formerly", "past", "history")
        )

        # 1. Word match (BM25) + Prefix word match for 1-3 char cues
        word_q = build_fts_word_query(q_norm)
        if is_short_cue and q_alnum:
            prefix_q = f'"{q_alnum}"*'
            try:
                rows = conn.execute(
                    """
                    SELECT chunk_id, bm25(fts_words) AS bm
                    FROM fts_words
                    WHERE fts_words MATCH ?
                    ORDER BY bm
                    LIMIT ?
                    """,
                    (prefix_q, pool_size),
                ).fetchall()
                w_rank = 1
                for row in rows:
                    w_cid = int(row["chunk_id"])
                    if w_cid not in ranks["word"]:
                        ranks["word"][w_cid] = w_rank
                        w_rank += 1
            except Exception:
                pass
        elif word_q:
            rows = conn.execute(
                """
                SELECT chunk_id, bm25(fts_words) AS bm
                FROM fts_words
                WHERE fts_words MATCH ?
                ORDER BY bm
                LIMIT ?
                """,
                (word_q, pool_size),
            ).fetchall()
            w_rank = 1
            for row in rows:
                w_cid = int(row["chunk_id"])
                if w_cid not in ranks["word"]:
                    ranks["word"][w_cid] = w_rank
                    w_rank += 1

        synonym_matched_terms: dict[int, list[str]] = {}
        if expanded_terms and not is_short_cue:
            syn_toks = [t for t in expanded_terms if t and t.isalnum()]
            if syn_toks:
                syn_q = " OR ".join(f'"{t}"' for t in syn_toks)
                try:
                    syn_rows = conn.execute(
                        """
                        SELECT chunk_id, bm25(fts_words) AS bm, text
                        FROM fts_words
                        WHERE fts_words MATCH ?
                        ORDER BY bm
                        LIMIT ?
                        """,
                        (syn_q, pool_size),
                    ).fetchall()
                    s_rank = max(8, len(ranks["word"]) + 4)
                    for row in syn_rows:
                        s_cid = int(row["chunk_id"])
                        row_txt = str(row["text"]).lower()
                        hit_syns = [t for t in syn_toks if re.search(rf"\b{re.escape(t)}\b", row_txt)]
                        if hit_syns:
                            synonym_matched_terms.setdefault(s_cid, [])
                            for hs in hit_syns:
                                if hs not in synonym_matched_terms[s_cid]:
                                    synonym_matched_terms[s_cid].append(hs)
                        if s_cid not in ranks["word"]:
                            ranks["word"][s_cid] = s_rank
                            s_rank += 1
                except sqlite3.Error:
                    pass

        # 2. Trigram match (partial words first; fallback to 3-char typo trigrams if lexical misses)
        tri_q = build_fts_trigram_query(q_norm)
        if tri_q:
            rows = conn.execute(
                """
                SELECT chunk_id, bm25(fts_trigram) AS bm
                FROM fts_trigram
                WHERE fts_trigram MATCH ?
                ORDER BY bm
                LIMIT ?
                """,
                (tri_q, pool_size),
            ).fetchall()
            for r_idx, row in enumerate(rows, start=1):
                ranks["trigram"][int(row["chunk_id"])] = r_idx

        if not is_short_cue and not ranks["word"] and not ranks["trigram"]:
            typo_q = build_fts_typo_trigram_query(q_norm)
            if typo_q:
                rows = conn.execute(
                    """
                    SELECT f.chunk_id, s.original_text, c.start, c.end
                    FROM fts_trigram f
                    JOIN chunks c ON c.id = f.chunk_id
                    JOIN sources s ON s.id = c.source_id
                    WHERE fts_trigram MATCH ?
                    ORDER BY bm25(fts_trigram)
                    LIMIT ?
                    """,
                    (typo_q, pool_size),
                ).fetchall()
                q_toks_typo = [t for t in content_tokens(q_norm) if len(t) >= 4]
                kept_rank = 1
                for row in rows:
                    cid = int(row["chunk_id"])
                    chunk_norm = normalize_search_text(row["original_text"][int(row["start"]) : int(row["end"])])
                    genuine_typo = False
                    for tok in q_toks_typo:
                        grams = [tok[i : i + 3] for i in range(len(tok) - 2)]
                        hits = sum(1 for g in grams if g in chunk_norm)
                        if hits >= max(2, (len(grams) + 1) // 2):
                            genuine_typo = True
                            break
                    if genuine_typo:
                        ranks["trigram"][cid] = kept_rank
                        kept_rank += 1

        # 3. Vector similarity via in-memory BLAS matrix multiply (chunks + precomputed facts)
        q_word_count = len(raw_query.split())
        q_chunks: list[str] = []
        if is_short_cue or q_word_count <= 14:
            q_chunks = [raw_query.strip() or raw_query]
        else:
            seen_cues: set[str] = set()
            raw_cands = extract_conversational_cues(raw_query, max_cues=3) + split_query_chunks(raw_query)
            for cand_q in raw_cands:
                c_clean = cand_q.strip()
                if not c_clean or c_clean.lower() in seen_cues:
                    continue
                c_toks = content_tokens(normalize_search_text(c_clean))
                if len(c_toks) >= 8 and len(set(c_toks)) <= 3:
                    continue
                seen_cues.add(c_clean.lower())
                q_chunks.append(c_clean)
                if len(q_chunks) >= 4:
                    break
            if not q_chunks:
                q_chunks = [raw_query]

        q_vecs = embedder.encode_queries(q_chunks)
        vec_idx = self._get_vec_index(conn, resolved_db, embedder)
        chunk_vec_sims, best_cue_idx = vec_idx.search_chunks(q_vecs, pool_size)
        fact_vec_sims = vec_idx.search_facts(q_vecs, pool_size)

        merged_vec_sims: dict[int, float] = dict(chunk_vec_sims)
        for fcid, fsim in fact_vec_sims.items():
            if fcid not in merged_vec_sims or fsim > merged_vec_sims[fcid]:
                merged_vec_sims[fcid] = fsim

        sorted_vec = sorted(merged_vec_sims.items(), key=lambda x: x[1], reverse=True)[:pool_size]
        for r_idx, (cid, sim) in enumerate(sorted_vec, start=1):
            ranks["vector"][cid] = r_idx
            vec_sims[cid] = max(0.0, float(sim))

        # 4. Entity and alias match (exact n-grams + prefix lookup for 1-3 char cues)
        ngrams = extract_query_ngrams(q_norm, max_n=4)
        matched_entities: dict[int, dict[str, Any]] = {}
        if is_short_cue and q_alnum:
            ent_rows = conn.execute(
                """
                SELECT DISTINCT e.id, e.name, et.term
                FROM entity_terms et
                JOIN entities e ON e.id = et.entity_id
                WHERE et.term LIKE ? OR et.term LIKE ?
                LIMIT 25
                """,
                (f"{q_alnum}%", f"% {q_alnum}%"),
            ).fetchall()
            for row in ent_rows:
                eid = int(row["id"])
                score = 0.85
                if eid not in matched_entities or score > matched_entities[eid]["score"]:
                    matched_entities[eid] = {"name": str(row["name"]), "score": score}
        elif ngrams:
            placeholders = ",".join("?" for _ in ngrams)
            ent_rows = conn.execute(
                f"""
                SELECT DISTINCT e.id, e.name, et.term
                FROM entity_terms et
                JOIN entities e ON e.id = et.entity_id
                WHERE et.term IN ({placeholders})
                """,
                ngrams,
            ).fetchall()
            for row in ent_rows:
                eid = int(row["id"])
                term_words = len(str(row["term"]).split())
                score = min(1.0, 0.75 + 0.1 * term_words)
                if eid not in matched_entities or score > matched_entities[eid]["score"]:
                    matched_entities[eid] = {"name": str(row["name"]), "score": score}

        if matched_entities:
            eids = list(matched_entities.keys())
            ph = ",".join("?" for _ in eids)
            m_rows = conn.execute(
                f"""
                SELECT entity_id, chunk_id
                FROM mentions
                WHERE entity_id IN ({ph})
                """,
                eids,
            ).fetchall()
            ent_chunk_scores: dict[int, float] = {}
            for row in m_rows:
                eid = int(row["entity_id"])
                cid = int(row["chunk_id"])
                ename = matched_entities[eid]["name"]
                escore = matched_entities[eid]["score"]
                matched_entity_names.setdefault(cid, [])
                if ename not in matched_entity_names[cid]:
                    matched_entity_names[cid].append(ename)
                if cid not in ent_chunk_scores or escore > ent_chunk_scores[cid]:
                    ent_chunk_scores[cid] = escore
            for r_idx, (cid, _) in enumerate(
                sorted(ent_chunk_scores.items(), key=lambda x: x[1], reverse=True)[:pool_size],
                start=1,
            ):
                ranks["entity"][cid] = r_idx

        # 5. Link walk (2-hop spreading activation, favoring active connections over superseded ones)
        if matched_entities:
            activated: dict[int, float] = {eid: info["score"] for eid, info in matched_entities.items()}
            entity_names_cache: dict[int, str] = {eid: info["name"] for eid, info in matched_entities.items()}

            frontier: dict[int, float] = dict(activated)
            for _step in (1, 2):
                if not frontier:
                    break
                f_ids = list(frontier.keys())
                ph = ",".join("?" for _ in f_ids)
                link_rows = conn.execute(
                    f"""
                    SELECT l.entity_a, l.entity_b, l.relation, l.weight, l.chunk_id,
                           COALESCE(l.status, 'active') AS status,
                           ea.name AS name_a, eb.name AS name_b
                    FROM links l
                    JOIN entities ea ON ea.id = l.entity_a
                    JOIN entities eb ON eb.id = l.entity_b
                    WHERE l.entity_a IN ({ph}) OR l.entity_b IN ({ph})
                    """,
                    f_ids + f_ids,
                ).fetchall()

                next_frontier: dict[int, float] = {}
                for row in link_rows:
                    ea = int(row["entity_a"])
                    eb = int(row["entity_b"])
                    rel = str(row["relation"])
                    l_status = str(row["status"])
                    if l_status == "updated" and not is_historical_q:
                        weight = max(0.08, min(0.4, float(row["weight"])))
                    else:
                        weight = max(0.1, min(1.0, float(row["weight"])))
                    l_cid = int(row["chunk_id"])
                    entity_names_cache[ea] = str(row["name_a"])
                    entity_names_cache[eb] = str(row["name_b"])

                    pairs = []
                    if ea in frontier:
                        pairs.append((ea, eb, f"{row['name_a']} -> {rel} -> {row['name_b']}"))
                    if eb in frontier:
                        pairs.append((eb, ea, f"{row['name_b']} <- {rel} <- {row['name_a']}"))

                    for src_eid, dst_eid, path_str in pairs:
                        decayed = frontier[src_eid] * 0.5 * weight
                        if decayed <= 0.05:
                            continue
                        if l_cid not in hop_chunk_scores or decayed > hop_chunk_scores[l_cid]:
                            hop_chunk_scores[l_cid] = decayed
                        link_paths.setdefault(l_cid, [])
                        if path_str not in link_paths[l_cid]:
                            link_paths[l_cid].append(path_str)
                        if dst_eid not in activated or decayed > activated[dst_eid]:
                            activated[dst_eid] = decayed
                            next_frontier[dst_eid] = decayed

                if next_frontier:
                    nf_ids = list(next_frontier.keys())
                    nf_ph = ",".join("?" for _ in nf_ids)
                    nf_mentions = conn.execute(
                        f"SELECT entity_id, chunk_id FROM mentions WHERE entity_id IN ({nf_ph})",
                        nf_ids,
                    ).fetchall()
                    for m_row in nf_mentions:
                        m_eid = int(m_row["entity_id"])
                        m_cid = int(m_row["chunk_id"])
                        m_score = next_frontier[m_eid]
                        if m_cid not in hop_chunk_scores or m_score > hop_chunk_scores[m_cid]:
                            hop_chunk_scores[m_cid] = m_score
                        ename = entity_names_cache.get(m_eid, "")
                        if ename:
                            link_paths.setdefault(m_cid, [])
                            tag = f"Related to {ename}"
                            if tag not in link_paths[m_cid]:
                                link_paths[m_cid].append(tag)

                frontier = next_frontier

            for r_idx, (cid, _) in enumerate(
                sorted(hop_chunk_scores.items(), key=lambda x: x[1], reverse=True)[:pool_size],
                start=1,
            ):
                ranks["link"][cid] = r_idx

        all_cids: set[int] = set()
        for sig_map in ranks.values():
            all_cids.update(sig_map.keys())
        if not all_cids and not is_short_cue:
            return []

        superseded_chunks: set[int] = set()
        active_superseding_chunks: set[int] = set()
        chunk_map: dict[int, sqlite3.Row] = {}
        facts_by_chunk: dict[int, list[sqlite3.Row]] = {}

        if all_cids:
            all_cids_list = sorted(all_cids)
            all_ph = ",".join("?" for _ in all_cids_list)

            chunk_rows = conn.execute(
                f"""
                SELECT c.id AS chunk_id, c.source_id, c.start, c.end, c.enriched,
                       s.original_text, s.created_at
                FROM chunks c
                JOIN sources s ON s.id = c.source_id
                WHERE c.id IN ({all_ph})
                """,
                all_cids_list,
            ).fetchall()
            chunk_map = {int(r["chunk_id"]): r for r in chunk_rows}

            fact_rows = conn.execute(
                f"""
                SELECT id, chunk_id, statement, kind, COALESCE(status, 'active') AS status
                FROM facts
                WHERE chunk_id IN ({all_ph})
                ORDER BY CASE WHEN COALESCE(status, 'active') = 'active' THEN 0 ELSE 1 END, id ASC
                """,
                all_cids_list,
            ).fetchall()
            for fr in fact_rows:
                facts_by_chunk.setdefault(int(fr["chunk_id"]), []).append(fr)

            if not is_historical_q:
                chunk_status_counts: dict[int, list[int]] = {}
                for fr in fact_rows:
                    fcid = int(fr["chunk_id"])
                    entry = chunk_status_counts.setdefault(fcid, [0, 0])
                    entry[0] += 1
                    if str(fr["status"]) == "active":
                        entry[1] += 1
                for fcid, (cnt, act_cnt) in chunk_status_counts.items():
                    if cnt > 0 and act_cnt == 0:
                        superseded_chunks.add(fcid)

                lk_st_rows = conn.execute(
                    f"""
                    SELECT chunk_id,
                           MAX(CASE WHEN COALESCE(status, 'active') = 'updated' THEN 1 ELSE 0 END) AS has_updated_lk,
                           MAX(CASE WHEN COALESCE(status, 'active') = 'active' AND relation NOT LIKE 'previously_%' AND relation != 'associates_with' THEN 1 ELSE 0 END) AS has_active_lk
                    FROM links
                    WHERE chunk_id IN ({all_ph})
                    GROUP BY chunk_id
                    """,
                    all_cids_list,
                ).fetchall()
                for lsr in lk_st_rows:
                    if int(lsr["has_updated_lk"]) == 1 and int(lsr["has_active_lk"]) == 0:
                        superseded_chunks.add(int(lsr["chunk_id"]))

                sup_rows = conn.execute(
                    f"""
                    SELECT DISTINCT nl.chunk_id
                    FROM links ol
                    JOIN links nl ON nl.id = ol.superseded_by
                    WHERE ol.superseded_by IS NOT NULL
                      AND COALESCE(nl.status, 'active') = 'active'
                      AND nl.chunk_id IN ({all_ph})
                    """,
                    all_cids_list,
                ).fetchall()
                for srr in sup_rows:
                    active_superseding_chunks.add(int(srr["chunk_id"]))

        q_tok_list = content_tokens(q_norm)
        q_tokens = set(q_tok_list)
        specific_q_toks = [t for t in q_tok_list if t not in _GENERIC_QUERY_WORDS]
        generic_q_toks = [t for t in q_tok_list if t in _GENERIC_QUERY_WORDS]
        total_q_weight = sum(
            0.30 if t in _GENERIC_QUERY_WORDS else (1.25 if len(t) >= 6 else 1.0)
            for t in q_tok_list
        ) or 1.0

        # Unified high-recall retrieval uses the more permissive semantic gate.
        min_vec_gate = 0.46 if backend == "bge-small-en-v1.5" else 0.44
        median_vec = float(np.median(list(vec_sims.values()))) if len(vec_sims) >= 3 else 0.0
        is_conversational = len(q_chunks) > 1 or q_word_count >= 12

        # Named entity specificity hint: if query explicitly asks about a named entity in the DB
        matched_entity_norms = {normalize_search_text(info["name"]) for info in matched_entities.values()}

        scored: list[tuple[int, float, list[str]]] = []
        for cid in all_cids:
            crow = chunk_map.get(cid)
            if crow is None:
                continue
            orig_txt = str(crow["original_text"])
            chunk_slice = orig_txt[int(crow["start"]) : int(crow["end"])]
            c_facts = facts_by_chunk.get(cid, [])
            active_stmt_txt = " ".join(
                str(cf["statement"]) for cf in c_facts if str(cf["status"]) == "active"
            )
            cand_norm = normalize_search_text(f"{chunk_slice} {active_stmt_txt}")
            cand_tok_set = set(content_tokens(cand_norm))

            # Compute specificity-weighted token overlap + stem overlap (6+ chars to avoid 5-char music/musical false match)
            matched_specific = 0
            matched_generic = 0
            matched_weight = 0.0
            for t in specific_q_toks:
                w = 1.25 if len(t) >= 6 else 1.0
                if t in cand_tok_set:
                    matched_specific += 1
                    matched_weight += w
                elif len(t) >= 6 and any(ct.startswith(t[:6]) or (len(ct) >= 6 and t.startswith(ct[:6])) for ct in cand_tok_set):
                    matched_specific += 1
                    matched_weight += 0.65 * w
            for t in generic_q_toks:
                if t in cand_tok_set:
                    matched_generic += 1
                    matched_weight += 0.30

            spec_cov = min(1.0, matched_weight / total_q_weight)

            matched_by: list[str] = []
            rrf_sum = 0.0
            for sig_name in ("entity", "link", "vector", "word", "trigram"):
                rk = ranks[sig_name].get(cid)
                if rk is not None:
                    matched_by.append(sig_name)
                    rrf_sum += _SIGNAL_WEIGHTS[sig_name] / (RRF_K + rk)

            v_sim = vec_sims.get(cid, 0.0)
            has_synonym_hit = bool(synonym_matched_terms.get(cid))
            has_meaningful_word = (
                "word" in matched_by
                and (is_short_cue or matched_specific >= 1 or matched_generic >= 2 or has_synonym_hit)
            )
            has_strong_lexical = (
                has_meaningful_word
                or ("entity" in matched_by)
                or ("link" in matched_by)
            )

            if not is_short_cue and not has_strong_lexical:
                if "word" in matched_by and not has_meaningful_word:
                    if v_sim < min_vec_gate:
                        continue
                elif matched_by == ["vector"]:
                    if len(vec_sims) >= 3:
                        margin_floor = 0.38 if is_conversational else 0.44
                        strong_margin = v_sim >= margin_floor and (v_sim - median_vec) >= 0.08
                        if v_sim < min_vec_gate and not strong_margin:
                            continue
                    else:
                        if v_sim < 0.46:
                            continue
                elif matched_by == ["trigram"] and ranks["trigram"][cid] > 8:
                    continue
                elif "trigram" in matched_by and "vector" in matched_by and v_sim < 0.40:
                    continue

            # Semantic component (meaning carries primary weight over incidental entity/keyword overlap)
            sem_strength = max(0.0, min(1.0, (v_sim - 0.30) / 0.58)) if v_sim > 0 else 0.0

            # Specificity, entity, link, and concept evidence
            ent_bonus = 0.0
            if "entity" in matched_by:
                ent_bonus = 0.24 + 0.14 * min(1.0, len(matched_entity_names.get(cid, [])) / max(1, len(matched_entity_norms)))
            link_bonus = 0.0
            if "link" in matched_by:
                link_act = hop_chunk_scores.get(cid, 0.45)
                link_bonus = 0.32 + 0.28 * min(1.0, link_act)
            syn_bonus = 0.42 if has_synonym_hit else 0.0

            evidence_score = min(1.0, spec_cov * 0.78 + ent_bonus + link_bonus + syn_bonus)
            rrf_norm = rrf_sum / _MAX_RRF_NORM

            if cid in superseded_chunks:
                update_adj = -0.25
            elif cid in active_superseding_chunks:
                update_adj = 0.09
            else:
                update_adj = 0.0

            # Quality adjustment: reward informative declarative answers; penalize questions & dialogue backchannels
            active_stmts_for_q = [str(cf["statement"]) for cf in c_facts if str(cf["status"]) == "active"]
            if active_stmts_for_q:
                util_adj = max(fact_utility_adjustment(st) for st in active_stmts_for_q)
            else:
                util_adj = fact_utility_adjustment(chunk_slice)

            ent_miss_adj = -0.08 if (matched_entity_norms and "entity" not in matched_by and "link" not in matched_by and spec_cov < 0.25) else 0.0

            raw_rel = (
                0.60 * sem_strength
                + 0.28 * evidence_score
                + 0.12 * rrf_norm
                + util_adj
                + update_adj
                + ent_miss_adj
            )
            if "link" in matched_by and hop_chunk_scores.get(cid, 0.0) >= 0.20:
                raw_rel = max(raw_rel, 0.44 + 0.18 * min(1.0, hop_chunk_scores[cid]))
            if has_synonym_hit and "vector" in matched_by and v_sim >= 0.45:
                raw_rel = max(raw_rel, 0.56 + 0.25 * (v_sim - 0.45))

            relevance = max(0.05, min(0.99, round(raw_rel, 4)))
            if is_short_cue and has_strong_lexical and relevance < 0.45:
                relevance = 0.45
            scored.append((cid, relevance, matched_by))

        # Single-letter / ultra-short cue guarantee
        if is_short_cue and not any(rel >= DEFAULT_RELEVANCE_THRESHOLD for _, rel, _ in scored):
            fb_rows = conn.execute(
                """
                SELECT c.id AS chunk_id
                FROM chunks c
                JOIN sources s ON s.id = c.source_id
                ORDER BY COALESCE(s.seen_count, 1) DESC, c.id DESC
                LIMIT 8
                """
            ).fetchall()
            existing_scored = {cid for cid, _, _ in scored}
            for idx_fb, r in enumerate(fb_rows):
                fb_cid = int(r["chunk_id"])
                if fb_cid not in existing_scored:
                    scored.append((fb_cid, round(max(0.41, 0.48 - 0.01 * idx_fb), 4), ["vector"]))

        scored.sort(key=lambda x: x[1], reverse=True)
        top_scored = scored[: pool_size * 5]
        if not top_scored:
            return []

        # Backfill chunk_map / facts_by_chunk if single-letter fallback added new cids
        missing_cids = [x[0] for x in top_scored if x[0] not in chunk_map]
        if missing_cids:
            mph = ",".join("?" for _ in missing_cids)
            for r in conn.execute(
                f"""
                SELECT c.id AS chunk_id, c.source_id, c.start, c.end, c.enriched,
                       s.original_text, s.created_at
                FROM chunks c
                JOIN sources s ON s.id = c.source_id
                WHERE c.id IN ({mph})
                """,
                missing_cids,
            ).fetchall():
                chunk_map[int(r["chunk_id"])] = r
            for fr in conn.execute(
                f"""
                SELECT id, chunk_id, statement, kind, COALESCE(status, 'active') AS status
                FROM facts
                WHERE chunk_id IN ({mph})
                ORDER BY CASE WHEN COALESCE(status, 'active') = 'active' THEN 0 ELSE 1 END, id ASC
                """,
                missing_cids,
            ).fetchall():
                facts_by_chunk.setdefault(int(fr["chunk_id"]), []).append(fr)

        src_ids_present = sorted({int(chunk_map[c]["source_id"]) for c in (x[0] for x in top_scored) if c in chunk_map})

        q_intents = detect_query_intents(raw_query)
        is_explicit_attr_lookup = bool(q_intents) and len(raw_query.split()) <= 10 and (
            len(q_intents) >= 2
            or raw_query.rstrip().endswith("?")
            or any(
                raw_query.lstrip().lower().startswith(pw)
                for pw in ("what ", "who ", "where ", "when ", "name", "birthday", "age", "email", "phone")
            )
        )
        max_per_source = 5 if (len(src_ids_present) <= 1 and is_conversational) else 1
        facts_by_source: dict[int, list[str]] = {}
        if src_ids_present and not is_short_cue and (is_explicit_attr_lookup or max_per_source == 1):
            sph = ",".join("?" for _ in src_ids_present[:20])
            status_filter = "" if is_historical_q else "AND COALESCE(f.status, 'active') = 'active'"
            sf_rows = conn.execute(
                f"""
                SELECT c.source_id, f.statement
                FROM facts f
                JOIN chunks c ON c.id = f.chunk_id
                WHERE c.source_id IN ({sph}) {status_filter}
                ORDER BY CASE WHEN COALESCE(f.status, 'active') = 'active' THEN 0 ELSE 1 END, f.id ASC
                """,
                src_ids_present[:20],
            ).fetchall()
            for sfr in sf_rows:
                facts_by_source.setdefault(int(sfr["source_id"]), []).append(str(sfr["statement"]))

        primary_q_vec = q_vecs[0] if len(q_vecs) > 0 else None

        # Source deduplication & diversity:
        # - For any multi-source retrieval (len(src_ids_present) >= 2), keep at most 1 highest-value fact per source
        #   so we never repeat the same full conversation across results.
        # - For single-source long conversational recall (len == 1), surface multiple distinct topic traces.
        ordered_candidates: list[tuple[int, float, list[str]]] = []
        pass1_cids: set[int] = set()
        seen_sources: set[int] = set()
        per_source_counts: dict[int, int] = {}

        for item in top_scored:
            cid = item[0]
            crow = chunk_map.get(cid)
            if crow is None:
                continue
            src_id = int(crow["source_id"])
            if src_id not in seen_sources:
                seen_sources.add(src_id)
                pass1_cids.add(cid)
                per_source_counts[src_id] = 1
                ordered_candidates.append(item)

        if max_per_source > 1:
            for item in top_scored:
                cid = item[0]
                if cid in pass1_cids:
                    continue
                crow = chunk_map.get(cid)
                if crow is None:
                    continue
                src_id = int(crow["source_id"])
                if per_source_counts.get(src_id, 0) >= max_per_source:
                    continue
                per_source_counts[src_id] = per_source_counts.get(src_id, 0) + 1
                ordered_candidates.append(item)
            ordered_candidates.sort(key=lambda x: x[1], reverse=True)

        hydrated: list[dict[str, Any]] = []
        seen_fact_keys: set[tuple[int, str]] = set()
        seen_fact_token_sets: list[tuple[int, set[str]]] = []
        seen_source_text_ids: set[int] = set()
        seen_source_pool_focus: dict[int, str] = {}

        for cid, rel, matched_by in ordered_candidates:
            crow = chunk_map.get(cid)
            if crow is None:
                continue
            src_id = int(crow["source_id"])
            orig = str(crow["original_text"])
            chunk_slice = orig[int(crow["start"]) : int(crow["end"])]
            stored_at = str(crow["created_at"])

            c_facts = facts_by_chunk.get(cid, [])
            active_c_facts = [cf for cf in c_facts if str(cf["status"]) == "active"]
            chosen_c_facts = active_c_facts if (active_c_facts and not is_historical_q) else c_facts

            src_facts = facts_by_source.get(src_id, [])
            use_source_pool = (
                (is_explicit_attr_lookup or max_per_source == 1)
                and 1 < len(src_facts) <= 40
                and not is_short_cue
            )
            candidate_stmts = src_facts if use_source_pool else [str(cf["statement"]) for cf in chosen_c_facts]

            cue_idx = best_cue_idx.get(cid, 0)
            cue_vec = q_vecs[cue_idx] if len(q_vecs) > cue_idx else primary_q_vec
            cue_raw = q_chunks[cue_idx] if len(q_chunks) > cue_idx else raw_query

            if (
                not is_short_cue
                and len(hydrated) < 5
                and cue_vec is not None
                and (use_source_pool or (len(candidate_stmts) > 1 and not is_conversational) or (len(q_intents) >= 2 and orig != chunk_slice and is_explicit_attr_lookup))
            ):
                if use_source_pool and src_id in seen_source_pool_focus:
                    fact_text = seen_source_pool_focus[src_id]
                else:
                    fact_text = select_focused_answer(
                        raw_query=raw_query if use_source_pool else cue_raw,
                        q_vec=primary_q_vec if (use_source_pool and primary_q_vec is not None) else cue_vec,
                        candidate_facts=candidate_stmts,
                        chunk_slice=chunk_slice,
                        embedder=embedder,
                        precomputed_vectors=vec_idx.fact_vec_by_stmt,
                    )
                    if use_source_pool:
                        seen_source_pool_focus[src_id] = fact_text
                kind = str(chosen_c_facts[0]["kind"]) if chosen_c_facts else "stated"
            elif chosen_c_facts:
                best_fact = chosen_c_facts[0]
                if len(chosen_c_facts) > 1:
                    best_f_score = -1.0
                    f_qvec = cue_vec if cue_vec is not None else primary_q_vec
                    for cf in chosen_c_facts:
                        st_str = str(cf["statement"])
                        ftoks = set(content_tokens(normalize_search_text(st_str)))
                        ov = float(len(q_tokens & ftoks)) / max(1, len(q_tokens)) if q_tokens else 0.0
                        fvec = vec_idx.fact_vec_by_stmt.get(st_str)
                        v_bonus = float(np.dot(f_qvec, fvec)) if (f_qvec is not None and fvec is not None) else 0.0
                        sc = 0.72 * v_bonus + 0.35 * ov + fact_utility_adjustment(st_str)
                        if sc > best_f_score:
                            best_f_score = sc
                            best_fact = cf
                fact_text = str(best_fact["statement"])
                kind = str(best_fact["kind"])
            else:
                fact_text = chunk_slice
                kind = "stated"

            fact_key = (src_id, fact_text.strip().lower())
            if fact_key in seen_fact_keys:
                continue
            f_toks = set(content_tokens(normalize_search_text(fact_text)))
            if f_toks and any(
                (prev_sid == src_id and (len(f_toks & prev_toks) / max(1, min(len(f_toks), len(prev_toks))) >= 0.72))
                for prev_sid, prev_toks in seen_fact_token_sets
            ):
                continue
            seen_fact_keys.add(fact_key)
            if f_toks:
                seen_fact_token_sets.append((src_id, f_toks))

            if src_id in seen_source_text_ids:
                source_text_out = chunk_slice if chunk_slice != orig else f"[Same as Source #{src_id} above]"
            else:
                seen_source_text_ids.add(src_id)
                source_text_out = orig

            why = self._compose_why(
                matched_by=matched_by,
                entities=matched_entity_names.get(cid, []),
                links=link_paths.get(cid, []),
                q_tokens=q_tokens,
                chunk_slice=chunk_slice,
                v_sim=vec_sims.get(cid, 0.0),
                is_superseded=(cid in superseded_chunks),
                is_short_cue=is_short_cue,
                synonym_terms=synonym_matched_terms.get(cid, []),
            )
            fact_display = re.sub(r'^(?:\*\*)?[A-Za-z][A-Za-z0-9 _.\-()]{0,28}:\*\*\s*"?', "", fact_text.strip())
            fact_display = re.sub(r'"\.$', ".", fact_display).strip() or fact_text
            hydrated.append({
                "id": cid,
                "fact": fact_display,
                "kind": kind,
                "why": why,
                "relevance": float(rel),
                "matched_by": matched_by,
                "source_id": src_id,
                "source_text": source_text_out,
                "stored_at": stored_at,
            })

        return hydrated

    def _compose_why(
        self,
        matched_by: list[str],
        entities: list[str],
        links: list[str],
        q_tokens: set[str],
        chunk_slice: str,
        v_sim: float,
        is_superseded: bool = False,
        is_short_cue: bool = False,
        synonym_terms: list[str] | None = None,
    ) -> str:
        reasons: list[str] = []
        if "entity" in matched_by and entities:
            reasons.append(f"Same entity ({', '.join(entities[:2])})")
        if "link" in matched_by and links:
            reasons.append(f"Linked via {links[0]}")
        if "word" in matched_by:
            ctoks = set(content_tokens(normalize_search_text(chunk_slice)))
            shared = sorted(q_tokens & ctoks)[:3]
            if shared:
                reasons.append(f"Shared terms ({', '.join(shared)})")
            elif synonym_terms:
                reasons.append(f"Related concept ({', '.join(synonym_terms[:2])})")
            elif is_short_cue:
                reasons.append("Prefix cue match")
            else:
                reasons.append("Exact word match")
        if "trigram" in matched_by and "word" not in matched_by:
            reasons.append("Partial/fuzzy word match")
        if "vector" in matched_by:
            if v_sim > 0:
                reasons.append(f"Similar meaning ({v_sim:.2f})")
            elif is_short_cue:
                reasons.append("Active memory association")
        if is_superseded:
            reasons.append("Earlier memory (updated by newer record)")
        return "; ".join(reasons) if reasons else "Matched memory signals"

    def _schedule_llm_followup(self, task: dict[str, Any]) -> None:
        """Queue one asynchronous LLM pass without delaying the retrieval response."""
        cache_key = task["cache_key"]
        with self._llm_followup_lock:
            # Keep the optional LLM queue bounded so a burst of unique queries
            # cannot create unbounded work or memory pressure.
            if (
                self._closed
                or cache_key in self._llm_followup_inflight
                or len(self._llm_followup_inflight) >= 4
            ):
                return
            self._llm_followup_inflight.add(cache_key)
            if self._llm_followup_thread is None or not self._llm_followup_thread.is_alive():
                self._llm_followup_thread = threading.Thread(
                    target=self._llm_followup_loop,
                    name="memory-llm-followup",
                    daemon=True,
                )
                self._llm_followup_thread.start()
            self._llm_followup_queue.put(task)

    def _llm_followup_loop(self) -> None:
        while not self._closed:
            try:
                task = self._llm_followup_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if task is None or self._closed:
                break
            cache_key = task["cache_key"]
            # Yield to the latency-critical path before running CPU-intensive inference.
            time.sleep(0.5)
            try:
                if not self._closed:
                    self._process_llm_followup(task)
            except Exception:
                # The deterministic result remains cached and usable if the optional
                # LLM is unavailable or fails to produce a valid response.
                pass
            finally:
                with self._llm_followup_lock:
                    self._llm_followup_inflight.discard(cache_key)

    def _process_llm_followup(self, task: dict[str, Any]) -> None:
        cache_key = task["cache_key"]
        cache_sig = cache_key[0]
        resolved_db = str(task["db_path"])
        expected_db_version = int(cache_sig[1])
        candidates = [dict(c) for c in task.get("candidates", [])]

        if task["kind"] == "expand":
            llm = self._get_llm()
            llm_terms = llm.expand_query(str(task["query"]))
            if not llm_terms or self._closed:
                return
            with self._lock:
                if self._closed or self._db_versions.get(resolved_db, 0) != expected_db_version:
                    return
                conn = self._get_conn(resolved_db, create=False)
                embedder = self._get_embedder(str(task["backend"]))
                candidates = self._run_five_signal_retrieval(
                    conn=conn,
                    resolved_db=resolved_db,
                    embedder=embedder,
                    backend=str(task["backend"]),
                    raw_query=str(task["query"]),
                    q_norm=str(task["q_norm"]),
                    expanded_terms=list(dict.fromkeys(list(task.get("local_syns", [])) + llm_terms)),
                    top_k=task.get("top_k"),
                )

        llm_reranked = False
        if candidates:
            candidates, llm_reranked = self._rerank_candidates(str(task["query"]), candidates)
        results = self._finalize_results(candidates, task.get("top_k"))

        with self._lock:
            if self._closed or self._db_versions.get(resolved_db, 0) != expected_db_version:
                return
            if cache_key not in self._retrieve_cache:
                return
            self._retrieve_cache[cache_key] = [dict(r) for r in results]
            self._retrieve_cache.move_to_end(cache_key)
            if llm_reranked:
                self._retrieve_llm_cache.add(cache_key)

    def _rerank_candidates(
        self,
        query: str,
        candidates: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], bool]:
        """Rerank only the strongest candidates with the local LLM when available."""
        if not candidates:
            return candidates, False
        try:
            llm = self._get_llm()
            evaluation = llm.evaluate_candidates(
                query,
                [{"id": int(c["id"]), "fact": str(c["fact"])} for c in candidates[:5]],
            )
        except Exception:
            return candidates, False

        llm_scores: dict[int, tuple[float, str]] = {}
        for item in evaluation.get("ranked", []) if isinstance(evaluation, dict) else []:
            try:
                llm_scores[int(item["id"])] = (
                    max(0.0, min(1.0, float(item.get("relevance", 0.0)))),
                    str(item.get("why", "")).strip(),
                )
            except (KeyError, TypeError, ValueError):
                continue
        if not llm_scores:
            return candidates, False

        ranked: list[tuple[int, dict[str, Any]]] = []
        for original_rank, item in enumerate(candidates):
            updated = dict(item)
            match = llm_scores.get(int(item["id"]))
            if match:
                llm_score, llm_why = match
                updated["_combined_relevance"] = 0.72 * float(item["relevance"]) + 0.28 * llm_score
                if llm_why:
                    updated["why"] = f"{item['why']}; LLM: {llm_why}"
            else:
                updated["_combined_relevance"] = float(item["relevance"])
            ranked.append((original_rank, updated))
        ranked.sort(key=lambda pair: (float(pair[1]["_combined_relevance"]), -pair[0]), reverse=True)
        output = []
        for _, item in ranked:
            item["relevance"] = float(item.pop("_combined_relevance"))
            output.append(item)
        return output, True

    def _finalize_results(self, candidates: list[dict[str, Any]], top_k: int | None) -> list[dict[str, Any]]:
        if top_k is not None:
            selected = candidates[: int(top_k)]
        else:
            selected = [c for c in candidates if c["relevance"] >= DEFAULT_RELEVANCE_THRESHOLD][
                :MAX_RETURNED_RESULTS
            ]

        out: list[dict[str, Any]] = []
        for idx, c in enumerate(selected, start=1):
            out.append({
                "rank": idx,
                "fact": c["fact"],
                "kind": c["kind"],
                "why": c["why"],
                "relevance": round(float(c["relevance"]), 4),
                "matched_by": list(c["matched_by"]),
                "source_id": int(c["source_id"]),
                "source_text": c["source_text"],
                "stored_at": c["stored_at"],
            })
        return out

    def remember(
        self,
        text: str,
        db_path: str | None = None,
        top_k: int | None = None,
        enrich: bool = True,
        async_enrich: bool = True,
    ) -> str:
        """Retrieve matching memories first, then ingest the supplied text."""
        t0 = time.perf_counter()
        try:
            if not db_path:
                new_db = f"memory_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.db"
                ing_data = json.loads(
                    self.ingest(text=text, db_path=new_db, enrich=enrich, async_enrich=async_enrich)
                )
                if ing_data.get("status") != "ok":
                    return _json_dumps(ing_data)
                return _json_dumps({
                    "status": "ok",
                    "db_path": new_db,
                    "results": [],
                    "llm_reranked": False,
                    "ingest": ing_data,
                    "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                })

            db_file = Path(db_path)
            if db_file.exists():
                ret_data = json.loads(self.retrieve(text=text, db_path=db_path, top_k=top_k))
                if ret_data.get("status") != "ok":
                    return _json_dumps(ret_data)
                results = ret_data["results"]
                llm_reranked = bool(ret_data.get("llm_reranked", False))
            else:
                results = []
                llm_reranked = False

            ing_data = json.loads(
                self.ingest(text=text, db_path=db_path, enrich=enrich, async_enrich=async_enrich)
            )
            if ing_data.get("status") != "ok":
                return _json_dumps(ing_data)

            return _json_dumps({
                "status": "ok",
                "db_path": str(db_path),
                "results": results,
                "llm_reranked": llm_reranked,
                "ingest": ing_data,
                "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
        except Exception as exc:
            return _error_response(str(exc), db_path, t0)
