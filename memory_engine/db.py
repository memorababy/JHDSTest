"""SQLite storage layer with FTS5 word index, trigram index, sqlite-vec, and graph tables."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import sqlite_vec

from .config import EMBEDDING_MODELS, SCHEMA_VERSION

VALID_ENTITY_TYPES = frozenset({
    "person",
    "place",
    "organization",
    "object",
    "concept",
    "theory",
    "event",
    "other",
})


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def open_db(db_path: str | Path, vector_size: int | None = None, embedding_model: str | None = None) -> sqlite3.Connection:
    """Open or initialize a self-contained SQLite memory database."""
    path = Path(db_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        str(path),
        timeout=30.0,
        isolation_level=None,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA mmap_size=67108864")  # 64 MB mmap cap to keep RAM predictable

    _ensure_schema(conn, vector_size=vector_size, embedding_model=embedding_model)
    return conn


def _ensure_schema(
    conn: sqlite3.Connection,
    vector_size: int | None = None,
    embedding_model: str | None = None,
) -> None:
    has_meta = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
    ).fetchone()

    if has_meta:
        _migrate_schema(conn)
        return

    model_name = embedding_model or "bge-small-en-v1.5"
    dim = vector_size or EMBEDDING_MODELS[model_name]["vector_size"]

    with transaction(conn):
        conn.execute(
            """
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_text TEXT NOT NULL,
                search_text TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                seen_count INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE ingest_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content_hash TEXT NOT NULL UNIQUE,
                raw_text TEXT NOT NULL,
                effort TEXT NOT NULL DEFAULT 'high',
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_ingest_jobs_attempts ON ingest_jobs(attempts, id)")

        conn.execute(
            """
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL REFERENCES sources(id),
                start INTEGER NOT NULL,
                end INTEGER NOT NULL,
                enriched INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute("CREATE INDEX idx_chunks_source ON chunks(source_id)")
        conn.execute("CREATE INDEX idx_chunks_enriched ON chunks(enriched)")

        conn.execute(
            """
            CREATE VIRTUAL TABLE fts_words USING fts5(
                chunk_id UNINDEXED,
                text,
                tokenize='unicode61'
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE fts_trigram USING fts5(
                chunk_id UNINDEXED,
                text,
                tokenize='trigram'
            )
            """
        )
        conn.execute(
            f"""
            CREATE VIRTUAL TABLE vec_chunks USING vec0(
                chunk_id INTEGER PRIMARY KEY,
                embedding float[{int(dim)}] distance_metric=cosine
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                norm_name TEXT NOT NULL,
                type TEXT NOT NULL CHECK(type IN ('person','place','organization','object','concept','theory','event','other')),
                aliases TEXT NOT NULL DEFAULT '[]',
                context_sig TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute("CREATE INDEX idx_entities_norm ON entities(norm_name)")

        conn.execute(
            """
            CREATE TABLE entity_terms (
                term TEXT NOT NULL,
                entity_id INTEGER NOT NULL REFERENCES entities(id),
                PRIMARY KEY (term, entity_id)
            )
            """
        )
        conn.execute("CREATE INDEX idx_entity_terms_term ON entity_terms(term)")

        conn.execute(
            """
            CREATE TABLE mentions (
                entity_id INTEGER NOT NULL REFERENCES entities(id),
                chunk_id INTEGER NOT NULL REFERENCES chunks(id),
                PRIMARY KEY (entity_id, chunk_id)
            )
            """
        )
        conn.execute("CREATE INDEX idx_mentions_chunk ON mentions(chunk_id)")

        conn.execute(
            """
            CREATE TABLE links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_a INTEGER NOT NULL REFERENCES entities(id),
                entity_b INTEGER NOT NULL REFERENCES entities(id),
                relation TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                chunk_id INTEGER NOT NULL REFERENCES chunks(id),
                status TEXT NOT NULL DEFAULT 'active',
                superseded_by INTEGER,
                created_at TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute("CREATE INDEX idx_links_a ON links(entity_a)")
        conn.execute("CREATE INDEX idx_links_b ON links(entity_b)")
        conn.execute("CREATE INDEX idx_links_chunk ON links(chunk_id)")

        conn.execute(
            """
            CREATE TABLE facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id INTEGER NOT NULL REFERENCES chunks(id),
                statement TEXT NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('stated', 'inferred')),
                status TEXT NOT NULL DEFAULT 'active',
                superseded_by INTEGER
            )
            """
        )
        conn.execute("CREATE INDEX idx_facts_chunk ON facts(chunk_id)")
        conn.execute("CREATE INDEX idx_facts_status ON facts(chunk_id, status)")

        conn.execute(
            """
            CREATE TABLE fact_vectors (
                fact_id INTEGER PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
                embedding BLOB NOT NULL
            )
            """
        )
        conn.execute(
            f"""
            CREATE VIRTUAL TABLE vec_facts USING vec0(
                fact_id INTEGER PRIMARY KEY,
                embedding float[{int(dim)}] distance_metric=cosine,
                chunk_id INTEGER
            )
            """
        )

        meta_rows = [
            ("schema_version", SCHEMA_VERSION),
            ("embedding_model", model_name),
            ("vector_size", str(dim)),
            ("created_at", utc_now_iso()),
        ]
        conn.executemany("INSERT INTO meta(key, value) VALUES (?, ?)", meta_rows)


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Safely upgrade existing SQLite databases with memory consolidation and precomputed fact vectors."""
    link_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(links)").fetchall()}
    fact_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(facts)").fetchall()}
    tables = {
        str(r["name"])
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    stmts: list[str] = []
    if "status" not in link_cols:
        stmts.append("ALTER TABLE links ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
    if "superseded_by" not in link_cols:
        stmts.append("ALTER TABLE links ADD COLUMN superseded_by INTEGER")
    if "created_at" not in link_cols:
        stmts.append("ALTER TABLE links ADD COLUMN created_at TEXT NOT NULL DEFAULT ''")
    if "status" not in fact_cols:
        stmts.append("ALTER TABLE facts ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
    if "superseded_by" not in fact_cols:
        stmts.append("ALTER TABLE facts ADD COLUMN superseded_by INTEGER")
    if "fact_vectors" not in tables:
        stmts.append(
            """
            CREATE TABLE IF NOT EXISTS fact_vectors (
                fact_id INTEGER PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
                embedding BLOB NOT NULL
            )
            """
        )
    stmts.append(
        """
        CREATE TABLE IF NOT EXISTS ingest_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content_hash TEXT NOT NULL UNIQUE,
            raw_text TEXT NOT NULL,
            effort TEXT NOT NULL DEFAULT 'high',
            attempts INTEGER NOT NULL DEFAULT 0,
            last_error TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )
    stmts.append("CREATE INDEX IF NOT EXISTS idx_ingest_jobs_attempts ON ingest_jobs(attempts, id)")

    stmts.append("CREATE INDEX IF NOT EXISTS idx_facts_status ON facts(chunk_id, status)")
    if stmts:
        with transaction(conn):
            for s in stmts:
                conn.execute(s)

    # Disk-backed fact-vector KNN table. Existing rows are copied lazily in bounded
    # batches by MemoryEngine so opening a large legacy database stays inexpensive.
    if "vec_facts" not in tables:
        meta = get_meta(conn)
        dim = int(meta.get("vector_size", "384") or 384)
        conn.execute(
            f"""
            CREATE VIRTUAL TABLE vec_facts USING vec0(
                fact_id INTEGER PRIMARY KEY,
                embedding float[{dim}] distance_metric=cosine,
                chunk_id INTEGER
            )
            """
        )


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Explicit IMMEDIATE transaction with rollback on failure."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def checkpoint_db(conn: sqlite3.Connection) -> None:
    """Checkpoint WAL so the .db file is complete and self-contained on disk."""
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def get_meta(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT key, value FROM meta").fetchall()
    return {r["key"]: r["value"] for r in rows}


def get_db_stats(conn: sqlite3.Connection) -> dict[str, int | str]:
    meta = get_meta(conn)
    sources_count = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
    chunks_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    pending_count = conn.execute("SELECT COUNT(*) FROM chunks WHERE enriched = 0").fetchone()[0]
    pending_ingest_count = conn.execute(
        "SELECT COUNT(*) FROM ingest_jobs WHERE attempts < 3"
    ).fetchone()[0]
    failed_ingest_count = conn.execute(
        "SELECT COUNT(*) FROM ingest_jobs WHERE attempts >= 3"
    ).fetchone()[0]
    entities_count = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
    links_count = conn.execute("SELECT COUNT(*) FROM links").fetchone()[0]
    facts_count = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    return {
        "schema_version": meta.get("schema_version", SCHEMA_VERSION),
        "embedding_model": meta.get("embedding_model", "bge-small-en-v1.5"),
        "vector_size": int(meta.get("vector_size", "384")),
        "sources": int(sources_count),
        "chunks": int(chunks_count),
        "pending_chunks": int(pending_count),
        "pending_ingest_jobs": int(pending_ingest_count),
        "failed_ingest_jobs": int(failed_ingest_count),
        "entities": int(entities_count),
        "links": int(links_count),
        "facts": int(facts_count),
    }


def parse_aliases(raw: str) -> list[str]:
    try:
        val = json.loads(raw)
        return [str(x) for x in val] if isinstance(val, list) else []
    except Exception:
        return []
