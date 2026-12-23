"""Public API contract tests for medium/high ingest, retrieve, and wrapped memory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory_engine import MemoryEngine, RuntimeConfig, ingest, remember, retrieve, stats


@pytest.fixture()
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import memory_engine.api as public_api

    instance = MemoryEngine(RuntimeConfig())
    instance.preload(load_llm=False)
    # Keep these API-shape tests offline and deterministic; a separate test below
    # supplies a fake reranker, while the engine suite covers the real local LLM.
    instance._get_llm = lambda: (_ for _ in ()).throw(RuntimeError("LLM disabled in API contract fixture"))  # type: ignore[method-assign]
    instance.enqueue_enrich = lambda _db_path: None  # type: ignore[method-assign]
    monkeypatch.setattr(public_api, "get_default_engine", lambda: instance)
    yield instance
    instance.close()


def _payload(raw: str) -> dict:
    return json.loads(raw)


def test_medium_ingest_creates_or_appends_file_without_enrichment(engine: MemoryEngine, tmp_path: Path) -> None:
    data_file = ingest(
        "Sara has a dog called Milo and lives in Amsterdam.",
        data_file=tmp_path / "medium.db",
        effort="medium",
    )
    assert isinstance(data_file, Path)
    assert data_file.is_file()

    conn = engine._get_conn(data_file, create=False)
    assert conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] >= 1
    assert conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0] >= 1

    # Passing an existing data file appends to the same memory artifact.
    same_file = ingest("Milo likes chasing tennis balls.", data_file=data_file, effort="medium")
    assert same_file == data_file
    assert conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 2


def test_high_ingest_fast_ack_is_durable_and_under_300ms(
    engine: MemoryEngine, tmp_path: Path
) -> None:
    import time

    # Isolate the acknowledgement path from background CPU contention. The
    # separate High test verifies the worker completes full fact/entity/link indexing.
    engine._schedule_ingest_jobs = lambda _db_path: None  # type: ignore[method-assign]
    # Prove a cold High ingest does not load the embedding model on the API path.
    engine._embedders.clear()
    text = (
        "Sara has a dog called Milo. Milo likes tennis balls. "
        "Sara lives in Amsterdam. "
    ) * 1500

    started = time.perf_counter()
    data_file = ingest(
        text,
        data_file=tmp_path / "fast-high.db",
        effort="high",
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    assert data_file.is_file()
    assert elapsed_ms < 300.0
    assert not engine._embedders
    conn = engine._get_conn(data_file, create=False)
    queued = conn.execute(
        "SELECT raw_text, effort FROM ingest_jobs"
    ).fetchone()
    assert queued is not None
    assert queued["raw_text"] == text
    assert queued["effort"] == "high"


def test_high_ingest_extracts_facts_and_returns_only_the_data_file(
    engine: MemoryEngine, tmp_path: Path
) -> None:
    data_file = ingest(
        "My friend Sara has a dog called Milo. Milo ate her favourite shoe.",
        data_file=tmp_path / "high.db",
        effort="high",
    )
    assert isinstance(data_file, Path)
    assert data_file.is_file()

    # High is acknowledged after a durable queue write; wait explicitly when a
    # test needs to inspect the fully extracted facts/entities/links.
    assert engine.wait_for_ingest_jobs(str(data_file), timeout=60.0)

    conn = engine._get_conn(data_file, create=False)
    facts = [
        row[0].lower()
        for row in conn.execute("SELECT statement FROM facts").fetchall()
    ]
    entities = [
        row[0].lower()
        for row in conn.execute("SELECT name FROM entities").fetchall()
    ]
    links = conn.execute("SELECT COUNT(*) FROM links").fetchone()[0]
    assert len(facts) >= 1
    assert any("sara" in fact or "milo" in fact for fact in facts)
    assert "sara" in entities or "milo" in entities
    assert links >= 1
    # High mode queues the heavier local-LLM enrichment after the fast index is committed.
    total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    pending = conn.execute("SELECT COUNT(*) FROM chunks WHERE enriched = 0").fetchone()[0]
    assert pending == total_chunks


def test_retrieve_requires_both_file_and_text_and_respects_top_k(
    engine: MemoryEngine, tmp_path: Path
) -> None:
    data_file = ingest(
        "The old lighthouse lens rotates once every twelve seconds.",
        data_file=tmp_path / "retrieve.db",
        effort="medium",
    )

    with pytest.raises(TypeError):
        retrieve(None, "How often does the lens rotate?")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        retrieve(tmp_path / "missing.db", "How often does the lens rotate?")

    response = retrieve(data_file, "How often does the lighthouse lens rotate?", top_k=1)
    assert response["status"] == "ok"
    assert response["data_file"] == str(data_file.resolve())
    assert len(response["results"]) <= 1
    assert response["results"]
    assert "took_ms" in response
    assert isinstance(response["llm_reranked"], bool)

    with pytest.raises(ValueError):
        retrieve(data_file, "lens", top_k=0)


def test_remember_creates_new_file_or_retrieves_before_appending(
    engine: MemoryEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    first = remember(
        "Elena works at Orion Robotics in Zurich.",
        data_file=tmp_path / "wrapped.db",
        effort="medium",
        top_k=5,
    )
    data_file = Path(first["data_file"])
    assert data_file.is_file()
    assert first["results"] == []

    second = remember(
        "Elena now leads a robotics team in Oslo.",
        data_file=data_file,
        effort="medium",
        top_k=5,
    )
    assert second["status"] == "ok"
    assert second["data_file"] == str(data_file.resolve())
    assert second["results"]
    assert all("now leads a robotics team in Oslo" not in item["source_text"] for item in second["results"])

    third = remember("A standalone memory with no prior file.", effort="medium")
    assert Path(third["data_file"]).is_file()
    assert third["results"] == []


def test_stats_reports_file_counts_and_process_memory(engine: MemoryEngine, tmp_path: Path) -> None:
    data_file = ingest("The observatory is located in Chile.", tmp_path / "stats.db", "medium")
    result = stats(data_file)
    assert result["sources"] == 1
    assert result["chunks"] >= 1
    assert result["process_rss_mb"] > 0


def test_llm_reranker_refines_candidates_without_changing_the_fast_api_contract(
    engine: MemoryEngine,
) -> None:
    class FakeLLM:
        def evaluate_candidates(self, query: str, candidates: list[dict]) -> dict:
            assert "lighthouse" in query.lower()
            assert candidates
            return {
                "ranked": [{
                    "id": candidates[0]["id"],
                    "relevance": 0.99,
                    "why": "directly answers the query",
                }]
            }

    engine._get_llm = lambda: FakeLLM()  # type: ignore[method-assign]
    candidate = {
        "id": 7,
        "fact": "The lighthouse lens rotates every twelve seconds.",
        "relevance": 0.55,
        "why": "semantic similarity",
    }
    reranked, used_llm = engine._rerank_candidates(
        "How often does the lighthouse lens rotate?",
        [candidate],
    )
    assert used_llm is True
    assert reranked[0]["relevance"] > candidate["relevance"]
    assert "LLM: directly answers the query" in reranked[0]["why"]


def test_retrieve_returns_immediately_and_upgrades_cached_results_asynchronously(
    engine: MemoryEngine, tmp_path: Path
) -> None:
    import time

    data_file = ingest(
        "The lighthouse lens rotates once every twelve seconds.",
        data_file=tmp_path / "async-rerank.db",
        effort="medium",
    )

    class FakeLLM:
        def evaluate_candidates(self, query: str, candidates: list[dict]) -> dict:
            return {
                "ranked": [{
                    "id": candidates[0]["id"],
                    "relevance": 0.99,
                    "why": "directly answers the query",
                }]
            }

    engine._get_llm = lambda: FakeLLM()  # type: ignore[method-assign]
    first = retrieve(data_file, "How often does the lighthouse lens rotate?", top_k=1)
    assert first["status"] == "ok"
    assert first["llm_reranked"] is False
    assert first["results"]

    deadline = time.monotonic() + 4.0
    upgraded = first
    while time.monotonic() < deadline:
        time.sleep(0.05)
        upgraded = retrieve(data_file, "How often does the lighthouse lens rotate?", top_k=1)
        if upgraded["llm_reranked"]:
            break

    assert upgraded["llm_reranked"] is True
    assert "LLM: directly answers the query" in upgraded["results"][0]["why"]


def test_legacy_fact_vectors_are_backfilled_into_vec0(
    engine: MemoryEngine, tmp_path: Path
) -> None:
    data_file = ingest(
        "Sara owns a dog called Milo. Sara lives in Amsterdam.",
        data_file=tmp_path / "legacy.db",
        effort="high",
    )
    assert engine.wait_for_ingest_jobs(str(data_file), timeout=60.0)
    conn = engine._get_conn(data_file, create=False)
    legacy_count = int(conn.execute("SELECT COUNT(*) FROM fact_vectors").fetchone()[0])
    assert legacy_count > 0

    with conn:
        conn.execute("DELETE FROM vec_facts")

    indexed = engine._backfill_vec_facts(conn, limit=5000)
    current_count = int(conn.execute("SELECT COUNT(*) FROM vec_facts").fetchone()[0])
    assert indexed == legacy_count
    assert current_count == legacy_count
