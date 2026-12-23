"""Measure ingest/retrieve latency and RSS across 10k, 100k and 1m-token inputs.

This is an opt-in workload benchmark, not a unit test. The million-token case is
intentionally expensive and should be run on the target deployment hardware.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import psutil

from memory_engine import close, get_default_engine, ingest, initialize, retrieve, stats, wrapped


SENTENCE = (
    "Project Atlas uses SQLite for local memory storage. "
    "Sara has a dog called Milo. Milo likes tennis balls. "
    "The observatory lens rotates every twelve seconds. "
)


def make_input(token_count: int, tokenizer) -> tuple[str, int]:
    sentence_tokens = len(tokenizer.encode_batch([SENTENCE])[0].ids)
    repeats = max(1, (token_count + sentence_tokens - 1) // sentence_tokens)
    text = SENTENCE * repeats
    actual_tokens = len(tokenizer.encode_batch([text])[0].ids)
    return text, actual_tokens


def wait_for_indexing(data_file: Path, timeout: float = 3600.0) -> float:
    """Wait outside the measured API call until the durable index queue is drained."""
    started = time.perf_counter()
    deadline = started + timeout
    while time.perf_counter() < deadline:
        info = stats(data_file)
        pending = int(info.get("pending_ingest_jobs", 0))
        failed = int(info.get("failed_ingest_jobs", 0))
        if failed:
            raise RuntimeError(f"{failed} background ingest job(s) failed for {data_file}")
        if pending == 0:
            return (time.perf_counter() - started) * 1000.0
        time.sleep(0.01)
    raise TimeoutError(f"background indexing did not finish within {timeout:.0f}s")


def run_case(token_count: int, effort: str, root: Path, tokenizer) -> dict:
    process = psutil.Process()
    text, actual_tokens = make_input(token_count, tokenizer)
    path = root / f"{effort}_{token_count}.db"

    started = time.perf_counter()
    data_file = ingest(text, data_file=path, effort=effort)
    ingest_ms = (time.perf_counter() - started) * 1000.0
    # Ingest latency measures only the durable API return path. Wait separately
    # before retrieval so quality is evaluated against the completed full index.
    indexing_wait_ms = wait_for_indexing(path)

    started = time.perf_counter()
    result = retrieve(data_file, "Which database does Project Atlas use?", top_k=5)
    retrieve_ms = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    wrapped_result = wrapped(
        "Project Atlas also keeps its searchable memory in a portable SQLite file.",
        data_file=data_file,
        effort=effort,
        top_k=5,
    )
    wrapped_ms = (time.perf_counter() - started) * 1000.0
    wrapped_indexing_wait_ms = wait_for_indexing(data_file)

    info = stats(data_file)
    return {
        "input_tokens_requested": token_count,
        "input_tokens_actual": actual_tokens,
        "effort": effort,
        "ingest_ms": round(ingest_ms, 2),
        "api_ingest_under_300ms": ingest_ms < 300.0,
        "indexing_wait_ms": round(indexing_wait_ms, 2),
        "wrapped_indexing_wait_ms": round(wrapped_indexing_wait_ms, 2),
        "retrieve_ms": round(retrieve_ms, 2),
        "retrieve_within_1s": retrieve_ms < 1000.0,
        "wrapped_ms": round(wrapped_ms, 2),
        "wrapped_within_1s": wrapped_ms < 1000.0,
        "wrapped_result_count": len(wrapped_result.get("results", [])),
        "source_count": info.get("sources"),
        "chunk_count": info.get("chunks"),
        "fact_count": info.get("facts"),
        "pending_chunks": info.get("pending_chunks"),
        "database_bytes": data_file.stat().st_size,
        "process_rss_after_ms": round(process.memory_info().rss / (1024 * 1024), 2),
        "reported_rss_mb": info.get("process_rss_mb"),
        "result_count": len(result.get("results", [])),
        "top_result": result["results"][0]["fact"] if result.get("results") else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[10_000, 100_000, 1_000_000],
        help="Approximate input token counts to benchmark",
    )
    parser.add_argument(
        "--efforts",
        nargs="+",
        choices=("medium", "high"),
        default=["medium", "high"],
    )
    parser.add_argument("--skip-warm-llm", action="store_true")
    parser.add_argument(
        "--disable-background-llm",
        action="store_true",
        help="Disable LLM background jobs so this pass measures the synchronous return-path latency only",
    )
    args = parser.parse_args()

    initialize(load_llm=not args.skip_warm_llm)
    if args.disable_background_llm:
        # High effort's API returns after deterministic extraction/indexing and
        # queues optional local-LLM enrichment. Suppress that queue only during
        # this throughput benchmark; real LLM enrichment is covered by tests.
        engine = get_default_engine()
        engine.enqueue_enrich = lambda _db_path: None  # type: ignore[method-assign]
        engine._schedule_llm_followup = lambda _task: None  # type: ignore[method-assign]
    report = []
    try:
        with tempfile.TemporaryDirectory(prefix="memory-scale-") as tmp:
            root = Path(tmp)
            tokenizer = get_default_engine()._get_embedder()._tokenizer
            for effort in args.efforts:
                for token_count in args.tokens:
                    report.append(run_case(token_count, effort, root, tokenizer))
                    print(json.dumps(report[-1], ensure_ascii=False))
        print(json.dumps({
            "scale_benchmark": report,
            "background_llm_disabled_for_return_path_measurement": bool(args.disable_background_llm),
        }, ensure_ascii=False, indent=2))
    finally:
        close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
