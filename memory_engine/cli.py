"""Command-line entry point for the headless associative memory package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import close, get_default_engine, ingest, initialize, remember, retrieve, stats


def _top_k(value: str) -> int | None:
    if value.strip().lower() in {"none", "all", "auto"}:
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("top-k must be a positive integer or 'all'") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("top-k must be greater than zero")
    return parsed


def _finish_high_enrichment(data_file: Path) -> None:
    """Finish queued High-effort enrichment before a one-shot CLI process exits."""
    engine = get_default_engine()
    if not engine.wait_for_ingest_jobs(str(data_file), timeout=3600.0):
        raise RuntimeError("High-ingest indexing did not finish; the job remains durable in the data file")
    payload = json.loads(engine.enrich(str(data_file)))
    if payload.get("status") != "ok" or payload.get("chunks_remaining", 0) > 0:
        remaining = payload.get("chunks_remaining", "unknown")
        print(
            f"warning: High effort returned the file, but {remaining} chunks still await LLM enrichment; "
            "install the optional llm dependencies and retry.",
            file=sys.stderr,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memory-engine",
        description="Local, file-based associative memory engine",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    p_ingest = commands.add_parser("ingest", help="Store text in a memory data file")
    p_ingest.add_argument("text")
    p_ingest.add_argument("--data-file", type=Path)
    p_ingest.add_argument("--effort", choices=("medium", "high"), default="medium")

    p_retrieve = commands.add_parser("retrieve", help="Retrieve from a required data file")
    p_retrieve.add_argument("data_file", type=Path)
    p_retrieve.add_argument("text")
    p_retrieve.add_argument("--top-k", type=_top_k, default=10)

    p_remember = commands.add_parser("remember", help="Retrieve first, then ingest")
    p_remember.add_argument("text")
    p_remember.add_argument("--data-file", type=Path)
    p_remember.add_argument("--effort", choices=("medium", "high"), default="medium")
    p_remember.add_argument("--top-k", type=_top_k, default=10)

    p_stats = commands.add_parser("stats", help="Show memory database and process statistics")
    p_stats.add_argument("data_file", type=Path)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        # Keep model startup outside the measured operation; use a long-lived
        # library process for production workloads.
        initialize(load_llm=False)

        if args.command == "ingest":
            data_file = ingest(args.text, args.data_file, args.effort)
            if args.effort == "high":
                _finish_high_enrichment(data_file)
            print(str(data_file))
        elif args.command == "retrieve":
            print(json.dumps(
                retrieve(args.data_file, args.text, args.top_k),
                ensure_ascii=False,
                indent=2,
            ))
        elif args.command == "remember":
            result = remember(args.text, args.data_file, args.effort, args.top_k)
            if args.effort == "high":
                _finish_high_enrichment(Path(result["data_file"]))
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "stats":
            print(json.dumps(stats(args.data_file), ensure_ascii=False, indent=2))
        return 0
    except (ValueError, TypeError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        close()


if __name__ == "__main__":
    raise SystemExit(main())
