"""Command-line interface for the associative memory engine."""

from __future__ import annotations

import argparse
import sys

from .engine import MemoryEngine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lightweight Associative AI Memory Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest text into a memory database")
    p_ing.add_argument("text")
    p_ing.add_argument("--db", dest="db_path", default=None)
    p_ing.add_argument("--no-enrich", action="store_true")

    p_ret = sub.add_parser("retrieve", help="Retrieve memories related to text")
    p_ret.add_argument("text")
    p_ret.add_argument("--db", dest="db_path", required=True)
    p_ret.add_argument("--top-k", type=int, default=None)
    p_ret.add_argument("--mode", choices=["fast", "deep"], default="fast")

    p_rem = sub.add_parser("remember", help="Retrieve first, then ingest text")
    p_rem.add_argument("text")
    p_rem.add_argument("--db", dest="db_path", default=None)
    p_rem.add_argument("--top-k", type=int, default=None)
    p_rem.add_argument("--mode", choices=["fast", "deep"], default="fast")
    p_rem.add_argument("--no-enrich", action="store_true")

    p_enr = sub.add_parser("enrich", help="Enrich pending chunks in a database")
    p_enr.add_argument("--db", dest="db_path", required=True)
    p_enr.add_argument("--limit", type=int, default=None)

    p_st = sub.add_parser("stats", help="Show database stats")
    p_st.add_argument("--db", dest="db_path", required=True)

    args = parser.parse_args(argv)
    engine = MemoryEngine()
    try:
        if args.cmd == "ingest":
            print(engine.ingest(args.text, db_path=args.db_path, enrich=not args.no_enrich))
        elif args.cmd == "retrieve":
            print(engine.retrieve(args.text, db_path=args.db_path, top_k=args.top_k, mode=args.mode))
        elif args.cmd == "remember":
            print(
                engine.remember(
                    args.text,
                    db_path=args.db_path,
                    top_k=args.top_k,
                    mode=args.mode,
                    enrich=not args.no_enrich,
                )
            )
        elif args.cmd == "enrich":
            print(engine.enrich(db_path=args.db_path, limit=args.limit))
        elif args.cmd == "stats":
            print(engine.stats(db_path=args.db_path))
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
