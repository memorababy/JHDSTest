"""Long-lived local JSON-line RPC worker process so models load once in RAM."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import threading
from typing import Any

import psutil

from .engine import MemoryEngine


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)


def _handle_request(engine: MemoryEngine, io_lock: threading.Lock, rpc_out: Any, line: str) -> None:
    req_id = None
    try:
        req = json.loads(line)
        req_id = req.get("id")
        op = req.get("op")
        args = req.get("args", {})

        if op == "ingest":
            raw = engine.ingest(
                text=args.get("text", ""),
                db_path=args.get("db_path"),
                enrich=bool(args.get("enrich", True)),
                async_enrich=bool(args.get("async_enrich", False)),
            )
            payload = json.loads(raw)
        elif op == "retrieve":
            raw = engine.retrieve(
                text=args.get("text", ""),
                db_path=args.get("db_path"),
                top_k=args.get("top_k"),
                mode=args.get("mode", "fast"),
            )
            payload = json.loads(raw)
        elif op == "remember":
            raw = engine.remember(
                text=args.get("text", ""),
                db_path=args.get("db_path"),
                top_k=args.get("top_k"),
                mode=args.get("mode", "fast"),
                enrich=bool(args.get("enrich", True)),
                async_enrich=bool(args.get("async_enrich", False)),
            )
            payload = json.loads(raw)
        elif op == "enrich":
            raw = engine.enrich(
                db_path=args.get("db_path", ""),
                limit=args.get("limit"),
            )
            payload = json.loads(raw)
        elif op == "stats":
            raw = engine.stats(db_path=args.get("db_path", ""))
            payload = json.loads(raw)
        elif op == "inspect":
            raw = engine.inspect_db(
                db_path=args.get("db_path", ""),
                limit=int(args.get("limit", 50)),
            )
            payload = json.loads(raw)
        elif op == "checkpoint":
            raw = engine.checkpoint(db_path=args.get("db_path", ""))
            payload = json.loads(raw)
        elif op == "reset":
            raw = engine.reset_db(db_path=args.get("db_path", ""))
            payload = json.loads(raw)
        elif op == "health":
            try:
                import importlib
                import importlib.util
                importlib.invalidate_caches()
                llm_available = importlib.util.find_spec("llama_cpp") is not None
            except Exception:
                llm_available = False
            payload = {
                "status": "ok",
                "rss_mb": _rss_mb(),
                "embedding_backend": engine.config.embedding_backend,
                "llm_loaded": engine._llm is not None,
                "llm_available": llm_available,
            }
        else:
            payload = {"status": "error", "error": f"Unknown operation: {op}", "took_ms": 0.0}

        payload["rss_mb"] = _rss_mb()
        out = {"id": req_id, "payload": payload}
    except Exception as exc:
        out = {
            "id": req_id,
            "payload": {"status": "error", "error": str(exc), "took_ms": 0.0, "rss_mb": _rss_mb()},
        }

    with io_lock:
        rpc_out.write(json.dumps(out, ensure_ascii=False) + "\n")
        rpc_out.flush()


def main() -> int:
    # Reserve fd 1 exclusively for JSON-RPC output; route any C/C++ stdout noise to stderr
    rpc_fd = os.dup(1)
    os.dup2(2, 1)
    rpc_out = os.fdopen(rpc_fd, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr

    engine = MemoryEngine()
    engine.preload(load_llm=False)
    io_lock = threading.Lock()

    # Signal readiness on dedicated RPC pipe
    with io_lock:
        rpc_out.write(json.dumps({"status": "ready", "rss_mb": _rss_mb()}) + "\n")
        rpc_out.flush()

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="rpc") as pool:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            pool.submit(_handle_request, engine, io_lock, rpc_out, line)

    engine.close()
    rpc_out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
