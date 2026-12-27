"""Command-line interface for the stateless SQL memory engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .llm import LocalMemoryModel
from .stateless import process_request


def main() -> None:
    parser = argparse.ArgumentParser(description="Process one SQL memory request with a local GGUF model.", formatter_class=argparse.ArgumentDefaultsHelpFormatter, epilog="Set MEMORY_MODEL_PATH to select another local GGUF. CLI output files are written to the selected paths; the HTTP no-persistence guarantee does not apply to CLI output files.")
    parser.add_argument("--sql", required=True, type=Path, help="Input SQL file")
    parser.add_argument("--task", required=True, help="Task instruction")
    parser.add_argument("--sql-out", type=Path, default=Path("memory.sql"), help="Output SQL file")
    parser.add_argument("--json-out", type=Path, default=Path("memory.json"), help="Output JSON file")
    parser.add_argument("--dialect", default="sqlite", help="SQL dialect (default: sqlite)")
    args = parser.parse_args()

    original = args.sql.read_bytes()
    model = LocalMemoryModel()
    try:
        sql_bytes, json_bytes, _ = process_request(original, args.task, model, args.dialect)
    finally:
        model.close()

    args.sql_out.write_bytes(sql_bytes)
    args.json_out.write_bytes(json_bytes)
    print(json.dumps({
        "sql_output": str(args.sql_out),
        "sql_bytes": len(sql_bytes),
        "json_output": str(args.json_out),
        "json_bytes": len(json_bytes),
    }))


if __name__ == "__main__":
    main()
