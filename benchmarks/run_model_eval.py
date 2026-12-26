"""Run 30 real model tasks and a 100-request HTTP latency/RAM benchmark."""

from __future__ import annotations

import json
import math
import platform
import resource
import sqlite3
import statistics
import time
from email import policy
from email.parser import BytesParser
from pathlib import Path

import psutil
from fastapi.testclient import TestClient

from memory_engine.config import MODEL_PATH, TOKENIZER_PATH
from memory_engine.server import app

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "benchmarks/sql_memory_cases.json").read_text(encoding="utf-8"))


def attachments(response) -> dict[str, bytes]:
    content_type = response.headers["content-type"]
    message = BytesParser(policy=policy.default).parsebytes(
        b"MIME-Version: 1.0\r\n"
        + f"Content-Type: {content_type}\r\n\r\n".encode("ascii")
        + response.content
    )
    return {
        part.get_filename(): part.get_payload(decode=True) or b""
        for part in message.iter_attachments()
    }


def sqlite_effects(sql_out: bytes) -> dict:
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        connection.enable_load_extension(False)
        denied = {
            sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA,
            sqlite3.SQLITE_CREATE_VTABLE, sqlite3.SQLITE_DROP_VTABLE,
        }

        def authorize(action, arg1, arg2, database, source):
            if action in denied:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() in {
                "load_extension", "readfile", "writefile"
            }:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        connection.set_authorizer(authorize)
        connection.executescript(sql_out.decode("utf-8"))
        rows = connection.execute(
            "SELECT user_id, key, value FROM memories ORDER BY user_id, key, value"
        ).fetchall()
        connection.set_authorizer(None)
        columns = [
            row[1] for row in connection.execute("PRAGMA table_info('memories')").fetchall()
        ]
        indexes = []
        for (index_name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='memories'"
        ).fetchall():
            escaped = index_name.replace('"', '""')
            index_columns = [
                row[2] for row in connection.execute(f'PRAGMA index_info("{escaped}")').fetchall()
            ]
            indexes.append(index_columns)
        return {"rows": [list(row) for row in rows], "columns": columns, "indexes": indexes}
    finally:
        connection.close()


def score_case(case: dict, sql_out: bytes, json_out: bytes) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if case.get("expect_unchanged") and sql_out != case["sql"].encode("utf-8"):
        failures.append("SQL was not passed through byte-for-byte")
    if not case.get("expect_unchanged"):
        if not sql_out.startswith(case["sql"].encode("utf-8")):
            failures.append("original SQL prefix was rewritten")
        sql_text = sql_out.decode("utf-8").lower()
        for fragment in case.get("expected_sql_contains", []):
            if fragment.lower() not in sql_text:
                failures.append(f"missing SQL fragment: {fragment}")
    try:
        effects = sqlite_effects(sql_out)
        if sorted(effects["rows"]) != sorted(case["expected_rows"]):
            failures.append(f"database rows differ: expected {case['expected_rows']}, got {effects['rows']}")
        for column in case.get("expected_columns", []):
            if column not in effects["columns"]:
                failures.append(f"missing database column: {column}")
        expected_index = case.get("expected_index_columns")
        if expected_index and expected_index not in effects["indexes"]:
            failures.append(f"missing index over columns: {expected_index}")
    except sqlite3.Error as exc:
        failures.append(f"SQLite execution failed safely: {exc}")
    json_text = json_out.decode("utf-8").lower()
    for fragment in case.get("expected_json_contains", []):
        if fragment.lower() not in json_text:
            failures.append(f"missing JSON fragment: {fragment}")
    return not failures, failures


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)]


def cpu_details() -> tuple[str, list[str]]:
    cpu_model = platform.processor() or "not reported by runner"
    cpu_flags: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name") and cpu_model == "not reported by runner":
                cpu_model = line.split(":", 1)[-1].strip()
            if line.lower().startswith("flags"):
                cpu_flags.update(line.split(":", 1)[-1].split())
                break
    selected = [flag for flag in ("avx2", "avx512f", "fma", "f16c") if flag in cpu_flags]
    return cpu_model, selected


def main() -> None:
    process = psutil.Process()
    cpu_model, cpu_features = cpu_details()
    model_load_started = time.perf_counter()
    accuracy_rows = []
    latencies_ms: list[float] = []
    accuracy_latencies_ms: list[float] = []
    input_sizes: list[int] = []
    output_sizes: list[int] = []
    response_sizes: list[int] = []
    sample_request: dict | None = None

    with TestClient(app) as client:
        model_load_ms = (time.perf_counter() - model_load_started) * 1000.0

        for case in CASES:
            started = time.perf_counter()
            response = client.post(
                "/memory",
                content=case["sql"].encode("utf-8"),
                headers={
                    "x-memory-task": case["task"],
                    "x-sql-dialect": case.get("dialect", "sqlite"),
                    "content-type": "application/sql",
                },
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            accuracy_latencies_ms.append(elapsed_ms)
            if response.status_code != 200:
                accuracy_rows.append({
                    "id": case["id"],
                    "passed": False,
                    "elapsed_ms": round(elapsed_ms, 2),
                    "error": response.text,
                })
                continue
            files = attachments(response)
            passed, failures = score_case(case, files["memory.sql"], files["memory.json"])
            accuracy_rows.append({
                "id": case["id"],
                "passed": passed,
                "elapsed_ms": round(elapsed_ms, 2),
                "failures": failures,
            })

        timing_case = CASES[2]
        timing_sql = timing_case["sql"].encode("utf-8")
        timing_task = timing_case["task"]
        for _ in range(100):
            started = time.perf_counter()
            response = client.post(
                "/memory",
                content=timing_sql,
                headers={
                    "x-memory-task": timing_task,
                    "x-sql-dialect": timing_case.get("dialect", "sqlite"),
                    "content-type": "application/sql",
                },
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if response.status_code != 200:
                raise RuntimeError(f"100-request run failed with HTTP {response.status_code}: {response.text}")
            files = attachments(response)
            if sample_request is None:
                sample_request = {
                    "task": timing_task,
                    "input_sql": timing_sql.decode("utf-8"),
                    "http_status": response.status_code,
                    "sql_attachment": files["memory.sql"].decode("utf-8"),
                    "json_attachment": json.loads(files["memory.json"].decode("utf-8")),
                }
            latencies_ms.append(elapsed_ms)
            input_sizes.append(len(timing_sql) + len(timing_task.encode("utf-8")))
            output_sizes.append(len(files["memory.sql"]) + len(files["memory.json"]))
            response_sizes.append(len(response.content))

        rss_mb = process.memory_info().rss / (1024 * 1024)
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        memory_total_mb = psutil.virtual_memory().total / (1024 * 1024)

    passed_count = sum(row["passed"] for row in accuracy_rows)
    report = {
        "model": {
            "name": "Qwen2.5-Coder-0.5B-Instruct-Q4_0",
            "license": "Apache-2.0",
            "weights_path": str(MODEL_PATH.relative_to(ROOT)),
            "weights_bytes": MODEL_PATH.stat().st_size,
            "tokenizer_path": str(TOKENIZER_PATH.relative_to(ROOT)),
            "tokenizer_bytes": TOKENIZER_PATH.stat().st_size,
            "baseline_before_change": None,
            "baseline_note": "No valid pre-change accuracy score exists: the previous LFM model was configured for runtime download and was never bundled or evaluated offline.",
        },
        "accuracy": {
            "cases": len(CASES),
            "passed": passed_count,
            "failed": len(CASES) - passed_count,
            "score": round(passed_count / len(CASES), 4),
            "details": accuracy_rows,
        },
        "real_request_example": sample_request,
        "100_request_timing": {
            "requests": len(latencies_ms),
            "average_ms": round(statistics.mean(latencies_ms), 2),
            "p95_ms": round(percentile(latencies_ms, 0.95), 2),
            "slowest_ms": round(max(latencies_ms), 2),
            "fastest_ms": round(min(latencies_ms), 2),
            "all_under_1000ms": max(latencies_ms) <= 1000.0,
            "accuracy_case_slowest_ms": round(max(accuracy_latencies_ms), 2),
            "all_130_requests_under_1000ms": max(max(latencies_ms), max(accuracy_latencies_ms)) <= 1000.0,
            "input_bytes_min": min(input_sizes),
            "input_bytes_max": max(input_sizes),
            "output_files_bytes_min": min(output_sizes),
            "output_files_bytes_max": max(output_sizes),
            "multipart_response_bytes_min": min(response_sizes),
            "multipart_response_bytes_max": max(response_sizes),
        },
        "hardware": {
            "platform": platform.platform(),
            "processor": cpu_model,
            "cpu_features": cpu_features,
            "logical_cpu_count": psutil.cpu_count(logical=True),
            "physical_cpu_count": psutil.cpu_count(logical=False),
            "system_ram_mb": round(memory_total_mb, 1),
            "process_rss_mb_after_benchmark": round(rss_mb, 1),
            "peak_process_rss_mb": round(peak_rss_mb, 1),
            "under_1gb_process_ram": peak_rss_mb < 1024.0,
            "model_load_ms": round(model_load_ms, 2),
        },
        "scope": "In-process HTTP via FastAPI TestClient; includes request handling, model inference, SQL/JSON serialization and multipart response creation, but excludes external network transit.",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
