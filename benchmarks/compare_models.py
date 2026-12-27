"""Run the same offline API benchmark against alternative GGUF candidates."""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def run_candidate(label: str, model_path: Path) -> dict:
    if not model_path.is_file():
        return {"candidate": label, "error": f"Model file missing: {model_path}"}
    env = os.environ.copy()
    env["MEMORY_MODEL_PATH"] = str(model_path.resolve())
    env["MEMORY_BENCHMARK_NO_FAIL"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "run_model_eval.py")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=5400,
    )
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"candidate": label, "returncode": result.returncode,
                "stdout_tail": result.stdout[-3000:], "stderr_tail": result.stderr[-3000:]}
    return {
        "candidate": label,
        "model": report.get("model"),
        "accuracy_30": report.get("accuracy_30"),
        "holdout_20": report.get("holdout_20"),
        "100_request_timing_by_sql_size": report.get("100_request_timing_by_sql_size"),
        "all_100_requests_under_1000ms": report.get("all_100_requests_under_1000ms"),
        "timed_workload": report.get("timed_workload"),
        "timed_workload_all_answers_correct": report.get("timed_workload_all_answers_correct"),
        "peak_server_memory_mb": report.get("peak_server_memory_mb"),
        "server_memory_under_1gb": report.get("server_memory_under_1gb"),
        "isolation": report.get("isolation"),
        "offline": report.get("offline"),
        "benchmark_exit_code": result.returncode,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen25", type=Path, required=True)
    parser.add_argument("--smollm", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "protocol": "same 30 main cases, 20 holdout cases, 100 mixed-operation HTTP requests at 1/10/100 KB, isolation and offline checks",
        "candidates": [
            run_candidate("Qwen2.5-Coder-0.5B-Instruct-Q4_0", args.qwen25),
            run_candidate("SmolLM2-360M-Instruct-Q8_0", args.smollm),
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if any("error" in item or "accuracy_30" not in item for item in report["candidates"]):
        raise SystemExit("At least one candidate failed to produce a report.")

if __name__ == "__main__":
    main()
