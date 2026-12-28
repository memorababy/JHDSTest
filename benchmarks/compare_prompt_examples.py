"""Measure the effect of generic action examples using identical main/holdout cases."""
from __future__ import annotations
import contextlib
import io
import json
import os
import statistics
from collections import Counter
from benchmarks.run_model_eval import CASES, HOLDOUT, score
from memory_engine.llm import LocalMemoryModel
from memory_engine.stateless import process_request

def evaluate(include_examples: bool) -> dict:
    os.environ["MEMORY_PROMPT_EXAMPLES"] = "1" if include_examples else "0"
    model = LocalMemoryModel()
    telemetry = io.StringIO()
    results = {}
    try:
        with contextlib.redirect_stdout(telemetry):
            for label, cases in (("main", CASES), ("holdout", HOLDOUT)):
                passed = 0
                failures = Counter()
                for case in cases:
                    try:
                        sql, payload, _ = process_request(
                            case["sql"].encode("utf-8"), case["task"], model,
                            case.get("dialect", "sqlite"),
                        )
                        ok, errors = score(case, sql, payload)
                    except Exception:
                        ok, errors = False, ["inference or processing error"]
                    passed += int(ok)
                    failures.update(errors)
                results[label] = {
                    "passed": passed, "cases": len(cases),
                    "failure_groups": dict(failures),
                }
    finally:
        model.close()
    metrics = []
    for line in telemetry.getvalue().splitlines():
        if line.startswith("MODEL_INFERENCE_METRICS "):
            try:
                metrics.append(json.loads(line.split(" ", 1)[1]))
            except (ValueError, IndexError):
                pass
    means = {}
    for field in ("prompt_processing_ms", "generation_ms", "completion_tokens", "rows_retrieved", "rows_kept"):
        values = [m[field] for m in metrics if isinstance(m.get(field), (int, float))]
        if values:
            means[field] = round(statistics.mean(values), 3)
    results["inference_metrics_count"] = len(metrics)
    results["inference_metric_means"] = means
    results["finish_reason_counts"] = dict(Counter(m.get("finish_reason", "unknown") for m in metrics))
    return results

def main():
    report = {
        "protocol": "same bundled model, same 30 main and 20 holdout requests; only generic prompt examples toggle",
        "without_examples": evaluate(False),
        "with_examples": evaluate(True),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
