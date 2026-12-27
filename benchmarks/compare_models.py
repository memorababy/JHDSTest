"""Compare Qwen2.5-Coder and Qwen3 under compact actions at 2 and 4 threads."""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def run_candidate(label: str, model_path: Path, threads: int) -> dict:
    if not model_path.is_file(): return {"candidate":label,"threads":threads,"error":f"Model file missing: {model_path}"}
    env=os.environ.copy()
    env["MEMORY_MODEL_PATH"]=str(model_path.resolve())
    env["MODEL_THREADS"]=str(threads)
    env["MEMORY_BENCHMARK_NO_FAIL"]="1"
    env["PYTHONPATH"]=str(ROOT)
    result=subprocess.run([sys.executable,str(ROOT/"benchmarks"/"run_model_eval.py")],
        cwd=ROOT,env=env,capture_output=True,text=True,timeout=5400)
    try:
        start=next(i for i,line in enumerate(result.stdout.splitlines()) if line.lstrip().startswith("{"))
        report=json.loads("\n".join(result.stdout.splitlines()[start:]))
    except (json.JSONDecodeError,StopIteration):
        return {"candidate":label,"threads":threads,"returncode":result.returncode,
                "stdout_tail":result.stdout[-2000:],"stderr_tail":result.stderr[-2000:]}
    return {"candidate":label,"threads":threads,"model":report.get("model"),
        "accuracy_30":report.get("accuracy_30"),"holdout_20":report.get("holdout_20"),
        "100_request_timing_by_sql_size":report.get("100_request_timing_by_sql_size"),
        "all_100_requests_under_1000ms":report.get("all_100_requests_under_1000ms"),
        "timed_workload":report.get("timed_workload"),
        "timed_workload_all_answers_correct":report.get("timed_workload_all_answers_correct"),
        "peak_server_memory_mb":report.get("peak_server_memory_mb"),
        "server_memory_under_1gb":report.get("server_memory_under_1gb"),
        "isolation":report.get("isolation"),"offline":report.get("offline"),
        "inference_metric_means":report.get("inference_metric_means"),
        "finish_reason_counts":report.get("finish_reason_counts"),
        "inference_metrics_count":report.get("inference_metrics_count"),
        "benchmark_exit_code":result.returncode}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--qwen25",type=Path,required=True)
    p.add_argument("--qwen3",type=Path,required=True)
    p.add_argument("--threads",type=int,nargs="+",default=[2,4])
    a=p.parse_args()
    candidates=[]
    for threads in a.threads:
        candidates.append(run_candidate("Qwen3-0.6B-Q4_0",a.qwen3,threads))
        candidates.append(run_candidate("Qwen2.5-Coder-0.5B-Q4_0",a.qwen25,threads))
    report={"protocol":"compact actions only; identical 30 main, 20 holdout, 100 mixed HTTP requests, isolation and offline checks",
            "thread_counts":a.threads,"candidates":candidates}
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
    if any("error" in item or "accuracy_30" not in item for item in candidates):
        raise SystemExit("At least one model/thread candidate failed to produce a report.")

if __name__=="__main__": main()
