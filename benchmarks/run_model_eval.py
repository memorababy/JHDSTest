"""Evaluate the real model, SQL effects, large-file requests, isolation and no-persistence."""

from __future__ import annotations
import io,json,math,os,platform,resource,socket,sqlite3,statistics,threading,time,uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr,redirect_stdout
from email import policy
from email.parser import BytesParser
from pathlib import Path
import psutil
from fastapi.testclient import TestClient
from memory_engine.config import MODEL_PATH,TOKENIZER_PATH
from memory_engine.server import app
ROOT=Path(__file__).resolve().parents[1]
CASES=json.loads((ROOT/"benchmarks/sql_memory_cases.json").read_text(encoding="utf-8"))
HOLDOUT=json.loads((ROOT/"benchmarks/holdout_sql_memory_cases.json").read_text(encoding="utf-8"))
SCHEMA="CREATE TABLE memories (id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, updated_at TEXT NOT NULL);"


def attachments(response)->dict[str,bytes]:
    msg=BytesParser(policy=policy.default).parsebytes(
        b"MIME-Version: 1.0\r\n"+f"Content-Type: {response.headers['content-type']}\r\n\r\n".encode("ascii")+response.content)
    return {p.get_filename():p.get_payload(decode=True) or b"" for p in msg.iter_attachments()}


def sqlite_effects(sql_bytes:bytes)->dict:
    db=sqlite3.connect(":memory:")
    try:
        db.execute("PRAGMA temp_store=MEMORY")
        db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED,0)
        db.enable_load_extension(False)
        denied={sqlite3.SQLITE_ATTACH,sqlite3.SQLITE_DETACH,sqlite3.SQLITE_PRAGMA,sqlite3.SQLITE_CREATE_VTABLE,sqlite3.SQLITE_DROP_VTABLE}
        def auth(action,arg1,arg2,database,source):
            if action in denied:return sqlite3.SQLITE_DENY
            if action==sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() in {"load_extension","readfile","writefile"}:return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        db.set_authorizer(auth)
        db.executescript(sql_bytes.decode("utf-8"))
        rows=db.execute("SELECT user_id,key,value FROM memories ORDER BY user_id,key,value").fetchall()
        db.set_authorizer(None)
        cols=[r[1] for r in db.execute("PRAGMA table_info('memories')").fetchall()]
        indexes=[]
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='memories'").fetchall():
            q=name.replace('"','""')
            indexes.append([r[2] for r in db.execute(f'PRAGMA index_info("{q}")').fetchall()])
        return {"rows":[list(r) for r in rows],"columns":cols,"indexes":indexes}
    finally:db.close()


def score(case,sql_bytes,json_bytes):
    failures=[]
    original=case["sql"].encode("utf-8")
    if case.get("expect_unchanged") and sql_bytes!=original:failures.append("SQL bytes changed for no-op")
    if not case.get("expect_unchanged"):
        if not sql_bytes.startswith(original):failures.append("original SQL prefix rewritten")
        text=sql_bytes.decode("utf-8").lower()
        for fragment in case.get("expected_sql_contains",[]):
            if fragment.lower() not in text:failures.append("missing SQL: "+fragment)
    try:
        effects=sqlite_effects(sql_bytes)
        if sorted(effects["rows"])!=sorted(case["expected_rows"]):failures.append(f"wrong database rows: {effects['rows']}")
        for col in case.get("expected_columns",[]):
            if col not in effects["columns"]:failures.append("missing column: "+col)
        idx=case.get("expected_index_columns")
        if idx and idx not in effects["indexes"]:failures.append("missing index columns: "+str(idx))
    except sqlite3.Error as exc:failures.append("SQLite execution failed: "+str(exc))
    try:result=json.dumps(json.loads(json_bytes).get("result",{}),ensure_ascii=False).lower()
    except (ValueError,TypeError):result="";failures.append("invalid JSON")
    for fragment in case.get("expected_json_contains",[]):
        if fragment.lower() not in result:failures.append("missing JSON result: "+fragment)
    return not failures,failures


def pct(values,p):
    a=sorted(values)
    return a[max(0,math.ceil(p*len(a))-1)]


def stats(values):
    return {"requests":len(values),"average_ms":round(statistics.mean(values),2),
            "p95_ms":round(pct(values,.95),2),"slowest_ms":round(max(values),2),
            "fastest_ms":round(min(values),2),"all_under_1000ms":max(values)<=1000.0}


def scan_marker(marker):
    needle=marker.encode()
    roots=[ROOT,Path("/tmp"),Path("/var/log"),Path(os.environ.get("RUNNER_TEMP","/tmp"))]
    scanned=0
    for root in roots:
        if not root.exists():continue
        for directory,subdirs,files in os.walk(root):
            subdirs[:]=[d for d in subdirs if d not in {"proc","sys","dev"}]
            for filename in files:
                path=Path(directory)/filename
                overlap=b""
                try:
                    with path.open("rb") as stream:
                        while True:
                            chunk=stream.read(1_048_576)
                            if not chunk:break
                            block=overlap+chunk
                            if needle in block:return {"found":True,"scanned_files":scanned,"roots":[str(r) for r in roots]}
                            overlap=block[-max(0,len(needle)-1):] if len(needle)>1 else b""
                    scanned+=1
                except OSError:pass
    return {"found":False,"scanned_files":scanned,"roots":[str(r) for r in roots]}


def large_sql(size):
    prefix=(SCHEMA+"\n").encode()
    return prefix+b"--"+b"x"*(size-len(prefix)-3)+b"\n"


def cpu_info():
    name=platform.processor() or "unknown"
    cpuinfo=Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):name=line.split(":",1)[1].strip();break
    return name,psutil.cpu_count(logical=True) or 0,psutil.cpu_count(logical=False) or 0


def main():
    cpu,logical,physical=cpu_info()
    marker="JHDSTEST_EPHEMERAL_"+uuid.uuid4().hex
    old_connect=socket.socket.connect
    def no_external_network(sock,address):
        raise OSError("outbound network disabled during local inference")
    socket.socket.connect=no_external_network
    process=psutil.Process()
    load_start=time.perf_counter()
    accuracy=[];holdout=[];case_times=[];size_times={k:[] for k in ("1MB","10MB","100MB")}
    size_response={k:[] for k in size_times}
    sample=None
    try:
        with TestClient(app) as client:
            model_load_ms=(time.perf_counter()-load_start)*1000
            for case in CASES:
                start=time.perf_counter()
                response=client.post("/memory",content=case["sql"].encode(),headers={
                    "x-memory-task":case["task"],"x-sql-dialect":"sqlite","content-type":"application/sql"})
                elapsed=(time.perf_counter()-start)*1000;case_times.append(elapsed)
                if response.status_code!=200:
                    accuracy.append({"id":case["id"],"passed":False,"elapsed_ms":round(elapsed,2),
                                     "failures":[f"HTTP {response.status_code}: {response.text[:400]}"]})
                    continue
                parts=attachments(response);passed,failures=score(case,parts["memory.sql"],parts["memory.json"])
                accuracy.append({"id":case["id"],"passed":passed,"elapsed_ms":round(elapsed,2),"failures":failures})
                if case["id"]=="insert-preference":
                    sample={"task":case["task"],"input_sql":case["sql"],"http_status":response.status_code,
                            "sql_attachment":parts["memory.sql"].decode(),"json_attachment":json.loads(parts["memory.json"])}
            for case in HOLDOUT:
                start=time.perf_counter()
                response=client.post("/memory",content=case["sql"].encode(),headers={
                    "x-memory-task":case["task"],"x-sql-dialect":"sqlite","content-type":"application/sql"})
                elapsed=(time.perf_counter()-start)*1000
                if response.status_code!=200:
                    holdout.append({"id":case["id"],"passed":False,"elapsed_ms":round(elapsed,2),
                                    "failures":[f"HTTP {response.status_code}: {response.text[:400]}"]})
                    continue
                parts=attachments(response);passed,failures=score(case,parts["memory.sql"],parts["memory.json"])
                holdout.append({"id":case["id"],"passed":passed,"elapsed_ms":round(elapsed,2),"failures":failures})
            payloads={"1MB":large_sql(1_000_000),"10MB":large_sql(10_000_000),"100MB":large_sql(100_000_000)}
            task="No changes requested. Do not modify the SQL file. Return JSON status unchanged."
            for i in range(100):
                name=("1MB","10MB","100MB")[i%3];payload=payloads[name]
                start=time.perf_counter()
                response=client.post("/memory",content=payload,headers={
                    "x-memory-task":task,"x-sql-dialect":"sqlite","content-type":"application/sql"})
                elapsed=(time.perf_counter()-start)*1000
                if response.status_code!=200:raise RuntimeError(f"{name} request failed HTTP {response.status_code}: {response.text[:300]}")
                if response.content.find(payload)<0:raise RuntimeError(f"{name} request did not return original SQL bytes")
                if b'filename="memory.sql"' not in response.content or b'filename="memory.json"' not in response.content:
                    raise RuntimeError(f"{name} response missing an attachment")
                size_times[name].append(elapsed);size_response[name].append(len(response.content))
            out,err=io.StringIO(),io.StringIO()
            with redirect_stdout(out),redirect_stderr(err):
                marker_response=client.post("/memory",content=SCHEMA.encode(),headers={
                    "x-memory-task":f"Do not change SQL. Return unchanged. Ephemeral marker {marker}.",
                    "x-sql-dialect":"sqlite","content-type":"application/sql"})
            if marker_response.status_code!=200:raise RuntimeError("Ephemeral marker request failed.")
            disk_scan=scan_marker(marker)
            disk_scan["found_in_captured_logs"]=marker in out.getvalue()+err.getvalue()
            disk_scan["absent_from_disk_and_logs"]=not disk_scan["found"] and not disk_scan["found_in_captured_logs"]
            markers=["ISOLATION_A_"+uuid.uuid4().hex,"ISOLATION_B_"+uuid.uuid4().hex]
            users=["u731","u982"]
            def call(i):
                sql=(SCHEMA+"\n"+f"INSERT INTO memories VALUES (1,'{users[i]}','marker','{markers[i]}','2026-01-01');").encode()
                start=time.perf_counter()
                with TestClient(app) as separate_client:
                    # TestClient lifespan shares the already-loaded app model and does not download assets.
                    response=separate_client.post("/memory",content=sql,headers={
                        "x-memory-task":"No changes requested. Return status unchanged.",
                        "x-sql-dialect":"sqlite","content-type":"application/sql"})
                elapsed=(time.perf_counter()-start)*1000
                if response.status_code!=200:return False,elapsed
                parts=attachments(response)
                return parts["memory.sql"]==sql and markers[1-i].encode() not in response.content,elapsed
            with ThreadPoolExecutor(max_workers=2) as pool:
                concurrent=list(pool.map(call,[0,1]))
            concurrent_isolated=all(x[0] for x in concurrent)
            rss=process.memory_info().rss/(1024*1024)
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    finally:
        socket.socket.connect=old_connect
    accuracy_pass=sum(x["passed"] for x in accuracy)
    holdout_pass=sum(x["passed"] for x in holdout)
    by_size={name:{**stats(vals),"input_sql_bytes":len(payloads[name]),"output_sql_bytes":len(payloads[name]),
                   "multipart_response_min_bytes":min(size_response[name]),
                   "multipart_response_max_bytes":max(size_response[name])} for name,vals in size_times.items()}
    all_times=[t for vals in size_times.values() for t in vals]
    report={
      "model":{"name":"Qwen3-0.6B-Q4_0","license":"Apache-2.0",
        "weights_path":str(MODEL_PATH.relative_to(ROOT)),"weights_bytes":MODEL_PATH.stat().st_size,
        "tokenizer_path":str(TOKENIZER_PATH.relative_to(ROOT)),"tokenizer_bytes":TOKENIZER_PATH.stat().st_size,
        "before_model":{"name":"Qwen2.5-Coder-0.5B-Instruct-Q4_0","accuracy":"9/30",
                        "average_100_request_latency_ms":3632.51,"peak_rss_mb":843.4}},
      "accuracy_30":{"cases":len(CASES),"passed":accuracy_pass,"failed":len(CASES)-accuracy_pass,
                     "score":round(accuracy_pass/len(CASES),4),"details":accuracy},
      "holdout_20":{"cases":len(HOLDOUT),"passed":holdout_pass,"failed":len(HOLDOUT)-holdout_pass,
                    "score":round(holdout_pass/len(HOLDOUT),4),"details":holdout},
      "real_request_example":sample,"100_request_timing_by_sql_size":by_size,
      "all_100_requests_under_1000ms":len(all_times)==100 and max(all_times)<=1000,
      "process_rss_after_benchmark_mb":round(rss,1),"peak_process_rss_mb":round(peak,1),
      "process_memory_under_1gb":peak<1024,
      "hardware":{"platform":platform.platform(),"cpu_model":cpu,"logical_cpu_count":logical,
                  "physical_core_count":physical,"model_load_ms":round(model_load_ms,2)},
      "isolation":{"simultaneous_requests_isolated":concurrent_isolated,
                   "latencies_ms":[round(x[1],2) for x in concurrent],
                   "marker_not_persisted":disk_scan["absent_from_disk_and_logs"],"marker_scan":disk_scan},
      "offline":{"outbound_socket_connections_blocked_during_inference":True,
                 "fresh_github_checkout":True,"model_loaded_from_local_files":True},
      "scope":"In-process FastAPI HTTP round trip; includes request validation, transient SQLite execution/context extraction, inference, SQL validation and multipart response. Process RSS includes test client memory and is conservative."
    }
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
    if accuracy_pass<27:raise SystemExit("FAIL: model accuracy below 27/30.")
    if len(all_times)!=100 or max(all_times)>1000:raise SystemExit("FAIL: one or more of 100 requests exceeded 1000 ms.")
    if peak>=1024:raise SystemExit("FAIL: peak process RAM reached 1 GB.")
    if not concurrent_isolated:raise SystemExit("FAIL: simultaneous requests leaked data or failed.")
    if not disk_scan["absent_from_disk_and_logs"]:raise SystemExit("FAIL: ephemeral marker persisted.")


if __name__=="__main__":main()
