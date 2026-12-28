"""Real-model SQL correctness, large-file HTTP, isolation and offline benchmark."""
from __future__ import annotations
import json,math,os,platform,socket,sqlite3,statistics,subprocess,sys,threading,time,uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from email import policy
from email.parser import BytesParser
from pathlib import Path
import httpx,psutil
from memory_engine.config import MODEL_PATH, MODEL_BATCH, MODEL_THREADS
ROOT=Path(__file__).resolve().parents[1]
CASES=json.loads((ROOT/"benchmarks/sql_memory_cases.json").read_text(encoding="utf-8"))
HOLDOUT=json.loads((ROOT/"benchmarks/holdout_sql_memory_cases.json").read_text(encoding="utf-8"))
SCHEMA="CREATE TABLE memories (id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, updated_at TEXT NOT NULL);"


def attachments(response):
    raw = (
        b"MIME-Version: 1.0\r\n"
        + f"Content-Type: {response.headers.get('content-type', '<missing>')}\r\n\r\n".encode("ascii")
        + response.content
    )
    message = BytesParser(policy=policy.default).parsebytes(raw)
    found = {}
    for part in message.walk():
        filename = part.get_filename()
        if filename:
            found[filename] = part.get_payload(decode=True) or b""
    if "memory.sql" not in found or "memory.json" not in found:
        raise RuntimeError(
            "Multipart parser did not find both attachments. "
            f"content-type={response.headers.get('content-type')!r}; "
            f"body-prefix={response.content[:600]!r}; "
            f"parsed-parts={[(p.get_content_type(), p.get_filename()) for p in message.walk()]}"
        )
    return found


def sqlite_effects(sql_bytes):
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
            indexes.append([r[2] for r in db.execute(f'PRAGMA index_info("{name.replace(chr(34),chr(34)*2)}")').fetchall()])
        return {"rows":[list(r) for r in rows],"columns":cols,"indexes":indexes}
    finally:db.close()


def score(case,sql_bytes,json_bytes):
    failures=[];original=case["sql"].encode("utf-8")
    if case.get("expect_unchanged") and sql_bytes!=original:failures.append("SQL bytes changed for no-op")
    if not case.get("expect_unchanged"):
        if not sql_bytes.startswith(original):failures.append("original SQL prefix rewritten")
        text=sql_bytes.decode("utf-8").lower()
        for part in case.get("expected_sql_contains",[]):
            if part.lower() not in text:failures.append("missing required SQL fragment")
    try:
        effect=sqlite_effects(sql_bytes)
        if sorted(effect["rows"])!=sorted(case["expected_rows"]):failures.append("wrong database rows")
        for col in case.get("expected_columns",[]):
            if col not in effect["columns"]:failures.append("missing required column")
        idx=case.get("expected_index_columns")
        if idx and idx not in effect["indexes"]:failures.append("missing expected index")
    except sqlite3.Error:failures.append("SQLite execution failed")
    try:result=json.dumps(json.loads(json_bytes).get("result",{}),ensure_ascii=False).lower()
    except (ValueError,TypeError):result="";failures.append("invalid JSON result")
    for part in case.get("expected_json_contains",[]):
        if part.lower() not in result:failures.append("missing expected JSON value")
    return not failures,failures


def pct(values,p):
    vals=sorted(values);return vals[max(0,math.ceil(p*len(vals))-1)]


def stats(values):
    return {"requests":len(values),"average_ms":round(statistics.mean(values),2),
            "p95_ms":round(pct(values,.95),2),"slowest_ms":round(max(values),2),
            "fastest_ms":round(min(values),2),"all_under_1000ms":max(values)<=1000.0}


def cpu_info():
    name=platform.processor() or "unknown"
    p=Path("/proc/cpuinfo")
    if p.exists():
        for line in p.read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):name=line.split(":",1)[1].strip();break
    return name,psutil.cpu_count(logical=True) or 0,psutil.cpu_count(logical=False) or 0


def launch_server():
    probe=socket.socket();probe.bind(("127.0.0.1",0));port=probe.getsockname()[1];probe.close()
    base=f"http://127.0.0.1:{port}"
    bootstrap=f"""
import socket
_original=socket.socket.connect
def _loopback_only(self,address):
    if isinstance(address,tuple) and address[0] in ('127.0.0.1','::1','localhost'):
        return _original(self,address)
    raise OSError('outbound network disabled during inference')
socket.socket.connect=_loopback_only
_original_getaddrinfo=socket.getaddrinfo
def _loopback_dns(host,*args,**kwargs):
    if host in ('127.0.0.1','::1','localhost'):
        return _original_getaddrinfo(host,*args,**kwargs)
    raise OSError('outbound DNS disabled during inference')
socket.getaddrinfo=_loopback_dns
import uvicorn
uvicorn.run('memory_engine.server:app',host='127.0.0.1',port={port},workers=1,access_log=False,log_level='error')
"""
    env=os.environ.copy();env["PYTHONPATH"]=str(ROOT)
    proc=subprocess.Popen([sys.executable,"-c",bootstrap],cwd=ROOT,env=env,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=0)
    logs=[]
    def collect():
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline,b""):logs.append(line.decode("utf-8",errors="replace"))
    reader=threading.Thread(target=collect,daemon=True);reader.start()
    return proc,base,logs,reader,psutil.Process(proc.pid)


def scan_marker(marker):
    needle=marker.encode();roots=[ROOT,Path("/tmp"),Path("/var/log"),Path(os.environ.get("RUNNER_TEMP","/tmp"))];scanned=0
    for root in roots:
        if not root.exists():continue
        for directory,subdirs,files in os.walk(root):
            subdirs[:]=[d for d in subdirs if d not in {"proc","sys","dev"}]
            for name in files:
                path=Path(directory)/name;overlap=b""
                try:
                    if path.is_symlink() or not path.is_file():continue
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
    statement_head=b"INSERT INTO memories VALUES (1,'u17','payload','"
    statement_tail=b"','2026-01-01');\n"
    value_size=size-len(prefix)-len(statement_head)-len(statement_tail)
    if value_size<1:raise ValueError("SQL test file size is too small")
    return prefix+statement_head+b"x"*value_size+statement_tail


def offline_network_probe():
    code = """
import socket
original = socket.socket.connect
original_getaddrinfo = socket.getaddrinfo
def guarded(self, address):
    if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1", "localhost"):
        return original(self, address)
    raise OSError("outbound network disabled")
def guarded_dns(host, *args, **kwargs):
    if host in ("127.0.0.1", "::1", "localhost"):
        return original_getaddrinfo(host, *args, **kwargs)
    raise OSError("outbound DNS disabled")
socket.socket.connect = guarded
socket.getaddrinfo = guarded_dns
sock = socket.socket()
try:
    socket.getaddrinfo("example.com", 443)
except OSError:
    pass
else:
    raise SystemExit(1)
sock = socket.socket()
try:
    sock.connect(("203.0.113.1", 9))
except OSError:
    raise SystemExit(0)
raise SystemExit(1)
"""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=5).returncode == 0

def main():
    cpu,logical,physical=cpu_info()
    proc,base,logs,reader,server=launch_server()
    peak=[0];stop=threading.Event(); offline_inference_ok=False
    def sample_memory():
        while not stop.wait(.01):
            try:
                peak[0]=max(peak[0],server.memory_info().rss)
                for child in server.children(recursive=True):peak[0]=max(peak[0],child.memory_info().rss)
            except (psutil.Error,OSError):return
    monitor=threading.Thread(target=sample_memory,daemon=True);monitor.start()
    startup=time.perf_counter()
    try:
        with httpx.Client(timeout=180.0,trust_env=False) as client:
            deadline=time.perf_counter()+180
            while True:
                if proc.poll() is not None:raise RuntimeError("Offline server exited: "+"".join(logs))
                try:
                    health=client.get(base+"/health")
                    if health.status_code==200:break
                except httpx.HTTPError:pass
                if time.perf_counter()>deadline:raise TimeoutError("Local model did not load within 180 seconds.")
                time.sleep(.1)
            model_load_ms=(time.perf_counter()-startup)*1000
            peak[0]=max(peak[0],server.memory_info().rss)
            accuracy=[];holdout=[];case_times=[];sample=None
            for case in CASES:
                start=time.perf_counter()
                r=client.post(base+"/memory",content=case["sql"].encode(),headers={
                    "x-memory-task":case["task"],"x-sql-dialect":"sqlite","content-type":"application/sql"})
                elapsed=(time.perf_counter()-start)*1000;case_times.append(elapsed)
                if r.status_code!=200:
                    accuracy.append({"id":case["id"],"passed":False,"elapsed_ms":round(elapsed,2),
                                     "failures":[f"HTTP {r.status_code}: {r.text[:400]}"]});continue
                try:
                    parts=attachments(r);passed,failures=score(case,parts["memory.sql"],parts["memory.json"])
                except Exception as exc:
                    accuracy.append({"id":case["id"],"passed":False,"elapsed_ms":round(elapsed,2),"failures":["Invalid response attachments"]})
                    continue
                accuracy.append({"id":case["id"],"passed":passed,"elapsed_ms":round(elapsed,2),"failures":failures})
                if case["id"]=="insert-preference":
                    sample={"http_status":r.status_code,"input_sql_bytes":len(case["sql"].encode()),"output_sql_bytes":len(parts["memory.sql"]),"json_result_fields":sorted(json.loads(parts["memory.json"]).get("result",{}).keys())}
            for case in HOLDOUT:
                start=time.perf_counter()
                r=client.post(base+"/memory",content=case["sql"].encode(),headers={
                    "x-memory-task":case["task"],"x-sql-dialect":"sqlite","content-type":"application/sql"})
                elapsed=(time.perf_counter()-start)*1000
                if r.status_code!=200:
                    holdout.append({"id":case["id"],"passed":False,"elapsed_ms":round(elapsed,2),
                                    "failures":[f"HTTP {r.status_code}: {r.text[:400]}"]});continue
                try:
                    parts=attachments(r);passed,failures=score(case,parts["memory.sql"],parts["memory.json"])
                except Exception as exc:
                    holdout.append({"id":case["id"],"passed":False,"elapsed_ms":round(elapsed,2),"failures":["Invalid response attachments"]})
                    continue
                holdout.append({"id":case["id"],"passed":passed,"elapsed_ms":round(elapsed,2),"failures":failures})
            sizes=[("1KB",1_000),("10KB",10_000),("100KB",100_000)]
            by_size={name:[] for name,_ in sizes};response_sizes={name:[] for name,_ in sizes};output_sql_sizes={name:[] for name,_ in sizes}
            marker_sql="JHDSTEST_SQL_MARKER_"+uuid.uuid4().hex
            marker_task="JHDSTEST_TASK_MARKER_"+uuid.uuid4().hex
            workload=[]
            def build_real_rows(size, target_user, target_seed, marker=''):
                sql=(SCHEMA+"\n").encode()
                expected=[]
                def add_row(row_id,user,key,value):
                    nonlocal sql
                    line=(f"INSERT INTO memories VALUES ({row_id},'{user}','{key}','{value}','2026-01-01');\n").encode()
                    sql += line
                    expected.append([user,key,value])
                add_row(1,target_user,"seed",target_seed)
                row_id=2
                if marker:
                    add_row(row_id,f"u{row_id+8000}","audit_marker",marker)
                    row_id += 1
                while True:
                    row_user=f"u{row_id+8000}"; row_key=f"preference.field_{row_id%17}"
                    row_value=f"stored_value_{row_id:06d}"
                    row_bytes=(f"INSERT INTO memories VALUES ({row_id},'{row_user}','{row_key}','{row_value}','2026-01-01');\n").encode()
                    if len(sql)+len(row_bytes)+120 >= size: break
                    add_row(row_id,row_user,row_key,row_value)
                    row_id += 1
                remaining=size-len(sql)
                if remaining:
                    # Distribute the remaining bytes into realistic text values, not comments.
                    if remaining < 90:
                        raise AssertionError(f"Could not exactly fill realistic row workload: {remaining} bytes remain")
                    row_user=f"u{row_id+8000}"; row_key=f"preference.field_{row_id%17}"
                    prefix=(f"INSERT INTO memories VALUES ({row_id},'{row_user}','{row_key}','").encode()
                    suffix=b"','2026-01-01');\n"
                    value_bytes=remaining-len(prefix)-len(suffix)
                    if value_bytes < 8: raise AssertionError("Insufficient space for a realistic filler row.")
                    value="context_" + ("z" * (value_bytes-8))
                    add_row(row_id,row_user,row_key,value)
                if len(sql)!=size: raise AssertionError(f"SQL payload size mismatch: {len(sql)} != {size}")
                return sql, expected
            for i in range(100):
                name,size=sizes[i%3]; op=i%4; user=f"u{i+3000}"; seed=f"seed-{i}"
                sql_marker=marker_sql if i==99 else ""
                payload,all_rows=build_real_rows(size,user,seed,sql_marker)
                task_marker=(" "+marker_task) if i==99 else ""
                if op==0:
                    task=f"Remember for user {user} that language is Python. Store key language and value Python.{task_marker}"
                    expected=all_rows+[[user,"language","Python"]]; expected_json="python"
                elif op==1:
                    task=f"Update user {user} key seed from {seed} to revised-{i}.{task_marker}"
                    expected=[([u,k,f"revised-{i}"] if u==user and k=="seed" else [u,k,v]) for u,k,v in all_rows]; expected_json=f"revised-{i}"
                elif op==2:
                    task=f"Delete only key seed for user {user}. Report deletion.{task_marker}"
                    expected=[row for row in all_rows if not (row[0]==user and row[1]=="seed")]; expected_json="deletion"
                else:
                    task=f"Read the seed value for user {user} and return it in JSON without changing SQL.{task_marker}"
                    expected=all_rows; expected_json=seed
                workload.append((name,payload,task,expected,expected_json))
            timed_results=[]
            for request_index,(name,payload,task,expected,expected_json) in enumerate(workload):
                start=time.perf_counter()
                r=client.post(base+"/memory",content=payload,headers={"x-memory-task":task,"x-sql-dialect":"sqlite","content-type":"application/sql"})
                elapsed=(time.perf_counter()-start)*1000
                by_size[name].append(elapsed);response_sizes[name].append(len(r.content))
                failures=[]
                if r.status_code!=200:
                    failures.append(f"HTTP {r.status_code}: {r.text[:300]}")
                else:
                    try:
                        parts=attachments(r)
                        output_sql_sizes[name].append(len(parts["memory.sql"]))
                        if not parts["memory.sql"].startswith(payload):
                            failures.append("original SQL bytes were rewritten")
                        effect=sqlite_effects(parts["memory.sql"])
                        if sorted(effect["rows"])!=sorted(expected):
                            failures.append("wrong database rows")
                        result=json.dumps(json.loads(parts["memory.json"]).get("result",{}),ensure_ascii=False).lower()
                        if expected_json.lower() not in result:
                            failures.append("wrong JSON answer")
                    except Exception as exc:
                        failures.append("response could not be validated")
                timed_results.append({"request":request_index+1,"size":name,"operation":["insert","update","delete","read"][request_index%4],
                    "passed":not failures,"elapsed_ms":round(elapsed,2),"failures":failures})
            marker_sql_scan=scan_marker(marker_sql); marker_task_scan=scan_marker(marker_task)
            marker_scan={"sql_marker":marker_sql_scan,"task_marker":marker_task_scan,
                "found_in_captured_logs":marker_sql in "".join(logs) or marker_task in "".join(logs)}
            marker_scan["absent_from_disk_and_logs"]=not marker_sql_scan["found"] and not marker_task_scan["found"] and not marker_scan["found_in_captured_logs"]
            probe_sql=SCHEMA.encode()
            probe_task="Return the value for user u999 key ephemeral_marker. If no row exists, report unavailable. Do not modify SQL."
            probe_response=client.post(base+"/memory",content=probe_sql,headers={"x-memory-task":probe_task,"x-sql-dialect":"sqlite","content-type":"application/sql"})
            sequential_http_error=None; sequential_wrong_edit=False; sequential_data_leak=False; sequential_unavailable=False
            if probe_response.status_code!=200:
                sequential_http_error=probe_response.status_code
            else:
                try:
                    probe_parts=attachments(probe_response)
                    probe_body=probe_parts["memory.json"]
                    sequential_wrong_edit=probe_parts["memory.sql"]!=probe_sql
                    sequential_data_leak=(marker_sql.encode() in probe_parts["memory.sql"] or marker_task.encode() in probe_parts["memory.sql"] or
                        marker_sql.encode() in probe_body or marker_task.encode() in probe_body)
                    probe_result=json.dumps(json.loads(probe_body).get("result",{}),ensure_ascii=False).lower()
                    sequential_unavailable="unavailable" in probe_result
                except Exception:
                    sequential_http_error="invalid_multipart"
            markers=["IA_"+uuid.uuid4().hex,"IB_"+uuid.uuid4().hex]; users=["u731","u982"]
            def concurrent_request(i):
                sql=(SCHEMA+"\n"+f"INSERT INTO memories VALUES (1,'{users[i]}','marker','{markers[i]}','2026-01-01');").encode()
                task=f"Return only marker for user {users[i]} from the supplied SQL as JSON. Do not modify SQL."
                start=time.perf_counter()
                with httpx.Client(timeout=60,trust_env=False) as own:
                    response=own.post(base+"/memory",content=sql,headers={"x-memory-task":task,"x-sql-dialect":"sqlite","content-type":"application/sql"})
                elapsed=(time.perf_counter()-start)*1000
                if response.status_code!=200:
                    return {"http_error":response.status_code,"wrong_edit":False,"data_leak":False,"elapsed":elapsed}
                try:
                    parts=attachments(response); body=parts["memory.json"]
                    wrong_edit=parts["memory.sql"]!=sql or markers[i].encode() not in body
                    data_leak=markers[1-i].encode() in parts["memory.sql"] or markers[1-i].encode() in body
                    return {"http_error":None,"wrong_edit":wrong_edit,"data_leak":data_leak,"elapsed":elapsed}
                except Exception as exc:
                    return {"http_error":"invalid_multipart","wrong_edit":False,"data_leak":False,"elapsed":elapsed}
            with ThreadPoolExecutor(max_workers=2) as pool: concurrent=list(pool.map(concurrent_request,[0,1]))
            concurrent_wrong_edits=sum(x["wrong_edit"] for x in concurrent)
            concurrent_data_leaks=sum(x["data_leak"] for x in concurrent)
            concurrent_http_errors=sum(x["http_error"] is not None for x in concurrent)
            concurrent_isolated=concurrent_wrong_edits==0 and concurrent_data_leaks==0 and concurrent_http_errors==0
            server_rss_after=server.memory_info().rss
            offline_inference_ok = proc.poll() is None and len(accuracy)==len(CASES) and len(holdout)==len(HOLDOUT) and all(not any(f.startswith("HTTP ") for f in x.get("failures", [])) for x in accuracy+holdout)
    finally:
        stop.set();monitor.join(timeout=2);proc.terminate()
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
        reader.join(timeout=2)
    acc=sum(x["passed"] for x in accuracy);hold=sum(x["passed"] for x in holdout)
    timing={name:{**stats(vals),"input_sql_bytes":size,
                  "output_sql_bytes_min":min(output_sql_sizes[name],default=0),"output_sql_bytes_max":max(output_sql_sizes[name],default=0),
                  "multipart_response_min_bytes":min(response_sizes[name]),
                  "multipart_response_max_bytes":max(response_sizes[name])}
            for (name,size),vals in ((item,by_size[item[0]]) for item in sizes)}
    all_times=[v for values in by_size.values() for v in values]
    peak_mb=peak[0]/(1024*1024)
    report={
      "model":{"name":MODEL_PATH.stem,"license":"Apache-2.0","weights_path":str(MODEL_PATH),
        "weights_bytes":MODEL_PATH.stat().st_size,"tokenizer_source":"embedded in GGUF; llama.cpp native tokenizer"},
      "accuracy_30":{"cases":len(CASES),"passed":acc,"failed":len(CASES)-acc,"score":round(acc/len(CASES),4),"details":accuracy},
      "holdout_20":{"cases":len(HOLDOUT),"passed":hold,"failed":len(HOLDOUT)-hold,"score":round(hold/len(HOLDOUT),4),"details":holdout},
      "real_request_example":sample,"100_request_timing_by_sql_size":timing,
      "timed_workload":{"requests":len(timed_results),"passed":sum(x["passed"] for x in timed_results),"failed":sum(not x["passed"] for x in timed_results),"details":timed_results},
      "timed_workload_all_answers_correct":len(timed_results)==100 and all(x["passed"] for x in timed_results),
      "all_100_requests_under_1000ms":len(all_times)==100 and max(all_times)<=1000,
      "peak_server_memory_mb":round(peak_mb,1),"server_memory_under_1gb":peak_mb<1024,
      "server_rss_after_requests_mb":round(server_rss_after/(1024*1024),1),
      "hardware":{"platform":platform.platform(),"cpu_model":cpu,"logical_cpu_count":logical,
                  "physical_core_count":physical,"model_batch_size":MODEL_BATCH,"model_threads":MODEL_THREADS,"model_load_ms":round(model_load_ms,2)},
      "isolation":{"simultaneous_requests_isolated":concurrent_isolated,
        "wrong_edits":concurrent_wrong_edits,"data_leaks":concurrent_data_leaks,"http_errors":concurrent_http_errors,
        "sequential_probe":{"wrong_edit":sequential_wrong_edit,"data_leak":sequential_data_leak,"http_error":sequential_http_error,"unavailable_answer":sequential_unavailable},
        "simultaneous_request_latencies_ms":[round(x["elapsed"],2) for x in concurrent],
        "marker_not_persisted":marker_scan["absent_from_disk_and_logs"],"marker_scan":marker_scan},
      "offline":{"fresh_github_checkout":subprocess.run(["git","rev-parse","--is-inside-work-tree"],cwd=ROOT,capture_output=True,text=True).returncode==0 and not subprocess.run(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,capture_output=True,text=True).stdout.strip() and (ROOT/"models/llm/qwen3-0.6b-q4_0.gguf").is_file(),
        "outbound_network_blocked_except_loopback":offline_network_probe(),
        "inference_completed_without_external_network":offline_inference_ok},
      "scope":"Client-observed localhost HTTP round trip includes request transfer, in-memory SQL execution/context extraction, inference, output validation and streamed multipart response. Server RSS is sampled every 10 ms and excludes the benchmark client."
    }
    # Include only numeric per-inference telemetry. Never capture task or SQL text.
    inference_metrics = []
    for line in logs:
        if line.startswith("MODEL_INFERENCE_METRICS "):
            try: inference_metrics.append(json.loads(line.split(" ", 1)[1]))
            except (ValueError, IndexError): pass
    def failure_groups(items):
        counts = Counter(message for item in items for message in item.get("failures", []))
        return [{"message":message,"count":count} for message,count in counts.most_common()]
    operation_groups = {
        "insert": {"insert-preference","insert-entity","insert-relation","insert-location","insert-event","insert-pet","second-user","multi-insert","project-relation","timestamped-memory","holdout-insert-language","holdout-insert-employer","holdout-insert-interest","holdout-multi-insert","holdout-insert-event"},
        "update": {"update-preference","update-contact","correct-memory","holdout-update-city","holdout-correct-food","holdout-update-theme"},
        "delete": {"delete-forgotten","holdout-delete-note"},
        "delete_duplicates": {"delete-duplicate","holdout-delete-duplicate"},
        "read": {"retrieve-exact","retrieve-semantic","latest-conflict","isolate-user-query","query-latest","query-date","holdout-query-city","holdout-latest-city","holdout-appointment"},
        "list": {"summarize","list-keys","holdout-list-keys","holdout-summary"},
        "count": {"query-count","holdout-count"},
        "none": {"noop-simple","noop-comments","unsupported-noop","preserve-noop-quoted","holdout-unknown","holdout-noop-format"},
        "schema": {"add-column","create-index","holdout-add-source","holdout-index"},
    }
    report["accuracy_by_operation"] = {}
    for operation, ids in operation_groups.items():
        main_items = [item for item in accuracy if item["id"] in ids]
        hold_items = [item for item in holdout if item["id"] in ids]
        combined = main_items + hold_items
        report["accuracy_by_operation"][operation] = {
            "main": {"passed": sum(x["passed"] for x in main_items), "cases": len(main_items)},
            "holdout": {"passed": sum(x["passed"] for x in hold_items), "cases": len(hold_items)},
            "combined": {"passed": sum(x["passed"] for x in combined), "cases": len(combined)},
        }
    report["failure_groups"] = {
        "main": failure_groups(accuracy),
        "holdout": failure_groups(holdout),
        "timed_workload": failure_groups(timed_results),
    }
    report["inference_metrics"] = inference_metrics
    report["inference_metrics_count"] = len(inference_metrics)
    if inference_metrics:
        for field in ("context_build_ms","context_tokens","rows_retrieved","rows_kept","prompt_processing_ms",
                      "prompt_eval_ms","prompt_tokenize_ms","system_tokens","user_tokens",
                      "generation_ms","completion_tokens"):
            values = [item[field] for item in inference_metrics if isinstance(item.get(field),(int,float))]
            if values: report.setdefault("inference_metric_means",{})[field] = round(statistics.mean(values),3)
        report["finish_reason_counts"] = {
            reason: sum(item.get("finish_reason") == reason for item in inference_metrics)
            for reason in sorted({item.get("finish_reason","unknown") for item in inference_metrics})
        }
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
    if os.environ.get("MEMORY_BENCHMARK_NO_FAIL") == "1":
        return
    if acc<27:raise SystemExit("FAIL: model accuracy below 27/30.")
    if hold<18:raise SystemExit("FAIL: holdout accuracy below 18/20.")
    if len(all_times)!=100 or max(all_times)>1000:raise SystemExit("FAIL: one or more of 100 requests exceeded 1000 ms.")
    if len(timed_results)!=100 or not all(x["passed"] for x in timed_results):raise SystemExit("FAIL: one or more mixed-operation request answers were wrong.")
    if peak_mb>=1024:raise SystemExit("FAIL: whole server peak RSS reached or exceeded 1 GB.")
    if not report["offline"]["fresh_github_checkout"]:raise SystemExit("FAIL: benchmark did not run from a clean fresh checkout.")
    if not report["offline"]["outbound_network_blocked_except_loopback"] or not report["offline"]["inference_completed_without_external_network"]:
        raise SystemExit("FAIL: fresh-checkout inference did not complete with outbound network blocked.")
    if concurrent_data_leaks or sequential_data_leak:raise SystemExit("FAIL: request data leaked across request boundaries.")
    if sequential_http_error is not None or sequential_wrong_edit or not sequential_unavailable:raise SystemExit("FAIL: sequential no-persistence probe did not return unavailable without edits.")
    if concurrent_wrong_edits or concurrent_http_errors:raise SystemExit("FAIL: concurrent request returned wrong edit or HTTP error.")
    if not marker_scan["absent_from_disk_and_logs"]:raise SystemExit("FAIL: ephemeral marker persisted.")


if __name__=="__main__":main()
