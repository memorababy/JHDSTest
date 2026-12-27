"""Oracle-backed deterministic fake-model acceptance run through process_request."""
from __future__ import annotations
import re, sqlite3
from collections import Counter
from memory_engine.stateless import process_request
from benchmarks.run_model_eval import CASES, HOLDOUT, SCHEMA, score, sqlite_effects

class FakeCorrectModel:
    def __init__(self, actions): self.actions=actions
    def generate(self, task, context, dialect=None, context_build_ms=0.0):
        if task not in self.actions: raise AssertionError("No oracle action registered for task")
        return {"actions":self.actions[task]}

def actions_for_case(case):
    task=case["task"]; low=task.lower()
    match=re.search(r"\buser(?:_id)?\s+([a-z0-9_-]+)",low)
    uid=match.group(1) if match else (case.get("expected_rows") or [["",""]])[0][0]
    db=sqlite3.connect(":memory:")
    try:
        db.executescript(case["sql"])
        names={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        before=db.execute("SELECT user_id,key,value FROM memories ORDER BY id").fetchall() if "memories" in names else []
        after=[tuple(r) for r in case.get("expected_rows",[])]
        if "duplicate" in low: return [{"operation":"delete_duplicates","user_id":uid}]
        if case.get("expected_columns"):
            existing={r[1] for r in db.execute("PRAGMA table_info(memories)")}
            col=next(x for x in case["expected_columns"] if x not in existing)
            return [{"operation":"add_column","table":"memories","column":col,"type":"TEXT"}]
        if case.get("expected_index_columns"):
            return [{"operation":"create_index","table":"memories","columns":case["expected_index_columns"]}]
        parts=[x.lower() for x in case.get("expected_sql_contains",[])]
        if "insert" in parts:
            return [{"operation":"insert","user_id":r[0],"key":r[1],"value":r[2]} for r in (Counter(after)-Counter(before)).elements()]
        if "update" in parts:
            for old in before:
                new=next((r for r in after if r[:2]==old[:2] and r[2]!=old[2]),None)
                if new:return [{"operation":"update","user_id":new[0],"key":new[1],"value":new[2]}]
        if "delete" in parts:
            row=next(iter((Counter(before)-Counter(after)).elements()))
            id_match=re.search(r"\bid\s+(\d+)",low)
            return [{"operation":"delete","user_id":row[0],"id":int(id_match.group(1))}] if id_match else [{"operation":"delete","user_id":row[0],"key":row[1]}]
        if case.get("expected_columns") is not None and "create" in parts:
            table=re.search(r"table\s+([A-Za-z_][A-Za-z0-9_]*)",task,re.I).group(1)
            return [{"operation":"create_table","table":table,"columns":[{"name":"id","type":"INTEGER","primary_key":True},{"name":"payload","type":"TEXT"}]}]
        if "drop" in low:
            table=re.search(r"table\s+([A-Za-z_][A-Za-z0-9_]*)",task,re.I).group(1)
            return [{"operation":"drop_table","table":table}]
        if "count" in low:return [{"operation":"count","user_id":uid}]
        if "list" in low or "summarize" in low:return [{"operation":"list","user_id":uid,"field":"key" if "key" in low else "value"}]
        expected=[str(x).lower() for x in case.get("expected_json_contains",[])]
        if any(w in low for w in ("unknown","unavailable","missing")) or "unavailable" in expected:
            return [{"operation":"none","status":"unavailable"}]
        if "unchanged" in expected or "no_change" in expected:
            return [{"operation":"none","status":"unchanged"}]
        if not after:
            return [{"operation":"none","status":"unchanged"}]
        if expected:
            row=next((r for r in after if any(w in str(r[2]).lower() for w in expected)),after[0])
            return [{"operation":"read","user_id":row[0],"key":row[1]}]
        return [{"operation":"none","status":"unchanged"}]
    finally: db.close()

def main():
    oracle={c["task"]:actions_for_case(c) for c in CASES+HOLDOUT}
    model=FakeCorrectModel(oracle)
    for label,cases in (("main",CASES),("holdout",HOLDOUT)):
        passed=0
        for case in cases:
            out_sql,out_json,_=process_request(case["sql"].encode(),case["task"],model,case.get("dialect","sqlite"))
            ok,errors=score(case,out_sql,out_json)
            if not ok:raise AssertionError(f"fake model {label}/{case['id']} failed: {errors}")
            passed+=1
        print(f"FAKE_MODEL_{label.upper()}={passed}/{len(cases)}")
    for i in range(100):
        size=(1000,10000,100000)[i%3]; op=i%4; uid=f"u{i+3000}"; seed=f"seed-{i}"
        sql=(SCHEMA+"\n"+f"INSERT INTO memories VALUES (1,'{uid}','seed','{seed}','2026-01-01');\n").encode()
        pad=size-len(sql)
        if pad>=4:sql+=b"--"+b"x"*(pad-3)+b"\n"
        if op==0:
            task=f"Remember for user {uid} that language is Python. Store key language and value Python."
            action=[{"operation":"insert","user_id":uid,"key":"language","value":"Python"}]
        elif op==1:
            task=f"Update user {uid} key seed from {seed} to revised-{i}."
            action=[{"operation":"update","user_id":uid,"key":"seed","value":f"revised-{i}"}]
        elif op==2:
            task=f"Delete only key seed for user {uid}. Report deletion."
            action=[{"operation":"delete","user_id":uid,"key":"seed"}]
        else:
            task=f"Read the seed value for user {uid} and return it in JSON without changing SQL."
            action=[{"operation":"read","user_id":uid,"key":"seed"}]
        fake=FakeCorrectModel({task:action})
        out_sql,out_json,_=process_request(sql,task,fake,"sqlite")
        rows=sqlite_effects(out_sql)["rows"]
        body=out_json.decode().lower()
        if op==0:ok=any(r[0]==uid and r[1]=="language" and r[2]=="Python" for r in rows) and "python" in body
        elif op==1:ok=any(r[0]==uid and r[1]=="seed" and r[2]==f"revised-{i}" for r in rows) and f"revised-{i}" in body
        elif op==2:ok=not any(r[0]==uid and r[1]=="seed" for r in rows) and "delete" in body
        else:ok=any(r[0]==uid and r[1]=="seed" and r[2]==seed for r in rows) and seed in body
        if not ok:raise AssertionError(f"fake model timed request {i+1} failed")
    print("FAKE_MODEL_TIMED=100/100")

if __name__=="__main__":main()
