"""Oracle-backed deterministic fake-model acceptance run through process_request."""
from __future__ import annotations
from memory_engine.stateless import process_request
from benchmarks.run_model_eval import CASES, HOLDOUT, SCHEMA, score, sqlite_effects

class FakeCorrectModel:
    def __init__(self, actions): self.actions=actions
    def generate(self, task, context, dialect=None, context_build_ms=0.0):
        if task not in self.actions: raise AssertionError("No oracle action registered for task")
        return {"actions":self.actions[task]}

def _insert(u, k, v): return {"operation": "insert", "user_id": u, "key": k, "value": v}
def _update(u, k, v): return {"operation": "update", "user_id": u, "key": k, "value": v}
def _read(u, k): return {"operation": "read", "user_id": u, "key": k}
def _list(u, field): return {"operation": "list", "user_id": u, "field": field}
def _delete(u, row_id): return {"operation": "delete", "user_id": u, "id": row_id}
def _dedupe(u): return {"operation": "delete_duplicates", "user_id": u}
def _count(u): return {"operation": "count", "user_id": u}

_UNCHANGED = {"operation": "none", "status": "unchanged"}
_UNAVAILABLE = {"operation": "none", "status": "unavailable"}
_ADD_SOURCE = {"operation": "add_column", "table": "memories", "column": "source", "type": "TEXT"}
_INDEX = {"operation": "create_index", "table": "memories", "columns": ["user_id", "key"]}

# The correct actions for every acceptance case, written out by case id (no guessing).
ACTIONS = {
    "noop-simple": [_UNCHANGED],
    "noop-comments": [_UNCHANGED],
    "insert-preference": [_insert("u17", "preference.theme", "dark mode")],
    "update-preference": [_update("u17", "preference.theme", "dark")],
    "delete-forgotten": [_delete("u17", 4)],
    "retrieve-exact": [_read("u17", "preference.theme")],
    "retrieve-semantic": [_read("u17", "preference.theme")],
    "summarize": [_list("u17", "value")],
    "latest-conflict": [_read("u17", "city")],
    "insert-entity": [_insert("u17", "pet", "Milo")],
    "insert-relation": [_insert("u17", "employer", "Acme Robotics")],
    "insert-location": [_insert("u17", "city", "Singapore")],
    "insert-event": [_insert("u17", "appointment", "dentist 2026-12-30")],
    "insert-pet": [_insert("u17", "pet.cat", "Nori")],
    "isolate-user-query": [_read("u17", "city")],
    "second-user": [_insert("u99", "preference.layout", "compact")],
    "update-contact": [_update("u17", "contact.email", "sara@example.com")],
    "query-latest": [_read("u17", "employer")],
    "multi-insert": [_insert("u17", "favorite.color", "blue"), _insert("u17", "favorite.food", "ramen")],
    "add-column": [_ADD_SOURCE],
    "create-index": [_INDEX],
    "delete-duplicate": [_dedupe("u17")],
    "correct-memory": [_update("u17", "favorite.color", "green")],
    "project-relation": [_insert("u17", "project", "Project Atlas")],
    "query-date": [_read("u17", "appointment")],
    "list-keys": [_list("u17", "key")],
    "unsupported-noop": [_UNAVAILABLE],
    "query-count": [_count("u17")],
    "timestamped-memory": [_insert("u17", "job.started", "2026-12-01 at Acme")],
    "preserve-noop-quoted": [_UNCHANGED],
    "holdout-query-city": [_read("u21", "city")],
    "holdout-insert-language": [_insert("u21", "language", "Python")],
    "holdout-update-city": [_update("u21", "city", "Tokyo")],
    "holdout-delete-note": [_delete("u21", 7)],
    "holdout-correct-food": [_update("u21", "favorite.food", "coffee")],
    "holdout-insert-employer": [_insert("u21", "employer", "Northwind")],
    "holdout-insert-interest": [_insert("u21", "interest", "astronomy")],
    "holdout-list-keys": [_list("u21", "key")],
    "holdout-latest-city": [_read("u21", "city")],
    "holdout-appointment": [_read("u21", "appointment")],
    "holdout-summary": [_list("u21", "value")],
    "holdout-unknown": [_UNAVAILABLE],
    "holdout-multi-insert": [_insert("u21", "language", "Python"), _insert("u21", "editor", "Vim")],
    "holdout-delete-duplicate": [_dedupe("u21")],
    "holdout-update-theme": [_update("u21", "preference.theme", "dark")],
    "holdout-count": [_count("u21")],
    "holdout-insert-event": [_insert("u21", "appointment", "Dentist 2026-12-30")],
    "holdout-add-source": [_ADD_SOURCE],
    "holdout-index": [_INDEX],
    "holdout-noop-format": [_UNCHANGED],
}

def main():
    oracle={c["task"]:ACTIONS[c["id"]] for c in CASES+HOLDOUT}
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
