"""Stateless SQL processing with request-scoped in-memory validation."""

from __future__ import annotations
import json
import math
import re
import sqlite3
import uuid
from collections.abc import Iterator
from typing import Any
import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError
from .config import MAX_NON_SQLITE_CONTEXT_BYTES, MAX_SQL_BYTES, MAX_TASK_CHARS
from .llm import LocalMemoryModel



_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_SQL_TYPES = {"TEXT", "INTEGER", "REAL", "BLOB", "NUMERIC"}
_ALLOWED_WHERE_OPS = {"=", "!=", "<>", "<", ">", "<=", ">=", "IS", "IS NOT"}

def _ident(value: Any) -> str:
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError("Invalid SQL identifier in structured action.")
    return '"' + value.replace('"', '""') + '"'

def _literal(value: Any) -> str:
    if value is None: return "NULL"
    if isinstance(value, bool): return "1" if value else "0"
    if isinstance(value, int): return str(value)
    if isinstance(value, float):
        if not math.isfinite(value): raise ValueError("Non-finite numeric values are forbidden.")
        return repr(value)
    if isinstance(value, str): return "'" + value.replace("'", "''") + "'"
    raise ValueError("Action values must be JSON scalar values.")

def _where_clause(where: Any) -> str:
    if not isinstance(where, list) or not where:
        raise ValueError("UPDATE and DELETE require explicit WHERE conditions.")
    parts = []
    for item in where:
        if not isinstance(item, dict) or set(item) != {"column", "operator", "value"}:
            raise ValueError("Invalid structured WHERE condition.")
        col, val = _ident(item["column"]), item["value"]
        if not isinstance(item["operator"], str): raise ValueError("Invalid WHERE operator.")
        op = item["operator"].upper()
        if op not in _ALLOWED_WHERE_OPS: raise ValueError("Unsupported WHERE operator.")
        if val is None and op in {"=", "IS"}: parts.append(col + " IS NULL")
        elif val is None and op in {"!=", "<>", "IS NOT"}: parts.append(col + " IS NOT NULL")
        else: parts.append(col + " " + op + " " + _literal(val))
    return " AND ".join(parts)

def build_sql_from_actions(actions: list[dict[str, Any]], dialect: str | None = "sqlite") -> str:
    """Compile model-selected actions. No task text is inspected here."""
    if not isinstance(actions, list) or len(actions) > 2: raise ValueError("Invalid or excessive structured action list.")
    statements = []
    for action in actions:
        if not isinstance(action, dict) or not isinstance(action.get("operation"), str): raise ValueError("Every action must declare an operation.")
        op = action["operation"].lower()
        if op in {"read","list","count","none"}: continue
        if op in {"insert","update","delete","delete_duplicates"}:
            table_name = action.get("table", "memories"); table = _ident(table_name)
            user_id, key = action.get("user_id"), action.get("key")
            if op == "insert":
                values = action.get("values") or {k:action[k] for k in ("user_id","key","value") if k in action}
                if not isinstance(values,dict) or not {"user_id","key","value"} <= set(values): raise ValueError("Memory INSERT requires user_id, key and value.")
                cols=list(values); vals=[_literal(values[k]) for k in cols]
                if table == '"memories"' and "updated_at" not in values: cols.append("updated_at"); vals.append("CURRENT_TIMESTAMP")
                statements.append("INSERT INTO "+table+" ("+", ".join(_ident(k) for k in cols)+") VALUES ("+", ".join(vals)+");")
            elif op == "update":
                values=action.get("values") or ({"value":action["value"]} if "value" in action else {})
                if not isinstance(values,dict) or not values: raise ValueError("UPDATE requires values.")
                where=action["where"] if "where" in action else [{"column":"user_id","operator":"=","value":user_id},{"column":"key","operator":"=","value":key}]
                where_cols={x.get("column") for x in where if isinstance(x,dict)}
                if table == '"memories"' and ("user_id" not in where_cols or not ({"key","id"} & where_cols)): raise ValueError("Memory UPDATE must be scoped by user_id and key or id.")
                sets=[_ident(k)+" = "+_literal(v) for k,v in values.items()]
                if table == '"memories"' and "updated_at" not in values: sets.append('"updated_at" = CURRENT_TIMESTAMP')
                statements.append("UPDATE "+table+" SET "+", ".join(sets)+" WHERE "+_where_clause(where)+";")
            elif op == "delete":
                where=action.get("where")
                if not where:
                    where=[{"column":"user_id","operator":"=","value":user_id}]
                    if key is not None: where.append({"column":"key","operator":"=","value":key})
                    elif action.get("id") is not None: where.append({"column":"id","operator":"=","value":action["id"]})
                where_cols={x.get("column") for x in where if isinstance(x,dict)}
                if table == '"memories"' and ("user_id" not in where_cols or not ({"key","id"} & where_cols)): raise ValueError("Memory DELETE must be scoped by user_id and key or id.")
                statements.append("DELETE FROM "+table+" WHERE "+_where_clause(where)+";")
            else:
                where=action.get("where") or [{"column":"user_id","operator":"=","value":user_id}]
                where_cols={x.get("column") for x in where if isinstance(x,dict)}
                if table == '"memories"' and "user_id" not in where_cols: raise ValueError("Duplicate cleanup must be scoped by user_id.")
                partition=action.get("partition_by") or ["user_id","key","value"]
                preserve=_ident(action.get("preserve_column","id"))
                if not isinstance(partition,list) or not partition: raise ValueError("Duplicate cleanup requires partition columns.")
                scope=_where_clause(where)
                groups=", ".join(_ident(col) for col in partition)
                statements.append("DELETE FROM "+table+" WHERE "+scope+" AND "+preserve+" NOT IN (SELECT MIN("+preserve+") FROM "+table+" WHERE "+scope+" GROUP BY "+groups+");")
        elif op == "add_column":
            table=_ident(action.get("table")); name=_ident(action.get("column")); typ=str(action.get("type","TEXT")).upper()
            if typ not in _ALLOWED_SQL_TYPES: raise ValueError("Unsupported SQL column type.")
            statements.append("ALTER TABLE "+table+" ADD COLUMN "+name+" "+typ+";")
        elif op == "create_table":
            table=_ident(action.get("table")); cols=action.get("columns")
            if not isinstance(cols,list) or not cols: raise ValueError("CREATE TABLE requires columns.")
            defs=[]
            for col in cols:
                if not isinstance(col,dict): raise ValueError("Invalid CREATE TABLE column.")
                name,typ=_ident(col.get("name")),str(col.get("type","TEXT")).upper()
                if typ not in _ALLOWED_SQL_TYPES: raise ValueError("Unsupported SQL column type.")
                definition=name+" "+typ
                if col.get("primary_key") is True: definition+=" PRIMARY KEY"
                if col.get("nullable") is False: definition+=" NOT NULL"
                defs.append(definition)
            statements.append("CREATE TABLE "+table+" ("+", ".join(defs)+");")
        elif op == "create_index":
            table=_ident(action.get("table")); cols=action.get("columns")
            if not isinstance(cols,list) or not cols: raise ValueError("CREATE INDEX requires columns.")
            name=action.get("name") or ("idx_"+action["table"]+"_"+"_".join(cols))
            statements.append("CREATE INDEX "+_ident(name)+" ON "+table+" ("+", ".join(_ident(c) for c in cols)+");")
        elif op == "drop_table": statements.append("DROP TABLE "+_ident(action.get("table"))+";")
        else: raise ValueError("Unsupported structured action operation: "+op)
    sql="\n".join(statements)
    if sql: append_sql_without_rewriting(b"",sql,dialect)
    return sql

def _authorize(action: int, arg1: str | None, arg2: str | None, database: str | None, source: str | None) -> int:
    if action in {sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA,
                  sqlite3.SQLITE_CREATE_VTABLE, sqlite3.SQLITE_DROP_VTABLE}:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() in {
        "load_extension", "readfile", "writefile"
    }:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _memory_db() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.execute("PRAGMA temp_store=MEMORY")
    db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    db.enable_load_extension(False)
    db.set_authorizer(_authorize)
    return db


def _context_cell(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"blob_prefix_hex": value[:48].hex(), "truncated": len(value) > 48}
    if isinstance(value, str) and len(value) > 192:
        return value[:192] + "…"
    return value


def _model_context(db: sqlite3.Connection, task: str = "") -> str:
    """Expose schema and task-ranked candidate rows; the model still selects actions."""
    db.set_authorizer(None)
    tables=[]
    for name,create_sql in db.execute("SELECT name,sql FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name LIMIT 8").fetchall():
        qname='"'+name.replace('"','""')+'"'
        columns=[row[1] for row in db.execute(f"PRAGMA table_info({qname})").fetchall()]
        if not columns: continue
        row_count=int(db.execute(f"SELECT COUNT(*) FROM {qname}").fetchone()[0])
        tables.append({"name":name,"schema":(create_sql or "")[:1500],"columns":columns,"row_count":row_count})
    candidate_rows=[]
    if "memories" in {t["name"] for t in tables}:
        words=set(re.findall(r"[a-z0-9]+",task.lower()))
        synonyms={"appearance":{"theme","visual","look"},"visual":{"theme","appearance"},
                  "setting":{"preference","theme"},"settings":{"preference","theme"},
                  "prefer":{"preference"},"preferred":{"preference"},"preference":{"setting"}}
        for word in tuple(words): words.update(synonyms.get(word,set()))
        user_ids=set(re.findall(r"\buser(?:_id)?\s+([a-z0-9_-]+)\b",task.lower()))
        if user_ids:
            placeholders=",".join("?" for _ in user_ids)
            rows=db.execute(
                "SELECT user_id,key,value,updated_at FROM memories "
                f"WHERE lower(user_id) IN ({placeholders}) ORDER BY updated_at DESC,id DESC LIMIT 512",
                tuple(uid.lower() for uid in sorted(user_ids)),
            ).fetchall()
        else:
            rows=db.execute(
                "SELECT user_id,key,value,updated_at FROM memories ORDER BY updated_at DESC,id DESC LIMIT 512"
            ).fetchall()
        ranked=[]
        for uid,key,value,updated_at in rows:
            if user_ids and str(uid).lower() not in user_ids: continue
            key_words=set(re.findall(r"[a-z0-9]+",str(key).lower()))
            value_words=set(re.findall(r"[a-z0-9]+",str(value).lower()))
            overlap=len(words & (key_words | value_words))
            uid_match=bool(user_ids and str(uid).lower() in user_ids)
            ranked.append((0 if uid_match else 1,-overlap,str(updated_at),str(uid),str(key),str(value)))
        ranked.sort()
        candidate_rows=[{"user_id":r[3],"key":r[4],"value":r[5],"updated_at":r[2]} for r in ranked[:8]]
    db.set_authorizer(_authorize)
    return json.dumps({"dialect":"sqlite","tables":tables,"candidate_rows":candidate_rows},ensure_ascii=False,separators=(",",":"))

def _json_result(db: sqlite3.Connection, actions: list[dict[str, Any]]) -> dict[str, Any]:
    result={"status":"unchanged","count":None,"value":None,"summary":None,"items":[]}
    if not actions: return result
    mutation_values = []
    for action in actions:
        op=action["operation"]; uid=action.get("user_id"); key=action.get("key")
        if op=="none":
            result["status"]=action["status"]
            if action["status"]=="unavailable": result["summary"]="The requested information is unavailable."
        elif op in {"insert","update"}:
            result["status"]="inserted" if op=="insert" else "updated"
            row=db.execute("SELECT value FROM memories WHERE user_id=? AND key=? ORDER BY updated_at DESC,id DESC LIMIT 1",(uid,key)).fetchone()
            value = row[0] if row else action.get("value")
            result["value"] = value
            result["count"] = 1
            result["summary"] = str(key or "memory") + (": " + str(value) if value is not None else "")
            if value is not None: mutation_values.append(str(value))
        elif op=="delete":
            result["status"]="deletion"; result["count"]=1; result["summary"]="deleted row"
        elif op=="delete_duplicates":
            result["status"]="deletion"; result["summary"]="deleted duplicate rows"
        elif op=="read":
            exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories'").fetchone()
            row = db.execute("SELECT value FROM memories WHERE user_id=? AND key=? ORDER BY updated_at DESC,id DESC LIMIT 1",(uid,key)).fetchone() if exists else None
            result["status"]="ok" if row else "unavailable"; result["value"]=row[0] if row else None
            if not row: result["summary"]="The requested information is unavailable."
        elif op=="list":
            field=action["field"]
            if field not in {"key","value"}: raise ValueError("List field must be key or value.")
            exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories'").fetchone()
            rows=db.execute(f'SELECT DISTINCT "{field}" FROM memories WHERE user_id=? ORDER BY "{field}" LIMIT 32',(uid,)).fetchall() if exists else []
            items=[str(row[0]) for row in rows if row[0] is not None]
            result.update(status="summary",count=len(items),items=items,summary=", ".join(items))
        elif op=="count":
            exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories'").fetchone()
            count=int(db.execute("SELECT COUNT(*) FROM memories WHERE user_id=?",(uid,)).fetchone()[0]) if exists else 0
            result.update(status="count",count=count,value=count)
        elif op=="add_column":
            result["status"]="schema_changed"; result["summary"]="added column "+str(action.get("column",""))
        elif op=="create_table":
            result["status"]="schema_changed"; result["summary"]="created table "+str(action.get("table",""))
        elif op=="create_index":
            result["status"]="schema_changed"; result["summary"]="created index on "+", ".join(action.get("columns",[]))
        elif op=="drop_table":
            result["status"]="schema_changed"; result["summary"]="dropped table "+str(action.get("table",""))
    if len(mutation_values) > 1:
        result["items"] = mutation_values[:32]
        result["summary"] = ", ".join(mutation_values[:32])
        result["count"] = len(mutation_values)
    return result

def append_sql_without_rewriting(original_sql: bytes, sql_append: str, dialect: str | None = None) -> bytes:
    if not isinstance(original_sql, bytes):
        raise TypeError("original_sql must be bytes")
    if not isinstance(sql_append, str):
        raise TypeError("sql_append must be a string")
    if not sql_append.strip():
        return original_sql
    try:
        statements = sqlglot.parse(sql_append, read=dialect, error_level=ErrorLevel.RAISE)
    except ParseError as exc:
        raise ValueError("The model produced SQL that does not parse in the requested dialect.") from exc
    allowed = (exp.Select,exp.Insert,exp.Update,exp.Delete,exp.Create,exp.Alter,exp.Drop,exp.Merge)
    if not statements or any(s is None or not isinstance(s,allowed) for s in statements):
        raise ValueError("The model produced an unsupported or unrecognized SQL statement.")
    if any(isinstance(n,exp.Placeholder) for s in statements for n in s.walk()):
        raise ValueError("Generated SQL must use literal values, not unbound placeholders.")
    if any(isinstance(s,exp.Update) and not s.expressions for s in statements):
        raise ValueError("The model produced an UPDATE without assignments.")
    addition=sql_append.encode("utf-8")
    separator=b"" if not original_sql or original_sql.endswith((b"\n",b"\r")) else b"\n"
    return original_sql+separator+addition


def validate_sql_in_memory(sql_bytes: bytes) -> None:
    db=_memory_db()
    try:
        db.executescript(sql_bytes.decode("utf-8"))
    except sqlite3.Error as exc:
        raise ValueError("SQL is not safely executable in isolated in-memory SQLite.") from exc
    finally:
        db.close()


def process_request(original_sql: bytes, task: str, model: LocalMemoryModel, dialect: str | None = None) -> tuple[bytes,bytes,str]:
    import time
    if not isinstance(original_sql,bytes): raise TypeError("The SQL upload must be raw bytes.")
    if len(original_sql)>MAX_SQL_BYTES: raise ValueError(f"SQL upload exceeds the {MAX_SQL_BYTES}-byte request limit.")
    if not isinstance(task,str) or not task.strip(): raise ValueError("X-Memory-Task must contain a non-empty instruction.")
    if len(task)>MAX_TASK_CHARS: raise ValueError(f"Task exceeds the {MAX_TASK_CHARS}-character limit.")
    try: sql_text=original_sql.decode("utf-8")
    except UnicodeDecodeError as exc: raise ValueError("SQL input must be valid UTF-8.") from exc
    request_id=uuid.uuid4().hex
    context_start=time.perf_counter()
    if dialect is None or dialect.lower() in {"sqlite","sqlite3"}:
        db=_memory_db()
        try:
            db.executescript(sql_text); del sql_text
            context=_model_context(db,task.strip())
            context_build_ms=(time.perf_counter()-context_start)*1000
            result=model.generate(task.strip(),context,"sqlite",context_build_ms)
            actions=result["actions"]; addition=build_sql_from_actions(actions,"sqlite")
            output_sql=append_sql_without_rewriting(original_sql,addition,"sqlite")
            if addition: db.executescript(addition)
            json_result=_json_result(db,actions)
        except sqlite3.Error as exc: raise ValueError("SQL could not be safely processed in isolated in-memory SQLite.") from exc
        finally: db.close()
    else:
        if len(original_sql)>MAX_NON_SQLITE_CONTEXT_BYTES: raise ValueError("Large-file context extraction currently requires SQLite dialect.")
        context=json.dumps({"dialect":dialect,"sql_text":sql_text[:2400]},ensure_ascii=False,separators=(",",":"))
        context_build_ms=(time.perf_counter()-context_start)*1000
        result=model.generate(task.strip(),context,dialect,context_build_ms)
        actions=result["actions"]; addition=build_sql_from_actions(actions,dialect)
        output_sql=append_sql_without_rewriting(original_sql,addition,dialect)
        json_result={"status":"unchanged","count":None,"value":None,"summary":None,"items":[]}
        if actions and actions[0]["operation"]=="none": json_result["status"]=actions[0]["status"]
    output_json=json.dumps({"request_id":request_id,"result":json_result},ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")
    return output_sql,output_json,request_id

def build_multipart_stream(sql_bytes: bytes,json_bytes: bytes,chunk_bytes: int=1_048_576) -> tuple[str,Iterator[bytes]]:
    boundary="memory-"+uuid.uuid4().hex
    marker=boundary.encode("ascii")
    while marker in sql_bytes or marker in json_bytes:
        boundary="memory-"+uuid.uuid4().hex
        marker=boundary.encode("ascii")
    def chunks() -> Iterator[bytes]:
        yield (f"--{boundary}\r\nContent-Type: application/sql; charset=utf-8\r\n"
               'Content-Disposition: attachment; filename="memory.sql"\r\n'
               "Content-Transfer-Encoding: binary\r\n\r\n").encode("ascii")
        for offset in range(0,len(sql_bytes),chunk_bytes):
            yield sql_bytes[offset:offset+chunk_bytes]
        yield (f"\r\n--{boundary}\r\nContent-Type: application/json; charset=utf-8\r\n"
               'Content-Disposition: attachment; filename="memory.json"\r\n'
               "Content-Transfer-Encoding: binary\r\n\r\n").encode("ascii")
        yield json_bytes
        yield f"\r\n--{boundary}--\r\n".encode("ascii")
    return boundary,chunks()


def build_multipart_response(sql_bytes: bytes,json_bytes: bytes) -> tuple[str,bytes]:
    boundary,chunks=build_multipart_stream(sql_bytes,json_bytes)
    return boundary,b"".join(chunks)
