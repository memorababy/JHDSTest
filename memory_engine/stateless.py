"""Stateless SQL processing with request-scoped in-memory validation."""

from __future__ import annotations
import json
import sqlite3
import uuid
from collections.abc import Iterator
from typing import Any
import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError
from .config import MAX_NON_SQLITE_CONTEXT_BYTES, MAX_SQL_BYTES, MAX_TASK_CHARS
from .llm import LocalMemoryModel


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


def _model_context(db: sqlite3.Connection, task: str) -> str:
    db.set_authorizer(None)
    stop = {"the","that","this","with","from","what","when","where","which","return",
            "only","user","for","and","are","was","were","does","not","modify","change",
            "please","append","store","remember","no","changes","requested","do","file","status","unchanged"}
    terms = []
    for word in task.split():
        term = word.strip(".,;:!?()[]{}'\"").lower()
        if len(term) > 1 and term not in stop and term not in terms:
            terms.append(term)
        if len(terms) == 10:
            break
    tables = []
    for name, create_sql in db.execute(
        "SELECT name,sql FROM sqlite_master WHERE type IN ('table','view') "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name LIMIT 8"
    ).fetchall():
        qname = '"' + name.replace('"', '""') + '"'
        columns = [row[1] for row in db.execute(f"PRAGMA table_info({qname})").fetchall()]
        if not columns:
            continue
        qcols = ['"' + col.replace('"','""') + '"' for col in columns]
        # Truncate large text/BLOB values inside SQLite before they cross into Python memory.
        select_values = ", ".join(
            f"CASE WHEN typeof({col})='blob' THEN 'BLOB:' || hex(substr({col},1,48)) "
            f"ELSE substr(CAST({col} AS TEXT),1,192) END"
            for col in qcols
        )
        if terms:
            where = " WHERE " + " OR ".join(
                f"CAST({col} AS TEXT) LIKE ?" for col in qcols for _ in terms
            )
            params = [f"%{term}%" for _col in qcols for term in terms]
        else:
            where, params = "", []
        count = db.execute(f"SELECT COUNT(*) FROM {qname}{where}", params).fetchone()[0]
        rows = db.execute(f"SELECT {select_values} FROM {qname}{where} LIMIT 10", params).fetchall()
        sample_only = False
        if not rows and count == 0 and not terms:
            rows = db.execute(f"SELECT {select_values} FROM {qname} LIMIT 2").fetchall()
            sample_only = bool(rows)
        tables.append({
            "name": name, "schema": (create_sql or "")[:1500], "columns": columns,
            "matching_row_count": count, "sample_only": sample_only,
            "rows": [{col: _context_cell(val) for col,val in zip(columns,row)} for row in rows],
        })
    db.set_authorizer(_authorize)
    payload = {"dialect":"sqlite","tables":tables,
               "note":"Bounded relevant-row sample; original SQL bytes are preserved separately."}
    encoded = json.dumps(payload,ensure_ascii=False,separators=(",",":"),default=str)
    while len(encoded) > 7000:
        removable = next((table for table in reversed(tables) if table["rows"]), None)
        if removable is not None:
            removable["rows"].pop()
        elif len(tables) > 1:
            tables.pop()
        elif tables:
            tables[0]["schema"] = tables[0]["schema"][:400]
            tables[0]["indexes"] = []
        else:
            break
        encoded = json.dumps(payload,ensure_ascii=False,separators=(",",":"),default=str)
    return encoded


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


def process_request(original_sql: bytes, task: str, model: LocalMemoryModel,
                    dialect: str | None = None) -> tuple[bytes,bytes,str]:
    if not isinstance(original_sql,bytes):
        raise TypeError("The SQL upload must be raw bytes.")
    if len(original_sql)>MAX_SQL_BYTES:
        raise ValueError(f"SQL upload exceeds the {MAX_SQL_BYTES}-byte request limit.")
    if not isinstance(task,str) or not task.strip():
        raise ValueError("X-Memory-Task must contain a non-empty instruction.")
    if len(task)>MAX_TASK_CHARS:
        raise ValueError(f"Task exceeds the {MAX_TASK_CHARS}-character limit.")
    try:
        sql_text=original_sql.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("SQL input must be valid UTF-8.") from exc
    request_id=uuid.uuid4().hex
    if dialect is None or dialect.lower() in {"sqlite","sqlite3"}:
        db=_memory_db()
        try:
            db.executescript(sql_text)
            del sql_text
            context=_model_context(db,task.strip())
            result=model.generate(task.strip(),context,"sqlite")
            output_sql=append_sql_without_rewriting(original_sql,result["sql_append"],"sqlite")
            if result["sql_append"].strip():
                db.executescript(result["sql_append"])
        except sqlite3.Error as exc:
            raise ValueError("SQL could not be safely processed in isolated in-memory SQLite.") from exc
        finally:
            db.close()
    else:
        if len(original_sql)>MAX_NON_SQLITE_CONTEXT_BYTES:
            raise ValueError("Large-file context extraction currently requires SQLite dialect.")
        result=model.generate(task.strip(),sql_text,dialect)
        output_sql=append_sql_without_rewriting(original_sql,result["sql_append"],dialect)
    output_json=json.dumps({"request_id":request_id,"result":result["json_result"]},
        ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")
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
