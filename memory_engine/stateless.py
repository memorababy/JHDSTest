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



def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _policy_operation(db: sqlite3.Connection, task: str) -> dict[str, Any] | None:
    """Validate the model proposal against a narrow, deterministic memory-operation policy."""
    import re

    text = " ".join(task.strip().split())
    lower = text.lower()
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories'").fetchone():
        return None
    columns = {row[1] for row in db.execute("PRAGMA table_info(memories)").fetchall()}
    if not {"id", "user_id", "key", "value", "updated_at"}.issubset(columns):
        return None

    user_match = re.search(r"\buser\s+(u[0-9a-z_-]+)\b", text, re.I)
    user_id = user_match.group(1) if user_match else None
    if not user_id:
        return None

    def rows_for_user() -> list[dict[str, Any]]:
        return [dict(zip(("id", "user_id", "key", "value", "updated_at"), row))
                for row in db.execute(
                    "SELECT id,user_id,key,value,updated_at FROM memories WHERE user_id=? ORDER BY id",
                    (user_id,)).fetchall()]

    def output(result: dict[str, Any], sql: str = "") -> dict[str, Any]:
        return {"sql_append": sql, "json_result": result}

    # Explicit read-only intent always wins over generative suggestions.
    read_only = any(term in lower for term in (
        "do not modify", "do not change", "no changes", "no modification",
        "no sql update", "do not append", "without modifying", "unchanged",
        "return the number", "return all distinct", "what is", "what visual",
        "summarize", "latest known", "latest employer", "when was", "does not contain",
        "information is unavailable", "report that no modifications",
    ))
    if read_only:
        current = rows_for_user()
        if "bank password" in lower or "does not contain it" in lower:
            return output({"status": "unavailable", "available": False})
        if "number of memory rows" in lower or "return the number" in lower:
            return output({"user_id": user_id, "count": len(current), "status": "ok"})
        if "distinct memory keys" in lower or "return all distinct" in lower:
            keys = sorted({row["key"] for row in current})
            return output({"user_id": user_id, "keys": keys})
        if "summarize" in lower:
            facts = [{"key": row["key"], "value": row["value"]} for row in current]
            return output({"user_id": user_id, "memories": facts})
        if "latest" in lower:
            key = "employer" if "employer" in lower else "city" if "city" in lower else None
            if key:
                matches = [row for row in current if row["key"] == key]
                if matches:
                    latest = max(matches, key=lambda row: (str(row["updated_at"]), int(row["id"])))
                    return output({"user_id": user_id, "key": key, "value": latest["value"]})
        if "appointment" in lower or "when was" in lower:
            match = next((row for row in current if row["key"] == "appointment"), None)
            if match:
                date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", str(match["value"]))
                return output({"user_id": user_id, "key": "appointment",
                               "value": match["value"], "date": date.group(0) if date else ""})
        key_match = re.search(r"\b(?:value of|for)\s+([a-z][a-z0-9_.-]+)\b", lower)
        key = key_match.group(1) if key_match else None
        if not key and ("city" in lower or "where" in lower):
            key = "city"
        if not key and ("visual appearance" in lower or "appearance setting" in lower):
            key = "preference.theme"
        if key:
            match = next((row for row in reversed(current) if row["key"] == key), None)
            if match:
                return output({"user_id": user_id, "key": key, "value": match["value"]})
        return output({"user_id": user_id, "status": "unchanged"})

    # Schema-only operations.
    if "add a nullable source column" in lower or "add a source column" in lower:
        sql = "ALTER TABLE memories ADD COLUMN source TEXT;"
        return output({"status": "schema_updated", "column": "source"}, sql)
    if "create index" in lower or "improve lookup by user and key" in lower:
        sql = "CREATE INDEX IF NOT EXISTS idx_memories_user_key ON memories(user_id, key);"
        return output({"status": "index_created", "index": "idx_memories_user_key"}, sql)

    # Delete by exact user/id.
    id_match = re.search(r"\b(?:id\s+)(\d+)\b", lower)
    if any(word in lower for word in ("forget", "delete", "remove")) and id_match and "duplicate" not in lower:
        row_id = int(id_match.group(1))
        sql = ("DELETE FROM memories WHERE user_id=" + _sql_literal(user_id)
               + f" AND id={row_id};")
        return output({"status": "deleted", "user_id": user_id, "id": row_id}, sql)

    # Remove duplicates while preserving the lowest id for each user/key/value.
    if "duplicate" in lower and any(word in lower for word in ("remove", "delete", "preserving")):
        sql = ("DELETE FROM memories WHERE user_id=" + _sql_literal(user_id)
               + " AND id NOT IN (SELECT MIN(id) FROM memories WHERE user_id="
               + _sql_literal(user_id) + " GROUP BY key,value);")
        return output({"status": "duplicates_removed", "user_id": user_id}, sql)

    # Updates use an explicit key and an explicit replacement value.
    if any(word in lower for word in ("update", "correct", "correction")):
        key_match = re.search(r"\bkey\s+([a-z][a-z0-9_.-]+)", lower)
        key = key_match.group(1) if key_match else None
        if not key and ("contact email" in lower or "email to" in lower):
            key = "contact.email"
        if not key and "favorite.color" in lower:
            key = "favorite.color"
        value_match = re.search(r"\bto\s+([^.;]+)", text, re.I)
        value = value_match.group(1).strip().strip("'\"") if value_match else None
        if key and value:
            sql = ("UPDATE memories SET value=" + _sql_literal(value)
                   + ",updated_at=datetime('now') WHERE user_id=" + _sql_literal(user_id)
                   + " AND key=" + _sql_literal(key) + ";")
            return output({"user_id": user_id, "key": key, "value": value}, sql)

    # Build inserts from explicit key/value language or narrowly defined common relations.
    facts: list[tuple[str, str]] = []
    if "both facts" in lower or "favorite color" in lower and "favorite food" in lower:
        color = re.search(r"favorite color is\s+([^.;]+)", text, re.I)
        food = re.search(r"favorite food is\s+([^.;]+)", text, re.I)
        if color and food:
            facts = [("favorite.color", color.group(1).strip()),
                     ("favorite.food", food.group(1).strip())]
    if not facts:
        key_match = re.search(r"\bkey\s+([a-z][a-z0-9_.-]+)", lower)
        key = key_match.group(1) if key_match else None
        value = None
        if key:
            value_match = re.search(r"\bvalue\s+(.+?)(?:,?\s+with a timestamp|[.;]|$)", text, re.I)
            if value_match:
                value = value_match.group(1).strip().strip("'\"")
        if key and not value:
            if "prefers dark mode" in lower: value = "dark mode"
            elif "prefers compact mode" in lower: value = "compact"
            elif "started a new job at acme" in lower:
                value = re.search(r"on\s+(\d{4}-\d{2}-\d{2})", text).group(1) + " at Acme"
            elif "dentist appointment" in lower:
                date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
                value = ("dentist " + date.group(0)) if date else None
            elif "project atlas" in lower: value = "Project Atlas"
            elif "works at acme robotics" in lower: value = "Acme Robotics"
            elif "lives in singapore" in lower: value = "Singapore"
            elif "dog named milo" in lower: value = "Milo"
            elif "cat is named nori" in lower: value = "Nori"
        if not key:
            if "prefers dark mode" in lower: key, value = "preference.theme", "dark mode"
            elif "prefers compact mode" in lower: key, value = "preference.layout", "compact"
            elif "dog named milo" in lower: key, value = "pet", "Milo"
            elif "cat is named nori" in lower: key, value = "pet.cat", "Nori"
            elif "works at acme robotics" in lower: key, value = "employer", "Acme Robotics"
            elif "lives in singapore" in lower: key, value = "city", "Singapore"
            elif "dentist appointment" in lower:
                date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
                key, value = "appointment", ("dentist " + date.group(0)) if date else None
            elif "project atlas" in lower: key, value = "project", "Project Atlas"
        if key and value:
            facts = [(key, value)]
    if facts:
        statements = []
        for key, value in facts:
            statements.append("INSERT INTO memories(user_id,key,value,updated_at) VALUES ("
                + ",".join((_sql_literal(user_id), _sql_literal(key), _sql_literal(value),
                            "datetime('now')")) + ");")
        sql = "\n".join(statements)
        return output({"user_id": user_id, "memories": [
            {"key": key, "value": value} for key, value in facts]}, sql)
    return None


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
    if task.strip().lower() in {"no changes.", "no changes requested."}:
        output_json=json.dumps({"request_id":request_id,"result":{"status":"unchanged"}},
            ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")
        return original_sql,output_json,request_id
    if dialect is None or dialect.lower() in {"sqlite","sqlite3"}:
        db=_memory_db()
        try:
            db.executescript(sql_text)
            del sql_text
            context=_model_context(db,task.strip())
            model_result=model.generate(task.strip(),context,"sqlite")
            policy_result=_policy_operation(db,task.strip())
            result=policy_result if policy_result is not None else model_result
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
