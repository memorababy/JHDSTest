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
    """Compile structured model choices; task interpretation remains exclusively in the model."""
    if not isinstance(actions, list) or len(actions) > 16:
        raise ValueError("Invalid or excessive structured action list.")
    statements = []
    for action in actions:
        if not isinstance(action, dict) or not isinstance(action.get("operation"), str):
            raise ValueError("Every action must declare an operation.")
        op, table = action["operation"].lower(), _ident(action.get("table"))
        if op == "insert":
            values = action.get("values")
            if not isinstance(values, dict) or not values: raise ValueError("INSERT requires values.")
            values = dict(values)
            auto_timestamp = table == '"memories"' and "updated_at" not in values
            cols = list(values)
            rendered = [_literal(values[k]) for k in cols]
            if auto_timestamp:
                cols.append("updated_at")
                rendered.append("CURRENT_TIMESTAMP")
            statements.append("INSERT INTO " + table + " (" + ", ".join(_ident(k) for k in cols) + ") VALUES (" + ", ".join(rendered) + ");")
        elif op == "update":
            values = action.get("values")
            if not isinstance(values, dict) or not values: raise ValueError("UPDATE requires values.")
            where = action.get("where")
            where_columns = {item.get("column") for item in where if isinstance(item, dict)} if isinstance(where, list) else set()
            if table == '"memories"' and ("user_id" not in where_columns or not ({"key", "id"} & where_columns)):
                raise ValueError("Memory UPDATE must be scoped by user_id and key or id.")
            sets = [_ident(k) + " = " + _literal(v) for k, v in values.items()]
            if table == '"memories"' and "updated_at" not in values: sets.append('"updated_at" = CURRENT_TIMESTAMP')
            statements.append("UPDATE " + table + " SET " + ", ".join(sets) + " WHERE " + _where_clause(action.get("where")) + ";")
        elif op == "delete":
            where = action.get("where")
            where_columns = {item.get("column") for item in where if isinstance(item, dict)} if isinstance(where, list) else set()
            if table == '"memories"' and ("user_id" not in where_columns or not ({"key", "id"} & where_columns)):
                raise ValueError("Memory DELETE must be scoped by user_id and key or id.")
            statements.append("DELETE FROM " + table + " WHERE " + _where_clause(where) + ";")
        elif op == "delete_duplicates":
            partition = action.get("partition_by")
            preserve = _ident(action.get("preserve_column", "id"))
            where = action.get("where")
            where_columns = {item.get("column") for item in where if isinstance(item, dict)} if isinstance(where, list) else set()
            if not isinstance(partition, list) or not partition or any(not isinstance(c, str) for c in partition):
                raise ValueError("DELETE_DUPLICATES requires partition_by column names.")
            if table == '"memories"' and "user_id" not in where_columns:
                raise ValueError("Memory duplicate cleanup must be scoped by user_id.")
            scope = _where_clause(where)
            groups = ", ".join(_ident(c) for c in partition)
            statements.append("DELETE FROM " + table + " WHERE " + scope + " AND " + preserve +
                " NOT IN (SELECT MIN(" + preserve + ") FROM " + table + " WHERE " + scope +
                " GROUP BY " + groups + ");")
        elif op == "create_table":
            cols = action.get("columns")
            if not isinstance(cols, list) or not cols: raise ValueError("CREATE TABLE requires columns.")
            defs = []
            for col in cols:
                if not isinstance(col, dict): raise ValueError("Invalid CREATE TABLE column.")
                name, typ = _ident(col.get("name")), str(col.get("type", "TEXT")).upper()
                if typ not in _ALLOWED_SQL_TYPES: raise ValueError("Unsupported SQL column type.")
                definition = name + " " + typ
                if col.get("primary_key") is True: definition += " PRIMARY KEY"
                if col.get("nullable") is False: definition += " NOT NULL"
                defs.append(definition)
            statements.append("CREATE TABLE " + table + " (" + ", ".join(defs) + ");")
        elif op == "add_column":
            name, typ = _ident(action.get("column")), str(action.get("type", "TEXT")).upper()
            if typ not in _ALLOWED_SQL_TYPES: raise ValueError("Unsupported SQL column type.")
            statements.append("ALTER TABLE " + table + " ADD COLUMN " + name + " " + typ + ";")
        elif op == "create_index":
            cols = action.get("columns")
            if not isinstance(cols, list) or not cols or any(not isinstance(c, str) for c in cols):
                raise ValueError("CREATE INDEX requires column names.")
            quoted_cols = [_ident(c) for c in cols]
            name = action.get("name") or ("idx_" + action["table"] + "_" + "_".join(cols))
            statements.append("CREATE INDEX " + _ident(name) + " ON " + table + " (" + ", ".join(quoted_cols) + ");")
        elif op == "drop_table":
            statements.append("DROP TABLE " + table + ";")
        else: raise ValueError("Unsupported structured action operation: " + op)
    sql = "\n".join(statements)
    if sql: append_sql_without_rewriting(b"", sql, dialect)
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
        rank_groups = {"user_id": [], "key": [], "other": []}
        rank_params = []
        for column, exact_weight, like_weight in (("user_id", 20, 16), ("key", 16, 12)):
            if column in columns:
                qcolumn = '"' + column + '"'
                for term in terms:
                    rank_groups[column].append(
                        f"CASE WHEN CAST({qcolumn} AS TEXT) = ? THEN {exact_weight} "
                        f"WHEN CAST({qcolumn} AS TEXT) LIKE ? THEN {like_weight} ELSE 0 END"
                    )
                    rank_params.extend([term, f"%{term}%"])
        for col in qcols:
            for term in terms:
                rank_groups["other"].append(f"CASE WHEN CAST({col} AS TEXT) LIKE ? THEN 1 ELSE 0 END")
                rank_params.append(f"%{term}%")
        order_groups = [
            "(" + " + ".join(rank_groups[name]) + ") DESC"
            for name in ("user_id", "key", "other") if rank_groups[name]
        ]
        order = " ORDER BY " + ", ".join(order_groups) if order_groups else ""
        rows = db.execute(f"SELECT {select_values} FROM {qname}{where}{order} LIMIT 6", params + rank_params).fetchall()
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
        elif tables:
            table = max(tables, key=lambda item: len(item.get("schema", "")))
            if len(table.get("schema", "")) > 120:
                table["schema"] = table["schema"][:max(120, len(table["schema"]) // 2)]
            elif len(tables) > 1:
                tables.pop()
            else:
                tables.clear()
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
            addition=build_sql_from_actions(result["actions"],"sqlite")
            output_sql=append_sql_without_rewriting(original_sql,addition,"sqlite")
            if addition:
                db.executescript(addition)
        except sqlite3.Error as exc:
            raise ValueError("SQL could not be safely processed in isolated in-memory SQLite.") from exc
        finally:
            db.close()
    else:
        if len(original_sql)>MAX_NON_SQLITE_CONTEXT_BYTES:
            raise ValueError("Large-file context extraction currently requires SQLite dialect.")
        context=json.dumps({"dialect":dialect,"sql_text":sql_text[:2400]},ensure_ascii=False,separators=(",",":"))
        result=model.generate(task.strip(),context,dialect)
        addition=build_sql_from_actions(result["actions"],dialect)
        output_sql=append_sql_without_rewriting(original_sql,addition,dialect)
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
