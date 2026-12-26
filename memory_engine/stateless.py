"""Stateless SQL memory request processing and in-memory file packaging."""

from __future__ import annotations

import base64
import json
import uuid

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError

from .config import MAX_SQL_BYTES, MAX_TASK_CHARS
from .llm import LocalMemoryModel


def append_sql_without_rewriting(original_sql: bytes, sql_append: str, dialect: str | None = None) -> bytes:
    """Append validated new statements; return original bytes unchanged for a no-op."""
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
    if not statements or any(statement is None for statement in statements):
        raise ValueError("The model did not produce a complete SQL statement.")
    allowed_statements = (
        exp.Select,
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Create,
        exp.Alter,
        exp.Drop,
        exp.Merge,
    )
    if any(not isinstance(statement, allowed_statements) for statement in statements):
        raise ValueError("The model produced an unsupported or unrecognized SQL statement.")
    if any(isinstance(statement, exp.Update) and not statement.expressions for statement in statements):
        raise ValueError("The model produced an UPDATE without assignments.")

    addition = sql_append.encode("utf-8")
    separator = b"" if not original_sql or original_sql.endswith((b"\n", b"\r")) else b"\n"
    return original_sql + separator + addition


def process_request(
    original_sql: bytes,
    task: str,
    model: LocalMemoryModel,
    dialect: str | None = None,
) -> tuple[bytes, bytes, str]:
    """Process one request entirely in memory and return SQL bytes, JSON bytes and its ID."""
    if not isinstance(original_sql, bytes):
        raise TypeError("The SQL upload must be raw bytes.")
    if len(original_sql) > MAX_SQL_BYTES:
        raise ValueError(f"SQL upload exceeds the {MAX_SQL_BYTES}-byte request limit.")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("X-Memory-Task must contain a non-empty instruction.")
    if len(task) > MAX_TASK_CHARS:
        raise ValueError(f"Task exceeds the {MAX_TASK_CHARS}-character limit.")

    try:
        sql_text = original_sql.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("SQL input must be valid UTF-8.") from exc

    request_id = uuid.uuid4().hex
    model_result = model.generate(task.strip(), sql_text, dialect)
    output_sql = append_sql_without_rewriting(original_sql, model_result["sql_append"], dialect)
    output_json = json.dumps(
        {"request_id": request_id, "result": model_result["json_result"]},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return output_sql, output_json, request_id


def build_multipart_response(sql_bytes: bytes, json_bytes: bytes) -> tuple[str, bytes]:
    """Build two downloadable attachments without creating temporary files."""
    boundary = "memory-" + uuid.uuid4().hex
    body = b"".join(
        [
            f"--{boundary}\r\n".encode("ascii"),
            b"Content-Type: application/sql; charset=utf-8\r\n",
            b'Content-Disposition: attachment; filename="memory.sql"\r\n',
            b"Content-Transfer-Encoding: base64\r\n\r\n",
            base64.b64encode(sql_bytes),
            b"\r\n",
            f"--{boundary}\r\n".encode("ascii"),
            b"Content-Type: application/json; charset=utf-8\r\n",
            b'Content-Disposition: attachment; filename="memory.json"\r\n',
            b"Content-Transfer-Encoding: base64\r\n\r\n",
            base64.b64encode(json_bytes),
            b"\r\n",
            f"--{boundary}--\r\n".encode("ascii"),
        ]
    )
    return boundary, body
