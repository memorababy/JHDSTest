"""Tests for byte-preserving SQL transport and in-memory attachments."""

from __future__ import annotations

import json
import sqlite3
from email import policy
from email.parser import BytesParser

import pytest
import sqlglot

from memory_engine.llm import MODEL_RESPONSE_SCHEMA
from memory_engine.stateless import _model_context, append_sql_without_rewriting, build_multipart_response, build_sql_from_actions, process_request, validate_sql_in_memory


NOOP_SQL = [
    b"",
    b"SELECT 1;",
    b"-- keep this comment exactly\r\nSELECT 1;\r\n",
    b"CREATE TABLE memories(id INTEGER PRIMARY KEY);",
    "SELECT 'café';".encode("utf-8"),
    b"SELECT 1;\n\n-- trailing comment",
    b"\xef\xbb\xbfSELECT 1;",
    b"/* keep spacing */  SELECT 1 ;  ",
    b"INSERT INTO t VALUES ('a; b');",
    b"CREATE TABLE x (a TEXT, b INTEGER);\r\n",
]


@pytest.mark.parametrize("original", NOOP_SQL)
def test_noop_returns_exact_original_bytes(original: bytes) -> None:
    result = append_sql_without_rewriting(original, "")
    assert result == original
    assert result is original


APPEND_CASES = [
    (b"SELECT 1;", "INSERT INTO memories(id) VALUES (1);", b"SELECT 1;\n"),
    (b"SELECT 1;\n", "INSERT INTO memories(id) VALUES (1);", b"SELECT 1;\n"),
    (b"", "CREATE TABLE memories(id INTEGER);", b""),
    (b"-- header\r\n", "INSERT INTO memories(id) VALUES (1);", b"-- header\r\n"),
    ("-- café".encode(), "INSERT INTO memories(id) VALUES (1);", "-- café\n".encode()),
    (b"SELECT 1;\r", "INSERT INTO memories(id) VALUES (1);", b"SELECT 1;\r"),
    (b"SELECT 1;\n\n", "INSERT INTO memories(id) VALUES (1);", b"SELECT 1;\n\n"),
    (b"/*x*/", "UPDATE memories SET value='v' WHERE id=1;", b"/*x*/\n"),
    (b"SELECT 'a; b';", "DELETE FROM memories WHERE id=1;", b"SELECT 'a; b';\n"),
    (b"SELECT 1;", "CREATE INDEX idx_memories_id ON memories(id);", b"SELECT 1;\n"),
]


@pytest.mark.parametrize(("original", "addition", "prefix"), APPEND_CASES)
def test_append_preserves_original_prefix(
    original: bytes, addition: str, prefix: bytes
) -> None:
    result = append_sql_without_rewriting(original, addition)
    assert result.startswith(prefix)
    assert result[len(prefix):] == addition.encode("utf-8")


@pytest.mark.parametrize(
    "invalid_sql",
    [
        "THIS IS NOT SQL ???",
        "INSERT INTO",
        "UPDATE memories SET",
        "CREATE TABLE (",
        "DELETE FROM WHERE id = 1",
    ],
)
def test_invalid_generated_sql_is_rejected(invalid_sql: str) -> None:
    with pytest.raises(ValueError):
        append_sql_without_rewriting(b"SELECT 1;", invalid_sql)


def _decode_parts(boundary: str, body: bytes) -> dict[str, bytes]:
    message = BytesParser(policy=policy.default).parsebytes(
        b"MIME-Version: 1.0\r\n"
        + f'Content-Type: multipart/mixed; boundary="{boundary}"\r\n\r\n'.encode()
        + body
    )
    return {
        part.get_filename(): part.get_payload(decode=True) or b""
        for part in message.iter_attachments()
    }


def test_multipart_contains_sql_and_json_attachments() -> None:
    sql = b"-- exact\r\nSELECT 'hello';"
    payload = b'{"status":"ok","count":1}'
    boundary, body = build_multipart_response(sql, payload)
    parts = _decode_parts(boundary, body)
    assert parts == {"memory.sql": sql, "memory.json": payload}


def test_multipart_preserves_non_ascii_sql_bytes() -> None:
    sql = "INSERT INTO memories(value) VALUES ('東京');".encode("utf-8")
    boundary, body = build_multipart_response(sql, b'{"ok":true}')
    assert _decode_parts(boundary, body)["memory.sql"] == sql


def test_multipart_uses_distinct_boundaries_per_response() -> None:
    first_boundary, _ = build_multipart_response(b"SELECT 1;", b'{"n":1}')
    second_boundary, _ = build_multipart_response(b"SELECT 2;", b'{"n":2}')
    assert first_boundary != second_boundary


def test_multipart_keeps_each_requests_attachments_separate() -> None:
    first_sql = b"SELECT 'request-one';"
    second_sql = b"SELECT 'request-two';"
    first_boundary, first_body = build_multipart_response(first_sql, b'{"owner":"one"}')
    second_boundary, second_body = build_multipart_response(second_sql, b'{"owner":"two"}')
    first_parts = _decode_parts(first_boundary, first_body)
    second_parts = _decode_parts(second_boundary, second_body)
    assert first_parts["memory.sql"] == first_sql
    assert second_parts["memory.sql"] == second_sql
    assert b"request-two" not in first_body
    assert b"request-one" not in second_body


def test_json_attachment_is_valid_utf8_json() -> None:
    payload = json.dumps({"city": "Zürich"}, ensure_ascii=False).encode("utf-8")
    boundary, body = build_multipart_response(b"SELECT 1;", payload)
    parts = _decode_parts(boundary, body)
    assert json.loads(parts["memory.json"]) == {"city": "Zürich"}


def test_multipart_has_closing_boundary() -> None:
    boundary, body = build_multipart_response(b"", b"{}")
    assert body.endswith(f"--{boundary}--\r\n".encode())


def test_multipart_contains_both_attachment_filenames() -> None:
    boundary, body = build_multipart_response(b"SELECT 1;", b"{}")
    assert b'filename="memory.sql"' in body
    assert b'filename="memory.json"' in body


def test_append_rejects_non_bytes_original() -> None:
    with pytest.raises(TypeError):
        append_sql_without_rewriting("SELECT 1;", "")  # type: ignore[arg-type]


def test_append_rejects_non_string_sql_addition() -> None:
    with pytest.raises(TypeError):
        append_sql_without_rewriting(b"SELECT 1;", None)  # type: ignore[arg-type]


def test_noop_preserves_byte_order_mark() -> None:
    original = b"\xef\xbb\xbf-- comment\nSELECT 1;"
    assert append_sql_without_rewriting(original, "") == original


def test_append_keeps_original_sql_with_trailing_spaces() -> None:
    original = b"SELECT 1;  "
    result = append_sql_without_rewriting(original, "INSERT INTO t VALUES (2);")
    assert result.startswith(original + b"\n")


def test_append_supports_multiple_statements() -> None:
    addition = "INSERT INTO t VALUES (1); UPDATE t SET id=2 WHERE id=1;"
    result = append_sql_without_rewriting(b"SELECT 1;", addition)
    assert result.endswith(addition.encode())


def test_append_supports_postgres_dialect() -> None:
    addition = "INSERT INTO memories(id, value) VALUES (1, 'x') ON CONFLICT (id) DO NOTHING;"
    result = append_sql_without_rewriting(b"SELECT 1;", addition, "postgres")
    assert result.endswith(addition.encode())


def test_append_supports_mysql_dialect() -> None:
    addition = "INSERT INTO memories(id, value) VALUES (1, 'x') ON DUPLICATE KEY UPDATE value=VALUES(value);"
    result = append_sql_without_rewriting(b"SELECT 1;", addition, "mysql")
    assert result.endswith(addition.encode())


def test_in_memory_validator_executes_update_delete_and_correction() -> None:
    validate_sql_in_memory(b"""
    CREATE TABLE memories(id INTEGER PRIMARY KEY,user_id TEXT,key TEXT,value TEXT,updated_at TEXT);
    INSERT INTO memories VALUES(1,'u17','favorite.color','blue','2026-01-01');
    UPDATE memories SET value='green' WHERE user_id='u17' AND key='favorite.color';
    DELETE FROM memories WHERE user_id='u17' AND id=99;
    """)


def test_in_memory_validator_blocks_file_access(tmp_path) -> None:
    with pytest.raises(ValueError):
        validate_sql_in_memory(b"ATTACH DATABASE '/tmp/jhdstest-forbidden.db' AS outside;")
    with pytest.raises(ValueError):
        validate_sql_in_memory(b"SELECT load_extension('not-real');")
    target = tmp_path / "vacuum-into-must-not-exist.sqlite"
    statement = f"CREATE TABLE t(value TEXT); VACUUM INTO '{target}';".encode()
    with pytest.raises(ValueError):
        validate_sql_in_memory(statement)
    assert not target.exists()
    with pytest.raises(ValueError):
        validate_sql_in_memory(b"PRAGMA journal_mode=DELETE;")
    with pytest.raises(ValueError):
        validate_sql_in_memory(b"CREATE VIRTUAL TABLE outside USING fts5(value);")


def test_generated_sql_rejects_unbound_placeholders() -> None:
    with pytest.raises(ValueError, match="unbound placeholders"):
        append_sql_without_rewriting(b"CREATE TABLE memories(id INTEGER);",
                                     "INSERT INTO memories(id) VALUES (?);","sqlite")


def test_structured_insert_compiles_quoted_values_without_model_sql() -> None:
    sql = build_sql_from_actions([{
        "operation": "insert", "table": "memories",
        "values": {"user_id": "u17", "key": "note", "value": "O'Reilly"},
    }])
    assert 'INSERT INTO "memories"' in sql
    assert "'O''Reilly'" in sql
    assert "CURRENT_TIMESTAMP" in sql
    validate_sql_in_memory(
        b"CREATE TABLE memories(user_id TEXT,key TEXT,value TEXT,updated_at TEXT);\n" + sql.encode()
    )


def test_structured_update_requires_scoped_where_and_escapes_identifiers() -> None:
    with pytest.raises(ValueError, match="scoped"):
        build_sql_from_actions([{
            "operation": "update", "table": "memories",
            "values": {"value": "changed"}, "where": [],
        }])
    sql = build_sql_from_actions([{
        "operation": "update", "table": "memories", "values": {"value": "x'; DROP TABLE memories;--"},
        "where": [{"column": "user_id", "operator": "=", "value": "u17"},
                  {"column": "key", "operator": "=", "value": "note"}],
    }])
    assert len(sqlglot.parse(sql, read="sqlite")) == 1
    assert "x''; DROP TABLE memories;--" in sql


def test_structured_schema_actions_compile() -> None:
    sql = build_sql_from_actions([
        {"operation": "add_column", "table": "memories", "column": "source", "type": "TEXT"},
        {"operation": "create_index", "table": "memories", "columns": ["user_id", "key"]},
    ])
    validate_sql_in_memory(
        b"CREATE TABLE memories(id INTEGER PRIMARY KEY,user_id TEXT,key TEXT,value TEXT,updated_at TEXT);\n"
        + sql.encode()
    )


def test_structured_actions_reject_unsafe_identifiers_and_types() -> None:
    with pytest.raises(ValueError, match="identifier"):
        build_sql_from_actions([{"operation": "drop_table", "table": "memories; DROP TABLE users"}])
    with pytest.raises(ValueError, match="type"):
        build_sql_from_actions([{"operation": "add_column", "table": "memories",
                                 "column": "x", "type": "TEXT); DROP TABLE users;--"}])


def test_structured_duplicate_cleanup_preserves_lowest_id_per_user() -> None:
    sql = build_sql_from_actions([{
        "operation": "delete_duplicates", "table": "memories",
        "partition_by": ["user_id", "key", "value"], "preserve_column": "id",
        "where": [{"column": "user_id", "operator": "=", "value": "u17"}],
    }])
    assert "DELETE FROM" in sql
    assert "GROUP BY" in sql
    assert "MIN(" in sql
    validate_sql_in_memory(
        b"CREATE TABLE memories(id INTEGER PRIMARY KEY,user_id TEXT,key TEXT,value TEXT,updated_at TEXT);"
        b"INSERT INTO memories VALUES(1,'u17','tag','a','t1');"
        b"INSERT INTO memories VALUES(2,'u17','tag','a','t2');"
        b"INSERT INTO memories VALUES(3,'u99','tag','a','t3');"
        + sql.encode()
    )

def test_duplicate_cleanup_keeps_lowest_id_and_does_not_touch_other_users() -> None:
    sql = build_sql_from_actions([{
        "operation": "delete_duplicates", "table": "memories",
        "partition_by": ["user_id", "key", "value"], "preserve_column": "id",
        "where": [{"column": "user_id", "operator": "=", "value": "u17"}],
    }])
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(
            "CREATE TABLE memories(id INTEGER PRIMARY KEY,user_id TEXT,key TEXT,value TEXT,updated_at TEXT);"
            "INSERT INTO memories VALUES(1,'u17','tag','a','t1');"
            "INSERT INTO memories VALUES(2,'u17','tag','a','t2');"
            "INSERT INTO memories VALUES(3,'u99','tag','a','t3');"
            + sql
        )
        rows = db.execute("SELECT id,user_id,key,value FROM memories ORDER BY id").fetchall()
        assert rows == [(1, "u17", "tag", "a"), (3, "u99", "tag", "a")]
    finally:
        db.close()


def test_structured_create_table_compiles_column_constraints() -> None:
    sql = build_sql_from_actions([{
        "operation": "create_table", "table": "archive",
        "columns": [
            {"name": "id", "type": "INTEGER", "primary_key": True},
            {"name": "payload", "type": "TEXT", "nullable": False},
        ],
    }])
    validate_sql_in_memory(sql.encode())


def test_model_schema_contains_compact_actions_only():
    schema = MODEL_RESPONSE_SCHEMA
    assert set(schema["required"]) == {"actions"}
    assert "json_result" not in schema["properties"]
    operations = {branch["properties"]["operation"]["enum"][0] for branch in schema["properties"]["actions"]["items"]["anyOf"]}
    assert {"insert","update","delete","read","list","count","none","add_column","create_table","create_index","drop_table"} <= operations
    assert schema["properties"]["actions"]["maxItems"] == 2


def test_structured_drop_table_compiles_safely() -> None:
    sql = build_sql_from_actions([{"operation": "drop_table", "table": "lab_obsolete"}])
    assert sql == 'DROP TABLE "lab_obsolete";'
    validate_sql_in_memory(
        b"CREATE TABLE lab_obsolete(id INTEGER, payload TEXT);\n" + sql.encode()
    )


def test_model_context_ranks_user_rows_and_resolves_semantic_key_terms():
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE memories(id INTEGER PRIMARY KEY,user_id TEXT,key TEXT,value TEXT,updated_at TEXT)")
        db.executemany("INSERT INTO memories(user_id,key,value,updated_at) VALUES(?,?,?,?)", [
            ("u17","preference.theme","dark","2026-01-01"),
            ("u99","preference.theme","light","2026-01-02"),
            ("u17","city","Singapore","2026-01-03")])
        context = json.loads(_model_context(db, "For user u17, what visual appearance setting do they prefer?"))
        assert context["tables"][0]["columns"] == ["id","user_id","key","value","updated_at"]
        assert context["candidate_rows"][0]["user_id"] == "u17"
        assert context["candidate_rows"][0]["key"] == "preference.theme"
        assert len(context["candidate_rows"]) == 2
    finally:
        db.close()

def test_read_list_count_and_none_compile_to_no_sql():
    assert build_sql_from_actions([{"operation":"read","user_id":"u17","key":"city"}]) == ""
    assert build_sql_from_actions([{"operation":"list","user_id":"u17","field":"key"}]) == ""
    assert build_sql_from_actions([{"operation":"count","user_id":"u17"}]) == ""
    assert build_sql_from_actions([{"operation":"none","status":"unavailable"}]) == ""

def test_compact_memory_actions_compile_to_scoped_sql():
    assert "user_id" in build_sql_from_actions([{"operation":"update","user_id":"u17","key":"city","value":"Singapore"}])
    delete_sql = build_sql_from_actions([{"operation":"delete","user_id":"u17","key":"city"}])
    assert '"user_id" = \'u17\'' in delete_sql and '"key" = \'city\'' in delete_sql

def test_json_result_is_assembled_from_database_rows():
    from memory_engine.stateless import _json_result
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE memories(id INTEGER PRIMARY KEY,user_id TEXT,key TEXT,value TEXT,updated_at TEXT)")
        db.executemany("INSERT INTO memories(user_id,key,value,updated_at) VALUES(?,?,?,?)", [
            ("u17","city","Singapore","2026-01-01"),("u17","city","Oslo","2026-02-01"),
            ("u17","pet","Milo","2026-01-01"),("u99","city","Paris","2026-03-01")])
        assert _json_result(db,[{"operation":"read","user_id":"u17","key":"city"}])["value"] == "Oslo"
        assert _json_result(db,[{"operation":"list","user_id":"u17","field":"key"}])["items"] == ["city","pet"]
        assert _json_result(db,[{"operation":"count","user_id":"u17"}])["count"] == 3
        assert _json_result(db,[{"operation":"none","status":"unavailable"}])["status"] == "unavailable"
    finally:
        db.close()


def test_model_context_budget_reserves_generation_and_safety_margin() -> None:
    from memory_engine.config import MODEL_CONTEXT, MODEL_MAX_TOKENS

    assert MODEL_CONTEXT == 2048
    assert MODEL_MAX_TOKENS == 128
    assert MODEL_CONTEXT - MODEL_MAX_TOKENS - 32 > 0


def test_json_result_summaries_include_action_specific_words():
    from memory_engine.stateless import _json_result
    db=sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE memories(id INTEGER PRIMARY KEY,user_id TEXT,key TEXT,value TEXT,updated_at TEXT)")
        assert "added column source" in _json_result(db,[{"operation":"add_column","column":"source"}])["summary"]
        assert "duplicate" in _json_result(db,[{"operation":"delete_duplicates"}])["summary"]
        assert "delete" in _json_result(db,[{"operation":"delete"}])["summary"]
    finally:
        db.close()


def test_action_string_fields_have_explicit_grammar_limits():
    schema=MODEL_RESPONSE_SCHEMA["properties"]["actions"]["items"]["anyOf"]
    for branch in schema:
        for name, field in branch["properties"].items():
            if name=="value":
                assert any(option.get("type")=="string" and option.get("maxLength")==256 for option in field["anyOf"])
            elif field.get("type")=="string":
                assert field.get("maxLength",0)>0
            elif "enum" in field:
                assert field.get("type")=="string" and field.get("maxLength",0)>=max(len(v) for v in field["enum"])


def test_model_context_filters_user_in_sql_before_row_limit():
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE memories(id INTEGER PRIMARY KEY,user_id TEXT,key TEXT,value TEXT,updated_at TEXT)")
        db.executemany(
            "INSERT INTO memories(user_id,key,value,updated_at) VALUES(?,?,?,?)",
            [(f"u{i}", "noise", f"noise-{i}", f"2026-12-{(i % 28) + 1:02d}") for i in range(600)]
            + [("u-target", "preference.theme", "dark", "2020-01-01")],
        )
        context = json.loads(_model_context(db, "What visual appearance setting did user u-target prefer?"))
        assert context["candidate_rows"] == [{
            "user_id": "u-target", "key": "preference.theme",
            "value": "dark", "updated_at": "2020-01-01",
        }]
    finally:
        db.close()


def test_fixed_prefix_cache_evicts_all_request_specific_tokens():
    import numpy as np
    from memory_engine.llm import _retain_system_prefix

    class Context:
        def __init__(self): self.removed = None
        def kv_cache_seq_rm(self, sequence, start, end):
            self.removed = (sequence, start, end)
            return True

    class FakeLlama:
        def __init__(self):
            self.n_tokens = 7
            self.input_ids = np.arange(12, dtype=np.int32)
            self._requires_eval = False
            self._ctx = Context()
            self.reset_called = False
        def reset(self):
            self.reset_called = True
            self.n_tokens = 0

    llm = FakeLlama()
    _retain_system_prefix(llm, 3)
    assert llm._ctx.removed == (-1, 3, -1)
    assert llm.n_tokens == 3
    assert llm._requires_eval is True
    assert list(llm.input_ids[:3]) == [0, 1, 2]
    assert not np.any(llm.input_ids[3:])
    assert not llm.reset_called


def test_prefix_cache_fallback_clears_incomplete_prompt_state():
    import numpy as np
    from memory_engine.llm import _retain_system_prefix

    class Context:
        def __init__(self): self.removed = None
        def kv_cache_seq_rm(self, sequence, start, end):
            self.removed = (sequence, start, end)
            return True

    class FakeLlama:
        def __init__(self):
            self.n_tokens = 1
            self.input_ids = np.arange(8, dtype=np.int32)
            self._ctx = Context()
            self.reset_called = False
        def reset(self):
            self.reset_called = True
            self.n_tokens = 0

    llm = FakeLlama()
    _retain_system_prefix(llm, 3)
    assert llm._ctx.removed == (-1, 0, -1)
    assert llm.reset_called
    assert not np.any(llm.input_ids)


def test_prompt_contains_six_independent_input_to_json_examples():
    from memory_engine.llm import SYSTEM_PROMPT, SYSTEM_PROMPT_NO_EXAMPLES

    assert SYSTEM_PROMPT.count("Input:") == 6
    assert SYSTEM_PROMPT.count("Output:") == 6
    assert '"operation":"insert"' in SYSTEM_PROMPT
    assert '"operation":"read"' in SYSTEM_PROMPT
    assert '"operation":"delete"' in SYSTEM_PROMPT
    assert '"operation":"count"' in SYSTEM_PROMPT
    assert '"operation":"update"' in SYSTEM_PROMPT
    assert '"operation":"list"' in SYSTEM_PROMPT
    assert '"candidate_rows"' in SYSTEM_PROMPT
    assert SYSTEM_PROMPT_NO_EXAMPLES != SYSTEM_PROMPT
    assert "acct_73" not in SYSTEM_PROMPT_NO_EXAMPLES


def test_chatml_prefix_uses_actual_newline_tokens_not_literal_backslash_n():
    from memory_engine.llm import _chatml_system_prefix

    prompt = "system prompt"
    expected = (
        "<|im_start|>system" + chr(10) + prompt + "<|im_end|>" +
        chr(10) + "<|im_start|>user" + chr(10)
    )
    actual = _chatml_system_prefix(prompt)
    assert actual == expected
    assert chr(92) + "n" not in actual


def test_100kb_sql_retrieval_filters_user_before_512_row_limit():
    schema = "CREATE TABLE memories(id INTEGER PRIMARY KEY,user_id TEXT,key TEXT,value TEXT,updated_at TEXT);\n"
    values = []
    for i in range(600):
        values.append(f"({i+1},'u-noise-{i}','noise','noise-{i}','2026-12-27')")
    values.append("(601,'u-target','preference.theme','dark','2020-01-01')")
    sql = (schema + "INSERT INTO memories(id,user_id,key,value,updated_at) VALUES " + ",".join(values) + ";\n").encode()
    padding = 100_000 - len(sql)
    assert padding >= 4
    sql += b"--" + b"x" * (padding - 3) + b"\n"
    assert len(sql) == 100_000

    class CaptureModel:
        context = None
        def generate(self, task, context, dialect=None, context_build_ms=0.0):
            self.context = json.loads(context)
            return {"actions": [{"operation": "none", "status": "unchanged"}]}

    model = CaptureModel()
    output_sql, output_json, _ = process_request(
        sql, "Read preference theme for user u-target.", model, "sqlite"
    )
    assert output_sql == sql
    assert json.loads(output_json)["result"]["status"] == "unchanged"
    assert model.context["candidate_rows"] == [{
        "user_id": "u-target", "key": "preference.theme",
        "value": "dark", "updated_at": "2020-01-01",
    }]


def test_real_model_retains_only_special_tokenized_fixed_prefix():
    import numpy as np
    from memory_engine.config import MODEL_CONTEXT, MODEL_MAX_TOKENS
    from memory_engine.llm import LocalMemoryModel, _chatml_system_prefix

    model = LocalMemoryModel()
    try:
        llm = model._llm
        expected_prefix = tuple(llm.tokenize(
            _chatml_system_prefix(model._system_prompt).encode("utf-8"),
            add_bos=True, special=True,
        ))
        assert model._system_tokens == expected_prefix
        user_prefix = json.dumps({
            "task": "Inspect the supplied memory rows and answer the requested fact.",
            "sql_dialect": "sqlite",
            "sql_context": {"tables": [], "candidate_rows": []},
        }, separators=(",", ":"))
        user_tokens = llm.tokenize(user_prefix.encode("utf-8"), add_bos=False)
        # Keep at least 128 tokens for retrieved rows plus generation and safety margin.
        assert len(expected_prefix) + len(user_tokens) + 128 + MODEL_MAX_TOKENS + 32 <= MODEL_CONTEXT

        # Exercise the actual bundled GGUF once, then inspect the real llama.cpp KV/token state.
        model.generate(
            "Do not modify anything. Leave the supplied SQL unchanged.",
            json.dumps({"tables": [], "candidate_rows": []}),
            "sqlite",
        )
        assert llm.n_tokens == len(expected_prefix)
        assert tuple(int(token) for token in llm.input_ids[:len(expected_prefix)]) == expected_prefix
        assert not np.any(llm.input_ids[len(expected_prefix):])
    finally:
        model.close()


def test_rows_kept_metric_counts_rows_left_after_trimming(capsys):
    import threading

    import numpy as np
    from memory_engine.llm import LocalMemoryModel

    sent = {}

    class Ctx:
        def kv_cache_seq_rm(self, *args):
            pass

    class OneTokenPerByte:
        n_tokens = 0
        _ctx = Ctx()
        input_ids = np.zeros(8, dtype=np.intc)

        def tokenize(self, data, add_bos=True, special=False):
            return [0] * len(data)

        def eval(self, tokens):
            pass

        def sample(self):
            pass

        def reset(self):
            pass

        def create_chat_completion(self, messages, **kwargs):
            sent.update(json.loads(messages[1]["content"]))
            content = '{"actions":[{"operation":"none","status":"unchanged"}]}'
            return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}

    model = object.__new__(LocalMemoryModel)
    model._lock = threading.Lock()
    model._llm = OneTokenPerByte()
    model._system_prompt = "system"
    model._system_tokens = (0,)
    rows = [{"user_id": "u1", "key": f"k{i}", "value": "x" * 500} for i in range(8)]

    model.generate("Leave the SQL unchanged.", json.dumps({"tables": [], "candidate_rows": rows}), "sqlite")

    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("MODEL_INFERENCE_METRICS "))
    metrics = json.loads(line.split(" ", 1)[1])
    assert metrics["rows_retrieved"] == 8
    assert 0 < metrics["rows_kept"] == len(sent["sql_context"]["candidate_rows"]) < 8
