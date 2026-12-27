"""Offline local model that emits compact structured actions only."""
from __future__ import annotations
import json
import threading
import time
from typing import Any
from .config import MODEL_BATCH, MODEL_CONTEXT, MODEL_LOCK_TIMEOUT_SECONDS, MODEL_MAX_TOKENS, MODEL_PATH, MODEL_THREADS

MODEL_RESPONSE_SCHEMA: dict[str, Any] = json.loads("{\"type\":\"object\",\"properties\":{\"actions\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":2,\"items\":{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"insert\"],\"type\":\"string\",\"maxLength\":6},\"user_id\":{\"type\":\"string\",\"maxLength\":64},\"key\":{\"type\":\"string\",\"maxLength\":128},\"value\":{\"anyOf\":[{\"type\":\"string\",\"maxLength\":256},{\"type\":\"number\"},{\"type\":\"integer\"},{\"type\":\"boolean\"},{\"type\":\"null\"}]}},\"required\":[\"operation\",\"user_id\",\"key\",\"value\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"update\"],\"type\":\"string\",\"maxLength\":6},\"user_id\":{\"type\":\"string\",\"maxLength\":64},\"key\":{\"type\":\"string\",\"maxLength\":128},\"value\":{\"anyOf\":[{\"type\":\"string\",\"maxLength\":256},{\"type\":\"number\"},{\"type\":\"integer\"},{\"type\":\"boolean\"},{\"type\":\"null\"}]}},\"required\":[\"operation\",\"user_id\",\"key\",\"value\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"delete\"],\"type\":\"string\",\"maxLength\":6},\"user_id\":{\"type\":\"string\",\"maxLength\":64},\"key\":{\"type\":\"string\",\"maxLength\":128},\"id\":{\"type\":\"integer\"}},\"required\":[\"operation\",\"user_id\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"delete_duplicates\"],\"type\":\"string\",\"maxLength\":17},\"user_id\":{\"type\":\"string\",\"maxLength\":64}},\"required\":[\"operation\",\"user_id\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"read\"],\"type\":\"string\",\"maxLength\":4},\"user_id\":{\"type\":\"string\",\"maxLength\":64},\"key\":{\"type\":\"string\",\"maxLength\":128}},\"required\":[\"operation\",\"user_id\",\"key\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"list\"],\"type\":\"string\",\"maxLength\":4},\"user_id\":{\"type\":\"string\",\"maxLength\":64},\"field\":{\"enum\":[\"key\",\"value\"],\"type\":\"string\",\"maxLength\":5}},\"required\":[\"operation\",\"user_id\",\"field\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"count\"],\"type\":\"string\",\"maxLength\":5},\"user_id\":{\"type\":\"string\",\"maxLength\":64}},\"required\":[\"operation\",\"user_id\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"none\"],\"type\":\"string\",\"maxLength\":4},\"status\":{\"enum\":[\"unchanged\",\"unavailable\"],\"type\":\"string\",\"maxLength\":11}},\"required\":[\"operation\",\"status\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"add_column\"],\"type\":\"string\",\"maxLength\":10},\"table\":{\"type\":\"string\",\"maxLength\":64},\"column\":{\"type\":\"string\",\"maxLength\":64},\"type\":{\"enum\":[\"TEXT\",\"INTEGER\",\"REAL\",\"BLOB\",\"NUMERIC\"],\"type\":\"string\",\"maxLength\":7}},\"required\":[\"operation\",\"table\",\"column\",\"type\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"create_table\"],\"type\":\"string\",\"maxLength\":12},\"table\":{\"type\":\"string\",\"maxLength\":64},\"columns\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":4,\"items\":{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"maxLength\":64},\"type\":{\"enum\":[\"TEXT\",\"INTEGER\",\"REAL\",\"BLOB\",\"NUMERIC\"],\"type\":\"string\",\"maxLength\":7},\"nullable\":{\"type\":\"boolean\"},\"primary_key\":{\"type\":\"boolean\"}},\"required\":[\"name\",\"type\"],\"additionalProperties\":false}}},\"required\":[\"operation\",\"table\",\"columns\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"create_index\"],\"type\":\"string\",\"maxLength\":12},\"table\":{\"type\":\"string\",\"maxLength\":64},\"columns\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":4,\"items\":{\"type\":\"string\",\"maxLength\":128}},\"name\":{\"type\":\"string\",\"maxLength\":64}},\"required\":[\"operation\",\"table\",\"columns\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"operation\":{\"enum\":[\"drop_table\"],\"type\":\"string\",\"maxLength\":10},\"table\":{\"type\":\"string\",\"maxLength\":64}},\"required\":[\"operation\",\"table\"],\"additionalProperties\":false}]}}},\"required\":[\"actions\"],\"additionalProperties\":false}")
SYSTEM_PROMPT = "Select compact actions for this SQL-memory task. Use task-ranked rows; prefer the requested user_id and map semantic wording to keys. Never copy another user's data or output SQL or JSON results.\nMemory actions: insert/update require user_id,key,value; delete requires user_id and key or id; delete_duplicates requires user_id; read requires user_id,key; list requires user_id and field=key|value; count requires user_id; none requires status=unchanged|unavailable.\nUse read for one latest fact, list for requested keys or values, count for row count, none/unchanged when no edit is requested, none/unavailable when the requested fact is absent. Use latest updated_at for read.\nDDL actions: add_column(table,column,type), create_table(table,columns), create_index(table,columns), drop_table(table).\nExamples:\n- A question about one saved fact maps to read(user_id,key).\n- A request for all stored keys maps to list(user_id,field="key").\n- A request for the number of stored memories maps to count(user_id).\n- A new fact maps to insert(user_id,key,value); a correction maps to update(user_id,key,value).\nReturn only {\"actions\":[...]} with one or two actions."

class ModelBusyError(RuntimeError):
    """Raised when the local model lock cannot be acquired in time."""

class LocalMemoryModel:
    """Load local weights once and evict request-specific KV state after each request."""
    def __init__(self) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError("Bundled model asset is missing: " + str(MODEL_PATH))
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError("Install llama-cpp-python from the local runtime requirements.") from exc
        self._lock = threading.Lock()
        self._system_prompt = SYSTEM_PROMPT
        self._llm = Llama(model_path=str(MODEL_PATH), n_ctx=MODEL_CONTEXT, n_batch=MODEL_BATCH,
            n_threads=MODEL_THREADS, n_gpu_layers=0, use_mmap=True, use_mlock=False, verbose=False)
        self._system_tokens = tuple(self._llm.tokenize(self._system_prompt.encode("utf-8"), add_bos=True))

    def generate(self, task: str, sql_context: str, dialect: str | None = None,
                 context_build_ms: float = 0.0) -> dict[str, Any]:
        if not self._lock.acquire(timeout=MODEL_LOCK_TIMEOUT_SECONDS):
            raise ModelBusyError("The local model is busy; retry after the current request completes.")
        user_tokens: list[int] = []
        context_tokens: list[int] = []
        prompt_processing_ms = generation_ms = 0.0
        completion_tokens = 0
        finish_reason = "not_started"
        try:
            prompt_start = time.perf_counter()
            context_obj = json.loads(sql_context)
            context_tokens = self._llm.tokenize(
                json.dumps(context_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                add_bos=False)
            user_payload = {"task": task, "sql_dialect": dialect or "sqlite", "sql_context": context_obj}
            user_prompt = json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))
            user_tokens = self._llm.tokenize(user_prompt.encode("utf-8"), add_bos=False)
            while len(self._system_tokens) + len(user_tokens) + MODEL_MAX_TOKENS + 32 > MODEL_CONTEXT:
                candidates = context_obj.get("candidate_rows", []) if isinstance(context_obj, dict) else []
                tables = context_obj.get("tables", []) if isinstance(context_obj, dict) else []
                if candidates:
                    candidates.pop()
                elif tables:
                    tables.pop()
                else:
                    raise ValueError("Task and schema exceed the model context window.")
                user_prompt = json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))
                user_tokens = self._llm.tokenize(user_prompt.encode("utf-8"), add_bos=False)
            prompt_processing_ms = (time.perf_counter() - prompt_start) * 1000
            generation_start = time.perf_counter()
            response = self._llm.create_chat_completion(
                messages=[{"role":"system","content":self._system_prompt},
                          {"role":"user","content":user_prompt}],
                temperature=0.0, top_p=1.0, top_k=1, repeat_penalty=1.0,
                max_tokens=MODEL_MAX_TOKENS,
                response_format={"type":"json_object","schema":MODEL_RESPONSE_SCHEMA})
            generation_ms = (time.perf_counter() - generation_start) * 1000
            choice = response.get("choices", [{}])[0]
            finish_reason = str(choice.get("finish_reason", "unknown"))
            usage = response.get("usage", {})
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            payload = json.loads(choice["message"]["content"])
            if not isinstance(payload, dict) or set(payload) != {"actions"}:
                raise ValueError("Model response must contain only actions.")
            actions = payload["actions"]
            if not isinstance(actions, list) or not 1 <= len(actions) <= 2:
                raise ValueError("Model response contains an invalid action list.")
            return payload
        finally:
            print("MODEL_INFERENCE_METRICS " + json.dumps({
                "context_build_ms": round(context_build_ms, 3),
                "context_tokens": len(context_tokens),
                "rows_kept": len(context_obj.get("candidate_rows", [])) if "context_obj" in locals() else 0,
                "prompt_processing_ms": round(prompt_processing_ms, 3),
                "system_tokens": len(self._system_tokens),
                "user_tokens": len(user_tokens),
                "generation_ms": round(generation_ms, 3),
                "completion_tokens": completion_tokens,
                "finish_reason": finish_reason,
                "model_threads": MODEL_THREADS,
            }, separators=(",", ":")), flush=True)
            try:
                self._llm._ctx.kv_cache_seq_rm(-1, 0, -1)
            finally:
                self._llm.reset()
                self._lock.release()

    def close(self) -> None:
        self._llm.close()
