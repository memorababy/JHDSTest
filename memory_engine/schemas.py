"""JSON schemas and strict output validation for all memory API functions."""

from __future__ import annotations

import json
from typing import Any

import jsonschema

ERROR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "const": "error"},
        "error": {"type": "string"},
        "db_path": {"type": ["string", "null"]},
        "took_ms": {"type": "number", "minimum": 0},
    },
    "required": ["status", "error", "took_ms"],
    "additionalProperties": False,
}

INGEST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "const": "ok"},
        "db_path": {"type": "string"},
        "source_id": {"type": "integer", "minimum": 1},
        "deduplicated": {"type": "boolean"},
        "seen_count": {"type": "integer", "minimum": 1},
        "chunks_added": {"type": "integer", "minimum": 0},
        "facts_added": {"type": "integer", "minimum": 0},
        "entities_added": {"type": "integer", "minimum": 0},
        "links_added": {"type": "integer", "minimum": 0},
        "pending_chunks": {"type": "integer", "minimum": 0},
        "took_ms": {"type": "number", "minimum": 0},
    },
    "required": [
        "status",
        "db_path",
        "source_id",
        "deduplicated",
        "seen_count",
        "chunks_added",
        "facts_added",
        "entities_added",
        "links_added",
        "pending_chunks",
        "took_ms",
    ],
    "additionalProperties": False,
}

ENRICH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "const": "ok"},
        "db_path": {"type": "string"},
        "chunks_processed": {"type": "integer", "minimum": 0},
        "chunks_remaining": {"type": "integer", "minimum": 0},
        "fact_vectors_indexed": {"type": "integer", "minimum": 0},
        "facts_added": {"type": "integer", "minimum": 0},
        "entities_added": {"type": "integer", "minimum": 0},
        "links_added": {"type": "integer", "minimum": 0},
        "took_ms": {"type": "number", "minimum": 0},
    },
    "required": [
        "status",
        "db_path",
        "chunks_processed",
        "chunks_remaining",
        "fact_vectors_indexed",
        "facts_added",
        "entities_added",
        "links_added",
        "took_ms",
    ],
    "additionalProperties": False,
}

RESULT_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rank": {"type": "integer", "minimum": 1},
        "fact": {"type": "string"},
        "kind": {"type": "string", "enum": ["stated", "inferred"]},
        "why": {"type": "string"},
        "relevance": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "matched_by": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["word", "trigram", "vector", "entity", "link", "llm"],
            },
        },
        "source_id": {"type": "integer", "minimum": 1},
        "source_ids": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
        },
        "source_text": {"type": "string"},
        "stored_at": {"type": "string"},
    },
    "required": [
        "rank",
        "fact",
        "kind",
        "why",
        "relevance",
        "matched_by",
        "source_id",
        "source_text",
        "stored_at",
    ],
    "additionalProperties": False,
}

RETRIEVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "const": "ok"},
        "db_path": {"type": "string"},
        "results": {"type": "array", "items": RESULT_ITEM_SCHEMA},
        "llm_reranked": {"type": "boolean"},
        "took_ms": {"type": "number", "minimum": 0},
    },
    "required": ["status", "db_path", "results", "took_ms"],
    "additionalProperties": False,
}

REMEMBER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "const": "ok"},
        "db_path": {"type": "string"},
        "results": {"type": "array", "items": RESULT_ITEM_SCHEMA},
        "llm_reranked": {"type": "boolean"},
        "ingest": INGEST_SCHEMA,
        "took_ms": {"type": "number", "minimum": 0},
    },
    "required": ["status", "db_path", "results", "llm_reranked", "ingest", "took_ms"],
    "additionalProperties": False,
}

SCHEMAS_BY_OP = {
    "error": ERROR_SCHEMA,
    "ingest": INGEST_SCHEMA,
    "enrich": ENRICH_SCHEMA,
    "retrieve": RETRIEVE_SCHEMA,
    "remember": REMEMBER_SCHEMA,
}


def validate_payload(payload: dict[str, Any] | str, operation: str) -> dict[str, Any]:
    """Validate a JSON string or dict against the schema for `operation`."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    schema = ERROR_SCHEMA if data.get("status") == "error" else SCHEMAS_BY_OP[operation]
    jsonschema.validate(instance=data, schema=schema)
    return data
