"""Runtime limits and local model asset locations."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models/llm/qwen2.5-coder-0.5b-instruct-q4_0.gguf"
TOKENIZER_PATH = PROJECT_ROOT / "models/llm/tokenizer.json"

MODEL_CONTEXT = 4096
MODEL_BATCH = 128
MODEL_MAX_TOKENS = 256
MODEL_THREADS = min(4, max(1, os.cpu_count() or 1))
MODEL_LOCK_TIMEOUT_SECONDS = 0.05

MAX_SQL_BYTES = 12_000
MAX_TASK_CHARS = 1_600
