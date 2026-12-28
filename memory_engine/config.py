from __future__ import annotations
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MEMORY_MODEL_PATH", str(PROJECT_ROOT / "models/llm/qwen2.5-coder-0.5b-instruct-q4_0.gguf")))
MODEL_CONTEXT = 2048
MODEL_BATCH = 128
MODEL_MAX_TOKENS = 128
MODEL_THREADS = max(1, int(os.environ.get("MODEL_THREADS", "2")))
MODEL_LOCK_TIMEOUT_SECONDS = 15.0
MAX_SQL_BYTES = 110_000_000
MAX_TASK_CHARS = 1_600
MAX_NON_SQLITE_CONTEXT_BYTES = 12_000
