"""Syntax-check every Python code cell in the synthetic-only Colab notebook."""
from __future__ import annotations
import ast
import json
from pathlib import Path

path = Path("benchmarks/colab_lora_finetune.ipynb")
notebook = json.loads(path.read_text(encoding="utf-8"))
checked = 0
code_sources = []
for index, cell in enumerate(notebook.get("cells", [])):
    if cell.get("cell_type") != "code":
        continue
    source = cell.get("source", [])
    source = "".join(source) if isinstance(source, list) else str(source)
    code_sources.append(source)
    python_lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            continue
        python_lines.append(line)
    try:
        ast.parse("\n".join(python_lines), filename=f"{path}:cell-{index}")
    except SyntaxError as exc:
        raise SystemExit(f"Notebook cell {index} has invalid Python: {exc}") from exc
    checked += 1
if checked == 0:
    raise SystemExit("Notebook contains no Python code cells.")
all_code = "\\n".join(code_sources)
for operation in ('"operation":"delete_duplicates"', '"operation":"drop_table"', '"operation":"none"', '"operation":"read"', '"operation":"list"', '"operation":"count"'):
    if operation not in all_code:
        raise SystemExit(f"Notebook is missing a required synthetic task: {operation}")
if "sql_memory_cases.json" in all_code or "holdout_sql_memory_cases.json" in all_code:
    raise SystemExit("Training code must not read acceptance fixtures.")
print(f"Syntax-checked {checked} Python code cells in {path}; required synthetic task families present.")
