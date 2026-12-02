"""Qwen Embedding adapter."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]


def run_qwen_embedding(text: str, settings: Optional[dict[str, Any]] = None) -> Optional[list[float]]:
    settings = settings or {}
    if not settings.get("enable_embeddings", False) or not text.strip():
        return None
    python_bin = str(settings.get("embedding_python_bin") or (ROOT / ".venv-mlx" / "bin" / "python"))
    if not Path(python_bin).is_absolute(): python_bin = str(ROOT / python_bin)
    worker = ROOT / "app" / "workers" / "embedding_worker.py"
    if not Path(python_bin).exists() or not worker.exists(): return None
    model = str(settings.get("embedding_model") or "Qwen/Qwen3-Embedding-0.6B")
    try:
        result = subprocess.run([python_bin, str(worker), model, text], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=int(settings.get("embedding_timeout_seconds", 600)))
        if result.returncode != 0:
            print(f"Qwen Embedding завершился с ошибкой: {result.stderr[-1200:]}", flush=True); return None
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not lines: return None
        vectors = json.loads(lines[-1])
        return [float(value) for value in vectors[0]]
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError, json.JSONDecodeError) as exc:
        print(f"Qwen Embedding не запустился: {exc}", flush=True); return None
