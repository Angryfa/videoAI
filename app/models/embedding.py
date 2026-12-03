"""Qwen Embedding adapter."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

from app.services.processes import run_process

ROOT = Path(__file__).resolve().parents[2]


def run_qwen_embeddings(
    texts: list[str],
    settings: Optional[dict[str, Any]] = None,
    *,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Optional[list[list[float]]]:
    settings = settings or {}
    texts = [text for text in texts if text and text.strip()]
    if not settings.get("enable_embeddings", False) or not texts:
        return None
    python_bin = str(settings.get("embedding_python_bin") or (ROOT / ".venv-mlx" / "bin" / "python"))
    if not Path(python_bin).is_absolute(): python_bin = str(ROOT / python_bin)
    worker = ROOT / "app" / "workers" / "embedding_worker.py"
    if not Path(python_bin).exists() or not worker.exists(): return None
    model = str(settings.get("embedding_model") or "Qwen/Qwen3-Embedding-0.6B")
    try:
        result = run_process(
            [python_bin, str(worker), model, *texts],
            timeout=float(settings.get("embedding_timeout_seconds", 600)),
            cancel_check=cancel_check,
        )
        if result.returncode != 0:
            print(f"Qwen Embedding завершился с ошибкой: {result.stderr[-1200:]}", flush=True); return None
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not lines: return None
        vectors = json.loads(lines[-1])
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            return None
        return [[float(value) for value in vector] for vector in vectors]
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError, json.JSONDecodeError) as exc:
        print(f"Qwen Embedding не запустился: {exc}", flush=True); return None


def run_qwen_embedding(
    text: str,
    settings: Optional[dict[str, Any]] = None,
    *,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Optional[list[float]]:
    """Backward-compatible single-text adapter."""
    vectors = run_qwen_embeddings([text], settings, cancel_check=cancel_check)
    return vectors[0] if vectors else None
