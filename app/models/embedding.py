"""Qwen Embedding adapter."""

from __future__ import annotations

import json
import math
import subprocess
import logging
from pathlib import Path
from typing import Any, Callable, Optional

from app.services.processes import run_process
from app.logging_config import log_event

ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger("ai_video.model.embedding")


def _expected_dimension(settings: dict[str, Any]) -> int:
    """Return the configured embedding contract, defaulting to Qwen's 1024."""
    try:
        value = int(settings.get("embedding_dimension", 1024))
    except (TypeError, ValueError):
        value = 1024
    return value if value > 0 else 1024


def _normalize_vectors(value: Any, expected_dimension: int) -> Optional[list[list[float]]]:
    if not isinstance(value, list):
        return None
    normalized: list[list[float]] = []
    for vector in value:
        if not isinstance(vector, list) or len(vector) != expected_dimension:
            return None
        try:
            converted = [float(item) for item in vector]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(item) for item in converted):
            return None
        normalized.append(converted)
    return normalized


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
    revision = str(settings.get("embedding_model_revision") or "").strip()
    worker_args = [python_bin, str(worker), model]
    if revision:
        worker_args.extend(["--revision", revision])
    worker_args.extend(texts)
    try:
        result = run_process(
            worker_args,
            timeout=float(settings.get("embedding_timeout_seconds", 600)),
            cancel_check=cancel_check,
        )
        if result.returncode != 0:
            log_event(LOGGER, "embedding_runtime_failed", "Qwen Embedding завершился с ошибкой.", level=logging.ERROR, stderr=result.stderr[-1200:])
            return None
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not lines: return None
        vectors = _normalize_vectors(json.loads(lines[-1]), _expected_dimension(settings))
        if vectors is None or len(vectors) != len(texts):
            return None
        return vectors
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError, json.JSONDecodeError) as exc:
        log_event(LOGGER, "embedding_runtime_unavailable", "Qwen Embedding не запустился.", level=logging.WARNING, exception=str(exc))
        return None


def run_qwen_embedding(
    text: str,
    settings: Optional[dict[str, Any]] = None,
    *,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Optional[list[float]]:
    """Backward-compatible single-text adapter."""
    vectors = run_qwen_embeddings([text], settings, cancel_check=cancel_check)
    return vectors[0] if vectors else None
