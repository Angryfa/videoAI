"""Application and model configuration readers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional


ROOT = Path(__file__).resolve().parent.parent
MODEL_CONFIG_PATH = ROOT / "config" / "model.json"
APP_CONFIG_PATH = ROOT / "config" / "app.json"


def app_config() -> dict[str, Any]:
    # Authentication is the safe default for a fresh checkout.  A developer
    # can still explicitly disable it in the local config when working on a
    # throw-away instance, but a missing config must never expose the API.
    defaults: dict[str, Any] = {
        "auth_required": True,
        "design": "default",
        "max_active_jobs": 8,
        "max_requests_per_minute": 120,
        "max_video_bytes": 500 * 1024 * 1024,
        "max_image_bytes": 20 * 1024 * 1024,
        "max_video_duration_seconds": 20 * 60,
        "max_image_pixels": 20_000_000,
        "min_free_upload_bytes": 10 * 1024 * 1024,
        "backup_retention_days": 30,
        # Operational logs are JSONL and rotate automatically. Keep the
        # directory under data/ so it is never committed with source code.
        "log_file": "data/logs/application.jsonl",
        "log_level": "INFO",
        "log_max_bytes": 10 * 1024 * 1024,
        "log_backup_count": 5,
    }
    if APP_CONFIG_PATH.exists():
        try:
            with APP_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
                loaded = json.load(config_file)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Конфигурация приложения повреждена: {APP_CONFIG_PATH}: {exc}") from exc
        except OSError as exc:
            raise RuntimeError(f"Не удалось прочитать конфигурацию приложения: {APP_CONFIG_PATH}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise RuntimeError(f"Конфигурация приложения должна быть JSON-объектом: {APP_CONFIG_PATH}")
        defaults.update(loaded)
    return defaults


def model_config() -> dict[str, Any]:
    """Read visual-model settings from JSON, with safe local defaults."""
    defaults: dict[str, Any] = {
        "model": "mlx-community/Qwen3.5-4B-4bit",
        # This is the current local Hugging Face snapshot. Deployments using
        # another snapshot must override it with the matching revision.
        "model_revision": "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c",
        "visual_runtime_bin": str(ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate"),
        "fps": 2.0,
        "frame_interval_seconds": 2.0,
        "segment_seconds": 30,
        "segment_overlap_seconds": 2,
        "max_frames_per_segment": 24,
        "enable_scene_change_frames": True,
        "scene_change_threshold": 0.30,
        "max_tokens": 2048,
        "enable_summary_synthesis": True,
        # Approximate input context budget for question answering. The
        # adapter converts this token budget to a conservative character cap
        # before invoking the local runtime.
        "context_max_tokens": 16384,
        "visual_retries": 1,
        "timeout_seconds": 900,
        "enable_transcription": True,
        "whisper_model": "mlx-community/whisper-large-v3-turbo",
        "whisper_model_revision": "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb",
        "whisper_bin": str(ROOT / ".venv-mlx" / "bin" / "mlx_audio.stt.generate"),
        "whisper_language": "ru",
        "whisper_max_tokens": 4096,
        "whisper_timeout_seconds": 900,
        "enable_embeddings": False,
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        "embedding_model_revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        # Qwen3-Embedding-0.6B exposes a fixed 1024-dimensional vector.  Keep
        # this in the effective job snapshot so an index can never silently
        # mix vectors produced by another model or pooling contract.
        "embedding_dimension": 1024,
        # Bump this value whenever the embedding model or vector contract
        # changes. Old vectors remain stored for auditability but are ignored
        # until an explicit reindex rebuilds them under the new version.
        "embedding_index_version": "qwen3-embedding-0.6b-v1",
        "embedding_python_bin": str(ROOT / ".venv-mlx" / "bin" / "python"),
        "embedding_timeout_seconds": 600,
        "enable_audio_events": False,
        "audio_events_model": str(ROOT / "data" / "models" / "yamnet"),
        "yamnet_python_bin": str(ROOT / ".venv-yamnet" / "bin" / "python"),
        "yamnet_timeout_seconds": 300,
        "audio_event_categories": ["music", "laughter", "shout"],
        "audio_event_min_score": 0.05,
    }
    if MODEL_CONFIG_PATH.exists():
        try:
            with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
                loaded = json.load(config_file)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Конфигурация модели повреждена: {MODEL_CONFIG_PATH}: {exc}") from exc
        except OSError as exc:
            raise RuntimeError(f"Не удалось прочитать конфигурацию модели: {MODEL_CONFIG_PATH}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise RuntimeError(f"Конфигурация модели должна быть JSON-объектом: {MODEL_CONFIG_PATH}")
        defaults.update(loaded)
    # Keep an environment override reproducible: the same effective model
    # configuration is captured when a job is queued and used by its worker.
    configured_model = os.environ.get("QWEN_MODEL")
    if configured_model and configured_model.strip():
        defaults["model"] = configured_model.strip()
    configured_runtime = os.environ.get("MLX_VLM_BIN")
    if configured_runtime and configured_runtime.strip():
        defaults["visual_runtime_bin"] = configured_runtime.strip()
    configured_revision = os.environ.get("QWEN_MODEL_REVISION")
    if configured_revision and configured_revision.strip():
        defaults["model_revision"] = configured_revision.strip()
    return defaults


def model_config_revision(settings: Optional[dict[str, Any]] = None) -> str:
    """Return a stable short fingerprint of the effective model configuration."""
    effective = settings if settings is not None else model_config()
    encoded = json.dumps(effective, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def deployed_model_revision(settings: Optional[dict[str, Any]] = None) -> str:
    """Return the declared revision/checksum of the deployed model weights."""
    effective = settings if settings is not None else model_config()
    return str(effective.get("model_revision") or "unverified")


def selected_design() -> str:
    configured = str(app_config().get("design", "default")).strip().lower()
    return configured if configured in {"default", "v1.0"} else "default"


__all__ = ["app_config", "model_config", "model_config_revision", "deployed_model_revision", "selected_design"]
