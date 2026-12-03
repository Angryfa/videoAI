"""Application and model configuration readers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional


ROOT = Path(__file__).resolve().parent.parent
MODEL_CONFIG_PATH = ROOT / "config" / "model.json"
APP_CONFIG_PATH = ROOT / "config" / "app.json"


def app_config() -> dict[str, Any]:
    # Authentication is the safe default for a fresh checkout.  A developer
    # can still explicitly disable it in the local config when working on a
    # throw-away instance, but a missing config must never expose the API.
    defaults: dict[str, Any] = {"auth_required": True, "design": "default", "max_active_jobs": 8}
    try:
        with APP_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
            loaded = json.load(config_file)
        if isinstance(loaded, dict):
            defaults.update(loaded)
    except (OSError, json.JSONDecodeError):
        pass
    return defaults


def model_config() -> dict[str, Any]:
    """Read visual-model settings from JSON, with safe local defaults."""
    defaults: dict[str, Any] = {
        "model": "mlx-community/Qwen3.5-4B-4bit",
        "fps": 2.0,
        "frame_interval_seconds": 2.0,
        "segment_seconds": 30,
        "segment_overlap_seconds": 2,
        "max_frames_per_segment": 24,
        "max_tokens": 3072,
        "visual_retries": 1,
        "timeout_seconds": 900,
        "enable_transcription": True,
        "whisper_model": "mlx-community/whisper-large-v3-turbo",
        "whisper_bin": str(ROOT / ".venv-mlx" / "bin" / "mlx_audio.stt.generate"),
        "whisper_language": "ru",
        "whisper_max_tokens": 4096,
        "whisper_timeout_seconds": 900,
        "enable_embeddings": False,
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        "embedding_python_bin": str(ROOT / ".venv-mlx" / "bin" / "python"),
        "embedding_timeout_seconds": 600,
        "enable_audio_events": False,
        "audio_events_model": str(ROOT / "data" / "models" / "yamnet"),
        "yamnet_python_bin": str(ROOT / ".venv-yamnet" / "bin" / "python"),
        "yamnet_timeout_seconds": 300,
        "audio_event_categories": ["music", "laughter", "shout"],
        "audio_event_min_score": 0.05,
    }
    try:
        with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
            loaded = json.load(config_file)
        if isinstance(loaded, dict):
            defaults.update(loaded)
    except (OSError, json.JSONDecodeError):
        pass
    return defaults


def model_config_revision(settings: Optional[dict[str, Any]] = None) -> str:
    """Return a stable short fingerprint of the effective model configuration."""
    effective = settings if settings is not None else model_config()
    encoded = json.dumps(effective, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def selected_design() -> str:
    configured = str(app_config().get("design", "default")).strip().lower()
    return configured if configured in {"default", "v1.0"} else "default"


__all__ = ["app_config", "model_config", "model_config_revision", "selected_design"]
