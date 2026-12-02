#!/usr/bin/env python3
"""Print a safe local readiness report without exposing credentials."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "app.db"
UPLOADS_PATH = DATA_DIR / "uploads"
MODEL_CONFIG_PATH = ROOT / "config" / "model.json"


def configured_path(value: Any, default: Path) -> Path:
    candidate = Path(str(value or default))
    return candidate if candidate.is_absolute() else ROOT / candidate


def load_model_config() -> dict[str, Any]:
    try:
        return json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def database_report() -> dict[str, Any]:
    if not DB_PATH.is_file():
        return {"status": "missing", "jobs": {}}
    try:
        with sqlite3.connect(DB_PATH) as connection:
            connection.row_factory = sqlite3.Row
            jobs = {
                row["status"]: row["count"]
                for row in connection.execute("SELECT status, COUNT(*) AS count FROM jobs GROUP BY status")
            }
        return {"status": "ok", "jobs": jobs}
    except sqlite3.Error as exc:
        return {"status": "error", "error": str(exc)}


def main() -> int:
    settings = load_model_config()
    mlx_bin = configured_path(os.environ.get("MLX_VLM_BIN"), ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate")
    whisper_bin = configured_path(settings.get("whisper_bin"), ROOT / ".venv-mlx" / "bin" / "mlx_audio.stt.generate")
    embedding_bin = configured_path(settings.get("embedding_python_bin"), ROOT / ".venv-mlx" / "bin" / "python")
    yamnet_bin = configured_path(settings.get("yamnet_python_bin"), ROOT / ".venv-yamnet" / "bin" / "python")
    yamnet_model = configured_path(settings.get("audio_events_model"), DATA_DIR / "models" / "yamnet")
    report = {
        "project": str(ROOT),
        "database": database_report(),
        "storage": {
            "uploads": "ready" if UPLOADS_PATH.is_dir() and UPLOADS_PATH.exists() else "missing",
            "backups": "ready" if (DATA_DIR / "backups").is_dir() else "missing",
        },
        "tools": {
            "ffmpeg": "ok" if shutil.which("ffmpeg") else "missing",
            "ffprobe": "ok" if shutil.which("ffprobe") else "missing",
        },
        "models": {
            "qwen_visual": "ok" if mlx_bin.is_file() else "not_configured",
            "whisper": "ok" if whisper_bin.exists() else "not_configured",
            "embedding_runtime": "ok" if embedding_bin.exists() else "not_configured",
            "yamnet_runtime": "ok" if yamnet_bin.exists() else "not_configured",
            "yamnet_model": "ok" if yamnet_model.exists() else "not_configured",
        },
        "configuration": {
            "model": settings.get("model"),
            "fps": settings.get("fps"),
            "frame_interval_seconds": settings.get("frame_interval_seconds"),
            "enable_transcription": bool(settings.get("enable_transcription")),
            "enable_embeddings": bool(settings.get("enable_embeddings")),
            "enable_audio_events": bool(settings.get("enable_audio_events")),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
