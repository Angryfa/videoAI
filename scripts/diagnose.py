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
MODEL_MANIFEST_PATH = ROOT / "config" / "models.manifest.json"


def configured_path(value: Any, default: Path) -> Path:
    candidate = Path(str(value or default))
    return candidate if candidate.is_absolute() else ROOT / candidate


def load_model_config() -> dict[str, Any]:
    try:
        return json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def load_model_manifest() -> dict[str, Any]:
    try:
        value = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def database_report() -> dict[str, Any]:
    if not DB_PATH.is_file():
        return {"status": "missing", "jobs": {}}
    try:
        with sqlite3.connect(DB_PATH) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            foreign_keys = bool(connection.execute("PRAGMA foreign_keys").fetchone()[0])
            jobs = {
                row["status"]: row["count"]
                for row in connection.execute("SELECT status, COUNT(*) AS count FROM jobs GROUP BY status")
            }
            try:
                migrations = [
                    row[0]
                    for row in connection.execute(
                        "SELECT version FROM schema_migrations ORDER BY version"
                    ).fetchall()
                ]
            except sqlite3.Error:
                # The API creates the migration journal on its next startup;
                # an older database should still produce a useful diagnostic.
                migrations = []
        return {
            "status": "ok" if integrity == "ok" and foreign_keys else "error",
            "integrity": integrity,
            "foreign_keys": foreign_keys,
            "migrations": migrations,
            "jobs": jobs,
        }
    except sqlite3.Error as exc:
        return {"status": "error", "error": str(exc)}


def main() -> int:
    settings = load_model_config()
    manifest = load_model_manifest()
    mlx_bin = configured_path(
        os.environ.get("MLX_VLM_BIN") or settings.get("visual_runtime_bin"),
        ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate",
    )
    whisper_bin = configured_path(settings.get("whisper_bin"), ROOT / ".venv-mlx" / "bin" / "mlx_audio.stt.generate")
    embedding_bin = configured_path(settings.get("embedding_python_bin"), ROOT / ".venv-mlx" / "bin" / "python")
    yamnet_bin = configured_path(settings.get("yamnet_python_bin"), ROOT / ".venv-yamnet" / "bin" / "python")
    yamnet_model = configured_path(settings.get("audio_events_model"), DATA_DIR / "models" / "yamnet")
    embedding_manifest = manifest.get("embedding") if isinstance(manifest.get("embedding"), dict) else {}
    embedding_config_ok = (
        settings.get("embedding_model") == embedding_manifest.get("id")
        and settings.get("embedding_model_revision") == embedding_manifest.get("revision")
        and int(settings.get("embedding_dimension", 0) or 0) == int(embedding_manifest.get("dimension", 0) or 0)
    )
    report = {
        "project": str(ROOT),
        "database": database_report(),
        "storage": {
            "uploads": "ready" if UPLOADS_PATH.is_dir() and UPLOADS_PATH.exists() else "missing",
            "backups": "ready" if (DATA_DIR / "backups").is_dir() else "missing",
            "free_bytes": shutil.disk_usage(DATA_DIR).free if DATA_DIR.exists() else None,
        },
        "tools": {
            "ffmpeg": "ok" if shutil.which("ffmpeg") else "missing",
            "ffprobe": "ok" if shutil.which("ffprobe") else "missing",
        },
        "models": {
            "qwen_visual": "ok" if mlx_bin.is_file() else "not_configured",
            "whisper": "ok" if whisper_bin.exists() else "not_configured",
            "embedding_runtime": "ok" if embedding_bin.exists() else "not_configured",
            "embedding_config": "ok" if embedding_config_ok else "mismatch",
            "yamnet_runtime": "ok" if yamnet_bin.exists() else "not_configured",
            "yamnet_model": "ok" if yamnet_model.exists() else "not_configured",
            "manifest": "ok" if manifest else "missing",
        },
        "configuration": {
            "model": settings.get("model"),
            "model_revision": settings.get("model_revision", "unverified"),
            "embedding_model": settings.get("embedding_model"),
            "embedding_model_revision": settings.get("embedding_model_revision", "unverified"),
            "embedding_dimension": settings.get("embedding_dimension"),
            "embedding_index_version": settings.get("embedding_index_version"),
            "visual_runtime_bin": str(mlx_bin),
            "fps": settings.get("fps"),
            "frame_interval_seconds": settings.get("frame_interval_seconds"),
            "max_frames_per_segment": settings.get("max_frames_per_segment"),
            "effective_segment_seconds": min(
                float(settings.get("segment_seconds", 30)),
                float(settings.get("frame_interval_seconds", 2)) * int(settings.get("max_frames_per_segment", 24)),
            ),
            "context_max_tokens": settings.get("context_max_tokens", 16384),
            "scene_change_frames": bool(settings.get("enable_scene_change_frames")),
            "enable_transcription": bool(settings.get("enable_transcription")),
            "enable_embeddings": bool(settings.get("enable_embeddings")),
            "enable_audio_events": bool(settings.get("enable_audio_events")),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
