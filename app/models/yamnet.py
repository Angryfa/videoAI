"""YAMNet audio-event adapter."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from app.services.processes import run_process

ROOT = Path(__file__).resolve().parents[2]
Heartbeat = Callable[[str, str], None]
CancelCheck = Callable[[], None]


def run_yamnet_events(
    video_path: str,
    settings: dict[str, Any],
    job_id: Optional[str] = None,
    *,
    heartbeat: Optional[Heartbeat] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> Optional[list[dict[str, Any]]]:
    python_bin = str(settings.get("yamnet_python_bin") or (ROOT / ".venv-yamnet" / "bin" / "python"))
    if not Path(python_bin).is_absolute(): python_bin = str(ROOT / python_bin)
    model_dir = Path(str(settings.get("audio_events_model") or (ROOT / "data" / "models" / "yamnet")))
    if not model_dir.is_absolute(): model_dir = ROOT / model_dir
    worker = ROOT / "app" / "workers" / "yamnet_worker.py"
    if not Path(python_bin).exists() or not worker.exists() or not model_dir.exists():
        raise RuntimeError("YAMNet не настроен: проверьте окружение и путь к модели.")
    audio_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="yamnet-audio-", suffix=".wav", delete=False) as audio_file: audio_path = audio_file.name
        extract = run_process(
            ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", audio_path],
            timeout=180,
            cancel_check=cancel_check,
        )
        if extract.returncode != 0:
            raise RuntimeError(f"Не удалось извлечь аудио для YAMNet: {extract.stderr[-1000:]}")
        def heartbeat_once() -> None:
            if job_id and heartbeat:
                heartbeat(job_id, "audio_events")
            if cancel_check:
                cancel_check()

        result = run_process(
            [python_bin, str(worker), str(model_dir), audio_path],
            timeout=float(settings.get("yamnet_timeout_seconds", 300)),
            cancel_check=cancel_check,
            heartbeat=heartbeat_once,
        )
        if result.returncode != 0:
            raise RuntimeError(f"YAMNet завершился с ошибкой: {result.stderr[-1200:]}")
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("YAMNet не вернул данных.")
        value = json.loads(lines[-1])
        if not isinstance(value, list):
            raise RuntimeError("YAMNet вернул неверный формат данных.")
        return value
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        raise RuntimeError(f"YAMNet не запустился: {exc}") from exc
    finally:
        if audio_path:
            try: Path(audio_path).unlink(missing_ok=True)
            except OSError: pass
