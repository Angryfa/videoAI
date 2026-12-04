"""Whisper speech-to-text adapter."""

from __future__ import annotations

import subprocess
import tempfile
import time
import json
from pathlib import Path
from typing import Any, Callable, Optional

from app.services.processes import run_process

ROOT = Path(__file__).resolve().parents[2]
Heartbeat = Callable[[str, str], None]
CancelCheck = Callable[[], None]


def run_whisper_transcription(
    video_path: str,
    job_id: Optional[str],
    settings: dict[str, Any],
    *,
    heartbeat: Optional[Heartbeat] = None,
    cancel_check: Optional[CancelCheck] = None,
    segments_out: Optional[list[dict[str, Any]]] = None,
) -> Optional[str]:
    """Extract audio and transcribe it with MLX Whisper."""
    whisper_bin = str(settings.get("whisper_bin") or (ROOT / ".venv-mlx" / "bin" / "mlx_audio.stt.generate"))
    if not Path(whisper_bin).is_absolute():
        whisper_bin = str(ROOT / whisper_bin)
    whisper_model = str(settings.get("whisper_model") or "mlx-community/whisper-large-v3-turbo")
    if not Path(whisper_bin).exists():
        raise RuntimeError("Whisper не найден: проверьте whisper_bin в config/model.json")
    audio_path = output_base = None
    try:
        with tempfile.NamedTemporaryFile(prefix="video-audio-", suffix=".wav", delete=False) as audio_file:
            audio_path = audio_file.name
        with tempfile.NamedTemporaryFile(prefix="video-transcript-", delete=False) as output_file:
            output_base = output_file.name
        extract = run_process(
            ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", audio_path],
            timeout=180,
            cancel_check=cancel_check,
        )
        if extract.returncode != 0:
            raise RuntimeError(f"Не удалось извлечь аудио для Whisper: {extract.stderr[-1000:]}")
        command = [whisper_bin, "--model", whisper_model, "--audio", audio_path, "--output-path", output_base, "--format", "json", "--language", str(settings.get("whisper_language", "ru")), "--max-tokens", str(settings.get("whisper_max_tokens", 4096))]
        # mlx-audio exposes Whisper's initial_prompt through gen-kwargs.  The
        # profile dictionary is passed as a hint only; it never replaces the
        # recognized audio and is therefore still auditable in the transcript.
        initial_prompt = str(settings.get("whisper_initial_prompt") or "").strip()
        if initial_prompt:
            command.extend(["--gen-kwargs", json.dumps({"initial_prompt": initial_prompt}, ensure_ascii=False)])
        def heartbeat_once() -> None:
            if job_id and heartbeat:
                heartbeat(job_id, "transcription")
            if cancel_check:
                cancel_check()

        result = run_process(
            command,
            timeout=float(settings.get("whisper_timeout_seconds", 900)),
            cancel_check=cancel_check,
            heartbeat=heartbeat_once,
        )
        transcript_file = Path(output_base + ".json")
        if result.returncode != 0 or not transcript_file.exists():
            raise RuntimeError(f"Whisper завершился с ошибкой: {result.stderr[-1500:]}")
        data = json.loads(transcript_file.read_text(encoding="utf-8"))
        if segments_out is not None:
            for item in data.get("segments") or []:
                text = str(item.get("text") or "").strip()
                start = item.get("start")
                end = item.get("end")
                if text:
                    segments_out.append({"text": text, "start_sec": start, "end_sec": end})
        return str(data.get("text") or "").strip() or None
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Whisper не запустился: {exc}") from exc
    finally:
        for path in (audio_path, output_base, (output_base + ".json") if output_base else None):
            if path:
                try: Path(path).unlink(missing_ok=True)
                except OSError: pass
