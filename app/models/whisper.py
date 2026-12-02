"""Whisper speech-to-text adapter."""

from __future__ import annotations

import subprocess
import tempfile
import time
import json
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
Heartbeat = Callable[[str, str], None]


def run_whisper_transcription(video_path: str, job_id: Optional[str], settings: dict[str, Any], *, heartbeat: Optional[Heartbeat] = None, segments_out: Optional[list[dict[str, Any]]] = None) -> Optional[str]:
    """Extract audio and transcribe it with MLX Whisper."""
    whisper_bin = str(settings.get("whisper_bin") or (ROOT / ".venv-mlx" / "bin" / "mlx_audio.stt.generate"))
    if not Path(whisper_bin).is_absolute():
        whisper_bin = str(ROOT / whisper_bin)
    whisper_model = str(settings.get("whisper_model") or "mlx-community/whisper-large-v3-turbo")
    if not Path(whisper_bin).exists():
        print("Whisper не найден: проверьте whisper_bin в config/model.json", flush=True)
        return None
    audio_path = output_base = None
    try:
        with tempfile.NamedTemporaryFile(prefix="video-audio-", suffix=".wav", delete=False) as audio_file:
            audio_path = audio_file.name
        with tempfile.NamedTemporaryFile(prefix="video-transcript-", delete=False) as output_file:
            output_base = output_file.name
        extract = subprocess.run(["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", audio_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
        if extract.returncode != 0:
            print(f"Не удалось извлечь аудио для Whisper: {extract.stderr[-1000:]}", flush=True)
            return None
        command = [whisper_bin, "--model", whisper_model, "--audio", audio_path, "--output-path", output_base, "--format", "json", "--language", str(settings.get("whisper_language", "ru")), "--max-tokens", str(settings.get("whisper_max_tokens", 4096))]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        started = time.monotonic()
        while process.poll() is None:
            if time.monotonic() - started > int(settings.get("whisper_timeout_seconds", 900)):
                process.terminate(); process.wait(timeout=10)
                print("Whisper превысил лимит времени", flush=True)
                return None
            if job_id and heartbeat:
                heartbeat(job_id, "transcription")
            time.sleep(2)
        stdout, stderr = process.communicate()
        transcript_file = Path(output_base + ".json")
        if process.returncode != 0 or not transcript_file.exists():
            print(f"Whisper завершился с ошибкой: {stderr[-1500:]}", flush=True)
            return None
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
        print(f"Whisper не запустился: {exc}", flush=True)
        return None
    finally:
        for path in (audio_path, output_base, (output_base + ".json") if output_base else None):
            if path:
                try: Path(path).unlink(missing_ok=True)
                except OSError: pass
