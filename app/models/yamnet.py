"""YAMNet audio-event adapter."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
Heartbeat = Callable[[str, str], None]


def run_yamnet_events(video_path: str, settings: dict[str, Any], job_id: Optional[str] = None, *, heartbeat: Optional[Heartbeat] = None) -> Optional[list[dict[str, Any]]]:
    python_bin = str(settings.get("yamnet_python_bin") or (ROOT / ".venv-yamnet" / "bin" / "python"))
    if not Path(python_bin).is_absolute(): python_bin = str(ROOT / python_bin)
    model_dir = Path(str(settings.get("audio_events_model") or (ROOT / "data" / "models" / "yamnet")))
    if not model_dir.is_absolute(): model_dir = ROOT / model_dir
    worker = ROOT / "app" / "workers" / "yamnet_worker.py"
    if not Path(python_bin).exists() or not worker.exists() or not model_dir.exists(): return None
    audio_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="yamnet-audio-", suffix=".wav", delete=False) as audio_file: audio_path = audio_file.name
        extract = subprocess.run(["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", audio_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
        if extract.returncode != 0: return None
        if job_id and heartbeat: heartbeat(job_id, "audio_events")
        result = subprocess.run([python_bin, str(worker), str(model_dir), audio_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=int(settings.get("yamnet_timeout_seconds", 300)))
        if result.returncode != 0:
            print(f"YAMNet завершился с ошибкой: {result.stderr[-1200:]}", flush=True); return None
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        return json.loads(lines[-1]) if lines else None
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError): return None
    finally:
        if audio_path:
            try: Path(audio_path).unlink(missing_ok=True)
            except OSError: pass
