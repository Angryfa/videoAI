"""Media validation, frame extraction and evidence normalization helpers."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from app.services.processes import run_process


IMAGE_TYPES = {"image/jpeg", "image/png"}
MAX_IMAGE_PIXELS = 20_000_000
DbFactory = Callable[[], sqlite3.Connection]
Clock = Callable[[], str]


def frame_sampling_interval(settings: Optional[dict[str, Any]] = None) -> float:
    """Return the effective interval shared by stored frames and Qwen."""
    settings = settings or {}
    base_interval = max(0.1, float(settings.get("frame_interval_seconds", 2.0)))
    segment_seconds = max(1.0, float(settings.get("segment_seconds", 30)))
    max_per_segment = max(1, int(settings.get("max_frames_per_segment", 24)))
    # Widen the interval when necessary so extraction never silently drops
    # frames that the visual model was supposed to receive.
    return max(base_interval, segment_seconds / max_per_segment)


class MediaValidationError(ValueError):
    """Validation failure with the HTTP status expected by the API layer."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def safe_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).name)
    return cleaned or "upload"


def inspect_media(path: Path, media_type: str) -> dict[str, Any]:
    """Read media metadata and enforce the input limits from the specification."""
    command = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    try:
        result = run_process(command, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MediaValidationError(503, "Не удалось проверить медиафайл через ffprobe.") from exc
    if result.returncode != 0:
        raise MediaValidationError(422, "Файл повреждён или не поддерживается ffprobe.")
    try:
        metadata = json.loads(result.stdout)
    except ValueError as exc:
        raise MediaValidationError(422, "Не удалось прочитать технические метаданные файла.") from exc

    streams = metadata.get("streams", [])
    format_name = str(metadata.get("format", {}).get("format_name") or "")
    video = next((item for item in streams if item.get("codec_type") == "video"), None)
    audio = next((item for item in streams if item.get("codec_type") == "audio"), None)
    if media_type.startswith("video/") and not video:
        raise MediaValidationError(422, "В файле не найдена видеодорожка.")
    if media_type in IMAGE_TYPES and not video:
        raise MediaValidationError(422, "В файле не найдена графическая дорожка.")
    duration_value = (video or {}).get("duration") or metadata.get("format", {}).get("duration")
    duration = float(duration_value) if duration_value else None
    width = int(video["width"]) if video and video.get("width") else None
    height = int(video["height"]) if video and video.get("height") else None
    codec = video.get("codec_name") if video else None
    audio_codec = audio.get("codec_name") if audio else None
    warnings: list[str] = []
    if media_type.startswith("video/"):
        container_names = set(format_name.split(","))
        if not container_names.intersection({"mov", "mp4", "m4v", "3gp", "3g2", "mj2"}):
            raise MediaValidationError(422, f"Ожидался контейнер MP4/MOV, обнаружен: {format_name or 'неизвестно'}.")
        if duration is None or duration <= 0 or not width or not height:
            raise MediaValidationError(422, "У видео отсутствуют обязательные метаданные длительности или размера.")
        if duration is not None and duration > 20 * 60:
            raise MediaValidationError(422, "Длительность видео не должна превышать 20 минут.")
        if width and height and (max(width, height) > 1920 or min(width, height) > 1080):
            raise MediaValidationError(422, "Разрешение видео не должно превышать 1920×1080 (или 1080×1920 для вертикального видео).")
        if codec != "h264":
            raise MediaValidationError(422, f"Поддерживается видеокодек H.264, обнаружен: {codec or 'неизвестно'}.")
        if audio_codec and audio_codec != "aac":
            warnings.append(f"Аудиокодек {audio_codec} отличается от рекомендуемого AAC.")
        if not audio:
            warnings.append("Аудиодорожка отсутствует.")
    elif media_type in IMAGE_TYPES:
        expected_codec = "mjpeg" if media_type == "image/jpeg" else "png"
        if codec != expected_codec:
            raise MediaValidationError(422, f"Ожидалось изображение {media_type}, обнаружен кодек: {codec or 'неизвестно'}.")
        if not width or not height:
            raise MediaValidationError(422, "У изображения отсутствуют обязательные размеры.")
        if width * height > MAX_IMAGE_PIXELS:
            raise MediaValidationError(422, "Разрешение изображения не должно превышать 20 мегапикселей.")
    return {
        "duration_sec": duration,
        "width": width,
        "height": height,
        "video_codec": codec,
        "audio_codec": audio_codec,
        "has_audio": bool(audio),
        "technical_warnings": warnings,
    }


def extract_analysis_frames(
    video_path: str,
    analysis_id: str,
    settings: Optional[dict[str, Any]] = None,
    *,
    uploads_dir: Path,
    db_factory: DbFactory,
    now_factory: Clock,
    cancel_check: Optional[Callable[[], None]] = None,
) -> int:
    """Persist one normalized JPEG frame every configured interval."""
    frame_dir = uploads_dir / "frames" / analysis_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in frame_dir.glob("frame_*.jpg"):
        old_frame.unlink(missing_ok=True)
    pattern = str(frame_dir / "frame_%06d.jpg")
    settings = settings or {}
    interval = frame_sampling_interval(settings)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vf",
        f"fps=1/{interval:g},scale=1024:1024:force_original_aspect_ratio=decrease",
        "-q:v",
        "3",
        pattern,
    ]
    try:
        result = run_process(command, timeout=300, cancel_check=cancel_check)
    except (OSError, subprocess.TimeoutExpired):
        return 0
    if result.returncode != 0:
        return 0
    frame_files = sorted(frame_dir.glob("frame_*.jpg"))
    segment_seconds = max(interval, float(settings.get("segment_seconds", 30)))
    max_per_segment = max(1, int(settings.get("max_frames_per_segment", 24)))
    selected_frames: list[tuple[Path, float]] = []
    segment_counts: dict[int, int] = {}
    for frame_path in frame_files:
        try:
            frame_number = int(frame_path.stem.rsplit("_", 1)[-1]) - 1
        except ValueError:
            frame_number = len(selected_frames)
        timestamp_sec = max(0.0, frame_number * interval)
        segment_index = int(timestamp_sec // segment_seconds)
        if segment_counts.get(segment_index, 0) >= max_per_segment:
            frame_path.unlink(missing_ok=True)
            continue
        segment_counts[segment_index] = segment_counts.get(segment_index, 0) + 1
        selected_frames.append((frame_path, timestamp_sec))
    timestamp = now_factory()
    with db_factory() as connection:
        # Reuse the slot's existing identifier on a retry.  Events refer to
        # frame IDs, so replacing every row with fresh UUIDs would invalidate
        # links even when the extracted frame is identical.
        existing = connection.execute(
            "SELECT id FROM frames WHERE analysis_id = ? ORDER BY timestamp_sec ASC, id ASC",
            (analysis_id,),
        ).fetchall()
        kept_ids: list[str] = []
        for index, (frame_path, timestamp_sec) in enumerate(selected_frames):
            digest = hashlib.sha256(frame_path.read_bytes()).hexdigest()
            frame_id = existing[index]["id"] if index < len(existing) else str(uuid.uuid4())
            kept_ids.append(frame_id)
            if index < len(existing):
                connection.execute(
                    """UPDATE frames SET timestamp_sec = ?, path = ?, sha256 = ?, created_at = ?
                       WHERE id = ? AND analysis_id = ?""",
                    (timestamp_sec, str(frame_path), digest, timestamp, frame_id, analysis_id),
                )
            else:
                connection.execute(
                    """INSERT INTO frames
                       (id, analysis_id, timestamp_sec, path, sha256, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (frame_id, analysis_id, timestamp_sec, str(frame_path), digest, timestamp),
                )
        if kept_ids:
            placeholders = ",".join("?" for _ in kept_ids)
            connection.execute(
                f"DELETE FROM frames WHERE analysis_id = ? AND id NOT IN ({placeholders})",
                (analysis_id, *kept_ids),
            )
        else:
            connection.execute("DELETE FROM frames WHERE analysis_id = ?", (analysis_id,))
    return len(selected_frames)


def _timecode_seconds(value: str) -> float:
    value = value.strip().replace(",", ".")
    if ":" in value:
        minutes, seconds = value.split(":", 1)
        return float(minutes) * 60 + float(seconds)
    return float(value)


def parse_visual_events(summary: str) -> list[dict[str, Any]]:
    """Extract explicit time ranges from model text without inventing timestamps."""
    pattern = re.compile(
        r"(?P<start>\d{1,2}:\d{2}(?:[.,]\d+)?|\d+(?:[.,]\d+)?)\s*"
        r"(?:-|–|—|до)\s*"
        r"(?P<end>\d{1,2}:\d{2}(?:[.,]\d+)?|\d+(?:[.,]\d+)?)\s*"
        r"(?:сек(?:унд)?(?:ы)?|с)?",
        re.IGNORECASE,
    )
    events: list[dict[str, Any]] = []
    for line in summary.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        start = _timecode_seconds(match.group("start"))
        end = _timecode_seconds(match.group("end"))
        if end <= start:
            continue
        label = line[match.end():].strip(" :-–—*\t")
        label = re.sub(r"^\d+[.)]\s*", "", label).strip()
        if label:
            events.append({"start_sec": start, "end_sec": end, "label": label, "source_text": line.strip()})
    return events


def normalize_audio_events(events: Optional[list[dict[str, Any]]], settings: dict[str, Any], duration: Optional[float]) -> list[dict[str, Any]]:
    """Keep configured sound categories above the configured threshold."""
    if not isinstance(events, list):
        return []
    allowed = {str(value).strip().lower() for value in settings.get("audio_event_categories", ["music", "laughter", "shout"])}
    threshold = max(0.0, min(1.0, float(settings.get("audio_event_min_score", 0.05))))
    result: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        label = str(event.get("label", "")).strip()
        normalized = label.lower()
        if "music" in normalized or "musical" in normalized or "instrument" in normalized:
            category = "music"
        elif "laugh" in normalized:
            category = "laughter"
        elif "shout" in normalized or "scream" in normalized or "yell" in normalized:
            category = "shout"
        else:
            continue
        try:
            score = float(event.get("score", 0.0))
            start = float(event.get("start_sec"))
            end = float(event.get("end_sec"))
        except (TypeError, ValueError):
            continue
        if category not in allowed or score < threshold or end <= start:
            continue
        if duration is not None:
            start = max(0.0, min(start, duration))
            end = max(0.0, min(end, duration))
        if end <= start:
            continue
        result.append({
            "category": category,
            "label": label,
            "score": round(score, 4),
            "start_sec": round(start, 2),
            "end_sec": round(end, 2),
        })
    # Keep the complete time line.  Pagination belongs to the API readers;
    # truncating here silently discards late audio evidence from long videos.
    return sorted(result, key=lambda item: (item["start_sec"], item["end_sec"], item["label"]))


__all__ = [
    "extract_analysis_frames",
    "inspect_media",
    "MediaValidationError",
    "normalize_audio_events",
    "parse_visual_events",
    "safe_name",
    "frame_sampling_interval",
]
