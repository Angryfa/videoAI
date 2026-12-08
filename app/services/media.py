"""Media validation, frame extraction and evidence normalization helpers."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import subprocess
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from app.services.processes import run_process


IMAGE_TYPES = {"image/jpeg", "image/png"}
MAX_IMAGE_PIXELS = 20_000_000
VIDEO_SEGMENT_TAIL_EPSILON_SECONDS = 0.1
DbFactory = Callable[[], sqlite3.Connection]
Clock = Callable[[], str]


def configured_frame_interval(settings: Optional[dict[str, Any]] = None) -> float:
    """Return the configured interval without silently dropping frames."""
    settings = settings or {}
    return max(0.1, float(settings.get("frame_interval_seconds", 2.0)))


def effective_segment_seconds(settings: Optional[dict[str, Any]] = None) -> float:
    """Split long fragments when the configured frame budget would be exceeded.

    The specification requires shorter visual fragments rather than silently
    widening the sampling interval.  A 30-second segment sampled every 0.5 s
    with a 24-frame budget therefore becomes a 12-second segment.
    """
    settings = settings or {}
    configured = max(1.0, float(settings.get("segment_seconds", 30)))
    interval = configured_frame_interval(settings)
    max_per_segment = max(1, int(settings.get("max_frames_per_segment", 24)))
    return min(configured, interval * max_per_segment)


def video_segment_ranges(
    duration: float,
    segment_seconds: float,
    overlap_seconds: float = 0.0,
) -> list[tuple[float, float]]:
    """Return non-empty video ranges, avoiding a rounding-only tail.

    Media containers often report a duration a few milliseconds longer than
    the last seekable frame.  A naive ``while start < duration`` loop then
    submits a zero-length final fragment (for example ``600.0–600.0``).
    Ranges already covered by the preceding overlap are not emitted again.
    """
    try:
        duration_value = max(0.0, float(duration))
        segment_value = max(1.0, float(segment_seconds))
        overlap_value = max(0.0, min(float(overlap_seconds), segment_value - 0.1))
    except (TypeError, ValueError):
        return []
    if not math.isfinite(duration_value) or not math.isfinite(segment_value):
        return []

    ranges: list[tuple[float, float]] = []
    start = 0.0
    epsilon = VIDEO_SEGMENT_TAIL_EPSILON_SECONDS
    while start < duration_value - epsilon:
        remaining = duration_value - start
        if remaining <= epsilon:
            break
        end = min(start + segment_value + overlap_value, duration_value)
        if end - start <= epsilon:
            break
        ranges.append((start, end))
        if end >= duration_value - epsilon:
            break
        start += segment_value
    return ranges


def video_segment_count(duration: float, segment_seconds: float, overlap_seconds: float = 0.0) -> int:
    """Return the number of actual, non-empty ranges used for a video."""
    return max(1, len(video_segment_ranges(duration, segment_seconds, overlap_seconds)))


def frame_sampling_interval(settings: Optional[dict[str, Any]] = None) -> float:
    """Return the configured interval shared by stored frames and Qwen."""
    return configured_frame_interval(settings)


class MediaValidationError(ValueError):
    """Validation failure with the HTTP status expected by the API layer."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def safe_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).name)
    return cleaned or "upload"


def inspect_media(path: Path, media_type: str, limits: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Read media metadata and enforce the input limits from the specification."""
    limits = limits or {}
    max_video_duration = max(1.0, float(limits.get("max_video_duration_seconds", 20 * 60)))
    max_image_pixels = max(1, int(limits.get("max_image_pixels", MAX_IMAGE_PIXELS)))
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
    try:
        duration = float(duration_value) if duration_value else None
    except (TypeError, ValueError) as exc:
        raise MediaValidationError(422, "Метаданные медиа содержат некорректную длительность.") from exc
    if duration is not None and (not math.isfinite(duration) or duration < 0):
        raise MediaValidationError(422, "Метаданные медиа содержат некорректную длительность.")
    try:
        width = int(video["width"]) if video and video.get("width") else None
        height = int(video["height"]) if video and video.get("height") else None
    except (TypeError, ValueError) as exc:
        raise MediaValidationError(422, "Метаданные медиа содержат некорректные размеры.") from exc
    codec = video.get("codec_name") if video else None
    audio_codec = audio.get("codec_name") if audio else None
    warnings: list[str] = []
    if media_type.startswith("video/"):
        container_names = set(format_name.split(","))
        if not container_names.intersection({"mov", "mp4", "m4v", "3gp", "3g2", "mj2"}):
            raise MediaValidationError(422, f"Ожидался контейнер MP4/MOV, обнаружен: {format_name or 'неизвестно'}.")
        if duration is None or duration <= 0 or not width or not height:
            raise MediaValidationError(422, "У видео отсутствуют обязательные метаданные длительности или размера.")
        if duration is not None and duration > max_video_duration:
            raise MediaValidationError(422, f"Длительность видео не должна превышать {max_video_duration:g} секунд.")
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
        if width * height > max_image_pixels:
            raise MediaValidationError(422, f"Разрешение изображения не должно превышать {max_image_pixels:,} пикселей.")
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
    """Persist a deterministic timeline sample plus optional scene changes.

    Uniform frames are always present.  Scene-change frames are collected in a
    second FFmpeg pass with ``showinfo`` so their real PTS is retained rather
    than inferred from an output-file index.  Both streams are merged under
    the per-segment frame budget before stable frame IDs are written.
    """
    frame_dir = uploads_dir / "frames" / analysis_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in frame_dir.glob("frame_*.jpg"):
        old_frame.unlink(missing_ok=True)
    settings = settings or {}
    interval = frame_sampling_interval(settings)
    uniform_dir = frame_dir / ".uniform"
    scene_dir = frame_dir / ".scene"
    for temporary_dir in (uniform_dir, scene_dir):
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir, ignore_errors=True)
        temporary_dir.mkdir(parents=True, exist_ok=True)
    uniform_pattern = str(uniform_dir / "uniform_%06d.jpg")
    uniform_command = [
        "ffmpeg", "-y", "-i", video_path, "-vf",
        f"fps=1/{interval:g},scale=1024:1024:force_original_aspect_ratio=decrease",
        "-q:v", "3", uniform_pattern,
    ]
    try:
        result = run_process(uniform_command, timeout=300, cancel_check=cancel_check)
    except (OSError, subprocess.TimeoutExpired):
        shutil.rmtree(uniform_dir, ignore_errors=True)
        shutil.rmtree(scene_dir, ignore_errors=True)
        return 0
    if result.returncode != 0:
        shutil.rmtree(uniform_dir, ignore_errors=True)
        shutil.rmtree(scene_dir, ignore_errors=True)
        return 0
    candidates: list[tuple[Path, float, str]] = []
    uniform_files = sorted(uniform_dir.glob("uniform_*.jpg"))
    for frame_path in uniform_files:
        try:
            frame_number = int(frame_path.stem.rsplit("_", 1)[-1]) - 1
        except ValueError:
            frame_number = len(candidates)
        candidates.append((frame_path, max(0.0, frame_number * interval), "uniform"))

    if settings.get("enable_scene_change_frames", True):
        threshold = max(0.0, min(1.0, float(settings.get("scene_change_threshold", 0.30))))
        scene_pattern = str(scene_dir / "scene_%06d.jpg")
        # showinfo writes the selected frame PTS to stderr.  Escape the comma
        # because this command is passed directly to subprocess, not a shell.
        scene_filter = (
            f"select=gt(scene\\,{threshold:g}),showinfo,"
            "scale=1024:1024:force_original_aspect_ratio=decrease"
        )
        try:
            scene_result = run_process(
                ["ffmpeg", "-y", "-i", video_path, "-vf", scene_filter,
                 "-fps_mode", "vfr", "-q:v", "3", scene_pattern],
                timeout=300,
                cancel_check=cancel_check,
            )
        except (OSError, subprocess.TimeoutExpired):
            scene_result = None
        if scene_result is not None and scene_result.returncode == 0:
            pts_values = [
                float(match.group(1))
                for match in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", scene_result.stderr or "")
            ]
            scene_files = sorted(scene_dir.glob("scene_*.jpg"))
            for index, frame_path in enumerate(scene_files):
                # If FFmpeg did not expose a PTS, do not invent one.  The
                # uniform sample remains available and auditable.
                if index >= len(pts_values):
                    break
                timestamp_sec = max(0.0, pts_values[index])
                if any(abs(timestamp_sec - existing[1]) < max(0.1, interval * 0.25) for existing in candidates):
                    continue
                candidates.append((frame_path, timestamp_sec, "scene_change"))

    segment_seconds = max(interval, effective_segment_seconds(settings))
    max_per_segment = max(1, int(settings.get("max_frames_per_segment", 24)))
    selected_frames: list[tuple[Path, float]] = []
    segment_counts: dict[int, int] = {}
    # Uniform samples win ties; scene changes fill remaining budget slots.
    candidates.sort(key=lambda item: (item[1], 0 if item[2] == "uniform" else 1))
    for frame_path, timestamp_sec, _kind in candidates:
        segment_index = int(timestamp_sec // segment_seconds)
        if segment_counts.get(segment_index, 0) >= max_per_segment:
            continue
        segment_counts[segment_index] = segment_counts.get(segment_index, 0) + 1
        selected_frames.append((frame_path, timestamp_sec))
    for index, (source_path, timestamp_sec) in enumerate(selected_frames, start=1):
        target_path = frame_dir / f"frame_{index:06d}.jpg"
        shutil.copy2(source_path, target_path)
        selected_frames[index - 1] = (target_path, timestamp_sec)
    shutil.rmtree(uniform_dir, ignore_errors=True)
    shutil.rmtree(scene_dir, ignore_errors=True)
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
            "threshold": round(threshold, 4),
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
    "configured_frame_interval",
    "effective_segment_seconds",
    "frame_sampling_interval",
]
