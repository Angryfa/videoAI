"""Background processing pipeline for one media-analysis job."""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class AnalysisDependencies:
    """Application callbacks required by the worker pipeline."""

    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    model_config: Callable[[], dict[str, Any]]
    check_cancellation: Callable[[str], None]
    update_job: Callable[..., None]
    model_heartbeat: Callable[[str, str], None]
    terminal_progress: Callable[..., tuple[str, str]]
    extract_frames: Callable[..., int]
    run_whisper: Callable[..., Optional[str]]
    run_visual: Callable[..., Optional[str]]
    parse_visual_result: Callable[[str], Optional[dict[str, Any]]]
    parse_freeform_events: Callable[[str], list[dict[str, Any]]]
    run_yamnet: Callable[..., Optional[list[dict[str, Any]]]]
    normalize_audio_events: Callable[[Optional[list[dict[str, Any]]], dict[str, Any], Optional[float]], list[dict[str, Any]]]
    reindex_analysis: Callable[[str], bool]
    cancelled_error: type[BaseException]


def process_asset(
    job_id: str,
    analysis_id: str,
    asset_id: str,
    dependencies: AnalysisDependencies,
) -> None:
    """Run the configured visual, speech and audio pipeline for one asset."""
    db = dependencies.db_factory
    now = dependencies.now_factory
    model_config = dependencies.model_config
    check_cancellation = dependencies.check_cancellation
    update_job = dependencies.update_job
    model_heartbeat = dependencies.model_heartbeat
    terminal_progress = dependencies.terminal_progress
    extract_analysis_frames = dependencies.extract_frames
    run_whisper_transcription = dependencies.run_whisper
    run_qwen_visual = dependencies.run_visual
    parse_qwen_visual_result = dependencies.parse_visual_result
    parse_freeform_events = dependencies.parse_freeform_events
    run_yamnet_events = dependencies.run_yamnet
    normalize_audio_events = dependencies.normalize_audio_events
    reindex_analysis = dependencies.reindex_analysis
    JobCancelled = dependencies.cancelled_error

    with db() as connection:
        asset = connection.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        if not asset:
            return
        analysis = connection.execute("SELECT profile_id FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        profile = None
        if analysis and analysis["profile_id"]:
            profile = connection.execute("SELECT * FROM profiles WHERE id = ?", (analysis["profile_id"],)).fetchone()
        timestamp = now()
        video_path = asset["path"]
        media_type = asset["media_type"]
        title = asset["title"]
        processing_settings = model_config()
        segment_seconds = max(1.0, float(processing_settings.get("segment_seconds", 30)))
        segment_count = max(1, math.ceil(float(asset["duration_sec"] or 0) / segment_seconds)) if media_type.startswith("video/") else 1
        total_units = 5 + segment_count
        connection.execute("UPDATE analyses SET status = 'running', updated_at = ? WHERE id = ?", (timestamp, analysis_id))
        connection.execute("UPDATE assets SET status = 'processing' WHERE id = ?", (asset_id,))
        connection.execute(
            "UPDATE jobs SET status = 'running', stage = 'validation', started_at = COALESCE(started_at, ?), updated_at = ?, progress = ? WHERE id = ? AND status = 'queued'",
            (timestamp, timestamp, json.dumps({"processed_units": 0, "total_units": total_units}), job_id),
        )
        profile_instructions = profile["instructions"] if profile else ""
        profile_categories = json.loads(profile["categories"]) if profile else []

    # The running status is committed before a potentially long model call.
    summary = f"Материал «{title}» принят. Модельный анализ пока не подключён."
    transcript = ""
    transcript_segments: list[dict[str, Any]] = []
    quote_segments: list[dict[str, Any]] = []
    audio_events: list[dict[str, Any]] = []
    visual_events: list[dict[str, Any]] = []
    structured_result: dict[str, Any] = {
        "schema_version": 1,
        "parse_status": "unavailable",
        "summary": "",
        "observations": [],
        "events": [],
        "screen_text": [],
        "topics": [],
        "quotes": [],
        "interpretations": [],
        "warnings": [],
    }
    warnings: list[str] = []
    try:
        check_cancellation(job_id)
        update_job(job_id, stage="preprocessing", processed_units=1, total_units=total_units)
        if media_type.startswith("video/"):
            extract_analysis_frames(video_path, analysis_id, model_config())
        update_job(job_id, stage="transcription", processed_units=2, total_units=total_units)
        check_cancellation(job_id)
        if settings := processing_settings:
            if media_type.startswith("video/") and settings.get("enable_transcription", True):
                transcript = run_whisper_transcription(
                    video_path,
                    job_id,
                    settings,
                    heartbeat=model_heartbeat,
                    segments_out=transcript_segments,
                ) or ""
                if not transcript:
                    warnings.append("Whisper не вернул транскрипцию или в видео нет речи.")
            update_job(job_id, stage="vision", processed_units=3, total_units=total_units)
            check_cancellation(job_id)
            visual_result = run_qwen_visual(
                video_path,
                job_id,
                profile_instructions,
                profile_categories,
                settings=settings,
                heartbeat=model_heartbeat,
                media_type=media_type,
            )
            if visual_result is not None:
                parsed_visual_result = parse_qwen_visual_result(visual_result)
                if parsed_visual_result is None:
                    structured_result = {
                        **structured_result,
                        "parse_status": "invalid",
                        "raw_text": visual_result[:20000],
                    }
                    summary = visual_result
                    # Preserve legacy free-form output as searchable visual events.
                    visual_events = parse_freeform_events(visual_result)
                    warnings.append("Qwen вернул свободный текст: структурированный результат не подтверждён схемой.")
                else:
                    structured_result = parsed_visual_result
                    summary = parsed_visual_result["summary"] or visual_result
                    for event in parsed_visual_result.get("events", []):
                        label = str(event.get("label", "")).strip()
                        start = event.get("start_sec")
                        end = event.get("end_sec")
                        if not label or start is None or end is None:
                            continue
                        visual_events.append({
                            "start_sec": float(start),
                            "end_sec": float(end),
                            "label": label,
                            "source_text": str(event.get("text") or label),
                            "category": "visual",
                            "evidence_kind": "visual",
                        })
                    for field, category, evidence_kind, label_key in (
                        ("observations", "observation", "visual", "text"),
                        ("screen_text", "screen_text", "visual", "text"),
                        ("interpretations", "interpretation", "interpretation", "text"),
                    ):
                        for item in parsed_visual_result.get(field, []):
                            label = str(item.get(label_key, "")).strip()
                            if not label:
                                continue
                            start = item.get("start_sec")
                            end = item.get("end_sec")
                            if start is not None and end is not None:
                                start, end = float(start), float(end)
                            else:
                                start, end = None, None
                            visual_events.append({
                                "start_sec": start,
                                "end_sec": end,
                                "label": label,
                                "source_text": label,
                                "category": category,
                                "evidence_kind": evidence_kind,
                                "certainty": item.get("certainty"),
                                "basis": item.get("basis"),
                            })
                    for item in parsed_visual_result.get("quotes", []):
                        text_value = str(item.get("text", "")).strip()
                        if text_value:
                            quote_segments.append({
                                "text": text_value,
                                "start_sec": item.get("start_sec"),
                                "end_sec": item.get("end_sec"),
                            })
            else:
                warnings.append("Qwen не настроен или не смог завершить запуск MLX-VLM.")
            if media_type.startswith("video/"):
                update_job(job_id, stage="audio_events", processed_units=3 + segment_count, total_units=total_units)
                check_cancellation(job_id)
                if not asset["has_audio"]:
                    warnings.append("Аудиодорожка отсутствует: звуковой анализ не применялся.")
                elif settings.get("enable_audio_events", False):
                    raw_audio_events = run_yamnet_events(video_path, settings, job_id, heartbeat=model_heartbeat) or []
                    audio_events = normalize_audio_events(raw_audio_events, settings, float(asset["duration_sec"] or 0))
                    if not audio_events:
                        warnings.append("YAMNet не обнаружил настроенных звуковых событий выше порога.")
        update_job(job_id, stage="indexing", processed_units=4 + segment_count, total_units=total_units)
        check_cancellation(job_id)
        timestamp = now()
        with db() as connection:
            connection.execute("DELETE FROM segments WHERE analysis_id = ? AND kind IN ('transcript', 'quote')", (analysis_id,))
            if transcript:
                segment_rows = transcript_segments or [{"text": transcript, "start_sec": None, "end_sec": None}]
                for segment in segment_rows:
                    connection.execute(
                        """INSERT INTO segments
                           (id, analysis_id, kind, start_sec, end_sec, text, language,
                            speaker_id, evidence_kind, created_at, updated_at)
                           VALUES (?, ?, 'transcript', ?, ?, ?, ?, NULL,
                                   'speech', ?, ?)""",
                        (
                            str(uuid.uuid4()),
                            analysis_id,
                            segment.get("start_sec"),
                            segment.get("end_sec"),
                            segment["text"],
                            str(settings.get("whisper_language", "ru")) if media_type.startswith("video/") else None,
                            timestamp,
                            timestamp,
                        ),
                    )
            for quote in quote_segments:
                connection.execute(
                    """INSERT INTO segments
                       (id, analysis_id, kind, start_sec, end_sec, text, language,
                        speaker_id, evidence_kind, created_at, updated_at)
                       VALUES (?, ?, 'quote', ?, ?, ?, ?, NULL, 'speech', ?, ?)""",
                    (
                        str(uuid.uuid4()),
                        analysis_id,
                        quote.get("start_sec"),
                        quote.get("end_sec"),
                        quote["text"],
                        str(settings.get("whisper_language", "ru")),
                        timestamp,
                        timestamp,
                    ),
                )
            connection.execute("DELETE FROM events WHERE analysis_id = ? AND evidence_kind = 'audio_event'", (analysis_id,))
            for event in audio_events:
                connection.execute(
                    """INSERT INTO events
                       (id, analysis_id, category, label, start_sec, end_sec,
                        score, evidence_kind, details, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, 'audio_event', ?, ?, ?)""",
                    (
                        str(uuid.uuid4()),
                        analysis_id,
                        str(event.get("category", "audio")),
                        str(event.get("label", "unknown")),
                        event.get("start_sec"),
                        event.get("end_sec"),
                        float(event.get("score", 0)),
                        json.dumps(event, ensure_ascii=False),
                        timestamp,
                        timestamp,
                    ),
                )
            connection.execute("DELETE FROM events WHERE analysis_id = ? AND evidence_kind IN ('visual', 'interpretation')", (analysis_id,))
            for event in visual_events:
                frame_rows = []
                if event.get("start_sec") is not None:
                    frame_rows = connection.execute(
                        """SELECT id FROM frames WHERE analysis_id = ?
                           ORDER BY ABS(timestamp_sec - ?) LIMIT 2""",
                        (analysis_id, event["start_sec"]),
                    ).fetchall()
                details = {
                    "source_text": event["source_text"],
                    "frame_ids": [row["id"] for row in frame_rows],
                }
                if event.get("certainty"):
                    details["certainty"] = event["certainty"]
                if event.get("basis"):
                    details["basis"] = event["basis"]
                connection.execute(
                    """INSERT INTO events
                       (id, analysis_id, category, label, start_sec, end_sec,
                        score, evidence_kind, details, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
                    (
                        str(uuid.uuid4()),
                        analysis_id,
                        event.get("category", "visual"),
                        event["label"],
                        event.get("start_sec"),
                        event.get("end_sec"),
                        event.get("evidence_kind", "visual"),
                        json.dumps(details, ensure_ascii=False),
                        timestamp,
                        timestamp,
                    ),
                )
            connection.execute(
                "UPDATE analyses SET status = 'running', transcript = ?, summary = ?, structured_result = ?, audio_events = ?, warnings = ?, updated_at = ? WHERE id = ?",
                (
                    transcript,
                    summary,
                    json.dumps(structured_result, ensure_ascii=False),
                    json.dumps(audio_events, ensure_ascii=False),
                    json.dumps(warnings, ensure_ascii=False),
                    timestamp,
                    analysis_id,
                ),
            )
            connection.execute(
                """INSERT INTO analysis_revisions
                   (id, analysis_id, revision, summary, structured_result, transcript, audio_events,
                    warnings, review_status, source, feedback_id, created_at)
                   VALUES (?, ?, 1, ?, ?, ?, ?, ?, 'unreviewed', 'model', NULL, ?)""",
                (
                    str(uuid.uuid4()),
                    analysis_id,
                    summary,
                    json.dumps(structured_result, ensure_ascii=False),
                    transcript,
                    json.dumps(audio_events, ensure_ascii=False),
                    json.dumps(warnings, ensure_ascii=False),
                    timestamp,
                ),
            )

        indexed = reindex_analysis(analysis_id)
        if not indexed and processing_settings.get("enable_embeddings"):
            raise RuntimeError("Индексация анализа не выполнена: embedding-модель недоступна.")
        completion_timestamp = now()
        progress_json, finished_at = terminal_progress(
            job_id,
            processed_units=total_units,
            total_units=total_units,
            terminal_stage="completed",
        )
        with db() as connection:
            connection.execute("UPDATE analyses SET status = 'completed', updated_at = ? WHERE id = ?", (completion_timestamp, analysis_id))
            connection.execute("UPDATE assets SET status = 'ready' WHERE id = ?", (asset_id,))
            connection.execute(
                "UPDATE jobs SET status = 'completed', stage = 'completed', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, finished_at, finished_at, job_id),
            )
    except JobCancelled:
        timestamp = now()
        progress_json, finished_at = terminal_progress(job_id, processed_units=0, total_units=0, terminal_stage="cancelled")
        with db() as connection:
            connection.execute("UPDATE analyses SET status = 'cancelled', updated_at = ? WHERE id = ?", (timestamp, analysis_id))
            connection.execute("UPDATE assets SET status = 'ready' WHERE id = ?", (asset_id,))
            connection.execute(
                "UPDATE jobs SET status = 'cancelled', stage = 'cancelled', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, finished_at, finished_at, job_id),
            )
    except Exception as exc:
        timestamp = now()
        error = str(exc)[:2000]
        progress_json, finished_at = terminal_progress(job_id, processed_units=0, total_units=0, terminal_stage="failed")
        with db() as connection:
            connection.execute("UPDATE analyses SET status = 'failed', warnings = ?, updated_at = ? WHERE id = ?", (json.dumps([error], ensure_ascii=False), timestamp, analysis_id))
            connection.execute("UPDATE assets SET status = 'ready' WHERE id = ?", (asset_id,))
            connection.execute(
                "UPDATE jobs SET status = 'failed', stage = 'failed', progress = ?, error = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, error, finished_at, finished_at, job_id),
            )


__all__ = ["AnalysisDependencies", "process_asset"]
