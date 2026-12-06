"""Background processing pipeline for one media-analysis job."""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from app.services.media import effective_segment_seconds, frame_sampling_interval
from app.logging_config import log_event


LOGGER = logging.getLogger("ai_video.analysis_worker")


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
    reindex_analysis: Callable[..., bool]
    cancelled_error: type[BaseException]
    # Optional text-only model callback used for a cross-modal summary.  It is
    # optional to keep small integrations/tests that only provide vision
    # usable; the application wires the Qwen question adapter here.
    run_synthesis: Optional[Callable[..., Optional[str]]] = None


def _invoke_cancelable(function: Callable[..., Any], *args: Any, cancel_check: Callable[[], None], **kwargs: Any) -> Any:
    """Call an injected callback while keeping older test adapters usable."""
    try:
        return function(*args, cancel_check=cancel_check, **kwargs)
    except TypeError as exc:
        # Progress callbacks were added after the initial worker adapter. Keep
        # older integrations and tests usable when their injected model
        # function does not accept the optional callback yet.
        if "progress" in str(exc) and "progress" in kwargs:
            legacy_kwargs = dict(kwargs)
            legacy_kwargs.pop("progress", None)
            try:
                return function(*args, cancel_check=cancel_check, **legacy_kwargs)
            except TypeError as legacy_exc:
                if "cancel_check" not in str(legacy_exc):
                    raise
                return function(*args, **legacy_kwargs)
        if "cancel_check" not in str(exc):
            raise
        return function(*args, **kwargs)


def _upsert_segments(
    connection: sqlite3.Connection,
    analysis_id: str,
    kind: str,
    values: list[dict[str, Any]],
    timestamp: str,
    language: Optional[str],
) -> None:
    """Replace a segment set while retaining IDs for matching evidence.

    Reprocessing can insert a segment at the beginning of a transcript.  An
    ordinal-only match would then move every existing ID to a different piece
    of speech.  Prefer the stable time interval and fall back to normalized
    text for shifted intervals.
    """
    segment_columns = {row[1] for row in connection.execute("PRAGMA table_info(segments)").fetchall()}
    has_source_segment_id = "source_segment_id" in segment_columns
    existing_query = (
        "SELECT id, start_sec, end_sec, text, source_segment_id FROM segments "
        "WHERE analysis_id = ? AND kind = ? ORDER BY created_at ASC, id ASC"
        if has_source_segment_id
        else
        "SELECT id, start_sec, end_sec, text FROM segments "
        "WHERE analysis_id = ? AND kind = ? ORDER BY created_at ASC, id ASC"
    )
    existing = connection.execute(existing_query, (analysis_id, kind)).fetchall()
    # An interval alone is not enough to prove identity: a rerun can keep the
    # same timestamps while recognizing different speech. Reuse an ID only
    # when the timeline key and normalized content agree.
    by_identity: dict[tuple[Any, ...], list[sqlite3.Row]] = {}
    by_text: dict[str, list[sqlite3.Row]] = {}
    for row in existing:
        by_identity.setdefault(
            (
                row["start_sec"], row["end_sec"], _normalized_text(row["text"]),
                row["source_segment_id"] if has_source_segment_id else None,
            ), []
        ).append(row)
        by_text.setdefault(_normalized_text(row["text"]), []).append(row)
    used_ids: set[str] = set()

    def take(mapping: dict[Any, list[sqlite3.Row]], key: Any) -> sqlite3.Row | None:
        for row in mapping.get(key, []):
            if row["id"] not in used_ids:
                used_ids.add(row["id"])
                return row
        return None

    kept_ids: list[str] = []
    for index, value in enumerate(values):
        normalized_value = _normalized_text(value.get("text", ""))
        row = take(
            by_identity,
            (
                value.get("start_sec"), value.get("end_sec"), normalized_value,
                value.get("source_segment_id") if has_source_segment_id else None,
            ),
        )
        if row is None:
            # Do not silently move an immutable source to a new interval.
            # Text-only matching is safe only for legacy transcript rows that
            # have no timestamps at all; a changed timed interval is a new
            # evidence item and the old ID must remain historical.
            if value.get("start_sec") is None and value.get("end_sec") is None:
                row = take(by_text, normalized_value)
        segment_id = row["id"] if row is not None else str(uuid.uuid4())
        kept_ids.append(segment_id)
        source_segment_id = value.get("source_segment_id") if has_source_segment_id else None
        fields = (
            value.get("start_sec"), value.get("end_sec"), value.get("text", ""), language,
            source_segment_id, timestamp, segment_id, analysis_id,
        )
        if row is not None:
            if has_source_segment_id:
                connection.execute(
                    """UPDATE segments SET start_sec = ?, end_sec = ?, text = ?, language = ?,
                              source_segment_id = ?, updated_at = ?
                       WHERE id = ? AND analysis_id = ?""",
                    fields,
                )
            else:
                connection.execute(
                    """UPDATE segments SET start_sec = ?, end_sec = ?, text = ?, language = ?, updated_at = ?
                       WHERE id = ? AND analysis_id = ?""",
                    (value.get("start_sec"), value.get("end_sec"), value.get("text", ""), language, timestamp, segment_id, analysis_id),
                )
        else:
            if has_source_segment_id:
                connection.execute(
                    """INSERT INTO segments
                       (id, analysis_id, kind, source_segment_id, start_sec, end_sec, text, language,
                        speaker_id, evidence_kind, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 'speech', ?, ?)""",
                    (segment_id, analysis_id, kind, source_segment_id, value.get("start_sec"), value.get("end_sec"), value.get("text", ""), language, timestamp, timestamp),
                )
            else:
                connection.execute(
                    """INSERT INTO segments
                       (id, analysis_id, kind, start_sec, end_sec, text, language,
                        speaker_id, evidence_kind, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 'speech', ?, ?)""",
                    (segment_id, analysis_id, kind, value.get("start_sec"), value.get("end_sec"), value.get("text", ""), language, timestamp, timestamp),
                )
    if kept_ids:
        placeholders = ",".join("?" for _ in kept_ids)
        connection.execute(
            f"""UPDATE segments SET review_status = 'superseded', updated_at = ?
               WHERE analysis_id = ? AND kind = ? AND id NOT IN ({placeholders})
                 AND review_status <> 'superseded'""",
            (timestamp, analysis_id, kind, *kept_ids),
        )
    else:
        connection.execute(
            """UPDATE segments SET review_status = 'superseded', updated_at = ?
               WHERE analysis_id = ? AND kind = ? AND review_status <> 'superseded'""",
            (timestamp, analysis_id, kind),
        )


def _upsert_events(
    connection: sqlite3.Connection,
    analysis_id: str,
    evidence_kind: str,
    values: list[dict[str, Any]],
    timestamp: str,
) -> None:
    """Replace one event family while retaining stable evidence IDs."""
    existing = connection.execute(
        """SELECT id, category, label, start_sec, end_sec, score, details FROM events WHERE analysis_id = ? AND evidence_kind = ?
           ORDER BY created_at ASC, id ASC""",
        (analysis_id, evidence_kind),
    ).fetchall()
    by_identity: dict[tuple[Any, Any, Any, str, Any, str], list[sqlite3.Row]] = {}
    by_label: dict[tuple[Any, str, Any, str], list[sqlite3.Row]] = {}
    for row in existing:
        normalized_details = _normalized_details(row["details"])
        by_identity.setdefault(
            (
                row["category"], row["start_sec"], row["end_sec"],
                _normalized_text(row["label"]), row["score"], normalized_details,
            ), []
        ).append(row)
        by_label.setdefault(
            (row["category"], _normalized_text(row["label"]), row["score"], normalized_details),
            [],
        ).append(row)
    used_ids: set[str] = set()

    def take(mapping: dict[Any, list[sqlite3.Row]], key: Any) -> sqlite3.Row | None:
        for row in mapping.get(key, []):
            if row["id"] not in used_ids:
                used_ids.add(row["id"])
                return row
        return None

    kept_ids: list[str] = []
    for event in values:
        category = event.get("category", "visual")
        label = event.get("label", "unknown")
        normalized_label = _normalized_text(label)
        row = take(
            by_identity,
            (
                category, event.get("start_sec"), event.get("end_sec"), normalized_label,
                event.get("score"), _normalized_details(event.get("details", "{}")),
            ),
        )
        if row is None:
            if event.get("start_sec") is None and event.get("end_sec") is None:
                row = take(
                    by_label,
                    (
                        category, normalized_label, event.get("score"),
                        _normalized_details(event.get("details", "{}")),
                    ),
                )
        event_id = row["id"] if row is not None else str(uuid.uuid4())
        kept_ids.append(event_id)
        if row is not None:
            connection.execute(
                """UPDATE events SET category = ?, label = ?, start_sec = ?, end_sec = ?,
                   score = ?, details = ?, updated_at = ? WHERE id = ? AND analysis_id = ?""",
                (
                    category, label,
                    event.get("start_sec"), event.get("end_sec"), event.get("score"),
                    event.get("details", "{}"), timestamp, event_id, analysis_id,
                ),
            )
        else:
            connection.execute(
                """INSERT INTO events
                   (id, analysis_id, category, label, start_sec, end_sec,
                    score, evidence_kind, details, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event_id, analysis_id, category, label,
                    event.get("start_sec"), event.get("end_sec"), event.get("score"), evidence_kind,
                    event.get("details", "{}"), timestamp, timestamp,
                ),
            )
    if kept_ids:
        placeholders = ",".join("?" for _ in kept_ids)
        connection.execute(
            f"""UPDATE events SET review_status = 'superseded', updated_at = ?
               WHERE analysis_id = ? AND evidence_kind = ? AND id NOT IN ({placeholders})
                 AND review_status <> 'superseded'""",
            (timestamp, analysis_id, evidence_kind, *kept_ids),
        )
    else:
        connection.execute(
            """UPDATE events SET review_status = 'superseded', updated_at = ?
               WHERE analysis_id = ? AND evidence_kind = ? AND review_status <> 'superseded'""",
            (timestamp, analysis_id, evidence_kind),
        )


def _normalized_text(value: Any) -> str:
    """Normalize text for conservative provenance checks."""
    return " ".join(str(value or "").casefold().split())


def _normalized_details(value: Any) -> str:
    """Canonicalize event details before deciding whether evidence is unchanged."""
    try:
        parsed = value if isinstance(value, (dict, list)) else json.loads(str(value or "{}"))
        return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return _normalized_text(value)


def _verify_speech_quotes(
    quotes: list[dict[str, Any]],
    transcript: str,
    transcript_segments: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Keep quotes whose text and interval come from Whisper evidence.

    The visual model may suggest a plausible quote with an unrelated
    timestamp.  When Whisper segments are available, the persisted interval
    must come from the matching segment rather than from the model suggestion.
    """
    speech_parts = [transcript]
    speech_parts.extend(str(item.get("text", "")) for item in transcript_segments)
    speech_text = _normalized_text(" ".join(speech_parts))
    verified: list[dict[str, Any]] = []
    rejected = 0
    for quote in quotes:
        text = str(quote.get("text", "")).strip()
        normalized = _normalized_text(text)
        # A one-character match is too weak to establish provenance.
        if not normalized or len(normalized) < 3 or normalized not in speech_text:
            rejected += 1
            continue
        matching_segments = [
            (index, segment)
            for index, segment in enumerate(transcript_segments)
            if normalized in _normalized_text(segment.get("text", ""))
        ]
        if transcript_segments and not matching_segments:
            rejected += 1
            continue
        if matching_segments:
            # A phrase can occur more than once.  Use the segment nearest to
            # the model's suggestion as a hint, but always persist that
            # segment's Whisper interval rather than trusting the suggestion.
            suggested_start = quote.get("start_sec")
            try:
                suggested_start_value = float(suggested_start) if suggested_start is not None else None
            except (TypeError, ValueError):
                suggested_start_value = None
            if suggested_start_value is not None:
                matching_segments.sort(
                    key=lambda pair: abs(float(pair[1].get("start_sec") or 0) - suggested_start_value)
                )
            source_segment_index, source_segment = matching_segments[0]
            start_sec = source_segment.get("start_sec")
            end_sec = source_segment.get("end_sec")
        else:
            # A plain Whisper transcript without timed segments cannot prove
            # the interval suggested by the visual model.  Never persist a
            # model-invented timestamp as speech evidence; the quote must be
            # tied to one immutable ASR segment.
            rejected += 1
            continue
        verified.append({
            "start_sec": start_sec,
            "end_sec": end_sec,
            "text": text,
            "source": "whisper",
            "evidence_kind": "speech",
            "source_segment_index": source_segment_index,
        })
    return verified, rejected


def _synthesize_multimodal_result(
    visual_result: dict[str, Any],
    transcript: str,
    transcript_segments: list[dict[str, Any]],
    audio_events: list[dict[str, Any]],
    *,
    audio_available: bool,
    audio_enabled: bool,
    summary_text: Optional[str] = None,
) -> dict[str, Any]:
    """Build a provenance-preserving synthesis result.

    ``summary_text`` is produced by a separate text-only synthesis call over
    all persisted modalities.  If that optional call is unavailable, retain a
    conservative fallback that explicitly labels speech instead of presenting
    the visual-only summary as a complete account of the recording.
    """
    result = dict(visual_result)
    visual_summary = str(result.get("summary") or "").strip()
    if summary_text and summary_text.strip():
        result["summary"] = summary_text.strip()
        synthesis_method = "qwen_multimodal_summary_v1"
    else:
        fallback_parts = [visual_summary]
        if transcript:
            fallback_parts.append("Речь в записи: " + transcript[:2000].strip())
        result["summary"] = "\n\n".join(part for part in fallback_parts if part)
        synthesis_method = "evidence_merge_fallback_v2"
    result["synthesis"] = {
        "status": "completed" if summary_text and summary_text.strip() else "partial",
        "method": synthesis_method,
        "sources": ["qwen_visual", "whisper", "yamnet"],
        "summary_source": "qwen_question" if summary_text and summary_text.strip() else "deterministic_fallback",
    }
    visual_observations = list(result.get("observations", []))
    visual_events = list(result.get("events", []))
    visual_screen_text = list(result.get("screen_text", []))
    visual_interpretations = list(result.get("interpretations", []))
    visual_count = (
        len(visual_observations)
        + len(visual_events)
        + len(visual_screen_text)
        + len(visual_interpretations)
    )
    frame_sampling = result.get("frame_sampling")
    persisted_frame_count = 0
    if isinstance(frame_sampling, dict):
        try:
            persisted_frame_count = max(0, int(frame_sampling.get("persisted_frame_count") or 0))
        except (TypeError, ValueError):
            persisted_frame_count = 0
    # A visual result can legitimately contain no structured events while
    # still having a usable summary or persisted frames.  Expose that state
    # explicitly so clients do not display a misleading "нет данных" label.
    visual_available = bool(visual_summary or visual_count or persisted_frame_count)
    result["evidence"] = {
        "visual": {
            "status": "available" if visual_available else "no_data",
            "count": visual_count,
            "frame_count": persisted_frame_count,
            "observations": list(result.get("observations", [])),
            "events": list(result.get("events", [])),
            "screen_text": list(result.get("screen_text", [])),
            "interpretations": list(result.get("interpretations", [])),
        },
        "speech": {
            "status": "available" if transcript else ("no_speech" if audio_available else "not_applicable"),
            "transcript": transcript,
            "segments": list(transcript_segments),
        },
        "audio": {
            "status": "completed" if audio_enabled and audio_available else ("not_applicable" if not audio_available else "disabled"),
            "events": list(audio_events),
        },
    }
    result["provenance"] = {
        "visual": {"provider": "qwen_visual", "count": len(result.get("observations", [])) + len(result.get("events", []))},
        "speech": {"provider": "whisper", "count": len(transcript_segments) or (1 if transcript else 0)},
        "audio": {"provider": "yamnet", "count": len(audio_events)},
    }
    return result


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
    run_qwen_synthesis = dependencies.run_synthesis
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
        analysis = connection.execute(
            "SELECT profile_id, profile_revision, processing_config, model_id, model_revision FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
        profile = None
        snapshot_error: Optional[str] = None
        if analysis and analysis["profile_id"]:
            if analysis["profile_revision"] is None:
                # Legacy rows created before profile snapshots are kept
                # runnable; new rows always contain profile_revision.
                profile = connection.execute(
                    "SELECT * FROM profiles WHERE id = ?", (analysis["profile_id"],)
                ).fetchone()
                if not profile:
                    snapshot_error = "Профиль задания не найден."
            else:
                profile = connection.execute(
                    "SELECT * FROM profile_revisions WHERE profile_id = ? AND revision = ?",
                    (analysis["profile_id"], analysis["profile_revision"]),
                ).fetchone()
                if not profile:
                    snapshot_error = "Зафиксированная версия профиля задания не найдена."
        timestamp = now()
        video_path = asset["path"]
        media_type = asset["media_type"]
        title = asset["title"]
        try:
            processing_settings = json.loads(analysis["processing_config"] or "{}") if analysis else {}
        except (TypeError, json.JSONDecodeError):
            processing_settings = {}
            snapshot_error = snapshot_error or "Снимок конфигурации задания повреждён."
        # Analyses created before snapshot support may have an empty config;
        # keep them runnable, while all new jobs persist the effective config.
        if not isinstance(processing_settings, dict) or not processing_settings:
            processing_settings = model_config()
        configured_segment_seconds = max(1.0, float(processing_settings.get("segment_seconds", 30)))
        segment_seconds = effective_segment_seconds(processing_settings)
        segment_count = max(1, math.ceil(float(asset["duration_sec"] or 0) / segment_seconds)) if media_type.startswith("video/") else 1
        visual_settings = dict(processing_settings)
        if media_type.startswith("video/"):
            effective_frame_interval = frame_sampling_interval(processing_settings)
            visual_settings["fps"] = round(1.0 / effective_frame_interval, 6)
            visual_settings["effective_frame_interval_seconds"] = effective_frame_interval
            visual_settings["effective_frame_fps"] = visual_settings["fps"]
            visual_settings["effective_video_max_frames"] = max(
                1, int(processing_settings.get("max_frames_per_segment", 24))
            )
            processing_settings["effective_frame_interval_seconds"] = effective_frame_interval
            processing_settings["effective_frame_fps"] = visual_settings["fps"]
            processing_settings["effective_video_max_frames"] = visual_settings["effective_video_max_frames"]
            processing_settings["configured_segment_seconds"] = configured_segment_seconds
            processing_settings["effective_segment_seconds"] = segment_seconds
        # validation, preprocessing, transcription, vision, audio, synthesis, indexing
        total_units = 6 + segment_count
        connection.execute("UPDATE analyses SET status = 'running', updated_at = ? WHERE id = ?", (timestamp, analysis_id))
        connection.execute(
            "UPDATE analyses SET processing_config = ? WHERE id = ?",
            (json.dumps(processing_settings, ensure_ascii=False), analysis_id),
        )
        connection.execute("UPDATE assets SET status = 'processing' WHERE id = ?", (asset_id,))
        connection.execute(
            "UPDATE jobs SET status = 'running', stage = 'validation', started_at = COALESCE(started_at, ?), updated_at = ?, progress = ? WHERE id = ? AND status = 'queued'",
            (timestamp, timestamp, json.dumps({"processed_units": 0, "total_units": total_units}), job_id),
        )
        profile_instructions = profile["instructions"] if profile else ""
        try:
            profile_categories = json.loads(profile["categories"]) if profile else []
        except (TypeError, json.JSONDecodeError) as exc:
            snapshot_error = snapshot_error or "Снимок профиля задания повреждён."
            profile_categories = []
        profile_context = ""
        if profile:
            profile_context_lines = []
            for field, label, default in (
                ("topics", "Темы профиля", []),
                ("entities", "Сущности профиля", []),
                ("term_dictionary", "Словарь терминов профиля", {}),
            ):
                raw_value = profile[field] if field in profile.keys() else None
                if not raw_value:
                    continue
                try:
                    value = json.loads(raw_value)
                except (TypeError, json.JSONDecodeError):
                    snapshot_error = snapshot_error or "Снимок профиля задания повреждён."
                    continue
                if value != default:
                    profile_context_lines.append(
                        f"{label}: {json.dumps(value, ensure_ascii=False)}"
                    )
            response_format = profile["response_format"] if "response_format" in profile.keys() else None
            if response_format:
                profile_context_lines.append(f"Формат ответа профиля: {response_format}")
            if profile_context_lines:
                profile_context = "\n".join(profile_context_lines)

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
        "scene_type": "",
        "segment_coverage": [],
        "observations": [],
        "events": [],
        "screen_text": [],
        "topics": [],
        "quotes": [],
        "interpretations": [],
        "warnings": [],
    }
    warnings: list[str] = []
    stage_results: dict[str, dict[str, Any]] = {}
    current_stage = "validation"

    def mark_stage(stage: str, status: str, code: str, message: Optional[str] = None) -> None:
        value: dict[str, Any] = {"status": status, "code": code}
        if message:
            value["message"] = message
        stage_results[stage] = value

    def terminal_units() -> tuple[int, int]:
        """Keep the last visible progress when a job is cancelled or fails."""
        with db() as progress_connection:
            progress_row = progress_connection.execute(
                "SELECT progress FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        try:
            progress = json.loads(progress_row["progress"] or "{}") if progress_row else {}
        except (TypeError, json.JSONDecodeError):
            progress = {}
        processed = progress.get("processed_units", 0)
        total = progress.get("total_units", total_units)
        try:
            processed_value = max(0, int(processed))
        except (TypeError, ValueError):
            processed_value = 0
        try:
            total_value = max(processed_value, int(total))
        except (TypeError, ValueError):
            total_value = max(processed_value, total_units)
        return processed_value, total_value

    try:
        if snapshot_error:
            raise RuntimeError(snapshot_error)
        check_cancellation(job_id)
        mark_stage("validation", "success", "validated")
        current_stage = "preprocessing"
        update_job(job_id, stage="preprocessing", processed_units=1, total_units=total_units)
        if media_type.startswith("video/"):
            frame_count = _invoke_cancelable(
                extract_analysis_frames,
                video_path,
                analysis_id,
                processing_settings,
                cancel_check=lambda: check_cancellation(job_id),
            )
            if frame_count <= 0:
                raise RuntimeError("Не удалось извлечь кадры из видео.")
            with db() as frame_connection:
                frame_rows = frame_connection.execute(
                    "SELECT path, timestamp_sec FROM frames WHERE analysis_id = ? ORDER BY timestamp_sec ASC, id ASC",
                    (analysis_id,),
                ).fetchall()
            # The visual adapter receives this manifest and sends the exact
            # persisted images to MLX-VLM.  Keeping it out of the DB snapshot
            # avoids storing machine-specific absolute paths in processing_config.
            visual_settings["frame_manifest"] = [
                {"path": str(row["path"]), "timestamp_sec": float(row["timestamp_sec"])}
                for row in frame_rows
                if row["path"] and Path(str(row["path"])).is_file()
            ]
            mark_stage("preprocessing", "success", "frames_extracted", f"Сохранено кадров: {frame_count}.")
        else:
            mark_stage("preprocessing", "success", "image_ready")
        current_stage = "transcription"
        update_job(job_id, stage="transcription", processed_units=2, total_units=total_units)
        check_cancellation(job_id)
        if settings := processing_settings:
            if media_type.startswith("video/") and settings.get("enable_transcription", True):
                if asset["has_audio"]:
                    if profile and profile["term_dictionary"]:
                        try:
                            dictionary = json.loads(profile["term_dictionary"] or "{}")
                        except (TypeError, json.JSONDecodeError):
                            dictionary = {}
                        terms: list[str] = []
                        if isinstance(dictionary, dict):
                            for key, values in dictionary.items():
                                terms.append(str(key))
                                if isinstance(values, list):
                                    terms.extend(str(value) for value in values)
                        terms = [term.strip() for term in terms if term.strip()]
                        if terms:
                            settings = dict(settings)
                            settings["whisper_initial_prompt"] = (
                                "Распознавай названия и термины точно. Возможные термины: "
                                + ", ".join(dict.fromkeys(terms))
                            )
                    transcript = _invoke_cancelable(
                        run_whisper_transcription,
                        video_path,
                        job_id,
                        settings,
                        heartbeat=model_heartbeat,
                        cancel_check=lambda: check_cancellation(job_id),
                        segments_out=transcript_segments,
                    ) or ""
                    if not transcript:
                        warnings.append("Whisper не вернул транскрипцию или в видео нет речи.")
                        mark_stage("transcription", "success", "no_speech")
                    else:
                        mark_stage("transcription", "success", "transcript_ready")
                else:
                    warnings.append("Аудиодорожка отсутствует: транскрипция не применялась.")
                    mark_stage("transcription", "not_applicable", "no_audio")
            elif media_type.startswith("video/"):
                mark_stage("transcription", "not_applicable", "disabled")
            else:
                mark_stage("transcription", "not_applicable", "not_video")
            current_stage = "vision"
            update_job(job_id, stage="vision", processed_units=3, total_units=total_units)
            check_cancellation(job_id)

            def visual_progress(completed_segments: int, total_segments: int) -> None:
                """Expose progress from the model's per-segment video loop."""
                try:
                    completed = max(0, int(completed_segments))
                except (TypeError, ValueError):
                    completed = 0
                try:
                    reported_total = max(1, int(total_segments))
                except (TypeError, ValueError):
                    reported_total = segment_count
                completed = min(completed, reported_total, segment_count)
                update_job(
                    job_id,
                    stage="vision",
                    processed_units=3 + completed,
                    total_units=total_units,
                )

            visual_result = _invoke_cancelable(
                run_qwen_visual,
                video_path,
                job_id,
                profile_instructions,
                profile_categories,
                profile_context=profile_context,
                settings=visual_settings,
                heartbeat=model_heartbeat,
                cancel_check=lambda: check_cancellation(job_id),
                progress=visual_progress,
                media_type=media_type,
            )
            if visual_result is None:
                raise RuntimeError("Визуальная модель не вернула результат.")
            parsed_visual_result = parse_qwen_visual_result(
                visual_result,
                duration_sec=float(asset["duration_sec"] or 0) if media_type.startswith("video/") else None,
                is_image=media_type.startswith("image/"),
            )
            if parsed_visual_result is None:
                structured_result["parse_status"] = "invalid"
                structured_result["parse_diagnostics"] = {
                    "reason": "json_or_timestamps_invalid",
                    "retry_count": int(visual_settings.get("visual_retries", 1)),
                    "response_excerpt": str(visual_result).strip()[-2000:],
                }
                raise RuntimeError("Визуальная модель вернула невалидный JSON или недопустимые таймкоды.")
            mark_stage("vision", "success", "visual_result_ready")
            structured_result = parsed_visual_result
            for visual_warning in parsed_visual_result.get("warnings", []):
                if visual_warning not in warnings:
                    warnings.append(visual_warning)
            if media_type.startswith("video/"):
                structured_result["frame_sampling"] = {
                    "interval_seconds": visual_settings["effective_frame_interval_seconds"],
                    "fps": visual_settings["effective_frame_fps"],
                    "max_frames_per_segment": int(settings.get("max_frames_per_segment", 24)),
                    "model_video_max_frames": int(visual_settings.get("effective_video_max_frames", 24)),
                    "input_mode": "persisted_frames" if visual_settings.get("frame_manifest") else "video_runtime_sampling",
                    "persisted_frame_count": len(visual_settings.get("frame_manifest") or []),
                    "scene_change_enabled": bool(settings.get("enable_scene_change_frames", True)),
                    "scene_change_threshold": float(settings.get("scene_change_threshold", 0.30)),
                    "configured_segment_seconds": float(processing_settings.get("configured_segment_seconds", segment_seconds)),
                    "effective_segment_seconds": float(processing_settings.get("effective_segment_seconds", segment_seconds)),
                }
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
            current_stage = "audio_events"
            if media_type.startswith("video/"):
                update_job(job_id, stage="audio_events", processed_units=3 + segment_count, total_units=total_units)
                check_cancellation(job_id)
                if not asset["has_audio"]:
                    warnings.append("Аудиодорожка отсутствует: звуковой анализ не применялся.")
                    mark_stage("audio_events", "not_applicable", "no_audio")
                elif settings.get("enable_audio_events", False):
                    raw_audio_events = _invoke_cancelable(
                        run_yamnet_events,
                        video_path,
                        settings,
                        job_id,
                        heartbeat=model_heartbeat,
                        cancel_check=lambda: check_cancellation(job_id),
                    )
                    if raw_audio_events is None:
                        raise RuntimeError("YAMNet не вернул результат звукового анализа.")
                    audio_events = normalize_audio_events(raw_audio_events, settings, float(asset["duration_sec"] or 0))
                    if not audio_events:
                        warnings.append("YAMNet не обнаружил настроенных звуковых событий выше порога.")
                        mark_stage("audio_events", "success", "no_events")
                    else:
                        mark_stage("audio_events", "success", "events_ready")
                else:
                    mark_stage("audio_events", "not_applicable", "disabled")
            else:
                mark_stage("audio_events", "not_applicable", "not_video")
        # First verify visual quote claims against Whisper intervals.  The
        # following synthesis step may then summarize all modalities, while
        # preserving each raw evidence collection and its provenance.
        verified_quotes, rejected_quotes = _verify_speech_quotes(
            quote_segments,
            transcript,
            transcript_segments,
        )
        if rejected_quotes:
            warnings.append(
                f"Неподтверждённые речевые цитаты удалены: {rejected_quotes}. "
                "Цитаты сохраняются только при точном совпадении с транскрипцией Whisper."
            )
        structured_result["quotes"] = verified_quotes
        quote_segments = verified_quotes
        update_job(job_id, stage="synthesis", processed_units=4 + segment_count, total_units=total_units)
        check_cancellation(job_id)
        synthesis_summary: Optional[str] = None
        if run_qwen_synthesis is not None and processing_settings.get("enable_summary_synthesis", True):
            visual_summary = str(structured_result.get("summary") or "").strip()

            def sample_for_coverage(values: list[str], limit: int) -> list[str]:
                """Keep beginning, middle and end when a modality is long."""
                if len(values) <= limit:
                    return values
                indexes = {0, len(values) // 2, len(values) - 1}
                for position in range(limit):
                    indexes.add(round(position * (len(values) - 1) / max(1, limit - 1)))
                ordered = sorted(indexes)
                if len(ordered) > limit:
                    ordered = ordered[: max(1, limit - 1)] + [ordered[-1]]
                return [values[index] for index in ordered]

            visual_facts = []
            for field in ("observations", "events", "screen_text", "interpretations"):
                for item in structured_result.get(field, []):
                    if not isinstance(item, dict):
                        continue
                    text_value = item.get("text") or item.get("label")
                    if text_value:
                        start = item.get("start_sec")
                        end = item.get("end_sec")
                        interval = f" ({start}–{end} сек)" if start is not None and end is not None else ""
                        visual_facts.append(f"{field}{interval}: {text_value}")
            speech_facts = sample_for_coverage([
                f"{item.get('start_sec', '?')}–{item.get('end_sec', '?')} сек: {item.get('text', '')}"
                for item in transcript_segments if item.get("text")
            ], 80)
            if not speech_facts and transcript.strip():
                speech_facts = [f"полная транскрипция: {transcript.strip()[:12000]}"]
            visual_facts = sample_for_coverage(visual_facts, 60)
            audio_facts = sample_for_coverage([
                f"{item.get('label', '')} ({item.get('score') or 0})"
                for item in audio_events if item.get("label")
            ], 60)
            synthesis_context = (
                "Визуальная сводка:\n" + visual_summary +
                "\n\nВизуальные факты:\n" + "\n".join(visual_facts) +
                "\n\nРечь по сегментам:\n" + "\n".join(speech_facts) +
                "\n\nЗвуковые события:\n" + ", ".join(audio_facts)
            )
            synthesis_question = (
                "Составь единую содержательную сводку этого видео по всем приведённым данным. "
                "Покрой начало, середину и конец записи, если такие фрагменты есть. "
                "Не смешивай речь с визуальными наблюдениями, не выдумывай факты и не "
                "упоминай внутренние названия полей. Верни только готовый текст сводки на русском языке."
            )
            try:
                synthesis_summary = _invoke_cancelable(
                    run_qwen_synthesis,
                    synthesis_question,
                    synthesis_context,
                    settings=processing_settings,
                    mode="synthesis",
                    cancel_check=lambda: check_cancellation(job_id),
                )
            except Exception as exc:
                warnings.append(f"Общая сводка не сформирована: {exc}")
        structured_result = _synthesize_multimodal_result(
            structured_result,
            transcript,
            transcript_segments,
            audio_events,
            audio_available=bool(asset["has_audio"]),
            audio_enabled=bool(processing_settings.get("enable_audio_events", False)),
            summary_text=synthesis_summary,
        )
        summary = str(structured_result.get("summary") or summary)
        mark_stage(
            "synthesis",
            "success",
            "summary_ready" if synthesis_summary else "evidence_merged_fallback",
        )
        structured_result["stage_results"] = stage_results
        current_stage = "indexing"
        update_job(job_id, stage="indexing", processed_units=5 + segment_count, total_units=total_units)
        check_cancellation(job_id)
        timestamp = now()
        with db() as connection:
            language = str(settings.get("whisper_language", "ru")) if media_type.startswith("video/") else None
            transcript_rows = transcript_segments or ([{"text": transcript, "start_sec": None, "end_sec": None}] if transcript else [])
            _upsert_segments(connection, analysis_id, "transcript", transcript_rows, timestamp, language)
            transcript_ids = connection.execute(
                """SELECT id, start_sec, end_sec, text FROM segments
                   WHERE analysis_id = ? AND kind = 'transcript'
                     AND review_status <> 'superseded'
                   ORDER BY start_sec ASC, id ASC""",
                (analysis_id,),
            ).fetchall()
            # Resolve the verifier's Whisper index to the immutable persisted
            # transcript ID. The quote interval and its exact speech source
            # now travel together through API, search and export.
            for quote in quote_segments:
                index = quote.pop("source_segment_index", None)
                if index is not None:
                    try:
                        quote["source_segment_id"] = transcript_ids[int(index)]["id"]
                    except (IndexError, TypeError, ValueError):
                        quote["source_segment_id"] = None
            _upsert_segments(connection, analysis_id, "quote", quote_segments, timestamp, language)

            audio_rows: list[dict[str, Any]] = []
            for event in audio_events:
                audio_rows.append({
                    "category": str(event.get("category", "audio")),
                    "label": str(event.get("label", "unknown")),
                    "start_sec": event.get("start_sec"),
                    "end_sec": event.get("end_sec"),
                    "score": float(event.get("score", 0)),
                    "details": json.dumps(event, ensure_ascii=False),
                })
            _upsert_events(connection, analysis_id, "audio_event", audio_rows, timestamp)

            event_groups: dict[str, list[dict[str, Any]]] = {"visual": [], "interpretation": []}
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
                evidence_kind = event.get("evidence_kind", "visual")
                event_groups.setdefault(evidence_kind, []).append({
                    "category": event.get("category", "visual"),
                    "label": event["label"],
                    "start_sec": event.get("start_sec"),
                    "end_sec": event.get("end_sec"),
                    "score": None,
                    "details": json.dumps(details, ensure_ascii=False),
                })
            for evidence_kind in ("visual", "interpretation"):
                _upsert_events(connection, analysis_id, evidence_kind, event_groups.get(evidence_kind, []), timestamp)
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
            revision_row = connection.execute(
                """SELECT analysis_revisions.id, analysis_revisions.revision,
                          analysis_revisions.source, analysis_revisions.review_status
                   FROM analysis_revisions JOIN analyses ON analyses.id = analysis_revisions.analysis_id
                   WHERE analysis_revisions.analysis_id = ? AND analysis_revisions.revision = analyses.revision""",
                (analysis_id,),
            ).fetchone()
            revision = int(revision_row["revision"]) if revision_row else 1
            if revision_row and not (revision_row["source"] == "model" and revision_row["review_status"] == "unreviewed"):
                revision = int(connection.execute(
                    "SELECT COALESCE(MAX(revision), 0) + 1 FROM analysis_revisions WHERE analysis_id = ?",
                    (analysis_id,),
                ).fetchone()[0])
            revision_values = (
                summary,
                json.dumps(structured_result, ensure_ascii=False),
                transcript,
                json.dumps(audio_events, ensure_ascii=False),
                json.dumps(warnings, ensure_ascii=False),
                timestamp,
            )
            if revision_row and revision == revision_row["revision"]:
                connection.execute(
                    """UPDATE analysis_revisions
                       SET summary = ?, structured_result = ?, transcript = ?, audio_events = ?,
                           warnings = ?, review_status = 'unreviewed', source = 'model', feedback_id = NULL,
                           created_at = ? WHERE id = ?""",
                    (*revision_values, revision_row["id"]),
                )
            else:
                connection.execute(
                    """INSERT INTO analysis_revisions
                       (id, analysis_id, revision, summary, structured_result, transcript, audio_events,
                        warnings, review_status, source, feedback_id, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'unreviewed', 'model', NULL, ?)""",
                    (str(uuid.uuid4()), analysis_id, revision, *revision_values),
                )
                connection.execute("UPDATE analyses SET revision = ? WHERE id = ?", (revision, analysis_id))

        indexed = _invoke_cancelable(
            reindex_analysis,
            analysis_id,
            settings=processing_settings,
            cancel_check=lambda: check_cancellation(job_id),
        )
        if not indexed and processing_settings.get("enable_embeddings"):
            raise RuntimeError("Индексация анализа не выполнена: embedding-модель недоступна.")
        mark_stage("indexing", "success" if indexed else "partial", "indexed" if indexed else "lexical_only")
        structured_result["stage_results"] = stage_results
        structured_json = json.dumps(structured_result, ensure_ascii=False)
        completion_timestamp = now()
        progress_json, finished_at = terminal_progress(
            job_id,
            processed_units=total_units,
            total_units=total_units,
            terminal_stage="completed",
        )
        with db() as connection:
            connection.execute(
                "UPDATE analyses SET status = 'completed', structured_result = ?, updated_at = ? WHERE id = ?",
                (structured_json, completion_timestamp, analysis_id),
            )
            connection.execute(
                "UPDATE analysis_revisions SET structured_result = ? WHERE analysis_id = ? AND revision = (SELECT revision FROM analyses WHERE id = ?)",
                (structured_json, analysis_id, analysis_id),
            )
            connection.execute("UPDATE assets SET status = 'ready' WHERE id = ?", (asset_id,))
            connection.execute(
                "UPDATE jobs SET status = 'completed', stage = 'completed', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, finished_at, finished_at, job_id),
            )
        log_event(LOGGER, "job_completed", "Анализ материала завершён.", job_id=job_id, analysis_id=analysis_id, asset_id=asset_id, job_type="analysis")
    except JobCancelled:
        timestamp = now()
        mark_stage(current_stage, "cancelled", "cancelled")
        if structured_result.get("parse_status") != "invalid":
            structured_result["parse_status"] = "partial"
        structured_result["stage_results"] = stage_results
        processed_units, progress_total = terminal_units()
        progress_json, finished_at = terminal_progress(
            job_id,
            processed_units=processed_units,
            total_units=progress_total,
            terminal_stage="cancelled",
        )
        with db() as connection:
            connection.execute(
                "UPDATE analyses SET status = 'cancelled', transcript = ?, summary = ?, structured_result = ?, audio_events = ?, warnings = ?, updated_at = ? WHERE id = ?",
                (transcript, summary, json.dumps(structured_result, ensure_ascii=False), json.dumps(audio_events, ensure_ascii=False), json.dumps(warnings, ensure_ascii=False), timestamp, analysis_id),
            )
            connection.execute("UPDATE assets SET status = 'ready' WHERE id = ?", (asset_id,))
            connection.execute(
                "UPDATE jobs SET status = 'cancelled', stage = 'cancelled', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, finished_at, finished_at, job_id),
            )
        log_event(LOGGER, "job_cancelled", "Анализ материала отменён.", job_id=job_id, analysis_id=analysis_id, asset_id=asset_id, job_type="analysis")
    except Exception as exc:
        timestamp = now()
        error = str(exc)[:2000]
        mark_stage(current_stage, "failed", "stage_failed", error)
        if error not in warnings:
            warnings.append(error)
        structured_result["parse_status"] = "partial"
        structured_result["stage_results"] = stage_results
        processed_units, progress_total = terminal_units()
        progress_json, finished_at = terminal_progress(
            job_id,
            processed_units=processed_units,
            total_units=progress_total,
            terminal_stage="failed",
        )
        with db() as connection:
            connection.execute(
                "UPDATE analyses SET status = 'failed', transcript = ?, summary = ?, structured_result = ?, audio_events = ?, warnings = ?, updated_at = ? WHERE id = ?",
                (transcript, summary, json.dumps(structured_result, ensure_ascii=False), json.dumps(audio_events, ensure_ascii=False), json.dumps(warnings, ensure_ascii=False), timestamp, analysis_id),
            )
            connection.execute("UPDATE assets SET status = 'ready' WHERE id = ?", (asset_id,))
            connection.execute(
                "UPDATE jobs SET status = 'failed', stage = 'failed', progress = ?, error = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, error, finished_at, finished_at, job_id),
            )
        log_event(LOGGER, "job_failed", "Анализ материала завершился ошибкой.", level=logging.ERROR, job_id=job_id, analysis_id=analysis_id, asset_id=asset_id, job_type="analysis", stage=current_stage, exception=error)


__all__ = ["AnalysisDependencies", "process_asset"]
