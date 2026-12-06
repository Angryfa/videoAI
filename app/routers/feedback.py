"""Routes for reviewing, correcting and exporting results."""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import Response

from app.schemas import FeedbackCreate, UUIDString
from app.logging_config import log_event


LOGGER = logging.getLogger("ai_video.feedback_api")


def _validated_interval(
    value: dict[str, Any],
    current: sqlite3.Row,
    *,
    duration_sec: Optional[float] = None,
) -> tuple[Optional[float], Optional[float]]:
    """Validate corrected evidence time bounds before writing them."""
    start = value.get("start_sec", current["start_sec"] if "start_sec" in current.keys() else None)
    end = value.get("end_sec", current["end_sec"] if "end_sec" in current.keys() else None)
    if (start is None) != (end is None):
        raise HTTPException(422, "start_sec и end_sec должны передаваться вместе.")
    if start is None:
        return None, None
    if isinstance(start, bool) or isinstance(end, bool):
        raise HTTPException(422, "Таймкоды должны быть числами.")
    try:
        start_value, end_value = float(start), float(end)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "Таймкоды должны быть числами.") from exc
    if not math.isfinite(start_value) or not math.isfinite(end_value) or start_value < 0 or end_value <= start_value:
        raise HTTPException(422, "Таймкоды должны удовлетворять 0 <= start_sec < end_sec.")
    if duration_sec is not None:
        try:
            duration_value = float(duration_sec)
        except (TypeError, ValueError):
            duration_value = None
        if duration_value is not None and math.isfinite(duration_value) and end_value > duration_value + 0.01:
            raise HTTPException(422, "end_sec не может быть позже длительности исходного видео.")
    return start_value, end_value


def _target_duration(connection: sqlite3.Connection, target_type: str, target: sqlite3.Row) -> Optional[float]:
    """Resolve the source video duration for interval corrections."""
    if target_type not in {"segment", "event"}:
        return None
    analysis_id = target["analysis_id"] if "analysis_id" in target.keys() else None
    if not analysis_id:
        return None
    row = connection.execute(
        "SELECT assets.duration_sec FROM analyses JOIN assets ON assets.id = analyses.asset_id WHERE analyses.id = ?",
        (analysis_id,),
    ).fetchone()
    return row["duration_sec"] if row else None


def _corrected_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HTTPException(422, f"Для исправления {label} нужен JSON-объект с полями результата.")
    return value


def _ensure_finite_json(value: Any, path: str = "corrected_value") -> None:
    """Reject NaN/Infinity before corrected data is persisted as JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        raise HTTPException(422, f"{path} содержит нечисловое значение.")
    if isinstance(value, dict):
        for key, child in value.items():
            _ensure_finite_json(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _ensure_finite_json(child, f"{path}[{index}]")


def _validated_score(value: Any, current: Any) -> Optional[float]:
    score = value if value is not None else (current["score"] if "score" in current.keys() else None)
    if score is None:
        return None
    if isinstance(score, bool):
        raise HTTPException(422, "Оценка события должна быть числом от 0 до 1.")
    try:
        score_value = float(score)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "Оценка события должна быть числом от 0 до 1.") from exc
    if not math.isfinite(score_value) or not 0 <= score_value <= 1:
        raise HTTPException(422, "Оценка события должна быть числом от 0 до 1.")
    return score_value


def _validate_structured_intervals(value: dict[str, Any], current: sqlite3.Row, duration_sec: Optional[float]) -> None:
    """Apply the same timeline rules to corrected structured evidence."""
    for field in ("observations", "events", "screen_text", "quotes", "interpretations", "segment_coverage"):
        items = value.get(field)
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict) and ("start_sec" in item or "end_sec" in item):
                _validated_interval(item, current, duration_sec=duration_sec)


@dataclass(frozen=True)
class FeedbackRouterDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    row_dict: Callable[[sqlite3.Row], dict[str, Any]]
    encode_cursor: Callable[[str, str], str]
    decode_cursor: Callable[[Optional[str]], Optional[tuple[str, str]]]
    ensure_queue_capacity: Callable[[], None]
    save_result_revision: Callable[[sqlite3.Connection, str, str, int, sqlite3.Row, str, Optional[str], str], None]
    current_user: Optional[Callable[[Optional[str]], dict[str, Any]]] = None
    # Capture the effective embedding/model settings when an evidence change
    # queues a rebuild.  Without this snapshot a later config edit could make
    # the queued job index the corrected result under a different contract.
    model_config: Optional[Callable[[], dict[str, Any]]] = None


def build_feedback_router(deps: FeedbackRouterDependencies) -> APIRouter:
    router = APIRouter()

    @router.get("/api/v1/results/{target_type}/{target_id}/revisions", tags=["Обратная связь"], summary="Получить историю исправлений результата")
    def list_result_revisions(target_type: str, target_id: UUIDString) -> dict[str, Any]:
        if target_type not in {"segment", "event", "answer"}:
            raise HTTPException(422, "История доступна для сегментов, событий и ответов.")
        with deps.db_factory() as connection:
            rows = connection.execute(
                "SELECT * FROM result_revisions WHERE target_type = ? AND target_id = ? ORDER BY revision DESC",
                (target_type, target_id),
            ).fetchall()
        items = []
        for row in rows:
            item = deps.row_dict(row)
            try:
                item["value"] = json.loads(item.pop("value_json"))
            except (TypeError, json.JSONDecodeError):
                item["value"] = {}
            items.append(item)
        return {"items": items, "next_cursor": None}

    @router.post("/api/v1/results/{target_type}/{target_id}/revisions/{revision}/restore", tags=["Обратная связь"], summary="Восстановить ревизию результата")
    def restore_result_revision(
        target_type: str,
        target_id: UUIDString,
        revision: int,
        expected_revision: int = Query(..., ge=1, description="Текущая ревизия результата, которую клиент видел перед восстановлением."),
    ) -> dict[str, Any]:
        if target_type not in {"segment", "event", "answer"}:
            raise HTTPException(422, "Восстановление доступно для сегментов, событий и ответов.")
        if revision < 1:
            raise HTTPException(422, "Номер ревизии должен быть положительным.")
        table = {"segment": "segments", "event": "events", "answer": "questions"}[target_type]
        timestamp = deps.now_factory()
        with deps.db_factory() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(f"SELECT * FROM {table} WHERE id = ?", (target_id,)).fetchone()
            if not current:
                raise HTTPException(404, "Результат не найден.")
            if expected_revision != current["revision"]:
                raise HTTPException(409, "REVISION_CONFLICT: результат уже изменился.")
            snapshot = connection.execute(
                "SELECT value_json FROM result_revisions WHERE target_type = ? AND target_id = ? AND revision = ?",
                (target_type, target_id, revision),
            ).fetchone()
            if not snapshot:
                raise HTTPException(404, "Ревизия не найдена.")
            try:
                value = json.loads(snapshot["value_json"])
            except (TypeError, json.JSONDecodeError):
                raise HTTPException(500, "Сохранённая ревизия повреждена.")
            next_revision = int(current["revision"] or 1) + 1
            duration_sec = _target_duration(connection, target_type, current)
            if target_type == "segment":
                _validated_interval(value, current, duration_sec=duration_sec)
                connection.execute(
                    """UPDATE segments SET start_sec = ?, end_sec = ?, text = ?, language = ?,
                       speaker_id = ?, evidence_kind = ?, source_segment_id = ?,
                       review_status = 'corrected', revision = ?, updated_at = ?
                       WHERE id = ?""",
                    (value.get("start_sec"), value.get("end_sec"), value.get("text", ""),
                     value.get("language"), value.get("speaker_id"), value.get("evidence_kind", "speech"),
                     value.get("source_segment_id"), next_revision, timestamp, target_id),
                )
            elif target_type == "event":
                _validated_interval(value, current, duration_sec=duration_sec)
                score = _validated_score(value.get("score"), current)
                connection.execute(
                    """UPDATE events SET category = ?, label = ?, start_sec = ?, end_sec = ?, score = ?,
                       evidence_kind = ?, details = ?, review_status = 'corrected', revision = ?, updated_at = ?
                       WHERE id = ?""",
                    (value.get("category", ""), value.get("label", ""), value.get("start_sec"),
                     value.get("end_sec"), score, value.get("evidence_kind", "visual"),
                     value.get("details", "{}") if isinstance(value.get("details", "{}"), str) else json.dumps(value.get("details", {}), ensure_ascii=False),
                     next_revision, timestamp, target_id),
                )
            else:
                connection.execute(
                    """UPDATE questions SET answer = ?, source_ids = ?, sources = ?, coverage = ?,
                       insufficient_evidence = ?, warnings = ?, status = ?, review_status = 'corrected',
                       revision = ?, updated_at = ?
                       WHERE id = ?""",
                    (value.get("answer"), value.get("source_ids", "[]") if isinstance(value.get("source_ids", "[]"), str) else json.dumps(value.get("source_ids", []), ensure_ascii=False),
                     value.get("sources", "[]") if isinstance(value.get("sources", "[]"), str) else json.dumps(value.get("sources", []), ensure_ascii=False),
                     value.get("coverage", "unknown"), int(bool(value.get("insufficient_evidence"))),
                     value.get("warnings", "[]") if isinstance(value.get("warnings", "[]"), str) else json.dumps(value.get("warnings", []), ensure_ascii=False),
                     value.get("status", "completed"), next_revision, timestamp, target_id),
                )
            updated = connection.execute(f"SELECT * FROM {table} WHERE id = ?", (target_id,)).fetchone()
            deps.save_result_revision(connection, target_type, target_id, next_revision, updated, "restore", None, timestamp)
        return {"target_type": target_type, "target_id": target_id, "status": "restored", "restored_from_revision": revision, "revision": next_revision}

    @router.post("/api/v1/feedback", status_code=202, tags=["Обратная связь"], summary="Подтвердить или исправить результат")
    def create_feedback(payload: FeedbackCreate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        feedback_id = str(uuid.uuid4())
        timestamp = deps.now_factory()
        actor = deps.current_user(authorization) if deps.current_user else None
        author_id = actor.get("id") if actor else None
        reindex_id: Optional[str] = None
        index_job_id: Optional[str] = None
        if payload.action in {"correct", "reject"} and payload.target_type in {"analysis", "segment", "event"}:
            deps.ensure_queue_capacity()
        with deps.db_factory() as connection:
            connection.execute("BEGIN IMMEDIATE")
            target_queries = {
                "analysis": "SELECT * FROM analyses WHERE id = ?",
                "segment": "SELECT * FROM segments WHERE id = ?",
                "event": "SELECT * FROM events WHERE id = ?",
                "answer": "SELECT * FROM questions WHERE id = ?",
            }
            target = connection.execute(target_queries[payload.target_type], (payload.target_id,)).fetchone()
            if not target:
                raise HTTPException(404, "Целевой результат не найден.")
            current_revision = int(target["revision"] or 1)
            # Preserve the exact value that was reviewed.  Export can then
            # remain immutable even when the target is corrected later.
            snapshot_json = json.dumps(dict(target), ensure_ascii=False)
            if payload.expected_revision is not None and payload.expected_revision != current_revision:
                raise HTTPException(409, "REVISION_CONFLICT: результат уже изменился.")
            if payload.action == "correct" and payload.corrected_value is None:
                raise HTTPException(422, "Для исправления нужно передать corrected_value.")
            if payload.action == "correct":
                _ensure_finite_json(payload.corrected_value)
            # Review state is part of the versioned result.  Confirm/reject
            # therefore create a new revision as well as a correction.
            next_revision = current_revision + 1
            if payload.target_type == "analysis" and payload.action == "reject":
                reindex_id = payload.target_id
            elif payload.target_type in {"segment", "event"} and payload.action in {"correct", "reject"}:
                reindex_id = target["analysis_id"]
            if payload.action == "correct":
                value = payload.corrected_value
                if payload.target_type == "analysis":
                    summary = value.get("summary", "") if isinstance(value, dict) else str(value)
                    current = connection.execute("SELECT structured_result, transcript, audio_events, warnings FROM analyses WHERE id = ?", (payload.target_id,)).fetchone()
                    structured_value = value.get("structured_result") if isinstance(value, dict) else None
                    if isinstance(structured_value, dict):
                        _validate_structured_intervals(
                            structured_value,
                            target,
                            _target_duration(connection, payload.target_type, target),
                        )
                        structured_json = json.dumps(structured_value, ensure_ascii=False)
                    else:
                        try:
                            current_structured = json.loads(current["structured_result"] or "{}")
                        except (TypeError, json.JSONDecodeError):
                            current_structured = {}
                        if not isinstance(current_structured, dict):
                            current_structured = {}
                        current_structured.update({"summary": summary, "parse_status": "user_corrected", "schema_version": 1})
                        structured_json = json.dumps(current_structured, ensure_ascii=False)
                    connection.execute("UPDATE analyses SET summary = ?, structured_result = ?, review_status = 'corrected', revision = ?, updated_at = ? WHERE id = ?", (summary, structured_json, next_revision, timestamp, payload.target_id))
                    connection.execute(
                        """INSERT INTO analysis_revisions
                           (id, analysis_id, revision, summary, structured_result, transcript, audio_events,
                            warnings, review_status, source, feedback_id, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'corrected', 'feedback', ?, ?)""",
                        (str(uuid.uuid4()), payload.target_id, next_revision, summary, structured_json,
                         current["transcript"], current["audio_events"], current["warnings"], feedback_id, timestamp),
                    )
                    reindex_id = payload.target_id
                elif payload.target_type == "segment":
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, current_revision, target, "before_correction", feedback_id, timestamp)
                    corrected = _corrected_mapping(value, "сегмента")
                    text = str(corrected.get("text", "")).strip()
                    if not text:
                        raise HTTPException(422, "Исправленный сегмент должен содержать непустой text.")
                    start, end = _validated_interval(
                        corrected, target, duration_sec=_target_duration(connection, payload.target_type, target)
                    )
                    connection.execute(
                        """UPDATE segments SET start_sec = ?, end_sec = ?, text = ?, language = ?,
                               speaker_id = ?, evidence_kind = ?, source_segment_id = NULL,
                               review_status = 'corrected', revision = ?, updated_at = ?
                               WHERE id = ?""",
                        (start, end, text, corrected.get("language", target["language"]),
                         corrected.get("speaker_id", target["speaker_id"]),
                         corrected.get("evidence_kind", target["evidence_kind"]), next_revision, timestamp, payload.target_id),
                    )
                    updated = connection.execute("SELECT * FROM segments WHERE id = ?", (payload.target_id,)).fetchone()
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, next_revision, updated, "feedback", feedback_id, timestamp)
                elif payload.target_type == "event":
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, current_revision, target, "before_correction", feedback_id, timestamp)
                    corrected = _corrected_mapping(value, "события")
                    label = str(corrected.get("label", "")).strip()
                    if not label:
                        raise HTTPException(422, "Исправленное событие должно содержать непустой label.")
                    start, end = _validated_interval(
                        corrected, target, duration_sec=_target_duration(connection, payload.target_type, target)
                    )
                    _validated_score(corrected.get("score"), target)
                    details = corrected.get("details", target["details"])
                    if not isinstance(details, str):
                        details = json.dumps(details, ensure_ascii=False)
                    connection.execute(
                        """UPDATE events SET category = ?, label = ?, start_sec = ?, end_sec = ?,
                           score = ?, evidence_kind = ?, details = ?, review_status = 'corrected',
                           revision = ?, updated_at = ? WHERE id = ?""",
                        (corrected.get("category", target["category"]), label, start, end,
                         _validated_score(corrected.get("score"), target), corrected.get("evidence_kind", target["evidence_kind"]),
                         details, next_revision, timestamp, payload.target_id),
                    )
                    updated = connection.execute("SELECT * FROM events WHERE id = ?", (payload.target_id,)).fetchone()
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, next_revision, updated, "feedback", feedback_id, timestamp)
                else:
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, current_revision, target, "before_correction", feedback_id, timestamp)
                    answer = value.get("answer", "") if isinstance(value, dict) else str(value)
                    answer = str(answer).strip()
                    if not answer:
                        raise HTTPException(422, "Исправленный ответ не должен быть пустым.")
                    connection.execute("UPDATE questions SET answer = ?, review_status = 'corrected', revision = ?, updated_at = ? WHERE id = ?", (answer, next_revision, timestamp, payload.target_id))
                    updated = connection.execute("SELECT * FROM questions WHERE id = ?", (payload.target_id,)).fetchone()
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, next_revision, updated, "feedback", feedback_id, timestamp)
            elif payload.action in {"confirm", "reject"}:
                table = {"analysis": "analyses", "segment": "segments", "event": "events", "answer": "questions"}[payload.target_type]
                review_status = "confirmed" if payload.action == "confirm" else "rejected"
                if payload.target_type == "analysis":
                    connection.execute(
                        """UPDATE analyses SET review_status = ?, revision = ?, updated_at = ? WHERE id = ?""",
                        (review_status, next_revision, timestamp, payload.target_id),
                    )
                    updated = connection.execute("SELECT * FROM analyses WHERE id = ?", (payload.target_id,)).fetchone()
                    connection.execute(
                        """INSERT OR IGNORE INTO analysis_revisions
                           (id, analysis_id, revision, summary, structured_result, transcript, audio_events,
                            warnings, review_status, source, feedback_id, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'feedback', ?, ?)""",
                        (str(uuid.uuid4()), payload.target_id, next_revision, updated["summary"],
                         updated["structured_result"], updated["transcript"], updated["audio_events"],
                         updated["warnings"], review_status, feedback_id, timestamp),
                    )
                else:
                    connection.execute(
                        f"UPDATE {table} SET review_status = ?, revision = ?, updated_at = ? WHERE id = ?",
                        (review_status, next_revision, timestamp, payload.target_id),
                    )
                    updated = connection.execute(f"SELECT * FROM {table} WHERE id = ?", (payload.target_id,)).fetchone()
                    deps.save_result_revision(
                        connection, payload.target_type, payload.target_id, next_revision,
                        updated, "feedback", feedback_id, timestamp,
                    )
            connection.execute(
                """INSERT INTO feedback
                   (id, target_type, target_id, action, corrected_value, comment,
                    created_at, status, author_id, target_revision, snapshot_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?)""",
                (feedback_id, payload.target_type, payload.target_id, payload.action,
                 json.dumps(payload.corrected_value, ensure_ascii=False) if payload.corrected_value is not None else None,
                 payload.comment, timestamp, author_id, current_revision, snapshot_json),
            )
            if reindex_id:
                # Do not let a stale semantic vector retrieve the old text
                # while the queued rebuild is waiting for the worker.
                connection.execute("DELETE FROM analysis_embeddings WHERE analysis_id = ?", (reindex_id,))
                connection.execute("DELETE FROM search_chunks WHERE analysis_id = ?", (reindex_id,))
                index_job_id = str(uuid.uuid4())
                dedupe_key = f"index:analysis:{reindex_id}"
                processing_config = deps.model_config() if deps.model_config is not None else {}
                processing_config = json.loads(
                    json.dumps(processing_config, ensure_ascii=False, default=str)
                )
                connection.execute(
                    """INSERT OR IGNORE INTO jobs
                       (id, type, dedupe_key, status, stage, progress, payload_json, attempt, created_at, updated_at)
                       VALUES (?, 'index_update', ?, 'queued', 'queued', ?, ?, 1, ?, ?)""",
                    (index_job_id, dedupe_key, json.dumps({"processed_units": 0, "total_units": 1}), json.dumps({"target_type": "analysis", "target_id": reindex_id, "processing_config": processing_config}, ensure_ascii=False), timestamp, timestamp),
                )
                index_job_id = connection.execute(
                    "SELECT id FROM jobs WHERE dedupe_key = ? AND status IN ('queued', 'running') LIMIT 1",
                    (dedupe_key,),
                ).fetchone()["id"]
        response = {"id": feedback_id, **payload.model_dump(), "author_id": author_id, "revision": next_revision, "status": "queued" if index_job_id else "completed", "created_at": timestamp}
        if index_job_id:
            response["job_id"] = index_job_id
        log_event(
            LOGGER,
            "result_reviewed",
            "Результат обработан действием обратной связи.",
            feedback_id=feedback_id,
            target_type=payload.target_type,
            target_id=payload.target_id,
            action=payload.action,
            revision=next_revision,
            index_job_id=index_job_id,
        )
        return response

    @router.get("/api/v1/feedback", tags=["Обратная связь"], summary="Получить историю обратной связи")
    def list_feedback(target_id: Optional[UUIDString] = None, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        query = "SELECT * FROM feedback"
        clauses: list[str] = []
        params: list[Any] = []
        if target_id:
            clauses.append("target_id = ?")
            params.append(target_id)
        cursor_values = deps.decode_cursor(cursor)
        if cursor_values:
            clauses.append("(created_at < ? OR (created_at = ? AND id < ?))")
            params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(limit + 1)
        with deps.db_factory() as connection:
            rows = connection.execute(query, params).fetchall()
        has_next = len(rows) > limit
        rows = rows[:limit]
        result = []
        for row in rows:
            item = deps.row_dict(row)
            if item["corrected_value"]:
                item["corrected_value"] = json.loads(item["corrected_value"])
            result.append(item)
        next_cursor = deps.encode_cursor(result[-1]["created_at"], result[-1]["id"]) if has_next and result else None
        return {"items": result, "next_cursor": next_cursor}

    @router.get("/api/v1/datasets/export", tags=["Обратная связь"], summary="Экспортировать подтверждённые примеры JSONL")
    def export_dataset() -> Response:
        with deps.db_factory() as connection:
            # A target can have several feedback records over its lifetime
            # (confirm -> reject -> correct, for example).  The dataset must
            # represent only the current decision, not every historical one.
            feedback_rows = connection.execute(
                "SELECT * FROM feedback ORDER BY created_at ASC, id ASC"
            ).fetchall()
            latest_feedback: dict[tuple[str, str], sqlite3.Row] = {}
            for feedback_row in feedback_rows:
                latest_feedback[(feedback_row["target_type"], feedback_row["target_id"])] = feedback_row
            rows = [
                row for row in latest_feedback.values()
                if row["action"] in {"confirm", "correct"}
            ]
            rows.sort(key=lambda row: (row["created_at"], row["id"]))

            def parse_json(value: Any, fallback: Any = None) -> Any:
                if value in (None, ""):
                    return fallback
                try:
                    return json.loads(value) if isinstance(value, str) else value
                except (TypeError, json.JSONDecodeError):
                    return value

            def provenance(analysis_id: Optional[str]) -> dict[str, Any]:
                if not analysis_id:
                    return {}
                source = connection.execute(
                    """SELECT analyses.id AS analysis_id, analyses.asset_id, assets.filename, assets.title
                       FROM analyses JOIN assets ON assets.id = analyses.asset_id WHERE analyses.id = ?""",
                    (analysis_id,),
                ).fetchone()
                return deps.row_dict(source) if source else {"analysis_id": analysis_id}

            lines: list[str] = []
            for row in rows:
                feedback = deps.row_dict(row)
                target_type, target_id = feedback["target_type"], feedback["target_id"]
                corrected = parse_json(feedback.get("corrected_value"))
                snapshot = parse_json(feedback.get("snapshot_json"), {})
                if not isinstance(snapshot, dict):
                    snapshot = {}
                target: Optional[sqlite3.Row] = None
                analysis_id: Optional[str] = None
                task_type, input_data, original = target_type, {}, None
                if target_type == "analysis":
                    target = connection.execute("SELECT * FROM analyses WHERE id = ?", (target_id,)).fetchone()
                    if target:
                        analysis_id, task_type = target["id"], "video_analysis"
                        input_data, original = {"asset_id": target["asset_id"]}, target["summary"]
                elif target_type == "segment":
                    target = connection.execute("SELECT * FROM segments WHERE id = ?", (target_id,)).fetchone()
                    if target:
                        analysis_id, task_type = target["analysis_id"], "transcript_segment"
                        input_data = {"start_sec": target["start_sec"], "end_sec": target["end_sec"], "language": target["language"], "speaker_id": target["speaker_id"]}
                        original = target["text"]
                elif target_type == "event":
                    target = connection.execute("SELECT * FROM events WHERE id = ?", (target_id,)).fetchone()
                    if target:
                        analysis_id, task_type = target["analysis_id"], "detected_event"
                        input_data = {"category": target["category"], "start_sec": target["start_sec"], "end_sec": target["end_sec"], "score": target["score"], "details": parse_json(target["details"], {})}
                        original = target["label"]
                elif target_type == "answer":
                    target = connection.execute("SELECT * FROM questions WHERE id = ?", (target_id,)).fetchone()
                    if target:
                        task_type = "question_answer"
                        input_data = {"question": target["question"], "source_ids": parse_json(target["source_ids"], [])}
                        original = target["answer"] or ""
                # Feedback may outlive a deleted result.  Such an item is not
                # a usable training example and must not be exported as a
                # synthetic *_missing record.
                if target is None:
                    continue
                if "review_status" in target.keys() and target["review_status"] == "rejected":
                    continue
                # The current row is used for existence/rejection checks.  For
                # the example input itself prefer the immutable pre-feedback
                # snapshot captured with this record.
                source_target: dict[str, Any] = snapshot or dict(target)
                if target_type == "analysis":
                    input_data = {"asset_id": source_target.get("asset_id", target["asset_id"])}
                    original = source_target.get("summary", target["summary"])
                elif target_type == "segment":
                    input_data = {
                        "start_sec": source_target.get("start_sec", target["start_sec"]),
                        "end_sec": source_target.get("end_sec", target["end_sec"]),
                        "language": source_target.get("language", target["language"]),
                        "speaker_id": source_target.get("speaker_id", target["speaker_id"]),
                    }
                    original = source_target.get("text", target["text"])
                elif target_type == "event":
                    input_data = {
                        "category": source_target.get("category", target["category"]),
                        "start_sec": source_target.get("start_sec", target["start_sec"]),
                        "end_sec": source_target.get("end_sec", target["end_sec"]),
                        "score": source_target.get("score", target["score"]),
                        "details": parse_json(source_target.get("details", target["details"]), {}),
                    }
                    original = source_target.get("label", target["label"])
                elif target_type == "answer":
                    input_data = {
                        "question": source_target.get("question", target["question"]),
                        "source_ids": parse_json(source_target.get("source_ids", target["source_ids"]), []),
                    }
                    original = source_target.get("answer", target["answer"]) or ""
                source = provenance(analysis_id)
                input_data.update({k: source[k] for k in ("asset_id", "filename", "title") if k in source})
                lines.append(json.dumps({
                    "example_id": feedback["id"], "task_type": task_type,
                    "target_type": target_type, "target_id": target_id,
                    "input": input_data, "answer": corrected if corrected is not None else original,
                    "source": {
                        **source,
                        "feedback_action": feedback["action"],
                        "comment": feedback["comment"],
                        "created_at": feedback["created_at"],
                        "target_revision": feedback.get("target_revision"),
                        "review_status": target["review_status"] if "review_status" in target.keys() else None,
                    },
                }, ensure_ascii=False))
        return Response("\n".join(lines) + ("\n" if lines else ""), media_type="application/jsonl")

    return router
