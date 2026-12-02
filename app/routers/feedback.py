"""Routes for reviewing, correcting and exporting results."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from app.schemas import FeedbackCreate


@dataclass(frozen=True)
class FeedbackRouterDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    row_dict: Callable[[sqlite3.Row], dict[str, Any]]
    encode_cursor: Callable[[str, str], str]
    decode_cursor: Callable[[Optional[str]], Optional[tuple[str, str]]]
    ensure_queue_capacity: Callable[[], None]
    save_result_revision: Callable[[sqlite3.Connection, str, str, int, sqlite3.Row, str, Optional[str], str], None]


def build_feedback_router(deps: FeedbackRouterDependencies) -> APIRouter:
    router = APIRouter()

    @router.get("/api/v1/results/{target_type}/{target_id}/revisions", tags=["Обратная связь"], summary="Получить историю исправлений результата")
    def list_result_revisions(target_type: str, target_id: str) -> dict[str, Any]:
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
    def restore_result_revision(target_type: str, target_id: str, revision: int) -> dict[str, Any]:
        if target_type not in {"segment", "event", "answer"}:
            raise HTTPException(422, "Восстановление доступно для сегментов, событий и ответов.")
        if revision < 1:
            raise HTTPException(422, "Номер ревизии должен быть положительным.")
        table = {"segment": "segments", "event": "events", "answer": "questions"}[target_type]
        timestamp = deps.now_factory()
        with deps.db_factory() as connection:
            current = connection.execute(f"SELECT * FROM {table} WHERE id = ?", (target_id,)).fetchone()
            if not current:
                raise HTTPException(404, "Результат не найден.")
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
            if target_type == "segment":
                connection.execute(
                    """UPDATE segments SET start_sec = ?, end_sec = ?, text = ?, language = ?,
                       speaker_id = ?, evidence_kind = ?, review_status = 'corrected', revision = ?, updated_at = ?
                       WHERE id = ?""",
                    (value.get("start_sec"), value.get("end_sec"), value.get("text", ""),
                     value.get("language"), value.get("speaker_id"), value.get("evidence_kind", "speech"),
                     next_revision, timestamp, target_id),
                )
            elif target_type == "event":
                connection.execute(
                    """UPDATE events SET category = ?, label = ?, start_sec = ?, end_sec = ?, score = ?,
                       evidence_kind = ?, details = ?, review_status = 'corrected', revision = ?, updated_at = ?
                       WHERE id = ?""",
                    (value.get("category", ""), value.get("label", ""), value.get("start_sec"),
                     value.get("end_sec"), value.get("score"), value.get("evidence_kind", "visual"),
                     value.get("details", "{}") if isinstance(value.get("details", "{}"), str) else json.dumps(value.get("details", {}), ensure_ascii=False),
                     next_revision, timestamp, target_id),
                )
            else:
                connection.execute(
                    """UPDATE questions SET answer = ?, source_ids = ?, sources = ?, coverage = ?,
                       insufficient_evidence = ?, warnings = ?, status = ?, revision = ?, updated_at = ?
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
    def create_feedback(payload: FeedbackCreate) -> dict[str, Any]:
        feedback_id = str(uuid.uuid4())
        timestamp = deps.now_factory()
        reindex_id: Optional[str] = None
        index_job_id: Optional[str] = None
        if payload.action in {"correct", "reject"} and payload.target_type in {"analysis", "segment", "event"}:
            deps.ensure_queue_capacity()
        with deps.db_factory() as connection:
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
            if payload.expected_revision is not None and payload.expected_revision != current_revision:
                raise HTTPException(409, "REVISION_CONFLICT: результат уже изменился.")
            if payload.action == "correct" and payload.corrected_value is None:
                raise HTTPException(422, "Для исправления нужно передать corrected_value.")
            next_revision = current_revision + 1 if payload.action == "correct" else current_revision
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
                    text = value.get("text", "") if isinstance(value, dict) else str(value)
                    connection.execute("UPDATE segments SET text = ?, review_status = 'corrected', revision = ?, updated_at = ? WHERE id = ?", (text, next_revision, timestamp, payload.target_id))
                    updated = connection.execute("SELECT * FROM segments WHERE id = ?", (payload.target_id,)).fetchone()
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, next_revision, updated, "feedback", feedback_id, timestamp)
                elif payload.target_type == "event":
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, current_revision, target, "before_correction", feedback_id, timestamp)
                    label = value.get("label", "") if isinstance(value, dict) else str(value)
                    connection.execute("UPDATE events SET label = ?, review_status = 'corrected', revision = ?, updated_at = ? WHERE id = ?", (label, next_revision, timestamp, payload.target_id))
                    updated = connection.execute("SELECT * FROM events WHERE id = ?", (payload.target_id,)).fetchone()
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, next_revision, updated, "feedback", feedback_id, timestamp)
                else:
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, current_revision, target, "before_correction", feedback_id, timestamp)
                    answer = value.get("answer", "") if isinstance(value, dict) else str(value)
                    connection.execute("UPDATE questions SET answer = ?, revision = ?, updated_at = ? WHERE id = ?", (answer, next_revision, timestamp, payload.target_id))
                    updated = connection.execute("SELECT * FROM questions WHERE id = ?", (payload.target_id,)).fetchone()
                    deps.save_result_revision(connection, payload.target_type, payload.target_id, next_revision, updated, "feedback", feedback_id, timestamp)
            elif payload.action in {"confirm", "reject"}:
                table = {"analysis": "analyses", "segment": "segments", "event": "events", "answer": "questions"}[payload.target_type]
                review_status = "confirmed" if payload.action == "confirm" else "rejected"
                connection.execute(f"UPDATE {table} SET review_status = ? WHERE id = ?", (review_status, payload.target_id))
            connection.execute(
                "INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?, ?, 'completed')",
                (feedback_id, payload.target_type, payload.target_id, payload.action,
                 json.dumps(payload.corrected_value, ensure_ascii=False) if payload.corrected_value is not None else None,
                 payload.comment, timestamp),
            )
            if reindex_id:
                index_job_id = str(uuid.uuid4())
                connection.execute(
                    """INSERT INTO jobs (id, type, status, stage, progress, payload_json, attempt, created_at, updated_at)
                       VALUES (?, 'index_update', 'queued', 'queued', ?, ?, 1, ?, ?)""",
                    (index_job_id, json.dumps({"processed_units": 0, "total_units": 1}), json.dumps({"target_type": "analysis", "target_id": reindex_id}), timestamp, timestamp),
                )
        response = {"id": feedback_id, **payload.model_dump(), "revision": next_revision, "status": "queued" if index_job_id else "completed", "created_at": timestamp}
        if index_job_id:
            response["job_id"] = index_job_id
        return response

    @router.get("/api/v1/feedback", tags=["Обратная связь"], summary="Получить историю обратной связи")
    def list_feedback(target_id: Optional[str] = None, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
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
            rows = connection.execute("SELECT * FROM feedback WHERE action IN ('confirm', 'correct') ORDER BY created_at, id").fetchall()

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
                if target is None:
                    task_type, original = f"{target_type}_missing", None
                source = provenance(analysis_id)
                input_data.update({k: source[k] for k in ("asset_id", "filename", "title") if k in source})
                lines.append(json.dumps({
                    "example_id": feedback["id"], "task_type": task_type,
                    "target_type": target_type, "target_id": target_id,
                    "input": input_data, "answer": corrected if corrected is not None else original,
                    "source": {**source, "feedback_action": feedback["action"], "comment": feedback["comment"], "created_at": feedback["created_at"]},
                }, ensure_ascii=False))
        return Response("\n".join(lines) + ("\n" if lines else ""), media_type="application/jsonl")

    return router
