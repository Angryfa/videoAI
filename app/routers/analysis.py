"""Routes for analysis jobs, results and structured evidence."""

from __future__ import annotations

import json
import math
import mimetypes
import sqlite3
import uuid
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import FileResponse

from app.schemas import AnalysisCreate, UUIDString
from app.services.media import effective_segment_seconds
from app.logging_config import log_event


LOGGER = logging.getLogger("ai_video.analysis_api")


@dataclass(frozen=True)
class AnalysisRouterDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    row_dict: Callable[[sqlite3.Row], dict[str, Any]]
    encode_cursor: Callable[[str, str], str]
    decode_cursor: Callable[[Optional[str]], Optional[tuple[str, str]]]
    require_idempotency_key: Callable[[str], str]
    idempotency_hash: Callable[[Any], str]
    cached_idempotent_response: Callable[[Optional[str], str, str], Optional[dict[str, Any]]]
    store_idempotent_response: Callable[[Optional[str], str, str, dict[str, Any]], None]
    release_idempotent_response: Callable[[Optional[str], str, str], None]
    ensure_queue_capacity: Callable[[], None]
    model_config: Callable[[], dict[str, Any]]
    model_config_revision: Callable[[dict[str, Any]], str]
    reindex_analysis: Callable[[str], None]
    upload_dir: Path
    model_config_fingerprint: Optional[Callable[[dict[str, Any]], str]] = None


def build_analysis_router(deps: AnalysisRouterDependencies) -> APIRouter:
    router = APIRouter()

    @router.post("/api/v1/analyses", status_code=202, tags=["Анализ"], summary="Запустить новую версию анализа", responses={429: {"description": "Очередь заданий заполнена"}})
    def create_analysis(payload: AnalysisCreate, idempotency_key: str = Header(..., alias="Idempotency-Key")) -> dict[str, Any]:
        idempotency_key = deps.require_idempotency_key(idempotency_key)
        request_hash = deps.idempotency_hash(payload.model_dump())
        cached = deps.cached_idempotent_response(idempotency_key, "/api/v1/analyses", request_hash)
        if cached is not None:
            return cached
        try:
            deps.ensure_queue_capacity()
            timestamp = deps.now_factory()
            analysis_id = str(uuid.uuid4())
            job_id = str(uuid.uuid4())
            settings = deps.model_config()
            profile_revision = None
            with deps.db_factory() as connection:
                asset = connection.execute(
                    "SELECT id, streamer_id, media_type, duration_sec FROM assets WHERE id = ?",
                    (payload.asset_id,),
                ).fetchone()
                if not asset:
                    raise HTTPException(404, "Материал не найден.")
                if payload.profile_id:
                    profile = connection.execute("SELECT streamer_id, revision FROM profiles WHERE id = ?", (payload.profile_id,)).fetchone()
                    if not profile:
                        raise HTTPException(404, "Профиль анализа не найден.")
                    if profile["streamer_id"] and profile["streamer_id"] != asset["streamer_id"]:
                        raise HTTPException(422, "Профиль анализа принадлежит другому стримеру.")
                    profile_revision = profile["revision"]
                segment_seconds = effective_segment_seconds(settings)
                segment_count = (
                    max(1, int(math.ceil(float(asset["duration_sec"] or 0) / segment_seconds)))
                    if str(asset["media_type"] or "").startswith("video/")
                    else 1
                )
                total_units = 6 + segment_count
                connection.execute(
                    """INSERT INTO analyses
                       (id, asset_id, profile_id, model_id, model_revision, model_config_revision, profile_revision,
                        processing_config, status, transcript, summary, warnings, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', '', '', '[]', ?, ?)""",
                    (analysis_id, payload.asset_id, payload.profile_id, settings.get("model"),
                     str(settings.get("model_revision") or deps.model_config_revision(settings)),
                     deps.model_config_fingerprint(settings) if deps.model_config_fingerprint else None,
                     profile_revision,
                     json.dumps(settings, ensure_ascii=False, sort_keys=True), timestamp, timestamp),
                )
                connection.execute(
                    """INSERT INTO jobs (id, type, analysis_id, dedupe_key, status, stage, progress, attempt, created_at, updated_at)
                       VALUES (?, 'analysis', ?, ?, 'queued', 'queued', ?, 1, ?, ?)""",
                    (job_id, analysis_id, f"analysis:{analysis_id}", json.dumps({"processed_units": 0, "total_units": total_units}), timestamp, timestamp),
                )
            response = {
                "analysis_id": analysis_id,
                "job_id": job_id,
                "status": "queued",
                "profile_id": payload.profile_id,
                "profile_revision": profile_revision,
                "model_id": settings.get("model"),
                "model_revision": str(settings.get("model_revision") or deps.model_config_revision(settings)),
                "model_config_revision": deps.model_config_fingerprint(settings) if deps.model_config_fingerprint else None,
                "processing_config": settings,
            }
            deps.store_idempotent_response(idempotency_key, "/api/v1/analyses", request_hash, response)
            log_event(
                LOGGER,
                "job_queued",
                "Задание анализа поставлено в очередь.",
                job_id=job_id,
                analysis_id=analysis_id,
                asset_id=payload.asset_id,
                profile_id=payload.profile_id,
                job_type="analysis",
            )
            return response
        except Exception:
            deps.release_idempotent_response(idempotency_key, "/api/v1/analyses", request_hash)
            raise

    def job_payload(row: sqlite3.Row) -> dict[str, Any]:
        item = deps.row_dict(row)
        item["progress"] = json.loads(item.get("progress") or "{}")
        return item

    @router.get("/api/v1/jobs", tags=["Анализ"], summary="Получить список заданий")
    def list_jobs(status: Optional[str] = None, job_type: Optional[str] = Query(None, alias="type"), limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        if job_type and job_type not in {"analysis", "question", "index_update"}:
            raise HTTPException(422, "Параметр type должен быть analysis, question или index_update.")
        query = """SELECT jobs.*, assets.title, assets.filename, analyses.asset_id,
                          analyses.review_status, questions.question
                   FROM jobs LEFT JOIN analyses ON analyses.id = jobs.analysis_id
                   LEFT JOIN assets ON assets.id = analyses.asset_id
                   LEFT JOIN questions ON questions.id = jobs.question_id"""
        filters: list[str] = []
        params: tuple[Any, ...] = ()
        if status:
            filters.append("jobs.status = ?")
            params = (*params, status)
        if job_type:
            filters.append("jobs.type = ?")
            params = (*params, job_type)
        if filters:
            query += " WHERE " + " AND ".join(filters)
        cursor_values = deps.decode_cursor(cursor)
        if cursor_values:
            query += " AND " if filters else " WHERE "
            query += "(jobs.created_at < ? OR (jobs.created_at = ? AND jobs.id < ?))"
            params = (*params, cursor_values[0], cursor_values[0], cursor_values[1])
        query += " ORDER BY jobs.created_at DESC, jobs.id DESC LIMIT ?"
        with deps.db_factory() as connection:
            rows = connection.execute(query, (*params, limit + 1)).fetchall()
        has_next = len(rows) > limit
        rows = rows[:limit]
        items = [job_payload(row) for row in rows]
        next_cursor = deps.encode_cursor(items[-1]["created_at"], items[-1]["id"]) if has_next and items else None
        return {"items": items, "next_cursor": next_cursor}

    @router.get("/api/v1/jobs/{job_id}", tags=["Анализ"], summary="Получить состояние задания")
    def get_job(job_id: UUIDString) -> dict[str, Any]:
        with deps.db_factory() as connection:
            row = connection.execute(
                """SELECT jobs.*, assets.title, assets.filename, analyses.asset_id,
                          analyses.review_status, questions.question
                   FROM jobs LEFT JOIN analyses ON analyses.id = jobs.analysis_id
                   LEFT JOIN assets ON assets.id = analyses.asset_id
                   LEFT JOIN questions ON questions.id = jobs.question_id
                   WHERE jobs.id = ?""",
                (job_id,),
            ).fetchone()
        if not row:
            raise HTTPException(404, "Задание не найдено.")
        return job_payload(row)

    @router.post("/api/v1/jobs/{job_id}/cancel", status_code=202, tags=["Анализ"], summary="Отменить задание")
    def cancel_job(job_id: UUIDString) -> dict[str, Any]:
        timestamp = deps.now_factory()
        with deps.db_factory() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Задание не найдено.")
            if row["status"] not in {"queued", "running"}:
                raise HTTPException(409, "Отменить можно только задание в очереди или выполняющееся задание.")
            if row["status"] == "running":
                connection.execute("UPDATE jobs SET cancel_requested = 1, stage = 'cancellation_requested', updated_at = ? WHERE id = ?", (timestamp, job_id))
                log_event(LOGGER, "job_cancel_requested", "Запрошена отмена выполняющегося задания.", job_id=job_id, job_type=row["type"])
                return {"job_id": job_id, "status": "running", "cancel_requested": True}
            connection.execute("UPDATE jobs SET status = 'cancelled', stage = 'cancelled', finished_at = ?, updated_at = ? WHERE id = ?", (timestamp, timestamp, job_id))
            if row["analysis_id"]:
                connection.execute("UPDATE analyses SET status = 'cancelled', updated_at = ? WHERE id = ?", (timestamp, row["analysis_id"]))
            if row["question_id"]:
                connection.execute("UPDATE questions SET status = 'cancelled', updated_at = ? WHERE id = ?", (timestamp, row["question_id"]))
        log_event(LOGGER, "job_cancelled", "Задание отменено до запуска worker-ом.", job_id=job_id, job_type=row["type"])
        return {"job_id": job_id, "status": "cancelled", "cancel_requested": False}

    @router.post("/api/v1/jobs/{job_id}/retry", status_code=202, tags=["Анализ"], summary="Повторить ошибочное задание")
    def retry_job(job_id: UUIDString) -> dict[str, Any]:
        timestamp = deps.now_factory()
        with deps.db_factory() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Задание не найдено.")
            if row["status"] not in {"failed", "cancelled"}:
                raise HTTPException(409, "Повторить можно только ошибочное или отменённое задание.")
            if row["analysis_id"]:
                resource_key = f"analysis:{row['analysis_id']}"
                analysis = connection.execute(
                    "SELECT review_status FROM analyses WHERE id = ?", (row["analysis_id"],)
                ).fetchone()
                if analysis and analysis["review_status"] in {"confirmed", "corrected"}:
                    raise HTTPException(409, "Подтверждённый результат нельзя перезаписывать повторной обработкой.")
            elif row["question_id"]:
                resource_key = f"question:{row['question_id']}"
            elif row["type"] == "index_update":
                try:
                    index_payload = json.loads(row["payload_json"] or "{}")
                except (TypeError, json.JSONDecodeError):
                    index_payload = {}
                target_type = str(index_payload.get("target_type") or "")
                target_id = str(index_payload.get("target_id") or "")
                resource_key = row["dedupe_key"] or (
                    f"index:{target_type}:{target_id}" if target_type and target_id else None
                )
            else:
                resource_key = None
            if resource_key:
                active = connection.execute(
                    """SELECT id, status FROM jobs
                       WHERE dedupe_key = ? AND status IN ('queued', 'running')
                       ORDER BY created_at ASC, id ASC LIMIT 1""",
                    (resource_key,),
                ).fetchone()
                if active:
                    return {
                        "job_id": active["id"],
                        "analysis_id": row["analysis_id"],
                        "question_id": row["question_id"],
                        "status": active["status"],
                        "deduplicated": True,
                    }
        # Do not let a retry bypass the same queue limit as a new task.
        deps.ensure_queue_capacity()
        new_job_id = str(uuid.uuid4())
        with deps.db_factory() as connection:
            # Re-read after the capacity check: another request may have
            # queued a retry in the meantime.
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row or row["status"] not in {"failed", "cancelled"}:
                raise HTTPException(409, "Это задание уже повторно поставлено в очередь.")
            if row["analysis_id"]:
                resource_key = f"analysis:{row['analysis_id']}"
            elif row["question_id"]:
                resource_key = f"question:{row['question_id']}"
            elif row["type"] == "index_update":
                try:
                    index_payload = json.loads(row["payload_json"] or "{}")
                except (TypeError, json.JSONDecodeError):
                    index_payload = {}
                target_type = str(index_payload.get("target_type") or "")
                target_id = str(index_payload.get("target_id") or "")
                resource_key = row["dedupe_key"] or (
                    f"index:{target_type}:{target_id}" if target_type and target_id else None
                )
            else:
                resource_key = None
            if resource_key:
                active = connection.execute(
                    "SELECT id, status FROM jobs WHERE dedupe_key = ? AND status IN ('queued', 'running') LIMIT 1",
                    (resource_key,),
                ).fetchone()
                if active:
                    return {"job_id": active["id"], "analysis_id": row["analysis_id"], "question_id": row["question_id"], "status": active["status"], "deduplicated": True}
            if row["analysis_id"]:
                connection.execute(
                    "UPDATE analyses SET status = 'queued', summary = '', structured_result = '{}', warnings = '[]', updated_at = ? WHERE id = ?",
                    (timestamp, row["analysis_id"]),
                )
            elif row["question_id"]:
                connection.execute(
                    "UPDATE questions SET status = 'queued', answer = NULL, updated_at = ? WHERE id = ?",
                    (timestamp, row["question_id"]),
                )
            elif row["type"] != "index_update":
                raise HTTPException(422, "У этого задания нет связанного ресурса.")
            try:
                connection.execute(
                    """INSERT INTO jobs
                       (id, type, analysis_id, question_id, payload_json, dedupe_key, status, stage, progress, attempt, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, 'queued', 'queued', ?, ?, ?, ?)""",
                    (new_job_id, row["type"], row["analysis_id"], row["question_id"], row["payload_json"] or "{}", resource_key, json.dumps({"processed_units": 0, "total_units": 1}), row["attempt"] + 1, timestamp, timestamp),
                )
            except sqlite3.IntegrityError:
                # The partial unique index closes the last race between the
                # second read and this INSERT.  Return the winner's job
                # instead of exposing a 500 to a duplicate retry request.
                if resource_key:
                    active = connection.execute(
                        "SELECT id, status FROM jobs WHERE dedupe_key = ? AND status IN ('queued', 'running') LIMIT 1",
                        (resource_key,),
                    ).fetchone()
                    if active:
                        return {"job_id": active["id"], "analysis_id": row["analysis_id"], "question_id": row["question_id"], "status": active["status"], "deduplicated": True}
                raise
        log_event(
            LOGGER,
            "job_retry_queued",
            "Задание повторно поставлено в очередь.",
            job_id=new_job_id,
            previous_job_id=job_id,
            analysis_id=row["analysis_id"],
            question_id=row["question_id"],
            job_type=row["type"],
        )
        return {"job_id": new_job_id, "analysis_id": row["analysis_id"], "question_id": row["question_id"], "status": "queued"}

    @router.get("/api/v1/analyses", tags=["Анализ"], summary="Получить список заданий анализа")
    def list_analyses(limit: int = 20, cursor: Optional[str] = None, status: Optional[str] = None, streamer_id: Optional[UUIDString] = None) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        conditions: list[str] = []
        params: list[Any] = []
        if status:
            conditions.append("analyses.status = ?")
            params.append(status)
        if streamer_id:
            conditions.append("assets.streamer_id = ?")
            params.append(streamer_id)
        cursor_values = deps.decode_cursor(cursor)
        if cursor_values:
            conditions.append("(analyses.created_at < ? OR (analyses.created_at = ? AND analyses.id < ?))")
            params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with deps.db_factory() as connection:
            rows = connection.execute(
                """SELECT analyses.id, analyses.asset_id, analyses.status, analyses.summary,
                          analyses.review_status,
                          analyses.warnings, analyses.created_at, analyses.updated_at,
                          assets.title, assets.filename, jobs.id AS job_id, jobs.stage,
                          jobs.progress, jobs.error
                   FROM analyses JOIN assets ON assets.id = analyses.asset_id
                   LEFT JOIN jobs ON jobs.analysis_id = analyses.id AND jobs.id = (
                       SELECT j2.id FROM jobs j2 WHERE j2.analysis_id = analyses.id ORDER BY j2.created_at DESC LIMIT 1
                   )
                   """ + where + " ORDER BY analyses.created_at DESC, analyses.id DESC LIMIT ?", (*params, limit + 1)
            ).fetchall()
        has_next = len(rows) > limit
        rows = rows[:limit]
        result = []
        for row in rows:
            item = deps.row_dict(row)
            item["warnings"] = json.loads(item["warnings"])
            item["progress"] = json.loads(item["progress"] or "{}")
            result.append(item)
        next_cursor = deps.encode_cursor(result[-1]["created_at"], result[-1]["id"]) if has_next and result else None
        return {"items": result, "next_cursor": next_cursor}

    @router.get("/api/v1/analyses/{analysis_id}", tags=["Анализ"], summary="Получить результат анализа")
    def get_analysis(analysis_id: UUIDString) -> dict[str, Any]:
        with deps.db_factory() as connection:
            row = connection.execute(
                """SELECT analyses.*, assets.title, assets.filename,
                          jobs.id AS job_id, jobs.type AS job_type, jobs.stage AS job_stage,
                          jobs.progress AS job_progress, jobs.attempt AS job_attempt,
                          jobs.error AS job_error, jobs.updated_at AS job_updated_at
                   FROM analyses JOIN assets ON assets.id = analyses.asset_id
                   LEFT JOIN jobs ON jobs.id = (
                       SELECT j2.id FROM jobs j2 WHERE j2.analysis_id = analyses.id
                       ORDER BY j2.created_at DESC LIMIT 1
                   )
                   WHERE analyses.id = ?""",
                (analysis_id,),
            ).fetchone()
        if not row:
            raise HTTPException(404, "Анализ не найден.")
        result = deps.row_dict(row)
        result["warnings"] = json.loads(result["warnings"])
        result["audio_events"] = json.loads(result.get("audio_events") or "[]")
        try:
            result["structured_result"] = json.loads(result.get("structured_result") or "{}")
        except (TypeError, json.JSONDecodeError):
            result["structured_result"] = {"schema_version": 1, "parse_status": "invalid"}
        result["job_progress"] = json.loads(result["job_progress"] or "{}")
        try:
            result["processing_config"] = json.loads(result.get("processing_config") or "{}")
        except (TypeError, json.JSONDecodeError):
            result["processing_config"] = {}
        return result

    @router.get("/api/v1/analyses/{analysis_id}/revisions", tags=["Анализ"], summary="Получить историю ревизий анализа")
    def list_analysis_revisions(analysis_id: UUIDString) -> dict[str, Any]:
        with deps.db_factory() as connection:
            if not connection.execute("SELECT 1 FROM analyses WHERE id = ?", (analysis_id,)).fetchone():
                raise HTTPException(404, "Анализ не найден.")
            rows = connection.execute(
                "SELECT * FROM analysis_revisions WHERE analysis_id = ? ORDER BY revision DESC, created_at DESC",
                (analysis_id,),
            ).fetchall()
        items = []
        for row in rows:
            item = deps.row_dict(row)
            for field in ("audio_events", "warnings", "structured_result"):
                try:
                    item[field] = json.loads(item[field] or ("{}" if field == "structured_result" else "[]"))
                except (TypeError, json.JSONDecodeError):
                    item[field] = {} if field == "structured_result" else []
            items.append(item)
        return {"items": items, "current_revision": items[0]["revision"] if items else None}

    @router.post("/api/v1/analyses/{analysis_id}/revisions/{revision}/restore", tags=["Анализ"], summary="Восстановить ревизию анализа")
    def restore_analysis_revision(
        analysis_id: UUIDString,
        revision: int,
        expected_revision: int = Query(..., ge=1, description="Текущая ревизия анализа, которую клиент видел перед восстановлением."),
    ) -> dict[str, Any]:
        if revision < 1:
            raise HTTPException(422, "Номер ревизии должен быть положительным.")
        deps.ensure_queue_capacity()
        timestamp = deps.now_factory()
        index_job_id = str(uuid.uuid4())
        with deps.db_factory() as connection:
            connection.execute("BEGIN IMMEDIATE")
            analysis = connection.execute("SELECT id, revision FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
            if not analysis:
                raise HTTPException(404, "Анализ не найден.")
            if expected_revision != analysis["revision"]:
                raise HTTPException(409, "REVISION_CONFLICT: анализ уже изменился.")
            source = connection.execute(
                "SELECT summary, structured_result, transcript, audio_events, warnings FROM analysis_revisions WHERE analysis_id = ? AND revision = ?",
                (analysis_id, revision),
            ).fetchone()
            if not source:
                raise HTTPException(404, "Ревизия не найдена.")
            next_revision = int(analysis["revision"] or 1) + 1
            connection.execute(
                """UPDATE analyses
                   SET summary = ?, structured_result = ?, transcript = ?, audio_events = ?, warnings = ?,
                       review_status = 'corrected', revision = ?, updated_at = ?
                   WHERE id = ?""",
                (source["summary"], source["structured_result"], source["transcript"],
                 source["audio_events"], source["warnings"], next_revision, timestamp, analysis_id),
            )
            # The current index describes the previous revision. Remove it
            # before the rebuild so questions cannot cite stale evidence while
            # restoration is waiting for the worker.
            connection.execute("DELETE FROM analysis_embeddings WHERE analysis_id = ?", (analysis_id,))
            connection.execute("DELETE FROM search_chunks WHERE analysis_id = ?", (analysis_id,))
            connection.execute(
                """INSERT INTO analysis_revisions
                   (id, analysis_id, revision, summary, structured_result, transcript, audio_events,
                    warnings, review_status, source, feedback_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'corrected', 'restore', NULL, ?)""",
                (str(uuid.uuid4()), analysis_id, next_revision, source["summary"], source["structured_result"],
                 source["transcript"], source["audio_events"], source["warnings"], timestamp),
            )
            active_index = connection.execute(
                """SELECT id, status FROM jobs
                   WHERE dedupe_key = ? AND status IN ('queued', 'running')
                   ORDER BY created_at ASC, id ASC LIMIT 1""",
                (f"index:analysis:{analysis_id}",),
            ).fetchone()
            if active_index:
                current = connection.execute("SELECT summary, revision, review_status FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
                return {
                    "analysis_id": analysis_id,
                    "status": "restored",
                    "index_job_id": active_index["id"],
                    "index_status": active_index["status"],
                    "restored_from_revision": revision,
                    "revision": current["revision"],
                    "review_status": current["review_status"],
                    "summary": current["summary"],
                    "deduplicated": True,
                }
            connection.execute(
                """INSERT INTO jobs
                   (id, type, dedupe_key, status, stage, progress, payload_json, attempt, created_at, updated_at)
                   VALUES (?, 'index_update', ?, 'queued', 'queued', ?, ?, 1, ?, ?)""",
                (
                    index_job_id,
                    f"index:analysis:{analysis_id}",
                    json.dumps({"processed_units": 0, "total_units": 1}),
                    json.dumps({"target_type": "analysis", "target_id": analysis_id}),
                    timestamp,
                    timestamp,
                ),
            )
            current = connection.execute("SELECT summary, revision, review_status FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        return {
            "analysis_id": analysis_id,
            "status": "restored",
            "index_job_id": index_job_id,
            "index_status": "queued",
            "restored_from_revision": revision,
            "revision": current["revision"],
            "review_status": current["review_status"],
            "summary": current["summary"],
        }

    def analysis_evidence_page(table: str, analysis_id: str, limit: int, cursor: Optional[str]) -> dict[str, Any]:
        if table not in {"segments", "events"}:
            raise ValueError("unsupported evidence table")
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        # Evidence is consumed as a timeline in the UI.  Ordering by
        # ``created_at`` made pages appear random because one analysis writes
        # many rows in the same transaction.  Keep timed evidence first in
        # chronological order and place global (untimed) interpretations at
        # the end.  The cursor uses the same timeline key, so pagination does
        # not skip or repeat rows when timestamps are equal.
        timeline_column = "start_sec"
        cursor_values = deps.decode_cursor(cursor)
        conditions = ["analysis_id = ?"]
        params: list[Any] = [analysis_id]
        if cursor_values:
            cursor_key, cursor_id = cursor_values
            if cursor_key == "__null__":
                conditions.append(f"{timeline_column} IS NULL AND id > ?")
                params.append(cursor_id)
            else:
                try:
                    float(cursor_key)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(400, "Некорректный cursor для временной шкалы.") from exc
                conditions.append(
                    f"(({timeline_column} IS NOT NULL AND "
                    f"({timeline_column} > ? OR ({timeline_column} = ? AND id > ?))) "
                    f"OR {timeline_column} IS NULL)"
                )
                params.extend([cursor_key, cursor_key, cursor_id])
        with deps.db_factory() as connection:
            if not connection.execute("SELECT 1 FROM analyses WHERE id = ?", (analysis_id,)).fetchone():
                raise HTTPException(404, "Анализ не найден.")
            rows = connection.execute(
                f"SELECT * FROM {table} WHERE {' AND '.join(conditions)} "
                f"ORDER BY {timeline_column} IS NULL ASC, {timeline_column} ASC, id ASC LIMIT ?",
                (*params, limit + 1),
            ).fetchall()
        has_next = len(rows) > limit
        rows = rows[:limit]
        items = []
        for row in rows:
            item = deps.row_dict(row)
            if table == "events":
                try:
                    item["details"] = json.loads(item.get("details") or "{}")
                except json.JSONDecodeError:
                    item["details"] = {}
            items.append(item)
        if has_next and items:
            last_key = items[-1].get(timeline_column)
            next_cursor = deps.encode_cursor(
                "__null__" if last_key is None else str(last_key),
                items[-1]["id"],
            )
        else:
            next_cursor = None
        return {"items": items, "next_cursor": next_cursor}

    @router.get("/api/v1/analyses/{analysis_id}/segments", tags=["Анализ"], summary="Получить сегменты анализа")
    def list_analysis_segments(analysis_id: UUIDString, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
        return analysis_evidence_page("segments", analysis_id, limit, cursor)

    @router.get("/api/v1/analyses/{analysis_id}/events", tags=["Анализ"], summary="Получить события анализа")
    def list_analysis_events(analysis_id: UUIDString, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
        return analysis_evidence_page("events", analysis_id, limit, cursor)

    @router.get("/api/v1/analyses/{analysis_id}/frames", tags=["Анализ"], summary="Получить выборку кадров анализа")
    def list_analysis_frames(analysis_id: UUIDString, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        timeline_column = "timestamp_sec"
        cursor_values = deps.decode_cursor(cursor)
        conditions = ["analysis_id = ?"]
        params: list[Any] = [analysis_id]
        if cursor_values:
            cursor_key, cursor_id = cursor_values
            try:
                float(cursor_key)
            except (TypeError, ValueError) as exc:
                raise HTTPException(400, "Некорректный cursor для временной шкалы.") from exc
            conditions.append(
                f"({timeline_column} > ? OR ({timeline_column} = ? AND id > ?))"
            )
            params.extend([cursor_key, cursor_key, cursor_id])
        with deps.db_factory() as connection:
            if not connection.execute("SELECT 1 FROM analyses WHERE id = ?", (analysis_id,)).fetchone():
                raise HTTPException(404, "Анализ не найден.")
            rows = connection.execute(
                "SELECT * FROM frames WHERE " + " AND ".join(conditions)
                + " ORDER BY timestamp_sec ASC, id ASC LIMIT ?",
                (*params, limit + 1),
            ).fetchall()
        has_next = len(rows) > limit
        rows = rows[:limit]
        items = [deps.row_dict(row) for row in rows]
        next_cursor = (
            deps.encode_cursor(str(items[-1]["timestamp_sec"]), items[-1]["id"])
            if has_next and items else None
        )
        return {"items": items, "next_cursor": next_cursor}

    @router.get("/api/v1/analyses/{analysis_id}/frames/{frame_id}/content", tags=["Анализ"], summary="Получить изображение кадра")
    def analysis_frame_content(analysis_id: UUIDString, frame_id: UUIDString) -> FileResponse:
        with deps.db_factory() as connection:
            frame = connection.execute("SELECT path FROM frames WHERE id = ? AND analysis_id = ?", (frame_id, analysis_id)).fetchone()
        if not frame:
            raise HTTPException(404, "Кадр не найден.")
        frame_path = Path(frame["path"])
        if not frame_path.is_file():
            candidate = deps.upload_dir / "frames" / analysis_id / frame_path.name
            if candidate.is_file() and candidate.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                frame_path = candidate
        if not frame_path.is_file() or frame_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise HTTPException(404, "Файл кадра недоступен.")
        return FileResponse(frame_path, media_type=mimetypes.guess_type(frame_path.name)[0] or "image/jpeg")

    return router
