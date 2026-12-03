"""Routes for questions and conversation history."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

from fastapi import APIRouter, Header, HTTPException

from app.schemas import QuestionCreate


@dataclass(frozen=True)
class QuestionRouterDependencies:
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


def build_question_router(deps: QuestionRouterDependencies) -> APIRouter:
    router = APIRouter()

    @router.post("/api/v1/questions", status_code=202, tags=["Вопросы"], summary="Поставить вопрос в очередь", responses={429: {"description": "Очередь заданий заполнена"}})
    def ask_question(payload: QuestionCreate, idempotency_key: str = Header(..., alias="Idempotency-Key")) -> dict[str, Any]:
        idempotency_key = deps.require_idempotency_key(idempotency_key)
        request_hash = deps.idempotency_hash(payload.model_dump())
        cached = deps.cached_idempotent_response(idempotency_key, "/api/v1/questions", request_hash)
        if cached is not None:
            return cached
        try:
            deps.ensure_queue_capacity()
            question_id = str(uuid.uuid4())
            conversation_id = payload.conversation_id or str(uuid.uuid4())
            timestamp = deps.now_factory()
            scope_payload = payload.scope.model_dump() if payload.scope else {
                "streamer_ids": payload.streamer_ids,
                "asset_ids": payload.asset_ids,
                "recorded_from": None,
                "recorded_to": None,
            }
            with deps.db_factory() as connection:
                if payload.conversation_id and not connection.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone():
                    raise HTTPException(404, "Диалог не найден.")
                profile_revision = None
                if payload.profile_id:
                    profile = connection.execute("SELECT revision FROM profiles WHERE id = ?", (payload.profile_id,)).fetchone()
                    if not profile:
                        raise HTTPException(404, "Профиль анализа не найден.")
                    profile_revision = profile["revision"]
                scope_streamers = payload.scope.streamer_ids if payload.scope else payload.streamer_ids
                scope_assets = payload.scope.asset_ids if payload.scope else payload.asset_ids
                if scope_streamers:
                    placeholders = ",".join("?" for _ in scope_streamers)
                    found_streamers = connection.execute(
                        "SELECT COUNT(*) FROM streamers WHERE id IN (" + placeholders + ")",
                        scope_streamers,
                    ).fetchone()[0]
                    if found_streamers != len(set(scope_streamers)):
                        raise HTTPException(422, "EMPTY_SCOPE: один или несколько стримеров не найдены.")
                if scope_assets:
                    placeholders = ",".join("?" for _ in scope_assets)
                    found_assets = connection.execute(
                        "SELECT COUNT(*) FROM assets WHERE id IN (" + placeholders + ")",
                        scope_assets,
                    ).fetchone()[0]
                    if found_assets != len(set(scope_assets)):
                        raise HTTPException(422, "EMPTY_SCOPE: один или несколько материалов не найдены.")
                connection.execute(
                    "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at",
                    (conversation_id, payload.question[:100], timestamp, timestamp),
                )
                connection.execute(
                    """INSERT INTO questions
                       (id, conversation_id, question, answer, image_asset_ids, mode,
                        profile_id, profile_revision, scope_json, status, created_at, updated_at)
                       VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, 'queued', ?, ?)""",
                    (
                        question_id,
                        conversation_id,
                        payload.question,
                        json.dumps(payload.image_asset_ids),
                        payload.mode,
                        payload.profile_id,
                        profile_revision,
                        json.dumps(scope_payload, ensure_ascii=False),
                        timestamp,
                        timestamp,
                    ),
                )
                job_id = str(uuid.uuid4())
                connection.execute(
                    "INSERT INTO jobs (id, type, question_id, dedupe_key, status, stage, progress, payload_json, attempt, created_at, updated_at) VALUES (?, 'question', ?, ?, 'queued', 'queued', ?, ?, 1, ?, ?)",
                    (job_id, question_id, f"question:{question_id}", json.dumps({"processed_units": 0, "total_units": 1}), json.dumps(payload.model_dump(), ensure_ascii=False), timestamp, timestamp),
                )
            response = {"question_id": question_id, "conversation_id": conversation_id, "job_id": job_id, "status": "queued", "answer": None}
            deps.store_idempotent_response(idempotency_key, "/api/v1/questions", request_hash, response)
            return response
        except Exception:
            deps.release_idempotent_response(idempotency_key, "/api/v1/questions", request_hash)
            raise

    @router.get("/api/v1/questions/{question_id}", tags=["Вопросы"], summary="Получить ответ на вопрос")
    def get_question(question_id: str) -> dict[str, Any]:
        with deps.db_factory() as connection:
            row = connection.execute(
                """SELECT questions.*, jobs.id AS job_id, jobs.status AS job_status,
                          jobs.stage AS job_stage, jobs.progress AS job_progress,
                          jobs.error AS job_error, jobs.attempt AS job_attempt,
                          jobs.updated_at AS job_updated_at
                   FROM questions LEFT JOIN jobs ON jobs.question_id = questions.id
                   WHERE questions.id = ? ORDER BY jobs.created_at DESC LIMIT 1""",
                (question_id,),
            ).fetchone()
        if not row:
            raise HTTPException(404, "Вопрос не найден.")
        result = deps.row_dict(row)
        result["source_ids"] = json.loads(result["source_ids"] or "[]")
        result["image_asset_ids"] = json.loads(result.get("image_asset_ids") or "[]")
        result["sources"] = json.loads(result.get("sources") or "[]")
        result["scope"] = json.loads(result.get("scope_json") or "{}")
        result.pop("scope_json", None)
        result["insufficient_evidence"] = bool(result.get("insufficient_evidence"))
        result["warnings"] = json.loads(result.get("warnings") or "[]")
        if result.get("job_progress"):
            try:
                result["job_progress"] = json.loads(result["job_progress"])
            except (TypeError, json.JSONDecodeError):
                pass
        if result.get("job_error"):
            result["error"] = result["job_error"]
        return result

    @router.get("/api/v1/conversations", tags=["Вопросы"], summary="Получить историю диалогов")
    def list_conversations(limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        cursor_values = deps.decode_cursor(cursor)
        cursor_sql = ""
        cursor_params: tuple[Any, ...] = ()
        if cursor_values:
            cursor_sql = " WHERE conversations.updated_at < ? OR (conversations.updated_at = ? AND conversations.id < ?)"
            cursor_params = (cursor_values[0], cursor_values[0], cursor_values[1])
        with deps.db_factory() as connection:
            rows = connection.execute(
                "SELECT conversations.*, COUNT(questions.id) AS question_count FROM conversations LEFT JOIN questions ON questions.conversation_id = conversations.id" + cursor_sql + " GROUP BY conversations.id ORDER BY conversations.updated_at DESC, conversations.id DESC LIMIT ?",
                (*cursor_params, limit + 1),
            ).fetchall()
        has_next = len(rows) > limit
        rows = rows[:limit]
        items = [deps.row_dict(row) for row in rows]
        next_cursor = deps.encode_cursor(items[-1]["updated_at"], items[-1]["id"]) if has_next and items else None
        return {"items": items, "next_cursor": next_cursor}

    @router.get("/api/v1/conversations/{conversation_id}", tags=["Вопросы"], summary="Получить сообщения диалога")
    def get_conversation(conversation_id: str, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        cursor_values = deps.decode_cursor(cursor)
        with deps.db_factory() as connection:
            conversation = connection.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            if not conversation:
                raise HTTPException(404, "Диалог не найден.")
            query = "SELECT * FROM questions WHERE conversation_id = ?"
            params: list[Any] = [conversation_id]
            if cursor_values:
                query += " AND (created_at > ? OR (created_at = ? AND id > ?))"
                params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
            query += " ORDER BY created_at ASC, id ASC LIMIT ?"
            params.append(limit + 1)
            questions = connection.execute(query, params).fetchall()
        result = deps.row_dict(conversation)
        result["questions"] = []
        has_next = len(questions) > limit
        questions = questions[:limit]
        for row in questions:
            item = deps.row_dict(row)
            item["source_ids"] = json.loads(item["source_ids"] or "[]")
            item["image_asset_ids"] = json.loads(item.get("image_asset_ids") or "[]")
            item["sources"] = json.loads(item.get("sources") or "[]")
            item["scope"] = json.loads(item.get("scope_json") or "{}")
            item.pop("scope_json", None)
            item["insufficient_evidence"] = bool(item.get("insufficient_evidence"))
            item["warnings"] = json.loads(item.get("warnings") or "[]")
            result["questions"].append(item)
        result["next_cursor"] = deps.encode_cursor(result["questions"][-1]["created_at"], result["questions"][-1]["id"]) if has_next and result["questions"] else None
        return result

    return router
