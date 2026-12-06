"""Routes for questions and conversation history."""

from __future__ import annotations

import json
import sqlite3
import uuid
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

from fastapi import APIRouter, Header, HTTPException

from app.schemas import QuestionCreate, UUIDString
from app.logging_config import log_event


LOGGER = logging.getLogger("ai_video.question_api")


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
    # Optional callbacks keep the router compatible with small integrations
    # and test adapters while allowing every queued question to carry an
    # immutable model/configuration snapshot.
    model_config: Optional[Callable[[], dict[str, Any]]] = None
    deployed_model_revision: Optional[Callable[[dict[str, Any]], str]] = None
    model_config_revision: Optional[Callable[[dict[str, Any]], str]] = None
    prompt_revision: str = "qwen-question-v1"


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
            effective_asset_ids = payload.scope.asset_ids if payload.scope else payload.asset_ids
            if effective_asset_ids and payload.image_asset_ids:
                raise HTTPException(
                    422,
                    "Нельзя одновременно выбирать видео и изображения для одного вопроса. Выберите один тип материалов.",
                )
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
            settings = deps.model_config() if deps.model_config is not None else {}
            # JSON round-tripping makes the persisted snapshot independent
            # from a mutable settings object and guarantees API-safe values.
            settings_snapshot = json.loads(json.dumps(settings, ensure_ascii=False, default=str))
            model_id = str(settings_snapshot.get("model") or "") or None
            model_revision = (
                deps.deployed_model_revision(settings_snapshot)
                if deps.deployed_model_revision is not None
                else (str(settings_snapshot.get("model_revision")) if settings_snapshot.get("model_revision") else None)
            )
            config_revision = (
                deps.model_config_revision(settings_snapshot)
                if deps.model_config_revision is not None
                else None
            )
            embedding_index_version = settings_snapshot.get("embedding_index_version")
            with deps.db_factory() as connection:
                knowledge_state = connection.execute(
                    "SELECT revision FROM knowledge_state WHERE id = 1"
                ).fetchone()
                knowledge_revision = int(knowledge_state["revision"] if knowledge_state else 0)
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
                if payload.scope and payload.streamer_ids and set(payload.streamer_ids) != set(payload.scope.streamer_ids):
                    raise HTTPException(422, "Область вопроса задана неоднозначно: streamer_ids не совпадает со scope.streamer_ids.")
                if payload.scope and payload.asset_ids and set(payload.asset_ids) != set(payload.scope.asset_ids):
                    raise HTTPException(422, "Область вопроса задана неоднозначно: asset_ids не совпадает со scope.asset_ids.")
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
                    asset_rows = connection.execute(
                        "SELECT id, media_type, streamer_id FROM assets WHERE id IN (" + placeholders + ")",
                        scope_assets,
                    ).fetchall()
                    if len(asset_rows) != len(set(scope_assets)):
                        raise HTTPException(422, "EMPTY_SCOPE: один или несколько материалов не найдены.")
                    if any(not str(row["media_type"] or "").startswith("video/") for row in asset_rows):
                        raise HTTPException(422, "asset_ids должны ссылаться только на загруженные видео.")
                    if scope_streamers:
                        allowed_streamers = set(scope_streamers)
                        mismatched = [
                            row["id"] for row in asset_rows
                            if row["streamer_id"] is None or row["streamer_id"] not in allowed_streamers
                        ]
                        if mismatched:
                            raise HTTPException(
                                422,
                                "EMPTY_SCOPE: выбранные материалы принадлежат другому стримеру или не привязаны к нему.",
                            )
                if payload.image_asset_ids:
                    if len(payload.image_asset_ids) != len(set(payload.image_asset_ids)):
                        raise HTTPException(422, "image_asset_ids не должны содержать повторяющиеся идентификаторы.")
                    image_placeholders = ",".join("?" for _ in payload.image_asset_ids)
                    image_rows = connection.execute(
                        "SELECT id, media_type, streamer_id FROM assets WHERE id IN (" + image_placeholders + ")",
                        payload.image_asset_ids,
                    ).fetchall()
                    if len(image_rows) != len(payload.image_asset_ids) or any(
                        not str(row["media_type"] or "").startswith("image/") for row in image_rows
                    ):
                        raise HTTPException(422, "image_asset_ids должны ссылаться только на загруженные изображения.")
                    if scope_assets and not set(payload.image_asset_ids).issubset(set(scope_assets)):
                        raise HTTPException(422, "EMPTY_SCOPE: выбранные изображения не входят в область вопроса.")
                    if scope_streamers:
                        allowed_streamers = set(scope_streamers)
                        if any(row["streamer_id"] is None or row["streamer_id"] not in allowed_streamers for row in image_rows):
                            raise HTTPException(422, "EMPTY_SCOPE: выбранные изображения принадлежат другому стримеру или не привязаны к нему.")
                connection.execute(
                    "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at",
                    (conversation_id, payload.question[:100], timestamp, timestamp),
                )
                connection.execute(
                    """INSERT INTO questions
                       (id, conversation_id, question, answer, image_asset_ids, mode,
                        profile_id, profile_revision, model_id, model_revision,
                        model_config_revision, processing_config, prompt_revision,
                        embedding_index_version, knowledge_revision, scope_json, status, created_at, updated_at)
                       VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)""",
                    (
                        question_id,
                        conversation_id,
                        payload.question,
                        json.dumps(payload.image_asset_ids),
                        payload.mode,
                        payload.profile_id,
                        profile_revision,
                        model_id,
                        model_revision,
                        config_revision,
                        json.dumps(settings_snapshot, ensure_ascii=False),
                        deps.prompt_revision,
                        str(embedding_index_version) if embedding_index_version is not None else None,
                        knowledge_revision,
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
            response = {
                "question_id": question_id,
                "conversation_id": conversation_id,
                "job_id": job_id,
                "status": "queued",
                "answer": None,
                "model_id": model_id,
                "model_revision": model_revision,
                "model_config_revision": config_revision,
                "prompt_revision": deps.prompt_revision,
                "embedding_index_version": embedding_index_version,
                "knowledge_revision": knowledge_revision,
            }
            deps.store_idempotent_response(idempotency_key, "/api/v1/questions", request_hash, response)
            log_event(
                LOGGER,
                "job_queued",
                "Вопрос поставлен в очередь.",
                job_id=job_id,
                question_id=question_id,
                conversation_id=conversation_id,
                job_type="question",
            )
            return response
        except Exception:
            deps.release_idempotent_response(idempotency_key, "/api/v1/questions", request_hash)
            raise

    @router.get("/api/v1/questions/{question_id}", tags=["Вопросы"], summary="Получить ответ на вопрос")
    def get_question(question_id: UUIDString) -> dict[str, Any]:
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
        result["processing_config"] = json.loads(result.get("processing_config") or "{}")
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
                """SELECT conversations.*, COUNT(questions.id) AS question_count,
                          (SELECT q_last.question FROM questions q_last
                           WHERE q_last.conversation_id = conversations.id
                           ORDER BY q_last.created_at DESC, q_last.id DESC LIMIT 1) AS last_question,
                          (SELECT q_last.status FROM questions q_last
                           WHERE q_last.conversation_id = conversations.id
                           ORDER BY q_last.created_at DESC, q_last.id DESC LIMIT 1) AS last_status,
                          (SELECT COUNT(*) FROM questions q_source
                           WHERE q_source.conversation_id = conversations.id
                             AND COALESCE(q_source.sources, '[]') <> '[]') AS sourced_question_count
                   FROM conversations LEFT JOIN questions ON questions.conversation_id = conversations.id""" + cursor_sql + " GROUP BY conversations.id ORDER BY conversations.updated_at DESC, conversations.id DESC LIMIT ?",
                (*cursor_params, limit + 1),
            ).fetchall()
        has_next = len(rows) > limit
        rows = rows[:limit]
        items = [deps.row_dict(row) for row in rows]
        next_cursor = deps.encode_cursor(items[-1]["updated_at"], items[-1]["id"]) if has_next and items else None
        return {"items": items, "next_cursor": next_cursor}

    @router.get("/api/v1/conversations/{conversation_id}", tags=["Вопросы"], summary="Получить сообщения диалога")
    def get_conversation(conversation_id: UUIDString, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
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
            item["source_count"] = len(item["sources"])
            item["scope"] = json.loads(item.get("scope_json") or "{}")
            item.pop("scope_json", None)
            item["processing_config"] = json.loads(item.get("processing_config") or "{}")
            item["insufficient_evidence"] = bool(item.get("insufficient_evidence"))
            item["warnings"] = json.loads(item.get("warnings") or "[]")
            result["questions"].append(item)
        result["next_cursor"] = deps.encode_cursor(result["questions"][-1]["created_at"], result["questions"][-1]["id"]) if has_next and result["questions"] else None
        return result

    return router
