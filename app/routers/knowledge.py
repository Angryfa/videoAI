"""Routes for user-maintained knowledge and search indexing."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import Response

from app.schemas import KnowledgeCreate, KnowledgeUpdate


@dataclass(frozen=True)
class KnowledgeRouterDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    row_dict: Callable[[sqlite3.Row], dict[str, Any]]
    encode_cursor: Callable[[str, str], str]
    decode_cursor: Callable[[Optional[str]], Optional[tuple[str, str]]]
    ensure_queue_capacity: Callable[[], None]
    current_user: Optional[Callable[[Optional[str]], dict[str, Any]]] = None


def build_knowledge_router(deps: KnowledgeRouterDependencies) -> APIRouter:
    router = APIRouter()

    @router.post("/api/v1/knowledge", status_code=202, tags=["Знания"], summary="Добавить пользовательское знание")
    def create_knowledge(payload: KnowledgeCreate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        deps.ensure_queue_capacity()
        item_id = str(uuid.uuid4())
        job_id = str(uuid.uuid4())
        timestamp = deps.now_factory()
        actor = deps.current_user(authorization) if deps.current_user and authorization else None
        author_id = actor.get("id") if actor else payload.author_id
        with deps.db_factory() as connection:
            if payload.streamer_id and not connection.execute("SELECT 1 FROM streamers WHERE id = ?", (payload.streamer_id,)).fetchone():
                raise HTTPException(404, "Стример не найден.")
            connection.execute(
                """INSERT INTO knowledge_items
                   (id, streamer_id, kind, text, source, author_id, valid_from, valid_to,
                    active, revision, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)""",
                (item_id, payload.streamer_id, payload.kind, payload.text, payload.source,
                 author_id, payload.valid_from, payload.valid_to, timestamp, timestamp),
            )
            connection.execute(
                """INSERT INTO knowledge_revisions
                   (id, knowledge_id, revision, kind, text, source, author_id, valid_from, valid_to, active, created_at)
                   VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, 1, ?)""",
                (str(uuid.uuid4()), item_id, payload.kind, payload.text, payload.source,
                 author_id, payload.valid_from, payload.valid_to, timestamp),
            )
            connection.execute(
                """INSERT INTO jobs (id, type, status, stage, progress, payload_json, attempt, created_at, updated_at)
                   VALUES (?, 'index_update', 'queued', 'queued', ?, ?, 1, ?, ?)""",
                (job_id, json.dumps({"processed_units": 0, "total_units": 1}), json.dumps({"target_type": "knowledge", "target_id": item_id}), timestamp, timestamp),
            )
        response_payload = payload.model_dump()
        response_payload["author_id"] = author_id
        return {"id": item_id, "job_id": job_id, "status": "queued", **response_payload, "active": True, "revision": 1, "created_at": timestamp, "updated_at": timestamp}

    @router.get("/api/v1/knowledge", tags=["Знания"], summary="Получить пользовательские знания")
    def list_knowledge(streamer_id: Optional[str] = None, active: bool = True, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        query = "SELECT * FROM knowledge_items WHERE active = ?"
        params: list[Any] = [int(active)]
        if streamer_id:
            query += " AND streamer_id = ?"
            params.append(streamer_id)
        cursor_values = deps.decode_cursor(cursor)
        if cursor_values:
            query += " AND (updated_at < ? OR (updated_at = ? AND id < ?))"
            params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
        query += " ORDER BY updated_at DESC, id DESC LIMIT ?"
        params.append(limit + 1)
        with deps.db_factory() as connection:
            rows = connection.execute(query, params).fetchall()
        has_next = len(rows) > limit
        rows = rows[:limit]
        items = [deps.row_dict(row) for row in rows]
        next_cursor = deps.encode_cursor(items[-1]["updated_at"], items[-1]["id"]) if has_next and items else None
        return {"items": items, "next_cursor": next_cursor}

    @router.get("/api/v1/knowledge/{item_id}", tags=["Знания"], summary="Получить пользовательское знание")
    def get_knowledge(item_id: str) -> dict[str, Any]:
        with deps.db_factory() as connection:
            row = connection.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Знание не найдено.")
        return deps.row_dict(row)

    @router.get("/api/v1/knowledge/{item_id}/revisions", tags=["Знания"], summary="Получить историю знания")
    def list_knowledge_revisions(item_id: str) -> list[dict[str, Any]]:
        with deps.db_factory() as connection:
            if not connection.execute("SELECT 1 FROM knowledge_items WHERE id = ?", (item_id,)).fetchone():
                raise HTTPException(404, "Знание не найдено.")
            rows = connection.execute("SELECT * FROM knowledge_revisions WHERE knowledge_id = ? ORDER BY revision DESC", (item_id,)).fetchall()
        return [deps.row_dict(row) for row in rows]

    @router.patch("/api/v1/knowledge/{item_id}", status_code=202, tags=["Знания"], summary="Исправить пользовательское знание")
    def update_knowledge(item_id: str, payload: KnowledgeUpdate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        timestamp = deps.now_factory()
        job_id = str(uuid.uuid4())
        with deps.db_factory() as connection:
            row = connection.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Знание не найдено.")
            deps.ensure_queue_capacity()
            if payload.expected_revision is not None and payload.expected_revision != row["revision"]:
                raise HTTPException(409, "REVISION_CONFLICT: знание уже изменилось.")
            text_value = payload.text if payload.text is not None else row["text"]
            source_value = payload.source if payload.source is not None else row["source"]
            active_value = int(payload.active) if payload.active is not None else row["active"]
            actor = deps.current_user(authorization) if deps.current_user and authorization else None
            author_value = actor.get("id") if actor else (payload.author_id if payload.author_id is not None else row["author_id"])
            valid_from_value = payload.valid_from if payload.valid_from is not None else row["valid_from"]
            valid_to_value = payload.valid_to if payload.valid_to is not None else row["valid_to"]
            revision = row["revision"] + 1
            connection.execute(
                """INSERT INTO knowledge_revisions
                   (id, knowledge_id, revision, kind, text, source, author_id, valid_from, valid_to, active, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (str(uuid.uuid4()), item_id, revision, row["kind"], text_value, source_value,
                 author_value, valid_from_value, valid_to_value, active_value, timestamp),
            )
            connection.execute(
                """UPDATE knowledge_items SET text = ?, source = ?, author_id = ?, valid_from = ?,
                   valid_to = ?, active = ?, revision = ?, updated_at = ? WHERE id = ?""",
                (text_value, source_value, author_value, valid_from_value, valid_to_value,
                 active_value, revision, timestamp, item_id),
            )
            updated = connection.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
            connection.execute(
                """INSERT INTO jobs (id, type, status, stage, progress, payload_json, attempt, created_at, updated_at)
                   VALUES (?, 'index_update', 'queued', 'queued', ?, ?, 1, ?, ?)""",
                (job_id, json.dumps({"processed_units": 0, "total_units": 1}), json.dumps({"target_type": "knowledge", "target_id": item_id}), timestamp, timestamp),
            )
        result = deps.row_dict(updated)
        result["job_id"] = job_id
        result["status"] = "queued"
        return result

    @router.delete("/api/v1/knowledge/{item_id}", status_code=204, tags=["Знания"], summary="Исключить знание из поиска")
    def delete_knowledge(item_id: str) -> Response:
        with deps.db_factory() as connection:
            if not connection.execute("SELECT 1 FROM knowledge_items WHERE id = ?", (item_id,)).fetchone():
                raise HTTPException(404, "Знание не найдено.")
            row = connection.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
            next_revision = row["revision"] + 1
            timestamp = deps.now_factory()
            connection.execute(
                """INSERT INTO knowledge_revisions
                   (id, knowledge_id, revision, kind, text, source, author_id,
                    valid_from, valid_to, active, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                (
                    str(uuid.uuid4()),
                    item_id,
                    next_revision,
                    row["kind"],
                    row["text"],
                    row["source"],
                    row["author_id"],
                    row["valid_from"],
                    row["valid_to"],
                    timestamp,
                ),
            )
            connection.execute("UPDATE knowledge_items SET active = 0, revision = ?, updated_at = ? WHERE id = ?", (next_revision, timestamp, item_id))
            connection.execute("DELETE FROM knowledge_embeddings WHERE knowledge_id = ?", (item_id,))
            connection.execute("DELETE FROM search_chunks WHERE knowledge_id = ?", (item_id,))
        return Response(status_code=204)

    return router
