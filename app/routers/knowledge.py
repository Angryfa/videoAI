"""Routes for user-maintained knowledge and search indexing."""

from __future__ import annotations

import json
import sqlite3
import uuid
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import Response

from app.schemas import KnowledgeCreate, KnowledgeUpdate, UUIDString
from app.logging_config import log_event


LOGGER = logging.getLogger("ai_video.knowledge_api")


@dataclass(frozen=True)
class KnowledgeRouterDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    row_dict: Callable[[sqlite3.Row], dict[str, Any]]
    encode_cursor: Callable[[str, str], str]
    decode_cursor: Callable[[Optional[str]], Optional[tuple[str, str]]]
    ensure_queue_capacity: Callable[[], None]
    current_user: Optional[Callable[[Optional[str]], dict[str, Any]]] = None
    model_config: Optional[Callable[[], dict[str, Any]]] = None


def build_knowledge_router(deps: KnowledgeRouterDependencies) -> APIRouter:
    router = APIRouter()

    def model_settings_snapshot() -> dict[str, Any]:
        settings = deps.model_config() if deps.model_config is not None else {}
        return json.loads(json.dumps(settings, ensure_ascii=False, default=str))

    def bump_knowledge_revision(connection: sqlite3.Connection) -> int:
        """Publish one monotonic revision for the active knowledge base."""
        connection.execute(
            "UPDATE knowledge_state SET revision = revision + 1 WHERE id = 1"
        )
        row = connection.execute("SELECT revision FROM knowledge_state WHERE id = 1").fetchone()
        return int(row["revision"] if row else 0)

    def normalized_validity(valid_from: Optional[str], valid_to: Optional[str]) -> tuple[Optional[str], Optional[str]]:
        values: list[Optional[str]] = []
        parsed_values: list[Optional[datetime]] = []
        for value in (valid_from, valid_to):
            if value is None or not str(value).strip():
                values.append(None)
                parsed_values.append(None)
                continue
            try:
                parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            except ValueError as exc:
                raise HTTPException(422, "valid_from и valid_to должны быть датами ISO 8601.") from exc
            # Compare instants consistently even when one client sends a
            # timezone and another sends a naive ISO timestamp.  Persist the
            # normalized value so cursors and revision snapshots are stable.
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            parsed_values.append(parsed)
            values.append(parsed.isoformat())
        if parsed_values[0] and parsed_values[1] and parsed_values[0] > parsed_values[1]:
            raise HTTPException(422, "valid_from не может быть позже valid_to.")
        return values[0], values[1]

    @router.post("/api/v1/knowledge", status_code=202, tags=["Знания"], summary="Добавить пользовательское знание")
    def create_knowledge(payload: KnowledgeCreate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        deps.ensure_queue_capacity()
        item_id = str(uuid.uuid4())
        job_id = str(uuid.uuid4())
        timestamp = deps.now_factory()
        actor = deps.current_user(authorization) if deps.current_user else None
        author_id = actor.get("id") if actor else None
        valid_from, valid_to = normalized_validity(payload.valid_from, payload.valid_to)
        processing_config = model_settings_snapshot()
        with deps.db_factory() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if payload.streamer_id and not connection.execute("SELECT 1 FROM streamers WHERE id = ?", (payload.streamer_id,)).fetchone():
                raise HTTPException(404, "Стример не найден.")
            knowledge_revision = bump_knowledge_revision(connection)
            connection.execute(
                """INSERT INTO knowledge_items
                   (id, streamer_id, kind, text, source, author_id, valid_from, valid_to,
                    active, revision, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)""",
                (item_id, payload.streamer_id, payload.kind, payload.text, payload.source,
                 author_id, valid_from, valid_to, timestamp, timestamp),
            )
            connection.execute(
                """INSERT INTO knowledge_revisions
                   (id, knowledge_id, revision, kind, text, source, author_id, valid_from, valid_to, active, created_at)
                   VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, 1, ?)""",
                (str(uuid.uuid4()), item_id, payload.kind, payload.text, payload.source,
                 author_id, valid_from, valid_to, timestamp),
            )
            # One active index job per knowledge item.  A repeated update may
            # reuse the queued job; the worker reads the latest item contents.
            dedupe_key = f"index:knowledge:{item_id}"
            connection.execute(
                """INSERT OR IGNORE INTO jobs
                   (id, type, dedupe_key, status, stage, progress, payload_json, attempt, created_at, updated_at)
                   VALUES (?, 'index_update', ?, 'queued', 'queued', ?, ?, 1, ?, ?)""",
                (job_id, dedupe_key, json.dumps({"processed_units": 0, "total_units": 1}), json.dumps({"target_type": "knowledge", "target_id": item_id, "processing_config": processing_config}, ensure_ascii=False), timestamp, timestamp),
            )
            job_id = connection.execute(
                "SELECT id FROM jobs WHERE dedupe_key = ? AND status IN ('queued', 'running') LIMIT 1",
                (dedupe_key,),
            ).fetchone()["id"]
        response_payload = payload.model_dump()
        response_payload["author_id"] = author_id
        log_event(LOGGER, "job_queued", "Индексация нового знания поставлена в очередь.", job_id=job_id, knowledge_id=item_id, job_type="index_update", target_type="knowledge")
        return {"id": item_id, "job_id": job_id, "status": "queued", **response_payload, "active": True, "revision": 1, "knowledge_revision": knowledge_revision, "created_at": timestamp, "updated_at": timestamp}

    @router.get("/api/v1/knowledge", tags=["Знания"], summary="Получить пользовательские знания")
    def list_knowledge(streamer_id: Optional[UUIDString] = None, active: bool = True, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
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
    def get_knowledge(item_id: UUIDString) -> dict[str, Any]:
        with deps.db_factory() as connection:
            row = connection.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Знание не найдено.")
        return deps.row_dict(row)

    @router.get("/api/v1/knowledge/{item_id}/revisions", tags=["Знания"], summary="Получить историю знания")
    def list_knowledge_revisions(item_id: UUIDString) -> list[dict[str, Any]]:
        with deps.db_factory() as connection:
            if not connection.execute("SELECT 1 FROM knowledge_items WHERE id = ?", (item_id,)).fetchone():
                raise HTTPException(404, "Знание не найдено.")
            rows = connection.execute("SELECT * FROM knowledge_revisions WHERE knowledge_id = ? ORDER BY revision DESC", (item_id,)).fetchall()
        return [deps.row_dict(row) for row in rows]

    @router.patch("/api/v1/knowledge/{item_id}", status_code=202, tags=["Знания"], summary="Исправить пользовательское знание")
    def update_knowledge(item_id: UUIDString, payload: KnowledgeUpdate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        timestamp = deps.now_factory()
        job_id = str(uuid.uuid4())
        processing_config = model_settings_snapshot()
        # Check capacity before opening the write transaction.  The capacity
        # helper reads through its own connection; calling it after
        # BEGIN IMMEDIATE can self-block on SQLite's writer lock.
        deps.ensure_queue_capacity()
        with deps.db_factory() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Знание не найдено.")
            if payload.expected_revision is not None and payload.expected_revision != row["revision"]:
                raise HTTPException(409, "REVISION_CONFLICT: знание уже изменилось.")
            knowledge_revision = bump_knowledge_revision(connection)
            text_value = payload.text if payload.text is not None else row["text"]
            source_value = payload.source if payload.source is not None else row["source"]
            active_value = int(payload.active) if payload.active is not None else row["active"]
            actor = deps.current_user(authorization) if deps.current_user else None
            author_value = actor.get("id") if actor else row["author_id"]
            valid_from_value = payload.valid_from if payload.valid_from is not None else row["valid_from"]
            valid_to_value = payload.valid_to if payload.valid_to is not None else row["valid_to"]
            valid_from_value, valid_to_value = normalized_validity(valid_from_value, valid_to_value)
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
            dedupe_key = f"index:knowledge:{item_id}"
            connection.execute(
                """INSERT OR IGNORE INTO jobs
                   (id, type, dedupe_key, status, stage, progress, payload_json, attempt, created_at, updated_at)
                   VALUES (?, 'index_update', ?, 'queued', 'queued', ?, ?, 1, ?, ?)""",
                (job_id, dedupe_key, json.dumps({"processed_units": 0, "total_units": 1}), json.dumps({"target_type": "knowledge", "target_id": item_id, "processing_config": processing_config}, ensure_ascii=False), timestamp, timestamp),
            )
            job_id = connection.execute(
                "SELECT id FROM jobs WHERE dedupe_key = ? AND status IN ('queued', 'running') LIMIT 1",
                (dedupe_key,),
            ).fetchone()["id"]
            existing_job = connection.execute(
                "SELECT status FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if existing_job and existing_job["status"] == "queued":
                connection.execute(
                    "UPDATE jobs SET payload_json = ?, updated_at = ? WHERE id = ? AND status = 'queued'",
                    (json.dumps({"target_type": "knowledge", "target_id": item_id, "processing_config": processing_config}, ensure_ascii=False), timestamp, job_id),
                )
        result = deps.row_dict(updated)
        result["job_id"] = job_id
        result["status"] = "queued"
        result["knowledge_revision"] = knowledge_revision
        log_event(LOGGER, "job_queued", "Переиндексация изменённого знания поставлена в очередь.", job_id=job_id, knowledge_id=item_id, job_type="index_update", target_type="knowledge")
        return result

    @router.delete("/api/v1/knowledge/{item_id}", status_code=204, tags=["Знания"], summary="Исключить знание из поиска")
    def delete_knowledge(
        item_id: UUIDString,
        expected_revision: int = Query(..., ge=1, description="Текущая ревизия знания, которую клиент видел перед исключением из поиска."),
    ) -> Response:
        with deps.db_factory() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Знание не найдено.")
            if expected_revision != row["revision"]:
                raise HTTPException(409, "REVISION_CONFLICT: знание уже изменилось.")
            bump_knowledge_revision(connection)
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
