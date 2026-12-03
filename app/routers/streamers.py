"""Streamer card routes."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

from fastapi import APIRouter, HTTPException

from app.schemas import StreamerCreate, StreamerUpdate


@dataclass(frozen=True)
class StreamerRouterDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    row_dict: Callable[[sqlite3.Row], dict[str, Any]]
    encode_cursor: Callable[[str, str], str]
    decode_cursor: Callable[[Optional[str]], Optional[tuple[str, str]]]


def build_streamer_router(dependencies: StreamerRouterDependencies) -> APIRouter:
    router = APIRouter()
    db = dependencies.db_factory
    now = dependencies.now_factory
    row_dict = dependencies.row_dict

    @router.post("/api/v1/streamers", status_code=201, tags=["Стримеры"], summary="Создать карточку стримера")
    def create_streamer(payload: StreamerCreate) -> dict[str, Any]:
        streamer_id = str(uuid.uuid4())
        timestamp = now()
        with db() as connection:
            connection.execute(
                "INSERT INTO streamers (id, display_name, aliases, channels, description, revision, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 1, ?, ?)",
                (streamer_id, payload.display_name, json.dumps(payload.aliases, ensure_ascii=False), json.dumps(payload.channels, ensure_ascii=False), payload.description, timestamp, timestamp),
            )
            connection.execute(
                """INSERT INTO streamer_revisions
                   (id, streamer_id, revision, display_name, aliases, channels, description, created_at)
                   VALUES (?, ?, 1, ?, ?, ?, ?, ?)""",
                (str(uuid.uuid4()), streamer_id, payload.display_name,
                 json.dumps(payload.aliases, ensure_ascii=False),
                 json.dumps(payload.channels, ensure_ascii=False), payload.description, timestamp),
            )
        return {"id": streamer_id, **payload.model_dump(), "revision": 1, "created_at": timestamp, "updated_at": timestamp}

    @router.get("/api/v1/streamers", tags=["Стримеры"], summary="Получить список стримеров")
    def list_streamers(limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        cursor_values = dependencies.decode_cursor(cursor)
        where = ""
        params: list[Any] = []
        if cursor_values:
            where = " WHERE (updated_at < ? OR (updated_at = ? AND id < ?))"
            params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
        with db() as connection:
            rows = connection.execute("SELECT * FROM streamers" + where + " ORDER BY updated_at DESC, id DESC LIMIT ?", (*params, limit + 1)).fetchall()
        has_next = len(rows) > limit
        result = []
        for row in rows[:limit]:
            item = row_dict(row)
            item["aliases"] = json.loads(item["aliases"])
            item["channels"] = json.loads(item["channels"] or "[]")
            result.append(item)
        next_cursor = dependencies.encode_cursor(result[-1]["updated_at"], result[-1]["id"]) if has_next and result else None
        return {"items": result, "next_cursor": next_cursor}

    @router.get("/api/v1/streamers/{streamer_id}", tags=["Стримеры"], summary="Получить карточку стримера")
    def get_streamer(streamer_id: str) -> dict[str, Any]:
        with db() as connection:
            row = connection.execute("SELECT * FROM streamers WHERE id = ?", (streamer_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Стример не найден.")
        item = row_dict(row)
        item["aliases"] = json.loads(item["aliases"])
        item["channels"] = json.loads(item["channels"] or "[]")
        return item

    @router.get("/api/v1/streamers/{streamer_id}/revisions", tags=["Стримеры"], summary="Получить историю карточки стримера")
    def list_streamer_revisions(streamer_id: str) -> list[dict[str, Any]]:
        with db() as connection:
            if not connection.execute("SELECT 1 FROM streamers WHERE id = ?", (streamer_id,)).fetchone():
                raise HTTPException(404, "Стример не найден.")
            rows = connection.execute(
                "SELECT * FROM streamer_revisions WHERE streamer_id = ? ORDER BY revision DESC",
                (streamer_id,),
            ).fetchall()
        result = []
        for row in rows:
            item = row_dict(row)
            item["aliases"] = json.loads(item["aliases"] or "[]")
            item["channels"] = json.loads(item["channels"] or "[]")
            result.append(item)
        return result

    @router.patch("/api/v1/streamers/{streamer_id}", tags=["Стримеры"], summary="Изменить карточку стримера")
    def update_streamer(streamer_id: str, payload: StreamerUpdate) -> dict[str, Any]:
        changes = payload.model_dump(exclude_unset=True, exclude={"expected_revision"})
        if not changes:
            return get_streamer(streamer_id)
        timestamp = now()
        with db() as connection:
            row = connection.execute("SELECT * FROM streamers WHERE id = ?", (streamer_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Стример не найден.")
            if payload.expected_revision is not None and payload.expected_revision != row["revision"]:
                raise HTTPException(409, "REVISION_CONFLICT: стример уже изменился.")
            display_name = changes.get("display_name", row["display_name"])
            aliases = changes.get("aliases", json.loads(row["aliases"] or "[]"))
            channels = changes.get("channels", json.loads(row["channels"] or "[]"))
            description = changes.get("description", row["description"])
            revision = int(row["revision"] or 1) + 1
            aliases_json = json.dumps(aliases, ensure_ascii=False)
            channels_json = json.dumps(channels, ensure_ascii=False)
            connection.execute(
                """INSERT INTO streamer_revisions
                   (id, streamer_id, revision, display_name, aliases, channels, description, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (str(uuid.uuid4()), streamer_id, revision, display_name, aliases_json, channels_json, description, timestamp),
            )
            connection.execute(
                "UPDATE streamers SET display_name = ?, aliases = ?, channels = ?, description = ?, revision = ?, updated_at = ? WHERE id = ?",
                (display_name, aliases_json, channels_json, description, revision, timestamp, streamer_id),
            )
        return get_streamer(streamer_id)

    @router.post("/api/v1/streamers/{streamer_id}/revisions/{revision}/restore", tags=["Стримеры"], summary="Восстановить ревизию карточки стримера")
    def restore_streamer_revision(streamer_id: str, revision: int) -> dict[str, Any]:
        timestamp = now()
        with db() as connection:
            current = connection.execute("SELECT * FROM streamers WHERE id = ?", (streamer_id,)).fetchone()
            if not current:
                raise HTTPException(404, "Стример не найден.")
            source = connection.execute(
                "SELECT * FROM streamer_revisions WHERE streamer_id = ? AND revision = ?",
                (streamer_id, revision),
            ).fetchone()
            if not source:
                raise HTTPException(404, "Ревизия стримера не найдена.")
            next_revision = int(current["revision"] or 1) + 1
            connection.execute(
                """INSERT INTO streamer_revisions
                   (id, streamer_id, revision, display_name, aliases, channels, description, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (str(uuid.uuid4()), streamer_id, next_revision, source["display_name"], source["aliases"], source["channels"], source["description"], timestamp),
            )
            connection.execute(
                """UPDATE streamers
                   SET display_name = ?, aliases = ?, channels = ?, description = ?, revision = ?, updated_at = ?
                   WHERE id = ?""",
                (source["display_name"], source["aliases"], source["channels"], source["description"], next_revision, timestamp, streamer_id),
            )
        return {"status": "restored", "restored_from_revision": revision, "revision": next_revision, "streamer": get_streamer(streamer_id)}

    return router


__all__ = ["StreamerRouterDependencies", "build_streamer_router"]
