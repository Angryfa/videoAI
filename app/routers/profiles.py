"""Routes for analysis profiles and their revisions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException

from app.schemas import ProfileCreate, ProfileUpdate


@dataclass(frozen=True)
class ProfileRouterDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    row_dict: Callable[[sqlite3.Row], dict[str, Any]]
    encode_cursor: Callable[[str, str], str]
    decode_cursor: Callable[[Optional[str]], Optional[tuple[str, str]]]


def build_profile_router(deps: ProfileRouterDependencies) -> APIRouter:
    router = APIRouter()

    @router.post("/api/v1/profiles", status_code=201, tags=["Профили"], summary="Создать профиль анализа")
    def create_profile(payload: ProfileCreate) -> dict[str, Any]:
        profile_id = str(uuid.uuid4())
        timestamp = deps.now_factory()
        with deps.db_factory() as connection:
            if payload.streamer_id and not connection.execute("SELECT 1 FROM streamers WHERE id = ?", (payload.streamer_id,)).fetchone():
                raise HTTPException(404, "Стример не найден.")
            connection.execute(
                "INSERT INTO profiles VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)",
                (profile_id, payload.streamer_id, payload.name, payload.instructions,
                 json.dumps(payload.categories, ensure_ascii=False), payload.language, timestamp, timestamp),
            )
            connection.execute(
                "INSERT INTO profile_revisions VALUES (?, ?, 1, ?, ?, ?, ?, ?)",
                (str(uuid.uuid4()), profile_id, payload.name, payload.instructions,
                 json.dumps(payload.categories, ensure_ascii=False), payload.language, timestamp),
            )
        return {"id": profile_id, **payload.model_dump(), "revision": 1, "created_at": timestamp, "updated_at": timestamp}

    @router.get("/api/v1/profiles", tags=["Профили"], summary="Получить профили анализа")
    def list_profiles(limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        cursor_values = deps.decode_cursor(cursor)
        where = ""
        params: list[Any] = []
        if cursor_values:
            where = " WHERE (updated_at < ? OR (updated_at = ? AND id < ?))"
            params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
        with deps.db_factory() as connection:
            rows = connection.execute("SELECT * FROM profiles" + where + " ORDER BY updated_at DESC, id DESC LIMIT ?", (*params, limit + 1)).fetchall()
        has_next = len(rows) > limit
        rows = rows[:limit]
        result = []
        for row in rows:
            item = deps.row_dict(row)
            item["categories"] = json.loads(item["categories"])
            result.append(item)
        next_cursor = deps.encode_cursor(result[-1]["updated_at"], result[-1]["id"]) if has_next and result else None
        return {"items": result, "next_cursor": next_cursor}

    @router.get("/api/v1/profiles/{profile_id}", tags=["Профили"], summary="Получить профиль анализа")
    def get_profile(profile_id: str) -> dict[str, Any]:
        with deps.db_factory() as connection:
            row = connection.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Профиль не найден.")
        result = deps.row_dict(row)
        result["categories"] = json.loads(result["categories"] or "[]")
        return result

    @router.get("/api/v1/profiles/{profile_id}/revisions", tags=["Профили"], summary="Получить историю профиля")
    def list_profile_revisions(profile_id: str) -> list[dict[str, Any]]:
        with deps.db_factory() as connection:
            if not connection.execute("SELECT 1 FROM profiles WHERE id = ?", (profile_id,)).fetchone():
                raise HTTPException(404, "Профиль не найден.")
            rows = connection.execute("SELECT * FROM profile_revisions WHERE profile_id = ? ORDER BY revision DESC", (profile_id,)).fetchall()
        result = []
        for row in rows:
            item = deps.row_dict(row)
            item["categories"] = json.loads(item["categories"] or "[]")
            result.append(item)
        return result

    @router.post("/api/v1/profiles/{profile_id}/revisions/{revision}/restore", tags=["Профили"], summary="Восстановить ревизию профиля анализа")
    def restore_profile_revision(profile_id: str, revision: int) -> dict[str, Any]:
        timestamp = deps.now_factory()
        with deps.db_factory() as connection:
            current = connection.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
            if not current:
                raise HTTPException(404, "Профиль не найден.")
            source = connection.execute(
                "SELECT * FROM profile_revisions WHERE profile_id = ? AND revision = ?",
                (profile_id, revision),
            ).fetchone()
            if not source:
                raise HTTPException(404, "Ревизия профиля не найдена.")
            next_revision = int(current["revision"] or 1) + 1
            connection.execute(
                """INSERT INTO profile_revisions
                   (id, profile_id, revision, name, instructions, categories, language, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (str(uuid.uuid4()), profile_id, next_revision, source["name"], source["instructions"], source["categories"], source["language"], timestamp),
            )
            connection.execute(
                """UPDATE profiles
                   SET name = ?, instructions = ?, categories = ?, language = ?, revision = ?, updated_at = ?
                   WHERE id = ?""",
                (source["name"], source["instructions"], source["categories"], source["language"], next_revision, timestamp, profile_id),
            )
        return {"status": "restored", "restored_from_revision": revision, "revision": next_revision, "profile": get_profile(profile_id)}

    @router.patch("/api/v1/profiles/{profile_id}", tags=["Профили"], summary="Изменить профиль анализа")
    def update_profile(profile_id: str, payload: ProfileUpdate) -> dict[str, Any]:
        changes = payload.model_dump(exclude_unset=True)
        timestamp = deps.now_factory()
        with deps.db_factory() as connection:
            row = connection.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Профиль не найден.")
            if payload.expected_revision is not None and payload.expected_revision != row["revision"]:
                raise HTTPException(409, "REVISION_CONFLICT: профиль уже изменился.")
            name = changes.get("name", row["name"])
            instructions = changes.get("instructions", row["instructions"])
            categories = changes.get("categories", json.loads(row["categories"]))
            language = changes.get("language", row["language"])
            revision = row["revision"] + 1
            connection.execute(
                "INSERT INTO profile_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (str(uuid.uuid4()), profile_id, revision, name, instructions,
                 json.dumps(categories, ensure_ascii=False), language, timestamp),
            )
            connection.execute(
                "UPDATE profiles SET name = ?, instructions = ?, categories = ?, language = ?, revision = ?, updated_at = ? WHERE id = ?",
                (name, instructions, json.dumps(categories, ensure_ascii=False), language, revision, timestamp, profile_id),
            )
        with deps.db_factory() as connection:
            updated = connection.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
        result = deps.row_dict(updated)
        result["categories"] = json.loads(result["categories"] or "[]")
        return result

    return router
