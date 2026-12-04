"""Routes for analysis profiles and their revisions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

from fastapi import APIRouter, Header, HTTPException, Query

from app.schemas import ProfileCreate, ProfileUpdate, UUIDString


@dataclass(frozen=True)
class ProfileRouterDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    row_dict: Callable[[sqlite3.Row], dict[str, Any]]
    encode_cursor: Callable[[str, str], str]
    decode_cursor: Callable[[Optional[str]], Optional[tuple[str, str]]]
    current_user: Optional[Callable[[Optional[str]], dict[str, Any]]] = None


def build_profile_router(deps: ProfileRouterDependencies) -> APIRouter:
    router = APIRouter()

    def json_value(value: Any, default: Any) -> Any:
        if value is None:
            return default
        return value.model_dump() if hasattr(value, "model_dump") else value

    def decode_profile(item: dict[str, Any]) -> dict[str, Any]:
        for field, fallback in (("categories", []), ("topics", []), ("entities", []), ("term_dictionary", {})):
            try:
                item[field] = json.loads(item.get(field) or json.dumps(fallback))
            except (TypeError, json.JSONDecodeError):
                item[field] = fallback
        return item

    @router.post("/api/v1/profiles", status_code=201, tags=["Профили"], summary="Создать профиль анализа")
    def create_profile(payload: ProfileCreate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        profile_id = str(uuid.uuid4())
        timestamp = deps.now_factory()
        actor = deps.current_user(authorization) if deps.current_user and authorization else None
        author_id = actor.get("id") if actor else None
        with deps.db_factory() as connection:
            if payload.streamer_id and not connection.execute("SELECT 1 FROM streamers WHERE id = ?", (payload.streamer_id,)).fetchone():
                raise HTTPException(404, "Стример не найден.")
            connection.execute(
                """INSERT INTO profiles
                   (id, streamer_id, name, instructions, categories, language, topics,
                    entities, term_dictionary, response_format, author_id, revision, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)""",
                (profile_id, payload.streamer_id, payload.name, payload.instructions,
                 json.dumps([json_value(item, item) for item in payload.categories], ensure_ascii=False),
                 payload.language, json.dumps(payload.topics, ensure_ascii=False),
                 json.dumps(payload.entities, ensure_ascii=False), json.dumps(payload.term_dictionary, ensure_ascii=False),
                 payload.response_format, author_id, timestamp, timestamp),
            )
            connection.execute(
                """INSERT INTO profile_revisions
                   (id, profile_id, revision, name, instructions, categories, language,
                    topics, entities, term_dictionary, response_format, author_id, created_at)
                   VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (str(uuid.uuid4()), profile_id, payload.name, payload.instructions,
                 json.dumps([json_value(item, item) for item in payload.categories], ensure_ascii=False),
                 payload.language, json.dumps(payload.topics, ensure_ascii=False),
                 json.dumps(payload.entities, ensure_ascii=False), json.dumps(payload.term_dictionary, ensure_ascii=False),
                 payload.response_format, author_id, timestamp),
            )
        return {"id": profile_id, **payload.model_dump(), "author_id": author_id, "revision": 1, "created_at": timestamp, "updated_at": timestamp}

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
            result.append(decode_profile(item))
        next_cursor = deps.encode_cursor(result[-1]["updated_at"], result[-1]["id"]) if has_next and result else None
        return {"items": result, "next_cursor": next_cursor}

    @router.get("/api/v1/profiles/{profile_id}", tags=["Профили"], summary="Получить профиль анализа")
    def get_profile(profile_id: UUIDString) -> dict[str, Any]:
        with deps.db_factory() as connection:
            row = connection.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Профиль не найден.")
        result = deps.row_dict(row)
        return decode_profile(result)

    @router.get("/api/v1/profiles/{profile_id}/revisions", tags=["Профили"], summary="Получить историю профиля")
    def list_profile_revisions(profile_id: UUIDString) -> list[dict[str, Any]]:
        with deps.db_factory() as connection:
            if not connection.execute("SELECT 1 FROM profiles WHERE id = ?", (profile_id,)).fetchone():
                raise HTTPException(404, "Профиль не найден.")
            rows = connection.execute("SELECT * FROM profile_revisions WHERE profile_id = ? ORDER BY revision DESC", (profile_id,)).fetchall()
        result = []
        for row in rows:
            item = deps.row_dict(row)
            result.append(decode_profile(item))
        return result

    @router.post("/api/v1/profiles/{profile_id}/revisions/{revision}/restore", tags=["Профили"], summary="Восстановить ревизию профиля анализа")
    def restore_profile_revision(
        profile_id: UUIDString,
        revision: int,
        expected_revision: int = Query(..., ge=1, description="Текущая ревизия профиля, которую клиент видел перед восстановлением."),
        authorization: Optional[str] = Header(None),
    ) -> dict[str, Any]:
        timestamp = deps.now_factory()
        with deps.db_factory() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
            if not current:
                raise HTTPException(404, "Профиль не найден.")
            if expected_revision != current["revision"]:
                raise HTTPException(409, "REVISION_CONFLICT: профиль уже изменился.")
            source = connection.execute(
                "SELECT * FROM profile_revisions WHERE profile_id = ? AND revision = ?",
                (profile_id, revision),
            ).fetchone()
            if not source:
                raise HTTPException(404, "Ревизия профиля не найдена.")
            next_revision = int(current["revision"] or 1) + 1
            actor = deps.current_user(authorization) if deps.current_user and authorization else None
            author_id = actor.get("id") if actor else current["author_id"]
            connection.execute(
                """INSERT INTO profile_revisions
                   (id, profile_id, revision, name, instructions, categories, language,
                    topics, entities, term_dictionary, response_format, author_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (str(uuid.uuid4()), profile_id, next_revision, source["name"], source["instructions"], source["categories"], source["language"], source["topics"], source["entities"], source["term_dictionary"], source["response_format"], author_id, timestamp),
            )
            connection.execute(
                """UPDATE profiles
                   SET name = ?, instructions = ?, categories = ?, language = ?, topics = ?, entities = ?, term_dictionary = ?, response_format = ?, author_id = ?, revision = ?, updated_at = ?
                   WHERE id = ?""",
                (source["name"], source["instructions"], source["categories"], source["language"], source["topics"], source["entities"], source["term_dictionary"], source["response_format"], author_id, next_revision, timestamp, profile_id),
            )
        return {"status": "restored", "restored_from_revision": revision, "revision": next_revision, "profile": get_profile(profile_id)}

    @router.patch("/api/v1/profiles/{profile_id}", tags=["Профили"], summary="Изменить профиль анализа")
    def update_profile(profile_id: UUIDString, payload: ProfileUpdate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        changes = payload.model_dump(exclude_unset=True)
        timestamp = deps.now_factory()
        with deps.db_factory() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Профиль не найден.")
            if payload.expected_revision is not None and payload.expected_revision != row["revision"]:
                raise HTTPException(409, "REVISION_CONFLICT: профиль уже изменился.")
            actor = deps.current_user(authorization) if deps.current_user and authorization else None
            author_id = actor.get("id") if actor else row["author_id"]
            name = changes.get("name", row["name"])
            instructions = changes.get("instructions", row["instructions"])
            categories = changes.get("categories", json.loads(row["categories"]))
            language = changes.get("language", row["language"])
            topics = changes.get("topics", json.loads(row["topics"] or "[]"))
            entities = changes.get("entities", json.loads(row["entities"] or "[]"))
            term_dictionary = changes.get("term_dictionary", json.loads(row["term_dictionary"] or "{}"))
            response_format = changes.get("response_format", row["response_format"])
            revision = row["revision"] + 1
            connection.execute(
                """INSERT INTO profile_revisions
                   (id, profile_id, revision, name, instructions, categories, language,
                    topics, entities, term_dictionary, response_format, author_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (str(uuid.uuid4()), profile_id, revision, name, instructions,
                 json.dumps([json_value(item, item) for item in categories], ensure_ascii=False), language,
                 json.dumps(topics, ensure_ascii=False), json.dumps(entities, ensure_ascii=False),
                 json.dumps(term_dictionary, ensure_ascii=False), response_format, author_id, timestamp),
            )
            connection.execute(
                """UPDATE profiles SET name = ?, instructions = ?, categories = ?, language = ?,
                   topics = ?, entities = ?, term_dictionary = ?, response_format = ?,
                   author_id = ?, revision = ?, updated_at = ? WHERE id = ?""",
                (name, instructions, json.dumps([json_value(item, item) for item in categories], ensure_ascii=False), language,
                 json.dumps(topics, ensure_ascii=False), json.dumps(entities, ensure_ascii=False),
                 json.dumps(term_dictionary, ensure_ascii=False), response_format, author_id, revision, timestamp, profile_id),
            )
        with deps.db_factory() as connection:
            updated = connection.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
        result = deps.row_dict(updated)
        return decode_profile(result)

    return router
