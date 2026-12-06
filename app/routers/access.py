"""Authentication and administrator route group."""

from __future__ import annotations

import hashlib
import re
import secrets
import subprocess
import sys
import sqlite3
import uuid
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Header, HTTPException, Response
from fastapi.responses import FileResponse

from app.schemas import AccessUpdate, AdminLogsResponse, LoginCreate, PasswordChange, PasswordChangeResponse, UserCreate, UUIDString
from app.services.processes import run_process
from app.logging_config import read_log_entries
from app.logging_config import log_event
from app.security.auth import is_weak_password


LOGGER = logging.getLogger("ai_video.access_api")


@dataclass(frozen=True)
class AccessRouterDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    row_dict: Callable[[sqlite3.Row], dict[str, Any]]
    encode_cursor: Callable[[str, str], str]
    decode_cursor: Callable[[Optional[str]], Optional[tuple[str, str]]]
    password_hash: Callable[[str], str]
    password_matches: Callable[[str, str], bool]
    current_user: Callable[[Optional[str]], dict[str, Any]]
    require_admin: Callable[[Optional[str]], dict[str, Any]]
    data_dir: Path
    project_root: Path
    log_file: Optional[Path] = None


def build_access_router(dependencies: AccessRouterDependencies) -> APIRouter:
    """Build auth/admin routes while keeping application services injectable."""
    router = APIRouter()
    db = dependencies.db_factory
    now = dependencies.now_factory
    row_dict = dependencies.row_dict

    @router.post(
        "/api/v1/auth/register",
        status_code=201,
        tags=["Авторизация"],
        summary="Создать пользователя (только администратор)",
        description="Регистрация закрыта: новый пользователь создаётся только авторизованным администратором.",
    )
    def register_user(payload: UserCreate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        dependencies.require_admin(authorization)
        user_id = str(uuid.uuid4())
        timestamp = now()
        with db() as connection:
            try:
                connection.execute(
                    "INSERT INTO users (id, username, password_hash, role, created_at, updated_at, access_enabled) VALUES (?, ?, ?, ?, ?, ?, 1)",
                    (user_id, payload.username, dependencies.password_hash(payload.password), payload.role, timestamp, timestamp),
                )
            except sqlite3.IntegrityError as exc:
                raise HTTPException(409, "Пользователь с таким именем уже существует.") from exc
        return {"id": user_id, "username": payload.username, "role": payload.role, "created_at": timestamp}

    @router.post("/api/v1/auth/token", tags=["Авторизация"], summary="Получить API-токен")
    def create_token(payload: LoginCreate) -> dict[str, Any]:
        with db() as connection:
            user = connection.execute("SELECT * FROM users WHERE username = ?", (payload.username,)).fetchone()
            if not user or not dependencies.password_matches(payload.password, user["password_hash"]):
                log_event(LOGGER, "authentication_failed", "Неудачная попытка входа.", level=logging.WARNING, username=payload.username)
                raise HTTPException(401, "Неверное имя пользователя или пароль.")
            if not user["access_enabled"]:
                log_event(LOGGER, "authentication_denied", "Вход запрещён: доступ пользователя отключён.", level=logging.WARNING, user_id=user["id"], username=user["username"])
                raise HTTPException(403, "Доступ пользователя отключён администратором.")
            raw_token = secrets.token_urlsafe(32)
            timestamp = now()
            connection.execute(
                "INSERT INTO api_tokens VALUES (?, ?, ?, ?, ?, NULL)",
                (str(uuid.uuid4()), user["id"], hashlib.sha256(raw_token.encode()).hexdigest(), raw_token[:8], timestamp),
            )
        log_event(LOGGER, "token_issued", "Выдан новый API-токен.", user_id=user["id"], username=user["username"], role=user["role"])
        return {"access_token": raw_token, "token_type": "bearer", "username": user["username"], "role": user["role"], "access_enabled": bool(user["access_enabled"])}

    @router.get("/api/v1/auth/me", tags=["Авторизация"], summary="Проверить API-токен")
    def auth_me(authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        return dependencies.current_user(authorization)

    @router.post("/api/v1/auth/revoke", tags=["Авторизация"], summary="Отозвать текущий API-токен")
    def revoke_token(authorization: Optional[str] = Header(None)) -> dict[str, str]:
        dependencies.current_user(authorization)
        raw_token = authorization.split(" ", 1)[1].strip() if authorization else ""
        with db() as connection:
            connection.execute(
                "UPDATE api_tokens SET revoked_at = ? WHERE token_hash = ?",
                (now(), hashlib.sha256(raw_token.encode()).hexdigest()),
            )
        return {"status": "revoked"}

    @router.post(
        "/api/v1/auth/password",
        tags=["Авторизация"],
        summary="Сменить пароль текущего пользователя",
        description="Проверяет текущий пароль, сохраняет новый и отзывает остальные токены пользователя.",
    )
    def change_password(payload: PasswordChange, authorization: Optional[str] = Header(None)) -> PasswordChangeResponse:
        user = dependencies.current_user(authorization)
        with db() as connection:
            credential_row = connection.execute(
                "SELECT password_hash FROM users WHERE id = ?", (user["id"],)
            ).fetchone()
        if not credential_row or not dependencies.password_matches(payload.current_password, credential_row["password_hash"]):
            raise HTTPException(401, "Текущий пароль указан неверно.")
        if is_weak_password(payload.new_password):
            raise HTTPException(422, "Новый пароль слишком легко угадать.")
        raw_token = authorization.split(" ", 1)[1].strip() if authorization else ""
        current_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        timestamp = now()
        with db() as connection:
            connection.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (dependencies.password_hash(payload.new_password), timestamp, user["id"]),
            )
            # Keep the caller's token usable for the response, but invalidate
            # every older token so password rotation really closes sessions.
            connection.execute(
                "UPDATE api_tokens SET revoked_at = ? WHERE user_id = ? AND token_hash <> ? AND revoked_at IS NULL",
                (timestamp, user["id"], current_hash),
            )
        return PasswordChangeResponse(status="password_changed")

    @router.get("/api/v1/admin/users", tags=["Администрирование"], summary="Список пользователей для администратора")
    def admin_users(limit: int = 20, cursor: Optional[str] = None, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        dependencies.require_admin(authorization)
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        cursor_values = dependencies.decode_cursor(cursor)
        query = """SELECT users.id, users.username, users.role, users.access_enabled, users.created_at,
                          (SELECT COUNT(*) FROM api_tokens WHERE api_tokens.user_id = users.id AND api_tokens.revoked_at IS NULL) AS active_token_count
                   FROM users"""
        params: list[Any] = []
        if cursor_values:
            query += " WHERE (users.created_at > ? OR (users.created_at = ? AND users.id > ?))"
            params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
        query += " ORDER BY users.created_at ASC, users.id ASC LIMIT ?"
        params.append(limit + 1)
        with db() as connection:
            rows = connection.execute(query, params).fetchall()
        has_next = len(rows) > limit
        items = [row_dict(row) for row in rows[:limit]]
        next_cursor = dependencies.encode_cursor(items[-1]["created_at"], items[-1]["id"]) if has_next and items else None
        return {"items": items, "next_cursor": next_cursor}

    @router.get(
        "/api/v1/admin/logs",
        tags=["Администрирование"],
        summary="Прочитать эксплуатационный журнал",
        description="Возвращает последние структурированные события запуска, worker-цикла и заданий. Секреты в журнал не записываются.",
        response_model=AdminLogsResponse,
    )
    def admin_logs(
        limit: int = 200,
        level: Optional[str] = None,
        event: Optional[str] = None,
        authorization: Optional[str] = Header(None),
    ) -> dict[str, Any]:
        dependencies.require_admin(authorization)
        if not 1 <= limit <= 1_000:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 1000.")
        if level and level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise HTTPException(422, "Параметр level должен быть DEBUG, INFO, WARNING, ERROR или CRITICAL.")
        path = dependencies.log_file or (dependencies.data_dir / "logs" / "application.jsonl")
        return {"items": read_log_entries(path, limit=limit, level=level, event=event), "log_file": str(path.name)}

    @router.get("/api/v1/admin/tokens", tags=["Администрирование"], summary="Список токенов для администратора")
    def admin_tokens(limit: int = 20, cursor: Optional[str] = None, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        dependencies.require_admin(authorization)
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        cursor_values = dependencies.decode_cursor(cursor)
        cursor_sql = ""
        cursor_params: list[Any] = []
        if cursor_values:
            cursor_sql = " WHERE (api_tokens.created_at < ? OR (api_tokens.created_at = ? AND api_tokens.id < ?))"
            cursor_params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
        with db() as connection:
            rows = connection.execute(
                """SELECT api_tokens.id, api_tokens.user_id, users.username, users.role, api_tokens.token_prefix,
                          api_tokens.created_at, api_tokens.revoked_at, users.access_enabled,
                          (SELECT COUNT(*) FROM api_tokens active_tokens
                           WHERE active_tokens.user_id = api_tokens.user_id AND active_tokens.revoked_at IS NULL) AS active_token_count
                   FROM api_tokens JOIN users ON users.id = api_tokens.user_id""" + cursor_sql +
                " ORDER BY api_tokens.created_at DESC, api_tokens.id DESC LIMIT ?",
                (*cursor_params, limit + 1),
            ).fetchall()
        items = [row_dict(row) for row in rows]
        has_next = len(items) > limit
        items = items[:limit]
        with db() as connection:
            active_count = connection.execute("SELECT COUNT(*) FROM api_tokens JOIN users ON users.id = api_tokens.user_id WHERE api_tokens.revoked_at IS NULL AND users.access_enabled = 1").fetchone()[0]
            revoked_count = connection.execute("SELECT COUNT(*) FROM api_tokens WHERE revoked_at IS NOT NULL").fetchone()[0]
        next_cursor = dependencies.encode_cursor(items[-1]["created_at"], items[-1]["id"]) if has_next and items else None
        return {"items": items, "next_cursor": next_cursor, "active_count": active_count, "revoked_count": revoked_count}

    @router.patch("/api/v1/admin/users/{user_id}/access", tags=["Администрирование"], summary="Изменить доступ пользователя")
    def admin_update_access(user_id: UUIDString, payload: AccessUpdate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        dependencies.require_admin(authorization)
        with db() as connection:
            target = connection.execute("SELECT id, role FROM users WHERE id = ?", (user_id,)).fetchone()
            if not target:
                raise HTTPException(404, "Пользователь не найден.")
            if not payload.enabled and target["role"] == "admin":
                admin_count = connection.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND access_enabled = 1").fetchone()[0]
                if admin_count <= 1:
                    raise HTTPException(409, "Нельзя отключить единственного активного администратора.")
            cursor = connection.execute("UPDATE users SET access_enabled = ?, updated_at = ? WHERE id = ?", (1 if payload.enabled else 0, now(), user_id))
            if cursor.rowcount == 0:
                raise HTTPException(404, "Пользователь не найден.")
            row = connection.execute("SELECT id, username, role, access_enabled FROM users WHERE id = ?", (user_id,)).fetchone()
        return row_dict(row)

    @router.post("/api/v1/admin/users/{user_id}/tokens", status_code=201, tags=["Администрирование"], summary="Выдать новый токен пользователю")
    def admin_issue_token(user_id: UUIDString, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        dependencies.require_admin(authorization)
        raw_token = secrets.token_urlsafe(32)
        timestamp = now()
        token_id = str(uuid.uuid4())
        with db() as connection:
            user = connection.execute("SELECT id, username, role, access_enabled FROM users WHERE id = ?", (user_id,)).fetchone()
            if not user:
                raise HTTPException(404, "Пользователь не найден.")
            connection.execute(
                "INSERT INTO api_tokens VALUES (?, ?, ?, ?, ?, NULL)",
                (token_id, user_id, hashlib.sha256(raw_token.encode()).hexdigest(), raw_token[:8], timestamp),
            )
        log_event(LOGGER, "admin_token_issued", "Администратор выдал токен пользователю.", user_id=user_id, token_id=token_id)
        return {"id": token_id, "user_id": user_id, "username": user["username"], "role": user["role"], "access_enabled": bool(user["access_enabled"]), "access_token": raw_token, "token_type": "bearer", "created_at": timestamp}

    @router.patch("/api/v1/admin/tokens/{token_id}/revoke", tags=["Администрирование"], summary="Запретить токен")
    def admin_revoke_token(token_id: UUIDString, authorization: Optional[str] = Header(None)) -> dict[str, str]:
        dependencies.require_admin(authorization)
        with db() as connection:
            token = connection.execute(
                """SELECT api_tokens.user_id, users.role
                   FROM api_tokens JOIN users ON users.id = api_tokens.user_id
                   WHERE api_tokens.id = ? AND api_tokens.revoked_at IS NULL""",
                (token_id,),
            ).fetchone()
            if not token:
                raise HTTPException(404, "Активный токен не найден.")
            if token["role"] == "admin":
                active_count = connection.execute("SELECT COUNT(*) FROM api_tokens WHERE user_id = ? AND revoked_at IS NULL", (token["user_id"],)).fetchone()[0]
                if active_count <= 1:
                    raise HTTPException(409, "Нельзя отозвать единственный активный токен администратора.")
            cursor = connection.execute("UPDATE api_tokens SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL", (now(), token_id))
            if cursor.rowcount == 0:
                raise HTTPException(404, "Активный токен не найден.")
        log_event(LOGGER, "admin_token_revoked", "Администратор отозвал токен.", token_id=token_id)
        return {"status": "revoked"}

    @router.delete("/api/v1/admin/tokens/{token_id}", status_code=204, tags=["Администрирование"], summary="Удалить токен")
    def admin_delete_token(token_id: UUIDString, authorization: Optional[str] = Header(None)) -> Response:
        dependencies.require_admin(authorization)
        with db() as connection:
            token = connection.execute(
                """SELECT api_tokens.user_id, users.role, api_tokens.revoked_at
                   FROM api_tokens JOIN users ON users.id = api_tokens.user_id
                   WHERE api_tokens.id = ?""",
                (token_id,),
            ).fetchone()
            if not token:
                raise HTTPException(404, "Токен не найден.")
            if token["role"] == "admin" and token["revoked_at"] is None:
                active_count = connection.execute("SELECT COUNT(*) FROM api_tokens WHERE user_id = ? AND revoked_at IS NULL", (token["user_id"],)).fetchone()[0]
                if active_count <= 1:
                    raise HTTPException(409, "Нельзя удалить единственный активный токен администратора.")
            cursor = connection.execute("DELETE FROM api_tokens WHERE id = ?", (token_id,))
            if cursor.rowcount == 0:
                raise HTTPException(404, "Токен не найден.")
        log_event(LOGGER, "admin_token_deleted", "Администратор удалил токен.", token_id=token_id)
        return Response(status_code=204)

    @router.post("/api/v1/admin/backup", tags=["Администрирование"], summary="Создать и проверить резервную копию")
    def admin_backup(authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        dependencies.require_admin(authorization)
        backup_dir = dependencies.data_dir / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        archive_path = backup_dir / f"backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.tar.gz"
        script_path = dependencies.project_root / "scripts" / "backup.py"
        try:
            completed = run_process(
                [sys.executable, str(script_path), "backup", "--output", str(archive_path)],
                cwd=str(dependencies.project_root),
                timeout=600,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            archive_path.unlink(missing_ok=True)
            raise HTTPException(504, "Создание резервной копии превысило лимит времени.") from exc
        if completed.returncode != 0 or not archive_path.exists():
            archive_path.unlink(missing_ok=True)
            detail = (completed.stderr or completed.stdout or "Не удалось создать резервную копию.").strip()
            raise HTTPException(500, detail[-1000:])
        return {"status": "completed", "filename": archive_path.name, "size_bytes": archive_path.stat().st_size, "verified": "Проверка пройдена" in completed.stdout}

    @router.get("/api/v1/admin/backups", tags=["Администрирование"], summary="Список резервных копий")
    def admin_backups(authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        dependencies.require_admin(authorization)
        backup_dir = dependencies.data_dir / "backups"
        if not backup_dir.exists():
            return {"items": []}
        items = []
        for path in sorted(backup_dir.glob("backup-*.tar.gz"), key=lambda item: item.stat().st_mtime, reverse=True):
            stat = path.stat()
            items.append({"filename": path.name, "size_bytes": stat.st_size, "created_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()})
        return {"items": items}

    @router.get("/api/v1/admin/backups/{filename}/download", tags=["Администрирование"], summary="Скачать резервную копию")
    def download_admin_backup(filename: str, authorization: Optional[str] = Header(None)) -> FileResponse:
        dependencies.require_admin(authorization)
        if not re.fullmatch(r"backup-\d{8}-\d{6}\.tar\.gz", filename):
            raise HTTPException(422, "Недопустимое имя резервной копии.")
        archive_path = (dependencies.data_dir / "backups" / filename).resolve()
        backup_dir = (dependencies.data_dir / "backups").resolve()
        if archive_path.parent != backup_dir or not archive_path.is_file():
            raise HTTPException(404, "Резервная копия не найдена.")
        return FileResponse(archive_path, media_type="application/gzip", filename=filename)

    @router.post("/api/v1/admin/backups/{filename}/verify", tags=["Администрирование"], summary="Проверить резервную копию")
    def verify_admin_backup(filename: str, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
        dependencies.require_admin(authorization)
        if not re.fullmatch(r"backup-\d{8}-\d{6}\.tar\.gz", filename):
            raise HTTPException(422, "Недопустимое имя резервной копии.")
        archive_path = (dependencies.data_dir / "backups" / filename).resolve()
        backup_dir = (dependencies.data_dir / "backups").resolve()
        if archive_path.parent != backup_dir or not archive_path.is_file():
            raise HTTPException(404, "Резервная копия не найдена.")
        script_path = dependencies.project_root / "scripts" / "backup.py"
        try:
            completed = run_process(
                [sys.executable, str(script_path), "verify", str(archive_path)],
                cwd=str(dependencies.project_root),
                timeout=600,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise HTTPException(504, "Проверка резервной копии превысила лимит времени.") from exc
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "Проверка резервной копии не пройдена.").strip()
            raise HTTPException(422, detail[-1000:])
        stat = archive_path.stat()
        return {"status": "verified", "filename": filename, "size_bytes": stat.st_size, "verified_at": now()}

    return router


__all__ = ["AccessRouterDependencies", "build_access_router"]
