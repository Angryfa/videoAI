"""HTTP routes for uploaded video and image materials."""

from __future__ import annotations

import hashlib
import json
import errno
import mimetypes
import secrets
import shutil
import sqlite3
import uuid
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse

from app.schemas import MediaTicketCreate, UUIDString
from app.logging_config import log_event


LOGGER = logging.getLogger("ai_video.assets_api")


@dataclass(frozen=True)
class AssetsRouterDependencies:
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
    inspect_media: Callable[[Path, str], dict[str, Any]]
    safe_name: Callable[[str], str]
    upload_dir: Path
    max_video_bytes: int
    max_image_bytes: int
    min_free_bytes: int
    video_types: set[str]
    image_types: set[str]
    current_user: Callable[[Optional[str]], dict[str, Any]]


def build_assets_router(deps: AssetsRouterDependencies) -> APIRouter:
    router = APIRouter()

    def normalize_optional_uuid(value: Optional[str], field_name: str) -> Optional[str]:
        """Validate multipart foreign keys before touching storage or SQLite."""
        if value is None or not value.strip():
            return None
        try:
            return str(uuid.UUID(value.strip()))
        except (AttributeError, TypeError, ValueError) as exc:
            raise HTTPException(422, f"{field_name} должен быть корректным UUID.") from exc

    @router.post("/api/v1/assets", status_code=201, tags=["Материалы"], summary="Загрузить видео или изображение")
    async def upload_asset(
        file: UploadFile = File(...),
        title: Optional[str] = Form(None),
        streamer_id: Optional[str] = Form(None),
        profile_id: Optional[str] = Form(None),
        source_url: Optional[str] = Form(None),
        recorded_at: Optional[str] = Form(None),
        idempotency_key: str = Header(..., alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        idempotency_key = deps.require_idempotency_key(idempotency_key)
        streamer_id = normalize_optional_uuid(streamer_id, "streamer_id")
        profile_id = normalize_optional_uuid(profile_id, "profile_id")
        content_type = file.content_type or mimetypes.guess_type(file.filename or "")[0] or ""
        if content_type not in deps.video_types | deps.image_types:
            raise HTTPException(415, "Поддерживаются MP4, JPEG и PNG.")
        if content_type in deps.video_types and not streamer_id:
            raise HTTPException(422, "Для видео нужно указать streamer_id.")
        limit = deps.max_image_bytes if content_type in deps.image_types else deps.max_video_bytes
        asset_id = str(uuid.uuid4())
        destination = deps.upload_dir / f"{asset_id}_{deps.safe_name(file.filename or 'upload')}"
        digest = hashlib.sha256()
        size = 0
        try:
            free_bytes = shutil.disk_usage(deps.upload_dir).free
            if free_bytes < deps.min_free_bytes:
                raise HTTPException(507, "Недостаточно свободного места для загрузки файла.")
            with destination.open("wb") as output:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        destination.unlink(missing_ok=True)
                        raise HTTPException(413, "Файл превышает допустимый размер.")
                    digest.update(chunk)
                    output.write(chunk)
        except OSError as exc:
            destination.unlink(missing_ok=True)
            if exc.errno == errno.ENOSPC:
                raise HTTPException(507, "Недостаточно свободного места для загрузки файла.") from exc
            raise HTTPException(500, "Не удалось сохранить загруженный файл.") from exc
        request_hash = deps.idempotency_hash({
            "filename": file.filename or "upload",
            "title": title or "",
            "streamer_id": streamer_id or "",
            "profile_id": profile_id or "",
            "source_url": source_url or "",
            "recorded_at": recorded_at or "",
            "content_type": content_type,
            "size_bytes": size,
            "sha256": digest.hexdigest(),
        })
        try:
            cached = deps.cached_idempotent_response(idempotency_key, "/api/v1/assets", request_hash)
        except HTTPException:
            destination.unlink(missing_ok=True)
            raise
        if cached is not None:
            destination.unlink(missing_ok=True)
            return cached
        try:
            media_info = deps.inspect_media(destination, content_type)
            timestamp = deps.now_factory()
            if recorded_at:
                from datetime import datetime, timezone

                try:
                    recorded_at = datetime.fromisoformat(recorded_at.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
                except ValueError as exc:
                    raise HTTPException(422, "recorded_at должен быть датой ISO 8601.") from exc
            with deps.db_factory() as connection:
                if streamer_id and not connection.execute("SELECT 1 FROM streamers WHERE id = ?", (streamer_id,)).fetchone():
                    raise HTTPException(404, "Стример не найден.")
                if profile_id:
                    profile = connection.execute("SELECT streamer_id FROM profiles WHERE id = ?", (profile_id,)).fetchone()
                    if not profile:
                        raise HTTPException(404, "Профиль анализа не найден.")
                    if profile["streamer_id"] and profile["streamer_id"] != streamer_id:
                        raise HTTPException(422, "Профиль анализа принадлежит другому стримеру.")
                connection.execute(
                    """INSERT INTO assets
                       (id, streamer_id, title, source_url, recorded_at, filename, media_type, size_bytes,
                        sha256, path, status, created_at, duration_sec, width, height,
                        video_codec, audio_codec, has_audio, technical_warnings)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (asset_id, streamer_id, title or file.filename or "Материал", source_url, recorded_at,
                     file.filename or "upload", content_type, size, digest.hexdigest(),
                     str(destination), "uploaded", timestamp, media_info["duration_sec"],
                     media_info["width"], media_info["height"], media_info["video_codec"],
                     media_info["audio_codec"], int(media_info["has_audio"]),
                     json.dumps(media_info["technical_warnings"], ensure_ascii=False)),
                )
            response = {"asset_id": asset_id, "status": "uploaded", "size_bytes": size, **media_info}
            deps.store_idempotent_response(idempotency_key, "/api/v1/assets", request_hash, response)
            log_event(
                LOGGER,
                "asset_uploaded",
                "Материал загружен и сохранён.",
                asset_id=asset_id,
                filename=file.filename or "upload",
                media_type=content_type,
                size_bytes=size,
                streamer_id=streamer_id,
            )
            return response
        except Exception:
            destination.unlink(missing_ok=True)
            deps.release_idempotent_response(idempotency_key, "/api/v1/assets", request_hash)
            raise

    @router.get("/api/v1/assets", tags=["Материалы"], summary="Получить список материалов")
    def list_assets(
        limit: int = 20,
        cursor: Optional[str] = None,
        streamer_id: Optional[str] = None,
        status: Optional[str] = None,
        recorded_from: Optional[str] = None,
        recorded_to: Optional[str] = None,
    ) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
        streamer_id = normalize_optional_uuid(streamer_id, "streamer_id")
        conditions: list[str] = []
        params: list[Any] = []
        if streamer_id:
            conditions.append("streamer_id = ?")
            params.append(streamer_id)
        if status:
            conditions.append("status = ?")
            params.append(status)
        if recorded_from:
            conditions.append("recorded_at >= ?")
            params.append(recorded_from)
        if recorded_to:
            conditions.append("recorded_at <= ?")
            params.append(recorded_to)
        cursor_values = deps.decode_cursor(cursor)
        if cursor_values:
            conditions.append("(created_at < ? OR (created_at = ? AND id < ?))")
            params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with deps.db_factory() as connection:
            rows = connection.execute(
                """SELECT id, streamer_id, title, source_url, recorded_at, filename, media_type, size_bytes,
                          sha256, status, created_at, duration_sec, width, height,
                          video_codec, audio_codec, has_audio, technical_warnings
                   FROM assets""" + where + " ORDER BY created_at DESC, id DESC LIMIT ?", (*params, limit + 1)
            ).fetchall()
        has_next = len(rows) > limit
        rows = rows[:limit]
        result = []
        for row in rows:
            item = deps.row_dict(row)
            item["technical_warnings"] = json.loads(item["technical_warnings"] or "[]")
            result.append(item)
        next_cursor = deps.encode_cursor(result[-1]["created_at"], result[-1]["id"]) if has_next and result else None
        return {"items": result, "next_cursor": next_cursor}

    @router.get("/api/v1/assets/{asset_id}", tags=["Материалы"], summary="Получить данные материала")
    def get_asset(asset_id: UUIDString) -> dict[str, Any]:
        with deps.db_factory() as connection:
            row = connection.execute(
                """SELECT id, streamer_id, title, source_url, recorded_at, filename, media_type,
                          size_bytes, sha256, status, created_at, duration_sec, width,
                          height, video_codec, audio_codec, has_audio, technical_warnings
                   FROM assets WHERE id = ?""",
                (asset_id,),
            ).fetchone()
        if not row:
            raise HTTPException(404, "Материал не найден.")
        item = deps.row_dict(row)
        item["technical_warnings"] = json.loads(item["technical_warnings"] or "[]")
        return item

    @router.post(
        "/api/v1/media/tickets",
        status_code=201,
        tags=["Материалы"],
        summary="Выдать временную ссылку для просмотра медиа",
        description=(
            "Создаёт короткоживущий URL для одного видео или кадра. "
            "Нативный браузерный плеер сможет отправлять Range-запросы по этой ссылке, "
            "не получая Bearer-токен."
        ),
    )
    def create_media_ticket(
        payload: MediaTicketCreate,
        authorization: Optional[str] = Header(None),
    ) -> dict[str, Any]:
        user = deps.current_user(authorization)
        if bool(payload.asset_id) == bool(payload.frame_id):
            raise HTTPException(422, "Нужно указать ровно один из asset_id или frame_id.")
        raw_ticket = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(raw_ticket.encode("utf-8")).hexdigest()
        created_at = datetime.now(timezone.utc)
        expires_at = created_at + timedelta(seconds=int(payload.ttl_seconds))
        with deps.db_factory() as connection:
            connection.execute(
                "DELETE FROM media_access_tickets WHERE expires_at <= ?",
                (created_at.isoformat(),),
            )
            if payload.asset_id:
                resource = connection.execute(
                    "SELECT id, filename, media_type, path FROM assets WHERE id = ?",
                    (payload.asset_id,),
                ).fetchone()
                if not resource:
                    raise HTTPException(404, "Материал не найден.")
                resource_id = str(resource["id"])
                asset_id, frame_id = resource_id, None
                ticket_media_type = str(resource["media_type"] or "application/octet-stream")
                ticket_filename = str(resource["filename"] or "media")
            else:
                resource = connection.execute(
                    """SELECT frames.id, frames.path, assets.filename, assets.media_type
                       FROM frames JOIN analyses ON analyses.id = frames.analysis_id
                       JOIN assets ON assets.id = analyses.asset_id
                       WHERE frames.id = ?""",
                    (payload.frame_id,),
                ).fetchone()
                if not resource:
                    raise HTTPException(404, "Кадр анализа не найден.")
                asset_id, frame_id = None, str(resource["id"])
                # A frame is a derived JPEG resource, not the source video's
                # media.  Keep ticket metadata aligned with the bytes served
                # by ``/media/tickets/{ticket}/content``.
                ticket_media_type = "image/jpeg"
                ticket_filename = "frame.jpg"
            if not resource["path"] or not Path(str(resource["path"])).is_file():
                raise HTTPException(404, "Файл медиа недоступен.")
            ticket_id = str(uuid.uuid4())
            connection.execute(
                """INSERT INTO media_access_tickets
                   (id, token_hash, user_id, asset_id, frame_id, expires_at, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    ticket_id,
                    token_hash,
                    user["id"],
                    asset_id,
                    frame_id,
                    expires_at.isoformat(),
                    created_at.isoformat(),
                ),
            )
        return {
            "ticket_id": ticket_id,
            "url": f"/api/v1/media/tickets/{raw_ticket}/content",
            "media_type": ticket_media_type,
            "filename": ticket_filename,
            "expires_at": expires_at.isoformat(),
        }

    def ranged_file_response(path: Path, media_type: str, request: Request, filename: Optional[str] = None) -> Response:
        """Serve a file with the byte-range semantics required by video players."""
        size = path.stat().st_size
        range_header = request.headers.get("range")
        headers = {"Accept-Ranges": "bytes"}
        if not range_header:
            return FileResponse(path, media_type=media_type, headers=headers, filename=filename)
        if not range_header.startswith("bytes=") or "," in range_header:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        value = range_header[6:].strip()
        try:
            start_text, end_text = value.split("-", 1)
            if start_text:
                start = int(start_text)
                end = int(end_text) if end_text else size - 1
            else:
                suffix_length = int(end_text)
                if suffix_length <= 0:
                    raise ValueError
                start = max(0, size - suffix_length)
                end = size - 1
            if start < 0 or start >= size or end < start:
                raise ValueError
            end = min(end, size - 1)
        except (TypeError, ValueError):
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})

        length = end - start + 1

        def content():
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = length
                while remaining:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk

        headers.update({"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(length)})
        if filename:
            headers["Content-Disposition"] = f'inline; filename="{deps.safe_name(filename)}"'
        return StreamingResponse(content(), status_code=206, media_type=media_type, headers=headers)

    @router.get(
        "/api/v1/media/tickets/{ticket}/content",
        tags=["Материалы"],
        summary="Открыть медиа по временной ссылке",
        description="Публичная только для короткого срока ссылка, выданная авторизованному пользователю; поддерживает Range.",
    )
    def media_ticket_content(ticket: str, request: Request) -> Response:
        token_hash = hashlib.sha256(ticket.encode("utf-8")).hexdigest()
        now_value = datetime.now(timezone.utc).isoformat()
        with deps.db_factory() as connection:
            row = connection.execute(
                """SELECT media_access_tickets.asset_id, media_access_tickets.frame_id,
                          media_access_tickets.expires_at,
                          assets.path AS asset_path, assets.filename AS asset_filename,
                          assets.media_type AS asset_media_type,
                          frames.path AS frame_path
                   FROM media_access_tickets
                   LEFT JOIN assets ON assets.id = media_access_tickets.asset_id
                   LEFT JOIN frames ON frames.id = media_access_tickets.frame_id
                   WHERE media_access_tickets.token_hash = ?""",
                (token_hash,),
            ).fetchone()
        if not row or str(row["expires_at"]) <= now_value:
            raise HTTPException(404, "Временная ссылка недействительна или истекла.")
        if row["frame_id"]:
            path = Path(str(row["frame_path"])) if row["frame_path"] else None
            media_type, filename = "image/jpeg", "frame.jpg"
        else:
            path = Path(str(row["asset_path"])) if row["asset_path"] else None
            media_type, filename = row["asset_media_type"], row["asset_filename"]
        if not path or not path.is_file():
            raise HTTPException(404, "Файл медиа недоступен.")
        response = ranged_file_response(path, media_type, request, filename)
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @router.get("/api/v1/assets/{asset_id}/content", tags=["Материалы"], summary="Открыть исходный материал")
    def asset_content(asset_id: UUIDString, request: Request) -> Response:
        with deps.db_factory() as connection:
            row = connection.execute("SELECT path, filename, media_type FROM assets WHERE id = ?", (asset_id,)).fetchone()
        if not row or not Path(row["path"]).is_file():
            raise HTTPException(404, "Файл материала не найден.")
        return ranged_file_response(Path(row["path"]), row["media_type"], request, row["filename"])

    @router.delete("/api/v1/assets/{asset_id}", status_code=204, tags=["Материалы"], summary="Удалить материал и его результаты")
    def delete_asset(asset_id: UUIDString) -> Response:
        with deps.db_factory() as connection:
            asset = connection.execute("SELECT path FROM assets WHERE id = ?", (asset_id,)).fetchone()
            if not asset:
                raise HTTPException(404, "Материал не найден.")
            analyses = connection.execute("SELECT id FROM analyses WHERE asset_id = ?", (asset_id,)).fetchall()
            analysis_ids = [row["id"] for row in analyses]
            # Preserve answer traceability: old chat answers stay in history, but
            # sources that point to the deleted material are explicitly marked as
            # unavailable instead of silently looking valid.
            questions = connection.execute("SELECT id, sources, warnings FROM questions WHERE sources <> '[]'").fetchall()
            for question in questions:
                try:
                    sources = json.loads(question["sources"] or "[]")
                except (TypeError, json.JSONDecodeError):
                    sources = []
                if not isinstance(sources, list):
                    continue
                changed = False
                for source in sources:
                    if isinstance(source, dict) and source.get("asset_id") == asset_id and not source.get("deleted"):
                        source["deleted"] = True
                        source["deleted_reason"] = "Материал удалён."
                        changed = True
                if changed:
                    try:
                        warnings = json.loads(question["warnings"] or "[]")
                    except (TypeError, json.JSONDecodeError):
                        warnings = []
                    if not isinstance(warnings, list):
                        warnings = []
                    if "Источник ответа удалён вместе с материалом." not in warnings:
                        warnings.append("Источник ответа удалён вместе с материалом.")
                    connection.execute(
                        "UPDATE questions SET sources = ?, warnings = ?, updated_at = ? WHERE id = ?",
                        (json.dumps(sources, ensure_ascii=False), json.dumps(warnings, ensure_ascii=False), deps.now_factory(), question["id"]),
                    )
            if analysis_ids:
                placeholders = ",".join("?" for _ in analysis_ids)
                connection.execute(f"DELETE FROM feedback WHERE target_id IN ({placeholders})", analysis_ids)
                connection.execute(f"DELETE FROM frames WHERE analysis_id IN ({placeholders})", analysis_ids)
                connection.execute(f"DELETE FROM segments WHERE analysis_id IN ({placeholders})", analysis_ids)
                connection.execute(f"DELETE FROM events WHERE analysis_id IN ({placeholders})", analysis_ids)
                connection.execute(f"DELETE FROM search_chunks WHERE analysis_id IN ({placeholders})", analysis_ids)
                connection.execute(f"DELETE FROM analysis_embeddings WHERE analysis_id IN ({placeholders})", analysis_ids)
                connection.execute(f"DELETE FROM jobs WHERE analysis_id IN ({placeholders})", analysis_ids)
                connection.execute(f"DELETE FROM analyses WHERE id IN ({placeholders})", analysis_ids)
                for analysis_id in analysis_ids:
                    shutil.rmtree(deps.upload_dir / "frames" / analysis_id, ignore_errors=True)
            connection.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
        Path(asset["path"]).unlink(missing_ok=True)
        log_event(LOGGER, "asset_deleted", "Материал и связанные результаты удалены.", asset_id=asset_id)
        return Response(status_code=204)

    return router
