from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import mimetypes
import os
import re
import shutil
import secrets
import subprocess
import sqlite3
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from app.models import (
    run_qwen_embedding,
    run_qwen_image_question,
    run_qwen_question,
    run_qwen_visual,
    parse_qwen_visual_result,
    run_whisper_transcription,
    run_yamnet_events,
)


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "app.db"
STATIC_DIR = ROOT / "static"
MODEL_CONFIG_PATH = ROOT / "config" / "model.json"
APP_CONFIG_PATH = ROOT / "config" / "app.json"
LOGGER = logging.getLogger("ai_video")


def app_config() -> dict[str, Any]:
    defaults: dict[str, Any] = {"auth_required": False, "design": "default", "max_active_jobs": 8}
    try:
        with APP_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
            loaded = json.load(config_file)
        if isinstance(loaded, dict):
            defaults.update(loaded)
    except (OSError, json.JSONDecodeError):
        pass
    return defaults


def ensure_queue_capacity() -> None:
    """Reject new work explicitly instead of allowing an unbounded queue."""
    limit = max(1, int(app_config().get("max_active_jobs", 8)))
    with db() as connection:
        active = connection.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')").fetchone()[0]
    if active >= limit:
        raise HTTPException(429, f"Очередь заданий заполнена (лимит: {limit}). Повторите позже.", headers={"Retry-After": "30"})


env_auth_required = os.environ.get("AUTH_REQUIRED")
AUTH_REQUIRED = (env_auth_required.lower() in {"1", "true", "yes"}) if env_auth_required is not None else bool(app_config()["auth_required"])
MAX_VIDEO_BYTES = 500 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
VIDEO_TYPES = {"video/mp4"}
IMAGE_TYPES = {"image/jpeg", "image/png"}
WORKER_STARTED = False

app = FastAPI(
    title="Сервис анализа видео и база знаний",
    version="0.1.0",
    description=(
        "Локальный API для загрузки видеоматериалов, постановки заданий анализа "
        "и вопросов по накопленным результатам. Поддерживаются визуальный анализ "
        "Qwen через MLX-VLM, транскрипция Whisper, семантический поиск Qwen "
        "Embedding и распознавание звуковых событий YAMNet."
    ),
    openapi_tags=[
        {"name": "Общее", "description": "Общие настройки, состояние и готовность сервиса. Эти методы не относятся к конкретному пользователю."},
        {"name": "Авторизация", "description": "Регистрация, получение, проверка и отзыв пользовательских API-токенов."},
        {"name": "Администрирование", "description": "Управление пользователями, их доступом и токенами. Требуется токен администратора."},
        {"name": "Стримеры", "description": "Карточки стримеров и их сведения."},
        {"name": "Профили", "description": "Редактируемые правила анализа."},
        {"name": "Знания", "description": "Пользовательские факты и заметки."},
        {"name": "Обратная связь", "description": "Подтверждение, исправление и экспорт результатов."},
        {"name": "Материалы", "description": "Загрузка и список видео и изображений."},
        {"name": "Анализ", "description": "Задания анализа и их результаты."},
        {"name": "Вопросы", "description": "Вопросы по сохранённым материалам."},
    ],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _swagger_example(path: str, method: str, status: str) -> dict[str, Any]:
    """Return a small, representative response example for the generated contract."""
    if path == "/api/v1/health":
        return {"status": "ok", "database": "sqlite", "model_runtime": "mlx-vlm"}
    if path == "/api/v1/ready":
        return {"status": "ready", "checks": {"database": "ok", "storage": "ok", "model_runtime": "ok"}}
    if path.endswith("/auth/token"):
        return {"access_token": "eyJ...example...", "token_type": "bearer", "username": "Admin", "role": "admin", "access_enabled": True}
    if path.endswith("/auth/me"):
        return {"id": "uuid", "username": "Admin", "role": "admin", "access_enabled": True}
    if method == "get" and (path.endswith("s") or "/revisions" in path or path.endswith("/segments") or path.endswith("/events") or path.endswith("/frames")):
        return {"items": [], "next_cursor": None}
    if method == "delete" or status == "204":
        return {}
    if method == "post" and (path.endswith("/analyses") or path.endswith("/questions") or "/cancel" in path or "/retry" in path):
        return {"status": "queued", "job_id": "uuid"}
    if path.endswith("/knowledge") and method == "post":
        return {"id": "uuid", "job_id": "uuid", "status": "queued", "revision": 1}
    if path.startswith("/api/v1/knowledge/") and method == "patch":
        return {"id": "uuid", "job_id": "uuid", "status": "queued", "revision": 2}
    if "/content" in path:
        return {"content_type": "video/mp4", "description": "Бинарное содержимое файла"}
    return {"id": "uuid", "status": "completed"}


def _error_response(description: str, code: str = "HTTP_400") -> dict[str, Any]:
    return {
        "description": description,
        "content": {
            "application/json": {
                "schema": {"$ref": "#/components/schemas/ErrorResponse"},
                "example": {"error": {"code": code, "message": description, "details": {}, "request_id": "uuid"}, "detail": description},
            }
        },
    }


def custom_openapi() -> dict[str, Any]:
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=(
            app.description
            + "\n\nАвторизация: передайте `Authorization: Bearer <токен>`. Для создания материала, анализа и вопроса обязателен уникальный `Idempotency-Key`. Долгие операции возвращают `202` и `job_id`; состояние проверяется через `/api/v1/jobs/{job_id}`."
        ),
        routes=app.routes,
        tags=app.openapi_tags,
    )
    components = schema.setdefault("components", {})
    components.setdefault("securitySchemes", {})["BearerAuth"] = {
        "type": "http",
        "scheme": "bearer",
        "bearerFormat": "API token",
        "description": "API-токен из `POST /api/v1/auth/token`. Не передавайте токен в URL.",
    }
    components.setdefault("schemas", {})["ErrorResponse"] = {
        "type": "object",
        "description": "Единый формат ошибки API.",
        "properties": {
            "error": {"type": "object", "properties": {"code": {"type": "string", "example": "HTTP_404"}, "message": {"type": "string"}, "details": {"type": "object"}, "request_id": {"type": "string", "format": "uuid"}}, "required": ["code", "message", "details", "request_id"]},
            "detail": {"description": "Обратная совместимость с клиентами.", "type": "string"},
        },
        "required": ["error", "detail"],
        "example": {"error": {"code": "HTTP_404", "message": "Материал не найден.", "details": {}, "request_id": "uuid"}, "detail": "Материал не найден."},
    }
    schema_examples = {
        "UserCreate": {"username": "user1", "password": "strong-password", "role": "member"},
        "LoginCreate": {"username": "Admin", "password": "qwerty"},
        "StreamerCreate": {"display_name": "Тестовый стример", "aliases": ["test"], "channels": ["https://example.com"], "description": "Описание"},
        "ProfileCreate": {"name": "Проверка жестов", "streamer_id": "uuid", "instructions": "Опишите последовательность жестов с таймкодами.", "categories": ["visual"], "language": "ru"},
        "AnalysisCreate": {"asset_id": "uuid", "profile_id": "uuid"},
        "QuestionCreate": {"question": "Сравни последовательность жестов в двух видео.", "mode": "knowledge", "asset_ids": ["uuid"]},
        "FeedbackCreate": {"target_type": "analysis", "target_id": "uuid", "action": "confirm", "expected_revision": 1, "comment": "Результат проверен."},
        "AccessUpdate": {"enabled": True},
        "KnowledgeCreate": {"text": "Видео 1 показывает жесты от одного до пяти пальцев.", "kind": "user_note", "streamer_id": "uuid", "source": "Ввод пользователя"},
    }
    for name, example in schema_examples.items():
        if name in components["schemas"]:
            components["schemas"][name]["examples"] = [example]

    public = {"/api/v1/config/ui", "/api/v1/health", "/api/v1/auth/register", "/api/v1/auth/token"}
    descriptions = {
        "/api/v1/auth/token": "Проверяет логин и пароль и выдаёт Bearer API-токен. Секрет токена показывается только в этом ответе.",
        "/api/v1/assets": "Принимает MP4/JPEG/PNG через multipart/form-data и возвращает метаданные сохранённого материала.",
        "/api/v1/analyses": "Создаёт асинхронное задание анализа. После ответа 202 отслеживайте job_id до стадии completed или failed.",
        "/api/v1/questions": "Ставит вопрос по сохранённым материалам в очередь. Передайте conversation_id, чтобы продолжить существующий диалог.",
        "/api/v1/jobs": "Возвращает пагинированный список заданий. Используйте type=analysis или type=question, status, limit и cursor.",
        "/api/v1/feedback": "Подтверждает, отклоняет или исправляет результат; expected_revision защищает от перезаписи чужого изменения.",
    }
    for path, operations in schema["paths"].items():
        for method, operation in operations.items():
            if method not in {"get", "post", "patch", "put", "delete"}:
                continue
            operation["description"] = descriptions.get(path, operation.get("summary", "Операция API."))
            for parameter in operation.get("parameters", []):
                if parameter.get("name") == "Idempotency-Key":
                    parameter["description"] = "Уникальный ключ повторяемого запроса. Повтор с тем же ключом и телом возвращает тот же результат."
                    parameter.setdefault("example", "analysis-upload-2026-12-02-001")
                elif parameter.get("name") == "authorization":
                    parameter["description"] = "Bearer API-токен. В Swagger используйте кнопку Authorize."
            if "requestBody" in operation:
                for media_type, content in operation["requestBody"].get("content", {}).items():
                    if media_type == "multipart/form-data":
                        content.setdefault("examples", {"Загрузка видео": {"value": {"file": "IMG_4316.mp4", "title": "Проверка жестов", "streamer_id": "uuid", "profile_id": "uuid"}}})
                    else:
                        schema_ref = content.get("schema", {}).get("$ref", "")
                        schema_name = schema_ref.rsplit("/", 1)[-1]
                        content.setdefault("examples", {"Пример запроса": {"value": schema_examples.get(schema_name, {"см. схему тела запроса": "заполните обязательные поля"})}})
            if path.startswith("/api/v1/") and path not in public:
                operation["security"] = [{"BearerAuth": []}]
                operation.setdefault("responses", {})["401"] = _error_response("Требуется действительный Bearer-токен.", "HTTP_401")
                if path.startswith("/api/v1/admin/"):
                    operation.setdefault("responses", {})["403"] = _error_response("Недостаточно прав администратора.", "HTTP_403")
            if path == "/api/v1/ready":
                operation.setdefault("responses", {})["503"] = {
                    "description": "Один или несколько компонентов ещё не готовы.",
                    "content": {"application/json": {"examples": {"Сервис не готов": {"value": {"status": "not_ready", "checks": {"database": "ok", "worker": "starting"}}}}}},
                }
            if "{" in path:
                operation.setdefault("responses", {})["404"] = _error_response("Запрошенный ресурс не найден.", "HTTP_404")
            if method in {"post", "patch"}:
                operation.setdefault("responses", {})["409"] = _error_response("Конфликт версии или состояния ресурса.", "HTTP_409")
            for status, response in operation.get("responses", {}).items():
                if status in {"200", "201", "202", "204"}:
                    for content in response.get("content", {}).values():
                        content.setdefault("examples", {"Успешный ответ": {"value": _swagger_example(path, method, status)}})
                    response.setdefault("description", "Успешный ответ.")
                elif status == "422":
                    response["description"] = "Ошибка проверки параметров или тела запроса."
                    for content in response.get("content", {}).values():
                        content.setdefault("examples", {"Ошибка проверки": {"value": {"error": {"code": "VALIDATION_ERROR", "message": "Проверьте параметры запроса.", "details": [], "request_id": "uuid"}, "detail": []}}})
                elif status == "429":
                    response["description"] = "Очередь заданий заполнена. Повторите запрос позже."
                    response.setdefault("content", {"application/json": {}})["application/json"].setdefault("examples", {"Очередь заполнена": {"value": {"error": {"code": "HTTP_429", "message": "Очередь заданий заполнена.", "details": {}, "request_id": "uuid"}, "detail": "Очередь заданий заполнена."}}})
    app.openapi_schema = schema
    return schema


app.openapi = custom_openapi


def selected_design() -> str:
    configured = str(app_config().get("design", "default")).strip().lower()
    return configured if configured in {"default", "v1.0"} else "default"


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Return one predictable error shape while keeping the legacy detail field."""
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
    message = detail.get("message", str(exc.detail))
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": f"HTTP_{exc.status_code}", "message": message, "details": detail, "request_id": request_id}, "detail": message},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    return JSONResponse(
        status_code=422,
        content={
            "error": {"code": "VALIDATION_ERROR", "message": "Проверьте параметры запроса.", "details": exc.errors(), "request_id": request_id},
            "detail": exc.errors(),
        },
    )


@app.middleware("http")
async def request_context(request: Request, call_next):
    started = time.monotonic()
    supplied = request.headers.get("x-request-id", "").strip()
    request_id = supplied[:100] if supplied and re.fullmatch(r"[A-Za-z0-9._:-]{1,100}", supplied) else str(uuid.uuid4())
    request.state.request_id = request_id
    try:
        response = await call_next(request)
    except Exception:
        LOGGER.exception("request_id=%s method=%s path=%s unhandled_exception", request_id, request.method, request.url.path)
        raise
    response.headers["X-Request-ID"] = request_id
    LOGGER.info("request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
                request_id, request.method, request.url.path, response.status_code,
                (time.monotonic() - started) * 1000)
    return response


@app.middleware("http")
async def optional_auth(request, call_next):
    if AUTH_REQUIRED and request.url.path.startswith("/api/v1/") and not request.url.path.startswith("/api/v1/auth/") and request.url.path != "/api/v1/health":
        try:
            current_user(request.headers.get("authorization"))
        except HTTPException as exc:
            request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
            detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
            message = detail.get("message", str(exc.detail))
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "error": {
                        "code": f"HTTP_{exc.status_code}",
                        "message": message,
                        "details": detail,
                        "request_id": request_id,
                    },
                    "detail": message,
                },
                headers=exc.headers,
            )
    return await call_next(request)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode_list_cursor(created_at: str, item_id: str) -> str:
    payload = json.dumps({"created_at": created_at, "id": item_id}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(payload).decode().rstrip("=")


def decode_list_cursor(cursor: Optional[str]) -> Optional[tuple[str, str]]:
    if not cursor:
        return None
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode()).decode())
        created_at = str(payload["created_at"])
        item_id = str(payload["id"])
        if not created_at or not item_id:
            raise ValueError
        return created_at, item_id
    except (ValueError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError, base64.binascii.Error) as exc:
        raise HTTPException(400, "Некорректный cursor.") from exc


def model_config() -> dict[str, Any]:
    """Read visual-model settings from JSON, with safe defaults for local runs."""
    defaults: dict[str, Any] = {
        "model": "mlx-community/Qwen3.5-4B-4bit",
        "fps": 2.0,
        "frame_interval_seconds": 2.0,
        "segment_seconds": 30,
        "segment_overlap_seconds": 2,
        "max_frames_per_segment": 24,
        "max_tokens": 1024,
        "timeout_seconds": 900,
        "enable_transcription": True,
        "whisper_model": "mlx-community/whisper-large-v3-turbo",
        "whisper_bin": str(ROOT / ".venv-mlx" / "bin" / "mlx_audio.stt.generate"),
        "whisper_language": "ru",
        "whisper_max_tokens": 4096,
        "whisper_timeout_seconds": 900,
        "enable_embeddings": False,
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        "embedding_python_bin": str(ROOT / ".venv-mlx" / "bin" / "python"),
        "embedding_timeout_seconds": 600,
        "enable_audio_events": False,
        "audio_events_model": str(ROOT / "data" / "models" / "yamnet"),
        "yamnet_python_bin": str(ROOT / ".venv-yamnet" / "bin" / "python"),
        "yamnet_timeout_seconds": 300,
        "audio_event_categories": ["music", "laughter", "shout"],
        "audio_event_min_score": 0.05,
    }
    try:
        with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
            loaded = json.load(config_file)
        if isinstance(loaded, dict):
            defaults.update(loaded)
    except (OSError, json.JSONDecodeError):
        pass
    return defaults


def model_config_revision(settings: Optional[dict[str, Any]] = None) -> str:
    """Stable short fingerprint of the effective processing configuration."""
    effective = settings if settings is not None else model_config()
    encoded = json.dumps(effective, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def db() -> sqlite3.Connection:
    DATA_DIR.mkdir(exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with db() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS streamers (
                id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                aliases TEXT NOT NULL DEFAULT '[]',
                channels TEXT NOT NULL DEFAULT '[]',
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS profiles (
                id TEXT PRIMARY KEY,
                streamer_id TEXT,
                name TEXT NOT NULL,
                instructions TEXT NOT NULL DEFAULT '',
                categories TEXT NOT NULL DEFAULT '[]',
                language TEXT NOT NULL DEFAULT 'ru',
                revision INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(streamer_id) REFERENCES streamers(id)
            );
            CREATE TABLE IF NOT EXISTS profile_revisions (
                id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                name TEXT NOT NULL,
                instructions TEXT NOT NULL,
                categories TEXT NOT NULL DEFAULT '[]',
                language TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );
            CREATE TABLE IF NOT EXISTS assets (
                id TEXT PRIMARY KEY,
                streamer_id TEXT,
                title TEXT NOT NULL,
                source_url TEXT,
                recorded_at TEXT,
                filename TEXT NOT NULL,
                media_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                path TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(streamer_id) REFERENCES streamers(id)
            );
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                asset_id TEXT NOT NULL,
                profile_id TEXT,
                model_id TEXT,
                model_revision TEXT,
                profile_revision INTEGER,
                processing_config TEXT NOT NULL DEFAULT '{}',
                revision INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL,
                transcript TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                structured_result TEXT NOT NULL DEFAULT '{}',
                audio_events TEXT NOT NULL DEFAULT '[]',
                warnings TEXT NOT NULL DEFAULT '[]',
                review_status TEXT NOT NULL DEFAULT 'unreviewed',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(asset_id) REFERENCES assets(id)
            );
            CREATE TABLE IF NOT EXISTS analysis_revisions (
                id TEXT PRIMARY KEY,
                analysis_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                structured_result TEXT NOT NULL DEFAULT '{}',
                transcript TEXT NOT NULL DEFAULT '',
                audio_events TEXT NOT NULL DEFAULT '[]',
                warnings TEXT NOT NULL DEFAULT '[]',
                review_status TEXT NOT NULL DEFAULT 'unreviewed',
                source TEXT NOT NULL DEFAULT 'model',
                feedback_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id)
            );
            CREATE TABLE IF NOT EXISTS result_revisions (
                id TEXT PRIMARY KEY,
                target_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                value_json TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'feedback',
                feedback_id TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(target_type, target_id, revision)
            );
            CREATE TABLE IF NOT EXISTS questions (
                id TEXT PRIMARY KEY,
                conversation_id TEXT,
                question TEXT NOT NULL,
                answer TEXT,
                image_asset_ids TEXT NOT NULL DEFAULT '[]',
                revision INTEGER NOT NULL DEFAULT 1,
                source_ids TEXT NOT NULL DEFAULT '[]',
                sources TEXT NOT NULL DEFAULT '[]',
                coverage TEXT NOT NULL DEFAULT 'unknown',
                insufficient_evidence INTEGER NOT NULL DEFAULT 0,
                warnings TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS idempotency_keys (
                key TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (key, endpoint)
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                analysis_id TEXT,
                question_id TEXT,
                payload_json TEXT NOT NULL DEFAULT '{}',
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                stage TEXT NOT NULL DEFAULT 'queued',
                progress TEXT NOT NULL DEFAULT '{}',
                attempt INTEGER NOT NULL DEFAULT 1,
                error TEXT,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id)
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id TEXT PRIMARY KEY,
                target_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                action TEXT NOT NULL,
                corrected_value TEXT,
                comment TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'completed'
            );
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'member',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS api_tokens (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                token_hash TEXT NOT NULL UNIQUE,
                token_prefix TEXT NOT NULL,
                created_at TEXT NOT NULL,
                revoked_at TEXT,
                FOREIGN KEY(user_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS knowledge_items (
                id TEXT PRIMARY KEY,
                streamer_id TEXT,
                kind TEXT NOT NULL DEFAULT 'user_note',
                text TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                author_id TEXT,
                valid_from TEXT,
                valid_to TEXT,
                active INTEGER NOT NULL DEFAULT 1,
                revision INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(streamer_id) REFERENCES streamers(id)
            );
            CREATE TABLE IF NOT EXISTS knowledge_revisions (
                id TEXT PRIMARY KEY,
                knowledge_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                author_id TEXT,
                valid_from TEXT,
                valid_to TEXT,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY(knowledge_id) REFERENCES knowledge_items(id)
            );
            CREATE TABLE IF NOT EXISTS analysis_embeddings (
                analysis_id TEXT PRIMARY KEY,
                vector TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id)
            );
            CREATE TABLE IF NOT EXISTS knowledge_embeddings (
                knowledge_id TEXT PRIMARY KEY,
                vector TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(knowledge_id) REFERENCES knowledge_items(id)
            );
            CREATE TABLE IF NOT EXISTS segments (
                id TEXT PRIMARY KEY,
                analysis_id TEXT NOT NULL,
                revision INTEGER NOT NULL DEFAULT 1,
                kind TEXT NOT NULL DEFAULT 'transcript',
                start_sec REAL,
                end_sec REAL,
                text TEXT NOT NULL DEFAULT '',
                language TEXT,
                speaker_id TEXT,
                evidence_kind TEXT NOT NULL DEFAULT 'speech',
                review_status TEXT NOT NULL DEFAULT 'unreviewed',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id)
            );
            CREATE TABLE IF NOT EXISTS frames (
                id TEXT PRIMARY KEY,
                analysis_id TEXT NOT NULL,
                timestamp_sec REAL NOT NULL,
                path TEXT,
                sha256 TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id)
            );
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                analysis_id TEXT NOT NULL,
                revision INTEGER NOT NULL DEFAULT 1,
                category TEXT NOT NULL,
                label TEXT NOT NULL,
                start_sec REAL,
                end_sec REAL,
                score REAL,
                evidence_kind TEXT NOT NULL DEFAULT 'visual',
                review_status TEXT NOT NULL DEFAULT 'unreviewed',
                details TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id)
            );
            CREATE TABLE IF NOT EXISTS search_chunks (
                id TEXT PRIMARY KEY,
                analysis_id TEXT,
                knowledge_id TEXT,
                text TEXT NOT NULL,
                chunk_kind TEXT NOT NULL,
                source_id TEXT,
                start_sec REAL,
                end_sec REAL,
                vector TEXT,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id),
                FOREIGN KEY(knowledge_id) REFERENCES knowledge_items(id)
            );
            """
        )


def ensure_configured_admin() -> None:
    """Create the configured administrator on first startup."""
    settings = app_config()
    # Environment variables take precedence so credentials never need to be
    # committed to a repository. The JSON values remain a convenient local
    # fallback for existing installations.
    username = str(os.environ.get("ADMIN_USERNAME") or settings.get("admin_username") or "Admin")
    password = str(os.environ.get("ADMIN_PASSWORD") or settings.get("admin_password") or "qwerty")
    if not username or not password:
        return
    timestamp = now()
    with db() as connection:
        user_columns = {row[1] for row in connection.execute("PRAGMA table_info(users)").fetchall()}
        if "access_enabled" not in user_columns:
            connection.execute("ALTER TABLE users ADD COLUMN access_enabled INTEGER NOT NULL DEFAULT 1")
        exists = connection.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone()
        if not exists:
            connection.execute(
                "INSERT INTO users (id, username, password_hash, role, created_at, updated_at, access_enabled) VALUES (?, ?, ?, ?, ?, ?, 1)",
                (str(uuid.uuid4()), username, password_hash(password), "admin", timestamp, timestamp),
            )
        columns = {row[1] for row in connection.execute("PRAGMA table_info(assets)").fetchall()}
        migrations = {
            "duration_sec": "ALTER TABLE assets ADD COLUMN duration_sec REAL",
            "width": "ALTER TABLE assets ADD COLUMN width INTEGER",
            "height": "ALTER TABLE assets ADD COLUMN height INTEGER",
            "video_codec": "ALTER TABLE assets ADD COLUMN video_codec TEXT",
            "audio_codec": "ALTER TABLE assets ADD COLUMN audio_codec TEXT",
            "has_audio": "ALTER TABLE assets ADD COLUMN has_audio INTEGER NOT NULL DEFAULT 0",
            "technical_warnings": "ALTER TABLE assets ADD COLUMN technical_warnings TEXT NOT NULL DEFAULT '[]'",
        }
        for column, statement in migrations.items():
            if column not in columns:
                connection.execute(statement)
        analysis_columns = {row[1] for row in connection.execute("PRAGMA table_info(analyses)").fetchall()}
        if "profile_id" not in analysis_columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN profile_id TEXT")
        if "audio_events" not in analysis_columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN audio_events TEXT NOT NULL DEFAULT '[]'")
        if "revision" not in analysis_columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN revision INTEGER NOT NULL DEFAULT 1")
        if "review_status" not in analysis_columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN review_status TEXT NOT NULL DEFAULT 'unreviewed'")
        if "structured_result" not in analysis_columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN structured_result TEXT NOT NULL DEFAULT '{}'")
        # Keep immutable snapshots of model output and subsequent corrections.
        # Older installations did not have this table; their current value is
        # retained as a legacy snapshot so no existing result is lost.
        connection.execute(
            """CREATE TABLE IF NOT EXISTS analysis_revisions (
                id TEXT PRIMARY KEY,
                analysis_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                structured_result TEXT NOT NULL DEFAULT '{}',
                transcript TEXT NOT NULL DEFAULT '',
                audio_events TEXT NOT NULL DEFAULT '[]',
                warnings TEXT NOT NULL DEFAULT '[]',
                review_status TEXT NOT NULL DEFAULT 'unreviewed',
                source TEXT NOT NULL DEFAULT 'model',
                feedback_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id)
            )"""
        )
        revision_columns = {row[1] for row in connection.execute("PRAGMA table_info(analysis_revisions)").fetchall()}
        if "structured_result" not in revision_columns:
            connection.execute("ALTER TABLE analysis_revisions ADD COLUMN structured_result TEXT NOT NULL DEFAULT '{}'")
        connection.execute(
            """CREATE TABLE IF NOT EXISTS result_revisions (
                id TEXT PRIMARY KEY,
                target_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                value_json TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'feedback',
                feedback_id TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(target_type, target_id, revision)
            )"""
        )
        # Preserve the current value of existing evidence before the first
        # future correction is made.
        for target_type, table in (("segment", "segments"), ("event", "events"), ("answer", "questions")):
            for value in connection.execute(f"SELECT * FROM {table}").fetchall():
                _save_result_revision(connection, target_type, value["id"], int(value["revision"] or 1), value, "legacy_current", None, value["updated_at"] or value["created_at"])
        existing_revision_rows = connection.execute(
            "SELECT id, asset_id, revision, summary, structured_result, transcript, audio_events, warnings, review_status, created_at FROM analyses"
        ).fetchall()
        for analysis in existing_revision_rows:
            if not connection.execute(
                "SELECT 1 FROM analysis_revisions WHERE analysis_id = ? AND revision = ?",
                (analysis["id"], analysis["revision"]),
            ).fetchone():
                connection.execute(
                    """INSERT INTO analysis_revisions
                       (id, analysis_id, revision, summary, structured_result, transcript, audio_events,
                        warnings, review_status, source, feedback_id, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'legacy_current', NULL, ?)""",
                    (str(uuid.uuid4()), analysis["id"], analysis["revision"],
                     analysis["summary"], analysis["structured_result"], analysis["transcript"],
                     analysis["audio_events"], analysis["warnings"], analysis["review_status"], analysis["created_at"]),
                )
        # Backfill review state for confirmations recorded before analyses
        # gained their own review_status column.
        for feedback in connection.execute(
            """SELECT target_id, action FROM feedback
               WHERE target_type = 'analysis' ORDER BY created_at ASC"""
        ).fetchall():
            state = {"confirm": "confirmed", "reject": "rejected", "correct": "corrected"}.get(feedback["action"])
            if state:
                connection.execute("UPDATE analyses SET review_status = ? WHERE id = ?", (state, feedback["target_id"]))
        streamer_columns = {row[1] for row in connection.execute("PRAGMA table_info(streamers)").fetchall()}
        if "channels" not in streamer_columns:
            connection.execute("ALTER TABLE streamers ADD COLUMN channels TEXT NOT NULL DEFAULT '[]'")
        question_columns = {row[1] for row in connection.execute("PRAGMA table_info(questions)").fetchall()}
        if "conversation_id" not in question_columns:
            connection.execute("ALTER TABLE questions ADD COLUMN conversation_id TEXT")
        if "sources" not in question_columns:
            connection.execute("ALTER TABLE questions ADD COLUMN sources TEXT NOT NULL DEFAULT '[]'")
        if "coverage" not in question_columns:
            connection.execute("ALTER TABLE questions ADD COLUMN coverage TEXT NOT NULL DEFAULT 'unknown'")
        if "insufficient_evidence" not in question_columns:
            connection.execute("ALTER TABLE questions ADD COLUMN insufficient_evidence INTEGER NOT NULL DEFAULT 0")
        if "warnings" not in question_columns:
            connection.execute("ALTER TABLE questions ADD COLUMN warnings TEXT NOT NULL DEFAULT '[]'")
        if "revision" not in question_columns:
            connection.execute("ALTER TABLE questions ADD COLUMN revision INTEGER NOT NULL DEFAULT 1")
        if "image_asset_ids" not in question_columns:
            connection.execute("ALTER TABLE questions ADD COLUMN image_asset_ids TEXT NOT NULL DEFAULT '[]'")
        for table in ("segments", "events"):
            columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()}
            if "revision" not in columns:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN revision INTEGER NOT NULL DEFAULT 1")
        job_columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)").fetchall()}
        if "question_id" not in job_columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN question_id TEXT")
        if "payload_json" not in job_columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN payload_json TEXT NOT NULL DEFAULT '{}'")
        if "cancel_requested" not in job_columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN cancel_requested INTEGER NOT NULL DEFAULT 0")
        analysis_columns = {row[1] for row in connection.execute("PRAGMA table_info(analyses)").fetchall()}
        if "model_id" not in analysis_columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN model_id TEXT")
        if "model_revision" not in analysis_columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN model_revision TEXT")
        if "profile_revision" not in analysis_columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN profile_revision INTEGER")
        if "processing_config" not in analysis_columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN processing_config TEXT NOT NULL DEFAULT '{}'")
        # Remove only orphaned dialog shells left by the former background
        # question flow; dialogs containing at least one question are kept.
        connection.execute("DELETE FROM conversations WHERE NOT EXISTS (SELECT 1 FROM questions WHERE questions.conversation_id = conversations.id)")
        asset_columns = {row[1] for row in connection.execute("PRAGMA table_info(assets)").fetchall()}
        if "recorded_at" not in asset_columns:
            connection.execute("ALTER TABLE assets ADD COLUMN recorded_at TEXT")
        knowledge_columns = {row[1] for row in connection.execute("PRAGMA table_info(knowledge_items)").fetchall()}
        for column, definition in (("author_id", "TEXT"), ("valid_from", "TEXT"), ("valid_to", "TEXT")):
            if column not in knowledge_columns:
                connection.execute(f"ALTER TABLE knowledge_items ADD COLUMN {column} {definition}")
        knowledge_revision_columns = {row[1] for row in connection.execute("PRAGMA table_info(knowledge_revisions)").fetchall()}
        for column, definition in (("author_id", "TEXT"), ("valid_from", "TEXT"), ("valid_to", "TEXT")):
            if column not in knowledge_revision_columns:
                connection.execute(f"ALTER TABLE knowledge_revisions ADD COLUMN {column} {definition}")
        existing_profiles = connection.execute(
            "SELECT id, name, instructions, categories, language, revision, created_at FROM profiles"
        ).fetchall()
        for profile in existing_profiles:
            if not connection.execute("SELECT 1 FROM profile_revisions WHERE profile_id = ? AND revision = ?", (profile["id"], profile["revision"])).fetchone():
                connection.execute(
                    "INSERT INTO profile_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (str(uuid.uuid4()), profile["id"], profile["revision"], profile["name"], profile["instructions"], profile["categories"], profile["language"], profile["created_at"]),
                )
        existing_knowledge = connection.execute(
            "SELECT id, kind, text, source, author_id, valid_from, valid_to, active, revision, created_at FROM knowledge_items"
        ).fetchall()
        for item in existing_knowledge:
            if not connection.execute("SELECT 1 FROM knowledge_revisions WHERE knowledge_id = ? AND revision = ?", (item["id"], item["revision"])).fetchone():
                connection.execute(
                    """INSERT INTO knowledge_revisions
                       (id, knowledge_id, revision, kind, text, source, author_id,
                        valid_from, valid_to, active, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (str(uuid.uuid4()), item["id"], item["revision"], item["kind"], item["text"], item["source"],
                     item["author_id"], item["valid_from"], item["valid_to"], item["active"], item["created_at"]),
                )


def process_question(job_id: str, question_id: str, payload_json: str) -> None:
    timestamp = now()
    with db() as connection:
        connection.execute("UPDATE jobs SET status = 'running', stage = 'retrieval', started_at = COALESCE(started_at, ?), updated_at = ? WHERE id = ? AND status = 'queued'", (timestamp, timestamp, job_id))
        connection.execute("UPDATE questions SET status = 'running', updated_at = ? WHERE id = ?", (timestamp, question_id))
    try:
        check_cancellation(job_id)
        payload = QuestionCreate.model_validate(json.loads(payload_json))
        # Keep the conversation created when the question was queued. Without
        # this, a payload with conversation_id=null created a second dialog
        # during background processing and left an empty dialog in history.
        if not payload.conversation_id:
            with db() as connection:
                question_row = connection.execute("SELECT conversation_id FROM questions WHERE id = ?", (question_id,)).fetchone()
            if question_row and question_row["conversation_id"]:
                payload = payload.model_copy(update={"conversation_id": question_row["conversation_id"]})
        complete_question(payload, question_id=question_id)
        check_cancellation(job_id)
        progress_json, finished_at = _terminal_progress(job_id, processed_units=1, total_units=1, terminal_stage="completed")
        with db() as connection:
            connection.execute("UPDATE jobs SET status = 'completed', stage = 'completed', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?", (progress_json, finished_at, finished_at, job_id))
    except JobCancelled:
        progress_json, finished_at = _terminal_progress(job_id, processed_units=0, total_units=1, terminal_stage="cancelled")
        with db() as connection:
            connection.execute("UPDATE jobs SET status = 'cancelled', stage = 'cancelled', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?", (progress_json, finished_at, finished_at, job_id))
            connection.execute("UPDATE questions SET status = 'cancelled', updated_at = ? WHERE id = ?", (now(), question_id))
    except Exception as exc:
        message = str(exc)
        progress_json, finished_at = _terminal_progress(job_id, processed_units=0, total_units=1, terminal_stage="failed")
        with db() as connection:
            connection.execute("UPDATE jobs SET status = 'failed', stage = 'failed', progress = ?, error = ?, finished_at = ?, updated_at = ? WHERE id = ?", (progress_json, message, finished_at, finished_at, job_id))
            connection.execute("UPDATE questions SET status = 'failed', updated_at = ? WHERE id = ?", (now(), question_id))


def process_index_update(job_id: str, payload_json: str) -> None:
    """Refresh one searchable item without blocking the request that changed it."""
    timestamp = now()
    try:
        payload = json.loads(payload_json or "{}")
        target_type = str(payload.get("target_type", ""))
        target_id = str(payload.get("target_id", ""))
        if target_type not in {"analysis", "knowledge"} or not target_id:
            raise ValueError("Некорректная цель задания индексации.")
        with db() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'running', stage = 'indexing', started_at = COALESCE(started_at, ?), updated_at = ?, progress = ? WHERE id = ? AND status = 'queued'",
                (timestamp, timestamp, json.dumps({"processed_units": 0, "total_units": 1}), job_id),
            )
        if target_type == "analysis":
            indexed = reindex_analysis(target_id)
            if not indexed and model_config().get("enable_embeddings"):
                raise RuntimeError("Индексация анализа не выполнена: embedding-модель недоступна.")
        else:
            with db() as connection:
                row = connection.execute("SELECT text, active FROM knowledge_items WHERE id = ?", (target_id,)).fetchone()
            if not row:
                raise ValueError("Знание не найдено.")
            if row["active"]:
                indexed = store_knowledge_embedding(target_id, row["text"])
                if not indexed and model_config().get("enable_embeddings"):
                    raise RuntimeError("Индексация знания не выполнена: embedding-модель недоступна.")
            else:
                with db() as connection:
                    connection.execute("DELETE FROM knowledge_embeddings WHERE knowledge_id = ?", (target_id,))
                    connection.execute("DELETE FROM search_chunks WHERE knowledge_id = ?", (target_id,))
        timestamp = now()
        progress_json, finished_at = _terminal_progress(job_id, processed_units=1, total_units=1, terminal_stage="completed")
        with db() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'completed', stage = 'completed', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, finished_at, finished_at, job_id),
            )
    except Exception as exc:
        progress_json, finished_at = _terminal_progress(job_id, processed_units=0, total_units=1, terminal_stage="failed")
        with db() as connection:
            connection.execute("UPDATE jobs SET status = 'failed', stage = 'failed', progress = ?, error = ?, finished_at = ?, updated_at = ? WHERE id = ?", (progress_json, str(exc)[:2000], finished_at, finished_at, job_id))


def worker_loop() -> None:
    global WORKER_STARTED
    WORKER_STARTED = True
    while True:
        with db() as connection:
            row = connection.execute(
                """SELECT jobs.id AS job_id, jobs.type, jobs.question_id, jobs.payload_json,
                          analyses.id AS analysis_id, analyses.asset_id
                   FROM jobs LEFT JOIN analyses ON analyses.id = jobs.analysis_id
                   WHERE jobs.status = 'queued' ORDER BY jobs.created_at LIMIT 1"""
            ).fetchone()
        if row:
            if row["type"] == "question":
                process_question(row["job_id"], row["question_id"], row["payload_json"])
            elif row["type"] == "index_update":
                process_index_update(row["job_id"], row["payload_json"])
            elif row["analysis_id"]:
                process_asset(row["job_id"], row["analysis_id"], row["asset_id"])
        else:
            time.sleep(1)


@app.on_event("startup")
def startup() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    ensure_configured_admin()
    # Recover jobs interrupted by a server/model restart.
    with db() as connection:
        # Create jobs for analyses made by the first prototype before jobs existed.
        legacy = connection.execute(
            """SELECT analyses.id, analyses.status, analyses.created_at, analyses.updated_at
               FROM analyses LEFT JOIN jobs ON jobs.analysis_id = analyses.id
               WHERE jobs.id IS NULL"""
        ).fetchall()
        for row in legacy:
            status = row["status"] if row["status"] in {"completed", "failed", "cancelled"} else "queued"
            connection.execute(
                """INSERT INTO jobs
                   (id, type, analysis_id, status, stage, progress, attempt, created_at, finished_at, updated_at)
                   VALUES (?, 'analysis', ?, ?, ?, ?, 1, ?, ?, ?)""",
                (str(uuid.uuid4()), row["id"], status, status, json.dumps({"processed_units": 1 if status == "completed" else 0, "total_units": 1}), row["created_at"], row["updated_at"] if status != "queued" else None, row["updated_at"]),
            )
        interrupted = connection.execute(
            "SELECT id FROM analyses WHERE status = 'running' ORDER BY created_at"
        ).fetchall()
        connection.execute(
            "UPDATE analyses SET status = 'queued', updated_at = ? WHERE status = 'running'",
            (now(),),
        )
        connection.execute(
            "UPDATE jobs SET status = 'queued', stage = 'queued', error = NULL, cancel_requested = 0, updated_at = ? WHERE status = 'running'",
            (now(),),
        )
    if interrupted:
        ids = ", ".join(row["id"] for row in interrupted)
        print(f"[worker] В очередь возвращены задания после перезапуска: {ids}", flush=True)
    else:
        print("[worker] Незавершённых заданий для восстановления нет.", flush=True)
    # One worker is intentional: the MacBook has 16 GB unified memory and
    # must not load multiple multimodal models concurrently.
    threading.Thread(target=worker_loop, name="analysis-worker", daemon=True).start()


class StreamerCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=200)
    aliases: list[str] = Field(default_factory=list)
    channels: list[str] = Field(default_factory=list)
    description: str = ""


class StreamerUpdate(BaseModel):
    display_name: Optional[str] = None
    aliases: Optional[list[str]] = None
    channels: Optional[list[str]] = None
    description: Optional[str] = None


class ProfileCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    streamer_id: Optional[str] = None
    instructions: str = ""
    categories: list[str] = Field(default_factory=list)
    language: str = "ru"


class ProfileUpdate(BaseModel):
    expected_revision: Optional[int] = Field(default=None, ge=1)
    name: Optional[str] = None
    instructions: Optional[str] = None
    categories: Optional[list[str]] = None
    language: Optional[str] = None


class AnalysisCreate(BaseModel):
    asset_id: str
    profile_id: Optional[str] = None


class FeedbackCreate(BaseModel):
    target_type: str = Field(pattern="^(analysis|segment|event|answer)$")
    target_id: str
    action: str = Field(pattern="^(confirm|reject|correct)$")
    expected_revision: Optional[int] = Field(default=None, ge=1)
    corrected_value: Optional[Any] = None
    comment: str = ""


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=100, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=200)
    role: str = Field(default="member", pattern="^(admin|member)$")


class AccessUpdate(BaseModel):
    enabled: bool


class LoginCreate(BaseModel):
    username: str
    password: str


class KnowledgeCreate(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    kind: str = Field(default="user_note", pattern="^(user_fact|user_note)$")
    streamer_id: Optional[str] = None
    source: str = ""
    author_id: Optional[str] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None


class KnowledgeUpdate(BaseModel):
    expected_revision: Optional[int] = Field(default=None, ge=1)
    text: Optional[str] = Field(default=None, min_length=1, max_length=10000)
    source: Optional[str] = None
    active: Optional[bool] = None
    author_id: Optional[str] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None


class QuestionScope(BaseModel):
    streamer_ids: list[str] = Field(default_factory=list, max_length=100)
    asset_ids: list[str] = Field(default_factory=list, max_length=100)
    recorded_from: Optional[str] = None
    recorded_to: Optional[str] = None


class QuestionCreate(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: str = Field(default="knowledge", pattern="^(knowledge|general)$")
    conversation_id: Optional[str] = None
    streamer_ids: list[str] = Field(default_factory=list, max_length=100)
    asset_ids: list[str] = Field(default_factory=list, max_length=100)
    scope: Optional[QuestionScope] = None
    profile_id: Optional[str] = None
    image_asset_ids: list[str] = Field(default_factory=list, max_length=20)


def row_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def idempotency_hash(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def require_idempotency_key(key: str) -> str:
    normalized = key.strip()
    if not normalized:
        raise HTTPException(400, "Заголовок Idempotency-Key не должен быть пустым.")
    return normalized


def cached_idempotent_response(key: Optional[str], endpoint: str, request_hash: str) -> Optional[dict[str, Any]]:
    if not key or not isinstance(key, str):
        return None
    with db() as connection:
        row = connection.execute("SELECT request_hash, response_json FROM idempotency_keys WHERE key = ? AND endpoint = ?", (key, endpoint)).fetchone()
    if not row:
        return None
    if row["request_hash"] != request_hash:
        raise HTTPException(409, "Этот Idempotency-Key уже использован с другими данными.")
    return json.loads(row["response_json"])


def store_idempotent_response(key: Optional[str], endpoint: str, request_hash: str, response: dict[str, Any]) -> None:
    if not key or not isinstance(key, str):
        return
    with db() as connection:
        connection.execute(
            "INSERT OR IGNORE INTO idempotency_keys (key, endpoint, request_hash, response_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (key, endpoint, request_hash, json.dumps(response, ensure_ascii=False), now()),
        )


def safe_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).name)
    return cleaned or "upload"


def inspect_media(path: Path, media_type: str) -> dict[str, Any]:
    """Read media metadata and enforce the input limits from the specification."""
    command = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(503, "Не удалось проверить медиафайл через ffprobe.") from exc
    if result.returncode != 0:
        raise HTTPException(422, "Файл повреждён или не поддерживается ffprobe.")
    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise HTTPException(422, "Не удалось прочитать технические метаданные файла.") from exc

    streams = metadata.get("streams", [])
    video = next((item for item in streams if item.get("codec_type") == "video"), None)
    audio = next((item for item in streams if item.get("codec_type") == "audio"), None)
    if media_type.startswith("video/") and not video:
        raise HTTPException(422, "В файле не найдена видеодорожка.")
    duration_value = (video or {}).get("duration") or metadata.get("format", {}).get("duration")
    duration = float(duration_value) if duration_value else None
    width = int(video["width"]) if video and video.get("width") else None
    height = int(video["height"]) if video and video.get("height") else None
    codec = video.get("codec_name") if video else None
    audio_codec = audio.get("codec_name") if audio else None
    warnings: list[str] = []
    if media_type.startswith("video/"):
        if duration is not None and duration > 20 * 60:
            raise HTTPException(422, "Длительность видео не должна превышать 20 минут.")
        if width and height and (max(width, height) > 1920 or min(width, height) > 1080):
            raise HTTPException(422, "Разрешение видео не должно превышать 1920×1080 (или 1080×1920 для вертикального видео).")
        if codec != "h264":
            raise HTTPException(422, f"Поддерживается видеокодек H.264, обнаружен: {codec or 'неизвестно'}.")
        if audio_codec and audio_codec != "aac":
            warnings.append(f"Аудиокодек {audio_codec} отличается от рекомендуемого AAC.")
        if not audio:
            warnings.append("Аудиодорожка отсутствует.")
    elif media_type in IMAGE_TYPES and width and height and width * height > MAX_IMAGE_PIXELS:
        raise HTTPException(422, "Разрешение изображения не должно превышать 20 мегапикселей.")
    return {
        "duration_sec": duration, "width": width, "height": height,
        "video_codec": codec, "audio_codec": audio_codec,
        "has_audio": bool(audio), "technical_warnings": warnings,
    }


def extract_analysis_frames(video_path: str, analysis_id: str, settings: Optional[dict[str, Any]] = None) -> int:
    """Persist one normalized JPEG frame every two seconds for visual evidence."""
    frame_dir = UPLOAD_DIR / "frames" / analysis_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in frame_dir.glob("frame_*.jpg"):
        old_frame.unlink(missing_ok=True)
    pattern = str(frame_dir / "frame_%06d.jpg")
    settings = settings or model_config()
    interval = max(0.1, float(settings.get("frame_interval_seconds", 2.0)))
    command = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"fps=1/{interval:g},scale=1024:1024:force_original_aspect_ratio=decrease",
        "-q:v", "3", pattern,
    ]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return 0
    if result.returncode != 0:
        return 0
    frame_files = sorted(frame_dir.glob("frame_*.jpg"))
    segment_seconds = max(interval, float(settings.get("segment_seconds", 30)))
    max_per_segment = max(1, int(settings.get("max_frames_per_segment", 24)))
    selected_frames: list[tuple[Path, float]] = []
    segment_counts: dict[int, int] = {}
    for frame_path in frame_files:
        try:
            frame_number = int(frame_path.stem.rsplit("_", 1)[-1]) - 1
        except ValueError:
            frame_number = len(selected_frames)
        timestamp_sec = max(0.0, frame_number * interval)
        segment_index = int(timestamp_sec // segment_seconds)
        if segment_counts.get(segment_index, 0) >= max_per_segment:
            frame_path.unlink(missing_ok=True)
            continue
        segment_counts[segment_index] = segment_counts.get(segment_index, 0) + 1
        selected_frames.append((frame_path, timestamp_sec))
    timestamp = now()
    with db() as connection:
        connection.execute("DELETE FROM frames WHERE analysis_id = ?", (analysis_id,))
        for frame_path, timestamp_sec in selected_frames:
            digest = hashlib.sha256(frame_path.read_bytes()).hexdigest()
            connection.execute(
                """INSERT INTO frames
                   (id, analysis_id, timestamp_sec, path, sha256, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (str(uuid.uuid4()), analysis_id, timestamp_sec, str(frame_path), digest, timestamp),
            )
    return len(selected_frames)


def _timecode_seconds(value: str) -> float:
    value = value.strip().replace(",", ".")
    if ":" in value:
        minutes, seconds = value.split(":", 1)
        return float(minutes) * 60 + float(seconds)
    return float(value)


def parse_visual_events(summary: str) -> list[dict[str, Any]]:
    """Extract explicit time ranges from Qwen text without inventing timestamps."""
    pattern = re.compile(
        r"(?P<start>\d{1,2}:\d{2}(?:[.,]\d+)?|\d+(?:[.,]\d+)?)\s*"
        r"(?:-|–|—|до)\s*"
        r"(?P<end>\d{1,2}:\d{2}(?:[.,]\d+)?|\d+(?:[.,]\d+)?)\s*"
        r"(?:сек(?:унд)?(?:ы)?|с)?",
        re.IGNORECASE,
    )
    events: list[dict[str, Any]] = []
    for line in summary.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        start = _timecode_seconds(match.group("start"))
        end = _timecode_seconds(match.group("end"))
        if end <= start:
            continue
        label = line[match.end():].strip(" :-–—*\t")
        label = re.sub(r"^\d+[.)]\s*", "", label).strip()
        if label:
            events.append({"start_sec": start, "end_sec": end, "label": label, "source_text": line.strip()})
    return events


def normalize_audio_events(events: Optional[list[dict[str, Any]]], settings: dict[str, Any], duration: Optional[float]) -> list[dict[str, Any]]:
    """Keep only configured, time-local sound categories above the threshold."""
    if not isinstance(events, list):
        return []
    allowed = {str(value).strip().lower() for value in settings.get("audio_event_categories", ["music", "laughter", "shout"])}
    threshold = max(0.0, min(1.0, float(settings.get("audio_event_min_score", 0.05))))
    result: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        label = str(event.get("label", "")).strip()
        normalized = label.lower()
        if "music" in normalized or "musical" in normalized or "instrument" in normalized:
            category = "music"
        elif "laugh" in normalized:
            category = "laughter"
        elif "shout" in normalized or "scream" in normalized or "yell" in normalized:
            category = "shout"
        else:
            continue
        try:
            score = float(event.get("score", 0.0))
            start = float(event.get("start_sec"))
            end = float(event.get("end_sec"))
        except (TypeError, ValueError):
            continue
        if category not in allowed or score < threshold or end <= start:
            continue
        if duration is not None:
            start = max(0.0, min(start, duration))
            end = max(0.0, min(end, duration))
        if end <= start:
            continue
        result.append({
            "category": category,
            "label": label,
            "score": round(score, 4),
            "start_sec": round(start, 2),
            "end_sec": round(end, 2),
        })
    return sorted(result, key=lambda item: (item["start_sec"], item["end_sec"], item["label"]))[:100]


class JobCancelled(Exception):
    """Internal signal for stopping work at a safe pipeline boundary."""


def cancellation_requested(job_id: str) -> bool:
    with db() as connection:
        row = connection.execute("SELECT cancel_requested, status FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return bool(row and (row["cancel_requested"] or row["status"] == "cancelled"))


def check_cancellation(job_id: str) -> None:
    if cancellation_requested(job_id):
        raise JobCancelled()


def _duration_ms(started_at: Optional[str], finished_at: str) -> Optional[int]:
    if not started_at:
        return None
    try:
        elapsed = (datetime.fromisoformat(finished_at) - datetime.fromisoformat(started_at)).total_seconds() * 1000
    except (TypeError, ValueError):
        return None
    return max(0, round(elapsed))


def _progress_payload(raw: Any) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}") if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError):
        value = {}
    return value if isinstance(value, dict) else {}


def _set_job_progress(job_id: str, *, stage: str, processed_units: Optional[int] = None,
                      total_units: Optional[int] = None) -> None:
    """Persist visible progress together with queue and per-stage timings."""
    timestamp = now()
    with db() as connection:
        row = connection.execute(
            "SELECT stage, progress, created_at, started_at, status FROM jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
        if not row or row["status"] != "running":
            return
        progress = _progress_payload(row["progress"])
        stages = progress.setdefault("stages", {})
        previous_stage = row["stage"]
        previous_started = progress.get("stage_started_at") or row["started_at"]
        if previous_stage != stage and previous_stage not in {"queued", "completed", "failed", "cancelled"}:
            previous = stages.setdefault(previous_stage, {})
            previous.setdefault("started_at", previous_started)
            previous["finished_at"] = timestamp
            previous["duration_ms"] = _duration_ms(previous.get("started_at"), timestamp)
            progress["stage_started_at"] = timestamp
        elif not progress.get("stage_started_at"):
            progress["stage_started_at"] = timestamp
        if processed_units is not None:
            progress["processed_units"] = processed_units
        if total_units is not None:
            progress["total_units"] = total_units
        progress.setdefault("unit", "stage")
        progress["last_heartbeat_at"] = timestamp
        queue_wait = _duration_ms(row["created_at"], row["started_at"])
        if queue_wait is not None:
            progress["queue_wait_ms"] = queue_wait
        connection.execute(
            "UPDATE jobs SET stage = ?, progress = ?, updated_at = ? WHERE id = ? AND status = 'running'",
            (stage, json.dumps(progress, ensure_ascii=False), timestamp, job_id),
        )


def _terminal_progress(job_id: str, *, processed_units: int, total_units: int,
                       terminal_stage: str) -> tuple[str, str]:
    """Close the active stage and return final progress JSON plus timestamp."""
    timestamp = now()
    with db() as connection:
        row = connection.execute(
            "SELECT stage, progress, created_at, started_at FROM jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
    progress = _progress_payload(row["progress"] if row else "{}")
    stages = progress.setdefault("stages", {})
    if row:
        previous_stage = row["stage"]
        if previous_stage not in {"queued", "completed", "failed", "cancelled"}:
            previous = stages.setdefault(previous_stage, {})
            previous.setdefault("started_at", progress.get("stage_started_at") or row["started_at"])
            previous["finished_at"] = timestamp
            previous["duration_ms"] = _duration_ms(previous.get("started_at"), timestamp)
        queue_wait = _duration_ms(row["created_at"], row["started_at"])
        if queue_wait is not None:
            progress["queue_wait_ms"] = queue_wait
    progress["processed_units"] = processed_units
    progress["total_units"] = total_units
    progress["unit"] = progress.get("unit", "stage")
    progress["finished_at"] = timestamp
    progress["last_heartbeat_at"] = timestamp
    progress["terminal_stage"] = terminal_stage
    progress.pop("stage_started_at", None)
    return json.dumps(progress, ensure_ascii=False), timestamp


def update_job(job_id: str, *, stage: str, processed_units: int, total_units: int = 1) -> None:
    """Persist a small, user-visible progress checkpoint for the worker."""
    _set_job_progress(job_id, stage=stage, processed_units=processed_units, total_units=total_units)
    LOGGER.info("job_id=%s stage=%s progress=%s/%s", job_id, stage, processed_units, total_units)


def model_heartbeat(job_id: str, stage: str) -> None:
    """Keep a long-running model job visibly alive without changing progress."""
    _set_job_progress(job_id, stage=stage)


def process_asset(job_id: str, analysis_id: str, asset_id: str) -> None:
    """Run the visual model when configured, otherwise keep the base stub usable."""
    with db() as connection:
        asset = connection.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        if not asset:
            return
        analysis = connection.execute("SELECT profile_id FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        profile = None
        if analysis and analysis["profile_id"]:
            profile = connection.execute("SELECT * FROM profiles WHERE id = ?", (analysis["profile_id"],)).fetchone()
        timestamp = now()
        video_path = asset["path"]
        media_type = asset["media_type"]
        title = asset["title"]
        processing_settings = model_config()
        segment_seconds = max(1.0, float(processing_settings.get("segment_seconds", 30)))
        segment_count = max(1, math.ceil(float(asset["duration_sec"] or 0) / segment_seconds)) if media_type.startswith("video/") else 1
        total_units = 5 + segment_count
        connection.execute("UPDATE analyses SET status = 'running', updated_at = ? WHERE id = ?", (timestamp, analysis_id))
        connection.execute("UPDATE assets SET status = 'processing' WHERE id = ?", (asset_id,))
        connection.execute(
            "UPDATE jobs SET status = 'running', stage = 'validation', started_at = COALESCE(started_at, ?), updated_at = ?, progress = ? WHERE id = ? AND status = 'queued'",
            (timestamp, timestamp, json.dumps({"processed_units": 0, "total_units": total_units}), job_id),
        )
        profile_instructions = profile["instructions"] if profile else ""
        profile_categories = json.loads(profile["categories"]) if profile else []
    # The running status is committed before a potentially long model call.
    summary = f"Материал «{title}» принят. Модельный анализ пока не подключён."
    transcript = ""
    transcript_segments: list[dict[str, Any]] = []
    quote_segments: list[dict[str, Any]] = []
    audio_events: list[dict[str, Any]] = []
    visual_events: list[dict[str, Any]] = []
    structured_result: dict[str, Any] = {
        "schema_version": 1,
        "parse_status": "unavailable",
        "summary": "",
        "observations": [],
        "events": [],
        "screen_text": [],
        "topics": [],
        "quotes": [],
        "interpretations": [],
        "warnings": [],
    }
    warnings: list[str] = []
    try:
        check_cancellation(job_id)
        update_job(job_id, stage="preprocessing", processed_units=1, total_units=total_units)
        if media_type.startswith("video/"):
            extract_analysis_frames(video_path, analysis_id, model_config())
        # ffprobe validation has already completed during upload. This checkpoint
        # makes the pipeline explicit and leaves room for frame extraction later.
        update_job(job_id, stage="transcription", processed_units=2, total_units=total_units)
        check_cancellation(job_id)
        if settings := processing_settings:
            if media_type.startswith("video/"):
                if settings.get("enable_transcription", True):
                    transcript = run_whisper_transcription(video_path, job_id, settings, heartbeat=model_heartbeat, segments_out=transcript_segments) or ""
                    if not transcript:
                        warnings.append("Whisper не вернул транскрипцию или в видео нет речи.")
            update_job(job_id, stage="vision", processed_units=3, total_units=total_units)
            check_cancellation(job_id)
            visual_result = run_qwen_visual(video_path, job_id, profile_instructions, profile_categories, settings=settings, heartbeat=model_heartbeat, media_type=media_type)
            if visual_result is not None:
                parsed_visual_result = parse_qwen_visual_result(visual_result)
                if parsed_visual_result is None:
                    # Preserve the text for backwards-compatible display, but
                    # never claim that it passed the structured contract.
                    structured_result = {
                        **structured_result,
                        "parse_status": "invalid",
                        "raw_text": visual_result[:20000],
                    }
                    summary = visual_result
                    visual_events = parse_visual_events(visual_result)
                    warnings.append("Qwen вернул свободный текст: структурированный результат не подтверждён схемой.")
                else:
                    structured_result = parsed_visual_result
                    summary = parsed_visual_result["summary"] or visual_result
                    for event in parsed_visual_result.get("events", []):
                        label = str(event.get("label", "")).strip()
                        start = event.get("start_sec")
                        end = event.get("end_sec")
                        if not label or start is None or end is None:
                            continue
                        visual_events.append({
                            "start_sec": float(start),
                            "end_sec": float(end),
                            "label": label,
                            "source_text": str(event.get("text") or label),
                            "category": "visual",
                            "evidence_kind": "visual",
                        })
                    for field, category, evidence_kind, label_key in (
                        ("observations", "observation", "visual", "text"),
                        ("screen_text", "screen_text", "visual", "text"),
                        ("interpretations", "interpretation", "interpretation", "text"),
                    ):
                        for item in parsed_visual_result.get(field, []):
                            label = str(item.get(label_key, "")).strip()
                            if not label:
                                continue
                            start = item.get("start_sec")
                            end = item.get("end_sec")
                            if start is not None and end is not None:
                                start, end = float(start), float(end)
                            else:
                                start, end = None, None
                            visual_events.append({
                                "start_sec": start,
                                "end_sec": end,
                                "label": label,
                                "source_text": label,
                                "category": category,
                                "evidence_kind": evidence_kind,
                                "certainty": item.get("certainty"),
                                "basis": item.get("basis"),
                            })
                    for item in parsed_visual_result.get("quotes", []):
                        text_value = str(item.get("text", "")).strip()
                        if text_value:
                            quote_segments.append({
                                "text": text_value,
                                "start_sec": item.get("start_sec"),
                                "end_sec": item.get("end_sec"),
                            })
            else:
                warnings.append("Qwen не настроен или не смог завершить запуск MLX-VLM.")
            if media_type.startswith("video/"):
                update_job(job_id, stage="audio_events", processed_units=3 + segment_count, total_units=total_units)
                check_cancellation(job_id)
                if not asset["has_audio"]:
                    warnings.append("Аудиодорожка отсутствует: звуковой анализ не применялся.")
                elif settings.get("enable_audio_events", False):
                    raw_audio_events = run_yamnet_events(video_path, settings, job_id, heartbeat=model_heartbeat) or []
                    audio_events = normalize_audio_events(raw_audio_events, settings, float(asset["duration_sec"] or 0))
                    if not audio_events:
                        warnings.append("YAMNet не обнаружил настроенных звуковых событий выше порога.")
        update_job(job_id, stage="indexing", processed_units=4 + segment_count, total_units=total_units)
        check_cancellation(job_id)
        timestamp = now()
        with db() as connection:
            connection.execute("DELETE FROM segments WHERE analysis_id = ? AND kind IN ('transcript', 'quote')", (analysis_id,))
            if transcript:
                segment_rows = transcript_segments or [{"text": transcript, "start_sec": None, "end_sec": None}]
                for segment in segment_rows:
                    connection.execute(
                        """INSERT INTO segments
                           (id, analysis_id, kind, start_sec, end_sec, text, language,
                            speaker_id, evidence_kind, created_at, updated_at)
                           VALUES (?, ?, 'transcript', ?, ?, ?, ?, NULL,
                                   'speech', ?, ?)""",
                        (str(uuid.uuid4()), analysis_id, segment.get("start_sec"),
                         segment.get("end_sec"), segment["text"],
                         str(settings.get("whisper_language", "ru")) if media_type.startswith("video/") else None,
                         timestamp, timestamp),
                    )
            for quote in quote_segments:
                connection.execute(
                    """INSERT INTO segments
                       (id, analysis_id, kind, start_sec, end_sec, text, language,
                        speaker_id, evidence_kind, created_at, updated_at)
                       VALUES (?, ?, 'quote', ?, ?, ?, ?, NULL, 'speech', ?, ?)""",
                    (str(uuid.uuid4()), analysis_id, quote.get("start_sec"), quote.get("end_sec"),
                     quote["text"], str(settings.get("whisper_language", "ru")), timestamp, timestamp),
                )
            # Keep the classifier output in the structured events table as well
            # as the backwards-compatible JSON field, including its interval,
            # original label and applied score.
            connection.execute("DELETE FROM events WHERE analysis_id = ? AND evidence_kind = 'audio_event'", (analysis_id,))
            for event in audio_events:
                connection.execute(
                    """INSERT INTO events
                       (id, analysis_id, category, label, start_sec, end_sec,
                        score, evidence_kind, details, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, 'audio_event', ?, ?, ?)""",
                    (str(uuid.uuid4()), analysis_id, str(event.get("category", "audio")), str(event.get("label", "unknown")),
                     event.get("start_sec"), event.get("end_sec"), float(event.get("score", 0)),
                     json.dumps(event, ensure_ascii=False), timestamp, timestamp),
                )
            connection.execute("DELETE FROM events WHERE analysis_id = ? AND evidence_kind IN ('visual', 'interpretation')", (analysis_id,))
            for event in visual_events:
                frame_rows = []
                if event.get("start_sec") is not None:
                    frame_rows = connection.execute(
                        """SELECT id FROM frames WHERE analysis_id = ?
                           ORDER BY ABS(timestamp_sec - ?) LIMIT 2""",
                        (analysis_id, event["start_sec"]),
                    ).fetchall()
                details = {
                    "source_text": event["source_text"],
                    "frame_ids": [row["id"] for row in frame_rows],
                }
                if event.get("certainty"):
                    details["certainty"] = event["certainty"]
                if event.get("basis"):
                    details["basis"] = event["basis"]
                connection.execute(
                    """INSERT INTO events
                       (id, analysis_id, category, label, start_sec, end_sec,
                        score, evidence_kind, details, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
                    (str(uuid.uuid4()), analysis_id, event.get("category", "visual"), event["label"],
                     event.get("start_sec"), event.get("end_sec"), event.get("evidence_kind", "visual"),
                     json.dumps(details, ensure_ascii=False), timestamp, timestamp),
                )
            connection.execute(
                "UPDATE analyses SET status = 'running', transcript = ?, summary = ?, structured_result = ?, audio_events = ?, warnings = ?, updated_at = ? WHERE id = ?",
                (transcript, summary, json.dumps(structured_result, ensure_ascii=False),
                 json.dumps(audio_events, ensure_ascii=False), json.dumps(warnings, ensure_ascii=False), timestamp, analysis_id),
            )
            connection.execute(
                """INSERT INTO analysis_revisions
                   (id, analysis_id, revision, summary, structured_result, transcript, audio_events,
                    warnings, review_status, source, feedback_id, created_at)
                   VALUES (?, ?, 1, ?, ?, ?, ?, ?, 'unreviewed', 'model', NULL, ?)""",
                (str(uuid.uuid4()), analysis_id, summary, json.dumps(structured_result, ensure_ascii=False), transcript,
                 json.dumps(audio_events, ensure_ascii=False),
                 json.dumps(warnings, ensure_ascii=False), timestamp),
            )
        # Index the complete persisted representation, including transcript
        # segments, visual events and audio labels created above.
        indexed = reindex_analysis(analysis_id)
        if not indexed and processing_settings.get("enable_embeddings"):
            raise RuntimeError("Индексация анализа не выполнена: embedding-модель недоступна.")
        completion_timestamp = now()
        progress_json, finished_at = _terminal_progress(job_id, processed_units=total_units, total_units=total_units, terminal_stage="completed")
        with db() as connection:
            connection.execute("UPDATE analyses SET status = 'completed', updated_at = ? WHERE id = ?", (completion_timestamp, analysis_id))
            connection.execute("UPDATE assets SET status = 'ready' WHERE id = ?", (asset_id,))
            connection.execute(
                "UPDATE jobs SET status = 'completed', stage = 'completed', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, finished_at, finished_at, job_id),
            )
    except JobCancelled:
        timestamp = now()
        progress_json, finished_at = _terminal_progress(job_id, processed_units=0, total_units=0, terminal_stage="cancelled")
        with db() as connection:
            connection.execute("UPDATE analyses SET status = 'cancelled', updated_at = ? WHERE id = ?", (timestamp, analysis_id))
            connection.execute("UPDATE assets SET status = 'ready' WHERE id = ?", (asset_id,))
            connection.execute("UPDATE jobs SET status = 'cancelled', stage = 'cancelled', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?", (progress_json, finished_at, finished_at, job_id))
    except Exception as exc:
        timestamp = now()
        error = str(exc)[:2000]
        progress_json, finished_at = _terminal_progress(job_id, processed_units=0, total_units=0, terminal_stage="failed")
        with db() as connection:
            connection.execute("UPDATE analyses SET status = 'failed', warnings = ?, updated_at = ? WHERE id = ?", (json.dumps([error], ensure_ascii=False), timestamp, analysis_id))
            connection.execute("UPDATE assets SET status = 'ready' WHERE id = ?", (asset_id,))
            connection.execute("UPDATE jobs SET status = 'failed', stage = 'failed', progress = ?, error = ?, finished_at = ?, updated_at = ? WHERE id = ?", (progress_json, error, finished_at, finished_at, job_id))




def store_analysis_embedding(analysis_id: str, text: str, settings: Optional[dict[str, Any]] = None) -> bool:
    vector = run_qwen_embedding(text, settings or model_config())
    if vector is None:
        return False
    timestamp = now()
    with db() as connection:
        connection.execute("DELETE FROM search_chunks WHERE analysis_id = ?", (analysis_id,))
        connection.execute(
            "INSERT INTO analysis_embeddings (analysis_id, vector, text_hash, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(analysis_id) DO UPDATE SET vector = excluded.vector, text_hash = excluded.text_hash, updated_at = excluded.updated_at",
            (analysis_id, json.dumps(vector, separators=(",", ":")), hashlib.sha256(text.encode("utf-8")).hexdigest(), timestamp),
        )
        connection.execute(
            """INSERT INTO search_chunks
               (id, analysis_id, text, chunk_kind, source_id, vector, created_at, updated_at)
               VALUES (?, ?, ?, 'analysis', ?, ?, ?, ?)""",
            (str(uuid.uuid4()), analysis_id, text, analysis_id,
             json.dumps(vector, separators=(",", ":")), timestamp, timestamp),
        )
    return True


def reindex_analysis(analysis_id: str) -> bool:
    """Rebuild the searchable representation from the current analysis version."""
    # Remove the previous representation first.  This prevents a corrected
    # result from remaining searchable if the embedding runtime is unavailable.
    with db() as connection:
        connection.execute("DELETE FROM search_chunks WHERE analysis_id = ?", (analysis_id,))
    with db() as connection:
        row = connection.execute(
            """SELECT analyses.summary, analyses.structured_result, analyses.transcript,
                      analyses.audio_events, assets.title
               FROM analyses JOIN assets ON assets.id = analyses.asset_id
               WHERE analyses.id = ?""",
            (analysis_id,),
        ).fetchone()
        segments = connection.execute(
            "SELECT start_sec, end_sec, text, evidence_kind FROM segments WHERE analysis_id = ? AND text <> '' AND review_status <> 'rejected' ORDER BY start_sec",
            (analysis_id,),
        ).fetchall()
        events = connection.execute(
            "SELECT category, label, start_sec, end_sec, score, evidence_kind, details FROM events WHERE analysis_id = ? AND review_status <> 'rejected' ORDER BY start_sec",
            (analysis_id,),
        ).fetchall()
    if not row:
        return False
    parts = [row["title"] or "", row["summary"] or "", row["transcript"] or ""]
    try:
        structured = json.loads(row["structured_result"] or "{}")
    except (TypeError, json.JSONDecodeError):
        structured = {}
    if isinstance(structured, dict) and structured.get("parse_status") == "valid":
        for field, label in (("observations", "Наблюдение"), ("screen_text", "Текст на экране"),
                             ("quotes", "Цитата"), ("interpretations", "Интерпретация")):
            for item in structured.get(field, []):
                if isinstance(item, dict):
                    text_value = item.get("text") or item.get("label")
                    if text_value:
                        parts.append(f"{label}: {text_value}")
        topics = structured.get("topics", [])
        if isinstance(topics, list):
            parts.extend(f"Тема: {topic}" for topic in topics if isinstance(topic, str) and topic.strip())
    for segment in segments:
        start = segment["start_sec"] if segment["start_sec"] is not None else "?"
        end = segment["end_sec"] if segment["end_sec"] is not None else "?"
        parts.append(f"Транскрипция {start}-{end} сек: {segment['text']}")
    for event in events:
        start = event["start_sec"] if event["start_sec"] is not None else "?"
        end = event["end_sec"] if event["end_sec"] is not None else "?"
        details = event["details"] or ""
        parts.append(f"Событие {event['category']} {event['label']} {start}-{end} сек ({event['evidence_kind']}): {details}")
    try:
        audio_events = json.loads(row["audio_events"] or "[]")
    except (TypeError, json.JSONDecodeError):
        audio_events = []
    if isinstance(audio_events, list):
        parts.extend(f"Звуковое событие: {item.get('label', '')}" for item in audio_events if isinstance(item, dict))
    text = "\n".join(part for part in parts if str(part).strip()).strip()
    return store_analysis_embedding(analysis_id, text)


def store_knowledge_embedding(knowledge_id: str, text: str, settings: Optional[dict[str, Any]] = None) -> bool:
    """Index one user fact/note for semantic and source-aware retrieval."""
    vector = run_qwen_embedding(text, settings or model_config())
    if vector is None:
        return False
    timestamp = now()
    with db() as connection:
        connection.execute("DELETE FROM search_chunks WHERE knowledge_id = ?", (knowledge_id,))
        connection.execute(
            """INSERT INTO knowledge_embeddings (knowledge_id, vector, text_hash, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(knowledge_id) DO UPDATE SET vector = excluded.vector,
                 text_hash = excluded.text_hash, updated_at = excluded.updated_at""",
            (knowledge_id, json.dumps(vector, separators=(",", ":")), hashlib.sha256(text.encode("utf-8")).hexdigest(), timestamp),
        )
        connection.execute(
            """INSERT INTO search_chunks
               (id, knowledge_id, text, chunk_kind, source_id, vector, created_at, updated_at)
               VALUES (?, ?, ?, 'knowledge', ?, ?, ?, ?)""",
            (str(uuid.uuid4()), knowledge_id, text, knowledge_id,
             json.dumps(vector, separators=(",", ":")), timestamp, timestamp),
        )
    return True


def cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0




def search_context(question: str, *, streamer_ids: Optional[list[str]] = None, asset_ids: Optional[list[str]] = None, recorded_from: Optional[str] = None, recorded_to: Optional[str] = None) -> list[sqlite3.Row]:
    terms = [term.lower() for term in re.findall(r"[\wА-Яа-яЁё-]{3,}", question)]
    with db() as connection:
        conditions = [
            "analyses.status = 'completed'",
            "COALESCE(analyses.review_status, 'unreviewed') <> 'rejected'",
            "analyses.id = (SELECT latest.id FROM analyses latest WHERE latest.asset_id = analyses.asset_id AND latest.status = 'completed' AND COALESCE(latest.review_status, 'unreviewed') <> 'rejected' ORDER BY latest.created_at DESC, latest.id DESC LIMIT 1)",
        ]
        params: list[Any] = []
        if streamer_ids:
            conditions.append("assets.streamer_id IN (" + ",".join("?" for _ in streamer_ids) + ")")
            params.extend(streamer_ids)
        if asset_ids:
            conditions.append("assets.id IN (" + ",".join("?" for _ in asset_ids) + ")")
            params.extend(asset_ids)
        if recorded_from:
            conditions.append("assets.recorded_at >= ?")
            params.append(recorded_from)
        if recorded_to:
            conditions.append("assets.recorded_at <= ?")
            params.append(recorded_to)
        rows = connection.execute(
            """SELECT analyses.*, assets.title, assets.filename, assets.id AS asset_id
               FROM analyses JOIN assets ON assets.id = analyses.asset_id
               WHERE """ + " AND ".join(conditions) + " ORDER BY analyses.created_at DESC",
            params,
        ).fetchall()
        embedding_rows = connection.execute(
            "SELECT analysis_id, vector FROM analysis_embeddings"
        ).fetchall()
        artifact_text: dict[str, str] = {}
        analysis_ids = [row["id"] for row in rows]
        if analysis_ids:
            placeholders = ",".join("?" for _ in analysis_ids)
            artifact_rows = connection.execute(
                f"""SELECT analysis_id, start_sec, end_sec, text AS value, kind
                    FROM segments WHERE analysis_id IN ({placeholders}) AND text <> '' AND review_status <> 'rejected'
                    UNION ALL
                    SELECT analysis_id, start_sec, end_sec, label || ' ' || details AS value, category AS kind
                    FROM events WHERE analysis_id IN ({placeholders}) AND review_status <> 'rejected'""",
                (*analysis_ids, *analysis_ids),
            ).fetchall()
            for artifact in artifact_rows:
                start = artifact["start_sec"] if artifact["start_sec"] is not None else "?"
                end = artifact["end_sec"] if artifact["end_sec"] is not None else "?"
                artifact_text.setdefault(artifact["analysis_id"], "")
                artifact_text[artifact["analysis_id"]] += f" {artifact['kind']} {start}-{end} {artifact['value']}"
    query_vector = run_qwen_embedding(question, model_config())
    if query_vector and embedding_rows:
        vectors = {row["analysis_id"]: json.loads(row["vector"]) for row in embedding_rows}
        ranked = sorted(
            ((cosine_similarity(query_vector, vectors[row["id"]]), row) for row in rows if row["id"] in vectors),
            key=lambda item: item[0], reverse=True,
        )
        semantic = [row for score, row in ranked if score > 0.15][:5]
        if semantic:
            return semantic
    if not terms:
        return rows[:5]
    scored = []
    for row in rows:
        haystack = f"{row['title']} {row['summary']} {row['transcript']} {artifact_text.get(row['id'], '')}".lower()
        score = sum(haystack.count(term) for term in terms)
        if score:
            scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in scored[:5]]


def search_knowledge(question: str, *, streamer_ids: Optional[list[str]] = None) -> list[sqlite3.Row]:
    terms = [term.lower() for term in re.findall(r"[\wА-Яа-яЁё-]{3,}", question)]
    with db() as connection:
        if streamer_ids:
            placeholders = ",".join("?" for _ in streamer_ids)
            rows = connection.execute(
                "SELECT * FROM knowledge_items WHERE active = 1 AND (streamer_id IS NULL OR streamer_id IN (" + placeholders + ")) ORDER BY updated_at DESC",
                streamer_ids,
            ).fetchall()
        else:
            rows = connection.execute("SELECT * FROM knowledge_items WHERE active = 1 ORDER BY updated_at DESC").fetchall()
        embedding_rows = connection.execute(
            "SELECT knowledge_id, vector FROM knowledge_embeddings"
        ).fetchall()
    query_vector = run_qwen_embedding(question, model_config())
    if query_vector and embedding_rows:
        vectors = {row["knowledge_id"]: json.loads(row["vector"]) for row in embedding_rows}
        ranked = sorted(
            ((cosine_similarity(query_vector, vectors[row["id"]]), row) for row in rows if row["id"] in vectors),
            key=lambda item: item[0], reverse=True,
        )
        semantic = [row for score, row in ranked if score > 0.15][:5]
        if semantic:
            return semantic
    if not terms:
        return rows[:5]
    scored = []
    for row in rows:
        haystack = f"{row['text']} {row['source']}".lower()
        score = sum(haystack.count(term) for term in terms)
        if score:
            scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in scored[:5]]


def collect_question_sources(matches: list[sqlite3.Row], knowledge_matches: list[sqlite3.Row]) -> list[dict[str, Any]]:
    """Build structured, reviewable evidence references for a chat answer."""
    sources: list[dict[str, Any]] = []
    analysis_ids = [row["id"] for row in matches]
    evidence_by_analysis: dict[str, list[sqlite3.Row]] = {analysis_id: [] for analysis_id in analysis_ids}
    if analysis_ids:
        placeholders = ",".join("?" for _ in analysis_ids)
        with db() as connection:
            evidence_rows = connection.execute(
                f"""SELECT id, analysis_id, kind, start_sec, end_sec,
                           text AS excerpt, review_status, NULL AS details
                    FROM segments WHERE analysis_id IN ({placeholders}) AND text <> '' AND review_status <> 'rejected'
                    UNION ALL
                    SELECT id, analysis_id, evidence_kind AS kind, start_sec, end_sec,
                           label AS excerpt, review_status, details
                    FROM events WHERE analysis_id IN ({placeholders})
                    ORDER BY analysis_id, start_sec""",
                (*analysis_ids, *analysis_ids),
            ).fetchall()
        for evidence in evidence_rows:
            evidence_by_analysis.setdefault(evidence["analysis_id"], []).append(evidence)

    for analysis in matches:
        analysis_id = analysis["id"]
        evidence = evidence_by_analysis.get(analysis_id, [])
        if not evidence:
            sources.append({
                "kind": "analysis",
                "asset_id": analysis["asset_id"],
                "analysis_id": analysis_id,
                "title": analysis["title"],
                "excerpt": (analysis["summary"] or "")[:800],
                "review_status": "unreviewed",
            })
            continue
        for item in evidence[:20]:
            details = {}
            if item["details"]:
                try:
                    details = json.loads(item["details"])
                except (TypeError, json.JSONDecodeError):
                    details = {}
            sources.append({
                "kind": item["kind"],
                "asset_id": analysis["asset_id"],
                "analysis_id": analysis_id,
                "evidence_id": item["id"],
                "title": analysis["title"],
                "start_sec": item["start_sec"],
                "end_sec": item["end_sec"],
                "excerpt": (item["excerpt"] or "")[:800],
                "review_status": item["review_status"],
                "details": details,
            })
    for item in knowledge_matches:
        sources.append({
            "kind": "knowledge",
            "knowledge_id": item["id"],
            "revision": item["revision"],
            "excerpt": (item["text"] or "")[:800],
            "source": item["source"],
            "review_status": "unreviewed",
        })
    for index, source in enumerate(sources, start=1):
        source["id"] = f"S{index}"
    return sources[:50]


@app.get("/")
def index() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    design = selected_design()
    html = html.replace('class="design-default"', f'class="design-{design.replace(".", "-")}"', 1)
    return HTMLResponse(html)


@app.get("/api/v1/config/ui", tags=["Общее"], summary="Получить настройки интерфейса")
def ui_config() -> dict[str, str]:
    return {"design": selected_design()}


@app.get("/api/v1/health", tags=["Общее"], summary="Проверить состояние сервиса")
def health() -> dict[str, str]:
    return {"status": "ok", "database": "sqlite", "model_runtime": "mlx-vlm"}


@app.get("/api/v1/ready", tags=["Общее"], summary="Проверить готовность компонентов")
def ready() -> JSONResponse:
    checks: dict[str, str] = {}
    try:
        with db() as connection:
            connection.execute("SELECT 1").fetchone()
        checks["database"] = "ok"
    except sqlite3.Error:
        checks["database"] = "error"
    checks["storage"] = "ok" if UPLOAD_DIR.is_dir() and os.access(UPLOAD_DIR, os.W_OK) else "error"
    checks["ffmpeg"] = "ok" if shutil.which("ffmpeg") else "not_configured"
    checks["ffprobe"] = "ok" if shutil.which("ffprobe") else "not_configured"
    mlx_bin = os.environ.get("MLX_VLM_BIN", str(ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate"))
    checks["model_runtime"] = "ok" if Path(mlx_bin).exists() else "not_configured"
    checks["worker"] = "ok" if WORKER_STARTED else "starting"
    settings = model_config()

    def configured_path(value: Any, default: Path) -> Path:
        candidate = Path(str(value or default))
        return candidate if candidate.is_absolute() else ROOT / candidate

    if settings.get("enable_transcription"):
        checks["transcription"] = "ok" if configured_path(settings.get("whisper_bin"), ROOT / ".venv-mlx" / "bin" / "mlx_audio.stt.generate").exists() else "not_configured"
    else:
        checks["transcription"] = "disabled"
    if settings.get("enable_embeddings"):
        checks["embeddings"] = "ok" if configured_path(settings.get("embedding_python_bin"), ROOT / ".venv-mlx" / "bin" / "python").exists() else "not_configured"
    else:
        checks["embeddings"] = "disabled"
    if settings.get("enable_audio_events"):
        yamnet_python = configured_path(settings.get("yamnet_python_bin"), ROOT / ".venv-yamnet" / "bin" / "python")
        yamnet_model = configured_path(settings.get("audio_events_model"), ROOT / "data" / "models" / "yamnet")
        checks["audio_events"] = "ok" if yamnet_python.exists() and yamnet_model.exists() else "not_configured"
    else:
        checks["audio_events"] = "disabled"
    ready_status = all(value in {"ok", "disabled"} for value in checks.values())
    body = {"status": "ready" if ready_status else "not_ready", "checks": checks}
    return JSONResponse(status_code=200 if ready_status else 503, content=body)


def password_hash(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    iterations = 260_000
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def password_matches(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(iterations))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def current_user(authorization: Optional[str]) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Требуется Bearer API-токен.")
    raw_token = authorization.split(" ", 1)[1].strip()
    token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
    with db() as connection:
        row = connection.execute(
            """SELECT users.id, users.username, users.role, users.created_at, users.access_enabled
               FROM api_tokens JOIN users ON users.id = api_tokens.user_id
               WHERE api_tokens.token_hash = ? AND api_tokens.revoked_at IS NULL""",
            (token_hash,),
        ).fetchone()
    if not row:
        raise HTTPException(401, "Недействительный или отозванный API-токен.")
    if not row["access_enabled"]:
        raise HTTPException(403, "Доступ пользователя отключён администратором.")
    return row_dict(row)


def require_admin(authorization: Optional[str]) -> dict[str, Any]:
    user = current_user(authorization)
    if user["role"] != "admin":
        raise HTTPException(403, "Раздел доступен только администратору.")
    return user


@app.post("/api/v1/auth/register", status_code=201, tags=["Авторизация"], summary="Создать пользователя")
def register_user(payload: UserCreate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    if payload.role == "admin":
        require_admin(authorization)
    user_id = str(uuid.uuid4())
    timestamp = now()
    with db() as connection:
        try:
            connection.execute(
                "INSERT INTO users (id, username, password_hash, role, created_at, updated_at, access_enabled) VALUES (?, ?, ?, ?, ?, ?, 1)",
                (user_id, payload.username, password_hash(payload.password), payload.role, timestamp, timestamp),
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "Пользователь с таким именем уже существует.") from exc
    return {"id": user_id, "username": payload.username, "role": payload.role, "created_at": timestamp}


@app.post("/api/v1/auth/token", tags=["Авторизация"], summary="Получить API-токен")
def create_token(payload: LoginCreate) -> dict[str, Any]:
    with db() as connection:
        user = connection.execute("SELECT * FROM users WHERE username = ?", (payload.username,)).fetchone()
        if not user or not password_matches(payload.password, user["password_hash"]):
            raise HTTPException(401, "Неверное имя пользователя или пароль.")
        if not user["access_enabled"]:
            raise HTTPException(403, "Доступ пользователя отключён администратором.")
        raw_token = secrets.token_urlsafe(32)
        timestamp = now()
        connection.execute(
            "INSERT INTO api_tokens VALUES (?, ?, ?, ?, ?, NULL)",
            (str(uuid.uuid4()), user["id"], hashlib.sha256(raw_token.encode()).hexdigest(), raw_token[:8], timestamp),
        )
    return {"access_token": raw_token, "token_type": "bearer", "username": user["username"], "role": user["role"], "access_enabled": bool(user["access_enabled"])}


@app.get("/api/v1/auth/me", tags=["Авторизация"], summary="Проверить API-токен")
def auth_me(authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    return current_user(authorization)


@app.post("/api/v1/auth/revoke", tags=["Авторизация"], summary="Отозвать текущий API-токен")
def revoke_token(authorization: Optional[str] = Header(None)) -> dict[str, str]:
    current_user(authorization)
    raw_token = authorization.split(" ", 1)[1].strip() if authorization else ""
    with db() as connection:
        connection.execute(
            "UPDATE api_tokens SET revoked_at = ? WHERE token_hash = ?",
            (now(), hashlib.sha256(raw_token.encode()).hexdigest()),
        )
    return {"status": "revoked"}


@app.get("/api/v1/admin/users", tags=["Администрирование"], summary="Список пользователей для администратора")
def admin_users(limit: int = 20, cursor: Optional[str] = None, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    require_admin(authorization)
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
    cursor_values = decode_list_cursor(cursor)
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
    rows = rows[:limit]
    items = [row_dict(row) for row in rows]
    next_cursor = encode_list_cursor(items[-1]["created_at"], items[-1]["id"]) if has_next and items else None
    return {"items": items, "next_cursor": next_cursor}


@app.get("/api/v1/admin/tokens", tags=["Администрирование"], summary="Список токенов для администратора")
def admin_tokens(limit: int = 20, cursor: Optional[str] = None, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    require_admin(authorization)
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
    cursor_values = decode_list_cursor(cursor)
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
    next_cursor = encode_list_cursor(items[-1]["created_at"], items[-1]["id"]) if has_next and items else None
    return {"items": items, "next_cursor": next_cursor, "active_count": active_count, "revoked_count": revoked_count}


@app.patch("/api/v1/admin/users/{user_id}/access", tags=["Администрирование"], summary="Изменить доступ пользователя")
def admin_update_access(user_id: str, payload: AccessUpdate, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    require_admin(authorization)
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


@app.post("/api/v1/admin/users/{user_id}/tokens", status_code=201, tags=["Администрирование"], summary="Выдать новый токен пользователю")
def admin_issue_token(user_id: str, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    require_admin(authorization)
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
    return {"id": token_id, "user_id": user_id, "username": user["username"], "role": user["role"], "access_enabled": bool(user["access_enabled"]), "access_token": raw_token, "token_type": "bearer", "created_at": timestamp}


@app.patch("/api/v1/admin/tokens/{token_id}/revoke", tags=["Администрирование"], summary="Запретить токен")
def admin_revoke_token(token_id: str, authorization: Optional[str] = Header(None)) -> dict[str, str]:
    require_admin(authorization)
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
    return {"status": "revoked"}


@app.delete("/api/v1/admin/tokens/{token_id}", status_code=204, tags=["Администрирование"], summary="Удалить токен")
def admin_delete_token(token_id: str, authorization: Optional[str] = Header(None)) -> Response:
    require_admin(authorization)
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
    return Response(status_code=204)


@app.post("/api/v1/admin/backup", tags=["Администрирование"], summary="Создать и проверить резервную копию")
def admin_backup(authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    require_admin(authorization)
    backup_dir = DATA_DIR / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    archive_path = backup_dir / f"backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.tar.gz"
    script_path = ROOT / "scripts" / "backup.py"
    try:
        completed = subprocess.run(
            [sys.executable, str(script_path), "backup", "--output", str(archive_path)],
            cwd=ROOT, capture_output=True, text=True, timeout=600, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        archive_path.unlink(missing_ok=True)
        raise HTTPException(504, "Создание резервной копии превысило лимит времени.") from exc
    if completed.returncode != 0 or not archive_path.exists():
        archive_path.unlink(missing_ok=True)
        detail = (completed.stderr or completed.stdout or "Не удалось создать резервную копию.").strip()
        raise HTTPException(500, detail[-1000:])
    return {"status": "completed", "filename": archive_path.name, "size_bytes": archive_path.stat().st_size, "verified": "Проверка пройдена" in completed.stdout}


@app.get("/api/v1/admin/backups", tags=["Администрирование"], summary="Список резервных копий")
def admin_backups(authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    require_admin(authorization)
    backup_dir = DATA_DIR / "backups"
    if not backup_dir.exists():
        return {"items": []}
    items = []
    for path in sorted(backup_dir.glob("backup-*.tar.gz"), key=lambda item: item.stat().st_mtime, reverse=True):
        stat = path.stat()
        items.append({"filename": path.name, "size_bytes": stat.st_size, "created_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()})
    return {"items": items}


@app.post("/api/v1/admin/backups/{filename}/verify", tags=["Администрирование"], summary="Проверить резервную копию")
def verify_admin_backup(filename: str, authorization: Optional[str] = Header(None)) -> dict[str, Any]:
    """Verify one archive without extracting or changing live application data."""
    require_admin(authorization)
    if not re.fullmatch(r"backup-\d{8}-\d{6}\.tar\.gz", filename):
        raise HTTPException(422, "Недопустимое имя резервной копии.")
    archive_path = (DATA_DIR / "backups" / filename).resolve()
    backup_dir = (DATA_DIR / "backups").resolve()
    if archive_path.parent != backup_dir or not archive_path.is_file():
        raise HTTPException(404, "Резервная копия не найдена.")
    script_path = ROOT / "scripts" / "backup.py"
    try:
        completed = subprocess.run(
            [sys.executable, str(script_path), "verify", str(archive_path)],
            cwd=ROOT, capture_output=True, text=True, timeout=600, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Проверка резервной копии превысила лимит времени.") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "Проверка резервной копии не пройдена.").strip()
        raise HTTPException(422, detail[-1000:])
    stat = archive_path.stat()
    return {
        "status": "verified",
        "filename": filename,
        "size_bytes": stat.st_size,
        "verified_at": now(),
    }


@app.post("/api/v1/streamers", status_code=201, tags=["Стримеры"], summary="Создать карточку стримера")
def create_streamer(payload: StreamerCreate) -> dict[str, Any]:
    streamer_id = str(uuid.uuid4())
    timestamp = now()
    with db() as connection:
        connection.execute(
            "INSERT INTO streamers (id, display_name, aliases, channels, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (streamer_id, payload.display_name, json.dumps(payload.aliases, ensure_ascii=False), json.dumps(payload.channels, ensure_ascii=False), payload.description, timestamp, timestamp),
        )
    return {"id": streamer_id, **payload.model_dump(), "created_at": timestamp, "updated_at": timestamp}


@app.get("/api/v1/streamers", tags=["Стримеры"], summary="Получить список стримеров")
def list_streamers(limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
    cursor_values = decode_list_cursor(cursor)
    where = ""
    params: list[Any] = []
    if cursor_values:
        where = " WHERE (updated_at < ? OR (updated_at = ? AND id < ?))"
        params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
    with db() as connection:
        rows = connection.execute("SELECT * FROM streamers" + where + " ORDER BY updated_at DESC, id DESC LIMIT ?", (*params, limit + 1)).fetchall()
    has_next = len(rows) > limit
    rows = rows[:limit]
    result = []
    for row in rows:
        item = row_dict(row)
        item["aliases"] = json.loads(item["aliases"])
        item["channels"] = json.loads(item["channels"] or "[]")
        result.append(item)
    next_cursor = encode_list_cursor(result[-1]["updated_at"], result[-1]["id"]) if has_next and result else None
    return {"items": result, "next_cursor": next_cursor}


@app.get("/api/v1/streamers/{streamer_id}", tags=["Стримеры"], summary="Получить карточку стримера")
def get_streamer(streamer_id: str) -> dict[str, Any]:
    with db() as connection:
        row = connection.execute("SELECT * FROM streamers WHERE id = ?", (streamer_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Стример не найден.")
    item = row_dict(row)
    item["aliases"] = json.loads(item["aliases"])
    item["channels"] = json.loads(item["channels"] or "[]")
    return item


@app.patch("/api/v1/streamers/{streamer_id}", tags=["Стримеры"], summary="Изменить карточку стримера")
def update_streamer(streamer_id: str, payload: StreamerUpdate) -> dict[str, Any]:
    changes = payload.model_dump(exclude_unset=True)
    if not changes:
        return get_streamer(streamer_id)
    timestamp = now()
    with db() as connection:
        if not connection.execute("SELECT 1 FROM streamers WHERE id = ?", (streamer_id,)).fetchone():
            raise HTTPException(404, "Стример не найден.")
        values = {"updated_at": timestamp}
        if "display_name" in changes: values["display_name"] = changes["display_name"]
        if "aliases" in changes: values["aliases"] = json.dumps(changes["aliases"], ensure_ascii=False)
        if "channels" in changes: values["channels"] = json.dumps(changes["channels"], ensure_ascii=False)
        if "description" in changes: values["description"] = changes["description"]
        connection.execute(
            "UPDATE streamers SET display_name = COALESCE(?, display_name), aliases = COALESCE(?, aliases), channels = COALESCE(?, channels), description = COALESCE(?, description), updated_at = ? WHERE id = ?",
            (values.get("display_name"), values.get("aliases"), values.get("channels"), values.get("description"), timestamp, streamer_id),
        )
    return get_streamer(streamer_id)


@app.post("/api/v1/profiles", status_code=201, tags=["Профили"], summary="Создать профиль анализа")
def create_profile(payload: ProfileCreate) -> dict[str, Any]:
    profile_id = str(uuid.uuid4())
    timestamp = now()
    with db() as connection:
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


@app.get("/api/v1/profiles", tags=["Профили"], summary="Получить профили анализа")
def list_profiles(limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
    cursor_values = decode_list_cursor(cursor)
    where = ""
    params: list[Any] = []
    if cursor_values:
        where = " WHERE (updated_at < ? OR (updated_at = ? AND id < ?))"
        params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
    with db() as connection:
        rows = connection.execute("SELECT * FROM profiles" + where + " ORDER BY updated_at DESC, id DESC LIMIT ?", (*params, limit + 1)).fetchall()
    has_next = len(rows) > limit
    rows = rows[:limit]
    result = []
    for row in rows:
        item = row_dict(row)
        item["categories"] = json.loads(item["categories"])
        result.append(item)
    next_cursor = encode_list_cursor(result[-1]["updated_at"], result[-1]["id"]) if has_next and result else None
    return {"items": result, "next_cursor": next_cursor}


@app.get("/api/v1/profiles/{profile_id}", tags=["Профили"], summary="Получить профиль анализа")
def get_profile(profile_id: str) -> dict[str, Any]:
    with db() as connection:
        row = connection.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Профиль не найден.")
    result = row_dict(row)
    result["categories"] = json.loads(result["categories"] or "[]")
    return result


@app.get("/api/v1/profiles/{profile_id}/revisions", tags=["Профили"], summary="Получить историю профиля")
def list_profile_revisions(profile_id: str) -> list[dict[str, Any]]:
    with db() as connection:
        if not connection.execute("SELECT 1 FROM profiles WHERE id = ?", (profile_id,)).fetchone():
            raise HTTPException(404, "Профиль не найден.")
        rows = connection.execute("SELECT * FROM profile_revisions WHERE profile_id = ? ORDER BY revision DESC", (profile_id,)).fetchall()
    result = []
    for row in rows:
        item = row_dict(row)
        item["categories"] = json.loads(item["categories"] or "[]")
        result.append(item)
    return result


@app.patch("/api/v1/profiles/{profile_id}", tags=["Профили"], summary="Изменить профиль анализа")
def update_profile(profile_id: str, payload: ProfileUpdate) -> dict[str, Any]:
    changes = payload.model_dump(exclude_unset=True)
    timestamp = now()
    with db() as connection:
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
    with db() as connection:
        updated = connection.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
    result = row_dict(updated)
    result["categories"] = json.loads(result["categories"] or "[]")
    return result


@app.post("/api/v1/knowledge", status_code=202, tags=["Знания"], summary="Добавить пользовательское знание")
def create_knowledge(payload: KnowledgeCreate) -> dict[str, Any]:
    ensure_queue_capacity()
    item_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    timestamp = now()
    with db() as connection:
        if payload.streamer_id and not connection.execute("SELECT 1 FROM streamers WHERE id = ?", (payload.streamer_id,)).fetchone():
            raise HTTPException(404, "Стример не найден.")
        connection.execute(
            """INSERT INTO knowledge_items
               (id, streamer_id, kind, text, source, author_id, valid_from, valid_to,
                active, revision, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)""",
            (item_id, payload.streamer_id, payload.kind, payload.text, payload.source,
             payload.author_id, payload.valid_from, payload.valid_to, timestamp, timestamp),
        )
        connection.execute(
            """INSERT INTO knowledge_revisions
               (id, knowledge_id, revision, kind, text, source, author_id, valid_from, valid_to, active, created_at)
               VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, 1, ?)""",
            (str(uuid.uuid4()), item_id, payload.kind, payload.text, payload.source,
             payload.author_id, payload.valid_from, payload.valid_to, timestamp),
        )
        connection.execute(
            """INSERT INTO jobs (id, type, status, stage, progress, payload_json, attempt, created_at, updated_at)
               VALUES (?, 'index_update', 'queued', 'queued', ?, ?, 1, ?, ?)""",
            (job_id, json.dumps({"processed_units": 0, "total_units": 1}), json.dumps({"target_type": "knowledge", "target_id": item_id}), timestamp, timestamp),
        )
    return {"id": item_id, "job_id": job_id, "status": "queued", **payload.model_dump(), "active": True, "revision": 1, "created_at": timestamp, "updated_at": timestamp}


@app.get("/api/v1/knowledge", tags=["Знания"], summary="Получить пользовательские знания")
def list_knowledge(streamer_id: Optional[str] = None, active: bool = True, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
    query = "SELECT * FROM knowledge_items WHERE active = ?"
    params: list[Any] = [int(active)]
    if streamer_id:
        query += " AND streamer_id = ?"
        params.append(streamer_id)
    cursor_values = decode_list_cursor(cursor)
    if cursor_values:
        query += " AND (updated_at < ? OR (updated_at = ? AND id < ?))"
        params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
    query += " ORDER BY updated_at DESC, id DESC LIMIT ?"
    params.append(limit + 1)
    with db() as connection:
        rows = connection.execute(query, params).fetchall()
    has_next = len(rows) > limit
    rows = rows[:limit]
    items = [row_dict(row) for row in rows]
    next_cursor = encode_list_cursor(items[-1]["updated_at"], items[-1]["id"]) if has_next and items else None
    return {"items": items, "next_cursor": next_cursor}


@app.get("/api/v1/knowledge/{item_id}", tags=["Знания"], summary="Получить пользовательское знание")
def get_knowledge(item_id: str) -> dict[str, Any]:
    with db() as connection:
        row = connection.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Знание не найдено.")
    return row_dict(row)


@app.get("/api/v1/knowledge/{item_id}/revisions", tags=["Знания"], summary="Получить историю знания")
def list_knowledge_revisions(item_id: str) -> list[dict[str, Any]]:
    with db() as connection:
        if not connection.execute("SELECT 1 FROM knowledge_items WHERE id = ?", (item_id,)).fetchone():
            raise HTTPException(404, "Знание не найдено.")
        rows = connection.execute("SELECT * FROM knowledge_revisions WHERE knowledge_id = ? ORDER BY revision DESC", (item_id,)).fetchall()
    return [row_dict(row) for row in rows]


@app.patch("/api/v1/knowledge/{item_id}", status_code=202, tags=["Знания"], summary="Исправить пользовательское знание")
def update_knowledge(item_id: str, payload: KnowledgeUpdate) -> dict[str, Any]:
    timestamp = now()
    job_id = str(uuid.uuid4())
    with db() as connection:
        row = connection.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Знание не найдено.")
        ensure_queue_capacity()
        if payload.expected_revision is not None and payload.expected_revision != row["revision"]:
            raise HTTPException(409, "REVISION_CONFLICT: знание уже изменилось.")
        text_value = payload.text if payload.text is not None else row["text"]
        source_value = payload.source if payload.source is not None else row["source"]
        active_value = int(payload.active) if payload.active is not None else row["active"]
        author_value = payload.author_id if payload.author_id is not None else row["author_id"]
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
    result = row_dict(updated)
    result["job_id"] = job_id
    result["status"] = "queued"
    return result


@app.delete("/api/v1/knowledge/{item_id}", status_code=204, tags=["Знания"], summary="Исключить знание из поиска")
def delete_knowledge(item_id: str) -> Response:
    with db() as connection:
        if not connection.execute("SELECT 1 FROM knowledge_items WHERE id = ?", (item_id,)).fetchone():
            raise HTTPException(404, "Знание не найдено.")
        row = connection.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
        next_revision = row["revision"] + 1
        connection.execute(
            "INSERT INTO knowledge_revisions VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
            (str(uuid.uuid4()), item_id, next_revision, row["kind"], row["text"], row["source"], now()),
        )
        connection.execute("UPDATE knowledge_items SET active = 0, revision = revision + 1, updated_at = ? WHERE id = ?", (now(), item_id))
        connection.execute("DELETE FROM knowledge_embeddings WHERE knowledge_id = ?", (item_id,))
        connection.execute("DELETE FROM search_chunks WHERE knowledge_id = ?", (item_id,))
    return Response(status_code=204)


@app.post("/api/v1/assets", status_code=201, tags=["Материалы"], summary="Загрузить видео или изображение")
async def upload_asset(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    streamer_id: Optional[str] = Form(None),
    profile_id: Optional[str] = Form(None),
    source_url: Optional[str] = Form(None),
    recorded_at: Optional[str] = Form(None),
    idempotency_key: str = Header(..., alias="Idempotency-Key"),
) -> dict[str, Any]:
    idempotency_key = require_idempotency_key(idempotency_key)
    content_type = file.content_type or mimetypes.guess_type(file.filename or "")[0] or ""
    if content_type not in VIDEO_TYPES | IMAGE_TYPES:
        raise HTTPException(415, "Поддерживаются MP4, JPEG и PNG.")
    if content_type in VIDEO_TYPES and not streamer_id:
        raise HTTPException(422, "Для видео нужно указать streamer_id.")
    limit = MAX_IMAGE_BYTES if content_type in IMAGE_TYPES else MAX_VIDEO_BYTES
    asset_id = str(uuid.uuid4())
    destination = UPLOAD_DIR / f"{asset_id}_{safe_name(file.filename or 'upload')}"
    digest = hashlib.sha256()
    size = 0
    with destination.open("wb") as output:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                destination.unlink(missing_ok=True)
                raise HTTPException(413, "Файл превышает допустимый размер.")
            digest.update(chunk)
            output.write(chunk)
    request_hash = idempotency_hash({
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
        cached = cached_idempotent_response(idempotency_key, "/api/v1/assets", request_hash)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    if cached is not None:
        destination.unlink(missing_ok=True)
        return cached
    try:
        media_info = inspect_media(destination, content_type)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    timestamp = now()
    if recorded_at:
        try:
            recorded_at = datetime.fromisoformat(recorded_at.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
        except ValueError as exc:
            destination.unlink(missing_ok=True)
            raise HTTPException(422, "recorded_at должен быть датой ISO 8601.") from exc
    with db() as connection:
        if streamer_id and not connection.execute("SELECT 1 FROM streamers WHERE id = ?", (streamer_id,)).fetchone():
            destination.unlink(missing_ok=True)
            raise HTTPException(404, "Стример не найден.")
        if profile_id and not connection.execute("SELECT 1 FROM profiles WHERE id = ?", (profile_id,)).fetchone():
            destination.unlink(missing_ok=True)
            raise HTTPException(404, "Профиль анализа не найден.")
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
    store_idempotent_response(idempotency_key, "/api/v1/assets", request_hash, response)
    return response


@app.get("/api/v1/assets", tags=["Материалы"], summary="Получить список материалов")
def list_assets(limit: int = 20, cursor: Optional[str] = None, streamer_id: Optional[str] = None, status: Optional[str] = None, recorded_from: Optional[str] = None, recorded_to: Optional[str] = None) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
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
    cursor_values = decode_list_cursor(cursor)
    if cursor_values:
        conditions.append("(created_at < ? OR (created_at = ? AND id < ?))")
        params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    with db() as connection:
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
        item = row_dict(row)
        item["technical_warnings"] = json.loads(item["technical_warnings"] or "[]")
        result.append(item)
    next_cursor = encode_list_cursor(result[-1]["created_at"], result[-1]["id"]) if has_next and result else None
    return {"items": result, "next_cursor": next_cursor}


@app.get("/api/v1/assets/{asset_id}", tags=["Материалы"], summary="Получить данные материала")
def get_asset(asset_id: str) -> dict[str, Any]:
    with db() as connection:
        row = connection.execute(
            """SELECT id, streamer_id, title, source_url, recorded_at, filename, media_type,
                      size_bytes, sha256, status, created_at, duration_sec, width,
                      height, video_codec, audio_codec, has_audio, technical_warnings
               FROM assets WHERE id = ?""",
            (asset_id,),
        ).fetchone()
    if not row:
        raise HTTPException(404, "Материал не найден.")
    item = row_dict(row)
    item["technical_warnings"] = json.loads(item["technical_warnings"] or "[]")
    return item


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
        headers["Content-Disposition"] = f'inline; filename="{safe_name(filename)}"'
    return StreamingResponse(content(), status_code=206, media_type=media_type, headers=headers)


@app.get("/api/v1/assets/{asset_id}/content", tags=["Материалы"], summary="Открыть исходный материал")
def asset_content(asset_id: str, request: Request) -> Response:
    with db() as connection:
        row = connection.execute("SELECT path, filename, media_type FROM assets WHERE id = ?", (asset_id,)).fetchone()
    if not row or not Path(row["path"]).is_file():
        raise HTTPException(404, "Файл материала не найден.")
    return ranged_file_response(Path(row["path"]), row["media_type"], request, row["filename"])


@app.delete("/api/v1/assets/{asset_id}", status_code=204, tags=["Материалы"], summary="Удалить материал и его результаты")
def delete_asset(asset_id: str) -> Response:
    with db() as connection:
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
                    (json.dumps(sources, ensure_ascii=False), json.dumps(warnings, ensure_ascii=False), now(), question["id"]),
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
                shutil.rmtree(UPLOAD_DIR / "frames" / analysis_id, ignore_errors=True)
        connection.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
    Path(asset["path"]).unlink(missing_ok=True)
    return Response(status_code=204)


@app.post("/api/v1/analyses", status_code=202, tags=["Анализ"], summary="Запустить новую версию анализа", responses={429: {"description": "Очередь заданий заполнена"}})
def create_analysis(payload: AnalysisCreate, idempotency_key: str = Header(..., alias="Idempotency-Key")) -> dict[str, Any]:
    idempotency_key = require_idempotency_key(idempotency_key)
    request_hash = idempotency_hash(payload.model_dump())
    cached = cached_idempotent_response(idempotency_key, "/api/v1/analyses", request_hash)
    if cached is not None:
        return cached
    ensure_queue_capacity()
    timestamp = now()
    analysis_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    settings = model_config()
    profile_revision = None
    with db() as connection:
        asset = connection.execute("SELECT id FROM assets WHERE id = ?", (payload.asset_id,)).fetchone()
        if not asset:
            raise HTTPException(404, "Материал не найден.")
        if payload.profile_id and not connection.execute("SELECT 1 FROM profiles WHERE id = ?", (payload.profile_id,)).fetchone():
            raise HTTPException(404, "Профиль анализа не найден.")
        if payload.profile_id:
            profile_revision = connection.execute("SELECT revision FROM profiles WHERE id = ?", (payload.profile_id,)).fetchone()[0]
        connection.execute(
            """INSERT INTO analyses
               (id, asset_id, profile_id, model_id, model_revision, profile_revision,
                processing_config, status, transcript, summary, warnings, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', '', '', '[]', ?, ?)""",
            (analysis_id, payload.asset_id, payload.profile_id, settings.get("model"),
             model_config_revision(settings), profile_revision,
             json.dumps(settings, ensure_ascii=False, sort_keys=True), timestamp, timestamp),
        )
        connection.execute(
            """INSERT INTO jobs (id, type, analysis_id, status, stage, progress, attempt, created_at, updated_at)
               VALUES (?, 'analysis', ?, 'queued', 'queued', ?, 1, ?, ?)""",
            (job_id, analysis_id, json.dumps({"processed_units": 0, "total_units": 4}), timestamp, timestamp),
        )
    response = {"analysis_id": analysis_id, "job_id": job_id, "status": "queued", "profile_id": payload.profile_id}
    store_idempotent_response(idempotency_key, "/api/v1/analyses", request_hash, response)
    return response


def job_payload(row: sqlite3.Row) -> dict[str, Any]:
    item = row_dict(row)
    item["progress"] = json.loads(item.get("progress") or "{}")
    return item


@app.get("/api/v1/jobs", tags=["Анализ"], summary="Получить список заданий")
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
    cursor_values = decode_list_cursor(cursor)
    if cursor_values:
        query += " AND " if filters else " WHERE "
        query += "(jobs.created_at < ? OR (jobs.created_at = ? AND jobs.id < ?))"
        params = (*params, cursor_values[0], cursor_values[0], cursor_values[1])
    query += " ORDER BY jobs.created_at DESC, jobs.id DESC LIMIT ?"
    with db() as connection:
        rows = connection.execute(query, (*params, limit + 1)).fetchall()
    has_next = len(rows) > limit
    rows = rows[:limit]
    items = [job_payload(row) for row in rows]
    next_cursor = encode_list_cursor(items[-1]["created_at"], items[-1]["id"]) if has_next and items else None
    return {"items": items, "next_cursor": next_cursor}


@app.get("/api/v1/jobs/{job_id}", tags=["Анализ"], summary="Получить состояние задания")
def get_job(job_id: str) -> dict[str, Any]:
    with db() as connection:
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


@app.post("/api/v1/jobs/{job_id}/cancel", status_code=202, tags=["Анализ"], summary="Отменить задание")
def cancel_job(job_id: str) -> dict[str, Any]:
    timestamp = now()
    with db() as connection:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Задание не найдено.")
        if row["status"] not in {"queued", "running"}:
            raise HTTPException(409, "Отменить можно только задание в очереди или выполняющееся задание.")
        if row["status"] == "running":
            connection.execute("UPDATE jobs SET cancel_requested = 1, stage = 'cancellation_requested', updated_at = ? WHERE id = ?", (timestamp, job_id))
            return {"job_id": job_id, "status": "running", "cancel_requested": True}
        connection.execute("UPDATE jobs SET status = 'cancelled', stage = 'cancelled', finished_at = ?, updated_at = ? WHERE id = ?", (timestamp, timestamp, job_id))
        if row["analysis_id"]:
            connection.execute("UPDATE analyses SET status = 'cancelled', updated_at = ? WHERE id = ?", (timestamp, row["analysis_id"]))
        if row["question_id"]:
            connection.execute("UPDATE questions SET status = 'cancelled', updated_at = ? WHERE id = ?", (timestamp, row["question_id"]))
    return {"job_id": job_id, "status": "cancelled", "cancel_requested": False}


@app.post("/api/v1/jobs/{job_id}/retry", status_code=202, tags=["Анализ"], summary="Повторить ошибочное задание")
def retry_job(job_id: str) -> dict[str, Any]:
    timestamp = now()
    new_job_id = str(uuid.uuid4())
    with db() as connection:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Задание не найдено.")
        if row["status"] not in {"failed", "cancelled"}:
            raise HTTPException(409, "Повторить можно только ошибочное или отменённое задание.")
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
        connection.execute(
            """INSERT INTO jobs
               (id, type, analysis_id, question_id, payload_json, status, stage, progress, attempt, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, 'queued', 'queued', ?, ?, ?, ?)""",
            (new_job_id, row["type"], row["analysis_id"], row["question_id"], row["payload_json"] or "{}", json.dumps({"processed_units": 0, "total_units": 1}), row["attempt"] + 1, timestamp, timestamp),
        )
    return {"job_id": new_job_id, "analysis_id": row["analysis_id"], "question_id": row["question_id"], "status": "queued"}


@app.get("/api/v1/analyses", tags=["Анализ"], summary="Получить список заданий анализа")
def list_analyses(limit: int = 20, cursor: Optional[str] = None, status: Optional[str] = None, streamer_id: Optional[str] = None) -> dict[str, Any]:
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
    cursor_values = decode_list_cursor(cursor)
    if cursor_values:
        conditions.append("(analyses.created_at < ? OR (analyses.created_at = ? AND analyses.id < ?))")
        params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    with db() as connection:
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
               """ + where + " ORDER BY analyses.created_at DESC, analyses.id DESC LIMIT ?""", (*params, limit + 1)
        ).fetchall()
    has_next = len(rows) > limit
    rows = rows[:limit]
    result = []
    for row in rows:
        item = row_dict(row)
        item["warnings"] = json.loads(item["warnings"])
        item["progress"] = json.loads(item["progress"] or "{}")
        result.append(item)
    next_cursor = encode_list_cursor(result[-1]["created_at"], result[-1]["id"]) if has_next and result else None
    return {"items": result, "next_cursor": next_cursor}


@app.get("/api/v1/analyses/{analysis_id}", tags=["Анализ"], summary="Получить результат анализа")
def get_analysis(analysis_id: str) -> dict[str, Any]:
    with db() as connection:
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
    result = row_dict(row)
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


@app.get("/api/v1/analyses/{analysis_id}/revisions", tags=["Анализ"], summary="Получить историю ревизий анализа")
def list_analysis_revisions(analysis_id: str) -> dict[str, Any]:
    with db() as connection:
        if not connection.execute("SELECT 1 FROM analyses WHERE id = ?", (analysis_id,)).fetchone():
            raise HTTPException(404, "Анализ не найден.")
        rows = connection.execute(
            "SELECT * FROM analysis_revisions WHERE analysis_id = ? ORDER BY revision DESC, created_at DESC",
            (analysis_id,),
        ).fetchall()
    items = []
    for row in rows:
        item = row_dict(row)
        for field in ("audio_events", "warnings", "structured_result"):
            try:
                item[field] = json.loads(item[field] or ("{}" if field == "structured_result" else "[]"))
            except (TypeError, json.JSONDecodeError):
                item[field] = {} if field == "structured_result" else []
        items.append(item)
    return {"items": items, "current_revision": items[0]["revision"] if items else None}


@app.post("/api/v1/analyses/{analysis_id}/revisions/{revision}/restore", tags=["Анализ"], summary="Восстановить ревизию анализа")
def restore_analysis_revision(analysis_id: str, revision: int) -> dict[str, Any]:
    if revision < 1:
        raise HTTPException(422, "Номер ревизии должен быть положительным.")
    timestamp = now()
    with db() as connection:
        analysis = connection.execute(
            "SELECT id, revision FROM analyses WHERE id = ?", (analysis_id,)
        ).fetchone()
        if not analysis:
            raise HTTPException(404, "Анализ не найден.")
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
        connection.execute(
            """INSERT INTO analysis_revisions
               (id, analysis_id, revision, summary, structured_result, transcript, audio_events,
                warnings, review_status, source, feedback_id, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'corrected', 'restore', NULL, ?)""",
            (str(uuid.uuid4()), analysis_id, next_revision, source["summary"], source["structured_result"],
             source["transcript"], source["audio_events"], source["warnings"], timestamp),
        )
        current = connection.execute(
            "SELECT summary, revision, review_status FROM analyses WHERE id = ?", (analysis_id,)
        ).fetchone()
    # The restored text must immediately replace the previous searchable version.
    reindex_analysis(analysis_id)
    return {
        "analysis_id": analysis_id,
        "status": "restored",
        "restored_from_revision": revision,
        "revision": current["revision"],
        "review_status": current["review_status"],
        "summary": current["summary"],
    }


def _analysis_evidence_page(table: str, analysis_id: str, limit: int, cursor: Optional[str]) -> dict[str, Any]:
    """Return a cursor-paginated page of structured analysis evidence."""
    if table not in {"segments", "events"}:
        raise ValueError("unsupported evidence table")
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
    cursor_values = decode_list_cursor(cursor)
    conditions = ["analysis_id = ?"]
    params: list[Any] = [analysis_id]
    if cursor_values:
        conditions.append("(created_at < ? OR (created_at = ? AND id < ?))")
        params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
    with db() as connection:
        if not connection.execute("SELECT 1 FROM analyses WHERE id = ?", (analysis_id,)).fetchone():
            raise HTTPException(404, "Анализ не найден.")
        rows = connection.execute(
            f"SELECT * FROM {table} WHERE {' AND '.join(conditions)} ORDER BY created_at DESC, id DESC LIMIT ?",
            (*params, limit + 1),
        ).fetchall()
    has_next = len(rows) > limit
    rows = rows[:limit]
    items = []
    for row in rows:
        item = row_dict(row)
        if table == "events":
            try:
                item["details"] = json.loads(item.get("details") or "{}")
            except json.JSONDecodeError:
                item["details"] = {}
        items.append(item)
    next_cursor = encode_list_cursor(items[-1]["created_at"], items[-1]["id"]) if has_next and items else None
    return {"items": items, "next_cursor": next_cursor}


@app.get("/api/v1/analyses/{analysis_id}/segments", tags=["Анализ"], summary="Получить сегменты анализа")
def list_analysis_segments(analysis_id: str, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
    return _analysis_evidence_page("segments", analysis_id, limit, cursor)


@app.get("/api/v1/analyses/{analysis_id}/events", tags=["Анализ"], summary="Получить события анализа")
def list_analysis_events(analysis_id: str, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
    return _analysis_evidence_page("events", analysis_id, limit, cursor)


@app.get("/api/v1/analyses/{analysis_id}/frames", tags=["Анализ"], summary="Получить выборку кадров анализа")
def list_analysis_frames(analysis_id: str, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
    cursor_values = decode_list_cursor(cursor)
    conditions = ["analysis_id = ?"]
    params: list[Any] = [analysis_id]
    if cursor_values:
        conditions.append("(created_at < ? OR (created_at = ? AND id < ?))")
        params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
    with db() as connection:
        if not connection.execute("SELECT 1 FROM analyses WHERE id = ?", (analysis_id,)).fetchone():
            raise HTTPException(404, "Анализ не найден.")
        rows = connection.execute(
            "SELECT * FROM frames WHERE " + " AND ".join(conditions) + " ORDER BY created_at DESC, id DESC LIMIT ?",
            (*params, limit + 1),
        ).fetchall()
    has_next = len(rows) > limit
    rows = rows[:limit]
    items = [row_dict(row) for row in rows]
    next_cursor = encode_list_cursor(items[-1]["created_at"], items[-1]["id"]) if has_next and items else None
    return {"items": items, "next_cursor": next_cursor}


@app.get("/api/v1/analyses/{analysis_id}/frames/{frame_id}/content", tags=["Анализ"], summary="Получить изображение кадра")
def analysis_frame_content(analysis_id: str, frame_id: str) -> FileResponse:
    with db() as connection:
        frame = connection.execute(
            "SELECT path FROM frames WHERE id = ? AND analysis_id = ?",
            (frame_id, analysis_id),
        ).fetchone()
    if not frame:
        raise HTTPException(404, "Кадр не найден.")
    frame_path = Path(frame["path"])
    # Older analyses may contain an absolute path from a previous project
    # location. Resolve the frame by its safe basename inside the current
    # analysis directory before declaring it unavailable.
    if not frame_path.is_file():
        candidate = UPLOAD_DIR / "frames" / analysis_id / frame_path.name
        if candidate.is_file() and candidate.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            frame_path = candidate
    if not frame_path.is_file() or frame_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(404, "Файл кадра недоступен.")
    return FileResponse(frame_path, media_type=mimetypes.guess_type(frame_path.name)[0] or "image/jpeg")


def complete_question(payload: QuestionCreate, *, question_id: Optional[str] = None, idempotency_key: Optional[str] = None) -> dict[str, Any]:
    request_hash = idempotency_hash(payload.model_dump())
    cached = cached_idempotent_response(idempotency_key, "/api/v1/questions", request_hash)
    if cached is not None:
        return cached
    conversation_id = payload.conversation_id or str(uuid.uuid4())
    scoped_streamers = payload.scope.streamer_ids if payload.scope else payload.streamer_ids
    scoped_assets = payload.scope.asset_ids if payload.scope else payload.asset_ids
    recorded_from = payload.scope.recorded_from if payload.scope else None
    recorded_to = payload.scope.recorded_to if payload.scope else None
    if recorded_from or recorded_to:
        try:
            parsed_from = datetime.fromisoformat(recorded_from.replace("Z", "+00:00")) if recorded_from else None
            parsed_to = datetime.fromisoformat(recorded_to.replace("Z", "+00:00")) if recorded_to else None
        except ValueError as exc:
            raise HTTPException(422, "Даты области вопроса должны быть в формате ISO 8601.") from exc
        if parsed_from and parsed_to and parsed_from > parsed_to:
            raise HTTPException(422, "recorded_from не может быть позже recorded_to.")
    if payload.mode == "knowledge" and not scoped_assets and not scoped_streamers:
        # An empty scope is only invalid when the caller explicitly supplied one.
        matches = search_context(payload.question, recorded_from=recorded_from, recorded_to=recorded_to)
        knowledge_matches = search_knowledge(payload.question)
    elif payload.mode == "knowledge":
        matches = search_context(payload.question, streamer_ids=scoped_streamers, asset_ids=scoped_assets, recorded_from=recorded_from, recorded_to=recorded_to)
        knowledge_matches = search_knowledge(payload.question, streamer_ids=scoped_streamers)
    else:
        matches = []
        knowledge_matches = []
    structured_sources = collect_question_sources(matches, knowledge_matches)
    coverage = "partial" if structured_sources else "unknown"
    insufficient_evidence = not bool(structured_sources)
    warnings: list[str] = []
    if structured_sources:
        warnings.append("Ответ относится к найденным источникам; полнота всех упоминаний не подтверждена.")
    question_id = question_id or str(uuid.uuid4())
    question_lower = payload.question.casefold()
    image_assets: list[dict[str, Any]] = []
    if payload.image_asset_ids:
        placeholders = ",".join("?" for _ in payload.image_asset_ids)
        with db() as connection:
            image_rows = connection.execute(
                f"SELECT id, title, path, media_type FROM assets WHERE id IN ({placeholders})",
                payload.image_asset_ids,
            ).fetchall()
        if len(image_rows) != len(set(payload.image_asset_ids)) or any(not row["media_type"].startswith("image/") for row in image_rows):
            raise HTTPException(422, "image_asset_ids должны ссылаться только на загруженные изображения.")
        image_assets = [row_dict(row) for row in image_rows if Path(row["path"]).is_file()]
        if len(image_assets) != len(image_rows):
            raise HTTPException(404, "Файл изображения недоступен.")
    asks_video_count = (
        bool(re.search(r"\bсколько\b|\bколичеств\w*|\bчисл(?:о|а|ом|ами|у|е)?\b", question_lower))
        and any(word in question_lower for word in ("видео", "материал", "файл", "загруз"))
    )
    if image_assets:
        generated_answer = run_qwen_image_question([item["path"] for item in image_assets], payload.question, settings=model_config())
        answer = generated_answer or "Не удалось получить ответ модели по выбранным изображениям."
        source_ids = [item["id"] for item in image_assets]
        structured_sources = [{"type": "asset", "asset_id": item["id"], "title": item["title"]} for item in image_assets]
        coverage = "complete" if generated_answer else "unknown"
        insufficient_evidence = not bool(generated_answer)
        warnings = [] if generated_answer else ["Модель не вернула ответ по изображениям."]
    elif payload.mode == "general":
        generated_answer = run_qwen_question(payload.question, "Режим general: отвечай только по текущему запросу и не выдавай архивные сведения за найденные материалы.", settings=model_config())
        answer = generated_answer or "Не удалось получить ответ от модели."
        source_ids = []
        structured_sources = []
        coverage = "unknown"
        insufficient_evidence = False
        warnings = []
    elif asks_video_count:
        with db() as connection:
            count_conditions = []
            count_params: list[Any] = []
            if scoped_assets:
                count_conditions.append("id IN (" + ",".join("?" for _ in scoped_assets) + ")")
                count_params.extend(scoped_assets)
            if scoped_streamers:
                count_conditions.append("streamer_id IN (" + ",".join("?" for _ in scoped_streamers) + ")")
                count_params.extend(scoped_streamers)
            if recorded_from:
                count_conditions.append("recorded_at >= ?")
                count_params.append(recorded_from)
            if recorded_to:
                count_conditions.append("recorded_at <= ?")
                count_params.append(recorded_to)
            count_where = " WHERE " + " AND ".join(count_conditions) if count_conditions else ""
            video_count = connection.execute("SELECT COUNT(*) FROM assets" + count_where, count_params).fetchone()[0]
        system_context = f"Системная информация базы знаний: всего загружено видео и материалов — {video_count}."
        generated_answer = run_qwen_question(payload.question, system_context, settings=model_config())
        answer = (
            f"Ответ по базе знаний:\n\n{generated_answer}"
            if generated_answer
            else f"По данным базы загружено видео: {video_count}."
        )
        source_ids = []
        structured_sources = []
        coverage = "complete"
        insufficient_evidence = False
        warnings = []
    elif matches or knowledge_matches:
        analysis_snippets = []
        for row in matches:
            block = f"Источник: {row['title']}\n\n{row['summary']}"
            transcript = (row["transcript"] or "").strip()
            if transcript.casefold().strip(" .!?…") in {"продолжение следует", "продолжение следует..."}:
                transcript = ""
            if transcript:
                block += f"\n\nТранскрипция речи:\n{transcript}"
            try:
                events = json.loads(row["audio_events"] or "[]")
            except (TypeError, json.JSONDecodeError):
                events = []
            confident_events = [event for event in events if float(event.get("score", 0)) >= 0.30]
            if confident_events:
                event_text = ", ".join(
                    f"{event.get('label', 'звук')}"
                    + (f" {float(event['start_sec']):.1f}–{float(event['end_sec']):.1f} сек" if event.get("start_sec") is not None and event.get("end_sec") is not None else "")
                    + f" ({float(event.get('score', 0)):.0%})"
                    for event in confident_events[:5]
                )
                block += f"\n\nУверенно обнаруженные звуки: {event_text}"
            analysis_snippets.append(block)
        snippets = "\n\n---\n\n".join(analysis_snippets)
        if knowledge_matches:
            knowledge_text = "\n\n".join(f"[Пользовательское знание] {row['text']}" for row in knowledge_matches)
            snippets = f"{snippets}\n\n{knowledge_text}" if snippets else knowledge_text
        generated_answer = run_qwen_question(payload.question, snippets, settings=model_config())
        if generated_answer:
            answer = f"Ответ по найденным материалам:\n\n{generated_answer}"
        else:
            answer = f"Результаты по найденным материалам:\n\n{snippets}"
        source_ids = [row["asset_id"] for row in matches] + [row["id"] for row in knowledge_matches]
    else:
        if (scoped_assets or scoped_streamers) and not matches and not knowledge_matches:
            raise HTTPException(422, "EMPTY_SCOPE: в выбранной области нет доступных завершённых материалов.")
        answer = "В базе пока нет подходящих материалов."
        source_ids = []
        warnings = ["Подходящие подтверждающие источники не найдены."]
    timestamp = now()
    with db() as connection:
        if payload.conversation_id and not connection.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone():
            raise HTTPException(404, "Диалог не найден.")
        connection.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at",
            (conversation_id, payload.question[:100], timestamp, timestamp),
        )
        connection.execute(
            "INSERT INTO questions (id, conversation_id, question, answer, image_asset_ids, source_ids, sources, coverage, insufficient_evidence, warnings, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET answer = excluded.answer, image_asset_ids = excluded.image_asset_ids, source_ids = excluded.source_ids, sources = excluded.sources, coverage = excluded.coverage, insufficient_evidence = excluded.insufficient_evidence, warnings = excluded.warnings, status = excluded.status, updated_at = excluded.updated_at",
            (question_id, conversation_id, payload.question, answer, json.dumps(payload.image_asset_ids), json.dumps(source_ids), json.dumps(structured_sources, ensure_ascii=False), coverage, int(insufficient_evidence), json.dumps(warnings, ensure_ascii=False), "completed", timestamp, timestamp),
        )
    response = {"question_id": question_id, "conversation_id": conversation_id, "status": "completed", "answer": answer, "source_ids": source_ids, "sources": structured_sources, "coverage": coverage, "insufficient_evidence": insufficient_evidence, "warnings": warnings}
    store_idempotent_response(idempotency_key, "/api/v1/questions", request_hash, response)
    return response


@app.post("/api/v1/questions", status_code=202, tags=["Вопросы"], summary="Поставить вопрос в очередь", responses={429: {"description": "Очередь заданий заполнена"}})
def ask_question(payload: QuestionCreate, idempotency_key: str = Header(..., alias="Idempotency-Key")) -> dict[str, Any]:
    idempotency_key = require_idempotency_key(idempotency_key)
    request_hash = idempotency_hash(payload.model_dump())
    cached = cached_idempotent_response(idempotency_key, "/api/v1/questions", request_hash)
    if cached is not None:
        return cached
    ensure_queue_capacity()
    question_id = str(uuid.uuid4())
    conversation_id = payload.conversation_id or str(uuid.uuid4())
    timestamp = now()
    with db() as connection:
        if payload.conversation_id and not connection.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone():
            raise HTTPException(404, "Диалог не найден.")
        connection.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at",
            (conversation_id, payload.question[:100], timestamp, timestamp),
        )
        connection.execute(
            "INSERT INTO questions (id, conversation_id, question, answer, image_asset_ids, status, created_at, updated_at) VALUES (?, ?, ?, NULL, ?, 'queued', ?, ?)",
            (question_id, conversation_id, payload.question, json.dumps(payload.image_asset_ids), timestamp, timestamp),
        )
        job_id = str(uuid.uuid4())
        connection.execute(
            "INSERT INTO jobs (id, type, question_id, status, stage, progress, payload_json, attempt, created_at, updated_at) VALUES (?, 'question', ?, 'queued', 'queued', ?, ?, 1, ?, ?)",
            (job_id, question_id, json.dumps({"processed_units": 0, "total_units": 1}), json.dumps(payload.model_dump(), ensure_ascii=False), timestamp, timestamp),
        )
    response = {"question_id": question_id, "conversation_id": conversation_id, "job_id": job_id, "status": "queued", "answer": None}
    store_idempotent_response(idempotency_key, "/api/v1/questions", request_hash, response)
    return response


@app.get("/api/v1/questions/{question_id}", tags=["Вопросы"], summary="Получить ответ на вопрос")
def get_question(question_id: str) -> dict[str, Any]:
    with db() as connection:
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
    result = row_dict(row)
    result["source_ids"] = json.loads(result["source_ids"] or "[]")
    result["image_asset_ids"] = json.loads(result.get("image_asset_ids") or "[]")
    result["sources"] = json.loads(result.get("sources") or "[]")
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


@app.get("/api/v1/conversations", tags=["Вопросы"], summary="Получить историю диалогов")
def list_conversations(limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
    cursor_values = decode_list_cursor(cursor)
    cursor_sql = ""
    cursor_params: tuple[Any, ...] = ()
    if cursor_values:
        cursor_sql = " WHERE conversations.updated_at < ? OR (conversations.updated_at = ? AND conversations.id < ?)"
        cursor_params = (cursor_values[0], cursor_values[0], cursor_values[1])
    with db() as connection:
        rows = connection.execute(
            "SELECT conversations.*, COUNT(questions.id) AS question_count FROM conversations LEFT JOIN questions ON questions.conversation_id = conversations.id" + cursor_sql + " GROUP BY conversations.id ORDER BY conversations.updated_at DESC, conversations.id DESC LIMIT ?",
            (*cursor_params, limit + 1),
        ).fetchall()
    has_next = len(rows) > limit
    rows = rows[:limit]
    items = [row_dict(row) for row in rows]
    next_cursor = encode_list_cursor(items[-1]["updated_at"], items[-1]["id"]) if has_next and items else None
    return {"items": items, "next_cursor": next_cursor}


@app.get("/api/v1/conversations/{conversation_id}", tags=["Вопросы"], summary="Получить сообщения диалога")
def get_conversation(conversation_id: str, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
    cursor_values = decode_list_cursor(cursor)
    with db() as connection:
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
    result = row_dict(conversation)
    result["questions"] = []
    has_next = len(questions) > limit
    questions = questions[:limit]
    for row in questions:
        item = row_dict(row)
        item["source_ids"] = json.loads(item["source_ids"] or "[]")
        item["image_asset_ids"] = json.loads(item.get("image_asset_ids") or "[]")
        item["sources"] = json.loads(item.get("sources") or "[]")
        item["insufficient_evidence"] = bool(item.get("insufficient_evidence"))
        item["warnings"] = json.loads(item.get("warnings") or "[]")
        result["questions"].append(item)
    result["next_cursor"] = encode_list_cursor(result["questions"][-1]["created_at"], result["questions"][-1]["id"]) if has_next and result["questions"] else None
    return result


def _save_result_revision(connection: sqlite3.Connection, target_type: str, target_id: str,
                          revision: int, value: sqlite3.Row, source: str,
                          feedback_id: Optional[str], created_at: str) -> None:
    """Store an immutable snapshot for segment, event, or answer revisions."""
    connection.execute(
        """INSERT OR IGNORE INTO result_revisions
           (id, target_type, target_id, revision, value_json, source, feedback_id, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (str(uuid.uuid4()), target_type, target_id, revision,
         json.dumps(dict(value), ensure_ascii=False), source, feedback_id, created_at),
    )


@app.get("/api/v1/results/{target_type}/{target_id}/revisions", tags=["Обратная связь"], summary="Получить историю исправлений результата")
def list_result_revisions(target_type: str, target_id: str) -> dict[str, Any]:
    if target_type not in {"segment", "event", "answer"}:
        raise HTTPException(422, "История доступна для сегментов, событий и ответов.")
    with db() as connection:
        rows = connection.execute(
            "SELECT * FROM result_revisions WHERE target_type = ? AND target_id = ? ORDER BY revision DESC",
            (target_type, target_id),
        ).fetchall()
    items = []
    for row in rows:
        item = row_dict(row)
        try:
            item["value"] = json.loads(item.pop("value_json"))
        except (TypeError, json.JSONDecodeError):
            item["value"] = {}
        items.append(item)
    return {"items": items, "next_cursor": None}


@app.post("/api/v1/results/{target_type}/{target_id}/revisions/{revision}/restore", tags=["Обратная связь"], summary="Восстановить ревизию результата")
def restore_result_revision(target_type: str, target_id: str, revision: int) -> dict[str, Any]:
    if target_type not in {"segment", "event", "answer"}:
        raise HTTPException(422, "Восстановление доступно для сегментов, событий и ответов.")
    if revision < 1:
        raise HTTPException(422, "Номер ревизии должен быть положительным.")
    table = {"segment": "segments", "event": "events", "answer": "questions"}[target_type]
    timestamp = now()
    with db() as connection:
        current = connection.execute(f"SELECT * FROM {table} WHERE id = ?", (target_id,)).fetchone()
        if not current:
            raise HTTPException(404, "Результат не найден.")
        snapshot = connection.execute(
            "SELECT value_json FROM result_revisions WHERE target_type = ? AND target_id = ? AND revision = ?",
            (target_type, target_id, revision),
        ).fetchone()
        if not snapshot:
            raise HTTPException(404, "Ревизия не найдена.")
        try:
            value = json.loads(snapshot["value_json"])
        except (TypeError, json.JSONDecodeError):
            raise HTTPException(500, "Сохранённая ревизия повреждена.")
        next_revision = int(current["revision"] or 1) + 1
        if target_type == "segment":
            connection.execute(
                """UPDATE segments SET start_sec = ?, end_sec = ?, text = ?, language = ?,
                   speaker_id = ?, evidence_kind = ?, review_status = 'corrected', revision = ?, updated_at = ?
                   WHERE id = ?""",
                (value.get("start_sec"), value.get("end_sec"), value.get("text", ""),
                 value.get("language"), value.get("speaker_id"), value.get("evidence_kind", "speech"),
                 next_revision, timestamp, target_id),
            )
        elif target_type == "event":
            connection.execute(
                """UPDATE events SET category = ?, label = ?, start_sec = ?, end_sec = ?, score = ?,
                   evidence_kind = ?, details = ?, review_status = 'corrected', revision = ?, updated_at = ?
                   WHERE id = ?""",
                (value.get("category", ""), value.get("label", ""), value.get("start_sec"),
                 value.get("end_sec"), value.get("score"), value.get("evidence_kind", "visual"),
                 value.get("details", "{}") if isinstance(value.get("details", "{}"), str) else json.dumps(value.get("details", {}), ensure_ascii=False),
                 next_revision, timestamp, target_id),
            )
        else:
            connection.execute(
                """UPDATE questions SET answer = ?, source_ids = ?, sources = ?, coverage = ?,
                   insufficient_evidence = ?, warnings = ?, status = ?, revision = ?, updated_at = ?
                   WHERE id = ?""",
                (value.get("answer"), value.get("source_ids", "[]") if isinstance(value.get("source_ids", "[]"), str) else json.dumps(value.get("source_ids", []), ensure_ascii=False),
                 value.get("sources", "[]") if isinstance(value.get("sources", "[]"), str) else json.dumps(value.get("sources", []), ensure_ascii=False),
                 value.get("coverage", "unknown"), int(bool(value.get("insufficient_evidence"))),
                 value.get("warnings", "[]") if isinstance(value.get("warnings", "[]"), str) else json.dumps(value.get("warnings", []), ensure_ascii=False),
                 value.get("status", "completed"), next_revision, timestamp, target_id),
            )
        updated = connection.execute(f"SELECT * FROM {table} WHERE id = ?", (target_id,)).fetchone()
        _save_result_revision(connection, target_type, target_id, next_revision, updated, "restore", None, timestamp)
    return {"target_type": target_type, "target_id": target_id, "status": "restored", "restored_from_revision": revision, "revision": next_revision}


@app.post("/api/v1/feedback", status_code=202, tags=["Обратная связь"], summary="Подтвердить или исправить результат")
def create_feedback(payload: FeedbackCreate) -> dict[str, Any]:
    feedback_id = str(uuid.uuid4())
    timestamp = now()
    reindex_id: Optional[str] = None
    index_job_id: Optional[str] = None
    if payload.action in {"correct", "reject"} and payload.target_type in {"analysis", "segment", "event"}:
        ensure_queue_capacity()
    with db() as connection:
        target_queries = {
            "analysis": "SELECT * FROM analyses WHERE id = ?",
            "segment": "SELECT * FROM segments WHERE id = ?",
            "event": "SELECT * FROM events WHERE id = ?",
            "answer": "SELECT * FROM questions WHERE id = ?",
        }
        target = connection.execute(target_queries[payload.target_type], (payload.target_id,)).fetchone()
        if not target:
            raise HTTPException(404, "Целевой результат не найден.")
        current_revision = int(target["revision"] or 1)
        if payload.expected_revision is not None and payload.expected_revision != current_revision:
            raise HTTPException(409, "REVISION_CONFLICT: результат уже изменился.")
        if payload.action == "correct" and payload.corrected_value is None:
            raise HTTPException(422, "Для исправления нужно передать corrected_value.")
        next_revision = current_revision + 1 if payload.action == "correct" else current_revision
        if payload.target_type == "analysis" and payload.action == "reject":
            reindex_id = payload.target_id
        elif payload.target_type in {"segment", "event"} and payload.action in {"correct", "reject"}:
            reindex_id = target["analysis_id"]
        if payload.action == "correct":
            value = payload.corrected_value
            if payload.target_type == "analysis":
                summary = value.get("summary", "") if isinstance(value, dict) else str(value)
                current = connection.execute(
                    "SELECT structured_result, transcript, audio_events, warnings FROM analyses WHERE id = ?",
                    (payload.target_id,),
                ).fetchone()
                structured_value = value.get("structured_result") if isinstance(value, dict) else None
                if isinstance(structured_value, dict):
                    structured_json = json.dumps(structured_value, ensure_ascii=False)
                else:
                    try:
                        current_structured = json.loads(current["structured_result"] or "{}")
                    except (TypeError, json.JSONDecodeError):
                        current_structured = {}
                    if not isinstance(current_structured, dict):
                        current_structured = {}
                    current_structured.update({"summary": summary, "parse_status": "user_corrected", "schema_version": 1})
                    structured_json = json.dumps(current_structured, ensure_ascii=False)
                connection.execute("UPDATE analyses SET summary = ?, structured_result = ?, review_status = 'corrected', revision = ?, updated_at = ? WHERE id = ?", (summary, structured_json, next_revision, timestamp, payload.target_id))
                connection.execute(
                    """INSERT INTO analysis_revisions
                       (id, analysis_id, revision, summary, structured_result, transcript, audio_events,
                        warnings, review_status, source, feedback_id, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'corrected', 'feedback', ?, ?)""",
                    (str(uuid.uuid4()), payload.target_id, next_revision, summary, structured_json,
                     current["transcript"], current["audio_events"], current["warnings"],
                     feedback_id, timestamp),
                )
                reindex_id = payload.target_id
            elif payload.target_type == "segment":
                _save_result_revision(connection, payload.target_type, payload.target_id, current_revision, target, "before_correction", feedback_id, timestamp)
                text = value.get("text", "") if isinstance(value, dict) else str(value)
                connection.execute("UPDATE segments SET text = ?, review_status = 'corrected', revision = ?, updated_at = ? WHERE id = ?", (text, next_revision, timestamp, payload.target_id))
                updated = connection.execute("SELECT * FROM segments WHERE id = ?", (payload.target_id,)).fetchone()
                _save_result_revision(connection, payload.target_type, payload.target_id, next_revision, updated, "feedback", feedback_id, timestamp)
            elif payload.target_type == "event":
                _save_result_revision(connection, payload.target_type, payload.target_id, current_revision, target, "before_correction", feedback_id, timestamp)
                label = value.get("label", "") if isinstance(value, dict) else str(value)
                connection.execute("UPDATE events SET label = ?, review_status = 'corrected', revision = ?, updated_at = ? WHERE id = ?", (label, next_revision, timestamp, payload.target_id))
                updated = connection.execute("SELECT * FROM events WHERE id = ?", (payload.target_id,)).fetchone()
                _save_result_revision(connection, payload.target_type, payload.target_id, next_revision, updated, "feedback", feedback_id, timestamp)
            else:
                _save_result_revision(connection, payload.target_type, payload.target_id, current_revision, target, "before_correction", feedback_id, timestamp)
                answer = value.get("answer", "") if isinstance(value, dict) else str(value)
                connection.execute("UPDATE questions SET answer = ?, revision = ?, updated_at = ? WHERE id = ?", (answer, next_revision, timestamp, payload.target_id))
                updated = connection.execute("SELECT * FROM questions WHERE id = ?", (payload.target_id,)).fetchone()
                _save_result_revision(connection, payload.target_type, payload.target_id, next_revision, updated, "feedback", feedback_id, timestamp)
        elif payload.action in {"confirm", "reject"}:
            table = {"analysis": "analyses", "segment": "segments", "event": "events", "answer": "questions"}[payload.target_type]
            review_status = "confirmed" if payload.action == "confirm" else "rejected"
            connection.execute(f"UPDATE {table} SET review_status = ? WHERE id = ?", (review_status, payload.target_id))
        connection.execute(
            "INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?, ?, 'completed')",
            (feedback_id, payload.target_type, payload.target_id, payload.action,
             json.dumps(payload.corrected_value, ensure_ascii=False) if payload.corrected_value is not None else None,
             payload.comment, timestamp),
        )
        if reindex_id:
            index_job_id = str(uuid.uuid4())
            connection.execute(
                """INSERT INTO jobs (id, type, status, stage, progress, payload_json, attempt, created_at, updated_at)
                   VALUES (?, 'index_update', 'queued', 'queued', ?, ?, 1, ?, ?)""",
                (index_job_id, json.dumps({"processed_units": 0, "total_units": 1}), json.dumps({"target_type": "analysis", "target_id": reindex_id}), timestamp, timestamp),
            )
    response = {"id": feedback_id, **payload.model_dump(), "revision": next_revision, "status": "queued" if index_job_id else "completed", "created_at": timestamp}
    if index_job_id:
        response["job_id"] = index_job_id
    return response


@app.get("/api/v1/feedback", tags=["Обратная связь"], summary="Получить историю обратной связи")
def list_feedback(target_id: Optional[str] = None, limit: int = 20, cursor: Optional[str] = None) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(422, "Параметр limit должен быть от 1 до 100.")
    query = "SELECT * FROM feedback"
    clauses: list[str] = []
    params: list[Any] = []
    if target_id:
        clauses.append("target_id = ?")
        params.append(target_id)
    cursor_values = decode_list_cursor(cursor)
    if cursor_values:
        clauses.append("(created_at < ? OR (created_at = ? AND id < ?))")
        params.extend([cursor_values[0], cursor_values[0], cursor_values[1]])
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC, id DESC LIMIT ?"
    params.append(limit + 1)
    with db() as connection:
        rows = connection.execute(query, params).fetchall()
    has_next = len(rows) > limit
    rows = rows[:limit]
    result = []
    for row in rows:
        item = row_dict(row)
        if item["corrected_value"]:
            item["corrected_value"] = json.loads(item["corrected_value"])
        result.append(item)
    next_cursor = encode_list_cursor(result[-1]["created_at"], result[-1]["id"]) if has_next and result else None
    return {"items": result, "next_cursor": next_cursor}


@app.get("/api/v1/datasets/export", tags=["Обратная связь"], summary="Экспортировать подтверждённые примеры JSONL")
def export_dataset() -> Response:
    with db() as connection:
        rows = connection.execute(
            "SELECT * FROM feedback WHERE action IN ('confirm', 'correct') ORDER BY created_at, id"
        ).fetchall()

        def parse_json(value: Any, fallback: Any = None) -> Any:
            if value in (None, ""):
                return fallback
            try:
                return json.loads(value) if isinstance(value, str) else value
            except (TypeError, json.JSONDecodeError):
                return value

        def provenance(analysis_id: Optional[str]) -> dict[str, Any]:
            if not analysis_id:
                return {}
            source = connection.execute(
                """SELECT analyses.id AS analysis_id, analyses.asset_id, assets.filename, assets.title
                   FROM analyses JOIN assets ON assets.id = analyses.asset_id WHERE analyses.id = ?""",
                (analysis_id,),
            ).fetchone()
            return row_dict(source) if source else {"analysis_id": analysis_id}

        lines: list[str] = []
        for row in rows:
            feedback = row_dict(row)
            target_type, target_id = feedback["target_type"], feedback["target_id"]
            corrected = parse_json(feedback.get("corrected_value"))
            target: Optional[sqlite3.Row] = None
            analysis_id: Optional[str] = None
            task_type, input_data, original = target_type, {}, None

            if target_type == "analysis":
                target = connection.execute("SELECT * FROM analyses WHERE id = ?", (target_id,)).fetchone()
                if target:
                    analysis_id, task_type = target["id"], "video_analysis"
                    input_data, original = {"asset_id": target["asset_id"]}, target["summary"]
            elif target_type == "segment":
                target = connection.execute("SELECT * FROM segments WHERE id = ?", (target_id,)).fetchone()
                if target:
                    analysis_id, task_type = target["analysis_id"], "transcript_segment"
                    input_data = {"start_sec": target["start_sec"], "end_sec": target["end_sec"], "language": target["language"], "speaker_id": target["speaker_id"]}
                    original = target["text"]
            elif target_type == "event":
                target = connection.execute("SELECT * FROM events WHERE id = ?", (target_id,)).fetchone()
                if target:
                    analysis_id, task_type = target["analysis_id"], "detected_event"
                    input_data = {"category": target["category"], "start_sec": target["start_sec"], "end_sec": target["end_sec"], "score": target["score"], "details": parse_json(target["details"], {})}
                    original = target["label"]
            elif target_type == "answer":
                target = connection.execute("SELECT * FROM questions WHERE id = ?", (target_id,)).fetchone()
                if target:
                    task_type = "question_answer"
                    input_data = {"question": target["question"], "source_ids": parse_json(target["source_ids"], [])}
                    original = target["answer"] or ""

            if target is None:
                task_type, original = f"{target_type}_missing", None
            source = provenance(analysis_id)
            input_data.update({k: source[k] for k in ("asset_id", "filename", "title") if k in source})
            lines.append(json.dumps({
                "example_id": feedback["id"], "task_type": task_type,
                "target_type": target_type, "target_id": target_id,
                "input": input_data, "answer": corrected if corrected is not None else original,
                "source": {**source, "feedback_action": feedback["action"], "comment": feedback["comment"], "created_at": feedback["created_at"]},
            }, ensure_ascii=False))
    return Response("\n".join(lines) + ("\n" if lines else ""), media_type="application/jsonl")
