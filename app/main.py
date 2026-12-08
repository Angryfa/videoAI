from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from app.config import app_config, deployed_model_revision, model_config, model_config_revision, selected_design
from app.database import connect, create_schema, upgrade_schema
from app.openapi import OPENAPI_TAGS, PUBLIC_PATHS, PUBLIC_PATH_PREFIXES, install_openapi
from app.schemas import (
    QuestionCreate,
)
from app.security.auth import (
    current_user as authenticate_user,
    password_hash,
    password_matches,
    require_admin as authorize_admin,
)
from app.workers.runtime import recover_interrupted_jobs, run_worker_loop
from app.workers.analysis import AnalysisDependencies, process_asset as run_asset_analysis
from app.workers.questions import QuestionWorkerDependencies, process_index_update as run_index_update, process_question as run_question_worker
from app.services.media import (
    MediaValidationError,
    extract_analysis_frames as _extract_analysis_frames,
    inspect_media as _inspect_media,
    normalize_audio_events,
    parse_visual_events,
    safe_name,
)
from app.services.jobs import (
    JobCancelled,
    JobProgressDependencies,
    cancellation_requested as _cancellation_requested,
    check_cancellation as _check_cancellation,
    set_job_progress as _set_job_progress_service,
    terminal_progress as _terminal_progress_service,
)
from app.services.idempotency import (
    claim_or_cached_response as _claim_or_cached_idempotent_response,
    payload_hash as _idempotency_hash,
    require_key as _require_idempotency_key,
    release_claim as _release_idempotent_claim,
    store_response as _store_idempotent_response,
)
from app.services.lifecycle import LifecycleDependencies, startup as run_startup
from app.services.pagination import decode_cursor as _decode_cursor, encode_cursor as _encode_cursor
from app.services.question_answer import QuestionAnswerDependencies, complete_question as run_complete_question
from app.services.revisions import save_result_revision
from app.services.search import (
    SearchDependencies,
    collect_question_sources as _collect_question_sources,
    cosine_similarity as _cosine_similarity,
    reindex_analysis as _reindex_analysis,
    search_context as _search_context,
    search_knowledge as _search_knowledge,
    store_analysis_embedding as _store_analysis_embedding,
    store_knowledge_embedding as _store_knowledge_embedding,
)
from app.logging_config import configure_logging, log_event
from app.routers.access import AccessRouterDependencies, build_access_router
from app.routers.analysis import AnalysisRouterDependencies, build_analysis_router
from app.routers.assets import AssetsRouterDependencies, build_assets_router
from app.routers.feedback import FeedbackRouterDependencies, build_feedback_router
from app.routers.knowledge import KnowledgeRouterDependencies, build_knowledge_router
from app.routers.profiles import ProfileRouterDependencies, build_profile_router
from app.routers.questions import QuestionRouterDependencies, build_question_router
from app.routers.streamers import StreamerRouterDependencies, build_streamer_router
from app.models import (
    run_qwen_embedding,
    run_qwen_embeddings,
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
LOGGER = logging.getLogger("ai_video")
LOG_FILE = configure_logging(app_config(), root=ROOT)


def ensure_queue_capacity() -> None:
    """Reject new work explicitly instead of allowing an unbounded queue."""
    limit = max(1, int(app_config().get("max_active_jobs", 8)))
    with db() as connection:
        active = connection.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')").fetchone()[0]
    if active >= limit:
        raise HTTPException(429, f"Очередь заданий заполнена (лимит: {limit}). Повторите позже.", headers={"Retry-After": "30"})


env_auth_required = os.environ.get("AUTH_REQUIRED")
AUTH_REQUIRED = (env_auth_required.lower() in {"1", "true", "yes"}) if env_auth_required is not None else bool(app_config()["auth_required"])
MAX_VIDEO_BYTES = max(1, int(app_config().get("max_video_bytes", 500 * 1024 * 1024)))
MAX_IMAGE_BYTES = max(1, int(app_config().get("max_image_bytes", 20 * 1024 * 1024)))
MIN_FREE_UPLOAD_BYTES = max(0, int(app_config().get("min_free_upload_bytes", 10 * 1024 * 1024)))
MAX_REQUESTS_PER_MINUTE = max(0, int(app_config().get("max_requests_per_minute", 120)))
VIDEO_TYPES = {"video/mp4"}
IMAGE_TYPES = {"image/jpeg", "image/png"}
WORKER_STARTED = False
WORKER_STOP_EVENT = threading.Event()
_rate_lock = threading.Lock()
_rate_windows: dict[str, list[float]] = {}

app = FastAPI(
    title="Сервис анализа видео и база знаний",
    version="0.1.0",
    description=(
        "Локальный API для загрузки видеоматериалов, постановки заданий анализа "
        "и вопросов по накопленным результатам. Поддерживаются визуальный анализ "
        "Qwen через MLX-VLM, транскрипция Whisper, семантический поиск Qwen "
        "Embedding и распознавание звуковых событий YAMNet."
    ),
    openapi_tags=OPENAPI_TAGS,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
install_openapi(app)


def _stable_error_code(detail: Any, status_code: int) -> str:
    """Expose stable domain codes while retaining the legacy detail string."""
    if isinstance(detail, dict) and detail.get("code"):
        return str(detail["code"])
    message = str(detail)
    for prefix in (
        "REVISION_CONFLICT", "EMPTY_SCOPE", "IDEMPOTENCY_CONFLICT",
        "IDEMPOTENCY_IN_PROGRESS", "UNSUPPORTED_MEDIA", "RATE_LIMITED",
        "FILE_TOO_LARGE", "DISK_SPACE_LOW", "INVALID_RANGE",
    ):
        if message.startswith(prefix):
            return prefix
    # These responses are raised by the file/range handlers with a concise
    # human message.  Normalize them here so clients do not need to parse the
    # text to distinguish media, size and range failures.
    if status_code == 413:
        return "FILE_TOO_LARGE"
    if status_code == 415:
        return "UNSUPPORTED_MEDIA"
    if status_code == 416:
        return "INVALID_RANGE"
    if status_code == 507:
        return "DISK_SPACE_LOW"
    if status_code == 429:
        return "RATE_LIMITED"
    if status_code == 500:
        return "INTERNAL_ERROR"
    return f"HTTP_{status_code}"


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Return one predictable error shape while keeping the legacy detail field."""
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
    message = detail.get("message", str(exc.detail))
    # Keep the response deliberately small, but retain the structured details
    # in the operational log.  This makes 401/422/409 reports diagnosable by
    # request id without ever logging authorization headers or request bodies.
    log_event(
        LOGGER,
        "http_error",
        "Маршрут вернул ожидаемую HTTP-ошибку.",
        level=logging.WARNING if exc.status_code >= 400 else logging.INFO,
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=exc.status_code,
        error_code=_stable_error_code(exc.detail, exc.status_code),
        details=detail,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": _stable_error_code(exc.detail, exc.status_code), "message": message, "details": detail, "request_id": request_id}, "detail": message},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    # Pydantic may put a ValueError (for example from UUID validators) into
    # ``ctx.error``.  Normalize the details before handing them to Starlette's
    # JSON encoder; otherwise a normal 422 validation failure becomes a 500.
    details = json.loads(json.dumps(exc.errors(), ensure_ascii=False, default=str))
    log_event(
        LOGGER,
        "request_validation_failed",
        "Параметры HTTP-запроса не прошли проверку.",
        level=logging.WARNING,
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=422,
        details=details,
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": {"code": "VALIDATION_ERROR", "message": "Проверьте параметры запроса.", "details": details, "request_id": request_id},
            "detail": details,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Keep unexpected API failures in the same safe error envelope.

    The response deliberately omits the exception text and local paths.  The
    request id in the body and server log is the support handle for diagnosis.
    """
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    log_event(
        LOGGER,
        "api_unhandled_exception",
        "Необработанная ошибка HTTP-запроса.",
        level=logging.ERROR,
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        exc_type=type(exc).__name__,
        exception=str(exc),
    )
    message = "Внутренняя ошибка сервиса."
    return JSONResponse(
        status_code=500,
        content={
            "error": {"code": "INTERNAL_ERROR", "message": message, "details": {}, "request_id": request_id},
            "detail": message,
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
        log_event(
            LOGGER,
            "request_failed",
            "Обработка HTTP-запроса завершилась исключением.",
            level=logging.ERROR,
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )
        raise
    response.headers["X-Request-ID"] = request_id
    log_event(
        LOGGER,
        "request_completed",
        "HTTP-запрос обработан.",
        level=logging.WARNING if response.status_code >= 400 else logging.INFO,
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=round((time.monotonic() - started) * 1000, 1),
    )
    return response


@app.middleware("http")
async def optional_auth(request, call_next):
    is_public_path = request.url.path in PUBLIC_PATHS or any(
        request.url.path.startswith(prefix) for prefix in PUBLIC_PATH_PREFIXES
    )
    if AUTH_REQUIRED and request.url.path.startswith("/api/v1/") and not is_public_path:
        try:
            current_user(request.headers.get("authorization"))
        except HTTPException as exc:
            request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
            detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
            message = detail.get("message", str(exc.detail))
            log_event(
                LOGGER,
                "authorization_rejected",
                "Запрос отклонён до выполнения маршрута: требуется действующая авторизация.",
                level=logging.WARNING,
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status_code=exc.status_code,
            )
            response = JSONResponse(
                status_code=exc.status_code,
                content={
                    "error": {
                        "code": _stable_error_code(exc.detail, exc.status_code),
                        "message": message,
                        "details": detail,
                        "request_id": request_id,
                    },
                    "detail": message,
                },
                headers=exc.headers,
            )
            response.headers["X-Request-ID"] = request_id
            return response
    return await call_next(request)


@app.middleware("http")
async def request_rate_limit(request: Request, call_next):
    """Apply a small configurable per-client API rate limit.

    Queue capacity still protects expensive inference, while this window
    prevents accidental request loops from overwhelming the API itself.
    """
    if MAX_REQUESTS_PER_MINUTE and request.url.path.startswith("/api/v1/"):
        client = request.client.host if request.client else "unknown"
        key = f"{client}:{request.method}"
        now_value = time.monotonic()
        with _rate_lock:
            window = [stamp for stamp in _rate_windows.get(key, []) if now_value - stamp < 60]
            if len(window) >= MAX_REQUESTS_PER_MINUTE:
                _rate_windows[key] = window
                request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
                response = JSONResponse(
                    status_code=429,
                    content={
                        "error": {
                            "code": "RATE_LIMITED",
                            "message": "Превышен лимит запросов. Повторите позже.",
                            "details": {"limit_per_minute": MAX_REQUESTS_PER_MINUTE},
                            "request_id": request_id,
                        },
                        "detail": "Превышен лимит запросов. Повторите позже.",
                    },
                    headers={"Retry-After": "60"},
                )
                response.headers["X-Request-ID"] = request_id
                return response
            window.append(now_value)
            _rate_windows[key] = window
    return await call_next(request)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode_list_cursor(created_at: str, item_id: str) -> str:
    return _encode_cursor(created_at, item_id)


def decode_list_cursor(cursor: Optional[str]) -> Optional[tuple[str, str]]:
    return _decode_cursor(cursor)


def db() -> sqlite3.Connection:
    return connect(DB_PATH, DATA_DIR)


def init_db() -> None:
    with db() as connection:
        create_schema(connection)


def _question_worker_dependencies() -> QuestionWorkerDependencies:
    return QuestionWorkerDependencies(
        db_factory=db,
        now_factory=now,
        check_cancellation=check_cancellation,
        complete_question=complete_question,
        terminal_progress=_terminal_progress,
        cancelled_error=JobCancelled,
        model_config=model_config,
        reindex_analysis=reindex_analysis,
        store_knowledge_embedding=store_knowledge_embedding,
    )


def process_question(job_id: str, question_id: str, payload_json: str) -> None:
    run_question_worker(job_id, question_id, payload_json, _question_worker_dependencies())


def process_index_update(job_id: str, payload_json: str) -> None:
    run_index_update(job_id, payload_json, _question_worker_dependencies())



def worker_entry() -> None:
    """Mark the worker as ready and delegate scheduling to the runtime module."""
    global WORKER_STARTED

    def mark_started() -> None:
        global WORKER_STARTED
        WORKER_STARTED = True
        log_event(LOGGER, "worker_started", "Фоновый обработчик готов к работе.", process_id=os.getpid())

    def recover_after_lease() -> None:
        # run_worker_loop invokes this only after it owns the process-wide
        # lease, preventing two API processes from re-queueing the same work
        # during overlapping startups.
        with db() as connection:
            interrupted = recover_interrupted_jobs(
                connection,
                now_factory=now,
                id_factory=uuid.uuid4,
                recover_all_running=True,
            )
        if interrupted:
            log_event(
                LOGGER,
                "jobs_recovered_after_restart",
                "Незавершённые задания возвращены в очередь после перезапуска.",
                job_ids=interrupted,
                recovered_count=len(interrupted),
            )
        else:
            log_event(LOGGER, "jobs_recovery_complete", "Незавершённых заданий для восстановления нет.", recovered_count=0)

    started = run_worker_loop(
        db_factory=db,
        process_question=process_question,
        process_index_update=process_index_update,
        process_asset=process_asset,
        now_factory=now,
        started_callback=mark_started,
        startup_recovery=recover_after_lease,
        shutdown_event=WORKER_STOP_EVENT,
    )
    if not started:
        WORKER_STARTED = False
        log_event(LOGGER, "worker_stopped", "Фоновый обработчик остановился.", level=logging.WARNING, process_id=os.getpid())


@app.on_event("startup")
def startup() -> None:
    log_event(LOGGER, "application_startup_begin", "Запуск приложения.", process_id=os.getpid(), log_file=str(LOG_FILE))
    WORKER_STOP_EVENT.clear()
    try:
        run_startup(
            LifecycleDependencies(
                upload_dir=UPLOAD_DIR,
                db_factory=db,
                init_db=init_db,
                app_config=app_config,
                now_factory=now,
                password_hash=password_hash,
                upgrade_schema=upgrade_schema,
                save_result_revision=save_result_revision,
                recover_interrupted_jobs=recover_interrupted_jobs,
                worker_entry=worker_entry,
            )
        )
    except Exception as exc:
        log_event(LOGGER, "application_startup_failed", "Запуск приложения завершился ошибкой.", level=logging.ERROR, process_id=os.getpid(), exception=str(exc))
        raise
    log_event(LOGGER, "application_startup_complete", "Приложение запущено.", process_id=os.getpid(), log_file=str(LOG_FILE))


@app.on_event("shutdown")
def shutdown() -> None:
    """Record process shutdown; the daemon worker exits with the process."""
    global WORKER_STARTED
    WORKER_STARTED = False
    WORKER_STOP_EVENT.set()
    log_event(LOGGER, "application_shutdown", "Приложение остановлено.", process_id=os.getpid())


def row_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def idempotency_hash(payload: Any) -> str:
    return _idempotency_hash(payload)


def require_idempotency_key(key: str) -> str:
    return _require_idempotency_key(key)


def cached_idempotent_response(key: Optional[str], endpoint: str, request_hash: str) -> Optional[dict[str, Any]]:
    return _claim_or_cached_idempotent_response(
        key,
        endpoint,
        request_hash,
        db_factory=db,
        now_factory=now,
    )


def release_idempotent_response(key: Optional[str], endpoint: str, request_hash: str) -> None:
    _release_idempotent_claim(key, endpoint, request_hash, db_factory=db)


def store_idempotent_response(key: Optional[str], endpoint: str, request_hash: str, response: dict[str, Any]) -> None:
    _store_idempotent_response(
        key,
        endpoint,
        request_hash,
        response,
        db_factory=db,
        now_factory=now,
    )


def inspect_media(path: Path, media_type: str) -> dict[str, Any]:
    try:
        return _inspect_media(path, media_type, app_config())
    except MediaValidationError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


def extract_analysis_frames(
    video_path: str,
    analysis_id: str,
    settings: Optional[dict[str, Any]] = None,
    *,
    cancel_check: Optional[Callable[[], None]] = None,
) -> int:
    """Persist frames using the media service with app-owned dependencies."""
    return _extract_analysis_frames(
        video_path,
        analysis_id,
        settings or model_config(),
        uploads_dir=UPLOAD_DIR,
        db_factory=db,
        now_factory=now,
        cancel_check=cancel_check,
    )


def cancellation_requested(job_id: str) -> bool:
    return _cancellation_requested(job_id, db_factory=db)


def check_cancellation(job_id: str) -> None:
    _check_cancellation(job_id, db_factory=db, cancelled_error=JobCancelled)


def _set_job_progress(job_id: str, *, stage: str, processed_units: Optional[int] = None,
                      total_units: Optional[int] = None) -> None:
    _set_job_progress_service(
        job_id,
        stage=stage,
        processed_units=processed_units,
        total_units=total_units,
        deps=JobProgressDependencies(db_factory=db, now_factory=now),
    )


def _terminal_progress(job_id: str, *, processed_units: int, total_units: int,
                       terminal_stage: str) -> tuple[str, str]:
    return _terminal_progress_service(
        job_id,
        processed_units=processed_units,
        total_units=total_units,
        terminal_stage=terminal_stage,
        deps=JobProgressDependencies(db_factory=db, now_factory=now),
    )


def update_job(job_id: str, *, stage: str, processed_units: int, total_units: int = 1) -> None:
    """Persist a small, user-visible progress checkpoint for the worker."""
    _set_job_progress(job_id, stage=stage, processed_units=processed_units, total_units=total_units)
    log_event(
        LOGGER,
        "job_progress",
        "Изменён этап задания.",
        job_id=job_id,
        stage=stage,
        processed_units=processed_units,
        total_units=total_units,
    )


def model_heartbeat(job_id: str, stage: str) -> None:
    """Keep a long-running model job visibly alive without changing progress."""
    _set_job_progress(job_id, stage=stage)
    # Heartbeats are also cancellation checkpoints for model subprocesses.
    # This makes a stop request observable while Qwen/Whisper/YAMNet is still
    # running instead of waiting for the next pipeline stage.
    check_cancellation(job_id)
    log_event(LOGGER, "job_heartbeat", "Задание продолжает выполняться.", level=logging.DEBUG, job_id=job_id, stage=stage)


def process_asset(job_id: str, analysis_id: str, asset_id: str) -> None:
    """Adapt application services to the standalone analysis worker."""
    run_asset_analysis(
        job_id,
        analysis_id,
        asset_id,
        AnalysisDependencies(
            db_factory=db,
            now_factory=now,
            model_config=model_config,
            check_cancellation=check_cancellation,
            update_job=update_job,
            model_heartbeat=model_heartbeat,
            terminal_progress=_terminal_progress,
            extract_frames=extract_analysis_frames,
            run_whisper=run_whisper_transcription,
            run_visual=run_qwen_visual,
            run_synthesis=run_qwen_question,
            parse_visual_result=parse_qwen_visual_result,
            parse_freeform_events=parse_visual_events,
            run_yamnet=run_yamnet_events,
            normalize_audio_events=normalize_audio_events,
            reindex_analysis=reindex_analysis,
            cancelled_error=JobCancelled,
        ),
    )




def _search_dependencies() -> SearchDependencies:
    return SearchDependencies(
        db_factory=db,
        now_factory=now,
        model_config=model_config,
        embed=run_qwen_embedding,
        embed_many=run_qwen_embeddings,
    )


def store_analysis_embedding(
    analysis_id: str,
    text: str,
    settings: Optional[dict[str, Any]] = None,
    *,
    cancel_check: Optional[Callable[[], None]] = None,
) -> bool:
    return _store_analysis_embedding(
        analysis_id,
        text,
        settings,
        _search_dependencies(),
        cancel_check=cancel_check,
    )


def reindex_analysis(
    analysis_id: str,
    *,
    settings: Optional[dict[str, Any]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> bool:
    return _reindex_analysis(analysis_id, _search_dependencies(), settings=settings, cancel_check=cancel_check)


def store_knowledge_embedding(
    knowledge_id: str,
    text: str,
    settings: Optional[dict[str, Any]] = None,
    *,
    cancel_check: Optional[Callable[[], None]] = None,
) -> bool:
    return _store_knowledge_embedding(
        knowledge_id,
        text,
        settings,
        _search_dependencies(),
        cancel_check=cancel_check,
    )


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return _cosine_similarity(left, right)


def search_context(
    question: str,
    *,
    streamer_ids: Optional[list[str]] = None,
    asset_ids: Optional[list[str]] = None,
    recorded_from: Optional[str] = None,
    recorded_to: Optional[str] = None,
    full_scope: bool = False,
    cancel_check: Optional[Callable[[], None]] = None,
) -> list[sqlite3.Row]:
    return _search_context(
        question,
        _search_dependencies(),
        streamer_ids=streamer_ids,
        asset_ids=asset_ids,
        recorded_from=recorded_from,
        recorded_to=recorded_to,
        full_scope=full_scope,
        cancel_check=cancel_check,
    )


def search_knowledge(
    question: str,
    *,
    streamer_ids: Optional[list[str]] = None,
    scope_restricted: bool = False,
    recorded_from: Optional[str] = None,
    recorded_to: Optional[str] = None,
    full_scope: bool = False,
    cancel_check: Optional[Callable[[], None]] = None,
) -> list[sqlite3.Row]:
    return _search_knowledge(
        question,
        _search_dependencies(),
        streamer_ids=streamer_ids,
        scope_restricted=scope_restricted,
        recorded_from=recorded_from,
        recorded_to=recorded_to,
        full_scope=full_scope,
        cancel_check=cancel_check,
    )


def collect_question_sources(
    matches: list[sqlite3.Row],
    knowledge_matches: list[sqlite3.Row],
    *,
    max_sources: int = 50,
    question: Optional[str] = None,
) -> list[dict[str, Any]]:
    return _collect_question_sources(
        matches,
        knowledge_matches,
        _search_dependencies(),
        max_sources=max_sources,
        question=question,
    )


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
def ready(
    probe: bool = Query(
        False,
        description="Выполнить отдельную bounded-проверку CLI, импортов и короткого реального inference каждого включённого runtime. При true требуется Bearer-токен администратора; по умолчанию модели не запускаются.",
    ),
    authorization: Optional[str] = Header(default=None, description="Bearer-токен администратора нужен только для probe=true."),
) -> JSONResponse:
    if probe:
        require_admin(authorization if isinstance(authorization, str) else None)
    checks: dict[str, str] = {}
    settings = model_config()
    manifest: dict[str, Any] = {}
    try:
        manifest_path = ROOT / "config" / "models.manifest.json"
        if manifest_path.is_file():
            loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_manifest, dict):
                manifest = loaded_manifest
    except (OSError, json.JSONDecodeError):
        manifest = {}
    worker_heartbeat: Optional[str] = None
    try:
        with db() as connection:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()
            if not integrity or str(integrity[0]).lower() != "ok":
                raise sqlite3.DatabaseError("SQLite integrity_check failed")
            connection.execute("SELECT 1").fetchone()
            lease = connection.execute(
                "SELECT heartbeat_at FROM worker_leases WHERE name = 'analysis-worker'"
            ).fetchone()
            worker_heartbeat = lease["heartbeat_at"] if lease else None
        checks["database"] = "ok"
        checks["database_integrity"] = "ok"
    except sqlite3.Error:
        checks["database"] = "error"
        checks["database_integrity"] = "error"
    storage_free_ok = False
    try:
        storage_free_ok = UPLOAD_DIR.is_dir() and os.access(UPLOAD_DIR, os.W_OK) and shutil.disk_usage(DATA_DIR).free >= MIN_FREE_UPLOAD_BYTES
    except OSError:
        storage_free_ok = False
    checks["storage"] = "ok" if storage_free_ok else "error"
    checks["storage_free_space"] = "ok" if storage_free_ok else "low_or_unavailable"
    try:
        log_ready = LOG_FILE.parent.is_dir() and os.access(LOG_FILE.parent, os.W_OK)
    except OSError:
        log_ready = False
    checks["logging"] = "ok" if log_ready else "error"
    checks["ffmpeg"] = "ok" if shutil.which("ffmpeg") else "not_configured"
    checks["ffprobe"] = "ok" if shutil.which("ffprobe") else "not_configured"
    configured_mlx_bin = os.environ.get("MLX_VLM_BIN") or settings.get("visual_runtime_bin") or (ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate")
    mlx_bin_path = Path(configured_mlx_bin)
    if not mlx_bin_path.is_absolute():
        mlx_bin_path = ROOT / mlx_bin_path
    checks["model_runtime"] = "ok" if mlx_bin_path.is_file() and os.access(mlx_bin_path, os.X_OK) else "not_configured"

    def run_runtime_probe(name: str, command: list[str]) -> None:
        if not probe:
            checks[name] = "not_run"
            return
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            checks[name] = "ok" if result.returncode == 0 else "error"
            if result.returncode != 0:
                log_event(
                    LOGGER,
                    "runtime_probe_failed",
                    "Проверка runtime завершилась ошибкой.",
                    level=logging.WARNING,
                    component=name,
                    returncode=result.returncode,
                    stderr=(result.stderr or "")[-1000:],
                )
        except (OSError, subprocess.SubprocessError):
            checks[name] = "error"
            log_event(
                LOGGER,
                "runtime_probe_unavailable",
                "Не удалось запустить проверку runtime.",
                level=logging.WARNING,
                component=name,
            )

    def run_inference_probe(name: str, action: Callable[[], Any]) -> None:
        """Run one bounded real inference only for an explicit readiness probe.

        The normal readiness endpoint must stay cheap.  ``?probe=true`` is an
        operator opt-in that proves the configured snapshot can actually load
        and execute, rather than only proving that a binary or import exists.
        """
        if not probe:
            checks[name] = "not_run"
            return
        try:
            action()
            checks[name] = "ok"
        except Exception as exc:
            checks[name] = "error"
            log_event(
                LOGGER,
                "runtime_inference_probe_failed",
                "Реальная проверка model runtime завершилась ошибкой.",
                level=logging.WARNING,
                component=name,
                exception=str(exc),
            )

    run_runtime_probe("model_runtime_probe", [str(mlx_bin_path), "--help"])
    visual_probe_settings = dict(settings)
    try:
        visual_probe_settings["question_timeout_seconds"] = min(float(settings.get("question_timeout_seconds", 300)), 60.0)
        visual_probe_settings["question_max_tokens"] = min(int(settings.get("question_max_tokens", 512)), 32)
    except (TypeError, ValueError):
        visual_probe_settings["question_timeout_seconds"] = 60.0
        visual_probe_settings["question_max_tokens"] = 32
    run_inference_probe(
        "model_inference_probe",
        lambda: (
            run_qwen_question(
                "Ответь одним словом: готово.",
                "Локальная проверка готовности модели.",
                settings=visual_probe_settings,
                mode="general",
            )
            or (_ for _ in ()).throw(RuntimeError("Qwen не вернул ответ."))
        ),
    )
    visual_manifest = manifest.get("visual") if isinstance(manifest.get("visual"), dict) else {}
    declared_visual_revision = str(settings.get("model_revision") or "")
    manifest_visual_revision = str(visual_manifest.get("revision") or "")
    declared_visual_id = str(settings.get("model") or "")
    manifest_visual_id = str(visual_manifest.get("id") or "")
    checks["model_snapshot"] = (
        "ok" if declared_visual_id and declared_visual_revision
        and manifest_visual_id == declared_visual_id
        and manifest_visual_revision == declared_visual_revision
        else "mismatch" if manifest_visual_id or manifest_visual_revision
        else "not_configured"
    )
    checks["model_revision"] = (
        "ok" if declared_visual_revision and manifest_visual_revision == declared_visual_revision
        else "mismatch" if manifest_visual_revision and declared_visual_revision
        else "not_configured"
    )
    worker_alive = False
    if worker_heartbeat:
        try:
            heartbeat_at = datetime.fromisoformat(worker_heartbeat.replace("Z", "+00:00"))
            if heartbeat_at.tzinfo is None:
                heartbeat_at = heartbeat_at.replace(tzinfo=timezone.utc)
            worker_alive = (datetime.now(timezone.utc) - heartbeat_at).total_seconds() <= 15
        except (TypeError, ValueError):
            worker_alive = False
    checks["worker"] = (
        "ok" if worker_alive
        else "starting" if not WORKER_STARTED
        else "stale"
    )
    def configured_path(value: Any, default: Path) -> Path:
        candidate = Path(str(value or default))
        return candidate if candidate.is_absolute() else ROOT / candidate

    def probe_audio_runtime() -> Path:
        """Create a one-second local WAV used by the explicit audio probes."""
        with tempfile.NamedTemporaryFile(prefix="runtime-probe-", suffix=".wav", delete=False) as audio_file:
            audio_path = Path(audio_file.name)
        try:
            generated = subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", str(audio_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if generated.returncode != 0:
                raise RuntimeError((generated.stderr or "ffmpeg probe failed")[-500:])
            return audio_path
        except Exception:
            audio_path.unlink(missing_ok=True)
            raise

    if settings.get("enable_transcription"):
        whisper_bin = configured_path(settings.get("whisper_bin"), ROOT / ".venv-mlx" / "bin" / "mlx_audio.stt.generate")
        whisper_model_value = str(settings.get("whisper_model") or "")
        whisper_model_is_local = whisper_model_value.startswith(("/", "./", "../", "data/", ".venv"))
        whisper_model_ready = True
        if whisper_model_is_local:
            whisper_model_ready = configured_path(whisper_model_value, ROOT).is_dir()
        speech_manifest = manifest.get("speech") if isinstance(manifest.get("speech"), dict) else {}
        manifest_speech_path = speech_manifest.get("local_path")
        if manifest_speech_path:
            whisper_model_ready = whisper_model_ready and configured_path(manifest_speech_path, ROOT).is_dir()
        checks["transcription"] = "ok" if whisper_bin.is_file() and os.access(whisper_bin, os.X_OK) and whisper_model_ready else "not_configured"
        configured_speech_revision = str(settings.get("whisper_model_revision") or "")
        configured_speech_id = str(settings.get("whisper_model") or "")
        checks["transcription_revision"] = (
            "ok" if configured_speech_revision
            and str(speech_manifest.get("revision") or "") == configured_speech_revision
            and (not speech_manifest.get("id") or str(speech_manifest.get("id")) == configured_speech_id
                 or Path(configured_speech_id).name == Path(str(speech_manifest.get("local_path") or "")).name)
            else "mismatch" if speech_manifest.get("revision") and configured_speech_revision
            else "not_configured"
        )
        run_runtime_probe("transcription_probe", [str(whisper_bin), "--help"])
        transcription_probe_settings = dict(settings)
        try:
            transcription_probe_settings["whisper_timeout_seconds"] = min(float(settings.get("whisper_timeout_seconds", 900)), 60.0)
            transcription_probe_settings["whisper_max_tokens"] = min(int(settings.get("whisper_max_tokens", 4096)), 128)
        except (TypeError, ValueError):
            transcription_probe_settings["whisper_timeout_seconds"] = 60.0
            transcription_probe_settings["whisper_max_tokens"] = 128

        def run_transcription_inference() -> None:
            audio_path = probe_audio_runtime()
            try:
                run_whisper_transcription(str(audio_path), None, transcription_probe_settings, segments_out=[])
            finally:
                audio_path.unlink(missing_ok=True)

        run_inference_probe("transcription_inference_probe", run_transcription_inference)
    else:
        checks["transcription"] = "disabled"
        checks["transcription_revision"] = "disabled"
        checks["transcription_probe"] = "disabled"
        checks["transcription_inference_probe"] = "disabled"
    if settings.get("enable_embeddings"):
        embedding_python = configured_path(settings.get("embedding_python_bin"), ROOT / ".venv-mlx" / "bin" / "python")
        checks["embeddings"] = "ok" if embedding_python.is_file() and os.access(embedding_python, os.X_OK) else "not_configured"
        run_runtime_probe("embeddings_probe", [str(embedding_python), "-c", "import transformers"])
        embedding_probe_settings = dict(settings)
        try:
            embedding_probe_settings["embedding_timeout_seconds"] = min(float(settings.get("embedding_timeout_seconds", 600)), 90.0)
        except (TypeError, ValueError):
            embedding_probe_settings["embedding_timeout_seconds"] = 90.0
        run_inference_probe(
            "embeddings_inference_probe",
            lambda: (
                run_qwen_embeddings(["runtime readiness probe"], embedding_probe_settings)
                or (_ for _ in ()).throw(RuntimeError("Qwen Embedding не вернул вектор."))
            ),
        )
        embedding_manifest = manifest.get("embedding") if isinstance(manifest.get("embedding"), dict) else {}
        configured_embedding_revision = str(settings.get("embedding_model_revision") or "")
        configured_embedding_id = str(settings.get("embedding_model") or "")
        try:
            configured_embedding_dimension = int(settings.get("embedding_dimension") or 0)
            manifest_embedding_dimension = int(embedding_manifest.get("dimension") or 0)
        except (TypeError, ValueError):
            configured_embedding_dimension = manifest_embedding_dimension = -1
        checks["embedding_snapshot"] = (
            "ok" if configured_embedding_id
            and str(embedding_manifest.get("id") or "") == configured_embedding_id
            and str(embedding_manifest.get("revision") or "") == configured_embedding_revision
            and manifest_embedding_dimension == configured_embedding_dimension
            else "mismatch" if embedding_manifest else "not_configured"
        )
        checks["embedding_revision"] = (
            "ok" if configured_embedding_revision and str(embedding_manifest.get("revision") or "") == configured_embedding_revision
            else "mismatch" if embedding_manifest.get("revision") and configured_embedding_revision
            else "not_configured"
        )
    else:
        checks["embeddings"] = "disabled"
        checks["embedding_revision"] = "disabled"
        checks["embeddings_probe"] = "disabled"
        checks["embeddings_inference_probe"] = "disabled"
    if settings.get("enable_audio_events"):
        yamnet_python = configured_path(settings.get("yamnet_python_bin"), ROOT / ".venv-yamnet" / "bin" / "python")
        yamnet_model = configured_path(settings.get("audio_events_model"), ROOT / "data" / "models" / "yamnet")
        audio_manifest = manifest.get("audio_events") if isinstance(manifest.get("audio_events"), dict) else {}
        checks["audio_events"] = "ok" if (
            yamnet_python.is_file() and os.access(yamnet_python, os.X_OK)
            and (yamnet_model / "saved_model.pb").is_file()
            and (yamnet_model / "assets" / "yamnet_class_map.csv").is_file()
        ) else "not_configured"
        checks["audio_model_snapshot"] = (
            "ok" if audio_manifest
            and str(audio_manifest.get("id") or "") == str(settings.get("audio_events_model") or "")
            and (not audio_manifest.get("local_path") or configured_path(audio_manifest["local_path"], ROOT).is_dir())
            else "mismatch" if audio_manifest else "not_configured"
        )
        run_runtime_probe("audio_events_probe", [str(yamnet_python), "-c", "import tensorflow"])
        audio_probe_settings = dict(settings)
        try:
            audio_probe_settings["yamnet_timeout_seconds"] = min(float(settings.get("yamnet_timeout_seconds", 300)), 90.0)
        except (TypeError, ValueError):
            audio_probe_settings["yamnet_timeout_seconds"] = 90.0

        def run_audio_inference() -> None:
            audio_path = probe_audio_runtime()
            try:
                run_yamnet_events(str(audio_path), audio_probe_settings)
            finally:
                audio_path.unlink(missing_ok=True)

        run_inference_probe("audio_events_inference_probe", run_audio_inference)
    else:
        checks["audio_events"] = "disabled"
        checks["audio_model_snapshot"] = "disabled"
        checks["audio_events_probe"] = "disabled"
        checks["audio_events_inference_probe"] = "disabled"
    # Expose two explicit roll-ups so operators can distinguish a broken
    # service from an optional model that was intentionally disabled.  The
    # individual checks remain available for diagnostics and are also used to
    # calculate the HTTP status below.
    infrastructure_keys = {
        "database", "database_integrity", "storage", "storage_free_space",
        "logging", "ffmpeg", "ffprobe", "worker",
    }
    profile_keys = set(checks) - infrastructure_keys
    acceptable = {"ok", "disabled", "not_run"}
    infrastructure_ready = all(checks.get(key) in acceptable for key in infrastructure_keys)
    profile_ready = all(checks.get(key) in acceptable for key in profile_keys)
    checks["infrastructure"] = "ok" if infrastructure_ready else "not_ready"
    checks["analysis_profile"] = "ok" if profile_ready else "not_ready"
    checks["probe_mode"] = "enabled" if probe else "not_run"
    ready_status = infrastructure_ready and profile_ready
    body = {"status": "ready" if ready_status else "not_ready", "checks": checks}
    return JSONResponse(status_code=200 if ready_status else 503, content=body)


def current_user(authorization: Optional[str]) -> dict[str, Any]:
    return authenticate_user(authorization, db)


def require_admin(authorization: Optional[str]) -> dict[str, Any]:
    return authorize_admin(authorization, db)












def _question_answer_dependencies() -> QuestionAnswerDependencies:
    return QuestionAnswerDependencies(
        db_factory=db,
        now_factory=now,
        row_dict=row_dict,
        idempotency_hash=idempotency_hash,
        cached_idempotent_response=cached_idempotent_response,
        store_idempotent_response=store_idempotent_response,
        search_context=search_context,
        search_knowledge=search_knowledge,
        collect_question_sources=collect_question_sources,
        run_qwen_image_question=run_qwen_image_question,
        run_qwen_question=run_qwen_question,
        model_config=model_config,
        model_config_revision=model_config_revision,
    )


def complete_question(
    payload: QuestionCreate,
    *,
    question_id: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    cancel_check: Optional[Callable[[], None]] = None,
    processing_settings: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    return run_complete_question(
        _question_answer_dependencies(),
        payload,
        question_id=question_id,
        idempotency_key=idempotency_key,
        cancel_check=cancel_check,
        processing_settings=processing_settings,
    )

app.include_router(build_access_router(AccessRouterDependencies(
    db_factory=db,
    now_factory=now,
    row_dict=row_dict,
    encode_cursor=encode_list_cursor,
    decode_cursor=decode_list_cursor,
    password_hash=password_hash,
    password_matches=password_matches,
    current_user=current_user,
    require_admin=require_admin,
    data_dir=DATA_DIR,
    project_root=ROOT,
    log_file=LOG_FILE,
)))
app.include_router(build_streamer_router(StreamerRouterDependencies(
    db_factory=db,
    now_factory=now,
    row_dict=row_dict,
    encode_cursor=encode_list_cursor,
    decode_cursor=decode_list_cursor,
    current_user=current_user,
)))
app.include_router(build_assets_router(AssetsRouterDependencies(
    db_factory=db,
    now_factory=now,
    row_dict=row_dict,
    encode_cursor=encode_list_cursor,
    decode_cursor=decode_list_cursor,
    require_idempotency_key=require_idempotency_key,
    idempotency_hash=idempotency_hash,
    cached_idempotent_response=cached_idempotent_response,
    store_idempotent_response=store_idempotent_response,
    release_idempotent_response=release_idempotent_response,
    inspect_media=inspect_media,
    safe_name=safe_name,
    upload_dir=UPLOAD_DIR,
    max_video_bytes=MAX_VIDEO_BYTES,
    max_image_bytes=MAX_IMAGE_BYTES,
    min_free_bytes=MIN_FREE_UPLOAD_BYTES,
    video_types=VIDEO_TYPES,
    image_types=IMAGE_TYPES,
    current_user=current_user,
)))
app.include_router(build_profile_router(ProfileRouterDependencies(
    db_factory=db,
    now_factory=now,
    row_dict=row_dict,
    encode_cursor=encode_list_cursor,
    decode_cursor=decode_list_cursor,
    current_user=current_user,
)))
app.include_router(build_knowledge_router(KnowledgeRouterDependencies(
    db_factory=db,
    now_factory=now,
    row_dict=row_dict,
    encode_cursor=encode_list_cursor,
    decode_cursor=decode_list_cursor,
    ensure_queue_capacity=ensure_queue_capacity,
    current_user=current_user,
    model_config=model_config,
)))
app.include_router(build_analysis_router(AnalysisRouterDependencies(
    db_factory=db,
    now_factory=now,
    row_dict=row_dict,
    encode_cursor=encode_list_cursor,
    decode_cursor=decode_list_cursor,
    require_idempotency_key=require_idempotency_key,
    idempotency_hash=idempotency_hash,
    cached_idempotent_response=cached_idempotent_response,
    store_idempotent_response=store_idempotent_response,
    release_idempotent_response=release_idempotent_response,
    ensure_queue_capacity=ensure_queue_capacity,
    model_config=model_config,
    model_config_revision=deployed_model_revision,
    model_config_fingerprint=model_config_revision,
    reindex_analysis=reindex_analysis,
    upload_dir=UPLOAD_DIR,
)))
app.include_router(build_question_router(QuestionRouterDependencies(
    db_factory=db,
    now_factory=now,
    row_dict=row_dict,
    encode_cursor=encode_list_cursor,
    decode_cursor=decode_list_cursor,
    require_idempotency_key=require_idempotency_key,
    idempotency_hash=idempotency_hash,
    cached_idempotent_response=cached_idempotent_response,
    store_idempotent_response=store_idempotent_response,
    release_idempotent_response=release_idempotent_response,
    ensure_queue_capacity=ensure_queue_capacity,
    model_config=model_config,
    deployed_model_revision=deployed_model_revision,
    model_config_revision=model_config_revision,
)))
app.include_router(build_feedback_router(FeedbackRouterDependencies(
    db_factory=db,
    now_factory=now,
    row_dict=row_dict,
    encode_cursor=encode_list_cursor,
    decode_cursor=decode_list_cursor,
    ensure_queue_capacity=ensure_queue_capacity,
    save_result_revision=save_result_revision,
    current_user=current_user,
    model_config=model_config,
)))
