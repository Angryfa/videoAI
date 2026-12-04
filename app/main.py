from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, HTTPException, Request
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
    LOGGER.error("request_id=%s unhandled_exception", request_id, exc_info=(type(exc), exc, exc.__traceback__))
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
        LOGGER.exception("request_id=%s method=%s path=%s unhandled_exception", request_id, request.method, request.url.path)
        raise
    response.headers["X-Request-ID"] = request_id
    LOGGER.info("request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
                request_id, request.method, request.url.path, response.status_code,
                (time.monotonic() - started) * 1000)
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
            return JSONResponse(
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
                return JSONResponse(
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

    def recover_after_lease() -> None:
        # run_worker_loop invokes this only after it owns the process-wide
        # lease, preventing two API processes from re-queueing the same work
        # during overlapping startups.
        with db() as connection:
            interrupted = recover_interrupted_jobs(
                connection,
                now_factory=now,
                id_factory=uuid.uuid4,
            )
        if interrupted:
            ids = ", ".join(interrupted)
            print(f"[worker] В очередь возвращены задания после перезапуска: {ids}", flush=True)
        else:
            print("[worker] Незавершённых заданий для восстановления нет.", flush=True)

    started = run_worker_loop(
        db_factory=db,
        process_question=process_question,
        process_index_update=process_index_update,
        process_asset=process_asset,
        now_factory=now,
        started_callback=mark_started,
        startup_recovery=recover_after_lease,
    )
    if not started:
        WORKER_STARTED = False


@app.on_event("startup")
def startup() -> None:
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
    LOGGER.info("job_id=%s stage=%s progress=%s/%s", job_id, stage, processed_units, total_units)


def model_heartbeat(job_id: str, stage: str) -> None:
    """Keep a long-running model job visibly alive without changing progress."""
    _set_job_progress(job_id, stage=stage)
    # Heartbeats are also cancellation checkpoints for model subprocesses.
    # This makes a stop request observable while Qwen/Whisper/YAMNet is still
    # running instead of waiting for the next pipeline stage.
    check_cancellation(job_id)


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
) -> list[dict[str, Any]]:
    return _collect_question_sources(
        matches,
        knowledge_matches,
        _search_dependencies(),
        max_sources=max_sources,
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
def ready() -> JSONResponse:
    checks: dict[str, str] = {}
    settings = model_config()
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
    checks["ffmpeg"] = "ok" if shutil.which("ffmpeg") else "not_configured"
    checks["ffprobe"] = "ok" if shutil.which("ffprobe") else "not_configured"
    configured_mlx_bin = os.environ.get("MLX_VLM_BIN") or settings.get("visual_runtime_bin") or (ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate")
    mlx_bin_path = Path(configured_mlx_bin)
    if not mlx_bin_path.is_absolute():
        mlx_bin_path = ROOT / mlx_bin_path
    checks["model_runtime"] = "ok" if mlx_bin_path.is_file() and os.access(mlx_bin_path, os.X_OK) else "not_configured"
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

    if settings.get("enable_transcription"):
        whisper_bin = configured_path(settings.get("whisper_bin"), ROOT / ".venv-mlx" / "bin" / "mlx_audio.stt.generate")
        whisper_model_value = str(settings.get("whisper_model") or "")
        whisper_model_is_local = whisper_model_value.startswith(("/", "./", "../", "data/", ".venv"))
        whisper_model_ready = True
        if whisper_model_is_local:
            whisper_model_ready = configured_path(whisper_model_value, ROOT).is_dir()
        checks["transcription"] = "ok" if whisper_bin.is_file() and os.access(whisper_bin, os.X_OK) and whisper_model_ready else "not_configured"
    else:
        checks["transcription"] = "disabled"
    if settings.get("enable_embeddings"):
        embedding_python = configured_path(settings.get("embedding_python_bin"), ROOT / ".venv-mlx" / "bin" / "python")
        checks["embeddings"] = "ok" if embedding_python.is_file() and os.access(embedding_python, os.X_OK) else "not_configured"
    else:
        checks["embeddings"] = "disabled"
    if settings.get("enable_audio_events"):
        yamnet_python = configured_path(settings.get("yamnet_python_bin"), ROOT / ".venv-yamnet" / "bin" / "python")
        yamnet_model = configured_path(settings.get("audio_events_model"), ROOT / "data" / "models" / "yamnet")
        checks["audio_events"] = "ok" if (
            yamnet_python.is_file() and os.access(yamnet_python, os.X_OK)
            and (yamnet_model / "saved_model.pb").is_file()
            and (yamnet_model / "assets" / "yamnet_class_map.csv").is_file()
        ) else "not_configured"
    else:
        checks["audio_events"] = "disabled"
    ready_status = all(value in {"ok", "disabled"} for value in checks.values())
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
