from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from app.config import app_config, model_config, model_config_revision, selected_design
from app.database import connect, create_schema, upgrade_schema
from app.openapi import OPENAPI_TAGS, install_openapi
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
MAX_VIDEO_BYTES = 500 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024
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
    openapi_tags=OPENAPI_TAGS,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
install_openapi(app)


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

    started = run_worker_loop(
        db_factory=db,
        process_question=process_question,
        process_index_update=process_index_update,
        process_asset=process_asset,
        now_factory=now,
        started_callback=mark_started,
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
        return _inspect_media(path, media_type)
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
    cancel_check: Optional[Callable[[], None]] = None,
) -> bool:
    return _reindex_analysis(analysis_id, _search_dependencies(), cancel_check=cancel_check)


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
    cancel_check: Optional[Callable[[], None]] = None,
) -> list[sqlite3.Row]:
    return _search_context(
        question,
        _search_dependencies(),
        streamer_ids=streamer_ids,
        asset_ids=asset_ids,
        recorded_from=recorded_from,
        recorded_to=recorded_to,
        cancel_check=cancel_check,
    )


def search_knowledge(
    question: str,
    *,
    streamer_ids: Optional[list[str]] = None,
    scope_restricted: bool = False,
    recorded_from: Optional[str] = None,
    recorded_to: Optional[str] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> list[sqlite3.Row]:
    return _search_knowledge(
        question,
        _search_dependencies(),
        streamer_ids=streamer_ids,
        scope_restricted=scope_restricted,
        recorded_from=recorded_from,
        recorded_to=recorded_to,
        cancel_check=cancel_check,
    )


def collect_question_sources(
    matches: list[sqlite3.Row],
    knowledge_matches: list[sqlite3.Row],
) -> list[dict[str, Any]]:
    return _collect_question_sources(matches, knowledge_matches, _search_dependencies())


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
    )


def complete_question(
    payload: QuestionCreate,
    *,
    question_id: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    return run_complete_question(
        _question_answer_dependencies(),
        payload,
        question_id=question_id,
        idempotency_key=idempotency_key,
        cancel_check=cancel_check,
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
    video_types=VIDEO_TYPES,
    image_types=IMAGE_TYPES,
)))
app.include_router(build_profile_router(ProfileRouterDependencies(
    db_factory=db,
    now_factory=now,
    row_dict=row_dict,
    encode_cursor=encode_list_cursor,
    decode_cursor=decode_list_cursor,
)))
app.include_router(build_knowledge_router(KnowledgeRouterDependencies(
    db_factory=db,
    now_factory=now,
    row_dict=row_dict,
    encode_cursor=encode_list_cursor,
    decode_cursor=decode_list_cursor,
    ensure_queue_capacity=ensure_queue_capacity,
    current_user=current_user,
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
    model_config_revision=model_config_revision,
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
)))
