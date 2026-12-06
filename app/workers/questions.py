"""Background workers for knowledge questions and search re-indexing."""

from __future__ import annotations

import json
import sqlite3
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.schemas import QuestionCreate
from app.logging_config import log_event


LOGGER = logging.getLogger("ai_video.question_worker")


@dataclass(frozen=True)
class QuestionWorkerDependencies:
    """Application callbacks used by the question/index workers."""

    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    check_cancellation: Callable[[str], None]
    complete_question: Callable[..., None]
    terminal_progress: Callable[..., tuple[str, str]]
    cancelled_error: type[BaseException]
    model_config: Callable[[], dict[str, Any]]
    reindex_analysis: Callable[..., bool]
    store_knowledge_embedding: Callable[..., bool]


def _invoke_cancelable(function: Callable[..., Any], *args: Any, cancel_check: Callable[[], None], **kwargs: Any) -> Any:
    """Keep injected callbacks compatible with pre-cancellation adapters."""
    try:
        return function(*args, cancel_check=cancel_check, **kwargs)
    except TypeError as exc:
        message = str(exc)
        if "cancel_check" not in message and "processing_settings" not in message and "settings" not in message:
            raise
        if "cancel_check" in message:
            # Keep the immutable settings snapshot when the adapter supports
            # it but predates cancellation callbacks. Older adapters may also
            # predate the settings snapshot, so remove that keyword only when
            # the compatibility retry reports it explicitly.
            try:
                return function(*args, **kwargs)
            except TypeError as retry_exc:
                if "settings" not in str(retry_exc) and "processing_settings" not in str(retry_exc):
                    raise
                kwargs.pop("processing_settings", None)
                kwargs.pop("settings", None)
                return function(*args, **kwargs)
        kwargs.pop("processing_settings", None)
        kwargs.pop("settings", None)
        return function(*args, cancel_check=cancel_check, **kwargs)


def process_question(
    job_id: str,
    question_id: str,
    payload_json: str,
    dependencies: QuestionWorkerDependencies,
) -> None:
    """Resolve one queued question and persist its completed answer."""
    db = dependencies.db_factory
    now = dependencies.now_factory
    timestamp = now()
    with db() as connection:
        connection.execute(
            "UPDATE jobs SET status = 'running', stage = 'retrieval', started_at = COALESCE(started_at, ?), updated_at = ? WHERE id = ? AND status = 'queued'",
            (timestamp, timestamp, job_id),
        )
        connection.execute("UPDATE questions SET status = 'running', updated_at = ? WHERE id = ?", (timestamp, question_id))
    try:
        dependencies.check_cancellation(job_id)
        payload = QuestionCreate.model_validate(json.loads(payload_json))
        # Keep the conversation created when the question was queued. Without
        # this, a payload with conversation_id=null created a second dialog.
        if not payload.conversation_id:
            with db() as connection:
                question_row = connection.execute("SELECT conversation_id FROM questions WHERE id = ?", (question_id,)).fetchone()
            if question_row and question_row["conversation_id"]:
                payload = payload.model_copy(update={"conversation_id": question_row["conversation_id"]})
        processing_settings: dict[str, Any] | None = None
        with db() as connection:
            settings_row = connection.execute(
                "SELECT processing_config FROM questions WHERE id = ?", (question_id,)
            ).fetchone()
        if settings_row and settings_row["processing_config"]:
            try:
                decoded_settings = json.loads(settings_row["processing_config"])
                if isinstance(decoded_settings, dict):
                    processing_settings = decoded_settings
            except (TypeError, json.JSONDecodeError):
                raise ValueError("Снимок конфигурации модели для вопроса повреждён.")
        _invoke_cancelable(
            dependencies.complete_question,
            payload,
            question_id=question_id,
            processing_settings=processing_settings,
            cancel_check=lambda: dependencies.check_cancellation(job_id),
        )
        dependencies.check_cancellation(job_id)
        progress_json, finished_at = dependencies.terminal_progress(
            job_id, processed_units=1, total_units=1, terminal_stage="completed"
        )
        with db() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'completed', stage = 'completed', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, finished_at, finished_at, job_id),
            )
        log_event(LOGGER, "job_completed", "Вопрос обработан.", job_id=job_id, question_id=question_id, job_type="question")
    except dependencies.cancelled_error:
        progress_json, finished_at = dependencies.terminal_progress(
            job_id, processed_units=0, total_units=1, terminal_stage="cancelled"
        )
        with db() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'cancelled', stage = 'cancelled', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, finished_at, finished_at, job_id),
            )
            connection.execute("UPDATE questions SET status = 'cancelled', updated_at = ? WHERE id = ?", (now(), question_id))
        log_event(LOGGER, "job_cancelled", "Обработка вопроса отменена.", job_id=job_id, question_id=question_id, job_type="question")
    except Exception as exc:
        message = str(exc)
        progress_json, finished_at = dependencies.terminal_progress(
            job_id, processed_units=0, total_units=1, terminal_stage="failed"
        )
        with db() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'failed', stage = 'failed', progress = ?, error = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, message, finished_at, finished_at, job_id),
            )
            connection.execute("UPDATE questions SET status = 'failed', updated_at = ? WHERE id = ?", (now(), question_id))
        log_event(LOGGER, "job_failed", "Обработка вопроса завершилась ошибкой.", level=logging.ERROR, job_id=job_id, question_id=question_id, job_type="question", exception=str(exc))


def process_index_update(
    job_id: str,
    payload_json: str,
    dependencies: QuestionWorkerDependencies,
) -> None:
    """Refresh one searchable item without blocking the request that changed it."""
    db = dependencies.db_factory
    now = dependencies.now_factory
    timestamp = now()
    try:
        dependencies.check_cancellation(job_id)
        payload = json.loads(payload_json or "{}")
        target_type = str(payload.get("target_type", ""))
        target_id = str(payload.get("target_id", ""))
        processing_settings = payload.get("processing_config")
        if not isinstance(processing_settings, dict):
            processing_settings = None
        if target_type not in {"analysis", "knowledge"} or not target_id:
            raise ValueError("Некорректная цель задания индексации.")
        with db() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'running', stage = 'indexing', started_at = COALESCE(started_at, ?), updated_at = ?, progress = ? WHERE id = ? AND status = 'queued'",
                (timestamp, timestamp, json.dumps({"processed_units": 0, "total_units": 1}), job_id),
            )
        if target_type == "analysis":
            indexed = _invoke_cancelable(
                dependencies.reindex_analysis,
                target_id,
                settings=processing_settings,
                cancel_check=lambda: dependencies.check_cancellation(job_id),
            )
            if not indexed and (processing_settings or dependencies.model_config()).get("enable_embeddings"):
                raise RuntimeError("Индексация анализа не выполнена: embedding-модель недоступна.")
        else:
            with db() as connection:
                row = connection.execute("SELECT text, active FROM knowledge_items WHERE id = ?", (target_id,)).fetchone()
            if not row:
                raise ValueError("Знание не найдено.")
            if row["active"]:
                indexed = _invoke_cancelable(
                    dependencies.store_knowledge_embedding,
                    target_id,
                    row["text"],
                    settings=processing_settings,
                    cancel_check=lambda: dependencies.check_cancellation(job_id),
                )
                if not indexed and (processing_settings or dependencies.model_config()).get("enable_embeddings"):
                    raise RuntimeError("Индексация знания не выполнена: embedding-модель недоступна.")
            else:
                with db() as connection:
                    connection.execute("DELETE FROM knowledge_embeddings WHERE knowledge_id = ?", (target_id,))
                    connection.execute("DELETE FROM search_chunks WHERE knowledge_id = ?", (target_id,))
        dependencies.check_cancellation(job_id)
        timestamp = now()
        progress_json, finished_at = dependencies.terminal_progress(
            job_id, processed_units=1, total_units=1, terminal_stage="completed"
        )
        with db() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'completed', stage = 'completed', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, finished_at, finished_at, job_id),
            )
        log_event(LOGGER, "job_completed", "Индексация завершена.", job_id=job_id, job_type="index_update", target_type=target_type, target_id=target_id)
    except dependencies.cancelled_error:
        progress_json, finished_at = dependencies.terminal_progress(
            job_id, processed_units=0, total_units=1, terminal_stage="cancelled"
        )
        with db() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'cancelled', stage = 'cancelled', progress = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, finished_at, finished_at, job_id),
            )
        log_event(LOGGER, "job_cancelled", "Индексация отменена.", job_id=job_id, job_type="index_update")
    except Exception as exc:
        progress_json, finished_at = dependencies.terminal_progress(
            job_id, processed_units=0, total_units=1, terminal_stage="failed"
        )
        with db() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'failed', stage = 'failed', progress = ?, error = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                (progress_json, str(exc)[:2000], finished_at, finished_at, job_id),
            )
        log_event(LOGGER, "job_failed", "Индексация завершилась ошибкой.", level=logging.ERROR, job_id=job_id, job_type="index_update", exception=str(exc))


__all__ = ["QuestionWorkerDependencies", "process_index_update", "process_question"]
