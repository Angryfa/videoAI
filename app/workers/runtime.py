"""Runtime helpers for the single background analysis worker."""

from __future__ import annotations

import sqlite3
import time
import uuid
import json
import threading
import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from app.logging_config import log_event


LOGGER = logging.getLogger("ai_video.worker_runtime")


DbFactory = Callable[[], sqlite3.Connection]
Processor = Callable[[str, str, str], None]
AnalysisProcessor = Callable[[str, str, str], None]
Clock = Callable[[], str]
IdFactory = Callable[[], uuid.UUID]
StartedCallback = Callable[[], None]


def _parse_timestamp(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def recover_interrupted_jobs(
    connection: sqlite3.Connection,
    *,
    now_factory: Clock,
    id_factory: IdFactory,
    recover_all_running: bool = False,
) -> list[str]:
    """Restore jobs left running when the server stopped.

    Analyses created by the first prototype did not have a corresponding job;
    those records receive a compatible job before interrupted work is queued.
    The returned identifiers are only for the startup log.
    """
    legacy = connection.execute(
        """SELECT analyses.id, analyses.status, analyses.created_at, analyses.updated_at
           FROM analyses LEFT JOIN jobs ON jobs.analysis_id = analyses.id
           WHERE jobs.id IS NULL"""
    ).fetchall()
    for row in legacy:
        status = row["status"] if row["status"] in {"completed", "failed", "cancelled"} else "queued"
        connection.execute(
            """INSERT INTO jobs
               (id, type, analysis_id, dedupe_key, status, stage, progress, attempt, created_at, finished_at, updated_at)
               VALUES (?, 'analysis', ?, ?, ?, ?, ?, 1, ?, ?, ?)""",
            (
                str(id_factory()),
                row["id"],
                f"analysis:{row['id']}",
                status,
                status,
                json.dumps({"processed_units": 1 if status == "completed" else 0, "total_units": 1}),
                row["created_at"],
                row["updated_at"] if status != "queued" else None,
                row["updated_at"],
            ),
        )

    now_value = _parse_timestamp(now_factory()) or datetime.now(timezone.utc)
    # Once the caller owns the process-wide worker lease there cannot be a
    # healthy previous worker.  Recover every running job in that case,
    # including jobs updated only a few seconds before a graceful restart.
    # The conservative time-based behaviour remains the default for callers
    # that do not hold the lease yet.
    stale_before = (
        now_value if recover_all_running
        else now_value - timedelta(seconds=60)
    ).isoformat()
    interrupted = connection.execute(
        """SELECT analyses.id FROM analyses
           JOIN jobs ON jobs.analysis_id = analyses.id
           WHERE analyses.status = 'running' AND jobs.status = 'running'
             AND (jobs.updated_at IS NULL OR jobs.updated_at < ?)
           ORDER BY analyses.created_at""",
        (stale_before,),
    ).fetchall()
    connection.execute(
        """UPDATE analyses SET status = 'queued', updated_at = ?
           WHERE status = 'running'
             AND EXISTS (
                 SELECT 1 FROM jobs
                 WHERE jobs.analysis_id = analyses.id AND jobs.status = 'running'
                   AND (jobs.updated_at IS NULL OR jobs.updated_at < ?)
             )""",
        (now_value.isoformat(), stale_before),
    )
    job_columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)").fetchall()}
    worker_reset = ", worker_id = NULL" if "worker_id" in job_columns else ""
    connection.execute(
        f"""UPDATE jobs SET status = 'queued', stage = 'queued', error = NULL
           {worker_reset}, cancel_requested = 0, updated_at = ?
           WHERE status = 'running'
             AND (updated_at IS NULL OR updated_at < ?)""",
        (now_value.isoformat(), stale_before),
    )
    # Question jobs do not have an ``analyses`` row, so the two updates above
    # cannot restore the public question status.  Keep the question and its
    # queued job in the same state after a restart; otherwise the worker would
    # finish it while the API continued to report ``running`` forever.
    try:
        connection.execute(
            """UPDATE questions SET status = 'queued', updated_at = ?
               WHERE status = 'running'
                 AND EXISTS (
                     SELECT 1 FROM jobs
                     WHERE jobs.question_id = questions.id AND jobs.status = 'queued'
                       AND (jobs.updated_at IS NULL OR jobs.updated_at = ?)
                 )""",
            (now_value.isoformat(), now_value.isoformat()),
        )
    except sqlite3.OperationalError as exc:
        # Keep the helper compatible with pre-question databases used by
        # migrations and small isolated tests.
        if "no such table: questions" not in str(exc).lower():
            raise
    return [row["id"] for row in interrupted]


def _acquire_worker_lease(
    db_factory: DbFactory,
    owner_id: str,
    timestamp: str,
    *,
    stale_after_seconds: int = 30,
) -> bool:
    """Acquire the process-wide worker lease, or report that one is active."""
    now_value = _parse_timestamp(timestamp) or datetime.now(timezone.utc)
    with db_factory() as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """CREATE TABLE IF NOT EXISTS worker_leases (
                name TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                heartbeat_at TEXT NOT NULL
            )"""
        )
        row = connection.execute(
            "SELECT owner_id, heartbeat_at FROM worker_leases WHERE name = 'analysis-worker'"
        ).fetchone()
        if row and row["owner_id"] != owner_id:
            heartbeat = _parse_timestamp(row["heartbeat_at"])
            if heartbeat is not None and heartbeat >= (now_value - timedelta(seconds=stale_after_seconds)):
                return False
        if row:
            connection.execute(
                "UPDATE worker_leases SET owner_id = ?, heartbeat_at = ? WHERE name = 'analysis-worker'",
                (owner_id, timestamp),
            )
        else:
            connection.execute(
                "INSERT INTO worker_leases (name, owner_id, heartbeat_at) VALUES ('analysis-worker', ?, ?)",
                (owner_id, timestamp),
            )
    return True


def _heartbeat_worker_lease(db_factory: DbFactory, owner_id: str, timestamp: str) -> bool:
    with db_factory() as connection:
        updated = connection.execute(
            "UPDATE worker_leases SET heartbeat_at = ? WHERE name = 'analysis-worker' AND owner_id = ?",
            (timestamp, owner_id),
        )
    return bool(updated.rowcount)


def _release_worker_lease(db_factory: DbFactory, owner_id: str) -> None:
    with db_factory() as connection:
        connection.execute(
            "DELETE FROM worker_leases WHERE name = 'analysis-worker' AND owner_id = ?",
            (owner_id,),
        )


def _claim_next_job(
    db_factory: DbFactory,
    timestamp: str,
    owner_id: str | None = None,
) -> dict[str, Any] | None:
    """Claim one queued job while holding SQLite's write lock."""
    with db_factory() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            """SELECT jobs.id AS job_id, jobs.type, jobs.question_id, jobs.payload_json,
                      analyses.id AS analysis_id, analyses.asset_id
               FROM jobs LEFT JOIN analyses ON analyses.id = jobs.analysis_id
               WHERE jobs.status = 'queued'
               ORDER BY jobs.created_at, jobs.id LIMIT 1"""
        ).fetchone()
        if not row:
            return None
        stage = {
            "question": "retrieval",
            "index_update": "indexing",
        }.get(row["type"], "validation")
        job_columns = {item[1] for item in connection.execute("PRAGMA table_info(jobs)").fetchall()}
        if "worker_id" in job_columns:
            updated = connection.execute(
                """UPDATE jobs SET status = 'running', stage = ?, worker_id = ?,
                   started_at = COALESCE(started_at, ?), updated_at = ?, progress = ?
                   WHERE id = ? AND status = 'queued'""",
                (
                    stage, owner_id, timestamp, timestamp,
                    json.dumps({"processed_units": 0, "total_units": 1}), row["job_id"],
                ),
            )
        else:
            updated = connection.execute(
                """UPDATE jobs SET status = 'running', stage = ?,
                   started_at = COALESCE(started_at, ?), updated_at = ?, progress = ?
                   WHERE id = ? AND status = 'queued'""",
                (
                    stage, timestamp, timestamp,
                    json.dumps({"processed_units": 0, "total_units": 1}), row["job_id"],
                ),
            )
        if not updated.rowcount:
            return None
        return dict(row)


def run_worker_loop(
    *,
    db_factory: DbFactory,
    process_question: Processor,
    process_index_update: Processor,
    process_asset: AnalysisProcessor,
    sleep_fn: Callable[[float], Any] = time.sleep,
    now_factory: Clock = lambda: datetime.now(timezone.utc).isoformat(),
    started_callback: StartedCallback | None = None,
    startup_recovery: Callable[[], None] | None = None,
    shutdown_event: threading.Event | None = None,
) -> bool:
    """Process one queued job at a time while owning the process lease."""
    owner_id = str(uuid.uuid4())
    stop_requested = shutdown_event or threading.Event()
    # A previous API process can still own a fresh lease for a few seconds
    # while it is shutting down.  Giving up here leaves the replacement
    # process permanently in ``worker: starting`` until somebody restarts it
    # again.  Wait for the lease instead; the stale-lease timeout lets us
    # recover automatically when the previous process died.
    waited_for_lease = False
    while not _acquire_worker_lease(db_factory, owner_id, now_factory()):
        if stop_requested.is_set():
            return False
        if not waited_for_lease:
            log_event(LOGGER, "worker_waiting_for_lease", "Ожидание lease фонового обработчика.", owner_id=owner_id)
            waited_for_lease = True
        sleep_fn(1)
    log_event(LOGGER, "worker_lease_acquired", "Lease фонового обработчика получен.", owner_id=owner_id)
    heartbeat_stop = threading.Event()

    def heartbeat_loop() -> None:
        while not heartbeat_stop.wait(5):
            if stop_requested.is_set():
                heartbeat_stop.set()
                return
            if not _heartbeat_worker_lease(db_factory, owner_id, now_factory()):
                log_event(LOGGER, "worker_lease_lost", "Lease фонового обработчика потерян.", level=logging.ERROR, owner_id=owner_id)
                heartbeat_stop.set()
                return

    heartbeat_thread = threading.Thread(target=heartbeat_loop, name="analysis-worker-lease", daemon=True)
    heartbeat_thread.start()
    try:
        if startup_recovery:
            startup_recovery()
        if started_callback:
            started_callback()
        while not heartbeat_stop.is_set() and not stop_requested.is_set():
            if not _heartbeat_worker_lease(db_factory, owner_id, now_factory()):
                log_event(LOGGER, "worker_lease_lost", "Lease фонового обработчика потерян.", level=logging.ERROR, owner_id=owner_id)
                return False
            row = _claim_next_job(db_factory, now_factory(), owner_id)
            if row:
                log_event(
                    LOGGER,
                    "job_claimed",
                    "Задание взято worker-ом.",
                    job_id=row["job_id"],
                    job_type=row["type"],
                    analysis_id=row["analysis_id"],
                    question_id=row["question_id"],
                    worker_id=owner_id,
                )
                try:
                    if row["type"] == "question":
                        process_question(row["job_id"], row["question_id"], row["payload_json"])
                    elif row["type"] == "index_update":
                        process_index_update(row["job_id"], row["payload_json"])
                    elif row["analysis_id"]:
                        process_asset(row["job_id"], row["analysis_id"], row["asset_id"])
                except Exception as exc:
                    log_event(
                        LOGGER,
                        "job_processor_crashed",
                        "Обработчик задания завершился исключением.",
                        level=logging.ERROR,
                        job_id=row["job_id"],
                        job_type=row["type"],
                        exception=str(exc),
                    )
                    raise
            else:
                sleep_fn(1)
    finally:
        heartbeat_stop.set()
        _release_worker_lease(db_factory, owner_id)
        log_event(LOGGER, "worker_lease_released", "Lease фонового обработчика освобождён.", owner_id=owner_id)
    return True


__all__ = ["recover_interrupted_jobs", "run_worker_loop"]
