"""Runtime helpers for the single background analysis worker."""

from __future__ import annotations

import sqlite3
import time
import uuid
import json
from collections.abc import Callable
from typing import Any


DbFactory = Callable[[], sqlite3.Connection]
Processor = Callable[[str, str, str], None]
AnalysisProcessor = Callable[[str, str, str], None]
Clock = Callable[[], str]
IdFactory = Callable[[], uuid.UUID]


def recover_interrupted_jobs(
    connection: sqlite3.Connection,
    *,
    now_factory: Clock,
    id_factory: IdFactory,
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
               (id, type, analysis_id, status, stage, progress, attempt, created_at, finished_at, updated_at)
               VALUES (?, 'analysis', ?, ?, ?, ?, 1, ?, ?, ?)""",
            (
                str(id_factory()),
                row["id"],
                status,
                status,
                json.dumps({"processed_units": 1 if status == "completed" else 0, "total_units": 1}),
                row["created_at"],
                row["updated_at"] if status != "queued" else None,
                row["updated_at"],
            ),
        )

    interrupted = connection.execute(
        "SELECT id FROM analyses WHERE status = 'running' ORDER BY created_at"
    ).fetchall()
    connection.execute(
        "UPDATE analyses SET status = 'queued', updated_at = ? WHERE status = 'running'",
        (now_factory(),),
    )
    connection.execute(
        "UPDATE jobs SET status = 'queued', stage = 'queued', error = NULL, cancel_requested = 0, updated_at = ? WHERE status = 'running'",
        (now_factory(),),
    )
    return [row["id"] for row in interrupted]


def run_worker_loop(
    *,
    db_factory: DbFactory,
    process_question: Processor,
    process_index_update: Processor,
    process_asset: AnalysisProcessor,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> None:
    """Process one queued job at a time until the worker thread stops."""
    while True:
        with db_factory() as connection:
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
            sleep_fn(1)


__all__ = ["recover_interrupted_jobs", "run_worker_loop"]
