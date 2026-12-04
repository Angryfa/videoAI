"""Shared job lifecycle helpers used by workers and API adapters."""

from __future__ import annotations

import json
import resource
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional


class JobCancelled(Exception):
    """Internal signal for stopping work at a safe pipeline boundary."""


@dataclass(frozen=True)
class JobProgressDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]


def cancellation_requested(job_id: str, *, db_factory: Callable[[], sqlite3.Connection]) -> bool:
    with db_factory() as connection:
        row = connection.execute(
            "SELECT cancel_requested, status FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
    return bool(row and (row["cancel_requested"] or row["status"] == "cancelled"))


def check_cancellation(
    job_id: str,
    *,
    db_factory: Callable[[], sqlite3.Connection],
    cancelled_error: type[Exception] = JobCancelled,
) -> None:
    if cancellation_requested(job_id, db_factory=db_factory):
        raise cancelled_error()


def duration_ms(started_at: Optional[str], finished_at: str) -> Optional[int]:
    if not started_at:
        return None
    try:
        elapsed = (
            datetime.fromisoformat(finished_at) - datetime.fromisoformat(started_at)
        ).total_seconds() * 1000
    except (TypeError, ValueError):
        return None
    return max(0, round(elapsed))


def progress_payload(raw: Any) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}") if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError):
        value = {}
    return value if isinstance(value, dict) else {}


def process_memory_mb() -> Optional[float]:
    """Return the process peak RSS in MiB when the platform exposes it."""
    try:
        value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    # macOS reports bytes, Linux reports KiB.
    if sys.platform == "darwin":
        value /= 1024 * 1024
    else:
        value /= 1024
    return round(value, 2)


def set_job_progress(
    job_id: str,
    *,
    stage: str,
    processed_units: Optional[int] = None,
    total_units: Optional[int] = None,
    deps: JobProgressDependencies,
) -> None:
    """Persist visible progress together with queue and per-stage timings."""
    timestamp = deps.now_factory()
    with deps.db_factory() as connection:
        row = connection.execute(
            "SELECT stage, progress, created_at, started_at, status FROM jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
        if not row or row["status"] != "running":
            return
        progress = progress_payload(row["progress"])
        stages = progress.setdefault("stages", {})
        previous_stage = row["stage"]
        previous_started = progress.get("stage_started_at") or row["started_at"]
        if previous_stage != stage and previous_stage not in {"queued", "completed", "failed", "cancelled"}:
            previous = stages.setdefault(previous_stage, {})
            previous.setdefault("started_at", previous_started)
            previous["finished_at"] = timestamp
            previous["duration_ms"] = duration_ms(previous.get("started_at"), timestamp)
            progress["stage_started_at"] = timestamp
        elif not progress.get("stage_started_at"):
            progress["stage_started_at"] = timestamp
        if processed_units is not None:
            progress["processed_units"] = processed_units
        if total_units is not None:
            progress["total_units"] = total_units
        progress.setdefault("unit", "stage")
        progress["last_heartbeat_at"] = timestamp
        memory_mb = process_memory_mb()
        if memory_mb is not None:
            progress["peak_memory_mb"] = max(float(progress.get("peak_memory_mb", 0) or 0), memory_mb)
        queue_wait = duration_ms(row["created_at"], row["started_at"])
        if queue_wait is not None:
            progress["queue_wait_ms"] = queue_wait
        connection.execute(
            "UPDATE jobs SET stage = ?, progress = ?, updated_at = ? WHERE id = ? AND status = 'running'",
            (stage, json.dumps(progress, ensure_ascii=False), timestamp, job_id),
        )


def terminal_progress(
    job_id: str,
    *,
    processed_units: int,
    total_units: int,
    terminal_stage: str,
    deps: JobProgressDependencies,
) -> tuple[str, str]:
    """Close the active stage and return final progress JSON plus timestamp."""
    timestamp = deps.now_factory()
    with deps.db_factory() as connection:
        row = connection.execute(
            "SELECT stage, progress, created_at, started_at FROM jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
    progress = progress_payload(row["progress"] if row else "{}")
    stages = progress.setdefault("stages", {})
    if row:
        previous_stage = row["stage"]
        if previous_stage not in {"queued", "completed", "failed", "cancelled"}:
            previous = stages.setdefault(previous_stage, {})
            previous.setdefault("started_at", progress.get("stage_started_at") or row["started_at"])
            previous["finished_at"] = timestamp
            previous["duration_ms"] = duration_ms(previous.get("started_at"), timestamp)
        queue_wait = duration_ms(row["created_at"], row["started_at"])
        if queue_wait is not None:
            progress["queue_wait_ms"] = queue_wait
    progress["processed_units"] = processed_units
    progress["total_units"] = total_units
    progress["unit"] = progress.get("unit", "stage")
    progress["finished_at"] = timestamp
    progress["last_heartbeat_at"] = timestamp
    memory_mb = process_memory_mb()
    if memory_mb is not None:
        progress["peak_memory_mb"] = max(float(progress.get("peak_memory_mb", 0) or 0), memory_mb)
    progress["terminal_stage"] = terminal_stage
    progress.pop("stage_started_at", None)
    return json.dumps(progress, ensure_ascii=False), timestamp


__all__ = [
    "JobCancelled",
    "JobProgressDependencies",
    "cancellation_requested",
    "check_cancellation",
    "duration_ms",
    "progress_payload",
    "process_memory_mb",
    "set_job_progress",
    "terminal_progress",
]
