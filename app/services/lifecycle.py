"""Application startup and administrator bootstrap orchestration."""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LifecycleDependencies:
    upload_dir: Path
    db_factory: Callable[[], sqlite3.Connection]
    init_db: Callable[[], None]
    app_config: Callable[[], dict[str, Any]]
    now_factory: Callable[[], str]
    password_hash: Callable[[str], str]
    upgrade_schema: Callable[..., None]
    save_result_revision: Callable[..., None]
    recover_interrupted_jobs: Callable[..., list[str]]
    worker_entry: Callable[[], None]
    id_factory: Callable[[], uuid.UUID] = uuid.uuid4


def ensure_configured_admin(deps: LifecycleDependencies) -> None:
    """Create the configured administrator on first startup."""
    settings = deps.app_config()
    # Environment variables take precedence so credentials never need to be
    # committed to a repository. JSON remains a convenient local fallback.
    username = str(os.environ.get("ADMIN_USERNAME") or settings.get("admin_username") or "Admin")
    password = str(os.environ.get("ADMIN_PASSWORD") or settings.get("admin_password") or "qwerty")
    if not username or not password:
        return
    timestamp = deps.now_factory()
    with deps.db_factory() as connection:
        deps.upgrade_schema(connection, save_result_revision=deps.save_result_revision)
        exists = connection.execute(
            "SELECT 1 FROM users WHERE username = ?", (username,)
        ).fetchone()
        if not exists:
            connection.execute(
                "INSERT INTO users (id, username, password_hash, role, created_at, updated_at, access_enabled) "
                "VALUES (?, ?, ?, ?, ?, ?, 1)",
                (
                    str(deps.id_factory()),
                    username,
                    deps.password_hash(password),
                    "admin",
                    timestamp,
                    timestamp,
                ),
            )


def startup(deps: LifecycleDependencies) -> None:
    """Initialize storage, recover interrupted work and start one worker."""
    deps.upload_dir.mkdir(parents=True, exist_ok=True)
    deps.init_db()
    ensure_configured_admin(deps)
    with deps.db_factory() as connection:
        interrupted = deps.recover_interrupted_jobs(
            connection,
            now_factory=deps.now_factory,
            id_factory=deps.id_factory,
        )
    if interrupted:
        ids = ", ".join(interrupted)
        print(f"[worker] В очередь возвращены задания после перезапуска: {ids}", flush=True)
    else:
        print("[worker] Незавершённых заданий для восстановления нет.", flush=True)
    # One worker is intentional: the MacBook has 16 GB unified memory and
    # must not load multiple multimodal models concurrently.
    threading.Thread(target=deps.worker_entry, name="analysis-worker", daemon=True).start()


__all__ = ["LifecycleDependencies", "ensure_configured_admin", "startup"]
