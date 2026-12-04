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
    configured_username = os.environ.get("ADMIN_USERNAME", settings.get("admin_username"))
    configured_password = os.environ.get("ADMIN_PASSWORD", settings.get("admin_password"))
    username = str(configured_username).strip() if configured_username is not None else ""
    password = str(configured_password) if configured_password is not None else ""
    if password.strip().casefold() in {
        "change-me-before-start",
        "change_me_before_start",
        "changeme",
        "change-me",
        "qwerty",
        "password",
        "12345678",
        "admin",
    }:
        password = ""
    timestamp = deps.now_factory()
    with deps.db_factory() as connection:
        deps.upgrade_schema(connection, save_result_revision=deps.save_result_revision)
        # An already provisioned database can continue to start without
        # repeating credentials.  A fresh database must be configured
        # explicitly instead of silently receiving a well-known password.
        if not username or not password:
            existing_admin = connection.execute(
                "SELECT 1 FROM users WHERE role = 'admin' LIMIT 1"
            ).fetchone()
            if existing_admin:
                return
            raise RuntimeError(
                "Не настроены учётные данные администратора. "
                "Укажите ADMIN_USERNAME и ADMIN_PASSWORD или admin_username/admin_password в config/app.json."
            )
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
    """Initialize storage and start the single worker.

    Recovery is intentionally performed by the worker after it acquires its
    database lease.  Doing it here would let two API processes recover the
    same running jobs before either process had established ownership.
    """
    deps.upload_dir.mkdir(parents=True, exist_ok=True)
    deps.init_db()
    ensure_configured_admin(deps)
    # One worker is intentional: the MacBook has 16 GB unified memory and
    # must not load multiple multimodal models concurrently.
    threading.Thread(target=deps.worker_entry, name="analysis-worker", daemon=True).start()


__all__ = ["LifecycleDependencies", "ensure_configured_admin", "startup"]
