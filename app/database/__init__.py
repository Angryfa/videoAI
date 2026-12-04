"""Database connection helpers."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .migrations import upgrade_schema
from .schema import create_schema


def connect(db_path: Path, data_dir: Path) -> sqlite3.Connection:
    """Open a row-producing SQLite connection and create its data directory."""
    data_dir.mkdir(exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    # Enforce the foreign-key relationships declared by the schema on every
    # connection, including worker connections.  SQLite leaves this disabled
    # by default, which otherwise allows orphaned analyses, segments and
    # tokens after a failed or manually crafted write.
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


__all__ = ["connect", "create_schema", "upgrade_schema"]
