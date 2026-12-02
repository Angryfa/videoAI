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
    return connection


__all__ = ["connect", "create_schema", "upgrade_schema"]
