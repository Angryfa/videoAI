"""Persistence helpers for immutable result revisions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Optional


def save_result_revision(
    connection: sqlite3.Connection,
    target_type: str,
    target_id: str,
    revision: int,
    value: sqlite3.Row,
    source: str,
    feedback_id: Optional[str],
    created_at: str,
) -> None:
    """Store an immutable snapshot for a segment, event, or answer.

    The unique key on ``result_revisions`` makes this operation safe to call
    during startup migrations as well as while applying feedback.
    """
    connection.execute(
        """INSERT OR IGNORE INTO result_revisions
           (id, target_type, target_id, revision, value_json, source, feedback_id, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            str(uuid.uuid4()),
            target_type,
            target_id,
            revision,
            json.dumps(dict(value), ensure_ascii=False),
            source,
            feedback_id,
            created_at,
        ),
    )


__all__ = ["save_result_revision"]
