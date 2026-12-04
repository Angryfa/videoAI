"""Idempotency-key persistence shared by mutating API routes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from fastapi import HTTPException


def payload_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def require_key(key: str) -> str:
    normalized = key.strip()
    if not normalized:
        raise HTTPException(400, "Заголовок Idempotency-Key не должен быть пустым.")
    return normalized


def cached_response(
    key: Optional[str],
    endpoint: str,
    request_hash: str,
    *,
    db_factory: Callable[[], sqlite3.Connection],
) -> Optional[dict[str, Any]]:
    if not key or not isinstance(key, str):
        return None
    with db_factory() as connection:
        row = connection.execute(
            "SELECT request_hash, response_json FROM idempotency_keys "
            "WHERE key = ? AND endpoint = ?",
            (key, endpoint),
        ).fetchone()
    if not row:
        return None
    if row["request_hash"] != request_hash:
        raise HTTPException(409, "IDEMPOTENCY_CONFLICT: этот Idempotency-Key уже использован с другими данными.")
    return json.loads(row["response_json"])


def claim_or_cached_response(
    key: Optional[str],
    endpoint: str,
    request_hash: str,
    *,
    db_factory: Callable[[], sqlite3.Connection],
    now_factory: Callable[[], str],
    stale_after_seconds: int = 3600,
) -> Optional[dict[str, Any]]:
    """Atomically reserve a request or return its completed response.

    A read-then-insert sequence is not sufficient for idempotency: concurrent
    requests can both observe an empty table and create duplicate jobs.  The
    immediate SQLite transaction below makes the reservation itself the
    serialization point.  A stale pending reservation can be reclaimed after
    an hour, which also makes a request recoverable after a process crash.
    """
    if not key or not isinstance(key, str):
        return None
    timestamp = now_factory()
    with db_factory() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT request_hash, response_json, state, created_at, updated_at "
            "FROM idempotency_keys WHERE key = ? AND endpoint = ?",
            (key, endpoint),
        ).fetchone()
        if row:
            if row["request_hash"] != request_hash:
                raise HTTPException(409, "IDEMPOTENCY_CONFLICT: этот Idempotency-Key уже использован с другими данными.")
            state = row["state"] if "state" in row.keys() else "completed"
            if state == "completed":
                return json.loads(row["response_json"])
            updated_at = row["updated_at"] or row["created_at"]
            stale = False
            try:
                now_value = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                if now_value.tzinfo is None:
                    now_value = now_value.replace(tzinfo=timezone.utc)
                updated_value = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
                if updated_value.tzinfo is None:
                    updated_value = updated_value.replace(tzinfo=timezone.utc)
                stale = updated_value < (
                    now_value - timedelta(seconds=stale_after_seconds)
                )
            except (AttributeError, TypeError, ValueError):
                stale = False
            if not stale:
                raise HTTPException(
                    409,
                    "IDEMPOTENCY_IN_PROGRESS: запрос с этим Idempotency-Key уже выполняется.",
                    headers={"Retry-After": "5"},
                )
            connection.execute(
                "UPDATE idempotency_keys SET state = 'pending', response_json = '{}', updated_at = ? "
                "WHERE key = ? AND endpoint = ?",
                (timestamp, key, endpoint),
            )
            return None
        connection.execute(
            "INSERT INTO idempotency_keys "
            "(key, endpoint, request_hash, response_json, state, created_at, updated_at) "
            "VALUES (?, ?, ?, '{}', 'pending', ?, ?)",
            (key, endpoint, request_hash, timestamp, timestamp),
        )
    return None


def release_claim(
    key: Optional[str],
    endpoint: str,
    request_hash: str,
    *,
    db_factory: Callable[[], sqlite3.Connection],
) -> None:
    """Remove a pending reservation after the operation failed."""
    if not key or not isinstance(key, str):
        return
    with db_factory() as connection:
        connection.execute(
            "DELETE FROM idempotency_keys WHERE key = ? AND endpoint = ? "
            "AND request_hash = ? AND state = 'pending'",
            (key, endpoint, request_hash),
        )


def store_response(
    key: Optional[str],
    endpoint: str,
    request_hash: str,
    response: dict[str, Any],
    *,
    db_factory: Callable[[], sqlite3.Connection],
    now_factory: Callable[[], str],
) -> None:
    if not key or not isinstance(key, str):
        return
    with db_factory() as connection:
        timestamp = now_factory()
        updated = connection.execute(
            "UPDATE idempotency_keys SET response_json = ?, state = 'completed', updated_at = ? "
            "WHERE key = ? AND endpoint = ? AND request_hash = ? AND state = 'pending'",
            (json.dumps(response, ensure_ascii=False), timestamp, key, endpoint, request_hash),
        )
        if updated.rowcount:
            return
        # Backward-compatible path for callers/databases that do not reserve
        # first.  New mutating routes always use claim_or_cached_response.
        connection.execute(
            "INSERT OR IGNORE INTO idempotency_keys "
            "(key, endpoint, request_hash, response_json, state, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'completed', ?, ?)",
            (key, endpoint, request_hash, json.dumps(response, ensure_ascii=False), timestamp, timestamp),
        )


__all__ = [
    "payload_hash",
    "require_key",
    "cached_response",
    "claim_or_cached_response",
    "release_claim",
    "store_response",
]
