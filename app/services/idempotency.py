"""Idempotency-key persistence shared by mutating API routes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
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
        raise HTTPException(409, "Этот Idempotency-Key уже использован с другими данными.")
    return json.loads(row["response_json"])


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
        connection.execute(
            "INSERT OR IGNORE INTO idempotency_keys "
            "(key, endpoint, request_hash, response_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (key, endpoint, request_hash, json.dumps(response, ensure_ascii=False), now_factory()),
        )


__all__ = ["payload_hash", "require_key", "cached_response", "store_response"]
