"""Password and Bearer-token authentication helpers.

The database connection factory is injected by the application so this module
does not depend on the HTTP layer or create an import cycle with ``main``.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from typing import Any, Callable, Optional

from fastapi import HTTPException


ConnectionFactory = Callable[[], sqlite3.Connection]

COMMON_WEAK_PASSWORDS = frozenset({
    "change-me-before-start", "change_me_before_start", "changeme",
    "change-me", "qwerty", "password", "12345678", "admin",
})


def is_weak_password(password: str, *, minimum_length: int = 12) -> bool:
    """Reject sample credentials and passwords that are too short for bootstrap."""
    normalized = str(password or "").strip().casefold()
    return len(str(password or "")) < minimum_length or normalized in COMMON_WEAK_PASSWORDS


def password_hash(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    iterations = 260_000
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def password_matches(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(iterations))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def current_user(authorization: Optional[str], db_factory: ConnectionFactory) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Требуется Bearer API-токен.")
    raw_token = authorization.split(" ", 1)[1].strip()
    token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
    with db_factory() as connection:
        row = connection.execute(
            """SELECT users.id, users.username, users.role, users.created_at, users.access_enabled
               FROM api_tokens JOIN users ON users.id = api_tokens.user_id
               WHERE api_tokens.token_hash = ? AND api_tokens.revoked_at IS NULL""",
            (token_hash,),
        ).fetchone()
    if not row:
        raise HTTPException(401, "Недействительный или отозванный API-токен.")
    if not row["access_enabled"]:
        raise HTTPException(403, "Доступ пользователя отключён администратором.")
    return dict(row)


def require_admin(authorization: Optional[str], db_factory: ConnectionFactory) -> dict[str, Any]:
    user = current_user(authorization, db_factory)
    if user["role"] != "admin":
        raise HTTPException(403, "Раздел доступен только администратору.")
    return user
