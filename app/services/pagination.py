"""Opaque cursor encoding shared by list endpoints."""

from __future__ import annotations

import base64
import json
from typing import Optional

from fastapi import HTTPException


def encode_cursor(created_at: str, item_id: str) -> str:
    payload = json.dumps(
        {"created_at": created_at, "id": item_id}, separators=(",", ":")
    ).encode()
    return base64.urlsafe_b64encode(payload).decode().rstrip("=")


def decode_cursor(cursor: Optional[str]) -> Optional[tuple[str, str]]:
    if not cursor:
        return None
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode()).decode())
        created_at = str(payload["created_at"])
        item_id = str(payload["id"])
        if not created_at or not item_id:
            raise ValueError
        return created_at, item_id
    except (ValueError, KeyError, TypeError, json.JSONDecodeError,
            UnicodeDecodeError, base64.binascii.Error) as exc:
        raise HTTPException(400, "Некорректный cursor.") from exc


__all__ = ["encode_cursor", "decode_cursor"]
