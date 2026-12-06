"""Structured operational logging for the local service.

The application writes one JSON object per line so startup, worker recovery,
job transitions and failures can be inspected without scraping human log text.
Secrets are redacted centrally before they reach the operational log file.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SENSITIVE_KEY_PARTS = (
    "password",
    "token",
    "authorization",
    "secret",
    "api_key",
    "access_key",
)
MAX_VALUE_LENGTH = 2_000
SECRET_TEXT_PATTERN = re.compile(
    r"(?i)\b(?:bearer\s+|password|token|api[_-]?key|secret|authorization)\s*[:=]\s*[^\s,;]+"
)


def _is_sensitive_key(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9_]", "", str(key).casefold())
    return any(part in normalized for part in SENSITIVE_KEY_PARTS)


def redact(value: Any, *, key: str = "") -> Any:
    """Return a JSON-safe, bounded copy with credential-like values hidden."""
    if key and _is_sensitive_key(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(item_key): redact(item_value, key=str(item_key)) for item_key, item_value in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [redact(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, str):
        value = SECRET_TEXT_PATTERN.sub("[REDACTED]", value)
        return value if len(value) <= MAX_VALUE_LENGTH else value[:MAX_VALUE_LENGTH] + "…"
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        return str(value)


class JsonLineFormatter(logging.Formatter):
    """Stable JSONL formatter used by the rotating operational log."""

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event_name", None) or "log"
        context = getattr(record, "context", {})
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": event,
            "message": record.getMessage(),
        }
        if context:
            payload.update(redact(context))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(redact(payload), ensure_ascii=False, separators=(",", ":"), default=str)


def log_event(logger: logging.Logger, event: str, message: str | None = None, level: int = logging.INFO, **fields: Any) -> None:
    """Write a structured event without allowing sensitive fields to leak."""
    logger.log(level, message or event, extra={"event_name": event, "context": redact(fields)})


def log_path(settings: dict[str, Any] | None = None, *, root: Path | None = None) -> Path:
    settings = settings or {}
    base = root or Path(__file__).resolve().parent.parent
    configured = str(settings.get("log_file") or "data/logs/application.jsonl").strip()
    path = Path(configured)
    return path if path.is_absolute() else base / path


def configure_logging(settings: dict[str, Any] | None = None, *, root: Path | None = None) -> Path:
    """Configure an idempotent rotating JSONL handler for application events.

    The application namespace is deliberately kept separate from Uvicorn's
    handlers.  This prevents every structured event from flooding the console
    while preserving Uvicorn's own startup/access output.

    The returned path is useful for readiness diagnostics and admin tooling.
    """
    settings = settings or {}
    path = log_path(settings, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    level_name = str(settings.get("log_level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    app_logger = logging.getLogger("ai_video")
    app_logger.setLevel(level)
    app_logger.propagate = False
    if getattr(app_logger, "_ai_video_logging_configured", False):
        return path

    formatter = JsonLineFormatter()
    file_handler = logging.handlers.RotatingFileHandler(
        path,
        maxBytes=max(1024, int(settings.get("log_max_bytes", 10 * 1024 * 1024))),
        backupCount=max(1, int(settings.get("log_backup_count", 5))),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)
    file_handler._ai_video_handler = True  # type: ignore[attr-defined]
    for handler in list(app_logger.handlers):
        if getattr(handler, "_ai_video_handler", False):
            app_logger.removeHandler(handler)
            handler.close()
    app_logger.addHandler(file_handler)
    app_logger._ai_video_logging_configured = True  # type: ignore[attr-defined]
    return path


def read_log_entries(path: Path, *, limit: int = 200, level: str | None = None, event: str | None = None) -> list[dict[str, Any]]:
    """Read recent JSONL entries, newest first, tolerating partial lines."""
    if not path.is_file():
        return []
    wanted_level = level.upper() if level else None
    wanted_event = event.strip() if event else None
    entries: list[dict[str, Any]] = []
    candidates = sorted(
        (candidate for candidate in path.parent.glob(path.name + "*") if candidate.is_file()),
        key=lambda candidate: candidate.stat().st_mtime,
    )
    try:
        for candidate in candidates:
            with candidate.open("r", encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(item, dict):
                        continue
                    if wanted_level and str(item.get("level", "")).upper() != wanted_level:
                        continue
                    if wanted_event and str(item.get("event", "")) != wanted_event:
                        continue
                    entries.append(item)
    except OSError:
        return []
    return entries[-max(1, min(limit, 1_000)):][::-1]


__all__ = ["JsonLineFormatter", "configure_logging", "log_event", "log_path", "read_log_entries", "redact"]
