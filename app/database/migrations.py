"""Additive migrations for databases created by older app versions."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from typing import Optional


SaveResultRevision = Callable[
    [sqlite3.Connection, str, str, int, sqlite3.Row, str, Optional[str], str],
    None,
]


def upgrade_schema(connection: sqlite3.Connection, save_result_revision: SaveResultRevision) -> None:
    """Bring an existing database up to the current additive schema.

    Migrations are deliberately idempotent: startup can call this function on
    every run without changing existing records or creating duplicate history.
    """
    user_columns = {row[1] for row in connection.execute("PRAGMA table_info(users)").fetchall()}
    if "access_enabled" not in user_columns:
        connection.execute("ALTER TABLE users ADD COLUMN access_enabled INTEGER NOT NULL DEFAULT 1")

    asset_columns = {row[1] for row in connection.execute("PRAGMA table_info(assets)").fetchall()}
    asset_migrations = {
        "duration_sec": "ALTER TABLE assets ADD COLUMN duration_sec REAL",
        "width": "ALTER TABLE assets ADD COLUMN width INTEGER",
        "height": "ALTER TABLE assets ADD COLUMN height INTEGER",
        "video_codec": "ALTER TABLE assets ADD COLUMN video_codec TEXT",
        "audio_codec": "ALTER TABLE assets ADD COLUMN audio_codec TEXT",
        "has_audio": "ALTER TABLE assets ADD COLUMN has_audio INTEGER NOT NULL DEFAULT 0",
        "technical_warnings": "ALTER TABLE assets ADD COLUMN technical_warnings TEXT NOT NULL DEFAULT '[]'",
    }
    for column, statement in asset_migrations.items():
        if column not in asset_columns:
            connection.execute(statement)

    analysis_columns = {row[1] for row in connection.execute("PRAGMA table_info(analyses)").fetchall()}
    analysis_migrations = {
        "profile_id": "ALTER TABLE analyses ADD COLUMN profile_id TEXT",
        "audio_events": "ALTER TABLE analyses ADD COLUMN audio_events TEXT NOT NULL DEFAULT '[]'",
        "revision": "ALTER TABLE analyses ADD COLUMN revision INTEGER NOT NULL DEFAULT 1",
        "review_status": "ALTER TABLE analyses ADD COLUMN review_status TEXT NOT NULL DEFAULT 'unreviewed'",
        "structured_result": "ALTER TABLE analyses ADD COLUMN structured_result TEXT NOT NULL DEFAULT '{}'",
        "model_id": "ALTER TABLE analyses ADD COLUMN model_id TEXT",
        "model_revision": "ALTER TABLE analyses ADD COLUMN model_revision TEXT",
        "profile_revision": "ALTER TABLE analyses ADD COLUMN profile_revision INTEGER",
        "processing_config": "ALTER TABLE analyses ADD COLUMN processing_config TEXT NOT NULL DEFAULT '{}'",
    }
    for column, statement in analysis_migrations.items():
        if column not in analysis_columns:
            connection.execute(statement)

    connection.execute(
        """CREATE TABLE IF NOT EXISTS analysis_revisions (
            id TEXT PRIMARY KEY,
            analysis_id TEXT NOT NULL,
            revision INTEGER NOT NULL,
            summary TEXT NOT NULL DEFAULT '',
            structured_result TEXT NOT NULL DEFAULT '{}',
            transcript TEXT NOT NULL DEFAULT '',
            audio_events TEXT NOT NULL DEFAULT '[]',
            warnings TEXT NOT NULL DEFAULT '[]',
            review_status TEXT NOT NULL DEFAULT 'unreviewed',
            source TEXT NOT NULL DEFAULT 'model',
            feedback_id TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(analysis_id) REFERENCES analyses(id)
        )"""
    )
    revision_columns = {row[1] for row in connection.execute("PRAGMA table_info(analysis_revisions)").fetchall()}
    if "structured_result" not in revision_columns:
        connection.execute("ALTER TABLE analysis_revisions ADD COLUMN structured_result TEXT NOT NULL DEFAULT '{}'")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS result_revisions (
            id TEXT PRIMARY KEY,
            target_type TEXT NOT NULL,
            target_id TEXT NOT NULL,
            revision INTEGER NOT NULL,
            value_json TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'feedback',
            feedback_id TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(target_type, target_id, revision)
        )"""
    )

    # Preserve the current value of existing evidence before the first future
    # correction is made.
    for target_type, table in (("segment", "segments"), ("event", "events"), ("answer", "questions")):
        for value in connection.execute(f"SELECT * FROM {table}").fetchall():
            save_result_revision(
                connection,
                target_type,
                value["id"],
                int(value["revision"] or 1),
                value,
                "legacy_current",
                None,
                value["updated_at"] or value["created_at"],
            )

    existing_revision_rows = connection.execute(
        "SELECT id, revision, summary, structured_result, transcript, audio_events, warnings, review_status, created_at FROM analyses"
    ).fetchall()
    for analysis in existing_revision_rows:
        if not connection.execute(
            "SELECT 1 FROM analysis_revisions WHERE analysis_id = ? AND revision = ?",
            (analysis["id"], analysis["revision"]),
        ).fetchone():
            connection.execute(
                """INSERT INTO analysis_revisions
                   (id, analysis_id, revision, summary, structured_result, transcript, audio_events,
                    warnings, review_status, source, feedback_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'legacy_current', NULL, ?)""",
                (
                    str(uuid.uuid4()),
                    analysis["id"],
                    analysis["revision"],
                    analysis["summary"],
                    analysis["structured_result"],
                    analysis["transcript"],
                    analysis["audio_events"],
                    analysis["warnings"],
                    analysis["review_status"],
                    analysis["created_at"],
                ),
            )

    # Backfill review state for confirmations recorded before analyses gained
    # their own review_status column.
    for feedback in connection.execute(
        """SELECT target_id, action FROM feedback
           WHERE target_type = 'analysis' ORDER BY created_at ASC"""
    ).fetchall():
        state = {"confirm": "confirmed", "reject": "rejected", "correct": "corrected"}.get(feedback["action"])
        if state:
            connection.execute("UPDATE analyses SET review_status = ? WHERE id = ?", (state, feedback["target_id"]))

    streamer_columns = {row[1] for row in connection.execute("PRAGMA table_info(streamers)").fetchall()}
    if "channels" not in streamer_columns:
        connection.execute("ALTER TABLE streamers ADD COLUMN channels TEXT NOT NULL DEFAULT '[]'")

    question_columns = {row[1] for row in connection.execute("PRAGMA table_info(questions)").fetchall()}
    question_migrations = {
        "conversation_id": "ALTER TABLE questions ADD COLUMN conversation_id TEXT",
        "sources": "ALTER TABLE questions ADD COLUMN sources TEXT NOT NULL DEFAULT '[]'",
        "coverage": "ALTER TABLE questions ADD COLUMN coverage TEXT NOT NULL DEFAULT 'unknown'",
        "insufficient_evidence": "ALTER TABLE questions ADD COLUMN insufficient_evidence INTEGER NOT NULL DEFAULT 0",
        "warnings": "ALTER TABLE questions ADD COLUMN warnings TEXT NOT NULL DEFAULT '[]'",
        "revision": "ALTER TABLE questions ADD COLUMN revision INTEGER NOT NULL DEFAULT 1",
        "image_asset_ids": "ALTER TABLE questions ADD COLUMN image_asset_ids TEXT NOT NULL DEFAULT '[]'",
    }
    for column, statement in question_migrations.items():
        if column not in question_columns:
            connection.execute(statement)

    for table in ("segments", "events"):
        columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()}
        if "revision" not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN revision INTEGER NOT NULL DEFAULT 1")

    job_columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)").fetchall()}
    job_migrations = {
        "question_id": "ALTER TABLE jobs ADD COLUMN question_id TEXT",
        "payload_json": "ALTER TABLE jobs ADD COLUMN payload_json TEXT NOT NULL DEFAULT '{}'",
        "cancel_requested": "ALTER TABLE jobs ADD COLUMN cancel_requested INTEGER NOT NULL DEFAULT 0",
    }
    for column, statement in job_migrations.items():
        if column not in job_columns:
            connection.execute(statement)

    # Remove only orphaned dialog shells left by the former background
    # question flow; dialogs containing at least one question are kept.
    connection.execute(
        "DELETE FROM conversations WHERE NOT EXISTS (SELECT 1 FROM questions WHERE questions.conversation_id = conversations.id)"
    )

    asset_columns = {row[1] for row in connection.execute("PRAGMA table_info(assets)").fetchall()}
    if "recorded_at" not in asset_columns:
        connection.execute("ALTER TABLE assets ADD COLUMN recorded_at TEXT")

    knowledge_columns = {row[1] for row in connection.execute("PRAGMA table_info(knowledge_items)").fetchall()}
    for column, definition in (("author_id", "TEXT"), ("valid_from", "TEXT"), ("valid_to", "TEXT")):
        if column not in knowledge_columns:
            connection.execute(f"ALTER TABLE knowledge_items ADD COLUMN {column} {definition}")
    knowledge_revision_columns = {row[1] for row in connection.execute("PRAGMA table_info(knowledge_revisions)").fetchall()}
    for column, definition in (("author_id", "TEXT"), ("valid_from", "TEXT"), ("valid_to", "TEXT")):
        if column not in knowledge_revision_columns:
            connection.execute(f"ALTER TABLE knowledge_revisions ADD COLUMN {column} {definition}")

    existing_profiles = connection.execute(
        "SELECT id, name, instructions, categories, language, revision, created_at FROM profiles"
    ).fetchall()
    for profile in existing_profiles:
        if not connection.execute(
            "SELECT 1 FROM profile_revisions WHERE profile_id = ? AND revision = ?",
            (profile["id"], profile["revision"]),
        ).fetchone():
            connection.execute(
                "INSERT INTO profile_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(uuid.uuid4()),
                    profile["id"],
                    profile["revision"],
                    profile["name"],
                    profile["instructions"],
                    profile["categories"],
                    profile["language"],
                    profile["created_at"],
                ),
            )

    existing_knowledge = connection.execute(
        "SELECT id, kind, text, source, author_id, valid_from, valid_to, active, revision, created_at FROM knowledge_items"
    ).fetchall()
    for item in existing_knowledge:
        if not connection.execute(
            "SELECT 1 FROM knowledge_revisions WHERE knowledge_id = ? AND revision = ?",
            (item["id"], item["revision"]),
        ).fetchone():
            connection.execute(
                """INSERT INTO knowledge_revisions
                   (id, knowledge_id, revision, kind, text, source, author_id,
                    valid_from, valid_to, active, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(uuid.uuid4()),
                    item["id"],
                    item["revision"],
                    item["kind"],
                    item["text"],
                    item["source"],
                    item["author_id"],
                    item["valid_from"],
                    item["valid_to"],
                    item["active"],
                    item["created_at"],
                ),
            )


__all__ = ["SaveResultRevision", "upgrade_schema"]
