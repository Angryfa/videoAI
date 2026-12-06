"""Initial SQLite schema for the video analysis service."""

from __future__ import annotations

import sqlite3


def create_schema(connection: sqlite3.Connection) -> None:
    """Create the base tables used by the application.

    This function intentionally contains only the initial schema.  Additive
    migrations for databases created by older versions remain in the startup
    migration layer so existing installations are upgraded safely.
    """
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS streamers (
            id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            aliases TEXT NOT NULL DEFAULT '[]',
            channels TEXT NOT NULL DEFAULT '[]',
            description TEXT NOT NULL DEFAULT '',
            author_id TEXT,
            revision INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS streamer_revisions (
            id TEXT PRIMARY KEY,
            streamer_id TEXT NOT NULL,
            revision INTEGER NOT NULL,
            display_name TEXT NOT NULL,
            aliases TEXT NOT NULL DEFAULT '[]',
            channels TEXT NOT NULL DEFAULT '[]',
            description TEXT NOT NULL DEFAULT '',
            author_id TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(streamer_id) REFERENCES streamers(id)
        );
        CREATE TABLE IF NOT EXISTS profiles (
            id TEXT PRIMARY KEY,
            streamer_id TEXT,
            name TEXT NOT NULL,
            instructions TEXT NOT NULL DEFAULT '',
            categories TEXT NOT NULL DEFAULT '[]',
            language TEXT NOT NULL DEFAULT 'ru',
            topics TEXT NOT NULL DEFAULT '[]',
            entities TEXT NOT NULL DEFAULT '[]',
            term_dictionary TEXT NOT NULL DEFAULT '{}',
            response_format TEXT NOT NULL DEFAULT 'summary',
            author_id TEXT,
            revision INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(streamer_id) REFERENCES streamers(id)
        );
        CREATE TABLE IF NOT EXISTS profile_revisions (
            id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL,
            revision INTEGER NOT NULL,
            name TEXT NOT NULL,
            instructions TEXT NOT NULL,
            categories TEXT NOT NULL DEFAULT '[]',
            language TEXT NOT NULL,
            topics TEXT NOT NULL DEFAULT '[]',
            entities TEXT NOT NULL DEFAULT '[]',
            term_dictionary TEXT NOT NULL DEFAULT '{}',
            response_format TEXT NOT NULL DEFAULT 'summary',
            author_id TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(profile_id) REFERENCES profiles(id)
        );
        CREATE TABLE IF NOT EXISTS assets (
            id TEXT PRIMARY KEY,
            streamer_id TEXT,
            title TEXT NOT NULL,
            source_url TEXT,
            recorded_at TEXT,
            filename TEXT NOT NULL,
            media_type TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            path TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(streamer_id) REFERENCES streamers(id)
        );
        CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY,
            asset_id TEXT NOT NULL,
            profile_id TEXT,
            model_id TEXT,
            model_revision TEXT,
            model_config_revision TEXT,
            profile_revision INTEGER,
            processing_config TEXT NOT NULL DEFAULT '{}',
            revision INTEGER NOT NULL DEFAULT 1,
            status TEXT NOT NULL,
            transcript TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            structured_result TEXT NOT NULL DEFAULT '{}',
            audio_events TEXT NOT NULL DEFAULT '[]',
            warnings TEXT NOT NULL DEFAULT '[]',
            review_status TEXT NOT NULL DEFAULT 'unreviewed',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(asset_id) REFERENCES assets(id)
        );
        CREATE TABLE IF NOT EXISTS analysis_revisions (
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
        );
        CREATE TABLE IF NOT EXISTS result_revisions (
            id TEXT PRIMARY KEY,
            target_type TEXT NOT NULL,
            target_id TEXT NOT NULL,
            revision INTEGER NOT NULL,
            value_json TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'feedback',
            feedback_id TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(target_type, target_id, revision)
        );
        CREATE TABLE IF NOT EXISTS questions (
            id TEXT PRIMARY KEY,
            conversation_id TEXT,
            question TEXT NOT NULL,
            answer TEXT,
            image_asset_ids TEXT NOT NULL DEFAULT '[]',
            mode TEXT NOT NULL DEFAULT 'knowledge',
            profile_id TEXT,
            profile_revision INTEGER,
            model_id TEXT,
            model_revision TEXT,
            model_config_revision TEXT,
            processing_config TEXT NOT NULL DEFAULT '{}',
            prompt_revision TEXT NOT NULL DEFAULT 'qwen-question-v1',
            embedding_index_version TEXT,
            knowledge_revision INTEGER NOT NULL DEFAULT 0,
            scope_json TEXT NOT NULL DEFAULT '{}',
            revision INTEGER NOT NULL DEFAULT 1,
            source_ids TEXT NOT NULL DEFAULT '[]',
            sources TEXT NOT NULL DEFAULT '[]',
            coverage TEXT NOT NULL DEFAULT 'unknown',
            insufficient_evidence INTEGER NOT NULL DEFAULT 0,
            warnings TEXT NOT NULL DEFAULT '[]',
            review_status TEXT NOT NULL DEFAULT 'unreviewed',
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS idempotency_keys (
            key TEXT NOT NULL,
            endpoint TEXT NOT NULL,
            request_hash TEXT NOT NULL,
            response_json TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'completed',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (key, endpoint)
        );
        CREATE TABLE IF NOT EXISTS worker_leases (
            name TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            heartbeat_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            type TEXT NOT NULL,
            analysis_id TEXT,
            question_id TEXT,
            payload_json TEXT NOT NULL DEFAULT '{}',
            dedupe_key TEXT,
            worker_id TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            stage TEXT NOT NULL DEFAULT 'queued',
            progress TEXT NOT NULL DEFAULT '{}',
            attempt INTEGER NOT NULL DEFAULT 1,
            error TEXT,
            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(analysis_id) REFERENCES analyses(id)
        );
        CREATE TABLE IF NOT EXISTS feedback (
            id TEXT PRIMARY KEY,
            target_type TEXT NOT NULL,
            target_id TEXT NOT NULL,
            action TEXT NOT NULL,
            corrected_value TEXT,
            comment TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'completed',
            author_id TEXT,
            target_revision INTEGER,
            snapshot_json TEXT
        );
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'member',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS api_tokens (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            token_hash TEXT NOT NULL UNIQUE,
            token_prefix TEXT NOT NULL,
            created_at TEXT NOT NULL,
            revoked_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS media_access_tickets (
            id TEXT PRIMARY KEY,
            token_hash TEXT NOT NULL UNIQUE,
            user_id TEXT NOT NULL,
            asset_id TEXT,
            frame_id TEXT,
            expires_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            CHECK ((asset_id IS NOT NULL AND frame_id IS NULL) OR (asset_id IS NULL AND frame_id IS NOT NULL)),
            FOREIGN KEY(user_id) REFERENCES users(id),
            FOREIGN KEY(asset_id) REFERENCES assets(id),
            FOREIGN KEY(frame_id) REFERENCES frames(id)
        );
        CREATE INDEX IF NOT EXISTS idx_media_access_tickets_expiry
            ON media_access_tickets(expires_at);
        CREATE TABLE IF NOT EXISTS knowledge_items (
            id TEXT PRIMARY KEY,
            streamer_id TEXT,
            kind TEXT NOT NULL DEFAULT 'user_note',
            text TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT '',
            author_id TEXT,
            valid_from TEXT,
            valid_to TEXT,
            active INTEGER NOT NULL DEFAULT 1,
            revision INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(streamer_id) REFERENCES streamers(id)
        );
        CREATE TABLE IF NOT EXISTS knowledge_revisions (
            id TEXT PRIMARY KEY,
            knowledge_id TEXT NOT NULL,
            revision INTEGER NOT NULL,
            kind TEXT NOT NULL,
            text TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT '',
            author_id TEXT,
            valid_from TEXT,
            valid_to TEXT,
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            FOREIGN KEY(knowledge_id) REFERENCES knowledge_items(id)
        );
        CREATE TABLE IF NOT EXISTS knowledge_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            revision INTEGER NOT NULL DEFAULT 0
        );
        INSERT OR IGNORE INTO knowledge_state (id, revision) VALUES (1, 0);
        CREATE TABLE IF NOT EXISTS analysis_embeddings (
            analysis_id TEXT PRIMARY KEY,
            vector TEXT NOT NULL,
            text_hash TEXT NOT NULL,
            index_version TEXT NOT NULL DEFAULT 'legacy',
            model_id TEXT,
            model_revision TEXT,
            dimension INTEGER,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(analysis_id) REFERENCES analyses(id)
        );
        CREATE TABLE IF NOT EXISTS knowledge_embeddings (
            knowledge_id TEXT PRIMARY KEY,
            vector TEXT NOT NULL,
            text_hash TEXT NOT NULL,
            index_version TEXT NOT NULL DEFAULT 'legacy',
            model_id TEXT,
            model_revision TEXT,
            dimension INTEGER,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(knowledge_id) REFERENCES knowledge_items(id)
        );
        CREATE TABLE IF NOT EXISTS segments (
            id TEXT PRIMARY KEY,
            analysis_id TEXT NOT NULL,
            revision INTEGER NOT NULL DEFAULT 1,
            kind TEXT NOT NULL DEFAULT 'transcript',
            source_segment_id TEXT,
            start_sec REAL,
            end_sec REAL,
            text TEXT NOT NULL DEFAULT '',
            language TEXT,
            speaker_id TEXT,
            evidence_kind TEXT NOT NULL DEFAULT 'speech',
            review_status TEXT NOT NULL DEFAULT 'unreviewed',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(analysis_id) REFERENCES analyses(id)
        );
        CREATE TABLE IF NOT EXISTS frames (
            id TEXT PRIMARY KEY,
            analysis_id TEXT NOT NULL,
            timestamp_sec REAL NOT NULL,
            path TEXT,
            sha256 TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(analysis_id) REFERENCES analyses(id)
        );
        CREATE TABLE IF NOT EXISTS events (
            id TEXT PRIMARY KEY,
            analysis_id TEXT NOT NULL,
            revision INTEGER NOT NULL DEFAULT 1,
            category TEXT NOT NULL,
            label TEXT NOT NULL,
            start_sec REAL,
            end_sec REAL,
            score REAL,
            evidence_kind TEXT NOT NULL DEFAULT 'visual',
            review_status TEXT NOT NULL DEFAULT 'unreviewed',
            details TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(analysis_id) REFERENCES analyses(id)
        );
        CREATE TABLE IF NOT EXISTS search_chunks (
            id TEXT PRIMARY KEY,
            analysis_id TEXT,
            knowledge_id TEXT,
            text TEXT NOT NULL,
            chunk_kind TEXT NOT NULL,
            source_id TEXT,
            start_sec REAL,
            end_sec REAL,
            vector TEXT,
            index_version TEXT NOT NULL DEFAULT 'legacy',
            model_id TEXT,
            model_revision TEXT,
            dimension INTEGER,
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(analysis_id) REFERENCES analyses(id),
            FOREIGN KEY(knowledge_id) REFERENCES knowledge_items(id)
        );
        """
    )


__all__ = ["create_schema"]
