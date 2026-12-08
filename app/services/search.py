"""Semantic indexing and source-aware retrieval for analyses and notes."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class SearchDependencies:
    """Application services needed by the search/indexing layer."""

    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    model_config: Callable[[], dict[str, Any]]
    embed: Callable[..., Optional[list[float]]]
    embed_many: Optional[Callable[..., Optional[list[list[float]]]]] = None


def _embedding_index_version(settings: dict[str, Any]) -> str:
    """Return the configured vector contract identifier.

    Falling back to the model name keeps older configuration files safe: a
    model switch still creates a different namespace even without an explicit
    manual version bump.
    """
    return str(settings.get("embedding_index_version") or settings.get("embedding_model") or "default")


def _embedding_model_id(settings: dict[str, Any]) -> str:
    return str(settings.get("embedding_model") or "default")


def _embedding_model_revision(settings: dict[str, Any]) -> str:
    """Return the pinned weights revision for the active embedding model."""
    return str(settings.get("embedding_model_revision") or "unverified")


def _embedding_dimension(settings: dict[str, Any]) -> int:
    """Return the fixed vector dimension for the configured embedding model."""
    try:
        value = int(settings.get("embedding_dimension", 1024))
    except (TypeError, ValueError):
        value = 1024
    return value if value > 0 else 1024


def _valid_vector(value: Any, settings: dict[str, Any]) -> bool:
    expected = _embedding_dimension(settings)
    if not isinstance(value, list) or len(value) != expected:
        return False
    try:
        return all(math.isfinite(float(item)) for item in value)
    except (TypeError, ValueError):
        return False


def _embed(
    dependencies: SearchDependencies,
    text: str,
    settings: dict[str, Any],
    cancel_check: Optional[Callable[[], None]],
) -> Optional[list[float]]:
    if cancel_check is None:
        return dependencies.embed(text, settings)
    return dependencies.embed(text, settings, cancel_check=cancel_check)


def _embed_many(
    dependencies: SearchDependencies,
    texts: list[str],
    settings: dict[str, Any],
    cancel_check: Optional[Callable[[], None]],
) -> Optional[list[list[float]]]:
    if not texts:
        return []
    if dependencies.embed_many is not None:
        if cancel_check is None:
            return dependencies.embed_many(texts, settings)
        return dependencies.embed_many(texts, settings, cancel_check=cancel_check)
    vectors: list[list[float]] = []
    for text in texts:
        vector = _embed(dependencies, text, settings, cancel_check)
        if vector is None:
            return None
        vectors.append(vector)
    return vectors


def store_analysis_embedding(
    analysis_id: str,
    text: str,
    settings: Optional[dict[str, Any]],
    dependencies: SearchDependencies,
    *,
    cancel_check: Optional[Callable[[], None]] = None,
    vector_override: Optional[list[float]] = None,
) -> bool:
    effective_settings = settings or dependencies.model_config()
    index_version = _embedding_index_version(effective_settings)
    model_id = _embedding_model_id(effective_settings)
    model_revision = _embedding_model_revision(effective_settings)
    vector = vector_override if vector_override is not None else _embed(dependencies, text, effective_settings, cancel_check)
    timestamp = dependencies.now_factory()
    with dependencies.db_factory() as connection:
        # Rebuilding an analysis replaces all of its evidence chunks.  Delete
        # an old aggregate vector as well, otherwise a failed rebuild could
        # make stale text searchable.
        connection.execute("DELETE FROM search_chunks WHERE analysis_id = ?", (analysis_id,))
        connection.execute("DELETE FROM analysis_embeddings WHERE analysis_id = ?", (analysis_id,))
        if vector is None or not _valid_vector(vector, effective_settings):
            return False
        encoded = json.dumps(vector, separators=(",", ":"))
        connection.execute(
            "INSERT INTO analysis_embeddings (analysis_id, vector, text_hash, index_version, model_id, model_revision, dimension, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(analysis_id) DO UPDATE SET vector = excluded.vector, text_hash = excluded.text_hash, index_version = excluded.index_version, model_id = excluded.model_id, model_revision = excluded.model_revision, dimension = excluded.dimension, updated_at = excluded.updated_at",
            (analysis_id, encoded, hashlib.sha256(text.encode("utf-8")).hexdigest(), index_version, model_id, model_revision, len(vector), timestamp),
        )
        # Keep the aggregate as a compatibility/fallback chunk.  Evidence
        # chunks are added by reindex_analysis below and remain lexical when
        # the embedding model is disabled.
        connection.execute(
            """INSERT INTO search_chunks
               (id, analysis_id, text, chunk_kind, source_id, vector, index_version, model_id, model_revision, dimension, created_at, updated_at)
               VALUES (?, ?, ?, 'analysis', ?, ?, ?, ?, ?, ?, ?, ?)""",
            (str(uuid.uuid4()), analysis_id, text, analysis_id, encoded, index_version, model_id, model_revision, len(vector), timestamp, timestamp),
        )
    return True


def reindex_analysis(
    analysis_id: str,
    dependencies: SearchDependencies,
    *,
    settings: Optional[dict[str, Any]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> bool:
    """Rebuild the searchable representation from the current analysis version."""
    with dependencies.db_factory() as connection:
        row = connection.execute(
            """SELECT analyses.summary, analyses.structured_result, analyses.transcript,
                      analyses.audio_events, analyses.review_status, assets.title
               FROM analyses JOIN assets ON assets.id = analyses.asset_id
               WHERE analyses.id = ?""",
            (analysis_id,),
        ).fetchone()
        segments = connection.execute(
            "SELECT id, start_sec, end_sec, text, evidence_kind FROM segments WHERE analysis_id = ? AND text <> '' AND review_status NOT IN ('rejected', 'superseded') ORDER BY start_sec",
            (analysis_id,),
        ).fetchall()
        events = connection.execute(
            "SELECT id, category, label, start_sec, end_sec, score, evidence_kind, details FROM events WHERE analysis_id = ? AND review_status NOT IN ('rejected', 'superseded') ORDER BY start_sec",
            (analysis_id,),
        ).fetchall()
        evidence_override = connection.execute(
            """SELECT 1 FROM segments WHERE analysis_id = ? AND review_status IN ('corrected', 'rejected')
               UNION ALL
               SELECT 1 FROM events WHERE analysis_id = ? AND review_status IN ('corrected', 'rejected')
               LIMIT 1""",
            (analysis_id, analysis_id),
        ).fetchone()
    if not row:
        return False
    # Once a segment/event has been corrected or rejected, the aggregate
    # summary/transcript may contain the superseded claim.  Rebuild the index
    # from active evidence only until a fresh model result is explicitly saved.
    # A corrected aggregate is itself the current editorial fact. Do not
    # re-index the pre-correction structured summary/topics alongside it;
    # concrete transcript/event evidence remains available as provenance.
    evidence_only = bool(evidence_override) or row["review_status"] == "corrected"
    parts = [row["title"] or ""]
    chunks: list[dict[str, Any]] = []

    def add_chunk(text_value: Any, kind: str, source_id: Optional[str] = None,
                  start_sec: Optional[float] = None, end_sec: Optional[float] = None) -> None:
        text_value = str(text_value or "").strip()
        if text_value:
            chunks.append({
                "text": text_value, "chunk_kind": kind, "source_id": source_id,
                "start_sec": start_sec, "end_sec": end_sec,
            })

    add_chunk(row["title"], "title", analysis_id)
    if evidence_only and row["review_status"] == "corrected":
        # A user correction of the aggregate result is a searchable,
        # provenance-bearing fact.  Keep it separate from the original
        # model summary so it can replace that claim without reintroducing
        # superseded evidence.
        parts.append(row["summary"] or "")
        add_chunk(row["summary"], "analysis_correction", analysis_id)
    if not evidence_only:
        parts.extend([row["summary"] or "", row["transcript"] or ""])
        add_chunk(row["summary"], "summary", analysis_id)
        add_chunk(row["transcript"], "transcript", analysis_id)
    try:
        structured = json.loads(row["structured_result"] or "{}")
    except (TypeError, json.JSONDecodeError):
        structured = {}
    if not evidence_only and isinstance(structured, dict) and structured.get("parse_status") == "valid":
        for field, label in (("observations", "Наблюдение"), ("screen_text", "Текст на экране"),
                             ("quotes", "Цитата"), ("interpretations", "Интерпретация")):
            for item in structured.get(field, []):
                if isinstance(item, dict):
                    text_value = item.get("text") or item.get("label")
                    if text_value:
                        parts.append(f"{label}: {text_value}")
                        add_chunk(f"{label}: {text_value}", field, analysis_id)
        topics = structured.get("topics", [])
        if isinstance(topics, list):
            parts.extend(f"Тема: {topic}" for topic in topics if isinstance(topic, str) and topic.strip())
            for topic in topics:
                if isinstance(topic, str) and topic.strip():
                    add_chunk(f"Тема: {topic}", "topic", analysis_id)
    for segment in segments:
        start = segment["start_sec"] if segment["start_sec"] is not None else "?"
        end = segment["end_sec"] if segment["end_sec"] is not None else "?"
        parts.append(f"Транскрипция {start}-{end} сек: {segment['text']}")
        add_chunk(f"Транскрипция {start}-{end} сек: {segment['text']}", "segment", segment["id"] if "id" in segment.keys() else None, segment["start_sec"], segment["end_sec"])
    for event in events:
        start = event["start_sec"] if event["start_sec"] is not None else "?"
        end = event["end_sec"] if event["end_sec"] is not None else "?"
        details = event["details"] or ""
        parts.append(f"Событие {event['category']} {event['label']} {start}-{end} сек ({event['evidence_kind']}): {details}")
        add_chunk(f"Событие {event['category']} {event['label']} {start}-{end} сек ({event['evidence_kind']}): {details}", "event", event["id"] if "id" in event.keys() else None, event["start_sec"], event["end_sec"])
    try:
        audio_events = json.loads(row["audio_events"] or "[]")
    except (TypeError, json.JSONDecodeError):
        audio_events = []
    if not evidence_only and isinstance(audio_events, list):
        for item in audio_events:
            if isinstance(item, dict):
                text_value = f"Звуковое событие: {item.get('label', '')}"
                parts.append(text_value)
                add_chunk(text_value, "audio", analysis_id)
    text = "\n".join(part for part in parts if str(part).strip()).strip()
    if cancel_check:
        cancel_check()
    effective_settings = settings or dependencies.model_config()
    all_vectors = _embed_many(dependencies, [text] + [chunk["text"] for chunk in chunks], effective_settings, cancel_check)
    indexed = store_analysis_embedding(
        analysis_id, text, effective_settings, dependencies, cancel_check=cancel_check,
        vector_override=all_vectors[0] if all_vectors else None,
    )
    if all_vectors and all(_valid_vector(vector, effective_settings) for vector in all_vectors):
        for chunk, vector in zip(chunks, all_vectors[1:]):
            chunk["vector"] = json.dumps(vector, separators=(",", ":"))
    elif all_vectors:
        # Never persist a partially valid index: one malformed vector would
        # otherwise leave lexical chunks carrying an incompatible dimension.
        all_vectors = None
    timestamp = dependencies.now_factory()
    with dependencies.db_factory() as connection:
        # store_analysis_embedding already cleared the old chunks.  Store
        # each current evidence fragment separately so lexical retrieval can
        # identify the exact supporting material instead of matching only a
        # giant aggregate summary.
        for chunk in chunks:
            connection.execute(
                """INSERT INTO search_chunks
                   (id, analysis_id, text, chunk_kind, source_id, start_sec, end_sec,
                   vector, index_version, model_id, model_revision, dimension, active, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)""",
                (str(uuid.uuid4()), analysis_id, chunk["text"], chunk["chunk_kind"],
                 chunk["source_id"], chunk["start_sec"], chunk["end_sec"], chunk.get("vector"),
                 _embedding_index_version(effective_settings), _embedding_model_id(effective_settings),
                 _embedding_model_revision(effective_settings),
                 (len(json.loads(chunk["vector"])) if chunk.get("vector") else None), timestamp, timestamp),
            )
    return indexed


def store_knowledge_embedding(
    knowledge_id: str,
    text: str,
    settings: Optional[dict[str, Any]],
    dependencies: SearchDependencies,
    *,
    cancel_check: Optional[Callable[[], None]] = None,
) -> bool:
    """Index one user fact/note for semantic and source-aware retrieval."""
    effective_settings = settings or dependencies.model_config()
    index_version = _embedding_index_version(effective_settings)
    model_id = _embedding_model_id(effective_settings)
    model_revision = _embedding_model_revision(effective_settings)
    vector = _embed(dependencies, text, effective_settings, cancel_check)
    if vector is None or not _valid_vector(vector, effective_settings):
        return False
    timestamp = dependencies.now_factory()
    with dependencies.db_factory() as connection:
        encoded = json.dumps(vector, separators=(",", ":"))
        connection.execute("DELETE FROM search_chunks WHERE knowledge_id = ?", (knowledge_id,))
        connection.execute(
            """INSERT INTO knowledge_embeddings (knowledge_id, vector, text_hash, index_version, model_id, model_revision, dimension, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(knowledge_id) DO UPDATE SET vector = excluded.vector,
                 text_hash = excluded.text_hash, index_version = excluded.index_version,
                 model_id = excluded.model_id, model_revision = excluded.model_revision,
                 dimension = excluded.dimension, updated_at = excluded.updated_at""",
            (knowledge_id, encoded, hashlib.sha256(text.encode("utf-8")).hexdigest(), index_version, model_id, model_revision, len(vector), timestamp),
        )
        connection.execute(
            """INSERT INTO search_chunks
               (id, knowledge_id, text, chunk_kind, source_id, vector, index_version, model_id, model_revision, dimension, created_at, updated_at)
               VALUES (?, ?, ?, 'knowledge', ?, ?, ?, ?, ?, ?, ?, ?)""",
            (str(uuid.uuid4()), knowledge_id, text, knowledge_id, encoded, index_version, model_id, model_revision, len(vector), timestamp, timestamp),
        )
    return True


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0


def search_context(
    question: str,
    dependencies: SearchDependencies,
    *,
    streamer_ids: Optional[list[str]] = None,
    asset_ids: Optional[list[str]] = None,
    recorded_from: Optional[str] = None,
    recorded_to: Optional[str] = None,
    full_scope: bool = False,
    cancel_check: Optional[Callable[[], None]] = None,
) -> list[sqlite3.Row | dict[str, Any]]:
    terms = [term.lower() for term in re.findall(r"[\wА-Яа-яЁё-]{3,}", question)]
    with dependencies.db_factory() as connection:
        conditions = [
            "analyses.status = 'completed'",
            "COALESCE(analyses.review_status, 'unreviewed') <> 'rejected'",
            "analyses.id = (SELECT latest.id FROM analyses latest WHERE latest.asset_id = analyses.asset_id AND latest.status = 'completed' AND COALESCE(latest.review_status, 'unreviewed') <> 'rejected' ORDER BY latest.created_at DESC, latest.id DESC LIMIT 1)",
        ]
        params: list[Any] = []
        if streamer_ids:
            conditions.append("assets.streamer_id IN (" + ",".join("?" for _ in streamer_ids) + ")")
            params.extend(streamer_ids)
        if asset_ids:
            conditions.append("assets.id IN (" + ",".join("?" for _ in asset_ids) + ")")
            params.extend(asset_ids)
        if recorded_from:
            conditions.append("assets.recorded_at >= ?")
            params.append(recorded_from)
        if recorded_to:
            conditions.append("assets.recorded_at <= ?")
            params.append(recorded_to)
        rows = connection.execute(
            """SELECT analyses.*, assets.title, assets.filename, assets.id AS asset_id
               FROM analyses JOIN assets ON assets.id = analyses.asset_id
               WHERE """ + " AND ".join(conditions) + " ORDER BY analyses.created_at DESC",
            params,
        ).fetchall()
        embedding_version = _embedding_index_version(dependencies.model_config())
        embedding_rows = connection.execute(
            "SELECT analysis_id, vector, model_id, model_revision, dimension FROM analysis_embeddings WHERE index_version = ? AND model_id = ? AND model_revision = ?",
            (embedding_version, _embedding_model_id(dependencies.model_config()), _embedding_model_revision(dependencies.model_config())),
        ).fetchall()
        artifact_text: dict[str, str] = {}
        corrected_analysis_ids: set[str] = set()
        analysis_ids = [row["id"] for row in rows]
        chunk_rows: list[sqlite3.Row] = []
        if analysis_ids:
            placeholders = ",".join("?" for _ in analysis_ids)
            chunk_rows = connection.execute(
                f"SELECT analysis_id, text, chunk_kind, source_id, start_sec, end_sec, vector, index_version, model_id, model_revision, dimension "
                f"FROM search_chunks WHERE analysis_id IN ({placeholders}) AND active = 1",
                analysis_ids,
            ).fetchall()
            artifact_rows = connection.execute(
                f"""SELECT analysis_id, start_sec, end_sec, text AS value, kind
                    FROM segments WHERE analysis_id IN ({placeholders}) AND text <> '' AND review_status NOT IN ('rejected', 'superseded')
                    UNION ALL
                    SELECT analysis_id, start_sec, end_sec, label || ' ' || details AS value, category AS kind
                    FROM events WHERE analysis_id IN ({placeholders}) AND review_status NOT IN ('rejected', 'superseded')""",
                (*analysis_ids, *analysis_ids),
            ).fetchall()
            corrected_rows = connection.execute(
                f"""SELECT DISTINCT analysis_id FROM segments
                    WHERE analysis_id IN ({placeholders}) AND review_status IN ('corrected', 'rejected', 'superseded')
                    UNION SELECT DISTINCT analysis_id FROM events
                    WHERE analysis_id IN ({placeholders}) AND review_status IN ('corrected', 'rejected', 'superseded')""",
                (*analysis_ids, *analysis_ids),
            ).fetchall()
            corrected_analysis_ids = {str(item["analysis_id"]) for item in corrected_rows}
            # Feedback removes the old aggregate/chunk index in the same
            # transaction that queues reindexing.  Do not disable semantic
            # retrieval for the whole analysis after the fresh evidence index
            # is rebuilt; corrected segments/events must remain searchable.
            for artifact in artifact_rows:
                start = artifact["start_sec"] if artifact["start_sec"] is not None else "?"
                end = artifact["end_sec"] if artifact["end_sec"] is not None else "?"
                artifact_text.setdefault(artifact["analysis_id"], "")
                artifact_text[artifact["analysis_id"]] += f" {artifact['kind']} {start}-{end} {artifact['value']}"
    query_settings = dependencies.model_config()
    query_vector = _embed(dependencies, question, query_settings, cancel_check)
    if query_vector is not None and not _valid_vector(query_vector, query_settings):
        # A query produced under a different embedding contract must not be
        # compared with the active index.  Lexical retrieval remains available.
        query_vector = None
    semantic_scores: dict[str, float] = {}
    semantic_source_ids: dict[str, list[tuple[float, str]]] = {}
    if query_vector and embedding_rows:
        for embedding in embedding_rows:
            try:
                vector = json.loads(embedding["vector"])
                if not _valid_vector(vector, query_settings):
                    continue
                if embedding["dimension"] is not None and int(embedding["dimension"]) != len(vector):
                    continue
                if embedding["model_id"] != _embedding_model_id(dependencies.model_config()) or embedding["model_revision"] != _embedding_model_revision(dependencies.model_config()):
                    continue
                semantic_scores[embedding["analysis_id"]] = cosine_similarity(query_vector, vector)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
    current_embedding_version = _embedding_index_version(dependencies.model_config())
    if query_vector:
        for chunk in chunk_rows:
            if (not chunk["vector"] or chunk["index_version"] != current_embedding_version
                    or chunk["model_id"] != _embedding_model_id(dependencies.model_config())
                    or chunk["model_revision"] != _embedding_model_revision(dependencies.model_config())):
                continue
            try:
                vector = json.loads(chunk["vector"])
                if not _valid_vector(vector, query_settings):
                    continue
                if chunk["dimension"] is not None and int(chunk["dimension"]) != len(vector):
                    continue
                score = cosine_similarity(query_vector, vector)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            analysis_id = chunk["analysis_id"]
            semantic_scores[analysis_id] = max(
                semantic_scores.get(analysis_id, 0.0), score
            )
            source_id = chunk["source_id"]
            if source_id:
                semantic_source_ids.setdefault(analysis_id, []).append((score, str(source_id)))

    # Rank by the best matching evidence chunks first.  This prevents a
    # generic aggregate summary from outranking a segment that contains the
    # actual wording of the question.  The aggregate semantic score remains a
    # tie-breaker/fallback for paraphrases.
    lexical_scores: dict[str, int] = {}
    lexical_source_ids: dict[str, list[tuple[int, str]]] = {}
    if terms:
        for chunk in chunk_rows:
            text = (chunk["text"] or "").lower()
            score = sum(text.count(term) for term in terms)
            if score:
                analysis_id = chunk["analysis_id"]
                lexical_scores[analysis_id] = max(
                    lexical_scores.get(analysis_id, 0), score
                )
                source_id = chunk["source_id"]
                if source_id:
                    lexical_source_ids.setdefault(analysis_id, []).append((score, str(source_id)))
        # Databases created before chunk indexing still have evidence in the
        # normalized tables; keep a compatible fallback for those rows.
        for row in rows:
            if row["id"] in lexical_scores:
                continue
            if row["id"] in corrected_analysis_ids:
                # Once normalized evidence has been corrected/rejected, the
                # old aggregate summary/transcript is no longer authoritative.
                haystack = f"{row['title']} {artifact_text.get(row['id'], '')}".lower()
            else:
                haystack = f"{row['title']} {row['summary']} {row['transcript']} {artifact_text.get(row['id'], '')}".lower()
            score = sum(haystack.count(term) for term in terms)
            if score:
                lexical_scores[row["id"]] = score

    source_ids_by_analysis: dict[str, list[tuple[float, str]]] = {}
    for analysis_id in set(semantic_source_ids) | set(lexical_source_ids):
        candidates = [
            *[(float(score), source_id) for score, source_id in semantic_source_ids.get(analysis_id, [])],
            *[(float(score), source_id) for score, source_id in lexical_source_ids.get(analysis_id, [])],
        ]
        # A source ID is the bridge from retrieval to the answer prompt. Keep
        # the best score for each immutable chunk/evidence ID and expose it to
        # the collector without changing the public analysis row shape.
        best: dict[str, float] = {}
        for score, source_id in candidates:
            best[source_id] = max(best.get(source_id, 0.0), score)
        source_ids_by_analysis[analysis_id] = sorted(
            ((score, source_id) for source_id, score in best.items()),
            key=lambda item: (-item[0], item[1]),
        )

    def attach_source_ids(values: list[sqlite3.Row]) -> list[sqlite3.Row | dict[str, Any]]:
        attached: list[sqlite3.Row | dict[str, Any]] = []
        for value in values:
            retrieval = [source_id for _, source_id in source_ids_by_analysis.get(value["id"], [])]
            if retrieval:
                item = dict(value)
                item["_retrieval_source_ids"] = retrieval
                attached.append(item)
            else:
                attached.append(value)
        return attached

    if full_scope:
        # Aggregate questions (for example "сравни все видео") must not be
        # reduced to the top five matches.  Keep the latest active analysis
        # per asset, then let the question service apply its evidence/context
        # budget and expose partial coverage if that budget is exceeded.
        return attach_source_ids(rows)
    if lexical_scores:
        ranked = sorted(
            (row for row in rows if row["id"] in lexical_scores),
            key=lambda row: (lexical_scores[row["id"]], semantic_scores.get(row["id"], 0.0)),
            reverse=True,
        )
        return attach_source_ids(ranked[:5])
    if semantic_scores:
        return attach_source_ids([
            row for row in sorted(rows, key=lambda item: semantic_scores.get(item["id"], 0.0), reverse=True)
            if semantic_scores.get(row["id"], 0.0) > 0.15
        ][:5])
    return attach_source_ids(rows[:5]) if not terms else []


def search_knowledge(
    question: str,
    dependencies: SearchDependencies,
    *,
    streamer_ids: Optional[list[str]] = None,
    scope_restricted: bool = False,
    recorded_from: Optional[str] = None,
    recorded_to: Optional[str] = None,
    full_scope: bool = False,
    cancel_check: Optional[Callable[[], None]] = None,
) -> list[sqlite3.Row]:
    terms = [term.lower() for term in re.findall(r"[\wА-Яа-яЁё-]{3,}", question)]
    with dependencies.db_factory() as connection:
        conditions = ["active = 1"]
        params: list[Any] = []
        if scope_restricted and streamer_ids:
            placeholders = ",".join("?" for _ in streamer_ids)
            conditions.append("(streamer_id IS NULL OR streamer_id IN (" + placeholders + "))")
            params.extend(streamer_ids)
        elif scope_restricted:
            # An explicitly scoped asset without a streamer may still use
            # global notes, but must never fall back to another streamer's note.
            conditions.append("streamer_id IS NULL")
        if recorded_from:
            conditions.append("(valid_to IS NULL OR valid_to >= ?)")
            params.append(recorded_from)
        if recorded_to:
            conditions.append("(valid_from IS NULL OR valid_from <= ?)")
            params.append(recorded_to)
        rows = connection.execute(
            "SELECT * FROM knowledge_items WHERE " + " AND ".join(conditions) + " ORDER BY updated_at DESC",
            params,
        ).fetchall()
        embedding_version = _embedding_index_version(dependencies.model_config())
        embedding_rows = connection.execute(
            "SELECT knowledge_id, vector, model_id, model_revision, dimension FROM knowledge_embeddings WHERE index_version = ? AND model_id = ? AND model_revision = ?",
            (embedding_version, _embedding_model_id(dependencies.model_config()), _embedding_model_revision(dependencies.model_config())),
        ).fetchall()
    query_settings = dependencies.model_config()
    query_vector = _embed(dependencies, question, query_settings, cancel_check)
    if query_vector is not None and not _valid_vector(query_vector, query_settings):
        query_vector = None
    if full_scope:
        return rows
    if query_vector and embedding_rows:
        vectors = {}
        for row in embedding_rows:
            try:
                vector = json.loads(row["vector"])
                if not _valid_vector(vector, query_settings):
                    continue
                if row["dimension"] is not None and int(row["dimension"]) != len(vector):
                    continue
                if row["model_id"] != _embedding_model_id(dependencies.model_config()) or row["model_revision"] != _embedding_model_revision(dependencies.model_config()):
                    continue
                vectors[row["knowledge_id"]] = vector
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        ranked = sorted(
            ((cosine_similarity(query_vector, vectors[row["id"]]), row) for row in rows if row["id"] in vectors),
            key=lambda item: item[0], reverse=True,
        )
        semantic = [row for score, row in ranked if score > 0.15][:5]
        if semantic:
            return semantic
    if not terms:
        return rows[:5]
    scored = []
    for row in rows:
        haystack = f"{row['text']} {row['source']}".lower()
        score = sum(haystack.count(term) for term in terms)
        if score:
            scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in scored[:5]]


def collect_question_sources(
    matches: list[sqlite3.Row | dict[str, Any]],
    knowledge_matches: list[sqlite3.Row | dict[str, Any]],
    dependencies: SearchDependencies,
    *,
    max_sources: int = 50,
    question: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Build structured, reviewable evidence references for a chat answer.

    Retrieval returns analyses, while the answer needs concrete evidence
    rows.  Re-sorting those rows chronologically made a rare fact near the
    end of a long recording disappear behind the source budget.  Rank direct
    term matches first and interleave analyses so one long recording cannot
    crowd every other selected material out of the prompt.  The returned
    rows still carry their immutable segment/event IDs and timestamps.
    """
    sources: list[dict[str, Any]] = []
    analysis_ids = [row["id"] for row in matches]
    match_by_analysis_id = {str(row["id"]): row for row in matches}
    evidence_by_analysis: dict[str, list[sqlite3.Row]] = {analysis_id: [] for analysis_id in analysis_ids}
    evidence_rows: list[sqlite3.Row] = []
    if analysis_ids:
        placeholders = ",".join("?" for _ in analysis_ids)
        with dependencies.db_factory() as connection:
            try:
                evidence_rows = connection.execute(
                    f"""SELECT id, analysis_id, kind, start_sec, end_sec,
                               text AS excerpt, review_status, NULL AS details,
                               source_segment_id
                        FROM segments WHERE analysis_id IN ({placeholders}) AND text <> '' AND review_status NOT IN ('rejected', 'superseded')
                        UNION ALL
                        SELECT id, analysis_id, evidence_kind AS kind, start_sec, end_sec,
                               label AS excerpt, review_status, details,
                               NULL AS source_segment_id
                        FROM events WHERE analysis_id IN ({placeholders}) AND review_status NOT IN ('rejected', 'superseded')
                        ORDER BY analysis_id, start_sec""",
                    (*analysis_ids, *analysis_ids),
                ).fetchall()
            except sqlite3.OperationalError as exc:
                # Keep isolated integrations created before the provenance
                # migration readable while normal startup upgrades the schema.
                if "source_segment_id" not in str(exc).lower():
                    raise
                evidence_rows = connection.execute(
                    f"""SELECT id, analysis_id, kind, start_sec, end_sec,
                               text AS excerpt, review_status, NULL AS details,
                               NULL AS source_segment_id
                        FROM segments WHERE analysis_id IN ({placeholders}) AND text <> '' AND review_status NOT IN ('rejected', 'superseded')
                        UNION ALL
                        SELECT id, analysis_id, evidence_kind AS kind, start_sec, end_sec,
                               label AS excerpt, review_status, details,
                               NULL AS source_segment_id
                        FROM events WHERE analysis_id IN ({placeholders}) AND review_status NOT IN ('rejected', 'superseded')
                        ORDER BY analysis_id, start_sec""",
                    (*analysis_ids, *analysis_ids),
                ).fetchall()
        for evidence in evidence_rows:
            evidence_by_analysis.setdefault(evidence["analysis_id"], []).append(evidence)
    query_terms = [term.casefold() for term in re.findall(r"[\wА-Яа-яЁё-]{3,}", question or "")]

    def evidence_score(item: sqlite3.Row) -> int:
        if not query_terms:
            return 0
        details = item["details"] or ""
        haystack = f"{item['excerpt'] or ''} {details}".casefold()
        return sum(haystack.count(term) for term in query_terms)

    # Build one relevance-ordered queue per analysis, then consume them in a
    # round-robin.  This preserves cross-video coverage while ensuring that a
    # matching segment at 18:20 is selected before unrelated early segments.
    evidence_queues: dict[str, list[sqlite3.Row]] = {}
    for analysis_id in analysis_ids:
        chronological = sorted(
            evidence_by_analysis.get(analysis_id, []),
            key=lambda item: (
                item["start_sec"] if item["start_sec"] is not None else float("inf"),
                str(item["id"]),
            ),
        )
        if not chronological:
            evidence_queues[analysis_id] = []
            continue
        anchor_indexes = sorted({0, len(chronological) // 2, len(chronological) - 1})
        anchors = [chronological[index] for index in anchor_indexes]
        retrieval_ids: set[str] = set()
        retrieval_order: list[str] = []
        match = match_by_analysis_id.get(str(analysis_id))
        if match is not None:
            try:
                retrieval_order = [str(value) for value in (match["_retrieval_source_ids"] or [])]
                retrieval_ids = set(retrieval_order)
            except (KeyError, IndexError, TypeError):
                retrieval_ids = set()
        relevant = sorted(
            [item for item in chronological if evidence_score(item) > 0],
            key=lambda item: (-evidence_score(item), item["start_sec"] if item["start_sec"] is not None else float("inf"), str(item["id"])),
        )
        retrieval_indexes = {
            index for index, item in enumerate(chronological)
            if item["id"] in retrieval_ids
        }
        neighbor_indexes = {
            neighbor
            for index in retrieval_indexes
            for neighbor in (index - 1, index, index + 1)
            if 0 <= neighbor < len(chronological)
        }
        exact_hits = [
            item for source_id in retrieval_order
            for item in chronological if item["id"] == source_id
        ]
        exact_ids = {item["id"] for item in exact_hits}
        neighboring_items = [
            chronological[index] for index in sorted(neighbor_indexes)
            if chronological[index]["id"] not in exact_ids
        ]
        retrieval_hits = exact_hits + neighboring_items
        if relevant or retrieval_hits:
            # Keep the query hits first, but reserve a few positions for the
            # beginning/middle/end of every selected recording. This makes a
            # broad question auditable without letting a 20-minute recording
            # consume the entire source budget.
            relevant = relevant[:12]
            priority_base = retrieval_hits + [item for item in relevant if item["id"] not in {row["id"] for row in retrieval_hits}]
            priority_base = priority_base[:12]
            priority = priority_base + [item for item in anchors if item["id"] not in {row["id"] for row in priority_base}]
        else:
            priority = anchors
        priority_ids = {item["id"] for item in priority}
        evidence_queues[analysis_id] = priority + [
            item for item in chronological if item["id"] not in priority_ids
        ]
    ordered_evidence: list[sqlite3.Row] = []
    while any(evidence_queues.values()):
        for analysis_id in analysis_ids:
            queue = evidence_queues.get(analysis_id, [])
            if queue:
                ordered_evidence.append(queue.pop(0))
    evidence_by_analysis = {analysis_id: [] for analysis_id in analysis_ids}
    for evidence in ordered_evidence:
        evidence_by_analysis.setdefault(evidence["analysis_id"], []).append(evidence)
    analysis_sources: dict[str, list[dict[str, Any]]] = {}
    for analysis in matches:
        analysis_id = analysis["id"]
        evidence = evidence_by_analysis.get(analysis_id, [])
        current_sources: list[dict[str, Any]] = []
        if analysis["review_status"] == "corrected" and analysis["summary"]:
            # A corrected aggregate is the current editorial decision. Put it
            # before the raw evidence so it cannot be pushed out of a bounded
            # source budget for a long recording.
            current_sources.append({
                "kind": "analysis_correction", "asset_id": analysis["asset_id"],
                "analysis_id": analysis_id, "evidence_id": analysis_id,
                "title": analysis["title"], "revision": analysis["revision"],
                "start_sec": None, "end_sec": None,
                "excerpt": analysis["summary"][:800],
                "review_status": analysis["review_status"], "details": {},
            })
        # An aggregate summary is searchable, but it is not an evidence item:
        # it has no stable interval or source kind and may contain a claim that
        # was later corrected.  Only expose concrete transcript/visual/audio
        # evidence as a citation.  If no such evidence exists, the caller must
        # report insufficient evidence instead of citing the summary itself.
        for item in evidence:
            details = {}
            if item["details"]:
                try:
                    details = json.loads(item["details"])
                except (TypeError, json.JSONDecodeError):
                    details = {}
            current_sources.append({
                "kind": item["kind"], "asset_id": analysis["asset_id"], "analysis_id": analysis_id,
                "evidence_id": item["id"], "title": analysis["title"],
                "start_sec": item["start_sec"], "end_sec": item["end_sec"],
                "excerpt": (item["excerpt"] or "")[:800], "review_status": item["review_status"],
                "details": details,
                "source_segment_id": item["source_segment_id"],
            })
        analysis_sources[analysis_id] = current_sources
    # Retrieval already ranks both lists within the requested access scope.
    # Alternate knowledge and material evidence *before* applying the budget;
    # otherwise long videos silently evict every user-provided fact. Material
    # evidence remains round-robin across analyses, as above.
    material_sources: list[dict[str, Any]] = []
    while any(analysis_sources.values()):
        for analysis in matches:
            queue = analysis_sources.get(analysis["id"], [])
            if queue:
                material_sources.append(queue.pop(0))
    knowledge_sources = [{
        "kind": "knowledge", "knowledge_id": item["id"], "revision": item["revision"],
        "excerpt": (item["text"] or "")[:800], "source": item["source"], "review_status": "unreviewed",
    } for item in knowledge_matches]
    limit = max(1, int(max_sources))
    for index in range(max(len(knowledge_sources), len(material_sources))):
        for queue in (knowledge_sources, material_sources):
            if index < len(queue) and len(sources) < limit:
                sources.append(queue[index])
        if len(sources) >= limit:
            break
    for index, source in enumerate(sources, start=1):
        source["id"] = f"S{index}"
    return sources



__all__ = [
    "SearchDependencies", "collect_question_sources", "cosine_similarity",
    "reindex_analysis", "search_context", "search_knowledge",
    "store_analysis_embedding", "store_knowledge_embedding",
]
