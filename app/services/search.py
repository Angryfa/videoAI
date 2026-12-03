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
    vector = vector_override if vector_override is not None else _embed(dependencies, text, settings or dependencies.model_config(), cancel_check)
    timestamp = dependencies.now_factory()
    with dependencies.db_factory() as connection:
        # Rebuilding an analysis replaces all of its evidence chunks.  Delete
        # an old aggregate vector as well, otherwise a failed rebuild could
        # make stale text searchable.
        connection.execute("DELETE FROM search_chunks WHERE analysis_id = ?", (analysis_id,))
        connection.execute("DELETE FROM analysis_embeddings WHERE analysis_id = ?", (analysis_id,))
        if vector is None:
            return False
        encoded = json.dumps(vector, separators=(",", ":"))
        connection.execute(
            "INSERT INTO analysis_embeddings (analysis_id, vector, text_hash, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(analysis_id) DO UPDATE SET vector = excluded.vector, text_hash = excluded.text_hash, updated_at = excluded.updated_at",
            (analysis_id, encoded, hashlib.sha256(text.encode("utf-8")).hexdigest(), timestamp),
        )
        # Keep the aggregate as a compatibility/fallback chunk.  Evidence
        # chunks are added by reindex_analysis below and remain lexical when
        # the embedding model is disabled.
        connection.execute(
            """INSERT INTO search_chunks
               (id, analysis_id, text, chunk_kind, source_id, vector, created_at, updated_at)
               VALUES (?, ?, ?, 'analysis', ?, ?, ?, ?)""",
            (str(uuid.uuid4()), analysis_id, text, analysis_id, encoded, timestamp, timestamp),
        )
    return True


def reindex_analysis(
    analysis_id: str,
    dependencies: SearchDependencies,
    *,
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
            "SELECT id, start_sec, end_sec, text, evidence_kind FROM segments WHERE analysis_id = ? AND text <> '' AND review_status <> 'rejected' ORDER BY start_sec",
            (analysis_id,),
        ).fetchall()
        events = connection.execute(
            "SELECT id, category, label, start_sec, end_sec, score, evidence_kind, details FROM events WHERE analysis_id = ? AND review_status <> 'rejected' ORDER BY start_sec",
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
    evidence_only = bool(evidence_override)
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
    settings = dependencies.model_config()
    all_vectors = _embed_many(dependencies, [text] + [chunk["text"] for chunk in chunks], settings, cancel_check)
    indexed = store_analysis_embedding(
        analysis_id, text, settings, dependencies, cancel_check=cancel_check,
        vector_override=all_vectors[0] if all_vectors else None,
    )
    if all_vectors:
        for chunk, vector in zip(chunks, all_vectors[1:]):
            chunk["vector"] = json.dumps(vector, separators=(",", ":"))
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
                    vector, active, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)""",
                (str(uuid.uuid4()), analysis_id, chunk["text"], chunk["chunk_kind"],
                 chunk["source_id"], chunk["start_sec"], chunk["end_sec"], chunk.get("vector"), timestamp, timestamp),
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
    vector = _embed(dependencies, text, settings or dependencies.model_config(), cancel_check)
    if vector is None:
        return False
    timestamp = dependencies.now_factory()
    with dependencies.db_factory() as connection:
        encoded = json.dumps(vector, separators=(",", ":"))
        connection.execute("DELETE FROM search_chunks WHERE knowledge_id = ?", (knowledge_id,))
        connection.execute(
            """INSERT INTO knowledge_embeddings (knowledge_id, vector, text_hash, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(knowledge_id) DO UPDATE SET vector = excluded.vector,
                 text_hash = excluded.text_hash, updated_at = excluded.updated_at""",
            (knowledge_id, encoded, hashlib.sha256(text.encode("utf-8")).hexdigest(), timestamp),
        )
        connection.execute(
            """INSERT INTO search_chunks
               (id, knowledge_id, text, chunk_kind, source_id, vector, created_at, updated_at)
               VALUES (?, ?, ?, 'knowledge', ?, ?, ?, ?)""",
            (str(uuid.uuid4()), knowledge_id, text, knowledge_id, encoded, timestamp, timestamp),
        )
    return True


def cosine_similarity(left: list[float], right: list[float]) -> float:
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
    cancel_check: Optional[Callable[[], None]] = None,
) -> list[sqlite3.Row]:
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
        embedding_rows = connection.execute("SELECT analysis_id, vector FROM analysis_embeddings").fetchall()
        artifact_text: dict[str, str] = {}
        analysis_ids = [row["id"] for row in rows]
        chunk_rows: list[sqlite3.Row] = []
        if analysis_ids:
            placeholders = ",".join("?" for _ in analysis_ids)
            chunk_rows = connection.execute(
                f"SELECT analysis_id, text, chunk_kind, source_id, start_sec, end_sec, vector "
                f"FROM search_chunks WHERE analysis_id IN ({placeholders}) AND active = 1",
                analysis_ids,
            ).fetchall()
            artifact_rows = connection.execute(
                f"""SELECT analysis_id, start_sec, end_sec, text AS value, kind
                    FROM segments WHERE analysis_id IN ({placeholders}) AND text <> '' AND review_status <> 'rejected'
                    UNION ALL
                    SELECT analysis_id, start_sec, end_sec, label || ' ' || details AS value, category AS kind
                    FROM events WHERE analysis_id IN ({placeholders}) AND review_status <> 'rejected'""",
                (*analysis_ids, *analysis_ids),
            ).fetchall()
            for artifact in artifact_rows:
                start = artifact["start_sec"] if artifact["start_sec"] is not None else "?"
                end = artifact["end_sec"] if artifact["end_sec"] is not None else "?"
                artifact_text.setdefault(artifact["analysis_id"], "")
                artifact_text[artifact["analysis_id"]] += f" {artifact['kind']} {start}-{end} {artifact['value']}"
    query_vector = _embed(dependencies, question, dependencies.model_config(), cancel_check)
    semantic_scores: dict[str, float] = {}
    if query_vector and embedding_rows:
        for embedding in embedding_rows:
            try:
                semantic_scores[embedding["analysis_id"]] = cosine_similarity(
                    query_vector, json.loads(embedding["vector"])
                )
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
    if query_vector:
        for chunk in chunk_rows:
            if not chunk["vector"]:
                continue
            try:
                score = cosine_similarity(query_vector, json.loads(chunk["vector"]))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            semantic_scores[chunk["analysis_id"]] = max(
                semantic_scores.get(chunk["analysis_id"], 0.0), score
            )

    # Rank by the best matching evidence chunks first.  This prevents a
    # generic aggregate summary from outranking a segment that contains the
    # actual wording of the question.  The aggregate semantic score remains a
    # tie-breaker/fallback for paraphrases.
    lexical_scores: dict[str, int] = {}
    if terms:
        for chunk in chunk_rows:
            text = (chunk["text"] or "").lower()
            score = sum(text.count(term) for term in terms)
            if score:
                lexical_scores[chunk["analysis_id"]] = max(
                    lexical_scores.get(chunk["analysis_id"], 0), score
                )
        # Databases created before chunk indexing still have evidence in the
        # normalized tables; keep a compatible fallback for those rows.
        for row in rows:
            if row["id"] in lexical_scores:
                continue
            haystack = f"{row['title']} {row['summary']} {row['transcript']} {artifact_text.get(row['id'], '')}".lower()
            score = sum(haystack.count(term) for term in terms)
            if score:
                lexical_scores[row["id"]] = score

    if lexical_scores:
        ranked = sorted(
            (row for row in rows if row["id"] in lexical_scores),
            key=lambda row: (lexical_scores[row["id"]], semantic_scores.get(row["id"], 0.0)),
            reverse=True,
        )
        return ranked[:5]
    if semantic_scores:
        return [
            row for row in sorted(rows, key=lambda item: semantic_scores.get(item["id"], 0.0), reverse=True)
            if semantic_scores.get(row["id"], 0.0) > 0.15
        ][:5]
    return rows[:5] if not terms else []


def search_knowledge(
    question: str,
    dependencies: SearchDependencies,
    *,
    streamer_ids: Optional[list[str]] = None,
    scope_restricted: bool = False,
    recorded_from: Optional[str] = None,
    recorded_to: Optional[str] = None,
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
        embedding_rows = connection.execute("SELECT knowledge_id, vector FROM knowledge_embeddings").fetchall()
    query_vector = _embed(dependencies, question, dependencies.model_config(), cancel_check)
    if query_vector and embedding_rows:
        vectors = {row["knowledge_id"]: json.loads(row["vector"]) for row in embedding_rows}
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
    matches: list[sqlite3.Row],
    knowledge_matches: list[sqlite3.Row],
    dependencies: SearchDependencies,
) -> list[dict[str, Any]]:
    """Build structured, reviewable evidence references for a chat answer."""
    sources: list[dict[str, Any]] = []
    analysis_ids = [row["id"] for row in matches]
    evidence_by_analysis: dict[str, list[sqlite3.Row]] = {analysis_id: [] for analysis_id in analysis_ids}
    evidence_rows: list[sqlite3.Row] = []
    override_rows: list[sqlite3.Row] = []
    if analysis_ids:
        placeholders = ",".join("?" for _ in analysis_ids)
        with dependencies.db_factory() as connection:
            evidence_rows = connection.execute(
                f"""SELECT id, analysis_id, kind, start_sec, end_sec,
                           text AS excerpt, review_status, NULL AS details
                    FROM segments WHERE analysis_id IN ({placeholders}) AND text <> '' AND review_status <> 'rejected'
                    UNION ALL
                    SELECT id, analysis_id, evidence_kind AS kind, start_sec, end_sec,
                           label AS excerpt, review_status, details
                    FROM events WHERE analysis_id IN ({placeholders}) AND review_status <> 'rejected'
                    ORDER BY analysis_id, start_sec""",
                (*analysis_ids, *analysis_ids),
            ).fetchall()
            override_rows = connection.execute(
                f"""SELECT analysis_id FROM segments
                    WHERE analysis_id IN ({placeholders}) AND review_status IN ('corrected', 'rejected')
                    UNION
                    SELECT analysis_id FROM events
                    WHERE analysis_id IN ({placeholders}) AND review_status IN ('corrected', 'rejected')""",
                (*analysis_ids, *analysis_ids),
            ).fetchall()
        overridden_analyses = {row["analysis_id"] for row in override_rows} if analysis_ids else set()
        for evidence in evidence_rows:
            evidence_by_analysis.setdefault(evidence["analysis_id"], []).append(evidence)
    for analysis in matches:
        analysis_id = analysis["id"]
        evidence = evidence_by_analysis.get(analysis_id, [])
        # Keep the aggregate summary as a source only while no lower-level
        # evidence has been corrected/rejected.  Otherwise it could cite the
        # superseded text next to the corrected segment.
        if not evidence:
            if analysis_id in overridden_analyses:
                sources.append({
                    "kind": "analysis", "asset_id": analysis["asset_id"], "analysis_id": analysis_id,
                    "title": analysis["title"],
                    "excerpt": "Подтверждённых фрагментов после исправления или отклонения нет.",
                    "review_status": "corrected",
                })
                continue
            sources.append({
                "kind": "analysis", "asset_id": analysis["asset_id"], "analysis_id": analysis_id,
                "title": analysis["title"], "excerpt": (analysis["summary"] or "")[:800],
                "review_status": "unreviewed",
            })
            continue
        if analysis_id not in overridden_analyses:
            sources.append({
                "kind": "analysis", "asset_id": analysis["asset_id"], "analysis_id": analysis_id,
                "title": analysis["title"], "excerpt": (analysis["summary"] or "")[:800],
                "review_status": "unreviewed",
            })
        for item in evidence:
            details = {}
            if item["details"]:
                try:
                    details = json.loads(item["details"])
                except (TypeError, json.JSONDecodeError):
                    details = {}
            sources.append({
                "kind": item["kind"], "asset_id": analysis["asset_id"], "analysis_id": analysis_id,
                "evidence_id": item["id"], "title": analysis["title"],
                "start_sec": item["start_sec"], "end_sec": item["end_sec"],
                "excerpt": (item["excerpt"] or "")[:800], "review_status": item["review_status"],
                "details": details,
            })
    for item in knowledge_matches:
        sources.append({
            "kind": "knowledge", "knowledge_id": item["id"], "revision": item["revision"],
            "excerpt": (item["text"] or "")[:800], "source": item["source"], "review_status": "unreviewed",
        })
    for index, source in enumerate(sources, start=1):
        source["id"] = f"S{index}"
    return sources[:50]


__all__ = [
    "SearchDependencies", "collect_question_sources", "cosine_similarity",
    "reindex_analysis", "search_context", "search_knowledge",
    "store_analysis_embedding", "store_knowledge_embedding",
]
