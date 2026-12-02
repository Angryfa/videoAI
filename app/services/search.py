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
    embed: Callable[[str, dict[str, Any]], Optional[list[float]]]


def store_analysis_embedding(
    analysis_id: str,
    text: str,
    settings: Optional[dict[str, Any]],
    dependencies: SearchDependencies,
) -> bool:
    vector = dependencies.embed(text, settings or dependencies.model_config())
    if vector is None:
        return False
    timestamp = dependencies.now_factory()
    with dependencies.db_factory() as connection:
        encoded = json.dumps(vector, separators=(",", ":"))
        connection.execute("DELETE FROM search_chunks WHERE analysis_id = ?", (analysis_id,))
        connection.execute(
            "INSERT INTO analysis_embeddings (analysis_id, vector, text_hash, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(analysis_id) DO UPDATE SET vector = excluded.vector, text_hash = excluded.text_hash, updated_at = excluded.updated_at",
            (analysis_id, encoded, hashlib.sha256(text.encode("utf-8")).hexdigest(), timestamp),
        )
        connection.execute(
            """INSERT INTO search_chunks
               (id, analysis_id, text, chunk_kind, source_id, vector, created_at, updated_at)
               VALUES (?, ?, ?, 'analysis', ?, ?, ?, ?)""",
            (str(uuid.uuid4()), analysis_id, text, analysis_id, encoded, timestamp, timestamp),
        )
    return True


def reindex_analysis(analysis_id: str, dependencies: SearchDependencies) -> bool:
    """Rebuild the searchable representation from the current analysis version."""
    with dependencies.db_factory() as connection:
        connection.execute("DELETE FROM search_chunks WHERE analysis_id = ?", (analysis_id,))
    with dependencies.db_factory() as connection:
        row = connection.execute(
            """SELECT analyses.summary, analyses.structured_result, analyses.transcript,
                      analyses.audio_events, assets.title
               FROM analyses JOIN assets ON assets.id = analyses.asset_id
               WHERE analyses.id = ?""",
            (analysis_id,),
        ).fetchone()
        segments = connection.execute(
            "SELECT start_sec, end_sec, text, evidence_kind FROM segments WHERE analysis_id = ? AND text <> '' AND review_status <> 'rejected' ORDER BY start_sec",
            (analysis_id,),
        ).fetchall()
        events = connection.execute(
            "SELECT category, label, start_sec, end_sec, score, evidence_kind, details FROM events WHERE analysis_id = ? AND review_status <> 'rejected' ORDER BY start_sec",
            (analysis_id,),
        ).fetchall()
    if not row:
        return False
    parts = [row["title"] or "", row["summary"] or "", row["transcript"] or ""]
    try:
        structured = json.loads(row["structured_result"] or "{}")
    except (TypeError, json.JSONDecodeError):
        structured = {}
    if isinstance(structured, dict) and structured.get("parse_status") == "valid":
        for field, label in (("observations", "Наблюдение"), ("screen_text", "Текст на экране"),
                             ("quotes", "Цитата"), ("interpretations", "Интерпретация")):
            for item in structured.get(field, []):
                if isinstance(item, dict):
                    text_value = item.get("text") or item.get("label")
                    if text_value:
                        parts.append(f"{label}: {text_value}")
        topics = structured.get("topics", [])
        if isinstance(topics, list):
            parts.extend(f"Тема: {topic}" for topic in topics if isinstance(topic, str) and topic.strip())
    for segment in segments:
        start = segment["start_sec"] if segment["start_sec"] is not None else "?"
        end = segment["end_sec"] if segment["end_sec"] is not None else "?"
        parts.append(f"Транскрипция {start}-{end} сек: {segment['text']}")
    for event in events:
        start = event["start_sec"] if event["start_sec"] is not None else "?"
        end = event["end_sec"] if event["end_sec"] is not None else "?"
        details = event["details"] or ""
        parts.append(f"Событие {event['category']} {event['label']} {start}-{end} сек ({event['evidence_kind']}): {details}")
    try:
        audio_events = json.loads(row["audio_events"] or "[]")
    except (TypeError, json.JSONDecodeError):
        audio_events = []
    if isinstance(audio_events, list):
        parts.extend(f"Звуковое событие: {item.get('label', '')}" for item in audio_events if isinstance(item, dict))
    text = "\n".join(part for part in parts if str(part).strip()).strip()
    return store_analysis_embedding(analysis_id, text, None, dependencies)


def store_knowledge_embedding(
    knowledge_id: str,
    text: str,
    settings: Optional[dict[str, Any]],
    dependencies: SearchDependencies,
) -> bool:
    """Index one user fact/note for semantic and source-aware retrieval."""
    vector = dependencies.embed(text, settings or dependencies.model_config())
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
        if analysis_ids:
            placeholders = ",".join("?" for _ in analysis_ids)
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
    query_vector = dependencies.embed(question, dependencies.model_config())
    if query_vector and embedding_rows:
        vectors = {row["analysis_id"]: json.loads(row["vector"]) for row in embedding_rows}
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
        haystack = f"{row['title']} {row['summary']} {row['transcript']} {artifact_text.get(row['id'], '')}".lower()
        score = sum(haystack.count(term) for term in terms)
        if score:
            scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in scored[:5]]


def search_knowledge(
    question: str,
    dependencies: SearchDependencies,
    *,
    streamer_ids: Optional[list[str]] = None,
) -> list[sqlite3.Row]:
    terms = [term.lower() for term in re.findall(r"[\wА-Яа-яЁё-]{3,}", question)]
    with dependencies.db_factory() as connection:
        if streamer_ids:
            placeholders = ",".join("?" for _ in streamer_ids)
            rows = connection.execute(
                "SELECT * FROM knowledge_items WHERE active = 1 AND (streamer_id IS NULL OR streamer_id IN (" + placeholders + ")) ORDER BY updated_at DESC",
                streamer_ids,
            ).fetchall()
        else:
            rows = connection.execute("SELECT * FROM knowledge_items WHERE active = 1 ORDER BY updated_at DESC").fetchall()
        embedding_rows = connection.execute("SELECT knowledge_id, vector FROM knowledge_embeddings").fetchall()
    query_vector = dependencies.embed(question, dependencies.model_config())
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
                    FROM events WHERE analysis_id IN ({placeholders})
                    ORDER BY analysis_id, start_sec""",
                (*analysis_ids, *analysis_ids),
            ).fetchall()
        for evidence in evidence_rows:
            evidence_by_analysis.setdefault(evidence["analysis_id"], []).append(evidence)
    for analysis in matches:
        analysis_id = analysis["id"]
        evidence = evidence_by_analysis.get(analysis_id, [])
        if not evidence:
            sources.append({
                "kind": "analysis", "asset_id": analysis["asset_id"], "analysis_id": analysis_id,
                "title": analysis["title"], "excerpt": (analysis["summary"] or "")[:800],
                "review_status": "unreviewed",
            })
            continue
        for item in evidence[:20]:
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
