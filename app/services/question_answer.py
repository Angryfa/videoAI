"""Business logic for answering questions from indexed materials."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import HTTPException

from app.schemas import QuestionCreate


@dataclass(frozen=True)
class QuestionAnswerDependencies:
    db_factory: Callable[[], sqlite3.Connection]
    now_factory: Callable[[], str]
    row_dict: Callable[[sqlite3.Row], dict[str, Any]]
    idempotency_hash: Callable[[Any], str]
    cached_idempotent_response: Callable[[Optional[str], str, str], Optional[dict[str, Any]]]
    store_idempotent_response: Callable[[Optional[str], str, str, dict[str, Any]], None]
    search_context: Callable[..., list[dict[str, Any]]]
    search_knowledge: Callable[..., list[dict[str, Any]]]
    collect_question_sources: Callable[..., list[dict[str, Any]]]
    run_qwen_image_question: Callable[..., Optional[str]]
    run_qwen_question: Callable[..., Optional[str]]
    model_config: Callable[[], dict[str, Any]]


def complete_question(deps: QuestionAnswerDependencies, payload: QuestionCreate, *, question_id: Optional[str] = None, idempotency_key: Optional[str] = None) -> dict[str, Any]:
    request_hash = deps.idempotency_hash(payload.model_dump())
    cached = deps.cached_idempotent_response(idempotency_key, "/api/v1/questions", request_hash)
    if cached is not None:
        return cached
    conversation_id = payload.conversation_id or str(uuid.uuid4())
    scoped_streamers = payload.scope.streamer_ids if payload.scope else payload.streamer_ids
    scoped_assets = payload.scope.asset_ids if payload.scope else payload.asset_ids
    recorded_from = payload.scope.recorded_from if payload.scope else None
    recorded_to = payload.scope.recorded_to if payload.scope else None
    if recorded_from or recorded_to:
        try:
            parsed_from = datetime.fromisoformat(recorded_from.replace("Z", "+00:00")) if recorded_from else None
            parsed_to = datetime.fromisoformat(recorded_to.replace("Z", "+00:00")) if recorded_to else None
        except ValueError as exc:
            raise HTTPException(422, "Даты области вопроса должны быть в формате ISO 8601.") from exc
        if parsed_from and parsed_to and parsed_from > parsed_to:
            raise HTTPException(422, "recorded_from не может быть позже recorded_to.")
    if payload.mode == "knowledge" and not scoped_assets and not scoped_streamers:
        # An empty scope is only invalid when the caller explicitly supplied one.
        matches = deps.search_context(payload.question, recorded_from=recorded_from, recorded_to=recorded_to)
        knowledge_matches = deps.search_knowledge(payload.question)
    elif payload.mode == "knowledge":
        matches = deps.search_context(payload.question, streamer_ids=scoped_streamers, asset_ids=scoped_assets, recorded_from=recorded_from, recorded_to=recorded_to)
        knowledge_matches = deps.search_knowledge(payload.question, streamer_ids=scoped_streamers)
    else:
        matches = []
        knowledge_matches = []
    structured_sources = deps.collect_question_sources(matches, knowledge_matches)
    coverage = "partial" if structured_sources else "unknown"
    insufficient_evidence = not bool(structured_sources)
    warnings: list[str] = []
    if structured_sources:
        warnings.append("Ответ относится к найденным источникам; полнота всех упоминаний не подтверждена.")
    question_id = question_id or str(uuid.uuid4())
    question_lower = payload.question.casefold()
    image_assets: list[dict[str, Any]] = []
    if payload.image_asset_ids:
        placeholders = ",".join("?" for _ in payload.image_asset_ids)
        with deps.db_factory() as connection:
            image_rows = connection.execute(
                f"SELECT id, title, path, media_type FROM assets WHERE id IN ({placeholders})",
                payload.image_asset_ids,
            ).fetchall()
        if len(image_rows) != len(set(payload.image_asset_ids)) or any(not row["media_type"].startswith("image/") for row in image_rows):
            raise HTTPException(422, "image_asset_ids должны ссылаться только на загруженные изображения.")
        image_assets = [deps.row_dict(row) for row in image_rows if Path(row["path"]).is_file()]
        if len(image_assets) != len(image_rows):
            raise HTTPException(404, "Файл изображения недоступен.")
    asks_video_count = (
        bool(re.search(r"\bсколько\b|\bколичеств\w*|\bчисл(?:о|а|ом|ами|у|е)?\b", question_lower))
        and any(word in question_lower for word in ("видео", "материал", "файл", "загруз"))
    )
    if image_assets:
        generated_answer = deps.run_qwen_image_question([item["path"] for item in image_assets], payload.question, settings=deps.model_config())
        answer = generated_answer or "Не удалось получить ответ модели по выбранным изображениям."
        source_ids = [item["id"] for item in image_assets]
        structured_sources = [{"type": "asset", "asset_id": item["id"], "title": item["title"]} for item in image_assets]
        coverage = "complete" if generated_answer else "unknown"
        insufficient_evidence = not bool(generated_answer)
        warnings = [] if generated_answer else ["Модель не вернула ответ по изображениям."]
    elif payload.mode == "general":
        generated_answer = deps.run_qwen_question(payload.question, "Режим general: отвечай только по текущему запросу и не выдавай архивные сведения за найденные материалы.", settings=deps.model_config())
        answer = generated_answer or "Не удалось получить ответ от модели."
        source_ids = []
        structured_sources = []
        coverage = "unknown"
        insufficient_evidence = False
        warnings = []
    elif asks_video_count:
        with deps.db_factory() as connection:
            count_conditions = []
            count_params: list[Any] = []
            if scoped_assets:
                count_conditions.append("id IN (" + ",".join("?" for _ in scoped_assets) + ")")
                count_params.extend(scoped_assets)
            if scoped_streamers:
                count_conditions.append("streamer_id IN (" + ",".join("?" for _ in scoped_streamers) + ")")
                count_params.extend(scoped_streamers)
            if recorded_from:
                count_conditions.append("recorded_at >= ?")
                count_params.append(recorded_from)
            if recorded_to:
                count_conditions.append("recorded_at <= ?")
                count_params.append(recorded_to)
            count_where = " WHERE " + " AND ".join(count_conditions) if count_conditions else ""
            video_count = connection.execute("SELECT COUNT(*) FROM assets" + count_where, count_params).fetchone()[0]
        system_context = f"Системная информация базы знаний: всего загружено видео и материалов — {video_count}."
        generated_answer = deps.run_qwen_question(payload.question, system_context, settings=deps.model_config())
        answer = (
            f"Ответ по базе знаний:\n\n{generated_answer}"
            if generated_answer
            else f"По данным базы загружено видео: {video_count}."
        )
        source_ids = []
        structured_sources = []
        coverage = "complete"
        insufficient_evidence = False
        warnings = []
    elif matches or knowledge_matches:
        analysis_snippets = []
        for row in matches:
            block = f"Источник: {row['title']}\n\n{row['summary']}"
            transcript = (row["transcript"] or "").strip()
            if transcript.casefold().strip(" .!?…") in {"продолжение следует", "продолжение следует..."}:
                transcript = ""
            if transcript:
                block += f"\n\nТранскрипция речи:\n{transcript}"
            try:
                events = json.loads(row["audio_events"] or "[]")
            except (TypeError, json.JSONDecodeError):
                events = []
            confident_events = [event for event in events if float(event.get("score", 0)) >= 0.30]
            if confident_events:
                event_text = ", ".join(
                    f"{event.get('label', 'звук')}"
                    + (f" {float(event['start_sec']):.1f}–{float(event['end_sec']):.1f} сек" if event.get("start_sec") is not None and event.get("end_sec") is not None else "")
                    + f" ({float(event.get('score', 0)):.0%})"
                    for event in confident_events[:5]
                )
                block += f"\n\nУверенно обнаруженные звуки: {event_text}"
            analysis_snippets.append(block)
        snippets = "\n\n---\n\n".join(analysis_snippets)
        if knowledge_matches:
            knowledge_text = "\n\n".join(f"[Пользовательское знание] {row['text']}" for row in knowledge_matches)
            snippets = f"{snippets}\n\n{knowledge_text}" if snippets else knowledge_text
        generated_answer = deps.run_qwen_question(payload.question, snippets, settings=deps.model_config())
        if generated_answer:
            answer = f"Ответ по найденным материалам:\n\n{generated_answer}"
        else:
            answer = f"Результаты по найденным материалам:\n\n{snippets}"
        source_ids = [row["asset_id"] for row in matches] + [row["id"] for row in knowledge_matches]
    else:
        if (scoped_assets or scoped_streamers) and not matches and not knowledge_matches:
            raise HTTPException(422, "EMPTY_SCOPE: в выбранной области нет доступных завершённых материалов.")
        answer = "В базе пока нет подходящих материалов."
        source_ids = []
        warnings = ["Подходящие подтверждающие источники не найдены."]
    timestamp = deps.now_factory()
    with deps.db_factory() as connection:
        if payload.conversation_id and not connection.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone():
            raise HTTPException(404, "Диалог не найден.")
        connection.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at",
            (conversation_id, payload.question[:100], timestamp, timestamp),
        )
        connection.execute(
            "INSERT INTO questions (id, conversation_id, question, answer, image_asset_ids, source_ids, sources, coverage, insufficient_evidence, warnings, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET answer = excluded.answer, image_asset_ids = excluded.image_asset_ids, source_ids = excluded.source_ids, sources = excluded.sources, coverage = excluded.coverage, insufficient_evidence = excluded.insufficient_evidence, warnings = excluded.warnings, status = excluded.status, updated_at = excluded.updated_at",
            (question_id, conversation_id, payload.question, answer, json.dumps(payload.image_asset_ids), json.dumps(source_ids), json.dumps(structured_sources, ensure_ascii=False), coverage, int(insufficient_evidence), json.dumps(warnings, ensure_ascii=False), "completed", timestamp, timestamp),
        )
    response = {"question_id": question_id, "conversation_id": conversation_id, "status": "completed", "answer": answer, "source_ids": source_ids, "sources": structured_sources, "coverage": coverage, "insufficient_evidence": insufficient_evidence, "warnings": warnings}
    deps.store_idempotent_response(idempotency_key, "/api/v1/questions", request_hash, response)
    return response
