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
    model_config_revision: Optional[Callable[[dict[str, Any]], str]] = None


def _call_model(
    function: Callable[..., Optional[str]],
    *args: Any,
    settings: dict[str, Any],
    cancel_check: Optional[Callable[[], None]],
    mode: Optional[str] = None,
) -> Optional[str]:
    """Keep the public model callback compatible with older integrations."""
    kwargs: dict[str, Any] = {"settings": settings}
    if cancel_check is not None:
        kwargs["cancel_check"] = cancel_check
    if mode is not None:
        kwargs["mode"] = mode
    try:
        return function(*args, **kwargs)
    except TypeError as exc:
        # Test adapters and older integrations may not expose the optional
        # mode keyword yet.  Keep them usable while the bundled adapter uses
        # the richer prompt contract.
        if mode is None or "mode" not in str(exc):
            raise
        kwargs.pop("mode", None)
        return function(*args, **kwargs)


def _call_search(
    function: Callable[..., list[Any]],
    *args: Any,
    cancel_check: Optional[Callable[[], None]],
    **kwargs: Any,
) -> list[Any]:
    if cancel_check is None:
        try:
            return function(*args, **kwargs)
        except TypeError as exc:
            if "full_scope" not in str(exc):
                raise
            kwargs.pop("full_scope", None)
            return function(*args, **kwargs)
    try:
        return function(*args, cancel_check=cancel_check, **kwargs)
    except TypeError as exc:
        if "cancel_check" in str(exc):
            return function(*args, **kwargs)
        if "full_scope" not in str(exc):
            raise
        kwargs.pop("full_scope", None)
        return function(*args, cancel_check=cancel_check, **kwargs)


def _is_full_scope_question(question: str) -> bool:
    """Detect questions whose wording requires all matching materials."""
    normalized = " ".join(str(question or "").casefold().split())
    markers = (
        "во всех", "во все", "всех видео", "все видео", "все записи",
        "каждое видео", "каждой записи", "сравни", "сопоставь",
        "перечисли все", "полный список", "сколько раз", "во всех ли",
    )
    return any(marker in normalized for marker in markers)


def _is_asset_count_question(question: str) -> bool:
    """Return whether a question asks for the number of stored video assets.

    Count words also occur in perfectly valid content questions (for example,
    "сколько раз он показал жест?").  Those questions must go through the
    evidence/model path instead of being answered with the number of files in
    the database.
    """
    normalized = question.casefold()
    if not re.search(r"\bсколько\b|\bколичеств\w*\b|\bчисл(?:о|а|ом|ами|у|е)?\b", normalized):
        return False
    event_markers = (
        "сколько раз",
        "раз сказал",
        "раз произн",
        "раз сделал",
        "раз показ",
        "раз упомян",
        "жест",
        "событи",
        "фраз",
        "случа",
    )
    if any(marker in normalized for marker in event_markers):
        return False
    duration_markers = ("длится", "продолжительност", "длин", "секунд", "минут", "час", "времен")
    if any(marker in normalized for marker in duration_markers):
        return False
    asset_markers = ("видео", "видеозапис", "материал", "файл", "загруз")
    return any(marker in normalized for marker in asset_markers)


_SOURCE_REF_RE = re.compile(r"\[\s*(S\d+)\s*\]", re.IGNORECASE)


def _validate_answer_citations(
    answer: str,
    sources: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """Check model-provided source references against server-created sources.

    The model is allowed to write prose, but it cannot create a new source by
    inventing ``[S99]``.  Missing or unknown references are preserved in the
    answer for review and surfaced as warnings so clients never mistake the
    response for a fully verified citation.
    """
    if not sources:
        return "none", []
    known = {str(source.get("id")) for source in sources if source.get("id")}
    cited = {match.upper() for match in _SOURCE_REF_RE.findall(answer or "")}
    unknown = sorted(cited - known)
    if unknown:
        return "invalid", [
            "Модель сослалась на отсутствующие источники: " + ", ".join(unknown) + "."
        ]
    if not cited:
        return "missing", [
            "Ответ модели не содержит проверяемых ссылок на источники."
        ]
    return "valid", []


def _question_profile_context(
    deps: QuestionAnswerDependencies,
    profile_id: Optional[str],
    current_question_id: Optional[str] = None,
) -> tuple[str, Optional[int]]:
    if not profile_id:
        return "", None
    snapshot_revision: Optional[int] = None
    with deps.db_factory() as connection:
        question_profile = connection.execute(
            "SELECT profile_revision FROM questions WHERE id = ?",
            (current_question_id or "",),
        ).fetchone()
        if question_profile and question_profile["profile_revision"] is not None:
            snapshot_revision = int(question_profile["profile_revision"])
    with deps.db_factory() as connection:
        profile = connection.execute(
            "SELECT id, name, instructions, categories, language, topics, entities, term_dictionary, response_format, revision FROM profiles WHERE id = ?",
            (profile_id,),
        ).fetchone()
    if not profile:
        raise HTTPException(404, "Профиль анализа не найден.")
    if snapshot_revision is not None:
        with deps.db_factory() as connection:
            revision = connection.execute(
                "SELECT name, instructions, categories, language, topics, entities, term_dictionary, response_format, revision FROM profile_revisions WHERE profile_id = ? AND revision = ?",
                (profile_id, snapshot_revision),
            ).fetchone()
        if not revision:
            raise HTTPException(409, "Зафиксированная версия профиля для вопроса недоступна.")
        profile = revision
    try:
        categories = json.loads(profile["categories"] or "[]")
    except (TypeError, json.JSONDecodeError):
        categories = []
    if not isinstance(categories, list):
        categories = []
    lines = [
        f"Выбранный профиль анализа: {profile['name']} (ревизия {profile['revision']}).",
        f"Язык профиля: {profile['language']}.",
    ]
    if profile["instructions"]:
        lines.append(f"Правила профиля: {profile['instructions']}")
    if categories:
        lines.append("Категории профиля: " + json.dumps(categories, ensure_ascii=False))
    for field, label in (("topics", "Темы"), ("entities", "Сущности"), ("term_dictionary", "Словарь терминов")):
        try:
            value = json.loads(profile[field] or ("{}" if field == "term_dictionary" else "[]"))
        except (TypeError, json.JSONDecodeError):
            value = {}
        if value:
            lines.append(f"{label}: " + json.dumps(value, ensure_ascii=False))
    if profile["response_format"]:
        lines.append(f"Формат ответа профиля: {profile['response_format']}.")
    return "\n".join(lines), int(profile["revision"])


def _conversation_context(
    deps: QuestionAnswerDependencies,
    conversation_id: Optional[str],
    current_question_id: Optional[str],
) -> str:
    if not conversation_id:
        return ""
    with deps.db_factory() as connection:
        rows = connection.execute(
            """SELECT question, answer FROM questions
               WHERE conversation_id = ? AND id <> ? AND status = 'completed'
               ORDER BY created_at DESC, id DESC LIMIT 8""",
            (conversation_id, current_question_id or ""),
        ).fetchall()
    if not rows:
        return ""
    history: list[str] = []
    for row in reversed(rows):
        previous_question = str(row["question"] or "").strip()
        previous_answer = str(row["answer"] or "").strip()
        if not previous_question:
            continue
        history.append(f"Пользователь: {previous_question}\nАссистент: {previous_answer}")
    return "История текущего диалога (используй только как контекст уточнения):\n" + "\n\n".join(history)


def complete_question(
    deps: QuestionAnswerDependencies,
    payload: QuestionCreate,
    *,
    question_id: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    cancel_check: Optional[Callable[[], None]] = None,
    processing_settings: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    request_hash = deps.idempotency_hash(payload.model_dump())
    cached = deps.cached_idempotent_response(idempotency_key, "/api/v1/questions", request_hash)
    if cached is not None:
        return cached
    conversation_id = payload.conversation_id or str(uuid.uuid4())
    question_id = question_id or str(uuid.uuid4())
    # A queued question owns the exact model settings captured at enqueue
    # time.  Falling back to the current settings is retained for direct
    # integrations that call this service without going through the queue.
    effective_settings = processing_settings or deps.model_config()
    effective_config_revision = (
        deps.model_config_revision(effective_settings)
        if deps.model_config_revision is not None
        else None
    )
    # The queue stores the profile revision alongside the question.  Use that
    # immutable revision when available so editing a profile later cannot
    # silently change an already queued answer.
    profile_context, profile_revision = _question_profile_context(deps, payload.profile_id, question_id)
    conversation_context = _conversation_context(deps, conversation_id, question_id)
    scoped_streamers = payload.scope.streamer_ids if payload.scope else payload.streamer_ids
    scoped_assets = payload.scope.asset_ids if payload.scope else payload.asset_ids
    if payload.scope and payload.streamer_ids and set(payload.streamer_ids) != set(payload.scope.streamer_ids):
        raise HTTPException(422, "Область вопроса задана неоднозначно: streamer_ids не совпадает со scope.streamer_ids.")
    if payload.scope and payload.asset_ids and set(payload.asset_ids) != set(payload.scope.asset_ids):
        raise HTTPException(422, "Область вопроса задана неоднозначно: asset_ids не совпадает со scope.asset_ids.")
    recorded_from = payload.scope.recorded_from if payload.scope else None
    recorded_to = payload.scope.recorded_to if payload.scope else None
    scope_restricted = bool(scoped_assets or scoped_streamers)
    full_scope = payload.mode == "knowledge" and _is_full_scope_question(payload.question)
    knowledge_streamers = list(scoped_streamers)
    if scoped_assets:
        placeholders = ",".join("?" for _ in scoped_assets)
        with deps.db_factory() as connection:
            asset_rows = connection.execute(
                "SELECT id, streamer_id FROM assets WHERE id IN (" + placeholders + ")",
                scoped_assets,
            ).fetchall()
            if len(asset_rows) != len(set(scoped_assets)):
                raise HTTPException(422, "EMPTY_SCOPE: один или несколько материалов не найдены.")
            asset_streamers = connection.execute(
                "SELECT DISTINCT streamer_id FROM assets WHERE id IN (" + placeholders + ") AND streamer_id IS NOT NULL",
                scoped_assets,
            ).fetchall()
        asset_streamer_ids = {row["streamer_id"] for row in asset_streamers}
        if scoped_streamers and any(
            row["streamer_id"] is None or row["streamer_id"] not in set(scoped_streamers)
            for row in asset_rows
        ):
            raise HTTPException(
                422,
                "EMPTY_SCOPE: выбранные материалы принадлежат другому стримеру или не привязаны к нему.",
            )
        knowledge_streamers = (
            [streamer_id for streamer_id in knowledge_streamers if streamer_id in asset_streamer_ids]
            if scoped_streamers
            else list(asset_streamer_ids)
        )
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
        matches = _call_search(
            deps.search_context,
            payload.question,
            recorded_from=recorded_from,
            recorded_to=recorded_to,
            full_scope=full_scope,
            cancel_check=cancel_check,
        )
        knowledge_matches = _call_search(
            deps.search_knowledge,
            payload.question,
            streamer_ids=knowledge_streamers,
            scope_restricted=scope_restricted,
            recorded_from=recorded_from,
            recorded_to=recorded_to,
            full_scope=full_scope,
            cancel_check=cancel_check,
        )
    elif payload.mode == "knowledge":
        matches = _call_search(
            deps.search_context,
            payload.question,
            streamer_ids=scoped_streamers,
            asset_ids=scoped_assets,
            recorded_from=recorded_from,
            recorded_to=recorded_to,
            full_scope=full_scope,
            cancel_check=cancel_check,
        )
        knowledge_matches = _call_search(
            deps.search_knowledge,
            payload.question,
            streamer_ids=knowledge_streamers,
            scope_restricted=scope_restricted,
            recorded_from=recorded_from,
            recorded_to=recorded_to,
            full_scope=full_scope,
            cancel_check=cancel_check,
        )
    else:
        matches = []
        knowledge_matches = []
    try:
        structured_sources = deps.collect_question_sources(
            matches,
            knowledge_matches,
            max_sources=500 if full_scope else 50,
        )
    except TypeError as exc:
        if "max_sources" not in str(exc):
            raise
        structured_sources = deps.collect_question_sources(matches, knowledge_matches)
    coverage = "partial" if structured_sources else "unknown"
    insufficient_evidence = not bool(structured_sources)
    warnings: list[str] = []
    if structured_sources:
        warnings.append("Ответ относится к найденным источникам; полнота всех упоминаний не подтверждена.")
        if full_scope:
            warnings.append(
                f"Для вопроса выполнен полный поиск по {len(matches)} актуальным анализам "
                f"и {len(knowledge_matches)} активным записям знаний; итог требует проверки источников."
            )
    question_lower = payload.question.casefold()
    question_for_model = payload.question
    if profile_context:
        question_for_model += "\n\n<PROFILE_CONTEXT_DATA>\n" + profile_context + "\n</PROFILE_CONTEXT_DATA>"
    if conversation_context:
        question_for_model += "\n\n<CONVERSATION_CONTEXT_DATA>\n" + conversation_context + "\n</CONVERSATION_CONTEXT_DATA>"
    image_assets: list[dict[str, Any]] = []
    if payload.image_asset_ids:
        if len(payload.image_asset_ids) != len(set(payload.image_asset_ids)):
            raise HTTPException(422, "image_asset_ids не должны содержать повторяющиеся идентификаторы.")
        placeholders = ",".join("?" for _ in payload.image_asset_ids)
        with deps.db_factory() as connection:
            image_rows = connection.execute(
                f"SELECT id, title, path, media_type, streamer_id FROM assets WHERE id IN ({placeholders})",
                payload.image_asset_ids,
            ).fetchall()
        if len(image_rows) != len(set(payload.image_asset_ids)) or any(not row["media_type"].startswith("image/") for row in image_rows):
            raise HTTPException(422, "image_asset_ids должны ссылаться только на загруженные изображения.")
        if scoped_assets and not set(payload.image_asset_ids).issubset(set(scoped_assets)):
            raise HTTPException(422, "EMPTY_SCOPE: выбранные изображения не входят в область вопроса.")
        if scoped_streamers:
            allowed_streamers = set(scoped_streamers)
            if any(row["streamer_id"] is None or row["streamer_id"] not in allowed_streamers for row in image_rows):
                raise HTTPException(422, "EMPTY_SCOPE: выбранные изображения принадлежат другому стримеру или не привязаны к нему.")
        image_assets = [deps.row_dict(row) for row in image_rows if Path(row["path"]).is_file()]
        if len(image_assets) != len(image_rows):
            raise HTTPException(404, "Файл изображения недоступен.")
    asks_video_count = _is_asset_count_question(question_lower)
    if image_assets:
        generated_answer = _call_model(
            deps.run_qwen_image_question,
            [item["path"] for item in image_assets],
            question_for_model,
            settings=effective_settings,
            cancel_check=cancel_check,
            mode="image",
        )
        answer = generated_answer or "Не удалось получить ответ модели по выбранным изображениям."
        structured_sources = [
            {
                "id": f"S{index}",
                "kind": "visual",
                "asset_id": item["id"],
                "evidence_id": item["id"],
                "title": item["title"],
                "excerpt": "Загруженное изображение.",
                "review_status": "unreviewed",
            }
            for index, item in enumerate(image_assets, start=1)
        ]
        source_ids = [source["id"] for source in structured_sources]
        coverage = "complete" if generated_answer else "unknown"
        insufficient_evidence = not bool(generated_answer)
        warnings = [] if generated_answer else ["Модель не вернула ответ по изображениям."]
    elif payload.mode == "general":
        generated_answer = _call_model(
            deps.run_qwen_question,
            question_for_model,
            "Режим general: отвечай на общий вопрос. Не выдавай архивные сведения за найденные материалы и используй историю только для понимания уточнения.",
            settings=effective_settings,
            cancel_check=cancel_check,
            mode="general",
        )
        answer = generated_answer or "Не удалось получить ответ от модели."
        source_ids = []
        structured_sources = []
        coverage = "unknown"
        insufficient_evidence = False
        warnings = []
    elif asks_video_count:
        with deps.db_factory() as connection:
            # The count intent is specifically about uploaded videos.  Keep
            # image/other assets out of the answer even when they share the
            # same assets table.
            count_conditions = ["media_type LIKE 'video/%'"]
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
        # This is a database fact, not a visual-language inference task.  Do
        # not send the count through Qwen: a model can omit, reinterpret or
        # contradict an exact number even when the query is unambiguous.
        # Keeping the answer deterministic also makes the result auditable
        # after a restart and prevents unrelated archive snippets from
        # changing a metadata response.
        answer = f"По данным базы загружено видео: {video_count}."
        source_ids = []
        structured_sources = []
        coverage = "complete"
        insufficient_evidence = False
        warnings = ["Количество рассчитано по записям видео в базе данных."]
    elif structured_sources:
        analysis_snippets = []
        for row in matches:
            analysis_sources = [source for source in structured_sources if source.get("analysis_id") == row["id"]]
            block = f"Источник: {row['title']}"
            if analysis_sources:
                evidence_lines = []
                for source in analysis_sources:
                    source_id = source.get("id", "S?")
                    if source.get("kind") == "analysis":
                        evidence_lines.append(f"[{source_id}] {source.get('excerpt', '')}")
                        continue
                    start = source.get("start_sec") if source.get("start_sec") is not None else "?"
                    end = source.get("end_sec") if source.get("end_sec") is not None else "?"
                    evidence_lines.append(f"[{source_id}] {source.get('kind', 'evidence')} {start}–{end} сек: {source.get('excerpt', '')}")
                block += "\n\n" + "\n".join(evidence_lines)
            else:
                # Defensive fallback for legacy rows without structured
                # evidence. Never re-introduce a superseded aggregate
                # summary after a lower-level correction.
                block += "\n\nПодтверждённых фрагментов для этого источника нет."
            analysis_snippets.append(block)
        snippets = "\n\n---\n\n".join(analysis_snippets)
        if knowledge_matches:
            knowledge_text = "\n\n".join(
                f"[{next((source['id'] for source in structured_sources if source.get('knowledge_id') == row['id']), 'S?')}] [Пользовательское знание] {row['text']}"
                for row in knowledge_matches
            )
            snippets = f"{snippets}\n\n{knowledge_text}" if snippets else knowledge_text
        model_context = snippets
        if profile_context:
            model_context = profile_context + "\n\n" + model_context
        if conversation_context:
            model_context = conversation_context + "\n\n" + model_context
        try:
            context_max_tokens = max(1024, int(effective_settings.get("context_max_tokens", 16384)))
        except (TypeError, ValueError):
            context_max_tokens = 16384
        context_max_chars = context_max_tokens * 4
        if full_scope and len(model_context) > context_max_chars:
            warnings.append(
                f"Полный набор источников найден, но контекст модели ограничен примерно {context_max_tokens} токенами; "
                "ответ имеет частичный охват и требует проверки."
            )
        generated_answer = _call_model(
            deps.run_qwen_question,
            question_for_model,
            model_context,
            settings=effective_settings,
            cancel_check=cancel_check,
            mode="knowledge",
        )
        if generated_answer:
            answer = f"Ответ по найденным материалам:\n\n{generated_answer}"
        else:
            answer = f"Результаты по найденным материалам:\n\n{snippets}"
        source_ids = [source["id"] for source in structured_sources if source.get("id")]
        citation_status, citation_warnings = _validate_answer_citations(answer, structured_sources)
        warnings.extend(citation_warnings)
        if citation_status != "valid" and structured_sources:
            # Keep the answer available for human review, but do not claim
            # complete evidence coverage when the model did not cite it.
            coverage = "partial"
            insufficient_evidence = True
    else:
        if (scoped_assets or scoped_streamers) and not matches and not knowledge_matches:
            raise HTTPException(422, "EMPTY_SCOPE: в выбранной области нет доступных завершённых материалов.")
        answer = "В базе пока нет подходящих материалов."
        source_ids = []
        warnings = ["Подходящие подтверждающие источники не найдены."]
    timestamp = deps.now_factory()
    scope_payload = payload.scope.model_dump() if payload.scope else {
        "streamer_ids": payload.streamer_ids,
        "asset_ids": payload.asset_ids,
        "recorded_from": None,
        "recorded_to": None,
    }
    with deps.db_factory() as connection:
        queued_snapshot = connection.execute(
            "SELECT knowledge_revision FROM questions WHERE id = ?",
            (question_id,),
        ).fetchone()
        knowledge_revision = int(queued_snapshot["knowledge_revision"] if queued_snapshot and queued_snapshot["knowledge_revision"] is not None else 0)
        if payload.conversation_id and not connection.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone():
            raise HTTPException(404, "Диалог не найден.")
        connection.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at",
            (conversation_id, payload.question[:100], timestamp, timestamp),
        )
        connection.execute(
            """INSERT INTO questions
               (id, conversation_id, question, answer, image_asset_ids, mode,
               profile_id, profile_revision, model_id, model_revision,
               model_config_revision, processing_config, prompt_revision,
               embedding_index_version, knowledge_revision, scope_json, source_ids, sources,
               coverage, insufficient_evidence, warnings, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET answer = excluded.answer,
                 image_asset_ids = excluded.image_asset_ids, mode = excluded.mode,
                 profile_id = excluded.profile_id, profile_revision = excluded.profile_revision,
                 model_id = excluded.model_id, model_revision = excluded.model_revision,
                 model_config_revision = COALESCE(excluded.model_config_revision, questions.model_config_revision),
                 processing_config = excluded.processing_config,
                 prompt_revision = excluded.prompt_revision,
                 embedding_index_version = excluded.embedding_index_version,
                 knowledge_revision = excluded.knowledge_revision,
                 scope_json = excluded.scope_json, source_ids = excluded.source_ids,
                 sources = excluded.sources, coverage = excluded.coverage,
                 insufficient_evidence = excluded.insufficient_evidence,
                 warnings = excluded.warnings, status = excluded.status,
                 updated_at = excluded.updated_at""",
            (
                question_id,
                conversation_id,
                payload.question,
                answer,
                json.dumps(payload.image_asset_ids),
                payload.mode,
                payload.profile_id,
                profile_revision,
                str(effective_settings.get("model") or "") or None,
                str(effective_settings.get("model_revision") or "") or None,
                effective_config_revision,
                json.dumps(effective_settings, ensure_ascii=False, default=str),
                "qwen-question-v1",
                str(effective_settings.get("embedding_index_version") or "") or None,
                knowledge_revision,
                json.dumps(scope_payload, ensure_ascii=False),
                json.dumps(source_ids),
                json.dumps(structured_sources, ensure_ascii=False),
                coverage,
                int(insufficient_evidence),
                json.dumps(warnings, ensure_ascii=False),
                "completed",
                timestamp,
                timestamp,
            ),
        )
    response = {
        "question_id": question_id,
        "conversation_id": conversation_id,
        "status": "completed",
        "answer": answer,
        "source_ids": source_ids,
        "sources": structured_sources,
        "coverage": coverage,
        "insufficient_evidence": insufficient_evidence,
        "warnings": warnings,
        "mode": payload.mode,
        "profile_id": payload.profile_id,
        "profile_revision": profile_revision,
        "model_id": str(effective_settings.get("model") or "") or None,
        "model_revision": str(effective_settings.get("model_revision") or "") or None,
        "model_config_revision": effective_config_revision,
        "processing_config": effective_settings,
        "prompt_revision": "qwen-question-v1",
        "embedding_index_version": effective_settings.get("embedding_index_version"),
        "knowledge_revision": knowledge_revision,
        "scope": scope_payload,
    }
    deps.store_idempotent_response(idempotency_key, "/api/v1/questions", request_hash, response)
    return response
