"""Bounded map/reduce summaries with an explicit input-coverage audit trail.

Coverage here means inputs submitted successfully, not semantic recall of the
model. Source evidence stays in the analysis; generated summaries never replace
it as the source for exact quotations.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def synthesis_context_budget(settings: dict[str, Any]) -> int:
    """Use UTF-8 bytes as a conservative budget for the Qwen byte-BPE runtime.

    This is deliberately smaller than the old four-characters/token estimate.
    Reserve room for instructions, chat framing and generated output. No remote
    tokenizer download or new runtime dependency is needed.
    """
    tokens = max(1024, int(settings.get("context_max_tokens", 16384)))
    output = max(1, int(settings.get("question_max_tokens", 512)))
    budget = min(12000, tokens - output - 2048)
    if budget < 512:
        raise ValueError("Для полной сводки увеличьте context_max_tokens: нужен бюджет входа не менее 512 байт после резерва инструкций и ответа.")
    return budget


def _split_text(text: str, budget: int) -> list[str]:
    """Split on Unicode boundaries without deleting any input characters."""
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for char in text:
        length = len(char.encode("utf-8"))
        if current and size + length > budget:
            parts.append("".join(current))
            current, size = [], 0
        current.append(char)
        size += length
    if current:
        parts.append("".join(current))
    return parts


def _pack(records: list[dict[str, Any]], budget: int) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    batch: list[dict[str, Any]] = []
    size = 0
    for record in records:
        header = f"[{record['id']} {record.get('start_sec')}–{record.get('end_sec')} сек] "
        available = budget - len(header.encode("utf-8"))
        if available < 4:
            raise ValueError("Недостаточный бюджет для заголовка источника сводки.")
        for part_index, text in enumerate(_split_text(record["text"], available)):
            item = {**record, "part": part_index, "block": header + text}
            block_size = len(item["block"].encode("utf-8"))
            separator_size = 2 if batch else 0
            if batch and size + separator_size + block_size > budget:
                batches.append(batch)
                batch, size, separator_size = [], 0, 0
            batch.append(item)
            size += separator_size + block_size
    if batch:
        batches.append(batch)
    return batches


def _evidence(visual: dict[str, Any], transcript: str, speech: list[dict[str, Any]], audio: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def add(key: str, text: Any, item: dict[str, Any]) -> None:
        if text is not None and str(text).strip():
            records.append({"id": key, "text": str(text), "start_sec": item.get("start_sec"), "end_sec": item.get("end_sec")})

    add("visual_summary", visual.get("summary"), {})
    for field in ("observations", "events", "screen_text", "interpretations"):
        for index, item in enumerate(visual.get(field, [])):
            if isinstance(item, dict):
                add(f"{field}:{index}", item.get("text") or item.get("label"), item)
    for index, item in enumerate(speech):
        add(f"speech:{index}", item.get("text"), item)
    if not any(record["id"].startswith("speech:") for record in records):
        add("speech:full", transcript, {})
    for index, item in enumerate(audio):
        if item.get("label"):
            add(f"audio:{index}", f"{item['label']} (score={item.get('score')})", item)
    # Keep neighbouring moments together. Stable sort preserves modality/ID
    # order when timestamps are equal; untimed evidence remains explicit.
    records.sort(key=lambda item: float(item["start_sec"]) if item["start_sec"] is not None else -1)
    return records


def summarize_all_evidence(
    visual: dict[str, Any], transcript: str, speech: list[dict[str, Any]], audio: list[dict[str, Any]],
    *, settings: dict[str, Any], generate: Callable[[str, str], str | None],
    cancel_check: Callable[[], None], cancelled_error: type[BaseException],
    progress: Callable[[int, int], None] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Submit every evidence part, then hierarchically merge bounded summaries.

    Persist leaves and reduction nodes in structured_result.synthesis so failed
    or omitted work is inspectable. A failed chunk cannot yield completed status.
    """
    records = _evidence(visual, transcript, speech, audio)
    audit: dict[str, Any] = {
        "method": "qwen_multimodal_map_reduce_v2", "status": "partial",
        "coverage": "partial", "input_count": len(records),
        "input_parts": 0, "processed_input_parts": 0,
        "chunks": [], "reductions": [], "warnings": [],
    }
    if not records:
        audit["warnings"].append("Нет исходных данных для общей сводки.")
        return None, audit
    try:
        budget = synthesis_context_budget(settings)
        batches = _pack(records, budget)
    except (TypeError, ValueError) as exc:
        audit["warnings"].append(str(exc))
        return None, audit
    audit["context_budget_bytes"] = budget
    audit["input_parts"] = sum(len(batch) for batch in batches)
    leaf_question = (
        "Составь содержательную сводку этой части записи. Сохрани значимые факты, "
        "имена, числа, противоречия и временные интервалы. Отличай речь от изображения, "
        "интерпретаций и звуков. Не выдумывай факты; это часть записи, а не вся запись."
    )
    merge_question = (
        "Объедини все приведённые частичные сводки в общую сводку записи. "
        "Сохрани значимые факты и временные интервалы из каждой части, противоречия "
        "и различие речи, наблюдений и интерпретаций. Не добавляй новых фактов."
    )

    def execute(batch: list[dict[str, Any]], node_id: str, question: str, target: list[dict[str, Any]]) -> dict[str, Any]:
        cancel_check()
        node: dict[str, Any] = {
            "id": node_id, "inputs": [{"id": item["id"], "part": item["part"], "start_sec": item.get("start_sec"), "end_sec": item.get("end_sec")} for item in batch],
            "status": "failed", "summary": None,
        }
        target.append(node)
        try:
            context = "\n\n".join(item["block"] for item in batch)
            summary = generate(question, context)
            cancel_check()
            if not summary or not summary.strip():
                raise ValueError("Модель не вернула сводку.")
            node.update(status="completed", summary=summary.strip())
        except cancelled_error:
            raise
        except Exception as exc:
            cancel_check()
            node["error"] = str(exc)[:500]
            audit["warnings"].append(f"Не сформирована часть {node_id}: {node['error']}")
        return node

    current: list[dict[str, Any]] = []
    for index, batch in enumerate(batches):
        node = execute(batch, f"chunk:{index}", leaf_question, audit["chunks"])
        if node["status"] == "completed":
            audit["processed_input_parts"] += len(batch)
            current.append({"id": node["id"], "text": node["summary"]})
        if progress:
            progress(index + 1, len(batches))
    if not current:
        return None, audit
    # Every reduction must shrink the number of nodes. Oversized/non-compressing
    # model output is reported, never sliced or allowed to loop indefinitely.
    level = 0
    while len(current) > 1:
        cancel_check()
        reduction_batches = _pack(current, budget)
        if len(reduction_batches) >= len(current):
            audit["warnings"].append("Промежуточные сводки не помещаются для объединения; части сохранены отдельно.")
            return None, audit
        next_level: list[dict[str, Any]] = []
        for index, batch in enumerate(reduction_batches):
            node = execute(batch, f"merge:{level}:{index}", merge_question, audit["reductions"])
            if node["status"] != "completed":
                return None, audit
            next_level.append({"id": node["id"], "text": node["summary"]})
        current = next_level
        level += 1
    complete = audit["processed_input_parts"] == audit["input_parts"] and not audit["warnings"]
    audit["coverage"] = "all_inputs" if complete else "partial"
    audit["status"] = "completed" if complete else "partial"
    summary = current[0]["text"]
    if not complete:
        summary = "Частичная сводка: не все части записи обработаны.\n\n" + summary
    return summary, audit
