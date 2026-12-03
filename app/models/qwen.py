"""Qwen vision and question-answering adapters."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
import json
import math
from pathlib import Path
from typing import Any, Callable, Optional

from app.services.processes import run_process

ROOT = Path(__file__).resolve().parents[2]
Heartbeat = Callable[[str, str], None]
CancelCheck = Callable[[], None]


def parse_qwen_visual_result(
    raw: str,
    *,
    duration_sec: Optional[float] = None,
    is_image: bool = False,
) -> Optional[dict[str, Any]]:
    """Parse and normalize Qwen's visual JSON contract.

    The model is asked for JSON, but MLX-VLM can still wrap it in a markdown
    fence or add a short preamble.  The JSON object itself remains mandatory,
    while individual evidence items are treated defensively: a bad item is
    discarded with a warning instead of making an otherwise useful summary
    fail.  Images do not have a timeline, so accidental timestamps are
    removed rather than rejected.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    candidate = raw.strip()
    if candidate.startswith("```"):
        candidate = candidate[3:]
        if candidate.lstrip().lower().startswith("json"):
            candidate = candidate.lstrip()[4:]
        if "```" in candidate:
            candidate = candidate.split("```", 1)[0]
    try:
        value = json.loads(candidate.strip())
    except (TypeError, json.JSONDecodeError):
        # A small amount of surrounding prose is common despite the prompt.
        # Only consider the first/last braces and still validate the result.
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(candidate[start:end + 1])
        except (TypeError, json.JSONDecodeError):
            return None
    if not isinstance(value, dict) or not isinstance(value.get("summary"), str) or not value["summary"].strip():
        return None
    if duration_sec is not None:
        try:
            duration_value = float(duration_sec)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(duration_value) or duration_value < 0:
            return None
        duration_sec = duration_value

    normalized: dict[str, Any] = {
        "schema_version": 1,
        "parse_status": "valid",
        "summary": value["summary"].strip(),
        "observations": value.get("observations", []),
        "events": value.get("events", []),
        "screen_text": value.get("screen_text", []),
        "topics": value.get("topics", []),
        "quotes": value.get("quotes", []),
        "interpretations": value.get("interpretations", []),
        "warnings": value.get("warnings", []),
    }
    parser_warnings: list[str] = []
    array_fields = ("observations", "events", "screen_text", "topics", "quotes", "interpretations", "warnings")
    for field in array_fields:
        if not isinstance(normalized[field], list):
            parser_warnings.append(f"Поле {field} имеет неверный формат и пропущено.")
            normalized[field] = []

    # Keep only textual topics/model warnings.  A malformed optional value
    # must not prevent the rest of the answer from being saved.
    for field in ("topics", "warnings"):
        values = [item.strip() for item in normalized[field] if isinstance(item, str) and item.strip()]
        if len(values) != len(normalized[field]):
            parser_warnings.append(f"Некоторые элементы поля {field} пропущены из-за неверного формата.")
        normalized[field] = values

    for field in ("observations", "events", "screen_text", "quotes", "interpretations"):
        values = [item for item in normalized[field] if isinstance(item, dict)]
        if len(values) != len(normalized[field]):
            parser_warnings.append(f"Некоторые элементы поля {field} пропущены из-за неверного формата.")
        normalized[field] = values
    required_text_fields = {
        "observations": "text",
        "events": "label",
        "screen_text": "text",
        "quotes": "text",
        "interpretations": "text",
    }
    for field, key in required_text_fields.items():
        valid_items: list[dict[str, Any]] = []
        for item in normalized[field]:
            text = item.get(key)
            if not isinstance(text, str) or not text.strip():
                parser_warnings.append(f"Элемент поля {field} без обязательного текста пропущен.")
                continue
            copied = dict(item)
            copied[key] = text.strip()
            valid_items.append(copied)
        normalized[field] = valid_items
    # Validate intervals and normalize numeric values so downstream event and
    # frame linking never receives arbitrary model-generated types.  The model
    # must not be able to create evidence outside the asset's timeline.
    for field in ("observations", "events", "screen_text", "quotes", "interpretations"):
        valid_items: list[dict[str, Any]] = []
        for item in normalized[field]:
            start = item.get("start_sec")
            end = item.get("end_sec")
            item = dict(item)
            if is_image:
                if start is not None or end is not None:
                    parser_warnings.append(f"Таймкоды в поле {field} у изображения удалены.")
                item.pop("start_sec", None)
                item.pop("end_sec", None)
                valid_items.append(item)
                continue
            if (start is None) != (end is None):
                parser_warnings.append(f"Элемент поля {field} с неполным интервалом пропущен.")
                continue
            if start is not None and end is not None:
                if isinstance(start, bool) or isinstance(end, bool):
                    parser_warnings.append(f"Элемент поля {field} с логическим таймкодом пропущен.")
                    continue
                if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                    parser_warnings.append(f"Элемент поля {field} с нечисловым таймкодом пропущен.")
                    continue
                start_value, end_value = float(start), float(end)
                if not math.isfinite(start_value) or not math.isfinite(end_value):
                    parser_warnings.append(f"Элемент поля {field} с некорректным таймкодом пропущен.")
                    continue
                if start_value < 0 or end_value <= start_value:
                    parser_warnings.append(f"Элемент поля {field} с неверным интервалом пропущен.")
                    continue
                if duration_sec is not None and end_value > float(duration_sec) + 0.01:
                    parser_warnings.append(f"Элемент поля {field} выходит за длительность видео и пропущен.")
                    continue
                item["start_sec"] = round(min(start_value, float(duration_sec)) if duration_sec is not None else start_value, 3)
                item["end_sec"] = round(min(end_value, float(duration_sec)) if duration_sec is not None else end_value, 3)
            valid_items.append(item)
        normalized[field] = valid_items
    if not any(normalized[field] for field in ("observations", "events", "screen_text", "quotes", "interpretations")):
        parser_warnings.append("Модель вернула резюме без структурированных наблюдений.")
    normalized["warnings"] = list(dict.fromkeys(normalized["warnings"] + parser_warnings))
    return normalized


def _dedupe_segment_evidence(items: list[dict[str, Any]], text_key: str) -> list[dict[str, Any]]:
    """Remove repeated overlap evidence while retaining its first occurrence."""
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, Optional[float], Optional[float]]] = set()
    for item in items:
        text = " ".join(str(item.get(text_key, "")).casefold().split())
        start = item.get("start_sec")
        end = item.get("end_sec")
        try:
            start_key = round(float(start), 3) if start is not None else None
            end_key = round(float(end), 3) if end is not None else None
        except (TypeError, ValueError):
            start_key = end_key = None
        exact_key = (text, start_key, end_key)
        if exact_key in seen:
            continue
        # Overlapping segments can describe the same item with slightly
        # different boundaries.  Treat a matching label/text as one event
        # when the intervals overlap, but keep distinct non-overlapping events.
        duplicate = False
        if text:
            for existing in result:
                existing_text = " ".join(str(existing.get(text_key, "")).casefold().split())
                if existing_text != text:
                    continue
                existing_start, existing_end = existing.get("start_sec"), existing.get("end_sec")
                if start_key is None or end_key is None or existing_start is None or existing_end is None:
                    duplicate = True
                    break
                if max(float(start_key), float(existing_start)) < min(float(end_key), float(existing_end)):
                    duplicate = True
                    break
        if duplicate:
            continue
        seen.add(exact_key)
        result.append(item)
    return result


def run_qwen_visual(
    video_path: str,
    job_id: Optional[str] = None,
    profile_instructions: str = "",
    profile_categories: Optional[list[str]] = None,
    *,
    settings: dict[str, Any],
    heartbeat: Optional[Heartbeat] = None,
    cancel_check: Optional[CancelCheck] = None,
    media_type: str = "video/mp4",
) -> Optional[str]:
    """Run MLX-VLM over an image or over sequential video segments."""
    mlx_bin = os.environ.get("MLX_VLM_BIN", str(ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate"))
    # The worker passes the immutable job snapshot.  Do not let a process
    # environment override it after the job has been queued.
    model = str(settings["model"])
    if not Path(mlx_bin).exists():
        return None
    is_image = media_type.startswith("image/")
    if is_image:
        # Images have no timeline.  Keeping this contract separate from the
        # video example prevents the model from copying artificial timestamps
        # into an image result, which the old prompt caused regularly.
        prompt = (
            "Проанализируй изображение. Опиши только то, что действительно видно. "
            "Не делай выводов о личности или эмоциях человека. Верни только один "
            "корректный JSON-объект без markdown, пояснений и текста до или после JSON "
            "в следующем формате: "
            '{"summary":"краткий вывод",'
            '"observations":[{"text":"что видно","certainty":"clear",'
            '"kind":"observation"}],'
            '"events":[{"label":"событие","certainty":"clear",'
            '"kind":"observation"}],'
            '"screen_text":[{"text":"текст на изображении"}],'
            '"topics":[],"quotes":[],'
            '"interpretations":[{"text":"интерпретация","basis":"наблюдение",'
            '"certainty":"uncertain"}],"warnings":[]}. '
            "Для изображения не используй start_sec и end_sec. Если поле неприменимо, "
            "используй пустой массив. Не выдумывай речь или текст."
        )
    else:
        prompt = (
            "Проанализируй видео. Опиши только то, что действительно видно. Особенно "
            "проверь последовательность жестов рукой: количество поднятых пальцев, лайк "
            "и средний палец. Не делай выводов о личности или эмоциях человека. Верни "
            "только один корректный JSON-объект без markdown, пояснений и текста до или "
            "после JSON в следующем формате: "
            '{"summary":"краткий вывод",'
            '"observations":[{"start_sec":0,"end_sec":1,"text":"что видно",'
            '"certainty":"clear","kind":"observation"}],'
            '"events":[{"start_sec":0,"end_sec":1,"label":"событие",'
            '"certainty":"clear","kind":"observation"}],'
            '"screen_text":[{"start_sec":0,"end_sec":1,"text":"текст на экране"}],'
            '"topics":[],"quotes":[{"start_sec":0,"end_sec":1,"text":"дословная речь"}],'
            '"interpretations":[{"text":"интерпретация","basis":"наблюдение",'
            '"certainty":"uncertain"}],"warnings":[]}. '
            "Если поле неприменимо, используй пустой массив. Не выдумывай таймкоды, речь или текст. "
            "Не дублируй одинаковые наблюдения: максимум 8 observations, 8 events, "
            "4 screen_text, 8 quotes и 4 interpretations; summary сделай не длиннее 800 символов."
        )
    if profile_instructions or profile_categories:
        prompt += "\n\nДополнительные правила выбранного профиля анализа:"
        if profile_instructions:
            prompt += f"\n{profile_instructions}"
        if profile_categories:
            prompt += "\nОтдельно проверь категории: " + ", ".join(profile_categories) + "."
    def run_once(
        source_path: str,
        segment_label: str = "",
        validation_duration: Optional[float] = None,
    ) -> Optional[str]:
        max_retries = max(0, int(settings.get("visual_retries", 1)))
        last_output: Optional[str] = None
        for attempt in range(max_retries + 1):
            segment_prompt = prompt
            if segment_label:
                segment_prompt += f"\nЭто фрагмент {segment_label}. Указывай таймкоды в общей шкале видео, начиная с указанного времени фрагмента."
            if attempt:
                segment_prompt += (
                    "\nПредыдущий ответ не прошёл проверку формата. Повтори анализ и верни "
                    "только валидный JSON по указанной схеме; не добавляй markdown или пояснения. "
                    "Сделай ответ коротким: summary до 500 символов, не более 8 observations "
                    "и 8 events, без повторов и без таймкодов за пределами длительности ролика."
                )
            command = [mlx_bin, "--model", model]
            command.extend(["--image" if is_image else "--video", source_path])
            if not is_image:
                command.extend(["--fps", str(settings["fps"])])
            command.extend(["--prompt", segment_prompt,
                "--max-tokens", str(settings["max_tokens"]), "--no-enable-thinking",
            ])
            try:
                if cancel_check:
                    cancel_check()

                def heartbeat_once() -> None:
                    if job_id and heartbeat:
                        heartbeat(job_id, "vision")
                    if cancel_check:
                        cancel_check()

                result = run_process(
                    command,
                    timeout=float(settings["timeout_seconds"]),
                    cancel_check=cancel_check,
                    heartbeat=heartbeat_once,
                )
            except (OSError, subprocess.TimeoutExpired):
                print("Qwen не запустился или превысил лимит времени", flush=True)
                return None
            if result.returncode != 0:
                print(f"Qwen завершился с ошибкой: {result.stderr[-2000:]}", flush=True)
                return None
            last_output = result.stdout.strip() or None
            if last_output and parse_qwen_visual_result(
                last_output,
                duration_sec=validation_duration,
                is_image=is_image,
            ) is not None:
                return last_output
            if attempt < max_retries:
                print("Qwen вернул ответ вне схемы, выполняется повтор визуального анализа.", flush=True)
        return last_output

    if not is_image:
        try:
            duration_result = run_process(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", video_path],
                timeout=30,
                cancel_check=cancel_check,
            )
        except (OSError, subprocess.TimeoutExpired):
            duration_result = None
        try:
            duration = float(duration_result.stdout.strip()) if duration_result else 0.0
        except (ValueError, TypeError):
            duration = 0.0
        segment_seconds = max(1.0, float(settings.get("segment_seconds", 30)))
        overlap = max(0.0, min(float(settings.get("segment_overlap_seconds", 2)), segment_seconds - 0.1))
        if duration > segment_seconds:
            outputs: list[str] = []
            structured_outputs: list[dict[str, Any]] = []
            start = 0.0
            segment_number = 1
            while start < duration:
                length = min(segment_seconds + overlap, duration - start)
                with tempfile.NamedTemporaryFile(prefix="qwen-segment-", suffix=".mp4", delete=False) as segment_file:
                    segment_path = segment_file.name
                try:
                    if cancel_check:
                        cancel_check()
                    label = f"№{segment_number}, {start:.1f}–{min(start + length, duration):.1f} сек"
                    clip = run_process(
                        ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", video_path,
                         "-t", f"{length:.3f}", "-c", "copy", segment_path],
                        timeout=180,
                        cancel_check=cancel_check,
                    )
                    if clip.returncode != 0:
                        raise RuntimeError(
                            f"Не удалось подготовить фрагмент {label}: {clip.stderr[-500:]}"
                        )
                    result = run_once(
                        segment_path,
                        label,
                        validation_duration=duration if duration > 0 else None,
                    )
                    if not result:
                        raise RuntimeError(f"Qwen не вернул результат для фрагмента {label}.")
                    outputs.append(f"Фрагмент {label}:\n{result}")
                    parsed = parse_qwen_visual_result(
                        result,
                        duration_sec=duration if duration > 0 else None,
                    )
                    if parsed is None:
                        raise RuntimeError(
                            f"Qwen вернул невалидный JSON для фрагмента {label}."
                        )
                    structured_outputs.append(parsed)
                finally:
                    Path(segment_path).unlink(missing_ok=True)
                start += segment_seconds
                segment_number += 1
            if outputs and len(structured_outputs) == len(outputs):
                merged: dict[str, Any] = {
                    "schema_version": 1,
                    "parse_status": "valid",
                    "summary": "\n\n".join(item["summary"] for item in structured_outputs if item.get("summary")),
                    "observations": [], "events": [], "screen_text": [], "topics": [],
                    "quotes": [], "interpretations": [], "warnings": [],
                }
                for item in structured_outputs:
                    for field in ("observations", "events", "screen_text", "quotes", "interpretations", "warnings"):
                        merged[field].extend(item.get(field, []))
                    for topic in item.get("topics", []):
                        if topic not in merged["topics"]:
                            merged["topics"].append(topic)
                for field, text_key in (
                    ("observations", "text"),
                    ("events", "label"),
                    ("screen_text", "text"),
                    ("quotes", "text"),
                    ("interpretations", "text"),
                ):
                    merged[field] = _dedupe_segment_evidence(merged[field], text_key)
                merged["warnings"] = list(dict.fromkeys(merged["warnings"]))
                return json.dumps(merged, ensure_ascii=False)
            return "\n\n".join(outputs) or None

    return run_once(
        video_path,
        validation_duration=duration if not is_image and duration > 0 else None,
    )


def run_qwen_question(
    question: str,
    context: str,
    *,
    settings: dict[str, Any],
    cancel_check: Optional[CancelCheck] = None,
    mode: str = "knowledge",
) -> Optional[str]:
    """Answer a question using retrieved video knowledge or general context."""
    mlx_bin = os.environ.get("MLX_VLM_BIN", str(ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate"))
    model = os.environ.get("QWEN_MODEL", str(settings["model"]))
    if not Path(mlx_bin).exists():
        return None
    if mode == "general":
        instructions = (
            "Ты отвечаешь на общий вопрос пользователя. Используй приведённый контекст "
            "только для уточнения запроса, не выдавай его за подтверждённые материалы и "
            "не выдумывай факты. Если вопрос относится к сохранённым видео, прямо укажи, "
            "когда в контексте нет достаточных данных."
        )
    elif mode == "image":
        instructions = "Ты отвечаешь на вопрос по контексту изображения или материалов. Не выдумывай факты."
    else:
        instructions = (
            "Ты отвечаешь на вопрос по базе знаний, составленной из анализов видео. "
            "Отвечай только по приведённым материалам, не выдумывай факты. "
            "Материалы помечены ссылками вида [S1]. Для каждого существенного утверждения "
            "укажи одну или несколько таких ссылок; не придумывай номера источников."
        )
    prompt = (
        instructions + " Ответ дай на русском языке, кратко и прямо. Если данных недостаточно, "
        "так и скажи. Не пересказывай весь материал без необходимости.\n\n"
        f"Вопрос пользователя:\n{question}\n\n"
        f"Контекст:\n{context[:16000]}"
    )
    command = [mlx_bin, "--model", model, "--prompt", prompt,
               "--max-tokens", str(settings.get("question_max_tokens", 512)),
               "--no-enable-thinking"]
    try:
        result = run_process(
            command,
            timeout=float(settings.get("question_timeout_seconds", 300)),
            cancel_check=cancel_check,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"Qwen не смог сформировать ответ: {exc}", flush=True)
        return None
    if result.returncode != 0:
        print(f"Qwen завершился с ошибкой при ответе: {result.stderr[-1200:]}", flush=True)
        return None
    return result.stdout.strip() or None


def run_qwen_image_question(
    image_paths: list[str],
    question: str,
    *,
    settings: dict[str, Any],
    cancel_check: Optional[CancelCheck] = None,
) -> Optional[str]:
    """Answer a question using one or more uploaded image assets."""
    mlx_bin = os.environ.get("MLX_VLM_BIN", str(ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate"))
    model = os.environ.get("QWEN_MODEL", str(settings["model"]))
    if not Path(mlx_bin).exists() or not image_paths:
        return None
    prompt = (
        "Ответь на вопрос по изображению только на основании того, что действительно видно. "
        "Не выдумывай отсутствующие детали. Отвечай кратко и на русском языке.\n\n"
        f"Вопрос пользователя:\n{question}"
    )
    answers: list[str] = []
    for image_path in image_paths:
        if cancel_check:
            cancel_check()
        command = [mlx_bin, "--model", model, "--image", image_path, "--prompt", prompt,
                   "--max-tokens", str(settings.get("question_max_tokens", 512)), "--no-enable-thinking"]
        try:
            result = run_process(
                command,
                timeout=float(settings.get("question_timeout_seconds", 300)),
                cancel_check=cancel_check,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Qwen не смог обработать изображение: {exc}", flush=True)
            continue
        if result.returncode == 0 and result.stdout.strip():
            answers.append(result.stdout.strip())
    return "\n\n".join(answers) or None
