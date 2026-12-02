"""Qwen vision and question-answering adapters."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
import json
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
Heartbeat = Callable[[str, str], None]


def parse_qwen_visual_result(raw: str) -> Optional[dict[str, Any]]:
    """Parse and normalize Qwen's visual JSON contract.

    The model is asked for JSON, but MLX-VLM can still wrap it in a markdown
    fence or add a short preamble.  We accept only a JSON object with a string
    summary and arrays for the evidence fields; malformed/free-form output is
    rejected instead of being presented as a validated structured result.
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
    if not isinstance(value, dict) or not isinstance(value.get("summary"), str):
        return None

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
    array_fields = ("observations", "events", "screen_text", "topics", "quotes", "interpretations", "warnings")
    if any(not isinstance(normalized[field], list) for field in array_fields):
        return None
    if any(not isinstance(item, str) for item in normalized["topics"] + normalized["warnings"]):
        return None
    for field in ("observations", "events", "screen_text", "quotes", "interpretations"):
        if any(not isinstance(item, dict) for item in normalized[field]):
            return None
    required_text_fields = {
        "observations": "text",
        "events": "label",
        "screen_text": "text",
        "quotes": "text",
        "interpretations": "text",
    }
    for field, key in required_text_fields.items():
        if any(not isinstance(item.get(key), str) or not item[key].strip() for item in normalized[field]):
            return None
    # Validate intervals and normalize numeric values so downstream event and
    # frame linking never receives arbitrary model-generated types.
    for field in ("observations", "events", "screen_text", "quotes"):
        for item in normalized[field]:
            for key in ("start_sec", "end_sec"):
                if key in item and item[key] is not None and not isinstance(item[key], (int, float)):
                    return None
            if item.get("start_sec") is not None and item.get("end_sec") is not None:
                if float(item["end_sec"]) <= float(item["start_sec"]):
                    return None
    return normalized


def run_qwen_visual(
    video_path: str,
    job_id: Optional[str] = None,
    profile_instructions: str = "",
    profile_categories: Optional[list[str]] = None,
    *,
    settings: dict[str, Any],
    heartbeat: Optional[Heartbeat] = None,
    media_type: str = "video/mp4",
) -> Optional[str]:
    """Run MLX-VLM over an image or over sequential video segments."""
    mlx_bin = os.environ.get("MLX_VLM_BIN", str(ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate"))
    model = os.environ.get("QWEN_MODEL", str(settings["model"]))
    if not Path(mlx_bin).exists():
        return None
    is_image = media_type.startswith("image/")
    prompt = (
        ("Проанализируй изображение." if is_image else "Проанализируй видео.") +
        " Опиши только то, что действительно видно. Особенно проверь последовательность "
        "жестов рукой: количество поднятых пальцев, лайк и средний палец. Не делай выводов "
        "о личности или эмоциях человека. Верни только один корректный JSON-объект без "
        "markdown, пояснений и текста до или после JSON в следующем формате: "
        '{"summary":"краткий вывод",'
        '"observations":[{"start_sec":0,"end_sec":1,"text":"что видно",'
        '"certainty":"clear","kind":"observation"}],'
        '"events":[{"start_sec":0,"end_sec":1,"label":"событие",'
        '"certainty":"clear","kind":"observation"}],'
        '"screen_text":[{"start_sec":0,"end_sec":1,"text":"текст на экране"}],'
        '"topics":[],"quotes":[{"start_sec":0,"end_sec":1,"text":"дословная речь"}],'
        '"interpretations":[{"text":"интерпретация","basis":"наблюдение",'
        '"certainty":"uncertain"}],"warnings":[]}. '
        "Если поле неприменимо, используй пустой массив. Не выдумывай таймкоды, речь или текст."
    )
    if profile_instructions or profile_categories:
        prompt += "\n\nДополнительные правила выбранного профиля анализа:"
        if profile_instructions:
            prompt += f"\n{profile_instructions}"
        if profile_categories:
            prompt += "\nОтдельно проверь категории: " + ", ".join(profile_categories) + "."
    def run_once(source_path: str, segment_label: str = "") -> Optional[str]:
        segment_prompt = prompt
        if segment_label:
            segment_prompt += f"\nЭто фрагмент {segment_label}. Указывай таймкоды в общей шкале видео, начиная с указанного времени фрагмента."
        command = [mlx_bin, "--model", model]
        command.extend(["--image" if is_image else "--video", source_path])
        if not is_image:
            command.extend(["--fps", str(settings["fps"])])
        command.extend(["--prompt", segment_prompt,
            "--max-tokens", str(settings["max_tokens"]), "--no-enable-thinking",
        ])
        process = None
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            started = time.monotonic()
            while process.poll() is None:
                if time.monotonic() - started > int(settings["timeout_seconds"]):
                    process.terminate()
                    process.wait(timeout=10)
                    print("Qwen не запустился или превысил лимит времени", flush=True)
                    return None
                if job_id and heartbeat:
                    heartbeat(job_id, "vision")
                time.sleep(2)
            stdout, stderr = process.communicate()
        except (OSError, subprocess.TimeoutExpired):
            if process and process.poll() is None:
                process.terminate()
            print("Qwen не запустился или превысил лимит времени", flush=True)
            return None
        if process.returncode != 0:
            print(f"Qwen завершился с ошибкой: {stderr[-2000:]}", flush=True)
            return None
        return stdout.strip() or None

    if not is_image:
        try:
            duration_result = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", video_path],
                capture_output=True, text=True, timeout=30,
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
                    clip = subprocess.run(
                        ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", video_path,
                         "-t", f"{length:.3f}", "-c", "copy", segment_path],
                        capture_output=True, text=True, timeout=180,
                    )
                    if clip.returncode != 0:
                        return None
                    label = f"№{segment_number}, {start:.1f}–{min(start + length, duration):.1f} сек"
                    result = run_once(segment_path, label)
                    if result:
                        outputs.append(f"Фрагмент {label}:\n{result}")
                        parsed = parse_qwen_visual_result(result)
                        if parsed is not None:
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
                return json.dumps(merged, ensure_ascii=False)
            return "\n\n".join(outputs) or None

    return run_once(video_path)


def run_qwen_question(question: str, context: str, *, settings: dict[str, Any]) -> Optional[str]:
    """Answer a question using retrieved video knowledge."""
    mlx_bin = os.environ.get("MLX_VLM_BIN", str(ROOT / ".venv-mlx" / "bin" / "mlx_vlm.generate"))
    model = os.environ.get("QWEN_MODEL", str(settings["model"]))
    if not Path(mlx_bin).exists():
        return None
    prompt = (
        "Ты отвечаешь на вопрос по базе знаний, составленной из анализов видео. "
        "Отвечай только по приведённым материалам, не выдумывай факты. "
        "Ответ дай на русском языке, кратко и прямо. Если данных недостаточно, "
        "так и скажи. Не пересказывай весь материал без необходимости.\n\n"
        f"Вопрос пользователя:\n{question}\n\n"
        f"Найденные материалы:\n{context[:16000]}"
    )
    command = [mlx_bin, "--model", model, "--prompt", prompt,
               "--max-tokens", str(settings.get("question_max_tokens", 512)),
               "--no-enable-thinking"]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=int(settings.get("question_timeout_seconds", 300)))
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"Qwen не смог сформировать ответ: {exc}", flush=True)
        return None
    if result.returncode != 0:
        print(f"Qwen завершился с ошибкой при ответе: {result.stderr[-1200:]}", flush=True)
        return None
    return result.stdout.strip() or None


def run_qwen_image_question(image_paths: list[str], question: str, *, settings: dict[str, Any]) -> Optional[str]:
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
        command = [mlx_bin, "--model", model, "--image", image_path, "--prompt", prompt,
                   "--max-tokens", str(settings.get("question_max_tokens", 512)), "--no-enable-thinking"]
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=int(settings.get("question_timeout_seconds", 300)))
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Qwen не смог обработать изображение: {exc}", flush=True)
            continue
        if result.returncode == 0 and result.stdout.strip():
            answers.append(result.stdout.strip())
    return "\n\n".join(answers) or None
