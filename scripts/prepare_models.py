"""Download the pinned Hugging Face model snapshots declared by the project.

This command intentionally does not alter ``config/model.json``.  It only
warms the local cache used by the MLX adapters, so a clean checkout can be
prepared reproducibly before the API is started.  The YAMNet SavedModel is a
separate TensorFlow artifact and must be supplied at the path from the
manifest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "config" / "models.manifest.json"


def load_manifest() -> dict[str, Any]:
    with MANIFEST.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise RuntimeError("config/models.manifest.json должен быть JSON-объектом.")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Подготовить закреплённые веса моделей.")
    parser.add_argument("--dry-run", action="store_true", help="Показать план без скачивания.")
    parser.add_argument("--force", action="store_true", help="Разрешить повторное скачивание отсутствующих файлов.")
    args = parser.parse_args()
    manifest = load_manifest()
    downloadable = [name for name in ("visual", "speech", "embedding") if isinstance(manifest.get(name), dict)]
    for name in downloadable:
        item = manifest[name]
        model_id = str(item.get("id") or "").strip()
        revision = str(item.get("revision") or "").strip()
        if not model_id or not revision:
            raise RuntimeError(f"В манифесте не указаны id/revision для {name}.")
        print(f"{name}: {model_id}@{revision}")
        if args.dry_run:
            continue
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError("Установите huggingface-hub из requirements-mlx.txt перед подготовкой моделей.") from exc
        download_kwargs = {
            "repo_id": model_id,
            "revision": revision,
            "local_files_only": False,
            "force_download": args.force,
        }
        # Whisper is configured as a local model path so mlx-audio can run
        # without resolving a network identifier during a job.  Keep the
        # other snapshots in the normal Hugging Face cache.
        local_path = str(item.get("local_path") or "").strip()
        if local_path:
            target = ROOT / local_path
            target.parent.mkdir(parents=True, exist_ok=True)
            download_kwargs["local_dir"] = str(target)
        snapshot_download(**download_kwargs)
    yamnet = manifest.get("audio_events")
    if isinstance(yamnet, dict):
        yamnet_path = ROOT / str(yamnet.get("id") or "data/models/yamnet")
        state = "готов" if (yamnet_path / "saved_model.pb").is_file() else "отсутствует"
        print(f"audio_events: {yamnet_path} ({state})")
        if not args.dry_run and state != "готов":
            print("Сохранённую модель YAMNet положите в этот каталог согласно manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
