#!/usr/bin/env python3
"""Create and verify local backups of the SQLite database and uploaded files.

Restore is deliberately non-destructive: it always writes to a caller-provided
directory and refuses to use the live data directory as its destination.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import shutil
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "app.db"
UPLOADS_PATH = ROOT / "data" / "uploads"
BACKUPS_PATH = ROOT / "data" / "backups"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_manifest(stage: Path) -> dict:
    files = []
    for path in sorted(stage.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            files.append({"path": str(path.relative_to(stage)), "size": path.stat().st_size, "sha256": sha256(path)})
    return {"created_at": datetime.now(timezone.utc).isoformat(), "files": files}


def extract_safe(archive: tarfile.TarFile, destination: Path) -> None:
    """Extract only relative regular files/directories from a trusted archive."""
    destination = destination.resolve()
    for member in archive.getmembers():
        target = (destination / member.name).resolve()
        if target != destination and destination not in target.parents:
            raise SystemExit(f"Небезопасный путь в архиве: {member.name}")
        if not (member.isdir() or member.isfile()):
            raise SystemExit(f"Неподдерживаемый тип записи в архиве: {member.name}")
    archive.extractall(destination)


def backup(destination: Path) -> Path:
    if not DB_PATH.exists():
        raise SystemExit(f"Не найдена база данных: {DB_PATH}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ai-video-backup-") as temporary:
        stage = Path(temporary)
        # sqlite3.Connection.backup creates a consistent snapshot even when
        # the service is accepting writes. A raw file copy can capture only
        # part of a WAL transaction.
        source_connection = sqlite3.connect(DB_PATH)
        target_connection = sqlite3.connect(stage / "app.db")
        try:
            source_connection.backup(target_connection)
            integrity = target_connection.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise SystemExit(f"Проверка базы не пройдена: {integrity}")
        finally:
            target_connection.close()
            source_connection.close()
        if UPLOADS_PATH.exists():
            shutil.copytree(UPLOADS_PATH, stage / "uploads")
        (stage / "manifest.json").write_text(json.dumps(make_manifest(stage), ensure_ascii=False, indent=2), encoding="utf-8")
        with tarfile.open(destination, "w:gz") as archive:
            for path in sorted(stage.rglob("*")):
                archive.add(path, arcname=str(path.relative_to(stage)))
    return destination


def verify(archive_path: Path) -> None:
    if not archive_path.is_file():
        raise SystemExit(f"Архив не найден: {archive_path}")
    with tempfile.TemporaryDirectory(prefix="ai-video-verify-") as temporary:
        target = Path(temporary)
        with tarfile.open(archive_path, "r:gz") as archive:
            extract_safe(archive, target)
        manifest_path = target / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest["files"]:
            path = target / item["path"]
            if not path.is_file() or path.stat().st_size != item["size"] or sha256(path) != item["sha256"]:
                raise SystemExit(f"Проверка не пройдена: {item['path']}")
    print(f"Проверка пройдена: {archive_path}")


def restore(archive_path: Path, destination: Path) -> None:
    if destination.resolve() == (ROOT / "data").resolve() or (ROOT / "data").resolve() in destination.resolve().parents:
        raise SystemExit("Восстановление в рабочую папку data запрещено. Укажите отдельную папку.")
    if destination.exists() and any(destination.iterdir()):
        raise SystemExit("Папка восстановления должна быть пустой или не существовать.")
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        extract_safe(archive, destination)
    database_path = destination / "app.db"
    if not database_path.is_file():
        raise SystemExit("В архиве отсутствует app.db.")
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise SystemExit(f"Проверка восстановленной базы не пройдена: {integrity}")

        def relocated_path(value: Optional[str]) -> Optional[str]:
            if not value:
                return value
            old_path = Path(value)
            parts = old_path.parts
            if "uploads" in parts:
                relative = Path(*parts[parts.index("uploads") + 1:])
                return str(destination / "uploads" / relative)
            return str(destination / "uploads" / old_path.name)

        assets = connection.execute("SELECT id, path FROM assets WHERE path IS NOT NULL").fetchall()
        for asset_id, old_path in assets:
            connection.execute("UPDATE assets SET path = ? WHERE id = ?", (relocated_path(old_path), asset_id))
        frames = connection.execute("SELECT id, path FROM frames WHERE path IS NOT NULL").fetchall()
        for frame_id, old_path in frames:
            connection.execute("UPDATE frames SET path = ? WHERE id = ?", (relocated_path(old_path), frame_id))
        connection.commit()

        missing_assets = [path for (path,) in connection.execute("SELECT path FROM assets WHERE path IS NOT NULL") if not Path(path).is_file()]
        missing_frames = [path for (path,) in connection.execute("SELECT path FROM frames WHERE path IS NOT NULL") if not Path(path).is_file()]
        if missing_assets or missing_frames:
            missing = (missing_assets + missing_frames)[:5]
            raise SystemExit("Восстановление неполное, отсутствуют файлы: " + ", ".join(missing))
    finally:
        connection.close()
    print(f"Восстановление проверено в отдельной папке: {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Резервная копия базы и загруженных материалов")
    subparsers = parser.add_subparsers(dest="command", required=True)
    backup_parser = subparsers.add_parser("backup")
    backup_parser.add_argument("--output", type=Path, default=BACKUPS_PATH / f"backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.tar.gz")
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("archive", type=Path)
    restore_parser = subparsers.add_parser("restore")
    restore_parser.add_argument("archive", type=Path)
    restore_parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "backup":
        result = backup(args.output)
        print(f"Резервная копия создана: {result}")
        verify(result)
    elif args.command == "verify":
        verify(args.archive)
    else:
        restore(args.archive, args.destination)
    return 0


if __name__ == "__main__":
    sys.exit(main())
