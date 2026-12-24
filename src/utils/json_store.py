"""Atomic JSON persistence and corrupt-file backup helpers for local ledgers and configs."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any


def atomic_write_json(
    path: Path | str,
    payload: Any,
    *,
    indent: int = 2,
    sort_keys: bool = False,
    allow_nan: bool = True,
) -> None:
    """Serialize ``payload`` and atomically replace ``path`` on disk.

    @param path Target JSON file path.
    @param payload JSON-serializable object to persist.
    @param indent JSON indentation width.
    @param sort_keys Sort dictionary keys deterministically when True.
    @param allow_nan Allow NaN/Infinity tokens when True (False rejects non-standard JSON floats).
    """
    target = Path(path)
    content = json.dumps(
        payload,
        ensure_ascii=False,
        indent=indent,
        sort_keys=sort_keys,
        allow_nan=allow_nan,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def backup_corrupt_file(path: Path) -> Path | None:
    """Best-effort snapshot of an unreadable or malformed JSON file alongside its original path.

    @param path Corrupt file to copy before raising or resetting.
    @returns Created backup path, or ``None`` if copying failed.
    """
    try:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = path.with_suffix(f".corrupt-{stamp}.json")
        shutil.copy2(path, backup)
        return backup
    except OSError:
        return None


def read_json_dict_with_corrupt_backup(
    path: Path | str,
    *,
    non_dict_is_corrupt: bool = False,
    corrupt_error_message: str | None = None,
) -> dict:
    """Read a JSON object from ``path``, snapshotting corrupt files before recovering or raising.

    @param path JSON file path to read.
    @param non_dict_is_corrupt Treat valid non-object JSON roots (lists, scalars) as corruption.
    @param corrupt_error_message When set, raise ``RuntimeError`` with this message on corruption
        instead of returning ``{}``.
    @returns Parsed JSON dictionary, or ``{}`` when missing or silently recovered.
    @raises RuntimeError When ``corrupt_error_message`` is provided and reading/parsing fails.
    """
    target = Path(path)
    if not target.exists():
        return {}
    try:
        value = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            if non_dict_is_corrupt:
                raise ValueError("JSON 根节点必须是对象")
            return {}
        return value
    except (OSError, TypeError, ValueError) as err:
        backup_corrupt_file(target)
        if corrupt_error_message is not None:
            raise RuntimeError(corrupt_error_message) from err
        return {}
