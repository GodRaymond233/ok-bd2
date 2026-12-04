"""Commit a UI change to disk before updating the live task configuration."""

import json
import os
import tempfile
from pathlib import Path


def save_option(config, key, value):
    if not config.validate(key, value):
        raise ValueError(f"配置值无效：{key}")
    path = Path(config.config_file)
    write_config(path, {**config, key: value})
    dict.__setitem__(config, key, value)


def write_config(path, values):
    content = json.dumps(values, ensure_ascii=False, indent=4, allow_nan=False)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
