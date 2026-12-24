"""Commit a UI change to disk before updating the live task configuration."""

from pathlib import Path

from src.utils.json_store import atomic_write_json


def save_option(config, key, value):
    if not config.validate(key, value):
        raise ValueError(f"配置值无效：{key}")
    path = Path(config.config_file)
    write_config(path, {**config, key: value})
    dict.__setitem__(config, key, value)


def write_config(path, values):
    atomic_write_json(Path(path), values, indent=4, allow_nan=False)
