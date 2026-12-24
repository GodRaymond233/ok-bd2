"""Configuration snapshots kept outside PyAppify's replaceable working directory."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

MAX_BACKUPS = 5
MARKER = ".core_version"
BACKUP_ID = re.compile(r"\d{8}T\d{12}Z-[0-9a-f]{8}")


def installed_base(working: Path) -> Path | None:
    if (
        working.name.lower() == "working"
        and working.parent.parent.name.lower() == "apps"
        and working.parent.parent.parent.name.lower() == "data"
    ):
        return working.parent
    return None


def normalized_version(value: str) -> str:
    return str(value).strip().removeprefix("v")


_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:[-.](alpha|beta|rc)(?:\.(\d+))?)?")


def _version_order(value: str) -> tuple[int, ...] | None:
    match = _VERSION.fullmatch(normalized_version(value))
    if not match:
        return None
    major, minor, patch, stage, number = match.groups()
    rank = ("alpha", "beta", "rc", None).index(stage)
    return int(major), int(minor), int(patch), rank, int(number or 0)


class ConfigVersionError(ValueError):
    def __init__(self, previous, version, backups):
        super().__init__(f"配置来自较新版本 {previous}，当前为 {version}。"
                         "请打开客户端恢复与当前版本匹配的备份；原配置尚未改写。")
        self.previous = previous
        self.version = version
        self.backups = backups


def is_link_or_junction(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def has_link_or_junction_ancestor(path: Path, *, stop_at: Path | None = None) -> Path | None:
    if stop_at is not None:
        current = path
        while current != stop_at:
            if is_link_or_junction(current):
                return current
            parent = current.parent
            if parent == current:
                break
            current = parent
        return None
    for part in (path, *path.parents):
        if is_link_or_junction(part):
            return part
    return None


def legacy_electron_owned_paths(base: Path, working: Path) -> tuple[Path, ...]:
    return (
        base / "shell",
        base / "shell-data",
        working / "main_desktop.py",
        working / "src/desktop",
    )


def regular_tree(root: Path) -> list[Path]:
    """List regular files under ``root`` without following symlinks or Windows junctions.

    @param root Directory path to walk.
    @returns Sorted list of regular file paths under ``root`` (empty if missing).
    @raises ValueError If ``root`` or any descendant is a link, junction, or non-regular entry.
    """
    if is_link_or_junction(root):
        raise ValueError("配置或备份目录不能是符号链接或目录联接")
    result = []
    if not root.exists():
        return result
    if not root.is_dir():
        raise ValueError("配置或备份路径必须是目录")

    def unreadable(error):
        raise error

    for directory, folders, files in os.walk(root, followlinks=False, onerror=unreadable):
        for name in folders + files:
            path = Path(directory) / name
            if is_link_or_junction(path):
                raise ValueError("配置或备份中存在链接，已停止操作")
            if path.is_file():
                result.append(path)
            elif not path.is_dir():
                raise ValueError("配置或备份中存在非普通文件")
    return sorted(result)


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class BackupStore:
    def __init__(self, working: Path, config_folder="configs"):
        self.working = Path(working).absolute()
        folder = Path(config_folder)
        if folder.anchor or ".." in folder.parts or not folder.parts:
            raise ValueError("备份只支持安装目录内的配置文件夹")
        self.configs = self.working / folder
        base = installed_base(self.working)
        self.root = base / "backups" if base else self.working / ".local-dev" / "backups"
        if self.root.is_relative_to(self.configs) or self.configs.is_relative_to(self.root):
            raise ValueError("配置与备份目录不能相互包含")
        self._check_paths()

    def _check_paths(self):
        base = installed_base(self.working) or self.working
        for path in (self.configs, self.root):
            if has_link_or_junction_ancestor(path, stop_at=base) is not None:
                raise ValueError("配置或备份路径不能经过链接")

    def _root(self):
        self._check_paths()
        self.root.mkdir(parents=True, exist_ok=True)

    def recover_restore(self):
        self._check_paths()
        journal = self.root / "restore.json"
        if not journal.exists():
            return
        self._root()
        transaction = json.loads(journal.read_text("utf-8"))
        previous_name = transaction["previous"]
        if not isinstance(previous_name, str) or not re.fullmatch(
            re.escape(self.configs.name) + r"\.before-restore-[0-9a-f]{32}", previous_name
        ):
            raise ValueError("恢复记录无效，请人工检查备份目录")
        previous = self.configs.with_name(previous_name)
        regular_tree(previous)
        if not self.configs.exists():
            if not previous.exists():
                raise ValueError("恢复中断且找不到原配置，请人工恢复备份")
            previous.rename(self.configs)
        else:
            regular_tree(self.configs)
            if previous.exists():
                shutil.rmtree(previous)
        journal.unlink()

    def create(self, version: str, reason: str, *, prune=True) -> dict:
        """Create a verified immutable snapshot of the current config directory.

        @param version Application version recorded in the snapshot manifest.
        @param reason Snapshot reason label (e.g., ``"manual"`` or ``"version-change"``).
        @param prune When True, enforce retention limits after committing the snapshot.
        @returns Summary metadata dict describing the newly created backup.
        @raises RuntimeError If the config directory changes while copying.
        @raises ValueError If paths contain links or verification fails.
        """
        self._root()
        files = regular_tree(self.configs)
        now = datetime.now(timezone.utc)
        backup_id = now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:8]
        staging = Path(tempfile.mkdtemp(prefix=".creating-", dir=self.root))
        try:
            contents = staging / "configs"
            contents.mkdir()
            manifest = {}
            for source in files:
                relative = source.relative_to(self.configs)
                destination = contents / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                before = source.stat()
                shutil.copyfile(source, destination)
                after = source.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError("备份期间配置发生变化，请停止任务后重试")
                manifest[relative.as_posix()] = {
                    "size": destination.stat().st_size,
                    "sha256": file_hash(destination),
                }
            if files != regular_tree(self.configs):
                raise RuntimeError("备份期间配置文件列表发生变化")
            for source in files:
                if (
                    file_hash(source)
                    != manifest[source.relative_to(self.configs).as_posix()]["sha256"]
                ):
                    raise RuntimeError("备份期间配置发生变化，请停止任务后重试")
            metadata = {
                "format": 1,
                "id": backup_id,
                "created_at": now.isoformat(),
                "version": normalized_version(version),
                "reason": reason,
                "files": manifest,
            }
            (staging / "manifest.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), "utf-8"
            )
            self._verify(staging)
            staging.rename(self.root / backup_id)
            if prune:
                self.prune()
            return self.describe(metadata)
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    @staticmethod
    def describe(metadata):
        files = metadata["files"]
        return {key: metadata[key] for key in ("id", "created_at", "version", "reason")} | {
            "file_count": len(files),
            "bytes": sum(item["size"] for item in files.values()),
        }

    def _verify(self, directory: Path):
        regular_tree(directory)
        metadata = json.loads((directory / "manifest.json").read_text("utf-8"))
        if (
            not isinstance(metadata, dict)
            or metadata.get("format") != 1
            or not isinstance(metadata.get("files"), dict)
        ):
            raise ValueError("备份清单格式不受支持")
        if not (directory / "configs").is_dir():
            raise ValueError("备份缺少配置目录")
        actual = {
            p.relative_to(directory / "configs").as_posix(): p
            for p in regular_tree(directory / "configs")
        }
        if set(actual) != set(metadata["files"]):
            raise ValueError("备份文件列表与清单不一致")
        for name, path in actual.items():
            item = metadata["files"][name]
            if path.stat().st_size != item["size"] or file_hash(path) != item["sha256"]:
                raise ValueError("备份文件校验失败，原配置保持不变")
        self.describe(metadata)
        return metadata

    def read(self, backup_id: str):
        """Read and verify the manifest and files of a single backup snapshot.

        @param backup_id Timestamped backup identifier matching ``BACKUP_ID``.
        @returns Verified backup manifest dict.
        @raises ValueError If the ID is invalid, files are tampered with, or manifest is corrupt.
        """
        if not isinstance(backup_id, str) or not BACKUP_ID.fullmatch(backup_id):
            raise ValueError("无效的备份编号")
        self._check_paths()
        try:
            metadata = self._verify(self.root / backup_id)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError("备份清单损坏") from error
        if metadata["id"] != backup_id:
            raise ValueError("备份编号与清单不一致")
        return metadata

    def list(self):
        """List backups newest-first, marking unreadable snapshots as ``invalid``.

        @returns List of backup summary dicts (or ``{"id": ..., "invalid": True}`` entries).
        """
        if not self.root.exists():
            return []
        self._root()
        result = []
        for directory in sorted(self.root.iterdir(), reverse=True):
            if BACKUP_ID.fullmatch(directory.name):
                try:
                    result.append(self.describe(self.read(directory.name)))
                except (OSError, ValueError, KeyError, TypeError):
                    result.append({"id": directory.name, "invalid": True})
        return result

    def prune(self):
        """Remove oldest valid backups exceeding retention limits per reason group.

        @returns None.
        """
        valid = [item for item in self.list() if not item.get("invalid")]
        groups = (("manual", MAX_BACKUPS), ("pre-qt-migration", 1), (None, MAX_BACKUPS))
        for reason, limit in groups:
            items = [item for item in valid if (
                item["reason"] == reason if reason else
                item["reason"] not in ("manual", "pre-qt-migration")
            )]
            for item in items[limit:]:
                shutil.rmtree(self.root / item["id"])

    def prepare_startup(self, version: str):
        """Recover interrupted restores, reject downgrades, and back up on version changes.

        @param version Current application version string.
        @returns Summary dict of the created backup, or ``None`` if version is unchanged.
        @raises ConfigVersionError If existing configs come from a newer version.
        @raises ValueError If recovery or directory integrity checks fail.
        """
        self.recover_restore()
        version = normalized_version(version)
        regular_tree(self.configs)
        marker = self.configs / MARKER
        previous = marker.read_text("utf-8").strip() if marker.exists() else "unknown"
        if previous == version:
            return None
        previous_order = _version_order(previous)
        current_order = _version_order(version)
        if previous_order and current_order and previous_order > current_order:
            raise ConfigVersionError(previous, version, [item for item in self.list()
                                     if not item.get("invalid") and item["version"] == version])
        reason = "version-change"
        base = installed_base(self.working)
        if (base is not None and base.name.lower() == "ok-bd2"
                and previous_order is not None and current_order is not None
                and previous_order[:3] <= (2, 2, 6) < current_order[:3]
                and any(
                    path.exists()
                    for path in legacy_electron_owned_paths(base, self.working)
                )
                and not any(item.get("reason") == "pre-qt-migration" for item in self.list())):
            reason = "pre-qt-migration"
        result = self.create(previous, reason) if self.configs.exists() else None
        self.configs.mkdir(parents=True, exist_ok=True)
        temporary = marker.with_name(MARKER + ".tmp")
        temporary.write_text(version, "utf-8")
        temporary.replace(marker)
        return result

    def restore(self, backup_id: str, version: str):
        """Atomically replace the active configs with a verified version-matching backup.

        @param backup_id Identifier of the backup snapshot to restore.
        @param version Current application version that must match the backup manifest.
        @returns Summary dict of the automatic ``before-restore`` safety backup.
        @raises ValueError If the backup is invalid or belongs to a different version.
        """
        self.recover_restore()
        metadata = self.read(backup_id)
        if metadata["version"] != normalized_version(version):
            raise ValueError("这份备份来自其他版本，请先切换到对应版本再恢复")
        # Retain the selected backup until it has been copied and the replacement succeeds.
        marker = self.configs / MARKER
        current_version = marker.read_text("utf-8").strip() if marker.exists() else "unknown"
        safety = self.create(current_version, "before-restore", prune=False)
        staging = Path(tempfile.mkdtemp(prefix=".restore-", dir=self.working))
        previous = self.configs.with_name(self.configs.name + ".before-restore-" + uuid.uuid4().hex)
        try:
            shutil.copytree(self.root / backup_id / "configs", staging / "configs")
            (staging / "manifest.json").write_text(json.dumps(metadata), "utf-8")
            self._verify(staging)
            journal = self.root / "restore.json"
            temporary = journal.with_suffix(".tmp")
            temporary.write_text(json.dumps({"previous": previous.name}), "utf-8")
            temporary.replace(journal)
            if self.configs.exists():
                self.configs.rename(previous)
            try:
                (staging / "configs").rename(self.configs)
            except BaseException:
                if previous.exists():
                    previous.rename(self.configs)
                journal.unlink()
                raise
            if previous.exists():
                shutil.rmtree(previous)
            journal.unlink()
            self.prune()
            return safety
        finally:
            shutil.rmtree(staging)


def prepare_installed_configs(config):
    """Prepare installed config snapshots under the executor lock before ``ok.OK``.

    @param config Application config dict containing ``version`` and optional ``config_folder``.
    @returns None.
    @raises ConfigVersionError If installed configs belong to a newer version.
    """
    working = Path.cwd()
    if installed_base(working) is not None:
        BackupStore(working, config.get("config_folder", "configs")).prepare_startup(
            str(config["version"])
        )
