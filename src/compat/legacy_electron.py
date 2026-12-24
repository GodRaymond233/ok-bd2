"""Manual cleanup of the installed Electron client's owned paths."""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from src.compat.backups import (
    has_link_or_junction_ancestor,
    installed_base,
    legacy_electron_owned_paths,
    regular_tree,
)

REMOVING = re.compile(r"\.removing-electron-[0-9a-f]{32}")


@dataclass
class LegacyElectronItem:
    path: Path
    files: int = 0
    bytes: int = 0
    blocked: str = ""


@dataclass
class LegacyElectronReport:
    items: list[LegacyElectronItem] = field(default_factory=list)

    @property
    def bytes(self):
        return sum(item.bytes for item in self.items)


@dataclass
class CleanupResult:
    bytes: int = 0
    skipped: list[str] = field(default_factory=list)
    cancelled: bool = False


def _assert_no_links(path: Path):
    linked = has_link_or_junction_ancestor(path)
    if linked is not None:
        raise ValueError(f"旧版清理路径中存在链接，已停止操作：{linked}")


def _base(working: Path):
    if ".." in working.parts:
        raise ValueError("旧版清理路径不能包含上级目录")
    base = installed_base(working)
    if base is None or base.name.lower() != "ok-bd2":
        return None
    _assert_no_links(working)
    return base


def _files(path: Path):
    _assert_no_links(path)
    if path.is_file():
        return [path]
    return regular_tree(path)


def inspect_legacy_electron(working: Path) -> LegacyElectronReport:
    """Scan installed legacy Electron paths and resumable staging directories.

    @param working Installed ``working`` directory path.
    @returns ``LegacyElectronReport`` listing discovered paths, sizes, and any blocking errors.
    @raises ValueError If ``working`` contains parent traversal or link ancestors.
    """
    working = Path(working).absolute()
    base = _base(working)
    report = LegacyElectronReport()
    if base is None:
        return report
    paths = list(legacy_electron_owned_paths(base, working))
    for parent in (base, working):
        if parent.exists():
            paths.extend(path for path in sorted(parent.iterdir()) if REMOVING.fullmatch(path.name))
    for path in paths:
        item = LegacyElectronItem(path)
        try:
            files = _files(path)
            if not path.exists():
                continue
            item.files = len(files)
            item.bytes = sum(file.stat().st_size for file in files)
        except (OSError, ValueError) as error:
            item.blocked = str(error)
        report.items.append(item)
    return report


def is_legacy_shell_running(base: Path) -> bool:
    """Check whether any legacy ``ok-bd2-desktop.exe`` process runs from ``base``.

    @param base Installed application base directory containing ``shell``.
    @returns ``True`` if a matching legacy shell process is active.
    @raises RuntimeError If process executable paths cannot be verified.
    """
    for process in psutil.process_iter(["name", "exe"]):
        try:
            if str(process.info["name"]).lower() != "ok-bd2-desktop.exe":
                continue
            executable = process.info["exe"]
            if not executable:
                raise RuntimeError("无法核验旧版 Electron 进程路径，请先关闭旧客户端后重试。")
            path = Path(executable).absolute()
            if path.is_relative_to(base / "shell"):
                return True
            if path.is_relative_to(base) and REMOVING.fullmatch(path.relative_to(base).parts[0]):
                return True
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied as error:
            raise RuntimeError("无法核验旧版 Electron 进程，请先关闭旧客户端后重试。") from error
    return False


def _is_lock_error(error: OSError) -> bool:
    return isinstance(error, PermissionError) or getattr(error, "winerror", None) in (5, 32, 145)


def remove_legacy_electron(working: Path, *, cancel=None, progress=None) -> CleanupResult:
    """Remove installed legacy Electron artifacts safely via staging renames.

    @param working Installed ``working`` directory path.
    @param cancel Optional ``threading.Event`` used to stop cleanup between entries.
    @param progress Optional callback receiving Chinese progress text.
    @returns ``CleanupResult`` summarizing freed bytes, locked skipped paths, and cancellation.
    @raises ValueError If any target path is blocked by links or invalid structure.
    @raises RuntimeError If the legacy Electron shell is still running.
    """
    working = Path(working).absolute()
    base = _base(working)
    result = CleanupResult()
    if base is None:
        return result
    report = inspect_legacy_electron(working)
    if any(item.blocked for item in report.items):
        raise ValueError("；".join(item.blocked for item in report.items if item.blocked))

    def cancelled():
        result.cancelled = cancel is not None and cancel.is_set()
        return result.cancelled

    def remove(path, directory=False):
        if cancelled():
            return
        _assert_no_links(path)
        try:
            size = 0 if directory else path.stat().st_size
            path.rmdir() if directory else path.unlink()
            result.bytes += size
        except OSError as error:
            if _is_lock_error(error):
                result.skipped.append(str(path))
            else:
                raise

    for item in report.items:
        if cancelled():
            break
        if is_legacy_shell_running(base):
            raise RuntimeError("旧版 Electron 客户端仍在运行，请关闭后重试。")
        _base(working)
        _files(item.path)
        path = item.path
        if progress:
            progress(f"正在清理 {path.relative_to(base)}")
        if not REMOVING.fullmatch(path.name):
            staged = path.with_name(".removing-electron-" + uuid.uuid4().hex)
            # Only base/working contain resumable staging names.
            if path.parent not in (base, working):
                staged = working / staged.name
            _assert_no_links(path)
            try:
                path.rename(staged)
            except OSError as error:
                if _is_lock_error(error):
                    result.skipped.append(str(path))
                    continue
                raise
            path = staged
        _files(path)
        if path.is_file():
            remove(path)
        else:
            def unreadable(error):
                raise error

            for directory, folders, files in os.walk(path, topdown=False, followlinks=False,
                                                      onerror=unreadable):
                if cancelled():
                    break
                for name in files:
                    remove(Path(directory) / name)
                for name in folders:
                    remove(Path(directory) / name, directory=True)
            remove(path, directory=True)
    return result
