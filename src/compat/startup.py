"""Start the native client or a scheduled task under the session executor lock."""

from __future__ import annotations

import argparse
import datetime
import faulthandler
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

CRASH_LOG_PATTERN = "crash-*.log"
EXIT_EXECUTOR_LOCKED = 11
EXIT_STARTUP_FAILED = 12
MAX_CRASH_LOGS = 10
active_crash_log = None
SCHEDULED_FAILURE_DIR = Path("logs/scheduled-starts")
MAX_SCHEDULED_FAILURES = 50


def scheduled_start_failures() -> list[dict]:
    records = []
    for path in sorted(SCHEDULED_FAILURE_DIR.glob("*.json"), reverse=True)[:MAX_SCHEDULED_FAILURES]:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(record, dict) and type(record.get("finished")) in (int, float)
                    and isinstance(record.get("task"), str) and record.get("ok") is False):
                datetime.datetime.fromtimestamp(record["finished"])
                records.append(record)
        except (OSError, OverflowError, ValueError):
            continue
    return sorted(records, key=lambda record: record["finished"], reverse=True)


def _report_headless_failure(arguments, message: str, code: int, *, notify=True) -> None:
    logger_cls = getattr(sys.modules.get("ok"), "Logger", None)
    if logger_cls is not None:
        logger_cls.get_logger(__name__).error(message)
    else:
        print(f"ERROR {message}", file=sys.stderr)
    if arguments.task is not None:
        # A refused process must not overwrite the active executor's task/stage ledger.
        temporary = None
        try:
            SCHEDULED_FAILURE_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=SCHEDULED_FAILURE_DIR,
                prefix=f"{time.time_ns()}-", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump({
                    "task": f"计划任务（{arguments.task}）", "started": None,
                    "finished": time.time(), "duration": None, "ok": False,
                    "status": message, "details": {"Error": message, "退出码": str(code)},
                }, stream, ensure_ascii=False)
            temporary.replace(temporary.with_suffix(".json"))
            paths = sorted(SCHEDULED_FAILURE_DIR.glob("*.json"), reverse=True)
            for path in paths[MAX_SCHEDULED_FAILURES:]:
                path.unlink(missing_ok=True)
        except OSError as error:
            print(f"计划任务失败记录写入失败：{error}", file=sys.stderr)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
    if notify:
        _notify_headless_failure(arguments, message)


def _in_console_session() -> bool:
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        get_console = kernel32.WTSGetActiveConsoleSessionId
        get_console.restype = ctypes.c_ulong
        console_id = get_console()
        if console_id == 0xFFFFFFFF:
            return True
        session_id = ctypes.c_ulong()
        if not kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session_id)):
            return True
        return session_id.value == console_id
    except Exception:
        return True


def _notify_headless_failure(arguments, message):
    if arguments.task is not None:
        if os.name == "nt" and _in_console_session():
            try:
                import base64
                import subprocess
                import winreg

                try:
                    icon_path = Path(__file__).resolve().parents[2] / "icons/icon.ico"
                    with winreg.CreateKey(
                        winreg.HKEY_CURRENT_USER,
                        r"Software\Classes\AppUserModelId\io.github.godraymond233.okbd2.desktop",
                    ) as key:
                        winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, "ok-bd2")
                        if icon_path.is_file():
                            winreg.SetValueEx(key, "IconUri", 0, winreg.REG_SZ, str(icon_path))
                except OSError:
                    pass

                script = """
[Windows.UI.Notifications.ToastNotificationManager,
 Windows.UI.Notifications, ContentType=WindowsRuntime] > $null
[Windows.Data.Xml.Dom.XmlDocument,
 Windows.Data.Xml.Dom.XmlDocument, ContentType=WindowsRuntime] > $null
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$binding = '<binding template="ToastGeneric"><text/><text/></binding>'
$xml.LoadXml('<toast><visual>' + $binding + '</visual></toast>')
$texts = $xml.GetElementsByTagName('text')
$texts.Item(0).AppendChild($xml.CreateTextNode('ok-bd2 计划任务启动失败')) > $null
$texts.Item(1).AppendChild($xml.CreateTextNode($env:OKBD2_START_FAILURE)) > $null
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
$manager = [Windows.UI.Notifications.ToastNotificationManager]
$manager::CreateToastNotifier('io.github.godraymond233.okbd2.desktop').Show($toast)
"""
                notice = subprocess.Popen(
                    [str(Path(os.environ["SystemRoot"]) /
                         "System32/WindowsPowerShell/v1.0/powershell.exe"),
                     "-NoProfile", "-EncodedCommand",
                     base64.b64encode(script.encode("utf-16le")).decode()],
                    env=dict(os.environ, OKBD2_START_FAILURE=message),
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                try:
                    notice.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    notice.kill()
            except Exception as error:
                print(f"计划任务通知失败：{error}", file=sys.stderr)
    elif not arguments.headless:
        from src.executor_guard import show_refusal_dialog

        show_refusal_dialog(message)


def _prune_crash_logs(
    log_dir: Path,
    current_path: Path,
    *,
    max_logs: int = MAX_CRASH_LOGS,
) -> None:
    """Keep the current crash log and the newest bounded set of older logs."""
    max_logs = max(1, int(max_logs))
    try:
        candidates = [
            path
            for path in log_dir.glob(CRASH_LOG_PATTERN)
            if path.is_file() and path != current_path
        ]
    except OSError:
        return

    def sort_key(path: Path):
        try:
            return path.stat().st_mtime, path.name
        except OSError:
            return 0, path.name

    candidates.sort(key=sort_key)
    keep_old = max_logs - 1
    for path in candidates[: max(0, len(candidates) - keep_old)]:
        try:
            path.unlink()
        except OSError:
            pass


def open_crash_log(
    log_dir: Path | str = "logs",
    *,
    max_logs: int = MAX_CRASH_LOGS,
    now: datetime.datetime | None = None,
):
    """Open the current crash log and prune older logs without touching it."""
    directory = Path(log_dir)
    directory.mkdir(exist_ok=True)
    timestamp = now or datetime.datetime.now()
    current_path = directory / f"crash-{timestamp:%Y%m%d-%H%M%S}.log"
    crash_log = current_path.open("a", encoding="utf-8")
    _prune_crash_logs(directory, current_path, max_logs=max_logs)
    return crash_log


def parse_entry_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Entry flags read before ok-script parses its own (``-t``, ``-e``, ``-h``)."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-h", "--headless", action="store_true")
    parser.add_argument("-t", "--task")
    arguments, _ = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    return arguments


def _default_config_loader() -> dict:
    from src.config import config

    return config


def start_application(
    config_loader: Callable[[], dict] | None = None,
    configure: Callable[[dict], object] | None = None,
) -> None:
    """Load the framework and start the client after acquiring the executor lock.

    @param config_loader Optional callable returning the application config dict.
    @param configure Optional hook invoked with a mutable copy of the config before startup.
    @returns None.
    @raises SystemExit On lock refusal, unrecoverable downgrade, or startup failure.
    """
    from src.executor_guard import mark_current_process

    global active_crash_log
    mark_current_process()
    arguments = parse_entry_arguments()
    crash_log = open_crash_log()
    fault_handler_enabled = False
    try:
        faulthandler.enable(file=crash_log, all_threads=True)
        active_crash_log = crash_log
        fault_handler_enabled = True
        _run_application(arguments, config_loader or _default_config_loader, configure)
    finally:
        active_crash_log = None
        if fault_handler_enabled:
            faulthandler.disable()
        crash_log.close()


def _run_application(arguments, config_loader, configure) -> None:
    from src.compat.dependency_guard import ensure_core_dependencies
    from src.executor_guard import (
        acquire_executor_lock,
        install_executor_guards,
        legacy_guard,
        refusal_message,
        release_executor_lock,
    )

    headless = arguments.headless or arguments.task is not None
    try:
        acquired, holder = acquire_executor_lock("headless" if headless else "qt")
    except OSError as error:
        _report_headless_failure(arguments, f"无法取得执行器锁，请检查已有实例及权限：{error}",
                                 EXIT_EXECUTOR_LOCKED)
        raise SystemExit(EXIT_EXECUTOR_LOCKED) from error
    if not acquired:
        _report_headless_failure(arguments, refusal_message(holder), EXIT_EXECUTOR_LOCKED)
        raise SystemExit(EXIT_EXECUTOR_LOCKED)
    engine = None
    failure = None
    restore_result = None
    hot_restart = False
    try:
        ensure_core_dependencies(interactive=not headless)
        import ok

        config = dict(config_loader())
        if configure is not None:
            configure(config)
        if headless:
            config["gui"] = None
        from src.compat.backups import (
            ConfigVersionError,
            prepare_installed_configs,
        )
        from src.telemetry import schedule_startup_telemetry, snapshot_telemetry_context

        telemetry_context = snapshot_telemetry_context(config)
        try:
            prepare_installed_configs(config)
        except ConfigVersionError as error:
            if headless or not error.backups:
                raise
            from src.ui.backups import recover_matching_config

            restored = recover_matching_config(config, error)
            raise SystemExit(0 if restored else EXIT_STARTUP_FAILED) from None
        from src.compat.daily_migration import migrate_daily_config

        migrate_daily_config(config.get("config_folder", "configs"))
        schedule_startup_telemetry(config, telemetry_context)
        # The session lock replaces ok-script's mutex, which can kill an older instance.
        config["check_mutex"] = False
        install_executor_guards()
        if message := legacy_guard().blocking_message(force=True):
            raise RuntimeError(message)
        selector = arguments.task
        if selector is not None:
            from src.compat.scheduled_tasks import resolve_schedule, wait_through_login

            selector = resolve_schedule(selector, config)
        if not headless:
            from src.compat.text_rendering import install_text_rendering_policy

            install_text_rendering_policy()
        engine = ok.OK(config)
        if arguments.task is None:
            if not headless:
                from src.compat.scheduled_tasks import install_numeric_migration

                install_numeric_migration()
            engine.start()
        else:
            # OK.start logs and swallows run_task errors, hiding them from Task Scheduler.
            engine.wait_task = partial(wait_through_login, engine, engine.wait_task)
            engine.start_mcp_server()
            target = int(selector) if selector.isdecimal() else selector
            exit_after = engine.args.get("exit", False)
            resolved = (
                engine.get_task(target)
                if callable(getattr(engine, "get_task", None))
                else None
            )
            engine.run_task(target, exit_after=exit_after)
            if (resolved is not None and not resolved[1]
                    and getattr(resolved[0], "_last_run_failed", False)):
                from src.tasks.BaseBD2Task import task_info_snapshot
                from src.utils.user_action_hint import read_user_action

                onetime = resolved[0]
                info = task_info_snapshot(onetime)
                if (exit_after and info.get("Error")
                        and getattr(engine, "device_manager", None) is not None):
                    engine.device_manager.stop_hwnd()
                detail = (
                    read_user_action(info)
                    or info.get("Error")
                    or info.get("状态")
                    or "任务未成功完成"
                )
                failure = f"任务「{onetime.name}」未成功完成：{detail}"
                _report_headless_failure(arguments, failure, EXIT_STARTUP_FAILED, notify=False)
    except Exception as error:
        failure = f"任务启动失败：{error}"
        _report_headless_failure(arguments, failure, EXIT_STARTUP_FAILED, notify=False)
    finally:
        try:
            if engine is not None:
                try:
                    engine.quit()
                except Exception as error:
                    print(f"关闭应用失败：{error}", file=sys.stderr)
                hot_restart = bool(getattr(getattr(engine, "_app", None), "bd2_hot_restart", False))
                if hot_restart and failure is None:
                    worker = getattr(getattr(engine, "task_executor", None), "thread", None)
                    if worker is not None:
                        worker.join(timeout=5)
                restore = getattr(getattr(engine, "_app", None), "bd2_config_restore", None)
                if restore:
                    restore_result = _restore_after_shutdown(engine, config, restore)
        finally:
            release_executor_lock()
        if hot_restart and failure is None:
            try:
                from src.ui.hot_restart import finish_hot_restart

                finish_hot_restart(executor=getattr(engine, "task_executor", None))
            except Exception as error:
                print(f"热重启失败：{error}", file=sys.stderr)
    if restore_result:
        from PySide6.QtWidgets import QMessageBox

        QMessageBox.information(None, "ok-bd2", restore_result)
    if failure is not None:
        _notify_headless_failure(arguments, failure)
        raise SystemExit(EXIT_STARTUP_FAILED)


def _restore_after_shutdown(engine, config, restore):
    from src.compat.backups import BackupStore
    from src.ui.text import tr

    worker = engine.task_executor.thread
    if worker is not None:
        worker.join(timeout=10)
        if worker.is_alive():
            return tr("执行器尚未退出，配置恢复已取消。")
    try:
        BackupStore(Path.cwd(), config.get("config_folder", "configs")).restore(*restore)
    except (OSError, ValueError, RuntimeError) as error:
        return tr("配置恢复失败：{error}").format(error=str(error))
    return tr("配置已恢复。关闭此窗口后重新启动客户端。")
