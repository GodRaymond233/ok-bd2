"""Resolve Electron's numeric schedules and wait through the BD2 login gate."""

import json
import threading
import time
from functools import wraps
from pathlib import Path

from ok.util.windows_schedule import extract_task_target

LEGACY_LAUNCHER = "src.tasks.LauncherTask.LauncherTask"
LEGACY_LOGIN_TIMEOUT = 300
LEGACY_V226_TASKS = (
    "DailyBatchTask", "DailyTask", "FreeGachaTask", "QuickHuntTask",
    "BargainLevelTask", "QuickSuppressionTask", "SquareGoddessTask", "MapCollectionTask",
    "MapTradeTask", "PVPTask", "EquipmentDailyTask", "ActivityDailyTask",
    "MissionRewardTask", "MailRewardTask", "MainStoryFarmTask", "GlutalkTask",
)


RETIRED_V226_TASKS = {
    3: "白嫖抽抽乐",
    4: "快速狩猎",
    7: "广场女神像",
}


def numeric_target(index, task_ids):
    # v2.2.6 reserved 17 and 18 for mouse probes. Qt reuses 17 for LauncherTask.
    if index in (17, 18):
        raise ValueError(f"旧计划任务编号 {index} 已无法安全识别，请重新选择任务。")
    if index == 19 and LEGACY_LAUNCHER in task_ids:
        return LEGACY_LAUNCHER
    if 1 <= index <= len(LEGACY_V226_TASKS):
        name = LEGACY_V226_TASKS[index - 1]
        target = f"src.tasks.{name}.{name}"
        if target in task_ids:
            return target
        if index in RETIRED_V226_TASKS:
            raise ValueError(
                f"旧计划任务「{RETIRED_V226_TASKS[index]}」（编号 {index}）"
                "已下线或由「每日结算」替代，请重新选择任务。"
            )
    raise ValueError(f"无效的计划任务编号 {index}，请重新选择任务。")


def cached_target(item):
    return extract_task_target(item.get("actions") or "", item.get("xml_config") or "")


def verify_cached_identity(item, expected):
    identity = item.get("task_identifier")
    if identity and str(identity).casefold() != expected.casefold():
        raise ValueError("旧计划任务的编号与已保存的任务标识不一致，请重新选择任务。")


def resolve_schedule(selector, config):
    if config.get("debug") or not selector.isdecimal():
        return selector
    registrations = config.get("onetime_tasks", ())
    target = numeric_target(int(selector), [f"{module}.{name}" for module, name in registrations])
    cache = Path(config.get("config_folder", "configs")) / "schedule_tasks_cache.json"
    try:
        entries = json.loads(cache.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return target
    root = "\\" + str(config.get("gui_title", "ok-bd2")).casefold() + "\\"
    if isinstance(entries, dict):
        for key, item in entries.items():
            if (isinstance(item, dict) and str(item.get("path") or key).casefold().startswith(root)
                    and cached_target(item) == selector):
                verify_cached_identity(item, target)
    return target


def install_numeric_migration():
    from ok import og
    from ok.ui.qt.tasks import schedule_index_sync as sync

    original = sync._collect_corrections
    if getattr(original, "_bd2_numeric", False):
        return

    @wraps(original)
    def collect(data, name_to_index, root, tasks=(), **kwargs):
        tasks = kwargs.get("onetime_tasks", tasks)
        if og.config.get("debug"):
            return original(data, name_to_index, root, tasks)
        ids = [f"{type(task).__module__}.{type(task).__name__}" for task in tasks]
        known = {}
        migrated = []
        for key, entry in data.items():
            selector = cached_target(entry) if isinstance(entry, dict) else None
            if not selector or not selector.isdecimal():
                known[key] = entry
                continue
            if not sync._is_own_task_path(str(entry.get("path") or key), root):
                continue
            try:
                target = numeric_target(int(selector), ids)
                verify_cached_identity(entry, target)
            except ValueError:
                continue
            migrated.append((key, entry, target, selector, ids.index(target) + 1))
        corrections, updates = original(known, name_to_index, root, tasks)
        return corrections + migrated, updates

    collect._bd2_numeric = True
    sync._collect_corrections = collect


def wait_through_login(engine, original, task=None):
    if task is None or not getattr(task, "waits_for_login", False):
        return original(task)

    from src.tasks.BaseBD2Task import task_info_snapshot
    from src.tasks.trigger.AutoLoginTask import AutoLoginTask

    executor = engine.task_executor
    login = executor.get_task_by_class(AutoLoginTask)
    timeout = float(getattr(login, "config", {}).get("登录后主页总等待秒数", LEGACY_LOGIN_TIMEOUT))
    login_deadline = None
    waiting = False
    try:
        while not engine.exit_event.is_set():
            with task.lock:
                waiting = bool(getattr(task, "_start_after_login", False))
                if not waiting and not task.enabled and executor.current_task is not task:
                    return
            if waiting:
                if getattr(login, "_state", None) == "modal_stuck":
                    with task.lock:
                        if not task._start_after_login:
                            continue
                        task._start_after_login = False
                    info = task_info_snapshot(login)
                    reason = str(
                        info.get("最后动作")
                        or info.get("主页弹窗")
                        or "自动登录主页弹窗无法自动关闭"
                    ).strip()
                    raise RuntimeError(reason)
                now = time.monotonic()
                if login_deadline is None:
                    login_deadline = now + timeout
                elif now >= login_deadline:
                    with task.lock:
                        if not task._start_after_login:
                            continue
                        task._start_after_login = False
                    stage = str(task_info_snapshot(login).get("阶段") or "").strip()
                    suffix = f"（当前阶段：{stage}）" if stage else ""
                    raise RuntimeError(f"计划任务等待自动登录确认主页超时{suffix}")
            engine.exit_event.wait(0.2)
        if waiting:
            raise RuntimeError("计划任务等待自动登录时已取消")
    finally:
        engine.exit_event.set()
        if executor.thread and executor.thread != threading.current_thread():
            executor.thread.join(timeout=10)
