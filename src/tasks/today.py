"""Daily and weekly completion for the daily board, evaluated under current task settings."""

from __future__ import annotations

from src.tasks.pvp_background import BACKGROUND_STAGE, background_summary
from src.tasks.run_history import (
    COLLECTION_REFRESH_HOUR,
    activity_record_cycle,
    configuration_scope,
    default_store,
    task_day_start_ts,
)
from src.tasks.scheduler import next_daily_anchor_ts, next_weekly_anchor_ts

BATCH_TASK_NAME = "一键完成日常"

# Collection resources refresh Monday 08:00 Beijing; skill quotas refresh daily at 08:00.
WEEKLY_TASK_NAMES = frozenset({"每周跑图"})
_RICE_ROWS = ("狩猎场", "哥布林遗迹", "史莱姆王国")


def _stage_is_today(stage: dict, anchor: float) -> bool:
    if not stage or not stage.get("state"):
        return False
    scope = str(stage.get("scope") or "")
    prefix = str(anchor)
    if scope == prefix or scope.startswith(f"{prefix}:"):
        return True
    raw_time = stage.get("time")
    return float(0 if raw_time is None else raw_time) >= anchor


def _run_state(done: bool, record: dict | None, anchor: float) -> tuple[str, str, float | None]:
    if done:
        finished = record.get("finished") if record and record.get("ok") else None
        return "done", "", finished
    raw_finished = record.get("finished") if record else None
    if record and raw_finished is not None and float(raw_finished) >= anchor:
        if record.get("skipped"):
            return "skipped", str(record.get("status") or ""), record.get("finished")
        if not record.get("ok"):
            return "failed", str(record.get("status") or ""), record.get("finished")
    return "pending", "", None


def _substep(
    step_id: str,
    label: str,
    state: str,
    *,
    detail: str = "",
    finished: float | None = None,
    will_run: bool = False,
    task_class: str | None = None,
    task_name: str | None = None,
) -> dict:
    return {
        "id": step_id,
        "label": label,
        "state": state,
        "detail": detail,
        "finished": finished,
        "will_run": bool(will_run),
        "task_class": task_class,
        "task_name": task_name,
    }


def _settlement_substeps(
    task, name: str, enabled: bool, done: bool, record: dict | None, store, anchor: float,
) -> list[dict]:
    config = getattr(task, "config", None) or {}
    stage = store.stage("DailySettlementTask", "每日结算资源提交")
    is_stage_today = _stage_is_today(stage, anchor)
    stage_state = str(stage.get("state") or "") if is_stage_today else ""
    evidence = (stage.get("evidence") or {}) if is_stage_today else {}
    stage_time = stage.get("time") if is_stage_today else None
    base_state, base_detail, base_finished = _run_state(done, record, anchor)
    finished = stage_time if stage_time is not None else base_finished

    rows = evidence.get("rows") if isinstance(evidence.get("rows"), dict) else {}
    before = evidence.get("before") if isinstance(evidence.get("before"), list) else []
    after = evidence.get("after") if isinstance(evidence.get("after"), list) else []
    phase = str(evidence.get("phase") or "")
    is_settled = done or (stage_state == "done" and phase != "not_executed")

    rice_strategy = str(config.get("每日结算米饭策略", ""))
    if rice_strategy == "不动米饭":
        rice_step = _substep("rice", "米饭消耗", "off", detail="已设为不动米饭")
    elif is_settled:
        parts = [f"{r} {rows[r]}次" for r in _RICE_ROWS if int(rows.get(r) or 0) > 0]
        detail_bits = ["、".join(parts)] if parts else []
        if len(before) >= 1 and len(after) >= 1:
            detail_bits.append(f"{before[0]}→{after[0]}")
        rice_step = _substep(
            "rice", "米饭消耗", "done",
            detail=" · ".join(detail_bits) or "今日已完成",
            finished=finished,
        )
    elif stage_state == "pending":
        rice_step = _substep(
            "rice", "米饭消耗", "failed",
            detail="待核对消耗", finished=stage_time, will_run=enabled,
        )
    else:
        rice_step = _substep(
            "rice", "米饭消耗", base_state,
            detail=base_detail, finished=base_finished, will_run=enabled and not done,
        )

    stone_strategy = str(config.get("每日结算圣石目标", ""))
    if stone_strategy == "不打圣石洞穴":
        torch_step = _substep("torch", "火把消耗", "off", detail="已设为不打圣石洞穴")
    elif is_settled:
        cave = evidence.get("cave")
        cave_text = (
            "·".join(str(x) for x in cave if x)
            if isinstance(cave, (list, tuple))
            else str(cave or "")
        )
        stone_count = int(rows.get("圣石洞穴") or 0)
        detail_bits = []
        if cave_text:
            detail_bits.append(f"{cave_text} {stone_count}次" if stone_count > 0 else cave_text)
        elif stone_count > 0:
            detail_bits.append(f"圣石洞穴 {stone_count}次")
        if len(before) >= 2 and len(after) >= 2:
            detail_bits.append(f"{before[1]}→{after[1]}")
        torch_step = _substep(
            "torch", "火把消耗", "done",
            detail=" · ".join(detail_bits) or "今日已完成",
            finished=finished,
        )
    elif stage_state == "pending":
        torch_step = _substep(
            "torch", "火把消耗", "failed",
            detail="待核对消耗", finished=stage_time, will_run=enabled,
        )
    else:
        torch_step = _substep(
            "torch", "火把消耗", base_state,
            detail=base_detail, finished=base_finished, will_run=enabled and not done,
        )

    if is_settled and phase in ("verified", "verified_soft"):
        one_click_detail = "已核账"
    elif is_settled:
        one_click_detail = "今日已完成"
    elif stage_state == "pending":
        one_click_detail = "待核对结算记录"
    else:
        one_click_detail = base_detail
    one_click_state = (
        "done" if is_settled else ("failed" if stage_state == "pending" else base_state)
    )
    one_click_time = (
        finished if is_settled else (stage_time if stage_state == "pending" else base_finished)
    )
    one_click_step = _substep(
        "one_click",
        "一键结算（抽抽乐 / 收菜 / 玩法）",
        one_click_state,
        detail=one_click_detail,
        finished=one_click_time,
        will_run=enabled and not done,
        task_class="DailySettlementTask",
        task_name=name,
    )
    return [rice_step, torch_step, one_click_step]


def _daily_task_substeps(task, enabled: bool, done: bool, store, anchor: float) -> list[dict]:
    config = getattr(task, "config", None) or {}
    steps = []
    for step_id, stage_name, config_key, default_on in (
        ("guild", "公会签到", "执行公会签到", True),
        ("home", "小屋签到", "执行小屋签到", False),
    ):
        if not bool(config.get(config_key, default_on)):
            steps.append(_substep(step_id, stage_name, "off", detail="已关闭"))
            continue
        stage = store.stage("DailyTask", stage_name)
        step_done = done or (_stage_is_today(stage, anchor) and stage.get("state") == "done")
        steps.append(
            _substep(
                step_id,
                stage_name,
                "done" if step_done else "pending",
                finished=stage.get("time") if _stage_is_today(stage, anchor) else None,
                will_run=enabled and not step_done,
            )
        )
    return steps


def _equipment_substeps(enabled: bool, done: bool, store, anchor: float) -> list[dict]:
    steps = []
    for step_id, stage_name, label in (
        ("dismantle", "分解装备一次", "分解装备"),
        ("refine", "精炼装备一次", "精炼装备"),
    ):
        stage = store.stage("EquipmentDailyTask", stage_name)
        today = _stage_is_today(stage, anchor)
        raw_state = str(stage.get("state") or "") if today else ""
        if done or raw_state == "done":
            state, detail = "done", ""
        elif raw_state == "pending":
            state, detail = "failed", "待核对结果"
        else:
            state, detail = "pending", ""
        steps.append(
            _substep(
                step_id,
                label,
                state,
                detail=detail,
                finished=stage.get("time") if today else None,
                will_run=enabled and state != "done",
            )
        )
    return steps


def _activity_substeps(enabled: bool, done: bool, store, anchor: float) -> list[dict]:
    stages = [store.stage("ActivityDailyTask", key) for key in ("活动快速战斗", "活动普通推关")]
    stage = next((s for s in stages if s.get("state") == "pending"), None)
    if stage is None:
        stage = max(stages, key=lambda s: s.get("time", 0))
    if not stage or not stage.get("state"):
        return []
    today = activity_record_cycle(stage) == anchor
    raw_state = str(stage.get("state") or "")
    if not today and raw_state != "pending":
        return []
    evidence = stage.get("evidence") or {}
    mode = str(evidence.get("mode") or "")
    stage_num = evidence.get("stage")
    before = evidence.get("before")
    loc = f"{mode} 第{stage_num}关" if mode and stage_num else mode
    if raw_state == "pending":
        detail = (
            f"待核对 · {loc} · AP {before}"
            if loc and before is not None
            else "存在待核对的活动 AP 记录"
        )
        return [
            _substep(
                "activity_ap", "免费活动 AP", "failed",
                detail=detail, finished=stage.get("time"), will_run=enabled,
            )
        ]
    if done or raw_state in ("done", "deferred"):
        after = evidence.get("after")
        if after is None and not evidence.get("advance") and raw_state == "done":
            after = before - evidence.get("amount", 0) if type(before) is int else None
        detail = (f"{loc} · AP {before}→{after}" if loc and after is not None
                  else evidence.get("reason") or "活动尚未完成")
        if evidence.get("reason") and after is not None:
            detail += f" · {evidence['reason']}"
        return [
            _substep(
                "activity_ap", "免费活动 AP", "done" if done else "failed",
                detail=detail, finished=stage.get("time"), will_run=enabled and not done,
            )
        ]
    return []


def _child_substeps(
    child, task, name: str, enabled: bool, primary_done: bool, primary_record: dict | None,
    follow_name: str | None, follow_done: bool, follow_last: dict | None,
    store, anchor: float,
) -> list[dict]:
    cls_name = child.task_class.__name__
    steps: list[dict] = []
    if cls_name == "DailySettlementTask":
        steps.extend(
            _settlement_substeps(
                task, name, enabled, primary_done, primary_record, store, anchor,
            )
        )
    elif cls_name == "DailyTask":
        steps.extend(_daily_task_substeps(task, enabled, primary_done, store, anchor))
    elif cls_name == "EquipmentDailyTask":
        steps.extend(_equipment_substeps(enabled, primary_done, store, anchor))
    elif cls_name == "ActivityDailyTask":
        steps.extend(_activity_substeps(enabled, primary_done, store, anchor))
    elif child.follow_up:
        state, detail, finished = _run_state(primary_done, primary_record, anchor)
        steps.append(
            _substep(
                "primary",
                name,
                state,
                detail=detail,
                finished=finished,
                will_run=enabled and not primary_done,
                task_class=cls_name,
                task_name=name,
            )
        )

    if child.follow_up and follow_name:
        f_state, f_detail, f_finished = _run_state(follow_done, follow_last, anchor)
        steps.append(
            _substep(
                "follow_up",
                follow_name,
                f_state,
                detail=f_detail,
                finished=f_finished,
                will_run=enabled and f_state not in ("done", "skipped"),
                task_class=child.follow_up.task_class.__name__,
                task_name=follow_name,
            )
        )
    return steps


def find_batch(executor):
    """The 一键完成日常 task, matched by name as the Qt daily board does."""
    for task in getattr(executor, "onetime_tasks", None) or []:
        if str(getattr(task, "name", "")) == BATCH_TASK_NAME:
            return task
    return None


def completion_state(task, store=None, now: float | None = None) -> str | None:
    """``week`` (done this week), ``quota`` (today's quota used), ``today`` or None."""
    store = store or default_store()
    name = str(getattr(task, "name", ""))
    scope = configuration_scope(task)
    if name in WEEKLY_TASK_NAMES:
        if store.is_completed(name, now=now, scope=scope) and store.is_completed_this_week(
            name, now=now
        ):
            return "week"
        return "quota" if store.is_completed_today(name, now=now, scope=scope) else None
    return "today" if store.is_completed_today(name, now=now, scope=scope) else None


def batch_items(executor, store=None, now: float | None = None) -> list[dict]:
    """The batch children in run order with participation, completion and last run."""
    batch = find_batch(executor)
    if batch is None:
        return []
    store = store or default_store()
    config = getattr(batch, "config", {}) or {}
    items = []
    for child in getattr(batch, "child_tasks", ()):
        try:
            task = executor.get_task_by_class(child.task_class)
        except Exception:
            task = None
        name = str(getattr(task, "name", None) or child.config_key)
        anchor = task_day_start_ts(name, now)
        enabled = bool(config.get(child.config_key, getattr(child, "default_enabled", True)))
        primary_record = store.last_run(name)
        record = primary_record
        record_class = child.task_class.__name__
        primary_done = store.is_completed(name, now=now, scope=configuration_scope(task))
        done = primary_done
        completion = completion_state(task, store, now) if task is not None else None
        follow = None
        follow_name = None
        follow_last = None
        follow_done = False
        background = ""
        background_eta = None
        if child.follow_up:
            follow = executor.get_task_by_class(child.follow_up.task_class)
            follow_name = str(getattr(follow, "name", child.follow_up.config_key))
            follow_last = store.last_run(follow_name)
            follow_done = follow is not None and store.is_completed(
                follow_name, now=now, scope=configuration_scope(follow),
            )
            if follow_last and (not record or follow_last["finished"] >= record["finished"]):
                record = follow_last
                record_class = child.follow_up.task_class.__name__
            done = done and follow_done
            if child.follow_up.task_class.__name__ == "PVPTask":
                background, background_eta = background_summary(
                    store.stage("PVPTask", BACKGROUND_STAGE), now,
                )
                if background:
                    done = False
            if not done:
                completion = None
        substeps = _child_substeps(
            child, task, name, enabled, primary_done, primary_record,
            follow_name, follow_done, follow_last, store, anchor,
        )
        if background:
            for step in substeps:
                if step["id"] == "follow_up" and step["state"] != "failed":
                    step.update(state="background", detail=background, finished=None,
                                will_run=False)
        last = None
        if record is not None:
            last = {
                "finished": record["finished"],
                "duration": record.get("duration"),
                "ok": bool(record.get("ok")),
                "status": str(record.get("status") or ""),
            }
            if record.get("skipped"):
                last["skipped"] = True
            if child.follow_up:
                last["task_class"] = record_class
        items.append(
            {
                "key": child.config_key,
                "name": getattr(task, "daily_display_name", name),
                "enabled": enabled,
                "done": bool(done),
                "completion": completion,
                "weekly": name in WEEKLY_TASK_NAMES,
                "last": last,
                "substeps": substeps,
                "background_pvp": background,
                "background_eta": background_eta,
            }
        )
    return items


def refresh_times(now: float | None = None) -> dict:
    """Next Beijing-time refreshes: dailies, collection quotas and collection resources."""
    return {
        "daily": next_daily_anchor_ts(now),
        "collection_quota": next_daily_anchor_ts(now, refresh_hour=COLLECTION_REFRESH_HOUR),
        "collection_week": next_weekly_anchor_ts(now, refresh_hour=COLLECTION_REFRESH_HOUR),
    }


def today_summary(executor, store=None, now: float | None = None) -> dict:
    """Build the daily board state including participation, progress, and refresh times.

    @param executor Task executor exposing ``onetime_tasks`` and ``get_task_by_class``.
    @param store Optional RunHistoryStore override; defaults to the process store.
    @param now Optional epoch timestamp override.
    @returns Summary dictionary with ``batch``, ``items``, ``skipped``, and ``refresh`` keys.
    """
    batch = find_batch(executor)
    config = getattr(batch, "config", {}) or {}
    skipped = getattr(batch, "skip_reasons", None)
    return {
        "batch": None
        if batch is None
        else {
            "name": str(batch.name),
            "enabled": bool(config.get("启用", True)),
            "auto_start": bool(config.get("启动自动执行日常", False)),
            "shutdown": bool(config.get("完成日常后自动关机", False)),
        },
        "items": batch_items(executor, store, now),
        "skipped": skipped() if callable(skipped) else {},
        "refresh": refresh_times(now),
    }
