"""Run one daily batch of event quick battles."""

from datetime import datetime, timedelta
from time import monotonic, time

from src.diagnostics.runtime import capture_failure_frame
from src.icons import TaskIcon
from src.interaction.BD2Interaction import InputTargetChanged, UnsentInputRetry
from src.tasks import run_history
from src.tasks.BaseBD2Task import BaseBD2Task
from src.utils.activity_screen import (
    ACTIVITY_DAILY_NAME,
    ACTIVITY_DAILY_OWNER,
    ACTIVITY_DESCRIPTION,
    ADVANCE_STEP,
    AP_COUNTER,
    DEFEAT_FALLBACK_RETRY,
    DEFEAT_FALLBACK_TITLE,
    DEFEAT_TITLE,
    FREE_AP_SWITCH,
    HOME_BANNER_ROI,
    MODES,
    QUICK_BATTLE_STEP,
    QUICK_BUTTON_BOUNDS,
    QUICK_BUTTON_TEXT_BOUNDS,
    QUICK_ONLY,
    STAGE_LIST,
    STAGES,
    ActivityScreen,
)
from src.utils.calibration import FHD_1080
from src.utils.image_utils import crop_relative, points_within
from src.utils.ocr_utils import normalize_ocr_text
from src.utils.user_action_hint import report_user_action

STAGE_ROW_SPACING = 0.0915
STAGE_ROW_OFFSETS = (0.0, -0.006, 0.006, -0.012, 0.012)
STAGE_NUMBER_CROP = (0.1275, 0.1495, 0.021)
STAGE_SINGLE_DIGIT_CROP = (0.137, 0.147, 0.019)
STAGE_TWO_DIGIT_CROP = (0.128, 0.1535, 0.023)
STAGE_DIGIT_MIN_CONFIDENCE = 0.88
ACKNOWLEDGED_AP_DAY = "已人工核对的活动AP日期"
DEFEAT_FALLBACK_PATTERN = (
    r"[^a-z0-9\u4e00-\u9fff]*(?:战败|战斗失败|未能通关|defeat)[^a-z0-9\u4e00-\u9fff]*"
)


def _activity_cycle():
    return run_history.task_day_start_ts(ACTIVITY_DAILY_NAME)


def _record_cycle(record):
    return run_history.activity_record_cycle(record)


def _pending_activity():
    return run_history.default_store().pending_stages(ACTIVITY_DAILY_OWNER, "")


def activity_ap_needs_review(config):
    try:
        records = _pending_activity()
    except RuntimeError:
        return True
    current = _activity_cycle()
    return any((cycle := _record_cycle(r)) is None or cycle >= current for r in records.values())


class ActivityDailyTask(BaseBD2Task):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = ACTIVITY_DAILY_NAME
        self.description = ACTIVITY_DESCRIPTION
        self.icon = TaskIcon.FLAG
        self.group_name = "日常/周常"
        self.group_icon = TaskIcon.CALENDAR
        self.visible = True
        self.default_config.update({
            "启用": True, ACKNOWLEDGED_AP_DAY: "", "未通关时自动推关": True,
        })
        self.config_type[ACKNOWLEDGED_AP_DAY] = {"hidden": True}

    def _read_activity(self):
        frame = self.capture_frame()
        return ActivityScreen(frame, self.ocr(frame=frame, threshold=0.55, target_height=1080))

    def _wait_activity(self, predicate, timeout=6.0):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            view = self._read_activity()
            if predicate(view):
                return view
            self.sleep(0.35)
        return None

    def _navigate_activity(self, view, target, source, name, *, settle=1.5, budget=None,
                           unknown_limit=10):
        """Retry a stable source control; after leaving it, only observe the transition."""
        started = monotonic()
        first_budget = 10 if budget is None else budget
        deadline = started + (60 if view.loading else first_budget)
        stable_since = unknown_since = last_point = None
        last_click = None
        attempts = target_frames = 0
        left_source = False
        retry = UnsentInputRetry()
        while monotonic() < deadline:
            now = monotonic()
            if target(view):
                target_frames += 1
                if target_frames >= 2:
                    return view
            else:
                target_frames = 0
            point = source(view) if not target_frames and not left_source else None
            loading = view.loading if not point and not target_frames else False
            if point:
                unknown_since = None
                same = points_within(point, last_point, .005)
                stable_since = stable_since if same else now
                last_point = point
                if attempts >= 3 and now - last_click >= 8:
                    self.info_set("活动战斗入口", f"{name}：入口未响应")
                    return None
                if (now - stable_since >= settle and attempts < 3
                        and (last_click is None or now - last_click >= 3)):
                    try:
                        retry.call(self.operate_click, *point, name=name, down_time=.12,
                                   require_fresh_target=True)
                    except InputTargetChanged as error:
                        if not retry.allow(error):
                            raise
                        # An unsent click used none of the budget; retry.allow bounds the repeats.
                        stable_since = last_point = None
                        deadline = max(deadline, monotonic() + first_budget)
                    else:
                        if not attempts and budget is None:
                            deadline = monotonic() + 60
                        attempts += 1
                        last_click = monotonic()
                        self.info_set("活动战斗入口", f"{name}（{attempts}/3）")
            else:
                if attempts:
                    left_source = True
                stable_since = last_point = None
                if loading or target_frames:
                    unknown_since = None
                else:
                    unknown_since = now if unknown_since is None else unknown_since
                    if now - unknown_since >= unknown_limit:
                        self.info_set("活动战斗入口", f"{name}：目标页面未确认")
                        return None
                if loading:
                    self.info_set("活动战斗入口", f"{name}：等待加载")
            self.sleep(.5)
            view = self._read_activity()
        self.info_set("活动战斗入口", f"{name}：加载或页面切换超时")
        return None

    def _region(self, view, bounds, name, threshold=0.55):
        x, y, to_x, to_y = bounds
        boxes = self.ocr(
            x=x,
            y=y,
            to_x=to_x,
            to_y=to_y,
            frame=view.frame,
            threshold=threshold,
            name=name,
        )
        return ActivityScreen(view.frame, boxes)

    def _ap(self, view):
        return view.ap or self._region(view, AP_COUNTER, "活动AP").ap

    def _submission_window(self, duration=60):
        now = time()
        moment = datetime.fromtimestamp(now, run_history.BEIJING_TZ)
        refresh = moment.replace(hour=8, minute=0, second=0, microsecond=0)
        if refresh - timedelta(minutes=2) <= moment < refresh + timedelta(minutes=2):
            return (refresh + timedelta(minutes=2)).timestamp()
        if refresh <= moment:
            refresh += timedelta(days=1)
        if now + duration >= refresh.timestamp() - 120:
            return refresh.timestamp() + 120
        return None

    def _defer(self, reason, *, step=QUICK_BATTLE_STEP, evidence=None, scope=None):
        if _pending_activity():
            return self._stop(reason)
        scope = scope or str(_activity_cycle())
        old = run_history.read_stage(self, step)
        previous = old.get("evidence", {}) if _record_cycle(old) == float(scope) else {}
        run_history.save_stage(self, step, "deferred", scope=scope,
                               evidence={**previous, **(evidence or {}), "reason": reason})
        self.info_set("活动跳过原因", reason)
        self.info_set("状态", f"每日活动未完成：{reason}")
        return False

    def _allow_submission(self, duration=60):
        if _pending_activity():
            return self._stop("存在活动AP待核对记录，禁止新的资源提交")
        retry_at = self._submission_window(duration)
        if retry_at is not None:
            return self._defer("等待活动AP刷新后执行", evidence={"retry_at": retry_at})
        return True

    def _start_spend(self, step, cycle, evidence):
        if _pending_activity():
            raise RuntimeError("活动已有待核对扣款，停止新提交")
        previous = run_history.read_stage(self, step)
        if _record_cycle(previous) == float(cycle):
            old = previous.get("evidence", {})
            history = old.get("history", [])
            if "amount" in old:
                evidence["history"] = [*history, {k: v for k, v in old.items() if k != "history"}]
        run_history.save_stage(self, step, "pending", scope=cycle, evidence=evidence)

    def _back_to_menu(self, view):
        return self._navigate_activity(
            view, lambda v: bool(v.menu_back),
            lambda v: v.battle_back if v.stage_page else None,
            "退出活动战斗列表",
        )

    def _home_banner_point(self, view):
        if view.banner:
            return view.banner, None
        region = self._region(view, HOME_BANNER_ROI, "每日活动入口横幅")
        return region.banner, region.labels

    def _open_menu(self, view):
        if view.menu_back:
            return view
        if view.stage_page:
            return self._back_to_menu(view)
        if view.dialog:
            target = view.dialog
            view = self._navigate_activity(
                view, lambda v: v.stage_page == target,
                lambda v: v.dialog_cancel, "关闭活动快速战斗弹窗",
            )
            return self._back_to_menu(view) if view else None
        if view.loading:
            return self._navigate_activity(
                view, lambda v: bool(v.menu_back), lambda v: None, "等待活动页面",
            )
        if not (self._frame_confirms_home(view.frame, "每日活动入口") or self.recover_daily_home()):
            return None

        def banner(v):
            if not self._frame_confirms_home(v.frame, "每日活动入口"):
                return None
            point, labels = self._home_banner_point(v)
            if labels is not None:
                self.info_set("每日活动入口 OCR", " ".join(text for text, _ in labels) or "-")
            return point

        return self._navigate_activity(
            self._read_activity(), lambda v: bool(v.menu_back), banner, "打开每日活动",
        )

    def _open_mode(self, menu, mode):
        return self._navigate_activity(
            menu, lambda v: v.stage_page is not None and v.stage_page[0] == mode,
            lambda v: v.menu[mode] if v.menu_back else None, f"打开{mode}",
        )

    def _stage_rows(self, view, stage):
        rows = view.stage_rows()
        if stage not in rows:
            cropped = self._region(view, STAGE_LIST, "活动关卡列表").stage_rows()
            rows.update({number: point for number, point in cropped.items() if number not in rows})
        if not rows and view.height < FHD_1080.height and view.stage_page:
            boxes = self._shared_vision().ocr_boxes(
                view.frame, "活动关号放大", relative_roi=STAGE_LIST,
                ocr_scale=2, target_height=0, minimum_threshold=.55,
            )
            enlarged = ActivityScreen(view.frame, boxes).stage_rows()
            selected = view.stage_page[1]
            if selected in enlarged:
                rows[selected] = enlarged[selected]
        if len(rows) < 2:
            return rows
        # Keep anchors shared by the longest chains consistent with the game's row pitch.
        chains = []
        for number in sorted(rows, key=lambda n: rows[n][1]):
            compatible = [path for path in chains if number > path[-1]
                          and .075 <= (rows[number][1] - rows[path[-1]][1])
                          / (number - path[-1]) <= .112]
            longest = max(map(len, compatible), default=0)
            chains.extend([*path, number] for path in compatible if len(path) == longest)
            if not compatible:
                chains.append([number])
        longest = max(map(len, chains))
        anchors = set.intersection(*(set(path) for path in chains if len(path) == longest))
        return {n: rows[n] for n in anchors}

    def _read_stage_digit(self, view, rows, stage):
        if not rows:
            return None
        # Anchor the search to a recognized row, including when it is the only one.
        anchor = min(rows, key=lambda number: abs(number - stage))
        expected_y = rows[anchor][1] + (stage - anchor) * STAGE_ROW_SPACING
        _, top, _, bottom = STAGE_LIST
        centers = [
            expected_y + offset for offset in STAGE_ROW_OFFSETS
            if top + 0.023 <= expected_y + offset <= bottom - 0.023
        ]
        if not centers:
            return None
        # A single digit leaves the adjacent chevron exposed in the wider crop.
        verify_crop = STAGE_SINGLE_DIGIT_CROP if stage < 10 else STAGE_TWO_DIGIT_CROP
        digit_crops = (STAGE_NUMBER_CROP, verify_crop)
        crops = [
            crop_relative(view.frame, (left, y - radius, right, y + radius))
            for y in centers
            for left, right, radius in digit_crops
        ]
        # Run recognition on the row crops directly. The text detector can omit
        # unselected digits even when given a small crop of the correct row.
        reads = self.executor.ocr_lib().ocr(crops, det=False, cls=False)[0]
        if len(reads) != len(crops):
            return None
        count = len(digit_crops)
        for index, y in enumerate(centers):
            row_reads = reads[index * count:(index + 1) * count]
            if all(
                confidence >= STAGE_DIGIT_MIN_CONFIDENCE
                and normalize_ocr_text(text).rstrip(">»〉》+") == str(stage)
                for text, confidence in row_reads
            ):
                return 0.142, y
        return None

    @staticmethod
    def _stage_point(rows, stage):
        if stage in rows:
            return rows[stage]
        if len(rows) < 2:
            return None
        # The visible rows are evenly spaced. A tap is checked against the detail title.
        first, last = min(rows), max(rows)
        if not first - 1 <= stage <= last + 1:
            return None
        first_x, first_y = rows[first]
        spacing = (rows[last][1] - first_y) / (last - first)
        y = first_y + (stage - first) * spacing
        if (
            0.081 <= spacing <= 0.105
            and 0.108 < y < 0.97
            and all(
                abs(row_y - (first_y + (number - first) * spacing)) < 0.026
                for number, (_, row_y) in rows.items()
            )
        ):
            return first_x, y
        return None

    def _select_stage(self, view, mode, stage):
        target = (mode, stage)
        natural_direction = -1 if stage == 15 else 1
        last_scroll = None
        retry = UnsentInputRetry()
        attempt = 0
        while attempt < 7:
            if view.stage_page is None or view.stage_page[0] != mode:
                return None
            rows = self._stage_rows(view, stage)
            point = self._stage_point(rows, stage)
            if point is None:
                point = self._read_stage_digit(view, rows, stage)
                if point:
                    self.info_set("活动找关", f"{mode}{stage}关 · 局部关号复核")
            if point:
                try:
                    retry.call(
                        self.operate_click,
                        *point,
                        name=f"查看{mode}{stage}关",
                        down_time=0.10,
                        after_sleep=0.65,
                        require_fresh_target=True,
                    )
                except InputTargetChanged as error:
                    if not retry.allow(error):
                        raise
                    self.sleep(0.2)
                    view = self._read_activity()
                    continue
                retry = UnsentInputRetry()
                selected = self._wait_activity(
                    lambda screen: screen.stage_page == target, timeout=3
                )
                if selected:
                    return selected
                view = self._read_activity()
                if view.stage_page == target:
                    return view
                if view.stage_page is None or view.stage_page[0] != mode:
                    return None
                rows = self._stage_rows(view, stage)
            if attempt == 6:
                break
            if rows and stage > max(rows):
                direction = -1
            elif rows and stage < min(rows):
                direction = 1
            else:
                direction = natural_direction if attempt < 3 else -natural_direction
            row_positions = tuple(sorted((number, round(y, 2)) for number, (_, y) in rows.items()))
            self.info_set("活动找关", f"{mode}{stage}关 · 左列可见 {sorted(rows)}")
            if last_scroll == (direction, row_positions):
                # Some scroll views only move after dragging inside the left column.
                top, bottom = round(view.height * 0.32), round(view.height * 0.76)
                start_y, end_y = (bottom, top) if direction < 0 else (top, bottom)
                x = round(view.width * 0.155)
                self.drag_client((x, start_y), (x, end_y), duration=0.45, after_sleep=0.55)
                last_scroll = None
            else:
                self.scroll_client((0.155, 0.53), direction, count=3, after_sleep=0.55)
                last_scroll = (direction, row_positions)
            view = self._read_activity()
            attempt += 1
        return None

    def _quick_stage(self, target):
        previous_button = None
        unread = ""

        def stable(view):
            nonlocal previous_button, unread
            button = None
            if view.stage_page == target:
                button = (
                    view.quick_button()
                    or self._region(view, QUICK_BUTTON_BOUNDS, "活动快速战斗按钮").quick_button()
                )
                if button is None:
                    narrow = self._region(
                        view, QUICK_BUTTON_TEXT_BOUNDS, "活动快速战斗文字复核", threshold=0.45,
                    )
                    button = narrow.quick_button()
                    if button is None:
                        unread = f"按钮未读出，文字={[text for text, _ in narrow.labels]}"
            else:
                unread = f"关卡页={view.stage_page}，目标={target}"
            confirmed = (
                button is not None
                and previous_button is not None
                and button[0] == previous_button[0]
            )
            previous_button = button
            return confirmed

        view = self._wait_activity(stable, timeout=4)
        if view is None:
            self.info_set("活动速战复核", unread or "按钮状态未连续两帧一致")
            return None
        return view, previous_button

    def _battle_dialog(self, target, point):
        self.operate_click(*point, name="打开活动快速战斗", after_sleep=0.65)
        view = self._wait_activity(lambda screen: screen.dialog == target)
        if view and view.free_only() is False:
            self.operate_click(*FREE_AP_SWITCH, name="仅使用免费活动AP", after_sleep=0.55)
            view = self._wait_activity(
                lambda screen: screen.dialog == target and screen.free_only() is True
            )
        return view if view and view.free_only() is True else None

    def _confirm_spend(self, evidence):
        mode, before, capacity, amount = (
            evidence.get(key) for key in ("mode", "before", "capacity", "amount")
        )
        if mode not in MODES or not (
            all(type(number) is int for number in (before, capacity, amount))
            and 0 < amount <= before <= capacity
        ):
            return False
        expected = (before - amount, capacity)
        matching_frames = result_frames = clicks = 0
        deadline = self._active_time(monotonic) + 16
        submitted_cycle = evidence.get("cycle", _activity_cycle())
        retry = UnsentInputRetry()

        def relocate():
            if self._active_time(monotonic) >= deadline:
                return None
            return self._read_activity().result[1]

        while self._active_time(monotonic) < deadline:
            if _activity_cycle() != submitted_cycle:
                return False
            view = self._read_activity()
            if view.stage_page and view.stage_page[0] == mode and self._ap(view) == expected:
                matching_frames += 1
                if matching_frames >= 2:
                    self.info_set("活动AP复核", f"{before} → {expected[0]}，已扣除 {amount}")
                    return True
            else:
                matching_frames = 0
            _, dismiss = view.result
            result_frames = result_frames + 1 if dismiss else 0
            if dismiss and result_frames >= 2 and clicks < 3:
                result_frames = 0
                try:
                    retry.call(self.operate_click, *dismiss, name="关闭活动战斗结果",
                               after_sleep=1.2, retry_target=relocate)
                except InputTargetChanged as error:
                    if not error.input_not_dispatched:
                        raise
                    if not retry.allow(error):
                        return False
                    self.info_set("输入恢复", "活动奖励关闭未发送，重新识别")
                    self.sleep(.3)
                    continue
                clicks += 1
            self.sleep(0.4)
        return False

    def _submit_with_unsent_retry(self, submit, retry):
        while True:
            try:
                return retry.call(submit)
            except InputTargetChanged as error:
                if not error.input_not_dispatched:
                    raise
                if not retry.allow(error):
                    return False
                self.sleep(.3)

    def _fight(self, view, point, ap, cycle):
        target = view.stage_page
        if not target or target[0] not in MODES or target[1] not in STAGES:
            return self._stop("快速战斗只允许活动 15、10、5 关")
        if not self._allow_submission():
            return False
        dialog = self._battle_dialog(target, point)
        if dialog is None or dialog.max_button() is None:
            return self._stop("快速战斗弹窗或免费活动AP开关未确认")
        self.operate_click(*dialog.max_button(), name="活动快速战斗 MAX", after_sleep=0.6)
        amount, capacity = ap

        def verified(screen):
            if screen.dialog != target or screen.free_only() is not True:
                return False
            submission = screen.submission()
            return submission is not None and submission[0] == amount and self._ap(screen) == ap

        ready = self._wait_activity(verified)
        if ready is None or str(_activity_cycle()) != cycle:
            return self._stop("MAX 次数、AP费用或日常周期未通过提交复核")
        evidence = {
            "mode": target[0],
            "stage": target[1],
            "before": amount,
            "capacity": capacity,
            "amount": amount,
            "submitted_at": time(),
            "cycle": float(cycle),
        }
        self._start_spend(QUICK_BATTLE_STEP, cycle, evidence)
        pending = run_history.read_stage(self, QUICK_BATTLE_STEP)
        retry = UnsentInputRetry()

        def submit():
            nonlocal ready
            screen = ready if ready is not None else self._wait_activity(verified)
            ready = None
            if (screen is None or str(_activity_cycle()) != cycle
                    or self._submission_window() is not None
                    or run_history.read_stage(self, QUICK_BATTLE_STEP) != pending):
                return False
            self.operate_click(
                *screen.submission()[1],
                name=f"快速战斗 {amount} 次",
                after_sleep=1.0,
                require_fresh_target=True,
            )
            return True

        sent = self._submit_with_unsent_retry(submit, retry)
        if not sent:
            run_history.default_store().retire_stages(
                run_history.stage_owner(self), {QUICK_BATTLE_STEP: pending},
                "提交前输入环境变化，快速战斗点击未发送",
            )
            return self._stop("提交快速战斗前输入环境变化，本次点击尚未发送")
        if not self._confirm_spend(evidence):
            return self._stop("已提交快速战斗，活动AP扣除仍待核对")
        run_history.save_stage(self, QUICK_BATTLE_STEP, "done", scope=cycle,
                               evidence={**evidence, "after": 0})
        return self._complete(f"{target[0]}{target[1]}关快速战斗 {amount} 次完成")

    def _stop(self, reason, *, exit_evidence=None):
        self.info_set("状态", f"每日活动未完成：{reason}。")
        self.log_warning(reason)
        if exit_evidence is None:
            capture_failure_frame(self, "activity_daily_failed")
        else:
            self.log_warning(f"活动退出复核：{exit_evidence}")
            capture_failure_frame(
                self, "activity_home_unconfirmed", recognition=exit_evidence, terminal=True,
            )
        return False

    def _repeat_charge(self, view):
        result = view.repeat_submission()
        if not result or view.height > 720:
            return result
        boxes = self._shared_vision().ocr_boxes(
            view.frame, "自动战斗费用", relative_roi=(.553, .742, .60, .785),
            ocr_scale=3, target_height=0, minimum_threshold=.55,
        )
        numbers = [box.name.strip() for box in boxes if box.name.strip().isdecimal()]
        return (int(numbers[0]), result[1]) if len(numbers) == 1 else None

    def _milestone_cleared(self, target):
        checked = self._quick_stage(target)
        if checked and checked[1][0]:
            return True, checked[0]
        view = checked[0] if checked else None
        if view is not None and getattr(view, "cleared_stage", False):
            return True, view
        return False, view

    def _frontier(self, view):
        mode, selected = view.stage_page
        unknown = ("unknown", None)
        def select(number):
            nonlocal view
            if view.stage_page != (mode, number):
                view = self._select_stage(view, mode, number)
            return view

        if view.advance_entry:
            milestone = (selected - 1) // 5 * 5
            if milestone:
                if not select(milestone):
                    return unknown
                cleared, _ = self._milestone_cleared((mode, milestone))
                if not cleared:
                    return unknown
            if selected - 1 > milestone:
                if not select(selected - 1) or not view.cleared_non_milestone:
                    return unknown
            if select(selected) and view.advance_entry:
                return "frontier", view
            return unknown

        for milestone in (15, 10, 5):
            if not select(milestone):
                return unknown
            cleared, checked_view = self._milestone_cleared((mode, milestone))
            if cleared:
                if milestone == 15:
                    return "all_cleared", checked_view
                break
        else:
            milestone = 0
        for number in range(milestone + 1, milestone + 6):
            if not select(number):
                break
            if view.advance_entry:
                return "frontier", view
            if number % 5 == 0:
                cleared, _ = self._milestone_cleared((mode, number))
                if not cleared:
                    break
            elif not view.cleared_non_milestone:
                break
        return unknown

    def _advance(self, view, ap, cycle):
        self._advance_remainder = None
        mode, number = target = view.stage_page
        if mode not in MODES:
            return self._stop("活动推关模式未确认")
        expected = min(ap[0], 16 - number)
        if expected <= 0:
            return self._stop("活动推关目标关号异常")
        budget = 240 * expected + 60
        if not self._allow_submission(budget):
            return False
        if not view.advance_entry or not ap[0] or self._ap(view) != ap:
            return self._stop("推关前的关卡入口或免费 AP 未确认")
        self.operate_click(*view.advance_entry, name="活动自动战斗设置", after_sleep=.6)
        dialog = self._wait_activity(lambda v: v.repeat_target == target)
        switch = dialog.repeat_free_switch() if dialog else None
        if switch and not switch[0]:
            self.operate_click(*switch[1], name="仅使用免费活动AP", after_sleep=.5)
            dialog = self._wait_activity(lambda v: v.repeat_target == target
                                         and v.repeat_free_switch() and v.repeat_free_switch()[0])
        first = self._repeat_charge(dialog) if dialog else None
        if not first or first[0] != 1:
            return self._stop("自动战斗单价或免费开关未确认")
        _, maximum = dialog.find("max", (.55, .38, .66, .47))
        if not maximum:
            return self._stop("自动战斗次数设置未确认")
        self.operate_click(*maximum, name="自动战斗 MAX", after_sleep=.5)
        allowed_costs = {expected, ap[0]}
        submission = None

        def verified(view):
            nonlocal submission
            charge = self._repeat_charge(view)
            if (charge and charge[0] in allowed_costs and view.repeat_target == target
                    and view.repeat_free_switch() and view.repeat_free_switch()[0]
                    and self._ap(view) == ap):
                submission = charge
                return True
            return False

        ready = self._wait_activity(verified)
        if not ready or not submission or str(_activity_cycle()) != cycle:
            return self._stop("自动战斗费用与当前免费 AP 未能核对")
        evidence = dict(mode=mode, stage=number, before=ap[0], capacity=ap[1],
                        amount=expected, dialog_cost=submission[0],
                        advance=True, submitted_at=time(), cycle=float(cycle))
        self._start_spend(ADVANCE_STEP, cycle, evidence)
        pending = run_history.read_stage(self, ADVANCE_STEP)

        def same_record():
            return (str(_activity_cycle()) == cycle
                    and self._submission_window(budget) is None
                    and run_history.read_stage(self, ADVANCE_STEP) == pending)

        retry = UnsentInputRetry()

        def submit():
            nonlocal ready
            screen = ready if ready is not None else self._wait_activity(verified)
            ready = None
            if screen is None or not same_record() or submission[0] != evidence["dialog_cost"]:
                return False
            return self.operate_click(
                *submission[1], name="开始活动自动战斗", after_sleep=.8,
                require_fresh_target=True, retry_guard=same_record,
            ) is not False

        sent = self._submit_with_unsent_retry(submit, retry)
        if not sent:
            run_history.default_store().retire_stages(
                run_history.stage_owner(self), {ADVANCE_STEP: pending},
                "提交前输入环境变化，自动战斗点击未发送",
            )
            return self._stop("提交自动战斗前输入环境变化，本次点击尚未发送")
        return self._wait_advance(evidence, cycle, step=ADVANCE_STEP)

    def _wait_advance(self, evidence, cycle, *, step=QUICK_BATTLE_STEP):
        self._advance_remainder = None
        mode = evidence.get("mode", "普通战斗")
        if mode not in MODES:
            return self._stop("上次活动推关记录模式异常")
        before, capacity, amount = (evidence[key] for key in ("before", "capacity", "amount"))
        elapsed = max(0, time() - evidence.get("submitted_at", time()))
        # Inspect a recovered result for one navigation budget, not a fresh battle chain.
        deadline = monotonic() + max(60, 240 * amount + 60 - elapsed)
        previous = stable_since = unknown_since = None
        defeat_calm = 0
        is_defeated = bool(evidence.get("defeated"))
        while monotonic() < deadline and str(_activity_cycle()) == cycle:
            view = self._read_activity()
            words = " ".join(text for text, _ in view.labels)
            if any(word in words for word in ("购买", "钻石不足", "活动ap不足")):
                _, cancel = view.find("取消", (.30, .45, .62, .85))
                if cancel:
                    self.operate_click(*cancel, name="取消资源购买", after_sleep=.5,
                                       require_fresh_target=True)
                return self._stop("自动战斗资源提示，扣款仍待核对")
            progress = view.advance_progress
            is_running = view.advancing
            if progress:
                self.info_set("活动推关进度", f"{progress[0]} / {progress[1]}")
            advance_outcome = view.advance_result
            defeat_back = getattr(view, "advance_defeat", None)
            is_defeat_fallback = (
                not is_running and not defeat_back and (
                    view.find(DEFEAT_FALLBACK_PATTERN, DEFEAT_FALLBACK_TITLE)[1]
                    or (not advance_outcome and view.find("重新挑战", DEFEAT_FALLBACK_RETRY)[1])
                )
            )
            defeat_calm = defeat_calm + 1 if is_defeat_fallback else 0
            if defeat_calm >= 2:
                return self._stop("检测到战斗失败画面，等待安全退出后核对AP")
            if advance_outcome or defeat_back:
                returned = self._return_from_advance_result(
                    view, evidence, cycle, step, mode, before, capacity, amount,
                    advance_outcome, defeat_back,
                )
                if returned is None:
                    return False
                view = returned
                is_defeated = is_defeated or bool(defeat_back)
                is_running = False
                unknown_since = None
            ap = self._read_stable_advance_ap(view, is_running, mode, capacity)
            now = monotonic()
            if ap and ap[1] == capacity and before - amount <= ap[0] <= before:
                stable_since = stable_since if ap == previous else now
                unknown_since = None
                if now - stable_since >= 3:
                    return self._finalize_advance_ap(
                        view, evidence, cycle, step, mode, before, capacity, amount,
                        ap, is_defeated,
                    )
            else:
                stable_since = None
                # Unknown recovery pages do not restart a full multi-battle timeout.
                unknown_since = None if (is_running or view.loading) else (
                    now if unknown_since is None else unknown_since
                )
                if unknown_since is not None and now - unknown_since >= 20:
                    return self._stop("活动自动战斗当前页面不明，扣款仍待核对")
            previous = ap
            self.sleep(1)
        return self._stop("活动自动战斗结束或扣款未确认")

    def _return_from_advance_result(
        self, view, evidence, cycle, step, mode, before, capacity, amount, result, defeat_back,
    ):
        outcome = "战败" if defeat_back else "胜利"
        first, last = evidence["stage"], min(15, evidence["stage"] + amount - 1)
        if result and (result[0][0] != mode or not first <= result[0][1] <= last):
            self._stop("活动胜利关卡与上次推关记录不符，扣款仍待核对")
            return None
        result_ap = result_ap_since = None
        last_diag = ""

        def describe_candidate(candidate, cand_result, back, balance):
            labels = getattr(candidate, "labels", ())
            if defeat_back:
                left, top, right, bottom = DEFEAT_TITLE
                roi_labels = [
                    text for text, (x, y) in labels
                    if left < x < right and top < y < bottom
                ][:6]
            else:
                roi_labels = [
                    text for text, (x, y) in labels
                    if 0.68 < x < 0.88 and 0.02 < y < 0.24
                ][:6]
            ap_text = balance if back else getattr(candidate, "ap", None)
            parts = [
                f"result={cand_result[0] if cand_result else None}",
                f"back={'ok' if back else None}",
                f"ap={ap_text}",
                f"stage={getattr(candidate, 'stage_page', None)}",
            ]
            if not back and roi_labels:
                parts.append(f"labels={roi_labels}")
            return ", ".join(parts)

        def result_return(candidate):
            nonlocal result_ap, result_ap_since, last_diag
            cand_result = candidate.advance_result
            if defeat_back:
                back = getattr(candidate, "advance_defeat", None)
            elif cand_result and cand_result[0][0] == mode and first <= cand_result[0][1] <= last:
                back = cand_result[1]
            else:
                back = None
            balance = self._ap(candidate) if back else None
            last_diag = describe_candidate(candidate, cand_result, back, balance)
            if (not balance or balance[1] != capacity
                    or not before - amount <= balance[0] <= before):
                result_ap = result_ap_since = None
                return None
            now = monotonic()
            result_ap_since = result_ap_since if balance == result_ap else now
            result_ap = balance
            if now - result_ap_since >= 1.5:
                if defeat_back and not evidence.get("defeated"):
                    # Persist before returning so a restart on the list keeps the outcome.
                    evidence["defeated"] = True
                    run_history.save_stage(self, step, "pending", scope=cycle,
                                           evidence=evidence)
                return back
            return None

        returned = self._navigate_activity(
            view, lambda v: bool(v.stage_page and v.stage_page[0] == mode),
            result_return, f"{'战败' if defeat_back else ''}返回活动{mode}列表",
            settle=0.0, budget=20.0, unknown_limit=20.0,
        )
        if returned is None:
            if last_diag:
                self.info_set("活动结算复核", last_diag)
                self.log_warning(f"活动{outcome}页返回复核：{last_diag}")
            self._stop(f"活动{outcome}页免费AP或返回列表未确认，扣款仍待核对")
            return None
        return returned

    def _read_stable_advance_ap(self, view, running, mode, capacity):
        if running or not view.stage_page or view.stage_page[0] != mode:
            return None
        ap = self._ap(view)
        if ap != (0, capacity) and not (
                view.advance_entry or view.quick_button() is not None
                or getattr(view, "cleared_stage", False)):
            return None
        return ap

    def _finalize_advance_ap(
        self, view, evidence, cycle, step, mode, before, capacity, amount, ap, defeated,
    ):
        result = {**evidence, "after": ap[0]}
        if defeated:
            result["defeated"] = True
        if ap[0] > before - amount or (defeated and ap[0] > 0):
            reason = (f"{mode}自动推关中途战败，免费 AP {before} → {ap[0]}，"
                      "剩余AP已保留待手动处理") if defeated else (
                "自动战斗未消耗结束，需手动重试" if ap[0] == before
                else "自动战斗部分消耗，剩余AP需手动确认后重试")
            result.update(partial=True, reason=reason)
            run_history.save_stage(self, step, "deferred", scope=cycle,
                                   evidence=result)
            self.info_set("活动跳过原因", result["reason"])
            self.info_set("状态", f"活动未完成，免费 AP {before} → {ap[0]}")
            return False
        run_history.save_stage(self, step, "done", scope=cycle, evidence=result)
        if ap[0] == 0:
            return self._complete(f"活动自动推关结束，免费 AP {before} → {ap[0]}")
        self._advance_remainder = (view, ap)
        self.info_set("状态", f"{mode}已推通至第15关，剩余免费 AP {ap[0]}/{capacity}")
        return True

    def _complete(self, reason):
        self.info_set("状态", reason)
        self.log_completion(reason)
        return True

    @property
    def waits_for_login(self):
        return not activity_ap_needs_review(self.config)

    def recover_daily_home(self) -> bool:
        return not activity_ap_needs_review(self.config) and super().recover_daily_home()

    def _quick_battle_ladder(self, page, ap, cycle):
        """Without auto-advance, use the best stage that still offers quick battle."""
        current = page
        challenge_15_cleared = False
        for mode in MODES:
            if mode != QUICK_ONLY[0]:
                menu = self._back_to_menu(current)
                current = self._open_mode(menu, mode) if menu else None
                if current is None:
                    return self._stop(f"无法进入{mode}列表")
                if self._ap(current) != ap:
                    return self._stop(f"{mode}列表的活动AP发生变化或读数不明")
            for stage in STAGES:
                target = (mode, stage)
                selected = current if current.stage_page == target else self._select_stage(
                    current, mode, stage)
                if selected is None:
                    return self._defer(f"未能确认选中{mode}{stage}关，停止降档速战")
                current = selected
                confirmed = self._quick_stage(target)
                if confirmed is None:
                    return self._defer(f"{mode}{stage}关速战状态未确认")
                current, (enabled, point) = confirmed
                if self._ap(current) != ap:
                    return self._stop("活动AP在选择关卡时发生变化或读数不明")
                if enabled:
                    return self._fight(current, point, ap, cycle)
                if target == QUICK_ONLY and getattr(current, "cleared_stage", False):
                    challenge_15_cleared = True
                self.info_set("活动找关", f"{mode}{stage}关不可速战，继续找下一档")
        if challenge_15_cleared:
            report_user_action(
                self,
                "挑战战斗15关已通关但未满三星（未解锁快速战斗）",
                "请手动补齐挑战目标后重试",
            )
            return self._defer(
                "挑战战斗15关已通关但未满三星（未解锁快速战斗），"
                "且其余 15/10/5 关均不可速战，请手动补齐挑战目标",
                step=QUICK_BATTLE_STEP,
            )
        return self._defer("挑战/普通 15、10、5 关均不可速战，未开启自动推关")

    def run(self):
        """Run daily event quick battles (or auto-advance) and restore home.

        @returns True when completed and home is confirmed, False otherwise.
        """
        if not bool(self.config.get("启用", True)):
            return False
        completed = self._run_activity()
        self._activity_exit_trace = {}
        try:
            at_home = self.recover_daily_home()
        finally:
            trace = self._activity_exit_trace
            self._activity_exit_trace = None
        if completed and not at_home:
            record = run_history.read_stage(self, QUICK_BATTLE_STEP)
            evidence = record.get("evidence", {})
            if (record.get("state") == "done" and _record_cycle(record) == _activity_cycle()
                    and evidence.get("after") == 0 and not evidence.get("partial")):
                trace.update(stage=evidence.get("stage"), before=evidence.get("before"), after=0)
                return self._stop("速战已完成，返回主页未确认", exit_evidence=trace)
            return self._stop("活动结束后未确认回到游戏主页", exit_evidence=trace)
        return completed

    def _run_activity(self):
        self.info_set("活动跳过原因", "")
        cycle = str(_activity_cycle())
        self.info_set("活动周期", float(cycle))
        self.info_set("日常周期", float(cycle))
        pending = _pending_activity()
        older = {s: r for s, r in pending.items()
                 if (previous := _record_cycle(r)) is not None and previous < float(cycle)}
        if older:
            run_history.default_store().retire_stages(
                run_history.stage_owner(self), older, "跨日退役")
            self.log_warning(f"每日活动：已自动归档 {len(older)} 笔跨日未核对记录。")
            pending = _pending_activity()
        if pending:
            if len(pending) != 1:
                return self._stop("存在多笔活动AP待核对记录，请分别核对")
            step, record = next(iter(pending.items()))
            record_cycle = _record_cycle(record)
            if record_cycle != float(cycle):
                return self._stop("待核对的活动AP记录周期异常，请检查时间与记录")
            evidence = {**record["evidence"], "cycle": record_cycle}
            if evidence.get("advance"):
                evidence.setdefault("submitted_at", record.get("time", time()))
            view = self._read_activity()
            if evidence.get("advance"):
                mode = evidence.get("mode", "普通战斗")
                if mode not in MODES:
                    return self._stop("上次活动推关记录模式异常")
                if not (view.advancing or view.advance_result
                        or getattr(view, "advance_defeat", None) or view.loading
                        or (view.stage_page and view.stage_page[0] == mode)):
                    if (view.menu_back or view.stage_page or view.dialog
                            or self._frame_confirms_home(view.frame, "每日活动入口")):
                        menu = self._open_menu(view)
                        if menu is None or self._open_mode(menu, mode) is None:
                            return self._stop("无法返回上次推关的活动战斗页")
                ok = self._wait_advance(evidence, str(record_cycle), step=step)
                remainder = getattr(self, "_advance_remainder", None)
                self._advance_remainder = None
                if ok and remainder is not None:
                    _, leftover_ap = remainder
                    return self._defer(
                        "上次推关已核实，剩余AP需手动重试",
                        step=step,
                        evidence={**evidence, "after": leftover_ap[0]},
                    )
                return ok
            mode = evidence.get("mode")
            if mode not in MODES:
                return self._stop("上次活动AP扣除记录异常，仍待核对")
            if view.dialog:
                target = view.dialog
                view = self._navigate_activity(
                    view, lambda v: v.stage_page == target,
                    lambda v: v.dialog_cancel, "取消未决活动确认框",
                )
                if view is None:
                    return self._stop("未决活动确认框未能关闭")
            if not view.result[0] and (not view.stage_page or view.stage_page[0] != mode):
                menu = self._open_menu(view)
                if menu is None or self._open_mode(menu, mode) is None:
                    return self._stop("无法返回上次提交的活动战斗页")
            if not self._confirm_spend(evidence):
                return self._stop("上次快速战斗的活动AP扣除仍待核对")
            after = evidence["before"] - evidence["amount"]
            run_history.save_stage(self, step, "done", scope=str(record_cycle),
                                   evidence={**evidence, "after": after})
            if after == 0:
                return self._complete("上次快速战斗的活动AP扣除已确认")
            return self._defer("上次战斗已核实，剩余AP需手动重试", step=step,
                               evidence={**evidence, "after": after})

        for step in (QUICK_BATTLE_STEP, ADVANCE_STEP):
            record = run_history.read_stage(self, step)
            if _record_cycle(record) != float(cycle):
                continue
            evidence = record.get("evidence", {})
            if record.get("state") == "done" and evidence.get("partial"):
                return self._defer("历史推关仅部分消耗，需手动复查", step=step, evidence=evidence)
            if record.get("state") == "done" and not evidence.get("partial"):
                after = evidence.get("after")
                if after is None and not evidence.get("advance"):
                    after = evidence.get("before", -1) - evidence.get("amount", 0)
                if after == 0:
                    return self._complete("今日免费活动AP已核实耗尽")
            if record.get("state") == "deferred":
                retry_at = evidence.get("retry_at")
                automatic = bool(self.config.get("_仅执行未完成步骤", False))
                if (retry_at and time() < retry_at) or (not retry_at and automatic):
                    self.info_set("活动跳过原因", evidence.get("reason", "活动待手动复查"))
                    return False

        if self._submission_window(0) is not None:
            return self._defer("等待活动AP刷新后复查", evidence={
                "retry_at": self._submission_window(0),
            })
        view = self._read_activity()
        if view.stage_page and (balance := self._ap(view)) and balance[0] == 0:
            return self._complete("免费活动AP为0，今日不开战")
        menu = self._open_menu(view)
        if menu is None:
            return self._stop("未确认每日活动入口")
        challenge = self._open_mode(menu, QUICK_ONLY[0])
        ap = self._ap(challenge) if challenge else None
        if ap is None:
            return self._stop("未确认挑战战斗列表或免费活动AP")
        if ap[0] == 0:
            return self._complete("免费活动AP为0，今日不开战")
        if not self.config.get("未通关时自动推关", True):
            return self._quick_battle_ladder(challenge, ap, cycle)
        selected = challenge if challenge.stage_page == QUICK_ONLY else self._select_stage(
            challenge, *QUICK_ONLY)
        confirmed = self._quick_stage(QUICK_ONLY) if selected else None
        if confirmed:
            selected, (enabled, point) = confirmed
            if self._ap(selected) != ap:
                return self._stop("活动AP在选择关卡时发生变化或读数不明")
            if enabled:
                return self._fight(selected, point, ap, cycle)
        self.info_set("活动关卡", "挑战15速战未确认，检查普通推关")
        current = selected or self._read_activity()
        for mode in ("普通战斗", "挑战战斗"):
            menu = self._back_to_menu(current)
            if not menu:
                return self._stop(f"未能退出活动战斗列表，未检查{mode}")
            page = self._open_mode(menu, mode)
            if not page:
                return self._stop(f"未能打开{mode}列表")
            if self._ap(page) != ap:
                return self._stop(f"{mode}列表的活动AP发生变化或读数不明")
            status, current = self._frontier(page)
            if status == "frontier":
                if not self._advance(current, ap, cycle):
                    return False
                remainder = getattr(self, "_advance_remainder", None)
                self._advance_remainder = None
                if remainder is None:
                    return True
                current, ap = remainder
                continue
            if status != "all_cleared":
                return self._defer(f"{mode}通关边界未确认", step=ADVANCE_STEP)
        if current is None or current.stage_page != QUICK_ONLY:
            current = self._select_stage(current, *QUICK_ONLY) if current else None
        confirmed = self._quick_stage(QUICK_ONLY) if current else None
        if confirmed:
            final_view, (enabled, point) = confirmed
            if self._ap(final_view) != ap:
                return self._stop("活动AP在选择关卡时发生变化或读数不明")
            if enabled:
                return self._fight(final_view, point, ap, cycle)
            if getattr(final_view, "cleared_stage", False):
                report_user_action(
                    self,
                    "挑战战斗15关已通关但未满三星（未解锁快速战斗）",
                    "请手动补齐挑战目标后重试",
                )
                return self._defer(
                    "挑战战斗15关已通关但未满三星（未解锁快速战斗），请手动补齐挑战目标",
                    step=ADVANCE_STEP,
                )
        return self._defer("挑战15速战状态未通过复核", step=ADVANCE_STEP)
