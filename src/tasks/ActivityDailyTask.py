"""Run one daily batch of event quick battles."""

from datetime import datetime
from time import monotonic

from src.diagnostics.runtime import capture_failure_frame
from src.icons import TaskIcon
from src.interaction.BD2Interaction import InputTargetChanged, UnsentInputRetry
from src.tasks import run_history
from src.tasks.BaseBD2Task import BaseBD2Task
from src.utils.activity_screen import (
    ACTIVITY_DAILY_NAME,
    ACTIVITY_DAILY_OWNER,
    ACTIVITY_DESCRIPTION,
    AP_COUNTER,
    FREE_AP_SWITCH,
    HOME_BANNER_ROI,
    MODES,
    QUICK_BATTLE_STEP,
    QUICK_BUTTON_BOUNDS,
    QUICK_ONLY,
    STAGE_LIST,
    ActivityScreen,
)
from src.utils.calibration import FHD_1080
from src.utils.image_utils import crop_relative
from src.utils.ocr_utils import normalize_ocr_text

STAGE_ROW_SPACING = 0.0915
STAGE_ROW_OFFSETS = (0.0, -0.006, 0.006, -0.012, 0.012)
STAGE_NUMBER_CROP = (0.1275, 0.1495, 0.021)
STAGE_SINGLE_DIGIT_CROP = (0.137, 0.147, 0.019)
STAGE_TWO_DIGIT_CROP = (0.128, 0.1535, 0.023)
STAGE_DIGIT_MIN_CONFIDENCE = 0.88
ACKNOWLEDGED_AP_DAY = "已人工核对的活动AP日期"


def _older_ap_day(record, current_cycle):
    try:
        previous = float(record["scope"])
        if previous < current_cycle and previous == run_history.day_start_ts(previous):
            return datetime.fromtimestamp(previous, run_history.BEIJING_TZ).date().isoformat()
    except (OverflowError, OSError, ValueError):
        pass
    return None


def activity_ap_needs_review(config):
    try:
        record = run_history.default_store().stage(ACTIVITY_DAILY_OWNER, QUICK_BATTLE_STEP)
    except RuntimeError:
        return True
    if record.get("state") != "pending":
        return False
    old_day = _older_ap_day(record, run_history.day_start_ts())
    if old_day and record.get("evidence", {}).get("advance"):
        return False
    return not old_day or str(config.get(ACKNOWLEDGED_AP_DAY, "")).strip() != old_day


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
        self.config_description[ACKNOWLEDGED_AP_DAY] = (
            "跨日仍有待核对扣款时，在游戏中核对后填写提示的旧日期（YYYY-MM-DD）。"
            "下次运行会归档该日记录，再按当天免费 AP 执行。"
        )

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

    def _region(self, view, bounds, name):
        x, y, to_x, to_y = bounds
        boxes = self.ocr(
            x=x,
            y=y,
            to_x=to_x,
            to_y=to_y,
            frame=view.frame,
            threshold=0.55,
            name=name,
        )
        return ActivityScreen(view.frame, boxes)

    def _ap(self, view):
        return view.ap or self._region(view, AP_COUNTER, "活动AP").ap

    def _back_to_menu(self, view):
        retry = UnsentInputRetry()
        attempt = 0
        while attempt < 2:
            if view.menu:
                return view
            if view.stage_page is None:
                return None
            if view.battle_back:
                try:
                    retry.call(
                        self.operate_click,
                        *view.battle_back,
                        name="退出活动战斗列表",
                        after_sleep=0.7,
                        require_fresh_target=True,
                    )
                except InputTargetChanged as error:
                    if not retry.allow(error):
                        raise
                    self.sleep(0.2)
                    view = self._read_activity()
                    continue
            elif not self._click_top_left_back(view.frame, attempt + 1):
                return None
            attempt += 1
            retry = UnsentInputRetry()
            view = self._wait_activity(lambda screen: screen.menu, timeout=3.5)
            if view:
                return view
            view = self._read_activity()
        return view if view.menu else None

    def _home_banner_point(self, view):
        if view.banner:
            return view.banner, None
        region = self._region(view, HOME_BANNER_ROI, "每日活动入口横幅")
        return region.banner, region.labels

    def _open_menu(self, view):
        if view.menu:
            return view
        if view.stage_page:
            return self._back_to_menu(view)
        if view.dialog:
            cancel = view.dialog_cancel
            if cancel is None:
                return None
            self.operate_click(*cancel, name="关闭活动快速战斗弹窗", after_sleep=0.65)
            battle = self._wait_activity(lambda screen: screen.stage_page == view.dialog)
            return self._back_to_menu(battle) if battle else None
        if not (self._frame_confirms_home(view.frame, "每日活动入口") or self.recover_daily_home()):
            return None
        for _ in range(2):
            banner_point = None
            last_region_labels = None

            def ready(screen):
                nonlocal banner_point, last_region_labels
                if screen.menu:
                    return True
                point, region_labels = self._home_banner_point(screen)
                if region_labels is not None:
                    last_region_labels = region_labels
                if point is not None:
                    banner_point = point
                    return True
                return False

            home = self._wait_activity(ready)
            if home is None:
                if last_region_labels is not None:
                    self.info_set(
                        "每日活动入口 OCR",
                        " ".join(text for text, _ in last_region_labels) or "-",
                    )
                continue
            if home.menu:
                return home
            self.operate_click(*banner_point, name="打开每日活动", after_sleep=0.8)
            menu = self._wait_activity(lambda screen: screen.menu)
            if menu:
                return menu
        return None

    def _open_mode(self, menu, mode):
        def entered(view):
            return view.stage_page is not None and view.stage_page[0] == mode

        last_point = menu.menu[mode] if menu.menu_back else None

        def ready(view):
            nonlocal last_point
            if entered(view):
                return True
            point = view.menu[mode] if view.menu_back else None
            stable = (
                point
                and last_point
                and all(
                    abs(current - previous) < 0.005 for current, previous in zip(point, last_point)
                )
            )
            last_point = point
            return bool(stable)

        retry = UnsentInputRetry()
        attempt = 1
        while attempt <= 2:
            current = self._wait_activity(ready, timeout=4)
            if current is None:
                break
            if entered(current):
                return current
            self.info_set("活动战斗入口", f"打开{mode}（{attempt}/2）")
            try:
                retry.call(
                    self.operate_click,
                    *current.menu[mode],
                    name=mode,
                    down_time=0.12,
                    after_sleep=0.8,
                    require_fresh_target=True,
                )
            except InputTargetChanged as error:
                if not retry.allow(error):
                    raise
                last_point = None
                self.sleep(0.2)
                continue
            attempt += 1
            retry = UnsentInputRetry()
            last_point = None
            battle = self._wait_activity(entered, timeout=4)
            if battle:
                return battle
        return None

    def _stage_rows(self, view, stage):
        rows = view.stage_rows()
        if stage not in rows:
            cropped = self._region(view, STAGE_LIST, "活动关卡列表").stage_rows()
            rows.update({number: point for number, point in cropped.items() if number not in rows})
        if not rows and view.height < FHD_1080.height and view.stage_page:
            boxes = self._quick_vision().ocr_boxes(
                view.frame, "活动关号放大", relative_roi=STAGE_LIST,
                ocr_scale=2, target_height=0, minimum_threshold=.55,
            )
            enlarged = ActivityScreen(view.frame, boxes).stage_rows()
            selected = view.stage_page[1]
            if selected in enlarged:
                rows[selected] = enlarged[selected]
        return rows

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

        def stable(view):
            nonlocal previous_button
            button = None
            if view.stage_page == target:
                button = (
                    view.quick_button()
                    or self._region(view, QUICK_BUTTON_BOUNDS, "活动快速战斗按钮").quick_button()
                )
            confirmed = (
                button is not None
                and previous_button is not None
                and button[0] == previous_button[0]
            )
            previous_button = button
            return confirmed

        view = self._wait_activity(stable, timeout=4)
        return (view, previous_button) if view else None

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
        deadline = monotonic() + 16
        retry = UnsentInputRetry()

        def relocate():
            return self._read_activity().result[1] if monotonic() < deadline else None

        while monotonic() < deadline:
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

    def _fight(self, view, point, ap, cycle):
        target = view.stage_page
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
        if ready is None or str(run_history.day_start_ts()) != cycle:
            return self._stop("MAX 次数、AP费用或日常周期未通过提交复核")
        evidence = {
            "mode": target[0],
            "stage": target[1],
            "before": amount,
            "capacity": capacity,
            "amount": amount,
        }
        run_history.save_stage(self, QUICK_BATTLE_STEP, "pending", scope=cycle, evidence=evidence)
        pending = run_history.read_stage(self, QUICK_BATTLE_STEP)
        retry = UnsentInputRetry()

        def submit():
            nonlocal ready
            screen = ready if ready is not None else self._wait_activity(verified)
            ready = None
            if (screen is None or str(run_history.day_start_ts()) != cycle
                    or run_history.read_stage(self, QUICK_BATTLE_STEP) != pending):
                return False
            self.operate_click(
                *screen.submission()[1],
                name=f"快速战斗 {amount} 次",
                after_sleep=1.0,
                require_fresh_target=True,
            )
            return True

        while True:
            try:
                sent = retry.call(submit)
                break
            except InputTargetChanged as error:
                if not error.input_not_dispatched:
                    raise
                if not retry.allow(error):
                    sent = False
                    break
                self.sleep(.3)
        if not sent:
            run_history.default_store().retire_stages(
                run_history.stage_owner(self), {QUICK_BATTLE_STEP: pending},
                "提交前输入环境变化，快速战斗点击未发送",
            )
            return self._stop("提交快速战斗前输入环境变化，本次点击尚未发送")
        if not self._confirm_spend(evidence) or str(run_history.day_start_ts()) != cycle:
            return self._stop("已提交快速战斗，活动AP扣除仍待核对")
        run_history.save_stage(self, QUICK_BATTLE_STEP, "done", scope=cycle, evidence=evidence)
        return self._complete(f"{target[0]}{target[1]}关快速战斗 {amount} 次完成")

    def _stop(self, reason):
        self.info_set("状态", f"每日活动未完成：{reason}。")
        self.log_warning(reason)
        capture_failure_frame(self, "activity_daily_failed")
        return False

    def _repeat_charge(self, view):
        result = view.repeat_submission()
        if not result or view.height > 720:
            return result
        boxes = self._quick_vision().ocr_boxes(
            view.frame, "自动战斗费用", relative_roi=(.553, .742, .60, .785),
            ocr_scale=3, target_height=0, minimum_threshold=.55,
        )
        numbers = [box.name.strip() for box in boxes if box.name.strip().isdecimal()]
        return (int(numbers[0]), result[1]) if len(numbers) == 1 else None

    def _frontier(self, view):
        mode, selected = view.stage_page
        if mode != "普通战斗":
            return None
        if view.advance_entry:
            if selected == 1:
                return view
            previous = (mode, selected - 1)
            if self._select_stage(view, *previous):
                confirmed = self._quick_stage(previous)
                if confirmed and confirmed[1][0]:
                    view = self._select_stage(confirmed[0], mode, selected)
                    if view and view.advance_entry:
                        return view
            self.info_set("活动关卡", "通关边界不连续或未确认")
            return None

        for number in range(1, 16):
            target = mode, number
            if view.stage_page != target:
                view = self._select_stage(view, *target)
            if view and view.advance_entry:
                return view
            confirmed = self._quick_stage(target) if view else None
            if not confirmed or not confirmed[1][0]:
                self.info_set("活动关卡", f"普通战斗{number}关的通关边界未确认")
                break
            view = confirmed[0]
        else:
            self.info_set("活动关卡", "普通已全通关；按规则只对挑战15速战")
        return None

    def _advance(self, view, ap, cycle):
        number = view.stage_page[1]
        if not view.advance_entry or not ap[0] or self._ap(view) != ap:
            return self._stop("推关前的关卡入口或免费 AP 未确认")
        self.operate_click(*view.advance_entry, name="活动自动战斗设置", after_sleep=.6)
        dialog = self._wait_activity(lambda v: v.repeat_stage == number)
        switch = dialog.repeat_free_switch() if dialog else None
        if switch and not switch[0]:
            self.operate_click(*switch[1], name="仅使用免费活动AP", after_sleep=.5)
            dialog = self._wait_activity(lambda v: v.repeat_stage == number
                                         and v.repeat_free_switch() and v.repeat_free_switch()[0])
        first = self._repeat_charge(dialog) if dialog else None
        if not first or first[0] != 1:
            return self._stop("自动战斗单价或免费开关未确认")
        _, maximum = dialog.find("max", (.55, .38, .66, .47))
        if not maximum:
            return self._stop("自动战斗次数设置未确认")
        self.operate_click(*maximum, name="自动战斗 MAX", after_sleep=.5)
        def verified(view):
            charge = self._repeat_charge(view)
            return (charge and charge[0] == ap[0] and view.repeat_stage == number
                    and self._ap(view) == ap)

        ready = self._wait_activity(verified)
        if not ready or str(run_history.day_start_ts()) != cycle:
            return self._stop("自动战斗费用与当前免费 AP 未能核对")
        evidence = dict(mode="普通战斗", stage=number, before=ap[0], capacity=ap[1],
                        amount=ap[0], advance=True)
        run_history.save_stage(self, QUICK_BATTLE_STEP, "pending", scope=cycle, evidence=evidence)
        pending = run_history.read_stage(self, QUICK_BATTLE_STEP)

        def same_record():
            return (str(run_history.day_start_ts()) == cycle
                    and run_history.read_stage(self, QUICK_BATTLE_STEP) == pending)

        try:
            if not same_record():
                raise InputTargetChanged("推关提交前运行记录已经变化")
            UnsentInputRetry().call(
                self.operate_click, *ready.repeat_submission()[1], name="开始活动自动战斗",
                after_sleep=.8, require_fresh_target=True, retry_guard=same_record,
            )
        except InputTargetChanged as error:
            if not error.input_not_dispatched:
                raise
            run_history.default_store().retire_stages(
                run_history.stage_owner(self), {QUICK_BATTLE_STEP: pending},
                "提交前输入环境变化，自动战斗点击未发送",
            )
            return self._stop("提交自动战斗前输入环境变化，本次点击尚未发送")
        return self._wait_advance(evidence, cycle)

    def _wait_advance(self, evidence, cycle):
        before, capacity, amount = (evidence[key] for key in ("before", "capacity", "amount"))
        deadline = monotonic() + 240 * amount + 30
        previous = None
        while monotonic() < deadline and str(run_history.day_start_ts()) == cycle:
            view = self._read_activity()
            words = " ".join(text for text, _ in view.labels)
            if any(word in words for word in ("购买", "钻石不足", "活动ap不足")):
                _, cancel = view.find("取消", (.30, .45, .62, .85))
                if cancel:
                    self.operate_click(*cancel, name="取消资源购买", after_sleep=.5)
                return self._stop("自动战斗提示资源不足")
            defeat = view.find(r"战败|战斗失败|未能通关", (.15, .10, .85, .90))[1]
            progress, _ = view.find(r".*第(\d+)次[/／]共(\d+)次.*", (0, .68, .52, .99))
            if progress:
                self.info_set("活动推关进度", f"{progress[1]} / {progress[2]}")
            ap = None
            if not (progress or defeat) and view.stage_page and view.stage_page[0] == "普通战斗":
                ap = self._ap(view)
            if ap and ap == previous and ap[1] == capacity and before - amount <= ap[0] < before:
                result = {**evidence, "after": ap[0]}
                if ap[0] > before - amount:
                    result["partial"] = True
                run_history.save_stage(self, QUICK_BATTLE_STEP, "done", scope=cycle,
                                       evidence=result)
                return self._complete(f"活动自动推关结束，免费 AP {before} → {ap[0]}")
            previous = ap
            self.sleep(1)
        return self._stop("活动自动战斗结束或扣款未确认")

    def _complete(self, reason):
        self.info_set("状态", reason)
        self.log_completion(reason)
        return True

    @property
    def waits_for_login(self):
        return not activity_ap_needs_review(self.config)

    def recover_daily_home(self) -> bool:
        return not activity_ap_needs_review(self.config) and super().recover_daily_home()

    def run(self):
        if not bool(self.config.get("启用", True)):
            return False
        completed = self._run_activity()
        at_home = self.recover_daily_home()
        if completed and not at_home:
            return self._stop("活动结束后未确认回到游戏主页")
        return completed

    def _run_activity(self):
        cycle = str(run_history.day_start_ts())
        self.info_set("日常周期", float(cycle))
        record = run_history.read_stage(self, QUICK_BATTLE_STEP)
        if record.get("state") == "done" and record["scope"] == cycle:
            return self._complete("今日活动快速战斗已完成")
        if record.get("state") == "pending" and record["scope"] != cycle:
            day = _older_ap_day(record, float(cycle))
            if not day:
                return self._stop("待核对的活动AP日期异常，请检查运行记录")
            if (not record.get("evidence", {}).get("advance")
                    and str(self.config.get(ACKNOWLEDGED_AP_DAY, "")).strip() != day):
                return self._stop(
                    f"请在游戏中核对 {day} 的活动AP扣款，再将「{ACKNOWLEDGED_AP_DAY}」填为 {day}"
                )
            run_history.default_store().retire_stages(
                run_history.stage_owner(self), {QUICK_BATTLE_STEP: record},
                f"归档 {day} 活动AP扣款记录",
            )
            self.info_set("上期活动AP", f"{day} 的扣款记录已归档")
            record = {}
        view = self._read_activity()
        if record.get("state") == "pending":
            evidence = record["evidence"]
            if evidence.get("advance"):
                return self._wait_advance(evidence, cycle)
            mode = evidence.get("mode")
            if mode not in MODES:
                return self._stop("上次活动AP扣除记录异常，仍待核对")
            if not view.result[0] and (view.battle is None or view.battle[0] != mode):
                menu = self._open_menu(view)
                if menu is None or self._open_mode(menu, mode) is None:
                    return self._stop("无法返回上次提交的活动战斗页")
            if not self._confirm_spend(evidence) or str(run_history.day_start_ts()) != cycle:
                return self._stop("上次快速战斗的活动AP扣除仍待核对")
            run_history.save_stage(self, QUICK_BATTLE_STEP, "done", scope=cycle, evidence=evidence)
            return self._complete("上次快速战斗的活动AP扣除已确认")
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
        selected = self._select_stage(challenge, *QUICK_ONLY)
        if not selected:
            return self._stop("未确认挑战战斗15关")
        confirmed = self._quick_stage(QUICK_ONLY)
        if confirmed:
            selected, (enabled, point) = confirmed
            if self._ap(selected) != ap:
                return self._stop("活动AP在选择关卡时发生变化或读数不明")
            if enabled:
                return self._fight(selected, point, ap, cycle)
        elif not selected.advance_entry:
            return self._stop("挑战战斗15关快速战斗状态不明")
        self.info_set("活动关卡", "挑战战斗15关 · 不可快速战斗")
        menu = self._back_to_menu(selected)
        if menu is None:
            return self._stop("退出挑战战斗后未确认活动主页")
        if not self.config.get("未通关时自动推关", True):
            return self._complete("挑战15不可速战，未开启推关，已跳过")
        normal = self._open_mode(menu, "普通战斗")
        if not normal or self._ap(normal) != ap:
            return self._stop("普通战斗列表或免费活动AP未通过复核")
        frontier = self._frontier(normal)
        if frontier is None:
            return self._complete("普通战斗没有已确认的可推关目标，已跳过")
        return self._advance(frontier, ap, cycle)
