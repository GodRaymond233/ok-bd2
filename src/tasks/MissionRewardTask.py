"""Collect mission rewards, pass rewards and mail, then return home."""
from time import monotonic

from src.icons import TaskIcon
from src.tasks.MailRewardTask import MailboxTaskBase
from src.tasks.mission_rewards import (
    DISABLED_BUTTON_FILE,
    PASS_BADGE_TO_CARD_CENTER_Y,
    PASS_CARD_BADGE_ROI,
    PASS_CARD_CLICK_X,
    PASS_LIST_SCROLL_POINT,
    PASS_LIST_SCROLL_ROUNDS,
    PASS_MAX_SLOT_COUNT,
    PASS_MISSION_TAB_POINT,
    PASS_REWARD_TAB_POINT,
    PASS_RIGHT_TABS,
    PASS_VISIBLE_SLOTS,
    SECTIONS,
    find_pass_red_badges,
    home_mission_entry,
    home_pass_entry,
    mission_reward_view,
    pass_badged_right_tabs,
    pass_card_name_near_badge,
    pass_card_name_near_slot,
    pass_claim_button_view,
    pass_list_cards,
    pass_list_changed,
    pass_overflow_slot_indices,
    pass_right_tab_state,
    pass_slot_point,
    pass_title_count,
    season_pass_view,
)
from src.tasks.settlement_sweep import sweep_reward_rows
from src.utils.calibration import FHD_1080
from src.utils.home_confirmation import HOME_DIMMED_P95_THRESHOLD_DEFAULT
from src.utils.image_utils import read_template_image

PASS_PAGE_STATES = ("list", "claim", "empty")
PASS_MODE_KEY = "通行证检查模式"
PASS_MODE_AUTO = "自动识别红点"
PASS_MODE_SLOTS = "按数量逐张检查"
PASS_SLOT_COUNT_KEY = "检查通行证数量"
PASS_MAX_VISITS_PER_CARD = 2
PASS_MAX_BADGE_STEPS = 24
PASS_MISS_REASONS = {
    "grey": "全部获得为灰态",
    "no_button": "未看到全部获得按钮",
}


class MissionRewardTask(MailboxTaskBase):
    title = "每日及每周奖励"
    description_text = "每日与每周任务奖励可在每日结算合领，随后按设置领取通行证奖励和邮件。"
    task_icon = TaskIcon.CERTIFICATE
    recheck_in_batch = True
    ocr_threshold_key = "奖励 OCR 阈值"
    vision_threshold_key = "加载页面阈值"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_config.update({
            "启用": True, "领取每日奖励": True, "领取每周奖励": True,
            "领取赛季通行证奖励": True,
            PASS_MODE_KEY: PASS_MODE_AUTO,
            PASS_SLOT_COUNT_KEY: PASS_VISIBLE_SLOTS,
            "领取邮件": True,
            "奖励 OCR 阈值": .55, "页面等待秒数": 12.0, "领奖等待秒数": 25.0,
            "最多领取次数": 5, "主页压暗阈值": HOME_DIMMED_P95_THRESHOLD_DEFAULT,
        })
        self.config_description.update({
            "启用": "领取已完成任务的奖励，不执行尚未完成的任务。",
            "领取每日奖励": "与每周奖励同时开启时在每日结算合领。单独开启时只领每日任务。",
            "领取每周奖励": "与每日奖励同时开启时在每日结算合领。单独开启时只领每周任务。",
            "领取赛季通行证奖励": (
                "领取左侧各通行证（赛季、角色、抽奖等）的奖励页与任务页「全部获得」，跳过购买。"
            ),
            PASS_MODE_KEY: (
                "自动识别红点（推荐）：换赛季无需调整，自动按左侧卡片与右侧页签红点领取并滚动；"
                "按数量逐张检查：按设定数量自动推算左侧槽位位置逐张检查（红点失效时兜底）。"
            ),
            PASS_SLOT_COUNT_KEY: (
                "仅在「按数量逐张检查」模式下生效，自动推算左侧前 N 张通行证的位置依次点击检查"
                "（超过 5 张时自动向下滚动）。"
            ),
            "领取邮件": "最后领取普通邮箱和商品邮箱中的奖励，再返回主页。",
            "最多领取次数": "每页最多点击全部获得的次数，防止卡住时无限点击。",
        })
        self.config_type["领取赛季通行证奖励"] = {
            "sub_configs": {True: [PASS_MODE_KEY, PASS_SLOT_COUNT_KEY]},
        }
        self.config_type[PASS_MODE_KEY] = {
            "type": "drop_down",
            "options": [PASS_MODE_AUTO, PASS_MODE_SLOTS],
            "sub_configs": {
                PASS_MODE_AUTO: [],
                PASS_MODE_SLOTS: [PASS_SLOT_COUNT_KEY],
            },
        }
        self.config_type[PASS_SLOT_COUNT_KEY] = {
            "min": 1, "max": PASS_MAX_SLOT_COUNT, "step": 1,
        }
        self._disabled_button = read_template_image(DISABLED_BUTTON_FILE)
        self._last_view_diagnostic = ""

    def _read_reward_frame(self):
        frame = self.capture_frame()
        boxes = self.ocr(frame=frame, threshold=float(self.config.get("奖励 OCR 阈值", .55)),
                         target_height=FHD_1080.height, log=False)
        self.info_set("奖励页面 OCR", " ".join(box.name for box in boxes))
        return frame, boxes

    def _read_view(self):
        frame, boxes = self._read_reward_frame()
        view = mission_reward_view(frame, boxes, self._disabled_button)
        self.info_set("页面判断", f"{view.section or '-'} / {view.state}")
        # 判定失败时留一条线索；只在原因变化时记录，避免每 0.5 秒刷屏。
        reason = view.diagnostics if view.section is None else ""
        if reason and reason != getattr(self, "_last_view_diagnostic", ""):
            self.info_set("页面判定诊断", reason)
        self._last_view_diagnostic = reason
        return view, boxes, frame

    def _fail(self, stage):
        self.info_set("状态", f"每日及每周奖励失败：{stage}。")
        return False

    def _wait_mission_page(self, section=None):
        deadline = monotonic() + max(1.0, float(self.config.get("页面等待秒数", 12)))
        while monotonic() < deadline:
            view, _, _ = self._read_view()
            if view.section in SECTIONS and (section is None or view.section == section):
                return view
            self.sleep(.5)
        return None

    def _claim_section(self, section):
        deadline = monotonic() + max(1.0, float(self.config.get("领奖等待秒数", 25)))
        limit = max(1, min(20, int(self.config.get("最多领取次数", 5))))
        clear_frames = clicks = closes = 0
        next_click = 0.0
        while monotonic() < deadline:
            view, _, _ = self._read_view()
            if view.section == section and view.state == "empty":
                clear_frames += 1
                if clear_frames >= 2:
                    self.info_set(f"{section}领奖", "当前可领取奖励已领完")
                    return True
            else:
                clear_frames = 0
            if monotonic() >= next_click:
                if view.section == section and view.state == "claim":
                    if clicks >= limit:
                        return False
                    if not self._click_reward_point(view, self._read_view):
                        return False
                    clicks += 1
                    self.info_set(f"{section}领取点击次数", clicks)
                    next_click = monotonic() + 1.5
                elif view.state == "popup":
                    if closes >= limit * 2:
                        return False
                    if not self._click_reward_point(view, self._read_view):
                        return False
                    closes += 1
                    next_click = monotonic() + 1.0
            self.sleep(.5)
        return False

    def _click_reward_point(self, view, read_view):
        first = True

        def locate_and_click():
            nonlocal first
            current = view if first else read_view()[0]
            first = False
            if (
                current.state != view.state
                or current.section != view.section
                or current.point is None
            ):
                return False
            self.operate_click(*current.point, after_sleep=.6)
            return True

        return self.click_relocating_unsent(locate_and_click)

    def _claim_missions(self, sections):
        for section in sections:
            self.info_set(f"{section}领奖", "待检查")
        if self._disabled_button is None:
            return self._fail("缺少按钮状态识别素材")
        view, boxes, frame = self._read_view()
        if view.state == "popup":
            self.operate_click(*view.point, after_sleep=.6)
            view = self._wait_mission_page()
            if view is None:
                return self._fail("奖励弹窗返回任务页")
        if view.section not in SECTIONS:
            if season_pass_view(frame, boxes).state in PASS_PAGE_STATES:
                if not self._return_from_pass():
                    return self._fail("从通行证返回主页")
            elif not self.prepare_home("奖励领取入口前主页确认"):
                return self._fail("未确认主页或任务页")
            _, boxes, frame = self._read_view()
            if not self._frame_confirms_home(frame, "奖励领取主页复核"):
                return self._fail("任务入口点击前主页复核")
            height, width = frame.shape[:2]
            point = home_mission_entry(boxes, width, height)
            if point is None:
                return self._fail("未找到唯一的任务入口")
            self.operate_click(*point, after_sleep=.8)
            view = self._wait_mission_page()
            if view is None:
                return self._fail("进入任务页")
        for section in sections:
            view = self._wait_mission_page()
            if view is None:
                return self._fail(f"{section}页面检查")
            if view.section != section:
                point = dict(view.tabs).get(section)
                if point is None:
                    return self._fail(f"{section}页签识别")
                self.operate_click(*point, after_sleep=.6)
                if self._wait_mission_page(section) is None:
                    return self._fail(f"切换{section}")
            if not self._claim_section(section):
                return self._fail(f"{section}领取复核")
        return True

    def _read_pass_view(self):
        frame, boxes = self._read_reward_frame()
        view = season_pass_view(frame, boxes)
        self.info_set("通行证页面判断", f"{view.section or '-'} / {view.state}")
        return view, boxes, frame

    def _return_from_pass(self):
        return self._return_from_reward_page(
            self._read_pass_view, lambda view: view.state in PASS_PAGE_STATES, "通行证",
        )

    def _return_from_missions(self):
        return self._return_from_reward_page(
            self._read_view, lambda view: view.section in SECTIONS, "任务页",
        )

    def _return_from_reward_page(self, read_view, on_reward_page, name):
        deadline = monotonic() + max(1.0, float(self.config.get("页面等待秒数", 12)))
        attempts = 0
        next_back = 0.0
        while monotonic() < deadline:
            view, _, frame = read_view()
            if on_reward_page(view):
                if attempts < 2 and monotonic() >= next_back:
                    if self._click_top_left_back(frame, attempts + 1):
                        attempts += 1
                        next_back = monotonic() + 2.0
            elif view.state != "popup" and self._frame_confirms_home(frame, f"{name}返回主页确认"):
                self.info_set(f"{name}返回主页", "已确认主页")
                return True
            self.sleep(.5)
        return False

    def _wait_pass_page(self):
        deadline = monotonic() + max(1.0, float(self.config.get("页面等待秒数", 12)))
        previous_tabs = None
        while monotonic() < deadline:
            view, _, _ = self._read_pass_view()
            if view.state in PASS_PAGE_STATES:
                tabs = frozenset(name for name, _ in view.tabs)
                if tabs == previous_tabs:
                    return view
                previous_tabs = tabs
            else:
                previous_tabs = None
            self.sleep(.5)
        return None

    def _read_pass_claim_view(self):
        frame, boxes = self._read_reward_frame()
        view = pass_claim_button_view(frame, boxes)
        return view, boxes, frame

    def _click_pass_claim_point(self, expected_state, point, label):
        first = True

        def locate_and_click():
            nonlocal first
            if first:
                first = False
                target = point
            else:
                current, _, _ = self._read_pass_claim_view()
                if current.state != expected_state or current.point is None:
                    return False
                target = current.point
            self.operate_click(*target, name=label, after_sleep=.6)
            return True

        return self.click_relocating_unsent(locate_and_click)

    def _click_badge_card(self, badge_y, key, skipped):
        first = True

        def locate_and_click():
            nonlocal first
            if first:
                first = False
                target_y = badge_y
            else:
                _, boxes, frame = self._read_pass_claim_view()
                height, width = frame.shape[:2]
                if pass_title_count(boxes, width, height) != 1:
                    return False
                fresh = self._next_pass_badge(frame, boxes, skipped)
                if fresh is None:
                    return False
                target_y = fresh[0]
            card_y = min(0.75, round(target_y + PASS_BADGE_TO_CARD_CENTER_Y, 4))
            self.operate_click(PASS_CARD_CLICK_X, card_y, name=key, after_sleep=.8)
            return True

        return self.click_relocating_unsent(locate_and_click)

    def _act_on_pass_page(self, action):
        first = True

        def locate_and_act():
            nonlocal first
            if not first:
                _, boxes, frame = self._read_pass_claim_view()
                height, width = frame.shape[:2]
                if pass_title_count(boxes, width, height) != 1:
                    return False
            first = False
            action()
            return True

        return self.click_relocating_unsent(locate_and_act)

    def _click_pass_point(self, point, name, *, after_sleep=.8):
        return self._act_on_pass_page(
            lambda: self.operate_click(*point, name=name, after_sleep=after_sleep),
        )

    def _scroll_pass_list(self, direction, *, count=3):
        if not hasattr(self, "scroll_client"):
            return False
        return bool(
            self._act_on_pass_page(
                lambda: self.scroll_client(
                    PASS_LIST_SCROLL_POINT, direction, count=count, interval=.05, after_sleep=.8,
                ),
            ),
        )

    def _claim_current_pass_tab(self, label):
        """Claim available rewards on the currently visible pass sub-tab.

        Returns one of ``"claimed"``, ``"grey"``, ``"no_button"``, ``"failed"``.
        """
        deadline = monotonic() + max(2.0, float(self.config.get("领奖等待秒数", 25)))
        limit = max(1, min(20, int(self.config.get("最多领取次数", 5))))
        state = {
            "clear": 0, "no_button": 0, "unknown": 0,
            "clicks": 0, "closes": 0, "next_click": 0.0,
        }
        while monotonic() < deadline:
            view, _, _ = self._read_pass_claim_view()
            self.info_set("通行证页面判断", f"{label} / {view.state}")
            outcome = self._step_pass_claim_tab(label, view, limit, state)
            if outcome is not None:
                return outcome
            self.sleep(.5)
        return "failed"

    def _step_pass_claim_tab(self, label, view, limit: int, state: dict) -> str | None:
        if view.state == "empty":
            state["clear"] += 1
            state["no_button"] = state["unknown"] = 0
            return ("claimed" if state["clicks"] > 0 else "grey") if state["clear"] >= 2 else None
        if view.state == "claim":
            state["clear"] = state["no_button"] = state["unknown"] = 0
            return self._try_click_pass_claim(label, view, limit, state)
        if view.state == "popup":
            state["clear"] = state["no_button"] = state["unknown"] = 0
            return self._try_close_pass_popup(label, view, limit, state)
        if view.state == "list":
            state["clear"] = state["unknown"] = 0
            state["no_button"] += 1
            if state["no_button"] < 3:
                return None
            if state["clicks"] == 0:
                return "no_button"
            return "claimed" if state["closes"] > 0 else None
        state["clear"] = state["no_button"] = 0
        state["unknown"] += 1
        has_prompt = any(word in view.diagnostics for word in ("确认", "购买", "选择"))
        return "failed" if has_prompt and state["unknown"] >= 2 else None

    def _try_click_pass_claim(self, label, view, limit: int, state: dict) -> str | None:
        if monotonic() < state["next_click"]:
            return None
        if state["clicks"] >= limit:
            return "failed"
        if not self._click_pass_claim_point("claim", view.point, f"{label}-全部获得"):
            return "failed"
        state["clicks"] += 1
        self.info_set(f"{label}领取点击次数", state["clicks"])
        state["next_click"] = monotonic() + 1.5
        return None

    def _try_close_pass_popup(self, label, view, limit: int, state: dict) -> str | None:
        if state["clicks"] <= 0 or monotonic() < state["next_click"]:
            return None
        if state["closes"] >= limit * 2:
            return "failed"
        if not self._click_pass_claim_point("popup", view.point, f"{label}-关闭奖励弹窗"):
            return "failed"
        state["closes"] += 1
        state["next_click"] = monotonic() + 1.0
        return None

    def _visit_pass_tab(self, label, tab_name, tab_point, visited_tabs, claimed_any, last_miss):
        visited_tabs.add(tab_name)
        if not self._click_pass_point(tab_point, f"{label}-{tab_name}", after_sleep=.8):
            return "failed", claimed_any, last_miss
        tab_outcome = self._claim_current_pass_tab(f"{label}-{tab_name}")
        if tab_outcome == "failed":
            return "failed", claimed_any, last_miss
        if tab_outcome == "claimed":
            claimed_any = True
            last_miss = None
            if tab_name == "任务页":
                visited_tabs.discard("奖励页")
        elif not claimed_any:
            last_miss = tab_outcome
        return tab_outcome, claimed_any, last_miss

    def _claim_opened_pass(self, label, *, check_all_tabs=False):
        """Claim rewards on the current tab and any badged (or unselected) right-edge tabs."""
        first_outcome = self._claim_current_pass_tab(label)
        if first_outcome == "failed":
            return "failed"
        claimed_any = first_outcome == "claimed"
        last_miss = None if claimed_any else first_outcome

        visited_tabs = set()
        _, _, current_frame = self._read_pass_claim_view()
        for tab_name, tab_point in PASS_RIGHT_TABS:
            if pass_right_tab_state(current_frame, tab_point) == "selected":
                visited_tabs.add(tab_name)
        for _round in range(3):
            if _round > 0:
                _, _, current_frame = self._read_pass_claim_view()
            badged = [
                item for item in pass_badged_right_tabs(current_frame)
                if item[0] not in visited_tabs
            ]
            if not badged:
                break
            tab_name, tab_point = badged[0]
            tab_outcome, claimed_any, last_miss = self._visit_pass_tab(
                label, tab_name, tab_point, visited_tabs, claimed_any, last_miss,
            )
            if tab_outcome == "failed":
                return "failed"

        if check_all_tabs:
            for _step in range(2):
                _, _, frame = self._read_pass_claim_view()
                candidates = []
                for tab_name, tab_point in (
                    ("任务页", PASS_MISSION_TAB_POINT),
                    ("奖励页", PASS_REWARD_TAB_POINT),
                ):
                    if tab_name in visited_tabs:
                        continue
                    if pass_right_tab_state(frame, tab_point) == "unselected":
                        candidates.append((tab_name, tab_point))
                if not candidates:
                    break
                tab_name, tab_point = candidates[0]
                tab_outcome, claimed_any, last_miss = self._visit_pass_tab(
                    label, tab_name, tab_point, visited_tabs, claimed_any, last_miss,
                )
                if tab_outcome == "failed":
                    return "failed"

        if claimed_any:
            return "claimed"
        return last_miss or "grey"

    def _next_pass_badge(self, frame, boxes, skipped):
        """Return ``(badge_y, card_key)`` for the first non-skipped left-column red badge."""
        badges = find_pass_red_badges(frame, PASS_CARD_BADGE_ROI)
        self.info_set("通行证红点", ",".join(f"{y:.3f}" for y in badges) or "-")
        if not badges:
            return None
        height, width = frame.shape[:2]
        cards = pass_list_cards(boxes, width, height)
        if cards:
            self.info_set("通行证列表", "、".join(name for name, _, _ in cards))
        for badge_y in badges:
            name = pass_card_name_near_badge(cards, badge_y)
            key = name or f"红点@{round(badge_y * 100)}"
            if key not in skipped:
                return badge_y, key
        return None

    @staticmethod
    def _recheck_skipped_passes(claimed_key, skipped, visits, rechecked):
        """Release previously grey/no-button passes once after another claim or at end of list."""
        candidates = [
            key for key, reason in skipped.items()
            if key != claimed_key
            and key not in rechecked
            and reason in PASS_MISS_REASONS.values()
        ]
        for key in candidates:
            del skipped[key]
            visits[key] = PASS_MAX_VISITS_PER_CARD - 1
            rechecked.add(key)
        return bool(candidates)

    def _claim_season_passes_by_badge(self):
        skipped = {}
        visits = {}
        last_miss = {}
        claimed_cards = []
        rechecked = set()
        scrolls = 0
        actual_scrolls = 0
        final_recheck_done = False
        pending_top_recheck = False

        for _step in range(PASS_MAX_BADGE_STEPS):
            _, boxes, frame = self._read_pass_claim_view()
            target = self._next_pass_badge(frame, boxes, skipped)
            if target is None:
                if scrolls < PASS_LIST_SCROLL_ROUNDS:
                    before = frame
                    if not self._scroll_pass_list(-1, count=3):
                        return self._fail("滚动通行证列表")
                    scrolls += 1
                    _, _, after = self._read_pass_claim_view()
                    if pass_list_changed(before, after):
                        actual_scrolls += 1
                    else:
                        scrolls = PASS_LIST_SCROLL_ROUNDS
                    continue
                if not final_recheck_done:
                    final_recheck_done = True
                    released = self._recheck_skipped_passes(None, skipped, visits, rechecked)
                    if (released or pending_top_recheck) and actual_scrolls > 0:
                        for _ in range(actual_scrolls):
                            self._scroll_pass_list(1, count=3)
                        scrolls = 0
                        actual_scrolls = 0
                        pending_top_recheck = False
                        continue
                    if released:
                        continue
                break

            badge_y, key = target
            visits[key] = visits.get(key, 0) + 1
            if visits[key] > PASS_MAX_VISITS_PER_CARD:
                skipped[key] = last_miss.get(key, "领取后红点仍在")
                continue

            if not self._click_badge_card(badge_y, key, skipped):
                return self._fail(f"{key}入口点击")
            outcome = self._claim_opened_pass(key, check_all_tabs=False)
            if outcome == "failed":
                return self._fail(f"{key}领取复核")
            if outcome == "claimed":
                if key not in claimed_cards:
                    claimed_cards.append(key)
                last_miss.pop(key, None)
                if self._recheck_skipped_passes(key, skipped, visits, rechecked):
                    if actual_scrolls > 0:
                        pending_top_recheck = True
            else:
                reason = PASS_MISS_REASONS.get(outcome, "无可领取按钮")
                last_miss[key] = reason
                if visits[key] >= PASS_MAX_VISITS_PER_CARD:
                    skipped[key] = reason

        summary_parts = []
        if claimed_cards:
            summary_parts.append("已领取：" + "、".join(claimed_cards))
        if skipped:
            left = "、".join(f"{name}({reason})" for name, reason in skipped.items())
            summary_parts.append("有红点但未领完：" + left)
        if not summary_parts:
            summary_parts.append("左侧通行证无红点（当前无可领取）")
        self.info_set("通行证领奖", "；".join(summary_parts))
        return True

    def _claim_season_passes_by_slots(self, slot_count):
        total = max(1, min(PASS_MAX_SLOT_COUNT, int(slot_count)))
        claimed_cards = []
        checked_names = set()
        first_batch = min(total, PASS_VISIBLE_SLOTS)

        for index in range(first_batch):
            point = pass_slot_point(index)
            _, boxes, frame = self._read_pass_claim_view()
            label = f"第{index + 1}张通行证"
            height, width = frame.shape[:2]
            cards = pass_list_cards(boxes, width, height)
            name = pass_card_name_near_slot(cards, point[1])
            if name:
                label = name
                checked_names.add(name)
            if not self._click_pass_point(point, label, after_sleep=.8):
                return self._fail(f"{label}入口点击")
            outcome = self._claim_opened_pass(label, check_all_tabs=True)
            if outcome == "failed":
                return self._fail(f"{label}领取复核")
            if outcome == "claimed":
                claimed_cards.append(label)

        overflow_indices = pass_overflow_slot_indices(total)
        if overflow_indices:
            if not self._scroll_pass_list(-1, count=6):
                return self._fail("向下滚动通行证列表")
            _, boxes, frame = self._read_pass_claim_view()
            height, width = frame.shape[:2]
            cards = pass_list_cards(boxes, width, height)
            unseen_cards = [item for item in cards if item[0] not in checked_names]
            for offset, slot_index in enumerate(overflow_indices):
                card_number = PASS_VISIBLE_SLOTS + offset + 1
                if offset < len(unseen_cards):
                    label, point, _ = unseen_cards[offset]
                else:
                    point = pass_slot_point(slot_index)
                    label = f"第{card_number}张通行证"
                if not self._click_pass_point(point, label, after_sleep=.8):
                    return self._fail(f"{label}入口点击")
                outcome = self._claim_opened_pass(label, check_all_tabs=True)
                if outcome == "failed":
                    return self._fail(f"{label}领取复核")
                if outcome == "claimed":
                    claimed_cards.append(label)

        if claimed_cards:
            self.info_set("通行证领奖", f"已逐张检查前{total}张，领取：" + "、".join(claimed_cards))
        else:
            self.info_set("通行证领奖", f"已逐张检查前{total}张，当前无可领取奖励")
        return True

    def _open_pass_page(self):
        attempted = False

        def locate():
            nonlocal attempted
            view, boxes, frame = self._read_pass_view()
            if view.state in PASS_PAGE_STATES:
                return True
            height, width = frame.shape[:2]
            if pass_title_count(boxes, width, height):
                return True  # 标题先于卡片显示，等待入页确认，不能穿透遮罩点主页。
            if view.state == "popup":
                return self._fail("通行证入口被弹窗遮挡")
            if not self._frame_confirms_home(frame, "通行证入口前主页确认"):
                return None

            def rescan(region):
                return self._shared_vision().ocr_boxes(
                    frame, "通行证入口", relative_roi=region, target_height=0,
                    ocr_scale=3, minimum_threshold=.55, raise_on_error=True,
                )

            point = home_pass_entry(boxes, width, height, rescan=rescan)
            if point is None:
                return self._fail("未找到唯一的通行证入口")
            attempted = True
            return self.operate_click(*point, name="通行证入口", after_sleep=.8,
                                      require_fresh_target=True) is not False

        result = self.click_relocating_unsent(locate)
        if result is None and not attempted and self.prepare_home("通行证入口前主页确认"):
            result = self.click_relocating_unsent(locate)
        return result if result is not None else self._fail("未确认主页或通行证页")

    def _claim_season_passes(self):
        if not self._open_pass_page():
            return False
        view = self._wait_pass_page()
        if view is None:
            return self._fail("进入通行证页")
        config = getattr(self, "config", None) or {}
        mode = str(config.get(PASS_MODE_KEY, PASS_MODE_AUTO) or PASS_MODE_AUTO)
        if mode == PASS_MODE_SLOTS:
            slot_count = config.get(PASS_SLOT_COUNT_KEY, PASS_VISIBLE_SLOTS)
            return self._claim_season_passes_by_slots(slot_count)
        return self._claim_season_passes_by_badge()

    def run(self, *, after_pvp=False):
        """Claim daily/weekly missions, season pass, and optional mail rewards.

        @param after_pvp When True, skip mail and only recheck post-PVP mission rewards.
        @returns True when all requested reward sections succeed or are disabled.
        """
        if not bool(self.config.get("启用", True)):
            self.info_set("状态", "每日及每周奖励已禁用。")
            return True
        sections = [section for section, key in zip(SECTIONS, ("领取每日奖励", "领取每周奖励"))
                    if bool(self.config.get(key, True))]
        season_pass = bool(self.config.get("领取赛季通行证奖励", True))
        mail = not after_pvp and bool(self.config.get("领取邮件", True))
        if not sections and not season_pass and not mail:
            if not after_pvp:
                self.info_set("状态", "未开启奖励领取。")
            return True
        self.info_set("状态", "复查 PVP 后新增奖励。" if after_pvp else "开始领取每日及每周奖励。")
        swept = sweep_reward_rows(self) if len(sections) == len(SECTIONS) else None
        if swept is False:
            return self._fail("每日结算奖励领取后未能复核")
        if sections and swept is None:
            if not self._claim_missions(sections):
                return False
            if not self._return_from_missions():
                return self._fail("返回主页")
        if season_pass and not self._claim_season_passes():
            return False
        if season_pass and not self._return_from_pass():
            return self._fail("从通行证返回主页")
        if mail:
            self.info_set("状态", "正在领取邮件。")
            if not self._claim_mail():
                return False
        self.info_set("状态", "每日及每周奖励完成：当前可领取奖励已领完。")
        self.log_completion("每日及每周奖励：领取检查完成。")
        return True
