"""Claim daily, weekly and monthly free diamond packs in the paid shop."""

from __future__ import annotations

from time import monotonic, time

import cv2

from src.diagnostics.runtime import capture_failure_frame
from src.icons import TaskIcon
from src.interaction.BD2Interaction import InputTargetChanged, UnsentInputRetry
from src.tasks import run_history
from src.tasks.BaseBD2Task import BaseBD2Task
from src.tasks.paid_shop_vision import (
    DIALOG_ROI,
    HOME_PAY_SHOP_LABEL_ROI,
    PAID_SHOP_CLAIM_STEP,
    PAID_SHOP_FREE_PACK_DESCRIPTION,
    PAID_SHOP_FREE_PACK_NAME,
    PAID_SHOP_FREE_PACK_OWNER,
    PAID_SHOP_SKIP_KEY,
    SHOP_BACK_FALLBACK_POINT,
    SHOP_GRID_SCROLL_POINT,
    ConfirmDialogState,
    FreePackCard,
    PaidShopScreen,
    detect_modal_panel_bounds,
    dialog_matches_card,
)
from src.utils.calibration import FHD_1080
from src.utils.image_utils import points_within

MAX_CLAIMS_PER_RUN = 3
MAX_SCAN_ROUNDS = 8
GRID_SCROLL_ROUNDS = 3
GRID_SCROLL_NOTCHES = 3
GRID_DIFF_SETTLED = 1.5
POINT_STABILITY_TOLERANCE = 0.012
NAV_ATTEMPTS = 3
EXIT_ATTEMPTS = 4


def _shop_cycle() -> float:
    return run_history.task_day_start_ts(PAID_SHOP_FREE_PACK_NAME)


def _record_cycle(record: dict) -> float | None:
    try:
        return float(record["scope"])
    except (KeyError, TypeError, ValueError):
        return None


def _pending_shop() -> dict[str, dict]:
    return run_history.default_store().pending_stages(PAID_SHOP_FREE_PACK_OWNER, "")


class PaidShopFreePackTask(BaseBD2Task):
    """Claim daily, weekly and monthly free diamond packs via mouse-only guards."""

    waits_for_login = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = PAID_SHOP_FREE_PACK_NAME
        self.description = PAID_SHOP_FREE_PACK_DESCRIPTION
        self.icon = TaskIcon.CERTIFICATE
        self.group_name = "日常/周常"
        self.group_icon = TaskIcon.CALENDAR
        self.visible = True
        self.default_config.update({"启用": True})
        self._grid_scrolled = False

    def _read_shop(self) -> PaidShopScreen:
        frame = self.capture_frame()
        boxes = self.ocr(
            frame=frame,
            threshold=0.55,
            target_height=FHD_1080.height,
            log=False,
            name="付费商店",
        )
        return PaidShopScreen(frame, boxes)

    def _read_region(
        self,
        frame,
        bounds: tuple[float, float, float, float],
        name: str,
        *,
        threshold: float = 0.55,
    ) -> PaidShopScreen:
        x, y, to_x, to_y = bounds
        boxes = self.ocr(
            x=x,
            y=y,
            to_x=to_x,
            to_y=to_y,
            frame=frame,
            threshold=threshold,
            log=False,
            name=name,
        )
        return PaidShopScreen(frame, boxes)

    def _wait_shop(self, predicate, *, timeout: float = 6.0, poll: float = 0.35):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            view = self._read_shop()
            if predicate(view):
                return view
            self.sleep(poll)
        return None

    def _click_with_unsent_retry(
        self,
        locate,
        name: str,
        *,
        after_sleep: float = 0.7,
    ) -> bool:
        retry = UnsentInputRetry()
        while True:
            point = locate()
            if point is None:
                return False
            try:
                result = retry.call(
                    self.operate_click,
                    *point,
                    name=name,
                    down_time=0.10,
                    after_sleep=after_sleep,
                    require_fresh_target=True,
                )
            except InputTargetChanged as error:
                if not error.input_not_dispatched:
                    raise
                if not retry.allow(error):
                    return False
                self.sleep(0.25)
                continue
            return result is not False

    def _home_entry_point(self, frame) -> tuple[float, float] | None:
        if not self._frame_confirms_home(frame, "付费商店入口"):
            return None
        bar = self._read_region(frame, HOME_PAY_SHOP_LABEL_ROI, "付费商店入口")
        return bar.home_pay_shop_point

    def _open_paid_shop(self) -> PaidShopScreen | None:
        view = self._read_shop()
        if view.in_paid_shop or view.dialog_state.kind != "none":
            return view
        if view.loading:
            waited = self._wait_shop(lambda v: v.in_paid_shop or not v.loading, timeout=12.0)
            if waited is not None and waited.in_paid_shop:
                return waited
            view = waited or self._read_shop()

        if not (
            self._frame_confirms_home(view.frame, "付费商店入口")
            or self.prepare_home("付费商店入口")
        ):
            return None

        for attempt in range(1, NAV_ATTEMPTS + 1):
            first = self._home_entry_point(self.capture_frame())
            if first is None:
                self.sleep(0.4)
                continue
            self.sleep(0.3)
            second = self._home_entry_point(self.capture_frame())
            if not points_within(first, second, POINT_STABILITY_TOLERANCE):
                continue
            self.info_set("当前阶段", f"打开付费商店（{attempt}/{NAV_ATTEMPTS}）")
            if not self._click_with_unsent_retry(
                lambda: self._home_entry_point(self.capture_frame()),
                "打开付费商店",
                after_sleep=1.2,
            ):
                continue
            opened = self._wait_shop(
                lambda v: v.in_paid_shop or v.dialog_state.kind != "none",
                timeout=10.0,
            )
            if opened is not None:
                return opened
        return None

    def _open_pack_section(self, view: PaidShopScreen) -> PaidShopScreen | None:
        if view.in_pack_section:
            return view
        if not view.in_paid_shop:
            return None
        for attempt in range(1, NAV_ATTEMPTS + 1):
            if view.in_pack_section:
                return view
            if self._frame_confirms_home(view.frame, "付费商店大类切换"):
                return None
            if view.dialog_state.kind != "none":
                return None
            if view.pack_section_icon_point is None:
                return None
            self.info_set("当前阶段", f"切换礼包分类（{attempt}/{NAV_ATTEMPTS}）")

            def locate_pack_icon():
                current = self._read_shop()
                if current.dialog_state.kind != "none":
                    return None
                if self._frame_confirms_home(current.frame, "付费商店大类切换"):
                    return None
                return current.pack_section_icon_point

            if not self._click_with_unsent_retry(
                locate_pack_icon,
                "切换付费商店礼包大类",
                after_sleep=0.9,
            ):
                view = self._read_shop()
                continue
            opened = self._wait_shop(lambda v: v.in_pack_section, timeout=5.0)
            if opened is not None:
                return opened
            view = self._read_shop()
        return None

    def _open_regular_tab(self, view: PaidShopScreen) -> PaidShopScreen | None:
        if not view.on_regular_pack_page:
            for attempt in range(1, NAV_ATTEMPTS + 1):
                tab = view.regular_tab
                if tab is None:
                    return None
                if tab[0] and view.dialog_state.kind == "none":
                    break
                self.info_set("当前阶段", f"切换常规礼包（{attempt}/{NAV_ATTEMPTS}）")

                def locate_tab():
                    current = self._read_shop()
                    if current.dialog_state.kind != "none":
                        return None
                    found = current.regular_tab
                    return found[1] if found else None

                if not self._click_with_unsent_retry(
                    locate_tab, "切换常规礼包分页", after_sleep=0.8
                ):
                    view = self._read_shop()
                    continue
                switched = self._wait_shop(lambda v: v.on_regular_pack_page, timeout=5.0)
                if switched is not None:
                    view = switched
                    break
                view = self._read_shop()
            else:
                return None
        return self._wait_grid_settled(timeout=5.0)

    def _wait_grid_settled(self, *, timeout: float = 4.5) -> PaidShopScreen | None:
        deadline = monotonic() + timeout
        previous_thumb = None
        while monotonic() < deadline:
            view = self._read_shop()
            if view.dialog_state.kind != "none":
                return view
            if not view.on_regular_pack_page or not view.grid_rendered:
                previous_thumb = None
                self.sleep(0.35)
                continue
            thumb = view.grid_thumbnail()
            if previous_thumb is not None:
                if float(cv2.absdiff(previous_thumb, thumb).mean()) < GRID_DIFF_SETTLED:
                    return view
            previous_thumb = thumb
            self.sleep(0.35)
        return None

    def _scroll_grid_top(self) -> None:
        self.info_set("当前阶段", "回到常规礼包顶部")
        self.scroll_client(
            SHOP_GRID_SCROLL_POINT,
            1,
            count=GRID_SCROLL_NOTCHES * GRID_SCROLL_ROUNDS,
            after_sleep=0.7,
        )
        self._grid_scrolled = False

    def _scan_regular_grid(
        self,
    ) -> tuple[PaidShopScreen | None, FreePackCard | None, list[FreePackCard]]:
        seen: list[FreePackCard] = []
        last_view: PaidShopScreen | None = None
        steps = ["here"]
        if self._grid_scrolled:
            steps.append("top")
        steps.extend(["down"] * GRID_SCROLL_ROUNDS)

        for index, action in enumerate(steps):
            if action == "top":
                self._scroll_grid_top()
            elif action == "down":
                before = last_view.grid_thumbnail() if last_view is not None else None
                self.info_set("当前阶段", f"向下查找免费钻石礼包（第{index}次）")
                self.scroll_client(
                    SHOP_GRID_SCROLL_POINT, -1, count=GRID_SCROLL_NOTCHES, after_sleep=0.7
                )
                self._grid_scrolled = True
                after_view = self._wait_grid_settled(timeout=2.5)
                if after_view is None or after_view.dialog_state.kind != "none":
                    return after_view, None, seen
                last_view = after_view
                cards = list(after_view.free_cards)
                seen.extend(cards)
                candidate = after_view.claimable_card()
                if candidate is not None:
                    return after_view, candidate, seen
                if before is not None:
                    diff = float(cv2.absdiff(before, after_view.grid_thumbnail()).mean())
                    if diff < GRID_DIFF_SETTLED:
                        break
                continue

            view = self._wait_grid_settled(timeout=3.5 if index == 0 else 2.0)
            if view is None or view.dialog_state.kind != "none":
                return view, None, seen
            last_view = view
            cards = list(view.free_cards)
            seen.extend(cards)
            candidate = view.claimable_card()
            if candidate is not None:
                return view, candidate, seen

        return last_view, None, seen

    def _matching_card(self, card: FreePackCard) -> FreePackCard | None:
        view = self._read_shop()
        if not view.on_regular_pack_page or view.dialog_state.kind != "none":
            return None
        # A dialog may omit the period even when the grid shows it.
        number = card.pack_number
        if number is None:
            return None
        matches = [item for item in view.free_cards if item.pack_number == number]
        if len(matches) != 1:
            return None
        current = matches[0]
        if (not current.claimable or current.identity != card.identity
                or (current.bought, current.limit) != (card.bought, card.limit)):
            return None
        if not points_within(card.button_point, current.button_point, POINT_STABILITY_TOLERANCE):
            return None
        return current

    @staticmethod
    def _claim_verified(cards, title, period, bought, limit):
        matches = [card for card in cards if card.identity == (title, period)]
        if not matches or type(bought) is not int or type(limit) is not int:
            return False
        return all(card.done_mark or (card.limit == limit and card.bought == bought + 1)
                   for card in matches)

    def _read_dialog(self) -> tuple[PaidShopScreen, ConfirmDialogState]:
        frame = self.capture_frame()
        bounds = detect_modal_panel_bounds(frame) or DIALOG_ROI
        view = self._read_region(frame, bounds, "付费商店弹窗")
        return view, view.dialog_state

    def _dismiss_unsafe_dialog(self, cancel_point: tuple[float, float] | None) -> bool:
        if cancel_point is None:
            return False
        self._click_with_unsent_retry(
            lambda: self._read_dialog()[1].cancel_point,
            "取消非预期商店弹窗",
            after_sleep=0.7,
        )
        return self._wait_shop(lambda v: v.dialog_state.kind == "none", timeout=3.0) is not None

    def _handle_confirm_dialog(
        self,
        card: FreePackCard,
        cycle: str,
    ) -> tuple[bool, str, dict | None]:
        """Verify two stable frames of the safe free dialog before submitting purchase."""
        previous: ConfirmDialogState | None = None
        deadline = monotonic() + 6.0
        while monotonic() < deadline:
            _, dialog = self._read_dialog()
            if dialog.kind == "none":
                previous = None
                self.sleep(0.35)
                continue
            if dialog.kind == "bought_complete":
                return False, "提交前出现购买完成弹窗，未确认本次商品", None
            if dialog.kind == "unsafe_confirm":
                reason = dialog.reject_reason or "确认弹窗未通过防误购核验"
                detail_suffix = f"（命中：{dialog.reject_detail}）" if dialog.reject_detail else ""
                self.log_warning(f"付费商店免费礼包：{reason}{detail_suffix}，立即取消。")
                capture_failure_frame(self, "paid_shop_unsafe_dialog")
                self._dismiss_unsafe_dialog(dialog.cancel_point)
                return False, f"{reason}，已取消", None
            if dialog.kind != "safe_free_confirm" or dialog.confirm_point is None:
                previous = None
                self.sleep(0.35)
                continue
            if not dialog_matches_card(card.title, card.period, dialog.product_name):
                self.log_warning(
                    f"付费商店免费礼包：弹窗商品「{dialog.product_name}」"
                    f"与所选卡片「{card.title}（{card.period}）」不一致，立即取消。"
                )
                capture_failure_frame(self, "paid_shop_product_mismatch")
                self._dismiss_unsafe_dialog(dialog.cancel_point)
                return (
                    False,
                    f"弹窗商品「{dialog.product_name}」与所选卡片「{card.title}」不一致，已取消",
                    None,
                )
            if (
                previous is not None
                and previous.kind == "safe_free_confirm"
                and previous.product_name == dialog.product_name
                and points_within(
                    previous.confirm_point, dialog.confirm_point, POINT_STABILITY_TOLERANCE
                )
            ):
                if str(_shop_cycle()) != cycle:
                    self._dismiss_unsafe_dialog(dialog.cancel_point)
                    return False, "跨日刷新边界，已取消提交", None
                if _pending_shop():
                    self._dismiss_unsafe_dialog(dialog.cancel_point)
                    return False, "存在待核对的免费礼包领取记录", None
                evidence = {
                    "title": card.title,
                    "product": dialog.product_name,
                    "period": card.period,
                    "bought": card.bought,
                    "limit": card.limit,
                    "submitted_at": time(),
                    "cycle": float(cycle),
                }
                run_history.save_stage(
                    self, PAID_SHOP_CLAIM_STEP, "pending", scope=cycle, evidence=evidence
                )
                pending_record = run_history.read_stage(self, PAID_SHOP_CLAIM_STEP)

                def locate_safe_confirm():
                    _, current = self._read_dialog()
                    if (
                        current.kind != "safe_free_confirm"
                        or current.product_name != dialog.product_name
                        or not dialog_matches_card(card.title, card.period, current.product_name)
                        or current.confirm_point is None
                        or not points_within(
                            dialog.confirm_point,
                            current.confirm_point,
                            POINT_STABILITY_TOLERANCE,
                        )
                        or str(_shop_cycle()) != cycle
                        or run_history.read_stage(self, PAID_SHOP_CLAIM_STEP) != pending_record
                    ):
                        return None
                    return current.confirm_point

                self.info_set("当前阶段", f"确认领取：{dialog.product_name}")
                sent = self._click_with_unsent_retry(
                    locate_safe_confirm,
                    f"确认免费领取 {dialog.product_name}",
                    after_sleep=0.9,
                )
                if not sent:
                    run_history.default_store().retire_stages(
                        PAID_SHOP_FREE_PACK_OWNER,
                        {PAID_SHOP_CLAIM_STEP: pending_record},
                        "提交前弹窗变化或点击未发送",
                    )
                    _, current = self._read_dialog()
                    if current.cancel_point is not None:
                        self._dismiss_unsafe_dialog(current.cancel_point)
                    return False, "确认购买点击未发送，已中止", None
                return True, "", evidence
            previous = dialog
            self.sleep(0.35)

        _, final_dialog = self._read_dialog()
        if final_dialog.cancel_point is not None:
            self._dismiss_unsafe_dialog(final_dialog.cancel_point)
        return False, "未确认安全的免费礼包购买弹窗", None

    def _completion_button(self, previous):
        _, current = self._read_dialog()
        if current.kind == "bought_complete" and points_within(
            previous.confirm_point, current.confirm_point, POINT_STABILITY_TOLERANCE
        ):
            return current.confirm_point
        return None

    def _dismiss_bought_dialog(self) -> bool | None:
        """True for a confirmed receipt, None for a direct grid return, False on failure."""
        deadline = monotonic() + 8.0
        clicked = False
        while monotonic() < deadline:
            view, dialog = self._read_dialog()
            if dialog.kind == "bought_complete" and dialog.confirm_point is not None:
                if not clicked:
                    self.info_set("当前阶段", "关闭购买完成弹窗")
                    sent = self._click_with_unsent_retry(
                        lambda: self._completion_button(dialog),
                        "关闭购买完成弹窗",
                        after_sleep=0.8,
                    )
                    if not sent:
                        return False
                    clicked = True
                else:
                    # Retry once if the first click was swallowed while dialog stayed visible.
                    self._click_with_unsent_retry(
                        lambda: self._completion_button(dialog),
                        "再次关闭购买完成弹窗",
                        after_sleep=0.8,
                    )
            elif dialog.kind == "unsafe_confirm":
                self._dismiss_unsafe_dialog(dialog.cancel_point)
                return False
            elif dialog.kind == "none" and clicked:
                return True
            elif dialog.kind == "none" and not clicked:
                full = self._read_shop()
                if full.on_regular_pack_page and full.grid_rendered:
                    return None
            self.sleep(0.35)
        return False

    def _claim_single_card(
        self, card: FreePackCard, cycle: str
    ) -> tuple[bool, str]:
        self.sleep(0.35)
        stable = self._matching_card(card)
        if stable is None or stable.button_point is None:
            return False, f"免费礼包「{card.title}」位置未连续稳定"

        self.info_set(
            "免费钻石礼包",
            f"{stable.title}（{stable.period}{stable.bought}/{stable.limit}）",
        )
        self.info_set("当前阶段", f"点击免费：{stable.title}")

        def locate_card_button():
            current = self._matching_card(stable)
            return current.button_point if current else None

        if not self._click_with_unsent_retry(
            locate_card_button,
            f"点击免费礼包 {stable.title}",
            after_sleep=0.8,
        ):
            return False, f"未能点击免费礼包「{stable.title}」"

        ok, reason, evidence = self._handle_confirm_dialog(stable, cycle)
        if not ok:
            return False, reason

        receipt = self._dismiss_bought_dialog()
        if receipt is False:
            return False, f"领取「{stable.title}」后未确认关闭购买完成弹窗"

        settled = self._wait_grid_settled(timeout=4.0)
        if settled is None or settled.dialog_state.kind != "none":
            return False, f"领取「{stable.title}」后常规礼包列表未恢复"

        cards = settled.free_cards
        if str(_shop_cycle()) != cycle or any(
            item.unclaimed_unread or (item.identity == stable.identity and item.claimable)
            for item in cards
        ):
            return False, f"领取「{stable.title}」后列表状态待核对"
        if not receipt and not self._claim_verified(
            cards, *stable.identity, stable.bought, stable.limit
        ):
            return False, f"未确认「{stable.title}」领取次数变化，结果待核对"

        run_history.save_stage(
            self,
            PAID_SHOP_CLAIM_STEP,
            "done",
            scope=cycle,
            evidence={**evidence, "confirmed_at": time()},
        )
        self.log_info(f"付费商店免费礼包：已领取「{stable.title}」（发往商品邮箱）。")
        return True, ""

    def _reconcile_pending(
        self,
        pending: dict[str, dict],
        cycle: str,
        scan_view: PaidShopScreen | None,
        seen: list[FreePackCard],
    ) -> tuple[bool, str]:
        if len(pending) != 1:
            return False, "存在多笔待核对的免费礼包记录"
        if scan_view is None or not (scan_view.on_regular_pack_page and scan_view.grid_rendered):
            return False, "待核对记录无法在常规礼包页确认"
        step, record = next(iter(pending.items()))
        evidence = record.get("evidence") or {}
        identity = (str(evidence.get("title") or ""), str(evidence.get("period") or ""))
        if not identity[0]:
            return False, "上次免费礼包待核对记录缺少商品标识"
        if any(card.unclaimed_unread for card in seen):
            return False, f"核对「{identity[0]}」时发现标题未读出的可领卡片"
        if any(card.claimable and card.identity == identity for card in seen):
            return False, f"上次领取「{identity[0]}」结果未确认，仍显示可领"
        if not self._claim_verified(seen, *identity, evidence.get("bought"), evidence.get("limit")):
            return False, f"未确认上次「{identity[0]}」的领取次数变化"
        run_history.save_stage(
            self,
            step,
            "done",
            scope=cycle,
            evidence={**evidence, "reconciled_at": time()},
        )
        self.log_info(f"付费商店免费礼包：已核实上次「{identity[0]}」领取完成。")
        return True, ""

    def _leave_paid_shop_to_home(self) -> bool:
        for step in range(1, EXIT_ATTEMPTS + 1):
            view = self._read_shop()
            if self._frame_confirms_home(view.frame, "付费商店退出确认"):
                return True
            dialog = view.dialog_state
            if dialog.kind == "bought_complete" and dialog.confirm_point is not None:
                self._click_with_unsent_retry(
                    lambda: self._completion_button(dialog),
                    "退出前关闭购买完成弹窗",
                    after_sleep=0.7,
                )
                continue
            if dialog.cancel_point is not None:
                self._dismiss_unsafe_dialog(dialog.cancel_point)
                continue
            if view.in_paid_shop:
                clicked = self._click_top_left_back(view.frame, step)
                if not clicked:
                    self.operate_click(
                        *SHOP_BACK_FALLBACK_POINT,
                        name="退出付费商店",
                        after_sleep=0.9,
                    )
                else:
                    self.sleep(0.9)
                continue
            break
        return bool(self.recover_daily_home())

    def _run_paid_shop(self, cycle: str) -> tuple[bool, str]:
        self._grid_scrolled = False
        pending = _pending_shop()
        older = {
            step: record
            for step, record in pending.items()
            if (rec_cycle := _record_cycle(record)) is not None and rec_cycle < float(cycle)
        }
        if older:
            run_history.default_store().retire_stages(
                PAID_SHOP_FREE_PACK_OWNER, older, "跨日退役"
            )
            pending = _pending_shop()

        view = self._open_paid_shop()
        if view is None:
            return False, "未确认打开付费商店"

        if view.dialog_state.kind != "none":
            if view.dialog_state.kind == "bought_complete":
                if self._dismiss_bought_dialog() is False:
                    return False, "未能关闭付费商店残留购买完成弹窗"
            elif view.dialog_state.cancel_point is not None:
                if not self._dismiss_unsafe_dialog(view.dialog_state.cancel_point):
                    return False, "未能关闭付费商店残留确认弹窗"
            view = self._read_shop()

        view = self._open_pack_section(view)
        if view is None:
            return False, "未能切到付费商店「礼包」分类"

        view = self._open_regular_tab(view)
        if view is None or view.dialog_state.kind != "none":
            return False, "未能确认付费商店「常规礼包」页面"

        if pending:
            reconcile_view, _, seen = self._scan_regular_grid()
            ok, reason = self._reconcile_pending(pending, cycle, reconcile_view, seen)
            if not ok:
                return False, reason

        claimed_titles: list[str] = []
        claimed_identities: set[tuple[str, str]] = set()
        last_seen: list[FreePackCard] = []
        last_view: PaidShopScreen | None = view
        for _ in range(MAX_SCAN_ROUNDS):
            if str(_shop_cycle()) != cycle:
                return False, "执行过程中跨过每日刷新时间，已停止"
            scan_view, candidate, seen = self._scan_regular_grid()
            last_view = scan_view
            last_seen = seen
            if scan_view is None:
                return False, "常规礼包页面识别中断"
            if scan_view.dialog_state.kind != "none":
                if scan_view.dialog_state.cancel_point is not None:
                    self._dismiss_unsafe_dialog(scan_view.dialog_state.cancel_point)
                return False, "常规礼包扫描时出现非预期弹窗"
            if candidate is None:
                break
            if candidate.identity in claimed_identities:
                return False, f"免费礼包「{candidate.title}」本轮已领取但仍显示可领，停止重复提交"
            if len(claimed_titles) >= MAX_CLAIMS_PER_RUN:
                return False, f"本轮已领取 {MAX_CLAIMS_PER_RUN} 份仍有可领卡片，已停止复核"
            ok, reason = self._claim_single_card(candidate, cycle)
            if not ok:
                return False, reason
            claimed_titles.append(candidate.title)
            claimed_identities.add(candidate.identity)
        else:
            return False, "免费礼包扫描达到上限，仍有未处理项"

        if any(card.unclaimed_unread for card in last_seen):
            return False, "检测到可领「免费」按钮但商品标题未读出，安全跳过"

        if claimed_titles:
            summary = f"已领取 {len(claimed_titles)} 份免费钻石礼包（{'、'.join(claimed_titles)}）"
            self.info_set("商店领取结果", summary)
            return True, summary

        used_cards = [card for card in last_seen if card.used_up]
        if (
            last_view is not None
            and last_view.on_regular_pack_page
            and last_view.grid_rendered
            and used_cards
        ):
            self.info_set("商店领取结果", "今日免费钻石礼包均已领完")
            return True, "付费商店免费钻石礼包今日均已领完"

        return False, "常规礼包页未确认免费钻石礼包状态"

    def run(self) -> bool:
        """Run paid-shop free diamond pack claim and always return home safely."""
        if not bool(self.config.get("启用", True)):
            return False
        self.info_set(PAID_SHOP_SKIP_KEY, "")
        self.info_set("商店领取结果", "")
        cycle = str(_shop_cycle())
        self.info_set("日常周期", float(cycle))

        completed, detail = self._run_paid_shop(cycle)
        if not completed:
            capture_failure_frame(self, "paid_shop_free_pack_failed")
        at_home = self._leave_paid_shop_to_home()

        if completed and at_home:
            self.info_set("状态", f"{detail}。")
            self.log_completion(f"付费商店免费礼包：{detail}。")
            return True

        if completed and not at_home:
            reason = f"{detail}，但退出付费商店返回主页未确认"
            self.info_set("状态", f"付费商店免费礼包失败：{reason}。")
            self.log_warning(reason)
            capture_failure_frame(self, "paid_shop_home_unconfirmed", terminal=True)
            return False

        self.log_warning(f"付费商店免费礼包：{detail}")
        if at_home and not _pending_shop():
            self.info_set(PAID_SHOP_SKIP_KEY, detail)
            self.info_set("状态", f"付费商店免费礼包未完成：{detail}。")
            return False

        reason = detail if at_home else f"{detail}，且未确认返回主页"
        self.info_set("状态", f"付费商店免费礼包失败：{reason}。")
        return False
