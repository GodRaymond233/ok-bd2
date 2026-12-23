from __future__ import annotations

from time import monotonic

from src.interaction.BD2Interaction import retry_unsent_step
from src.tasks.map_trade.models import (
    MERCHANT_CARD_ID,
    MapPageMode,
    MatchResult,
    NavigationResult,
    ScreenState,
)
from src.tasks.map_trade.navigator_constants import (
    BARGAIN_CONFIRM_POINT,
    BARGAIN_POINT,
    BARGAIN_PROMPT_KEYWORD,
    BARGAIN_PROMPT_TIMEOUT,
    BARGAIN_SHOP_CONFIRM_POPUP_KEYWORD,
    BARGAIN_SHOP_CONFIRM_STABLE_HITS,
    BARGAIN_SHORTAGE_KEYWORD,
    BARGAIN_SHORTAGE_MESSAGE,
    CHAPTER_HOME_POINT,
    CHAPTER_HOME_TEMPLATES,
    DISCOUNT_SHOP_BACK_POINT,
    DISCOUNT_SHOP_CLOSE_CONTROL_TEMPLATES,
    DISCOUNT_SHOP_CLOSE_DIALOG_REGION,
    DISCOUNT_SHOP_CLOSE_KEYWORDS,
    DISCOUNT_SHOP_CLOSE_POINT,
    DISCOUNT_SHOP_CLOSE_TIMEOUT,
    MERCHANT_AUTO_NAV_POLL_INTERVAL,
    MERCHANT_AUTO_NAV_START_TIMEOUT,
    MERCHANT_AUTO_NAV_TEMPLATE,
    MERCHANT_AUTO_NAV_TIMEOUT,
    MERCHANT_CLICK_LOCATION_FAILURE_MESSAGE,
    MERCHANT_CLICK_LOCATION_TEMPLATE,
    MERCHANT_NAV_CONFIRM_OCR_ROI,
    MERCHANT_NAV_GUIDE_TEMPLATE,
    MERCHANT_NAV_GUIDE_TIMEOUT,
    MERCHANT_NAV_LANDMARK_TIMEOUT,
    MERCHANT_NAV_MENU_OCR_INTERVAL,
    MERCHANT_NAV_MENU_OCR_ROI,
    MERCHANT_NAV_MENU_OCR_TIMEOUT,
    Q_SP6_BARGAIN_CLICK_DELAY,
    Q_SP6_BARGAIN_OCR_TIMEOUT,
    Q_SP6_BARGAIN_RECHECK_DELAY,
    Q_SP6_SHOP_PAGE_KEYWORDS,
    Q_SP6_SHOP_PAGE_OCR_INTERVAL,
    Q_SP6_SHOP_PRIORITY_TIMEOUT,
    QUICK_SWITCH_BACK_TEMPLATE,
    RETURN_HOME_TIMEOUT,
    SHOP_CLOSE_CLICK_INTERVAL,
    SHOP_CLOSE_CLICK_RETRIES,
    STORY_CARD_MAX_RETRIES,
    STORY_CARD_RETRY_CONSECUTIVE_FRAMES,
    STORY_CARD_RETRY_WAIT_SECONDS,
    TRADE_CARD_LEAVE_TIMEOUT,
)
from src.tasks.map_trade.trader_constants import (
    BUY_TO_SELL_SOLD_OUT_STABLE_HITS,
    BUY_TO_SELL_SOLD_OUT_TEMPLATE,
    SALE_AVAILABLE_PATTERN,
    SALE_CLOSE_POINT,
    SALE_DIALOG_REGION,
    SALE_DIALOG_TIMEOUT,
    SALE_OCR_INTERVAL,
    SALE_OWNED_PATTERN,
)
from src.tasks.map_trade.vision import normalize_text
from src.utils.network_spinner import network_spinner_visible
from src.utils.user_action_hint import report_user_action


class TradeNavigationMixin:
    def enter_q_sp6_buy_flow(self) -> NavigationResult:
        """Run the buy entry flow and stop after the discounted shop page is confirmed."""

        self._status("导航状态", "优先识别MerchantClickLocation.png")
        shop_opened = self._enter_q_sp6_shop(
            Q_SP6_SHOP_PRIORITY_TIMEOUT,
            log_timeout=False,
        )
        if not shop_opened:
            entered = self._click_trade_card(MERCHANT_CARD_ID, after_sleep=0.0)
            if not entered.success:
                return entered

            self._status("导航状态", "持续识别MerchantClickLocation.png")
            shop_opened = self._enter_q_sp6_shop(
                self._loading_timeout(),
                log_timeout=True,
            )
            if not shop_opened:
                shop_opened = self._auto_navigate_to_merchant_shop()
            if not shop_opened:
                return NavigationResult(
                    False,
                    self.classify(),
                    MERCHANT_CLICK_LOCATION_FAILURE_MESSAGE,
                )

        self.task.sleep(Q_SP6_BARGAIN_RECHECK_DELAY)
        self._status("导航状态", "确认砍价入口")
        if not self._wait_for_ocr_keywords(
            ("砍价",),
            Q_SP6_BARGAIN_OCR_TIMEOUT,
            "砍价入口",
        ):
            return NavigationResult(False, self.classify(), "商店页面未识别到砍价入口")
        self.task.sleep(Q_SP6_BARGAIN_CLICK_DELAY)
        self.task.operate_click(*BARGAIN_POINT, after_sleep=0.0)

        blocked = self._wait_for_bargain_prompt()
        if blocked:
            return NavigationResult(False, self.classify(), blocked)
        self.task.operate_click(*BARGAIN_CONFIRM_POINT, after_sleep=0.0)
        if not self._wait_for_bargain_shop_confirmation():
            return NavigationResult(
                False,
                self.classify(),
                "砍价确认后未通过OCR确认商店页面",
            )
        return NavigationResult(True, ScreenState.SHOP, "已通过OCR确认商店页面")

    def _enter_q_sp6_shop(
        self,
        timeout: float,
        *,
        log_timeout: bool,
        interval: float = 0.5,
    ) -> bool:
        if not self._click_merchant_interaction(
            timeout,
            after_sleep=0.0,
            interval=interval,
            log_timeout=log_timeout,
        ):
            return False
        self._status("商店进入", "成功，已点击MerchantClickLocation中心")
        return True

    def _click_merchant_interaction(
        self,
        timeout: float,
        *,
        after_sleep: float,
        interval: float = 0.25,
        log_timeout: bool = True,
    ) -> bool:
        """Find the calibrated merchant location crop and click its center."""

        end_at = monotonic() + max(0.0, timeout)
        last = MatchResult(-1.0, (0, 0), (0, 0))

        def enter():
            nonlocal last
            current = self.vision.capture()
            state = self.classify_trade(current)
            if state == ScreenState.MERCHANT_DIALOG:
                return True
            last = self.vision.match(current, MERCHANT_CLICK_LOCATION_TEMPLATE)
            if (state != ScreenState.SANDBOX or monotonic() > end_at
                    or not self.vision.passes(last, MERCHANT_CLICK_LOCATION_TEMPLATE)):
                # 已找到过地标，失去现场后不可再从切卡或自动寻路重入。
                raise RuntimeError("商人交互前页面或地标变化，停止本次跑商")
            self._status("商人交互点击位置", f"center={last.center}")
            self.vision.click_client(last.center, current.shape, after_sleep=after_sleep)
            return True

        first = True
        while monotonic() <= end_at:
            frame = self.vision.capture()
            last = self.vision.match(frame, MERCHANT_CLICK_LOCATION_TEMPLATE)
            passed = self.vision.passes(last, MERCHANT_CLICK_LOCATION_TEMPLATE)
            if first and not passed and self.classify_trade(frame) == ScreenState.MERCHANT_DIALOG:
                return True
            first = False
            self._status(
                MERCHANT_CLICK_LOCATION_TEMPLATE.name,
                (
                    f"{'pass' if passed else 'miss'}; match={last.score:.3f}; "
                    f"pixel={last.pixel_score:.3f}; zncc={last.zncc_score:.3f}"
                ),
            )
            if passed:
                return retry_unsent_step(self.task, enter)
            self.task.sleep(interval)
        if log_timeout:
            self.task.log_warning(
                f"跑商：{MERCHANT_CLICK_LOCATION_FAILURE_MESSAGE}，"
                f"最后匹配={last.score:.3f}/{last.pixel_score:.3f}/{last.zncc_score:.3f}。"
            )
        return False

    def _auto_navigate_to_merchant_shop(self) -> bool:
        """地标不在视野时，经小地图导航菜单自动移动到商店，再重新识别地标。"""

        self._status("导航状态", "商人地标不可见，尝试小地图导航到商店")
        if not self.vision.click_template(
            MERCHANT_NAV_GUIDE_TEMPLATE,
            timeout=MERCHANT_NAV_GUIDE_TIMEOUT,
            after_sleep=0.8,
        ):
            self.task.log_warning("跑商：未识别到小地图导航按钮，无法自动寻路到商店。")
            return False
        if not self._click_merchant_nav_destination():
            return False
        if not self._wait_merchant_auto_navigation():
            return False
        return self._click_merchant_interaction(
            MERCHANT_NAV_LANDMARK_TIMEOUT,
            after_sleep=1.2,
        )

    def _click_merchant_nav_destination(self) -> bool:
        """在导航菜单中依次 OCR 点击"商店"目的地与"确认"按钮。"""

        end_at = monotonic() + MERCHANT_NAV_MENU_OCR_TIMEOUT
        while monotonic() <= end_at:
            if self.vision.click_ocr(
                [r"商店"],
                roi=MERCHANT_NAV_MENU_OCR_ROI,
                after_sleep=0.8,
                name="商店导航",
            ):
                break
            self.task.sleep(MERCHANT_NAV_MENU_OCR_INTERVAL)
        else:
            self.task.log_warning("跑商：小地图导航菜单未识别到商店目的地。")
            return False

        end_at = monotonic() + MERCHANT_NAV_MENU_OCR_TIMEOUT
        while monotonic() <= end_at:
            if self.vision.click_ocr(
                [r"确认"],
                roi=MERCHANT_NAV_CONFIRM_OCR_ROI,
                after_sleep=0.8,
                name="商店导航确认",
            ):
                return True
            self.task.sleep(MERCHANT_NAV_MENU_OCR_INTERVAL)
        self.task.log_warning("跑商：小地图导航确认按钮未出现。")
        return False

    def _wait_merchant_auto_navigation(self) -> bool:
        """等待自动移动开始并结束；地标提前进入视野时立即放行。"""

        started_at = monotonic()
        end_at = started_at + MERCHANT_AUTO_NAV_TIMEOUT
        seen = False
        while monotonic() <= end_at:
            frame = self.vision.capture()
            landmark = self.vision.match(frame, MERCHANT_CLICK_LOCATION_TEMPLATE)
            if self.vision.passes(landmark, MERCHANT_CLICK_LOCATION_TEMPLATE):
                self._status(
                    "自动移动到商店",
                    f"地标已进入视野 center={landmark.center}",
                )
                return True
            active = self.vision.passes(
                self.vision.match(frame, MERCHANT_AUTO_NAV_TEMPLATE),
                MERCHANT_AUTO_NAV_TEMPLATE,
            )
            if active:
                seen = True
            elif seen:
                self._status("自动移动到商店", "自动移动已结束")
                return True
            if not seen and monotonic() - started_at >= MERCHANT_AUTO_NAV_START_TIMEOUT:
                self.task.log_warning("跑商：确认导航后未观察到自动移动。")
                return False
            self.task.sleep(MERCHANT_AUTO_NAV_POLL_INTERVAL)
        self.task.log_warning("跑商：自动移动到商店超时。")
        return False

    def wait_for_q_sp6_sandbox(
        self,
        timeout: float,
        *,
        interval: float = 0.25,
        log_timeout: bool = True,
    ) -> bool:
        """Strictly confirm the trade sandbox and the Q_sp6 merchant location.

        The merchant-location template remains scoped to the explicit trade
        flow.  It is never added to the shared story or PVP classifiers.
        """

        self._status("导航状态", "等待第六章箱庭确认")
        end_at = monotonic() + max(0.0, timeout)
        last_state = ScreenState.UNKNOWN
        last = MatchResult(-1.0, (0, 0), (0, 0))
        while True:
            frame = self.vision.capture()
            last_state = self._classify_trade_frame(frame)
            last = self.vision.match(frame, MERCHANT_CLICK_LOCATION_TEMPLATE)
            merchant_passed = self.vision.passes(
                last,
                MERCHANT_CLICK_LOCATION_TEMPLATE,
            )
            self._status(
                "Q_sp6商人前确认",
                (
                    f"state={last_state.value}; "
                    f"merchant={'pass' if merchant_passed else 'miss'}; "
                    f"match={last.score:.3f}; pixel={last.pixel_score:.3f}; "
                    f"zncc={last.zncc_score:.3f}"
                ),
            )
            if last_state == ScreenState.SANDBOX and merchant_passed:
                return True
            if monotonic() >= end_at:
                break
            self.task.sleep(interval)
        if log_timeout:
            self.task.log_warning(
                "跑商：未同时确认 Q_sp6 箱庭与商人位置，"
                f"state={last_state.value}, "
                f"merchant={last.score:.3f}/{last.pixel_score:.3f}/{last.zncc_score:.3f}。"
            )
        return False

    def select_trade_card(self, card_id: str) -> NavigationResult:
        """Enter a trade card using trade-only sandbox evidence."""

        selected = self._click_trade_card(card_id, after_sleep=1.0)
        if not selected.success:
            return selected
        if self.wait_for_q_sp6_sandbox(self._loading_timeout()):
            return NavigationResult(True, ScreenState.SANDBOX, card_id)
        return NavigationResult(False, self.classify_trade(), f"{card_id}跑商箱庭确认超时")

    def _click_trade_card(self, card_id: str, *, after_sleep: float) -> NavigationResult:
        for _ in range(2):
            result = retry_unsent_step(
                self.task, self._click_trade_card_once, card_id, after_sleep=after_sleep,
            )
            if result.success or result.state != ScreenState.CARD_MENU:
                break
        if not result.success:
            return result
        badge = getattr(self, "_last_trade_card_badge", None)
        if badge is None:
            return result
        return self._confirm_left_trade_card_menu(card_id, badge)

    def _confirm_left_trade_card_menu(self, card_id: str, badge) -> NavigationResult:
        """Confirm a trade card click leaves the cartridge menu; retry only on clean menu frames."""
        started_at = monotonic()
        end_at = started_at + TRADE_CARD_LEAVE_TIMEOUT
        last_click_at = started_at
        card_menu_hits = 0
        retries = 0
        while monotonic() <= end_at:
            frame = self.vision.capture()
            if frame is None or self._black_frame(frame):
                return NavigationResult(True, ScreenState.LOADING, card_id)
            if not self._card_menu_visible(frame):
                return NavigationResult(True, ScreenState.UNKNOWN, card_id)
            if network_spinner_visible(frame):
                card_menu_hits = 0
                last_click_at = max(last_click_at, monotonic())
            else:
                card_menu_hits += 1
                if (
                    retries < STORY_CARD_MAX_RETRIES
                    and card_menu_hits >= STORY_CARD_RETRY_CONSECUTIVE_FRAMES
                    and monotonic() - last_click_at >= STORY_CARD_RETRY_WAIT_SECONDS
                ):
                    reconfirmed = self._confirm_story_badge_before_click(frame, badge)
                    if reconfirmed is None:
                        return NavigationResult(
                            False,
                            ScreenState.CARD_MENU,
                            f"{card_id}卡带补点前角标未确认，停止补点",
                        )
                    reconfirmed_frame, badge = reconfirmed
                    self._status("跑商卡带补点", f"仍在卡带页，补点{card_id}")
                    self.vision.click_client(
                        badge.best.result.center, reconfirmed_frame.shape, after_sleep=0.0,
                    )
                    retries += 1
                    last_click_at = monotonic()
                    card_menu_hits = 0
                    continue
            self.task.sleep(0.5)
        return NavigationResult(
            False, ScreenState.CARD_MENU, f"{card_id}点击后仍停留在卡带页",
        )

    def _click_trade_card_once(self, card_id: str, *, after_sleep: float) -> NavigationResult:
        self._last_trade_card_badge = None
        located = self._locate_story_card(card_id)
        if isinstance(located, NavigationResult):
            return located
        confirmed = self._confirm_story_badge_before_click(
            located.frame, located.badge,
        )
        if confirmed is None:
            return NavigationResult(
                False,
                ScreenState.CARD_MENU,
                f"剧情游戏卡{located.card.number}点击前角标复核失败，已停止点击",
            )
        badge_frame, badge = confirmed
        self._last_trade_card_badge = badge
        result = badge.best.result
        self._status(
            f"剧情游戏卡{located.card.number}角标点击中心",
            (
                f"center=({result.center[0]},{result.center[1]}), "
                f"match={result.score:.3f}, pixel={result.pixel_score:.3f}, "
                f"zncc={result.zncc_score:.3f}, margin={badge.margin:.3f}, "
                f"ocr={badge.ocr_number if badge.ocr_number is not None else '-'}"
            ),
        )
        self.vision.click_client(result.center, badge_frame.shape, after_sleep=after_sleep)
        return NavigationResult(True, ScreenState.CARD_MENU, card_id)

    def _wait_for_bargain_prompt(self) -> str | None:
        """Return ``None`` when the prompt is shown, otherwise why bargaining is blocked."""

        end_at = monotonic() + BARGAIN_PROMPT_TIMEOUT
        last_text = ""
        while monotonic() <= end_at:
            matched, text = self._ocr_keywords_in_frame(
                self.vision.capture(), (BARGAIN_PROMPT_KEYWORD,), "砍价说明",
            )
            if matched:
                return None
            if BARGAIN_SHORTAGE_KEYWORD in normalize_text(self.vision.simplify(text)):
                self._status("砍价说明", BARGAIN_SHORTAGE_MESSAGE)
                report_user_action(
                    self.task,
                    "天赋特效药不足，无法砍价进入商店",
                    "请补充天赋特效药后重试",
                )
                return BARGAIN_SHORTAGE_MESSAGE
            last_text = text or last_text
            self.task.sleep(0.5)
        self.task.log_warning(f"跑商：砍价说明 OCR确认超时，OCR={last_text or '-'}。")
        return "未识别到砍价技能折扣说明"

    def _wait_for_bargain_shop_confirmation(self, timeout: float | None = None) -> bool:
        """Wait until the discounted shop page is confirmed by stable OCR.

        The bargain popup itself still exposes the shop keywords, so a frame only
        counts when the shop keywords are present and the popup-specific marker is
        absent on consecutive captures. When the daily stock is already sold out
        the purchase-button keyword never appears; the stable sold-out template
        then confirms the page under the same popup exclusion.
        """

        timeout = self._loading_timeout() if timeout is None else float(timeout)
        end_at = monotonic() + max(0.0, timeout)
        consecutive_hits = 0
        sold_out_hits = 0
        last_text = ""
        popup_marker = normalize_text(self.vision.simplify(BARGAIN_SHOP_CONFIRM_POPUP_KEYWORD))
        while True:
            frame = self.vision.capture()
            matched, text = self._ocr_keywords_in_frame(
                frame,
                Q_SP6_SHOP_PAGE_KEYWORDS,
                "砍价后商店页面",
            )
            last_text = text or last_text
            normalized = normalize_text(self.vision.simplify(text))
            popup_present = popup_marker in normalized
            if matched and not popup_present:
                consecutive_hits += 1
                sold_out_hits = 0
            else:
                consecutive_hits = 0
                sold_out = self.vision.match(frame, BUY_TO_SELL_SOLD_OUT_TEMPLATE)
                sold_out_passed = not popup_present and self.vision.passes(
                    sold_out,
                    BUY_TO_SELL_SOLD_OUT_TEMPLATE,
                )
                sold_out_hits = sold_out_hits + 1 if sold_out_passed else 0
                self._status(
                    "砍价后商店页面 售罄模板",
                    (
                        f"{'命中' if sold_out_passed else '未命中'} "
                        f"{sold_out_hits}/{BUY_TO_SELL_SOLD_OUT_STABLE_HITS}; "
                        f"popup={'yes' if popup_present else 'no'}; "
                        f"m={sold_out.score:.3f}, p={sold_out.pixel_score:.3f}, "
                        f"z={sold_out.zncc_score:.3f}"
                    ),
                )
            self._status(
                "砍价后商店页面 OCR稳定",
                f"{consecutive_hits}/{BARGAIN_SHOP_CONFIRM_STABLE_HITS}",
            )
            if consecutive_hits >= BARGAIN_SHOP_CONFIRM_STABLE_HITS:
                return True
            if sold_out_hits >= BUY_TO_SELL_SOLD_OUT_STABLE_HITS:
                self.task.log_info(
                    "跑商：未显示一键购买全部收藏，售罄模板已稳定命中，确认当天已购买完。"
                )
                return True
            if monotonic() >= end_at:
                break
            self.task.sleep(Q_SP6_SHOP_PAGE_OCR_INTERVAL)
        self.task.log_warning(f"跑商：砍价确认后未通过OCR确认商店页面，OCR={last_text or '-'}。")
        return False

    def _click_shop_close_control(self, after_sleep: float = 0.0) -> None:
        """Click the discount shop close control, template-first with a calibrated fallback."""

        for attempt in range(1, SHOP_CLOSE_CLICK_RETRIES + 1):
            frame = self.vision.capture()
            for spec in DISCOUNT_SHOP_CLOSE_CONTROL_TEMPLATES:
                result = self.vision.match(frame, spec)
                passed = self.vision.passes(result, spec)
                self._status(
                    spec.name,
                    (
                        f"{'pass' if passed else 'miss'}; "
                        f"match={result.score:.3f}; pixel={result.pixel_score:.3f}; "
                        f"zncc={result.zncc_score:.3f}"
                    ),
                )
                if passed:
                    self._status(
                        "折扣商店关闭按钮",
                        f"center=({result.center[0]},{result.center[1]})",
                    )
                    self.vision.click_client(
                        result.center,
                        frame.shape,
                        after_sleep=after_sleep,
                    )
                    return
            if attempt < SHOP_CLOSE_CLICK_RETRIES:
                self.task.sleep(SHOP_CLOSE_CLICK_INTERVAL)
        self._status("折扣商店关闭按钮", "模板未命中，回退到FHD标定点(172,50)")
        self.task.operate_click(*DISCOUNT_SHOP_BACK_POINT, after_sleep=after_sleep)

    def _click_chapter_home_button(self, after_sleep: float = 0.0) -> bool:
        """Click the chapter home button, template-first with a calibrated fallback."""

        return retry_unsent_step(self.task, self._click_chapter_home_button_once, after_sleep)

    def _click_chapter_home_button_once(self, after_sleep: float = 0.0) -> bool:

        for attempt in range(1, SHOP_CLOSE_CLICK_RETRIES + 1):
            frame = self.vision.capture()
            for spec in CHAPTER_HOME_TEMPLATES:
                result = self.vision.match(frame, spec)
                passed = self.vision.passes(result, spec)
                self._status(
                    spec.name,
                    (
                        f"{'pass' if passed else 'miss'}; "
                        f"match={result.score:.3f}; pixel={result.pixel_score:.3f}; "
                        f"zncc={result.zncc_score:.3f}"
                    ),
                )
                if passed:
                    self._status(
                        "箱庭主页按钮",
                        f"center=({result.center[0]},{result.center[1]})",
                    )
                    self.vision.click_client(
                        result.center,
                        frame.shape,
                        after_sleep=after_sleep,
                    )
                    return True
            if attempt < SHOP_CLOSE_CLICK_RETRIES:
                self.task.sleep(SHOP_CLOSE_CLICK_INTERVAL)
        state = self.classify(frame)
        if state == ScreenState.HOME:
            return True
        if getattr(self, "require_home_match", False):
            self._status("箱庭主页按钮", "未识别到主页按钮，保留当前画面")
            return False
        if state != ScreenState.SANDBOX:
            self._status("箱庭主页按钮", "当前帧未确认箱庭，等待重新定位")
            return False
        self._status("箱庭主页按钮", "当前帧已确认箱庭，使用标定主页按钮")
        self.task.operate_click(*CHAPTER_HOME_POINT, after_sleep=after_sleep)
        return True

    def return_home_after_trade(self) -> NavigationResult:
        frame = self.vision.capture()
        if self.classify_trade(frame) == ScreenState.MERCHANT_DIALOG:
            back = self.vision.match(frame, QUICK_SWITCH_BACK_TEMPLATE)
            if not self.vision.passes(back, QUICK_SWITCH_BACK_TEMPLATE):
                return NavigationResult(False, ScreenState.MERCHANT_DIALOG, "商人对话返回未定位")
            self.vision.click_client(back.center, frame.shape, after_sleep=.5)
            state = self.classify_trade()
            if state not in (ScreenState.SANDBOX, ScreenState.HOME):
                return NavigationResult(False, state, "商人对话退出后未确认箱庭或主页")
        return self.return_home()

    def return_home(self) -> NavigationResult:
        battle_recovered = False
        state = self.classify()
        if state == ScreenState.HOME:
            return NavigationResult(True, state)
        if state == ScreenState.CARD_MENU:
            if not self._wait_for_quick_switch_page():
                return NavigationResult(False, state, "返回前未确认快速切换卡带页面")
            frame = self.vision.capture()
            back = self.vision.match(frame, QUICK_SWITCH_BACK_TEMPLATE)
            if not self.vision.passes(back, QUICK_SWITCH_BACK_TEMPLATE):
                return NavigationResult(False, state, "快速切换卡带页返回按钮未识别")
            self._status("快速切换页返回按钮", f"center={back.center}; match={back.score:.3f}")
            self.vision.click_client(back.center, frame.shape, after_sleep=0.5)
            state = self.wait_state({ScreenState.HOME, ScreenState.SANDBOX}, RETURN_HOME_TIMEOUT)
            if state == ScreenState.HOME:
                return NavigationResult(True, state)
            if state != ScreenState.SANDBOX:
                return NavigationResult(False, state, "退出快速切换卡带页后未确认箱庭或主页")
        if state == ScreenState.SHOP:
            return self._return_home_from_discount_shop()
        if state in {ScreenState.AREA_MAP, ScreenState.SANDBOX_MAP}:
            expected_modes = (
                {
                    MapPageMode.DIRECT_TELEPORT,
                    MapPageMode.GENERATE_TELEPORT,
                }
                if state == ScreenState.AREA_MAP
                else {MapPageMode.SANDBOX_LARGE_MAP}
            )
            closed = self._close_confirmed_map_page(
                expected_modes,
                timeout=self._loading_timeout(),
            )
            if not closed.success:
                return NavigationResult(
                    False,
                    closed.state,
                    f"返回主页前关闭地图页面失败：{closed.message}",
                    map_page_mode=closed.map_page_mode,
                )
            state = ScreenState.SANDBOX
        if state == ScreenState.LOADING:
            state = self.wait_state(
                {ScreenState.HOME, ScreenState.SANDBOX},
                self._loading_timeout(),
            )
            if state == ScreenState.HOME:
                return NavigationResult(True, state)
        if state == ScreenState.UNKNOWN and self._recover_return_home_battle():
            battle_recovered = True
            state = self.classify()
            if state == ScreenState.HOME:
                return NavigationResult(True, state)
        if state != ScreenState.SANDBOX:
            if state == ScreenState.UNKNOWN:
                detector = getattr(self, "_detect_game_session_interruption", None)
                if callable(detector):
                    interrupted = detector(self.vision.capture())
                    if interrupted is not None:
                        _kind, reason = interrupted
                        report_user_action(self.task, reason)
                        return NavigationResult(False, state, reason, retryable=False)
            return NavigationResult(
                False,
                state,
                "当前页面没有已确认的安全返回路径；如在设置页，请退出设置并回到主页或剧情箱庭后重试",
            )

        if self._click_chapter_home_button() is False:
            return NavigationResult(False, state, "未确认箱庭主页按钮，未执行返回点击")
        if self._wait_for_cartridge_home(
            timeout=RETURN_HOME_TIMEOUT,
        ):
            return NavigationResult(True, ScreenState.HOME, "已从箱庭返回主页")
        if not battle_recovered and self._recover_return_home_battle():
            state = self.classify()
            if state == ScreenState.HOME:
                return NavigationResult(True, state)
            if state == ScreenState.SANDBOX and self._click_chapter_home_button() is not False:
                if self._wait_for_cartridge_home(timeout=RETURN_HOME_TIMEOUT):
                    return NavigationResult(True, ScreenState.HOME, "遭遇战恢复后已从箱庭返回主页")
        return NavigationResult(
            False,
            self.classify(),
            "点击箱庭主页按钮后未在10秒内确认主页",
        )

    def _recover_return_home_battle(self) -> bool:
        # A house click can race the encounter loading screen before TURN appears.
        for sample in range(5):
            frame = self.vision.capture()
            if self._field_battle_visible(frame):
                self.wait_for_collection_field(frame)
                return True
            if self._leave_walk_battle_result(frame):
                self.wait_for_collection_field()
                return True
            if sample < 4:
                self.task.sleep(0.5)
        return False

    def leave_discount_shop(self) -> NavigationResult:
        if not self._close_sale_dialog_before_return():
            return NavigationResult(False, ScreenState.SHOP, "返回前未确认出售弹窗已关闭")
        self._click_shop_close_control()
        if not self._wait_for_ocr_keywords(
            DISCOUNT_SHOP_CLOSE_KEYWORDS,
            DISCOUNT_SHOP_CLOSE_TIMEOUT,
            "折扣商店关闭确认",
            interval=0.25,
            relative_roi=DISCOUNT_SHOP_CLOSE_DIALOG_REGION,
        ):
            return NavigationResult(
                False,
                self.classify(),
                "点击返回后未识别到折扣商店关闭确认",
            )

        self.task.operate_click(*DISCOUNT_SHOP_CLOSE_POINT, after_sleep=0.8)
        self._click_shop_close_control(after_sleep=0.8)
        if self.wait_for_q_sp6_sandbox(self._loading_timeout()):
            return NavigationResult(True, ScreenState.SANDBOX, "已关闭折扣商店并确认第六章箱庭")
        return NavigationResult(False, self.classify_trade(), "关闭折扣商店后未确认第六章箱庭")

    def _return_home_from_discount_shop(self) -> NavigationResult:
        closed = self.leave_discount_shop()
        if not closed.success:
            return closed
        if self._click_chapter_home_button() is False:
            return NavigationResult(False, self.classify(), "退出商店后未确认箱庭主页按钮")
        if self._wait_for_cartridge_home(
            timeout=RETURN_HOME_TIMEOUT,
        ):
            return NavigationResult(True, ScreenState.HOME, "已关闭折扣商店并返回主页")
        return NavigationResult(False, self.classify(), "关闭折扣商店后未在10秒内返回主页")

    def _close_sale_dialog_before_return(self) -> bool:
        def read_dialog() -> str:
            return normalize_text(self.vision.ocr_text(
                self.vision.capture(), "返回前出售弹窗", relative_roi=SALE_DIALOG_REGION,
            ))

        text = read_dialog()
        if "拥有" not in text and "可购买" not in text:
            return True
        if not (
            SALE_OWNED_PATTERN.search(text)
            and SALE_AVAILABLE_PATTERN.search(text)
            and "出售" in text
        ):
            return False
        self.task.operate_click(*SALE_CLOSE_POINT, after_sleep=0.5)
        end_at = monotonic() + SALE_DIALOG_TIMEOUT
        stable_hits = 0
        while True:
            text = read_dialog()
            closed = bool(text) and "拥有" not in text and "可购买" not in text
            stable_hits = stable_hits + 1 if closed else 0
            if stable_hits >= 2:
                return True
            if monotonic() >= end_at:
                return False
            self.task.sleep(SALE_OCR_INTERVAL)
