from __future__ import annotations

import re
from dataclasses import dataclass, replace
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np

from src.tasks.map_trade.calendar import (
    BUNDLED_CALENDAR_HISTORY,
    SALE_PRICE_REFRESH_HOUR,
    parse_calendar_payload,
    sale_price_calendar_date,
)
from src.tasks.map_trade.data import (
    ITEM_ALIASES,
    SHOP_CARTRIDGE_ROW_INDEX,
    shop_purchase_reference,
)
from src.tasks.map_trade.models import (
    CalendarEntry,
    ScreenState,
)
from src.tasks.map_trade.trader_constants import (
    CALENDAR_DIR,
    SALE_120_PERCENT_MARKER_MAX_RESULTS,
    SALE_120_PERCENT_MARKER_PEAK_RADIUS,
    SALE_120_PERCENT_MARKER_TEMPLATE,
    SALE_AVAILABLE_PATTERN,
    SALE_CLOSE_POINT,
    SALE_COMPLETION_INTERVAL,
    SALE_COMPLETION_STABLE_HITS,
    SALE_COMPLETION_TIMEOUT,
    SALE_CONFIRM_POINT,
    SALE_DIALOG_OPEN_MAX_CLICKS,
    SALE_DIALOG_REGION,
    SALE_DIALOG_TIMEOUT,
    SALE_DIALOG_TITLE_REGION,
    SALE_DIALOG_TITLE_STABLE_HITS,
    SALE_EMPTY_NAME_STABLE_HITS,
    SALE_FULL_PAGE_OCR_TARGET_HEIGHT,
    SALE_FULL_PAGE_OCR_TARGET_HEIGHTS,
    SALE_GRID_READY_KEYWORDS,
    SALE_ITEMS_GRID_REGION,
    SALE_MARKER_MIN_MARGIN,
    SALE_MARKER_SEARCH_WIDTH,
    SALE_MARKER_VERTICAL_PADDING,
    SALE_MAX_POINT,
    SALE_MAX_REGION,
    SALE_MIN_POINT,
    SALE_NAME_FRAGMENT_MIN_CHARS,
    SALE_OCR_INTERVAL,
    SALE_OWNED_PATTERN,
    SALE_SLIDER_REGION,
    SALE_TOAST_ID_PATTERN,
    SELL_MODE_POINT,
    SHOP_MODE_INTERVAL,
    SHOP_MODE_SWITCH_MAX_CLICKS,
    SHOP_MODE_TIMEOUT,
    SHOP_MODE_TITLE_REGION,
    SaleItemCandidate,
    split_items,
)
from src.tasks.map_trade.trader_pricing import parse_sale_reserves, sale_item_identity
from src.tasks.map_trade.vision import normalize_text
from src.utils.calibration import FHD_1080
from src.utils.image_utils import relative_roi_frame, to_gray
from src.utils.network_spinner import network_spinner_visible
from src.utils.ocr_utils import ocr_box_geometry, ocr_box_pixel_center
from src.utils.task_vision import reference_view

# 等待单个日历条目全部可售卡片 OCR 确认的总时长与轮询间隔。
SALE_ITEM_CANDIDATES_WAIT_TIMEOUT = 8.0
SALE_ITEM_CANDIDATES_POLL_INTERVAL = 0.5
SALE_BLOCKING_DIALOG_KEYWORDS = ("拥有", "可购买", "取消", "确认", "确定")


def _frame_has_spinner(frame) -> bool:
    return isinstance(frame, np.ndarray) and network_spinner_visible(frame)


@dataclass(frozen=True)
class SaleResult:
    success: bool
    skipped: bool = False

    def __bool__(self) -> bool:
        return self.success


class SellFlowMixin:
    @staticmethod
    def _sale_item_label(entry: CalendarEntry) -> str:
        try:
            shop = shop_purchase_reference(entry.shop).label
        except KeyError:
            shop = entry.shop
        return f"{shop}·{entry.item}"

    def _reset_sale_results(self) -> None:
        self._sale_sold.clear()
        self._sale_recovered.clear()
        self._sale_not_sold.clear()
        self._sale_summary_reason = ""

    def _publish_sale_results(self) -> None:
        sold = []
        for entry, quantity in self._sale_sold.items():
            detail = f"{self._sale_item_label(entry)}：已出售 {quantity} 个"
            recovered = self._sale_recovered.get(entry, 0)
            if recovered:
                detail += f"（其中 {recovered} 个为前次提交复核）"
            sold.append(detail)
        self._status("已出售商品", "\n".join(sold) or "无（本次未确认任何出售数量）")
        not_sold = [
            f"{self._sale_item_label(entry)}：{reason}"
            for entry, reason in self._sale_not_sold.items()
        ]
        self._status("未出售商品", "\n".join(not_sold) or self._sale_summary_reason or "无")

    def _record_not_sold(self, entry: CalendarEntry, reason: str) -> None:
        self._sale_not_sold[entry] = reason
        self.task.log_info(f"{self._sale_item_label(entry)}：{reason}")
        self._publish_sale_results()

    def _record_sale(self, entry: CalendarEntry, quantity: int, *, recovered: bool = False) -> None:
        self._sale_sold[entry] = self._sale_sold.get(entry, 0) + quantity
        self._sale_not_sold.pop(entry, None)
        if recovered:
            self._sale_recovered[entry] = self._sale_recovered.get(entry, 0) + quantity
        self.task.log_info(
            f"{self._sale_item_label(entry)}："
            f"{'前次提交已核实出售' if recovered else '已确认出售'} {quantity} 个。"
        )
        self._publish_sale_results()

    def run_sell(self) -> SaleResult:
        """Execute the daily sale flow according to the active price calendar.

        @returns SaleResult indicating overall success and whether nothing was sold.
        """
        self._reset_sale_results()
        try:
            success = self._run_sell()
            return SaleResult(success, skipped=success and not self._sale_sold)
        finally:
            self._publish_sale_results()

    def _run_sell(self) -> bool:
        entries = self._resolve_sale_entries()
        if entries is None:
            self._buy_completed_in_current_shop = False
            return False
        if not entries:
            self._buy_completed_in_current_shop = False
            if not self._sale_not_sold:
                self._sale_summary_reason = "未出售：当前价表没有可出售商品"
            self.task.log_info("卖：当前价表没有可出售商品，跳过进入出售页面。")
            return True

        if self._buy_completed_in_current_shop:
            self.task.log_info("卖：买卖同时执行，继续使用当前商店并等待购买结果。")
            if not self._switch_from_completed_buy_to_sell():
                for entry in entries:
                    self._record_not_sold(entry, "未出售：购买页切换出售页未确认")
                return False
        else:
            entered = self.navigator.enter_q_sp6_buy_flow()
            if not entered.success:
                for entry in entries:
                    self._record_not_sold(entry, f"未出售：进入商店失败（{entered.message}）")
                self.task.log_warning(f"卖：{entered.message}")
                return False
            if entered.state != ScreenState.SHOP:
                for entry in entries:
                    self._record_not_sold(entry, "未出售：未确认商店页面")
                self.task.log_warning(
                    f"卖：进入商店后状态为{entered.state.value}，未确认商店页，停止出售。"
                )
                return False
            if not self._ensure_sell_page():
                for entry in entries:
                    self._record_not_sold(entry, "未出售：未确认出售页面")
                return False
        self._buy_completed_in_current_shop = False
        self._sale_entries_override = entries
        try:
            return self.sell_max_price_items()
        finally:
            self._sale_entries_override = None

    def _ensure_sell_page(
        self,
        timeout: float = SHOP_MODE_TIMEOUT,
    ) -> bool:
        end_at = monotonic() + max(0.0, timeout)
        switch_clicks = 0
        last_text = ""
        while True:
            frame = self.vision.capture()
            text = self.vision.ocr_text(
                frame,
                "商店买卖页标题",
                relative_roi=SHOP_MODE_TITLE_REGION,
            )
            last_text = text or last_text
            normalized = normalize_text(self.vision.simplify(text))
            if "出售" in normalized:
                self._status("商店页面", "出售")
                return True
            if (
                "购买" in normalized
                and switch_clicks < SHOP_MODE_SWITCH_MAX_CLICKS
            ):
                switch_clicks += 1
                self._status(
                    "商店页面",
                    f"购买→出售 {switch_clicks}/{SHOP_MODE_SWITCH_MAX_CLICKS}",
                )
                self.task.operate_click(*SELL_MODE_POINT, after_sleep=0.5)
                continue
            if monotonic() >= end_at:
                break
            self.task.sleep(SHOP_MODE_INTERVAL)
        self.task.log_warning(
            f"卖：未能通过标题区域确认已切换到出售页面，OCR={last_text or '-'}。"
        )
        return False

    def sell_max_price_items(self) -> bool:
        """Sell all eligible 120% peak-price items resolved from the active calendar.

        @returns True when all eligible entries succeeded or none were sellable.
        """
        entries = self._sale_entries_override
        if entries is None:
            self._reset_sale_results()
            entries = self._resolve_sale_entries()
        if entries is None:
            self._publish_sale_results()
            return False
        if not entries:
            if not self._sale_not_sold:
                self._sale_summary_reason = "未出售：当前价表没有可出售商品"
            self._publish_sale_results()
            self.task.log_info("卖：当前价表没有可出售商品，跳过出售。")
            return True
        return self._sell_resolved_entries(entries)

    def _resolve_sale_entries(self) -> list[CalendarEntry] | None:
        try:
            market_now = self._current_market_time()
            calendar_date = sale_price_calendar_date(market_now)
            calendar = self.calendar_client.load(
                use_bundled=bool(
                    self.task.config.get("使用程序默认价表", True)
                ),
                use_online=bool(self.task.config.get("使用在线价表", True)),
                manual_text=str(self.task.config.get("自定义最高价表", "")),
                market_date=calendar_date,
            )
            self._sale_calendar_date = calendar_date
            self._status("价表来源", calendar.source)
            self._status("出售价表日期", calendar_date.isoformat())
            self.task.log_info(
                f"卖：当前北京时间{market_now.strftime('%Y-%m-%d %H:%M:%S')}，"
                f"按{calendar_date.isoformat()}最高价表执行（每日"
                f"{SALE_PRICE_REFRESH_HOUR:02d}:00刷新）。"
            )
            entries = list(calendar.entries_for(calendar_date.day))
            self._sale_title_entries = tuple(entries)
            self._sale_title_catalog_cache = None
            return self._filter_sale_entries(entries)
        except Exception as exc:
            self._sale_summary_reason = f"未出售：价表加载失败（{exc}）"
            self.task.log_warning(f"价表加载失败，为避免误卖已停止出售：{exc}")
            return None

    def _filter_sale_entries(self, entries: list[CalendarEntry]) -> list[CalendarEntry]:
        if not entries:
            return []
        catalog = self._sale_title_catalog(entries[0])
        config = self.task.config
        reserves = parse_sale_reserves(str(config.get("商品保留量", "")), catalog)
        whitelist = self._sale_whitelist(catalog) if config.get("使用出售白名单", False) else None
        use_blacklist = bool(config.get("使用出售黑名单", False))
        blacklist_names = split_items(config.get("出售黑名单", "")) if use_blacklist else ()
        blacklist = {sale_item_identity(name, catalog) for name in blacklist_names}
        self._status("出售白名单", "关闭" if whitelist is None else "开启")
        self._status("出售黑名单", "开启" if use_blacklist else "关闭")
        sellable = []
        for entry in entries:
            if not entry.sell:
                self._record_not_sold(entry, "未出售：价表标记为不出售")
                self.task.log_info(f"卖：{entry.item}标记为不出售，跳过。")
                continue
            identity = sale_item_identity(entry.item, catalog)
            reserve = reserves.get(identity, entry.reserve)
            if reserve == -1:
                self._record_not_sold(entry, "未出售：商品保留量设置为全部保留")
                continue
            if identity in blacklist:
                self._record_not_sold(entry, "未出售：命中出售黑名单")
                self.task.log_info(f"卖：{entry.item}命中出售黑名单，跳过。")
                continue
            if whitelist is not None and identity not in whitelist:
                self._record_not_sold(entry, "未出售：不在出售白名单")
                continue
            sellable.append(replace(entry, reserve=reserve))
        return sellable

    @staticmethod
    def _sell_entry_cartridge_order(entry: CalendarEntry) -> int:
        try:
            return SHOP_CARTRIDGE_ROW_INDEX[
                shop_purchase_reference(entry.shop).shop_id
            ]
        except KeyError:
            return len(SHOP_CARTRIDGE_ROW_INDEX)

    def _inspect_sale_grid_state(self, shop: str, attempts: int = 3) -> str:
        """Classify the current cartridge's sale grid as ready, blank, or unreadable."""
        blank_hits = 0
        for attempt in range(attempts):
            if attempt:
                self.task.sleep(0.4)
            frame = self.vision.capture()
            text = self.vision.ocr_text(
                frame, f"卡带{shop}商品区", relative_roi=SALE_ITEMS_GRID_REGION,
            )
            normalized = normalize_text(text)
            if normalized:
                if any(keyword in normalized for keyword in SALE_GRID_READY_KEYWORDS):
                    self.task.log_info(f"卖：卡带{shop}已识别商品列表。")
                else:
                    self.task.log_info(f"卖：卡带{shop}商品区已识别文字，继续检查商品。")
                return "ready"
            if _frame_has_spinner(frame):
                blank_hits = 0
                continue
            if self._is_clean_sell_page_frame(
                frame,
                f"卡带{shop}出售页标题",
                f"卡带{shop}出售弹窗",
            ):
                blank_hits += 1
            else:
                blank_hits = 0
        return "blank" if blank_hits >= attempts else "unreadable"

    def _ensure_cartridge_goods_loaded(self, shop: str) -> bool:
        self._sale_goods_ready = False
        state = self._inspect_sale_grid_state(shop)
        self._last_sale_grid_state = state
        if state == "ready":
            self._sale_goods_ready = True
            return True
        if state != "blank":
            self.task.log_warning(f"卖：卡带{shop}出售页状态无法确认，停止误判商品已售完。")
            return False
        self.task.log_warning(f"卖：卡带{shop}出售清单连续空白，尝试切换相邻卡带刷新一次。")
        if not self.refresh_shop_cartridge(shop):
            self.task.log_warning(f"卖：卡带{shop}切换相邻卡带刷新失败。")
            return False
        refreshed = self._inspect_sale_grid_state(shop)
        self._last_sale_grid_state = refreshed
        if refreshed == "ready":
            self._sale_goods_ready = True
            return True
        self.task.log_warning(f"卖：卡带{shop}刷新后出售清单仍未加载（状态={refreshed}）。")
        return False

    def _sell_resolved_entries(self, entries: list[CalendarEntry]) -> bool:

        failed = []
        failed_shops: dict[str, str] = {}
        selected_shop = ""
        # 出售会话内卡带列表只向下滚：按卡带全局顺序排序，不依赖价表书写顺序。
        entries = sorted(entries, key=self._sell_entry_cartridge_order)
        for entry in entries:
            self._sale_not_sold[entry] = "未出售：尚未执行"
        self._sell_cartridge_page = None
        for index, entry in enumerate(entries):
            if not self._sale_date_current():
                failed.append(entry)
                for remaining in entries[index:]:
                    self._record_not_sold(remaining, "未出售：价表已刷新，请重新执行出售")
                self.task.log_warning("卖：最高价日期已变化，停止使用本轮旧价表。")
                break
            if entry.shop in failed_shops:
                failed.append(entry)
                self._record_not_sold(entry, failed_shops[entry.shop])
                continue
            if entry.shop != selected_shop:
                self._sale_goods_ready = False
                self._last_sale_grid_state = ""
                if not self.select_shop_tab(entry.shop):
                    failed.append(entry)
                    self._record_not_sold(entry, "未出售：商店卡带选择失败")
                    selected_shop = ""
                    continue
                if not self._ensure_cartridge_goods_loaded(entry.shop):
                    reason = (
                        "未出售：出售清单未加载"
                        if self._last_sale_grid_state == "blank"
                        else "未出售：商店卡带刷新失败"
                    )
                    failed.append(entry)
                    self._record_not_sold(entry, reason)
                    selected_shop = ""
                    failed_shops[entry.shop] = reason
                    if self._sale_list_ready_to_continue(allow_blank_grid=True):
                        self.task.log_warning(
                            f"卖：卡带{entry.shop}出售清单未加载，当前出售页正常且无未决出售，继续其余卡带。"
                        )
                        continue
                    for remaining in entries[index + 1:]:
                        self._record_not_sold(remaining, "未出售：前序卡带刷新失败，未执行")
                    break
                self._sale_goods_ready = True
                selected_shop = entry.shop
            if not self._sell_selected_entry(entry):
                if self._last_sale_unavailable:
                    self._record_not_sold(entry, f"未出售：{self._last_sale_reason}")
                    continue
                failed.append(entry)
                self._record_not_sold(
                    entry, self._last_sale_reason or "剩余商品未出售：出售执行失败",
                )
                if self._sale_list_ready_to_continue():
                    self.task.log_warning(f"卖：{entry.item}未完成，已确认出售列表，继续后续商品。")
                    continue
                for remaining in entries[index + 1:]:
                    self._record_not_sold(remaining, "未出售：前序商品出售失败，未执行")
                self.task.log_warning(
                    f"卖：{entry.item}执行过程中断，停止继续处理后续价表商品。"
                )
                break
        self._publish_sale_results()
        if failed:
            self.task.log_warning("最高价出售失败：" + "、".join(entry.item for entry in failed))
        return not failed

    def _is_clean_sell_page_frame(
        self,
        frame: np.ndarray,
        title_label: str,
        dialog_label: str,
        *,
        blocking_keywords: tuple[str, ...] = SALE_BLOCKING_DIALOG_KEYWORDS,
    ) -> bool:
        title = self._normal(self.vision.ocr_text(
            frame, title_label, relative_roi=SHOP_MODE_TITLE_REGION,
        ))
        dialog = self._normal(self.vision.ocr_text(
            frame, dialog_label, relative_roi=SALE_DIALOG_REGION,
        ))
        return "出售" in title and not any(word in dialog for word in blocking_keywords)

    def _sale_list_ready_to_continue(self, *, allow_blank_grid: bool = False) -> bool:
        from src.tasks import run_history

        store = run_history.default_store()
        if store.pending_stages(run_history.stage_owner(self.task), "出售:"):
            return False
        frame = self.vision.capture()
        if _frame_has_spinner(frame):
            return False
        if not self._is_clean_sell_page_frame(frame, "出售继续页面", "出售继续弹窗"):
            return False
        if allow_blank_grid:
            return True
        grid = self._normal(self.vision.ocr_text(
            frame, "出售继续商品区", relative_roi=SALE_ITEMS_GRID_REGION,
        ))
        return any(keyword in grid for keyword in SALE_GRID_READY_KEYWORDS)

    def _sale_date_current(self) -> bool:
        active_date = getattr(self, "_sale_calendar_date", None)
        return (
            active_date is None
            or sale_price_calendar_date(self._current_market_time()) == active_date
        )

    def _sale_checkpoint(self, entry: CalendarEntry) -> str | None:
        from src.tasks import run_history

        prefix = f"出售:{entry.shop}:"
        catalog = self._sale_title_catalog(entry)
        store = run_history.default_store()
        pending = store.pending_stages(run_history.stage_owner(self.task), prefix)
        try:
            identity = sale_item_identity(entry.item, catalog)
            matches = []
            for key in pending:
                # Old releases keyed the record by the literal calendar spelling.
                old_name = key.removeprefix(prefix)
                if self._normal(old_name) not in catalog:
                    raise ValueError(f"同店未决商品已无法从价表识别：{old_name}")
                if sale_item_identity(old_name, catalog) == identity:
                    matches.append(key)
            if len(matches) > 1:
                raise ValueError(f"同店商品存在多笔未决出售：{entry.item}")
        except ValueError as exc:
            self._last_sale_unavailable = False
            self._last_sale_reason = f"未出售：{exc}，请核对交易记录"
            self.task.log_warning(self._last_sale_reason)
            return None
        return matches[0] if matches else prefix + identity

    def _sell_selected_entry(self, entry: CalendarEntry) -> bool:
        self._last_sale_unavailable = False
        self._last_sale_reason = ""
        self._last_sale_page_empty = False
        sold_count = 0
        previous_owned: int | None = None
        while True:
            located = self._wait_sale_item_candidates(entry)
            if located is None:
                from src.tasks import run_history
                checkpoint = self._sale_checkpoint(entry)
                if checkpoint is None:
                    return False
                pending = run_history.read_stage(self.task, checkpoint).get("state") == "pending"
                goods_ready = getattr(self, "_sale_goods_ready", True) is not False
                if self._last_sale_page_empty and pending:
                    if not goods_ready:
                        self._last_sale_unavailable = False
                        self._last_sale_reason = "未出售：出售清单未加载，保留未决出售记录"
                        self.task.log_warning(
                            f"卖：{entry.item}出售清单未就绪，禁止结清未决出售记录。"
                        )
                        return False
                    run_history.save_stage(self.task, checkpoint, "done",
                                           evidence={"result": "已确认商品无剩余库存"})
                    self._record_not_sold(entry, "前次提交后商品已无剩余库存，出售数量未确认")
                    return True
                if sold_count and self._last_sale_page_empty:
                    self._last_sale_unavailable = False
                    self._last_sale_reason = ""
                    self._status(
                        "出售完成确认",
                        f"{entry.item}:已出售{sold_count}组，商品名连续消失",
                    )
                    self.task.log_info(
                        f"卖：{entry.item}商品名连续{SALE_EMPTY_NAME_STABLE_HITS}次未识别到，"
                        f"当前商店页已无剩余可出售组，共出售{sold_count}组。"
                    )
                    return True
                if sold_count:
                    prior_reason = self._last_sale_reason or "未知原因"
                    self._last_sale_reason = (
                        "剩余商品未出售：出售后商品仍可见，120%最高价标志未确认"
                    )
                    self.task.log_warning(
                        f"卖：{entry.item}出售后仍可见商品名但120%标志未确认"
                        f"（{prior_reason}），"
                        "不能判定当前页已售完。"
                    )
                elif self._last_sale_unavailable and self._last_sale_page_empty:
                    self._last_sale_reason = (
                        f"出售列表连续 {SALE_EMPTY_NAME_STABLE_HITS} 次未见该商品，"
                        "可能已用完或未显示"
                    )
                elif not self._last_sale_unavailable:
                    self.task.log_warning(
                        f"卖：{entry.item}商品名与左侧120%局部定位失败："
                        f"{self._last_sale_reason or '未知原因'}"
                    )
                return False

            candidates, frame = located
            candidate = candidates[0]
            outcome = self._sell_one_candidate(
                entry,
                candidate,
                frame,
                previous_owned=previous_owned,
            )
            if outcome is None:
                return False
            owned, sold = outcome
            if not sold:
                return True
            sold_count += 1
            if self._last_sale_cleared:
                self._status("出售完成确认", f"{entry.item}:已出售{sold_count}组，库存已全部卖出")
                return True
            if entry.reserve <= 0 and bool(self.task.config.get("出售保险", False)):
                if owned > 1:
                    self._record_not_sold(entry, "剩余商品未出售：出售保险仅出售最小数量")
                self.task.log_info(
                    f"卖：{entry.item}已按出售保险完成最小数量出售，停止继续出售该商品。"
                )
                return True
            previous_owned = owned

    def _open_sale_dialog_for_candidate(
        self,
        entry: CalendarEntry,
        candidate: SaleItemCandidate,
        frame: np.ndarray,
    ) -> tuple[bool, SaleItemCandidate, np.ndarray]:
        self._sale_dialog_rejected = False
        self._last_sale_dialog_title_texts: tuple[str, ...] = ()
        for click_number in range(1, SALE_DIALOG_OPEN_MAX_CLICKS + 1):
            if getattr(candidate.percent_box, "reference_view", False) or click_number > 1:
                fresh = self.vision.capture()
                source = getattr(self.task, "capture_method_name", None)
                if (
                    fresh.shape != frame.shape
                    or source != getattr(candidate.percent_box, "capture_source", source)
                ):
                    self._last_sale_reason = "未出售：画面尺寸或捕获来源变化，需重新定位"
                    return False, candidate, frame
                nearby = [
                    item for item in self._locate_sale_items(entry, fresh)
                    if abs(item.center[0] - candidate.center[0]) <= fresh.shape[1] * 0.004
                    and abs(item.center[1] - candidate.center[1]) <= fresh.shape[0] * 0.004
                ]
                if len(nearby) != 1:
                    if click_number > 1:
                        # 已对确认候选发起点击，此时复核失败属界面状态异常，而非库存无此商品。
                        self._last_sale_unavailable = False
                    if click_number > 1 and self._last_sale_dialog_title_texts:
                        seen = " / ".join(self._last_sale_dialog_title_texts)
                        self._last_sale_reason = (
                            f"未出售：弹窗标题区 OCR 未确认（{seen}），补点前无法复核商品标志"
                        )
                    else:
                        self._last_sale_reason = "未出售：点击前商品或120%标志未稳定确认"
                    return False, candidate, frame
                candidate, frame = nearby[0], fresh
            self.vision.click_client(candidate.center, frame.shape, after_sleep=0.5)
            if self._wait_sale_dialog_item(entry):
                return True, candidate, frame
            if self._sale_dialog_rejected:
                self._last_sale_reason = "未出售：出售弹窗商品身份未确认"
                return False, candidate, frame
            if click_number < SALE_DIALOG_OPEN_MAX_CLICKS:
                self.task.log_info(
                    f"卖：{entry.item}第{click_number}次点击后等待"
                    f"{SALE_DIALOG_TIMEOUT:g}秒仍未确认出售弹窗，补点重试。"
                )
        self._last_sale_reason = "未出售：出售弹窗商品标题未确认"
        self.task.log_warning(f"卖：{entry.item}出售弹窗商品标题未确认。")
        return False, candidate, frame

    def _reconcile_sale_dialog_stock(
        self,
        entry: CalendarEntry,
        checkpoint: str,
        record: dict,
        owned: int,
        previous_owned: int | None,
    ) -> tuple[bool, tuple[int, bool] | None]:
        """Handle pending/reserve/previous_owned checks before choosing a quantity."""
        from src.tasks import run_history

        if record.get("state") == "pending":
            evidence = record.get("evidence", {})
            before = evidence.get("owned")
            selected = evidence.get("selected")
            if (
                isinstance(before, int)
                and isinstance(selected, int)
                and selected > 0
                and owned <= before - selected
            ):
                run_history.save_stage(
                    self.task, checkpoint, "done",
                    evidence={"result": "前次出售后库存已减少", "owned": owned},
                )
                self.task.operate_click(*SALE_CLOSE_POINT, after_sleep=0.5)
                self._record_sale(entry, selected, recovered=True)
                if entry.reserve and owned <= entry.reserve:
                    self._record_not_sold(
                        entry, f"剩余商品未出售：库存 {owned} 个，已达到保留量 {entry.reserve} 个",
                    )
                    return True, (owned, False)
                if self._ensure_sell_page():
                    return True, (before, True)
                self._last_sale_reason = "剩余商品未出售：前次提交已复核，但未确认返回出售页"
                return True, None
        if entry.reserve and owned <= entry.reserve:
            run_history.save_stage(
                self.task, checkpoint, "done",
                evidence={"result": "库存已达到保留量", "owned": owned},
            )
            self.task.log_info(
                f"卖：{entry.item}弹窗库存{owned}已无需继续出售"
                f"（目标保留约{entry.reserve}），关闭弹窗并跳过。"
            )
            self.task.operate_click(*SALE_CLOSE_POINT, after_sleep=0.5)
            self._record_not_sold(
                entry, f"剩余商品未出售：库存 {owned} 个，已达到保留量 {entry.reserve} 个",
            )
            return True, (owned, False)
        if record.get("state") == "pending":
            self._last_sale_reason = "前次提交结果未确认：库存变化未确认，未重复出售"
            self.task.log_warning(
                f"卖：{entry.item} 前次提交结果未知，库存变化未确认，不再次出售。"
            )
            return True, None
        if previous_owned is not None and owned >= previous_owned:
            self._last_sale_reason = "剩余商品未出售：上次出售后库存未下降，停止重复出售"
            self.task.log_warning(
                f"卖：{entry.item}出售后拥有数量未下降（当前{owned}，上次{previous_owned}），停止以避免重复出售。"
            )
            return True, None
        return False, None

    def _select_and_confirm_sale_quote(
        self, entry: CalendarEntry, owned: int, available: int,
    ) -> tuple[int, int] | None:
        self._status("出售弹窗库存", f"{entry.item}:{owned}")
        self._status("出售当前组上限", f"{entry.item}:{available}")
        self.task.log_info(
            f"卖：{entry.item}出售弹窗记录库存{owned}个，当前组可购买{available}个。"
        )
        if not self._choose_sale_quantity(entry, owned, available):
            self._last_sale_reason = "未出售：安全出售数量无法选择"
            return None
        expected_selected = None
        maximum_selected = (
            min(available, owned - entry.reserve) if entry.reserve > 0 else available
        )
        if entry.reserve <= 0:
            expected_selected = (
                1 if bool(self.task.config.get("出售保险", False)) else available
            )
        quote = self._wait_selected_sale_quantity(
            expected_selected, maximum=maximum_selected,
        )
        if quote is None:
            self._last_sale_reason = "未出售：安全出售数量未确认"
            self.task.log_warning(
                f"卖：{entry.item}出售数量未确认（期望{expected_selected or '正数'}，"
                f"安全出售上限{maximum_selected}，当前组上限{available}），停止确认。"
            )
            return None
        return quote

    def _sell_one_candidate(
        self,
        entry: CalendarEntry,
        candidate: SaleItemCandidate,
        frame: np.ndarray,
        *,
        previous_owned: int | None,
    ) -> tuple[int, bool] | None:
        """Sell one currently visible card and verify that the page advanced."""

        from src.tasks import run_history

        checkpoint = self._sale_checkpoint(entry)
        if checkpoint is None:
            return None
        record = run_history.read_stage(self.task, checkpoint)
        self._last_sale_cleared = False
        before_signature = self._sale_name_signature(entry, frame)
        before_toast_id = self._sale_toast_id(frame)
        known_toast_id = self._last_sale_toast_id
        if known_toast_id is not None:
            before_toast_id = max(before_toast_id or 0, known_toast_id)
        dialog_opened, candidate, frame = self._open_sale_dialog_for_candidate(
            entry, candidate, frame,
        )
        if not dialog_opened:
            return None
        owned = self._wait_owned_quantity()
        if owned is None:
            self._last_sale_reason = "未出售：出售弹窗拥有数量未识别"
            self.task.log_warning(f"卖：{entry.item}出售弹窗未识别到拥有数量。")
            return None
        available = self._wait_available_quantity()
        if available is None:
            self._last_sale_reason = "未出售：出售弹窗可出售数量未识别"
            self.task.log_warning(f"卖：{entry.item}出售弹窗未识别到可购买数量。")
            return None
        handled, stock_result = self._reconcile_sale_dialog_stock(
            entry, checkpoint, record, owned, previous_owned,
        )
        if handled:
            return stock_result
        quote = self._select_and_confirm_sale_quote(entry, owned, available)
        if quote is None:
            return None
        selected, payout = quote
        if not self._sale_date_current():
            self._last_sale_reason = "未出售：确认前价表已刷新，请重新执行出售"
            self.task.log_warning(self._last_sale_reason)
            return None
        run_history.save_stage(
            self.task, checkpoint, "pending",
            evidence={"owned": owned, "selected": selected},
        )
        self.task.operate_click(*SALE_CONFIRM_POINT, after_sleep=0.5)
        self.task.log_info(
            f"卖：{entry.item}已点击出售，本组最大可出售{available}个，等待交易完成。"
        )
        if not self._wait_sale_completion(
            entry,
            frame,
            before_signature,
            before_toast_id=before_toast_id,
            owned=owned,
            selected=selected,
            payout=payout,
        ):
            self._last_sale_reason = f"本组 {selected} 个出售结果未确认，未计入已出售数量"
            return None
        run_history.save_stage(
            self.task, checkpoint, "done",
            evidence={"result": "交易完成已确认", "selected": selected},
        )
        self._record_sale(entry, selected)
        self._last_sale_cleared = (
            entry.reserve <= 0
            and not bool(self.task.config.get("出售保险", False))
            and selected == available == owned
        )
        return owned, True

    def _wait_sale_item_candidates(
        self,
        entry: CalendarEntry,
        timeout: float = SALE_ITEM_CANDIDATES_WAIT_TIMEOUT,
        interval: float = SALE_ITEM_CANDIDATES_POLL_INTERVAL,
        *,
        require_sell_page: bool = False,
    ) -> tuple[list[SaleItemCandidate], np.ndarray] | None:
        """Wait for all OCR-confirmed sale cards for one calendar entry."""

        end_at = monotonic() + max(0.0, timeout)
        last_reason = ""
        empty_name_hits = 0
        while True:
            frame = self.vision.capture()
            if require_sell_page:
                if not self._is_clean_sell_page_frame(
                    frame,
                    "出售库存复核页面",
                    "出售库存复核弹窗",
                    blocking_keywords=("拥有", "可购买"),
                ):
                    if monotonic() >= end_at:
                        return None
                    self.task.sleep(interval)
                    continue
            previous_deadline = getattr(self, "_sale_read_deadline", None)
            self._sale_read_deadline = end_at
            try:
                candidates = self._locate_sale_items(entry, frame)
            finally:
                self._sale_read_deadline = previous_deadline
            if candidates:
                self._last_sale_page_empty = False
                return candidates, frame
            last_reason = self._last_sale_reason or ""
            if self._last_sale_name_seen:
                empty_name_hits = 0
            elif self._last_sale_ocr_output and self._last_sale_grid_ocr_output:
                empty_name_hits += 1
            else:
                empty_name_hits = 0
            if empty_name_hits >= SALE_EMPTY_NAME_STABLE_HITS:
                self._last_sale_page_empty = True
                self._last_sale_reason = last_reason
                return None
            if monotonic() >= end_at:
                break
            self.task.sleep(interval)
        self._last_sale_page_empty = empty_name_hits >= SALE_EMPTY_NAME_STABLE_HITS
        self._last_sale_reason = last_reason
        return None

    @staticmethod
    def _sale_name_matches(
        normalized: str,
        normalized_names: tuple[str, ...],
        catalog: dict[str, set[str]],
    ) -> bool | None:
        """Resolve against all goods; None means a possible target is uncertain."""
        if not normalized:
            return False
        if any(keyword in normalized for keyword in ("这里好像", "收购", "如果有多余", "卖掉")):
            return False
        expected = set().union(*(catalog.get(name, set()) for name in normalized_names))
        if len(expected) != 1:
            return None
        identities = catalog.get(normalized, set())
        if not identities and len(normalized) >= SALE_NAME_FRAGMENT_MIN_CHARS:
            identities = set().union(*(
                owners for name, owners in catalog.items() if normalized in name
            ))
        if identities:
            if identities == expected:
                return True
            return None if identities & expected else False
        if any(len(name) > 1 and name in normalized for name in normalized_names):
            return None
        return False

    def _sale_box_name_matches(
        self, box: object, frame: np.ndarray, normalized_names: tuple[str, ...],
        catalog: dict[str, set[str]],
    ) -> bool | None:
        normalized = self._normal(str(getattr(box, "name", "")))
        matched = self._sale_name_matches(normalized, normalized_names, catalog)
        if matched is not None:
            return matched
        geometry = self._ocr_box_geometry(box)
        if geometry is None:
            return None
        x, y, width, height = geometry
        padding = max(1, round(height * 0.2))
        left, top = max(0, round(x) - padding), max(0, round(y) - padding)
        right = min(frame.shape[1], round(x + width) + padding)
        bottom = min(frame.shape[0], round(y + height) + padding)
        crop = frame[top:bottom, left:right]
        if crop.size == 0:
            return None
        for target in (crop, cv2.cvtColor(to_gray(crop), cv2.COLOR_GRAY2BGR)):
            boxes = self.vision.ocr_boxes(
                target, "出售商品名复读", target_height=0, ocr_scale=2.0,
            )
            text = self._normal(" ".join(str(box.name) for box in boxes))
            matched = self._sale_name_matches(text, normalized_names, catalog)
            if matched is True or (matched is False and text in catalog):
                return matched
        return None

    @classmethod
    def _is_in_sale_grid(cls, box: object, frame_shape: tuple[int, ...]) -> bool:
        geometry = cls._ocr_box_geometry(box)
        if geometry is None:
            return False
        x, y, width, height = geometry
        frame_height, frame_width = frame_shape[:2]
        center_x = (x + width / 2) / frame_width
        center_y = (y + height / 2) / frame_height
        left, top, right, bottom = SALE_ITEMS_GRID_REGION
        return left <= center_x <= right and top <= center_y <= bottom

    @classmethod
    def _sale_marker_search_roi(
        cls,
        name_box: object,
        frame_shape: tuple[int, ...],
    ) -> tuple[int, int, int, int] | None:
        geometry = cls._ocr_box_geometry(name_box)
        if geometry is None:
            return None
        x, y, width, height = geometry
        frame_height, frame_width = frame_shape[:2]
        scale_x = frame_width / FHD_1080.width
        scale_y = frame_height / FHD_1080.height
        search_width = round(SALE_MARKER_SEARCH_WIDTH * scale_x)
        padding = round(SALE_MARKER_VERTICAL_PADDING * scale_y)
        left = max(0, round(x) - search_width)
        top = max(0, round(y) - padding)
        right = min(frame_width, round(x))
        bottom = min(frame_height, round(y + height) + padding)
        if right <= left or bottom <= top:
            return None
        return left, top, right - left, bottom - top

    @staticmethod
    def _sale_roi_overlap_ratio(
        first: tuple[int, int, int, int],
        second: tuple[int, int, int, int],
    ) -> float:
        first_left, first_top, first_width, first_height = first
        second_left, second_top, second_width, second_height = second
        intersection_width = max(
            0,
            min(first_left + first_width, second_left + second_width)
            - max(first_left, second_left),
        )
        intersection_height = max(
            0,
            min(first_top + first_height, second_top + second_height)
            - max(first_top, second_top),
        )
        smaller_area = min(
            first_width * first_height,
            second_width * second_height,
        )
        if smaller_area <= 0:
            return 0.0
        return (intersection_width * intersection_height) / smaller_area

    def _sale_template_percent_boxes(
        self,
        frame: np.ndarray,
        search_roi: tuple[int, int, int, int],
        gray_frame: np.ndarray,
    ) -> list[object]:
        """Return ↑120% markers only from one item-name-driven ROI."""

        matches = self.vision.match_all(
            frame,
            SALE_120_PERCENT_MARKER_TEMPLATE,
            minimum_score=self.vision.threshold_for(SALE_120_PERCENT_MARKER_TEMPLATE),
            peak_radius=SALE_120_PERCENT_MARKER_PEAK_RADIUS,
            max_results=SALE_120_PERCENT_MARKER_MAX_RESULTS,
            search_roi=search_roi,
            gray_frame=gray_frame,
        )
        recovered = False
        if not matches and frame.shape[0] > FHD_1080.height:
            cached = getattr(self, "_sale_reference_view", None)
            if cached is None or cached[0] is not frame:
                cached = (frame, reference_view(frame, FHD_1080.height))
                self._sale_reference_view = cached
            view = cached[1]
            retry = self.vision.match_all(
                view.frame, SALE_120_PERCENT_MARKER_TEMPLATE,
                minimum_score=self.vision.threshold_for(SALE_120_PERCENT_MARKER_TEMPLATE),
                peak_radius=SALE_120_PERCENT_MARKER_PEAK_RADIUS,
                max_results=SALE_120_PERCENT_MARKER_MAX_RESULTS,
                search_roi=view.rect_from_source(search_roi),
            )
            # Ambiguous markers must not become unique by discarding a conflicting read.
            if len(retry) == 1:
                mapped = view.match_to_source(retry[0])
                left, top, width, height = search_roi
                x, y = mapped.position
                if (left <= x and top <= y
                        and x + mapped.size[0] <= left + width
                        and y + mapped.size[1] <= top + height
                        and self._sale_marker_reads_120(frame, mapped)):
                    matches = (mapped,)
                    recovered = True
                    self._status("出售标志复核", "同帧1080参考视图及局部120%数字确认")
        boxes = [
            SimpleNamespace(
                name="↑120%",
                confidence=result.score,
                x=result.position[0],
                y=result.position[1],
                width=result.size[0],
                height=result.size[1],
                reference_view=recovered,
                capture_source=getattr(self.task, "capture_method_name", None),
            )
            for result in matches
        ]
        boxes.sort(key=lambda box: float(box.confidence), reverse=True)
        return boxes

    def _sale_marker_reads_120(self, frame, marker) -> bool:
        x, y = marker.position
        width, height = marker.size
        fh, fw = frame.shape[:2]
        # This template's leading fifth is the arrow, not a price digit.
        left = x + round(width * 0.22)
        top, bottom = max(0, y - height // 3), min(fh, y + height + height // 3)
        right = min(fw, x + width)
        deadline = getattr(self, "_sale_read_deadline", None)
        if deadline is None:
            deadline = monotonic() + 1.0
        for scale in (2.0, 3.0):
            if monotonic() >= deadline:
                return False
            boxes = self.vision.ocr_boxes(
                frame, "出售标志数字复核",
                relative_roi=(left / fw, top / fh, right / fw, bottom / fh),
                target_height=0, ocr_scale=scale, minimum_threshold=0.8,
            )
            digits = [re.sub(r"\s", "", str(box.name)) for box in boxes
                      if re.search(r"\d", str(box.name))]
            if monotonic() >= deadline:
                return False
            if digits:
                return len(digits) == 1 and re.fullmatch(r"120[%％]", digits[0]) is not None
        return False

    def _normalized_entry_names(self, entry: CalendarEntry) -> tuple[str, ...]:
        names = (entry.item, *entry.aliases, *ITEM_ALIASES.get(entry.item, ()))
        return tuple(self._normal(value) for value in names if value)

    def _pair_sale_name_boxes(
        self,
        frame: np.ndarray,
        name_boxes: list,
        *,
        gray_frame: np.ndarray | None,
        searched_roi_results: list[tuple[tuple[int, int, int, int], list[object]]],
        specific_local_failure: bool,
        last_reason: str,
    ) -> tuple[list[SaleItemCandidate], np.ndarray | None, int, int, int, bool, str]:
        roi_searches = reused_rois = marker_hits = 0
        ordered_names = sorted(name_boxes, key=lambda box: self._ocr_box_center(box)[1])
        candidates: list[SaleItemCandidate] = []
        for name_box in ordered_names:
            center = self._ocr_box_center(name_box)
            search_roi = self._sale_marker_search_roi(name_box, frame.shape)
            if search_roi is None:
                last_reason = "商品名或局部模板框几何无效"
                specific_local_failure = True
                continue
            if gray_frame is None:
                gray_frame = to_gray(frame)
            percent_boxes, is_cached = self._sale_marker_candidates(
                frame, search_roi, gray_frame, searched_roi_results,
            )
            if is_cached:
                reused_rois += 1
            else:
                roi_searches += 1
                marker_hits += len(percent_boxes)
            if not percent_boxes:
                if not specific_local_failure:
                    last_reason = "商品名左侧局部ROI未命中↑120%模板"
                continue
            candidate, failure_reason = self._pair_sale_item(name_box, percent_boxes, center)
            if candidate is None:
                last_reason = failure_reason
                specific_local_failure = True
                continue
            candidates.append(candidate)
        return (
            candidates,
            gray_frame,
            roi_searches,
            reused_rois,
            marker_hits,
            specific_local_failure,
            last_reason,
        )

    def _record_missing_sale_items(
        self,
        entry: CalendarEntry,
        frame: np.ndarray,
        *,
        saw_item_name: bool,
        saw_ocr_output: bool,
        saw_grid_ocr_output: bool,
        last_reason: str,
        searched_roi_results: list[tuple[tuple[int, int, int, int], list[object]]],
        roi_searches: int,
        reused_rois: int,
        marker_hits: int,
    ) -> None:
        self._status(
            "出售120%局部模板",
            f"{entry.item}搜索{roi_searches}个ROI，复用{reused_rois}个，命中{marker_hits}个模板。",
        )
        self._last_sale_name_seen = saw_item_name
        self._last_sale_ocr_output = saw_ocr_output
        self._last_sale_grid_ocr_output = saw_grid_ocr_output
        self._last_sale_page_empty = False
        if not saw_ocr_output:
            self._last_sale_unavailable = False
            self._last_sale_reason = "全画面OCR未返回任何文本"
        elif not saw_grid_ocr_output:
            self._sale_goods_ready = False
            self._last_sale_unavailable = False
            self._last_sale_reason = "出售清单未加载（商品区未识别到任何文本）"
        else:
            # OCR returned grid text, but every height missed this item name: the
            # caller may treat the entry as unavailable. Once the name is seen,
            # any local template or geometry miss remains a recognition failure.
            self._last_sale_unavailable = not saw_item_name
            self._last_sale_reason = last_reason or "全画面OCR未形成可用商品候选"
        self._sale_reference_view = None
        if saw_item_name and searched_roi_results:
            left, top, width, height = searched_roi_results[0][0]
            recorder = getattr(self.vision, "record_rejection", None)
            if callable(recorder):
                recorder(
                    frame, (left, top, left + width, top + height),
                    "sale_marker_unconfirmed", reason_detail=self._last_sale_reason,
                    template=SALE_120_PERCENT_MARKER_TEMPLATE.file_name,
                    threshold=self.vision.threshold_for(SALE_120_PERCENT_MARKER_TEMPLATE),
                    reference_height=1080,
                )

    def _locate_sale_items(
        self,
        entry: CalendarEntry,
        frame: np.ndarray,
    ) -> list[SaleItemCandidate]:
        """Return sale cards confirmed by OCR names and marker templates.

        OCR is used only to find candidate item names. The left-side ↑120%
        marker must come from the real rendered template and is paired
        one-to-one with that name. This avoids treating a corrupted numeric OCR
        string such as ``4120%`` as a premium marker.
        """

        normalized_names = self._normalized_entry_names(entry)
        catalog = self._sale_title_catalog(entry)
        self._sale_reference_view = None
        saw_item_name = saw_ocr_output = saw_grid_ocr_output = False
        specific_local_failure = False
        last_reason = ""
        gray_frame: np.ndarray | None = None
        searched_roi_results: list[tuple[tuple[int, int, int, int], list[object]]] = []
        roi_searches = reused_rois = marker_hits = 0
        self._last_sale_name_seen = False
        self._last_sale_ocr_output = False
        self._last_sale_grid_ocr_output = False

        for target_height in SALE_FULL_PAGE_OCR_TARGET_HEIGHTS:
            name_boxes, has_ambiguous_name, has_ocr_output, has_grid_text = (
                self._find_sale_name_candidates(
                    frame, normalized_names, catalog, target_height,
                )
            )
            saw_ocr_output = saw_ocr_output or has_ocr_output
            saw_grid_ocr_output = saw_grid_ocr_output or has_grid_text
            if has_ambiguous_name:
                saw_item_name = True
                specific_local_failure = True
                last_reason = "商品名称存在歧义，局部复读未确认"
            if not name_boxes:
                if not saw_item_name:
                    last_reason = "全画面OCR未识别到商品名"
                continue
            saw_item_name = True
            name_boxes = self._deduplicate_ocr_boxes(name_boxes)
            if not name_boxes:
                last_reason = "全画面OCR商品名框几何无效"
                specific_local_failure = True
                continue
            (
                candidates,
                gray_frame,
                searches,
                reused,
                hits,
                specific_local_failure,
                last_reason,
            ) = self._pair_sale_name_boxes(
                frame,
                name_boxes,
                gray_frame=gray_frame,
                searched_roi_results=searched_roi_results,
                specific_local_failure=specific_local_failure,
                last_reason=last_reason,
            )
            roi_searches += searches
            reused_rois += reused
            marker_hits += hits
            if candidates:
                self._last_sale_name_seen = True
                self._last_sale_ocr_output = saw_ocr_output
                self._last_sale_grid_ocr_output = True
                self._sale_goods_ready = True
                self._last_sale_page_empty = False
                self._last_sale_unavailable = False
                self._last_sale_reason = ""
                candidates.sort(key=lambda candidate: (candidate.center[1], candidate.center[0]))
                self._status(
                    "出售120%局部模板",
                    f"{entry.item}搜索{roi_searches}个ROI，复用{reused_rois}个，"
                    f"命中{marker_hits}个模板。",
                )
                self._status(
                    "出售商品定位",
                    f"{entry.item}候选{len(candidates)}组："
                    + "、".join(str(candidate.center) for candidate in candidates),
                )
                self._sale_reference_view = None
                return candidates

        self._record_missing_sale_items(
            entry,
            frame,
            saw_item_name=saw_item_name,
            saw_ocr_output=saw_ocr_output,
            saw_grid_ocr_output=saw_grid_ocr_output,
            last_reason=last_reason,
            searched_roi_results=searched_roi_results,
            roi_searches=roi_searches,
            reused_rois=reused_rois,
            marker_hits=marker_hits,
        )
        return []

    def _find_sale_name_candidates(self, frame, normalized_names, catalog, target_height):
        boxes = self.vision.ocr_boxes(frame, "出售商品列表", target_height=target_height)
        candidates = []
        has_ambiguous_name = False
        has_grid_text = False
        for box in boxes:
            if not self._is_in_sale_grid(box, frame.shape):
                continue
            has_grid_text = True
            matched = self._sale_box_name_matches(box, frame, normalized_names, catalog)
            if matched is None:
                has_ambiguous_name = True
            elif matched:
                candidates.append(box)
        return candidates, has_ambiguous_name, bool(boxes), has_grid_text

    def _sale_marker_candidates(self, frame, search_roi, gray_frame, cache):
        """Reuse overlapping searches while restricting every marker to the current item's ROI."""
        cached = next((boxes for roi, boxes in cache
                       if self._sale_roi_overlap_ratio(search_roi, roi) >= 0.90), None)
        if cached is None:
            boxes = self._deduplicate_ocr_boxes(
                self._sale_template_percent_boxes(frame, search_roi, gray_frame),
            )
            cache.append((search_roi, boxes))
            return boxes, False
        left, top, width, height = search_roi
        return [box for box in cached
                if left <= box.x and top <= box.y
                and box.x + box.width <= left + width
                and box.y + box.height <= top + height], True

    def _pair_sale_item(
        self, name_box, percent_boxes, center: tuple[int, int],
    ) -> tuple[SaleItemCandidate | None, str]:
        if len(percent_boxes) > 1 and (
            percent_boxes[0].confidence - percent_boxes[1].confidence < SALE_MARKER_MIN_MARGIN
        ):
            return None, "商品名左侧局部ROI模板候选不唯一"
        marker = percent_boxes[0]
        _, name_y, _, name_height = self._ocr_box_geometry(name_box)
        _, marker_y, _, marker_height = self._ocr_box_geometry(marker)
        overlap = min(name_y + name_height, marker_y + marker_height) - max(name_y, marker_y)
        # Independent axis scaling may leave the marker inside the padded ROI but in another row.
        if overlap <= 0:
            return None, "局部↑120%模板与商品名框几何关系非法"
        return SaleItemCandidate(center=center, name_box=name_box, percent_box=marker), ""

    def _sale_name_signature(
        self,
        entry: CalendarEntry,
        frame: np.ndarray,
    ) -> tuple[tuple[str, int, int, int, int], ...] | None:
        """Return a page signature independent of 120% OCR success.

        The card list can reflow after a sale.  Including all matching name
        boxes lets completion detection notice that a card disappeared even
        when OCR temporarily misses one or more 120% markers.
        """

        normalized_names = self._normalized_entry_names(entry)
        catalog = self._sale_title_catalog(entry)
        signature = []
        matching_boxes = []
        boxes = self.vision.ocr_boxes(
            frame,
            "出售商品列表",
            target_height=SALE_FULL_PAGE_OCR_TARGET_HEIGHT,
        )
        if not boxes:
            return None
        for box in boxes:
            if not self._is_in_sale_grid(box, frame.shape):
                continue
            matched = self._sale_box_name_matches(box, frame, normalized_names, catalog)
            if matched is None:
                return None
            if not matched:
                continue
            matching_boxes.append(box)
        for box in self._deduplicate_ocr_boxes(matching_boxes):
            normalized = self._normal(str(getattr(box, "name", "")))
            geometry = self._ocr_box_geometry(box)
            if geometry is None:
                continue
            x, y, box_width, box_height = geometry
            signature.append(
                (
                    normalized,
                    round(x),
                    round(y),
                    round(box_width),
                    round(box_height),
                )
            )
        return tuple(sorted(signature, key=lambda value: value[1:]))

    def _sale_completion_toast_or_payout(
        self,
        entry: CalendarEntry,
        full_text: str,
        normalized_full: str,
        *,
        before_toast_id: int | None,
        payout: int | None,
        payout_visible_before: bool,
    ) -> bool:
        toast_match = SALE_TOAST_ID_PATTERN.search(normalized_full)
        if toast_match is not None:
            toast_id = self._quantity_from_text(toast_match.group(1))
            if before_toast_id is None or (toast_id is not None and toast_id > before_toast_id):
                self._last_sale_toast_id = toast_id
                self._status("出售完成确认", f"{entry.item}:交易提示{toast_id or '-'}")
                return True
        if (
            payout is not None
            and not payout_visible_before
            and "出售" in normalized_full
            and payout in self._sale_credit_amounts(full_text)
        ):
            self._status("出售完成确认", f"{entry.item}:金币到账+{payout:,}")
            return True
        return False

    def _update_sale_signature_confirmation(
        self,
        entry: CalendarEntry,
        current_signature,
        before_signature,
        *,
        page_evidence: bool,
        changed_signature,
        stable_hits: int,
        empty_signature_hits: int,
    ) -> tuple[bool, object, int, int]:
        if (
            current_signature is None
            or before_signature is None
            or current_signature == before_signature
        ):
            return False, None, 0, 0
        if not current_signature:
            # An entirely blank full-page OCR frame is a recognition failure, not
            # evidence that inventory disappeared. Only count empty signatures
            # after a non-empty page read.
            if not page_evidence:
                return False, changed_signature, stable_hits, 0
            empty_signature_hits += 1
            if empty_signature_hits >= SALE_COMPLETION_STABLE_HITS:
                self._status("出售完成确认", f"{entry.item}:商品名消失")
                return True, changed_signature, stable_hits, empty_signature_hits
            return False, changed_signature, stable_hits, empty_signature_hits
        if current_signature == changed_signature:
            stable_hits += 1
        else:
            changed_signature = current_signature
            stable_hits = 1
        if stable_hits >= SALE_COMPLETION_STABLE_HITS:
            self._status("出售完成确认", f"{entry.item}:页面重排")
            return True, changed_signature, stable_hits, 0
        return False, changed_signature, stable_hits, 0

    def _wait_sale_completion(
        self,
        entry: CalendarEntry,
        before_frame: np.ndarray,
        before_signature: tuple[tuple[str, int, int, int, int], ...] | None,
        timeout: float = SALE_COMPLETION_TIMEOUT,
        *,
        before_toast_id: int | None = None,
        owned: int | None = None,
        selected: int | None = None,
        payout: int | None = None,
    ) -> bool:
        """Wait until the sale dialog closes and the page advances.

        A transaction toast is preferred.  If it is missed, two consecutive
        post-sale OCR signatures that differ from the pre-sale page are an
        equivalent reflow confirmation.  A still-open sale dialog never
        counts as completion.
        """

        if before_toast_id is None:
            before_toast_id = self._sale_toast_id(before_frame)
        payout_visible_before = payout is not None and payout in self._sale_credit_amounts(
            self.vision.ocr_text(before_frame, "出售前到账提示"),
        )
        end_at = monotonic() + max(0.0, timeout)
        changed_signature: tuple[tuple[str, int, int, int, int], ...] | None = None
        stable_hits = 0
        empty_signature_hits = 0
        last_text = ""
        while True:
            frame = self.vision.capture()
            dialog_text = self.vision.ocr_text(
                frame, "出售弹窗完成确认", relative_roi=SALE_DIALOG_REGION,
            )
            normalized_dialog = self._normal(dialog_text)
            last_text = dialog_text or last_text
            if "拥有" not in normalized_dialog and "可购买" not in normalized_dialog:
                full_text = self.vision.ocr_text(frame, "出售交易完成")
                normalized_full = self._normal(full_text)
                page_evidence = any(
                    keyword in normalized_full
                    for keyword in ("出售", *SALE_GRID_READY_KEYWORDS, "背包")
                )
                last_text = full_text or last_text
                if self._sale_completion_toast_or_payout(
                    entry, full_text, normalized_full,
                    before_toast_id=before_toast_id,
                    payout=payout,
                    payout_visible_before=payout_visible_before,
                ):
                    return True
                done, changed_signature, stable_hits, empty_signature_hits = (
                    self._update_sale_signature_confirmation(
                        entry,
                        self._sale_name_signature(entry, frame),
                        before_signature,
                        page_evidence=page_evidence,
                        changed_signature=changed_signature,
                        stable_hits=stable_hits,
                        empty_signature_hits=empty_signature_hits,
                    )
                )
                if done:
                    return True
            if monotonic() >= end_at:
                break
            self.task.sleep(SALE_COMPLETION_INTERVAL)
        if (
            owned is not None and selected is not None
            and 0 < selected < owned
            and self._confirm_remaining_sale_stock(entry, owned - selected)
        ):
            return True
        self.task.log_warning(
            f"卖：{entry.item}点击出售后未确认交易完成，OCR={last_text or '-'}。"
        )
        return False

    def _confirm_remaining_sale_stock(self, entry: CalendarEntry, expected: int) -> bool:
        """Confirm a partial sale from stock while its card remains in the grid."""
        located = self._wait_sale_item_candidates(entry, require_sell_page=True)
        if located is None:
            return False
        candidates, frame = located
        self.vision.click_client(candidates[0].center, frame.shape, after_sleep=0.5)
        if not self._wait_sale_dialog_item(entry):
            return False
        end_at = monotonic() + SALE_DIALOG_TIMEOUT
        stable_hits = 0
        while True:
            remaining = self._wait_owned_quantity()
            stable_hits = stable_hits + 1 if remaining == expected else 0
            if stable_hits >= SALE_COMPLETION_STABLE_HITS or monotonic() >= end_at:
                break
            self.task.sleep(SALE_OCR_INTERVAL)
        self.task.operate_click(*SALE_CLOSE_POINT, after_sleep=0.5)
        sell_page = self._ensure_sell_page()
        if stable_hits >= SALE_COMPLETION_STABLE_HITS and sell_page:
            self._status("出售完成确认", f"{entry.item}:库存已减少至{expected}")
            return True
        return False

    def _sale_toast_id(self, frame: np.ndarray) -> int | None:
        """Read the currently visible transaction toast sequence number."""

        try:
            text = self.vision.ocr_text(frame, "出售交易完成")
        except AttributeError:
            return None
        normalized = self._normal(text)
        matched = SALE_TOAST_ID_PATTERN.search(normalized)
        if matched is None:
            return None
        return self._quantity_from_text(matched.group(1))

    @staticmethod
    def _sale_credit_amounts(text: str) -> set[int]:
        return {
            int(re.sub(r"[,，.]", "", amount))
            for amount in re.findall(r"[+＋]\s*([0-9]+(?:[,，.][0-9]{3})*)(?![0-9,，.])", text)
        }

    _ocr_box_geometry = staticmethod(ocr_box_geometry)
    _ocr_box_center = staticmethod(ocr_box_pixel_center)

    @classmethod
    def _deduplicate_ocr_boxes(cls, boxes: list[object]) -> list[object]:
        unique = []
        seen: set[tuple[int, int, int, int]] = set()
        for box in boxes:
            geometry = cls._ocr_box_geometry(box)
            if geometry is None:
                continue
            x, y, width, height = geometry
            if width <= 0 or height <= 0:
                continue
            key = round(x), round(y), round(width), round(height)
            if key in seen:
                continue
            seen.add(key)
            unique.append(box)
        return unique

    def _sale_title_catalog(self, entry: CalendarEntry) -> dict[str, set[str]]:
        if self._sale_title_catalog_cache is not None:
            return self._sale_title_catalog_cache
        entries = []
        for filename in ("price_calendar.v1.json", *(name for _, name in BUNDLED_CALENDAR_HISTORY)):
            bundled = parse_calendar_payload((CALENDAR_DIR / filename).read_bytes())
            entries.extend(item for items in bundled.days.values() for item in items)
        entries.extend(CalendarEntry(item, "") for item in ITEM_ALIASES)
        catalog: dict[str, set[str]] = {}
        for item in entries:
            identity = self._normal(item.item)
            for name in (item.item, *item.aliases, *ITEM_ALIASES.get(item.item, ())):
                normalized = self._normal(name)
                if normalized:
                    catalog.setdefault(normalized, set()).add(identity)
        known_identities = {name: set(identities) for name, identities in catalog.items()}
        for item in (*self._sale_title_entries, entry):
            names = {self._normal(name) for name in (item.item, *item.aliases)}
            names.discard("")
            identities = set().union(*(known_identities.get(name, ()) for name in names))
            if not identities:
                identities = {self._normal(item.item)}
            for name in names:
                catalog.setdefault(name, set()).update(identities)
        self._sale_title_catalog_cache = catalog
        return catalog

    def _sale_dialog_title_identity(
        self, frame: np.ndarray, catalog: dict[str, set[str]], expected: str,
        *, require_unique: bool = False,
    ) -> bool | None:
        """Resolve one complete title; None is unknown, False is a conflicting item."""
        _left, _top, original = relative_roi_frame(frame, SALE_DIALOG_TITLE_REGION)
        if original.size == 0:
            return None
        observed_texts: list[str] = []
        for mode in ("原图", "灰度", "CLAHE"):
            target = original
            if mode != "原图":
                gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
                if mode == "CLAHE":
                    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
                target = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            boxes = self.vision.ocr_boxes(
                target, f"出售弹窗商品标题/{mode}", target_height=0,
            )
            texts = [str(box.name) for box in boxes]
            self._status(
                f"出售弹窗商品标题/{mode}",
                [(box.name, box.confidence) for box in boxes],
            )
            joined = " ".join(text for text in texts if text).strip()
            if joined and joined not in observed_texts:
                observed_texts.append(joined)
            full_name = self._normal(" ".join(texts))
            full_ids = catalog.get(full_name, set())
            if full_ids:
                if full_ids != {expected}:
                    self.task.log_warning(f"卖：弹窗完整标题与目标不符：{' '.join(texts)}。")
                return full_ids == {expected}
            seen_ids = set(full_ids)
            for text in texts:
                seen_ids.update(catalog.get(self._normal(text), set()))
            if expected in seen_ids and (not require_unique or len(seen_ids) == 1):
                return True
            if seen_ids - {expected}:
                self.task.log_warning(
                    f"卖：弹窗标题识别到其他或歧义商品：{' '.join(texts)}，停止出售。"
                )
                return False
        if observed_texts:
            self._last_sale_dialog_title_texts = tuple(observed_texts)
        return None

    def _wait_sale_dialog_item(
        self,
        entry: CalendarEntry,
        timeout: float = SALE_DIALOG_TIMEOUT,
    ) -> bool:
        self._last_sale_dialog_title_texts = ()
        catalog = self._sale_title_catalog(entry)
        identities = catalog.get(self._normal(entry.item), set())
        if len(identities) != 1:
            self._sale_dialog_rejected = True
            self.task.log_warning(f"卖：{entry.item}商品名称存在歧义，停止出售。")
            return False
        expected = next(iter(identities))
        stable_hits = 0
        conflict_hits = 0
        end_at = monotonic() + max(0.0, timeout)
        while True:
            matched = self._sale_dialog_title_identity(
                self.vision.capture(), catalog, expected,
            )
            if matched is False:
                conflict_hits += 1
                stable_hits = 0
                if conflict_hits >= SALE_DIALOG_TITLE_STABLE_HITS:
                    self._sale_dialog_rejected = True
                    return False
            else:
                conflict_hits = 0
                stable_hits = stable_hits + 1 if matched else 0
            if stable_hits >= SALE_DIALOG_TITLE_STABLE_HITS:
                return True
            if monotonic() >= end_at:
                return False
            self.task.sleep(SALE_OCR_INTERVAL)

    def _wait_dialog_quantity(
        self,
        label: str,
        pattern: re.Pattern[str],
        *,
        positive: bool = False,
        timeout: float = SALE_DIALOG_TIMEOUT,
    ) -> int | None:
        end_at = monotonic() + max(0.0, timeout)
        while True:
            text = self.vision.ocr_text(
                self.vision.capture(),
                label,
                relative_roi=SALE_DIALOG_REGION,
            )
            normalized = self.vision.simplify(text)
            matched = pattern.search(normalized)
            if matched is not None:
                quantity = self._quantity_from_text(matched.group(1))
                if quantity is not None and (not positive or quantity > 0):
                    return quantity
            if monotonic() >= end_at:
                return None
            self.task.sleep(SALE_OCR_INTERVAL)

    def _wait_owned_quantity(self, timeout: float = SALE_DIALOG_TIMEOUT) -> int | None:
        return self._wait_dialog_quantity("出售弹窗库存", SALE_OWNED_PATTERN, timeout=timeout)

    def _wait_available_quantity(
        self,
        timeout: float = SALE_DIALOG_TIMEOUT,
    ) -> int | None:
        return self._wait_dialog_quantity(
            "出售弹窗可购买数量",
            SALE_AVAILABLE_PATTERN,
            positive=True,
            timeout=timeout,
        )

    def _wait_selected_sale_quantity(
        self,
        expected: int | None,
        timeout: float = SALE_DIALOG_TIMEOUT,
        *,
        maximum: int,
    ) -> tuple[int, int | None] | None:
        """Read the safe quantity and the discounted payout from the same dialog."""
        end_at = monotonic() + max(0.0, timeout)
        while True:
            text = self.vision.ocr_text(
                self.vision.capture(),
                "出售弹窗已选数量",
                relative_roi=SALE_DIALOG_REGION,
            )
            selected = self._selected_quantity_from_text(text)
            if (
                selected is not None
                and selected > 0
                and selected <= maximum
            ):
                if expected is None or selected == expected:
                    self._status("出售已选数量", str(selected))
                    price = re.search(
                        r"[-－→]\s*([0-9]+(?:[,，.][0-9]{3})*)\s*▲\s*120[%％]", text,
                    )
                    payout = self._quantity_from_text(price.group(1)) if price else None
                    return selected, payout
            if monotonic() >= end_at:
                return None
            self.task.sleep(SALE_OCR_INTERVAL)

    @staticmethod
    def _selected_quantity_from_text(text: str) -> int | None:
        normalized = str(text).replace("，", ",")
        values = []
        for matched in re.finditer(r"([0-9][0-9,.]*)\s*个", normalized):
            prefix = normalized[max(0, matched.start() - 4) : matched.start()]
            if "拥有" in prefix or "可购买" in prefix:
                continue
            quantity = SellFlowMixin._quantity_from_text(matched.group(1))
            if quantity is not None:
                values.append(quantity)
        return max(values, default=None)

    @staticmethod
    def _quantity_from_text(text: str) -> int | None:
        values = []
        for matched in re.findall(r"[0-9][0-9,，.]*", str(text)):
            digits = re.sub(r"\D", "", matched)
            if digits:
                values.append(int(digits))
        return max(values, default=None)

    def _reread_sale_max(
        self, entry: CalendarEntry, owned: int, available: int,
    ) -> tuple[float, float] | None:
        frame = self.vision.capture()
        catalog = self._sale_title_catalog(entry)
        identities = catalog.get(self._normal(entry.item), set())
        if len(identities) != 1 or not self._sale_dialog_title_identity(
            frame, catalog, next(iter(identities)), require_unique=True,
        ):
            return None
        boxes = self.vision.ocr_boxes(frame, "复核出售数量按钮", relative_roi=SALE_DIALOG_REGION)
        labels = [self.vision.simplify(str(box.name)).strip() for box in boxes]
        body = " ".join(labels)
        for pattern, expected in ((SALE_OWNED_PATTERN, owned), (SALE_AVAILABLE_PATTERN, available)):
            values = pattern.findall(body)
            if len(values) != 1 or self._quantity_from_text(values[0]) != expected:
                return None
        max_boxes = [box for box, label in zip(boxes, labels) if label.upper() == "MAX"]
        if len(max_boxes) != 1 or "出售" not in labels:
            return None
        center = self._ocr_box_center(max_boxes[0])
        if center is not None:
            x, y = center[0] / frame.shape[1], center[1] / frame.shape[0]
            left, top, right, bottom = SALE_MAX_REGION
            if left <= x <= right and top <= y <= bottom:
                return x, y
        return None

    def _choose_sale_quantity(self, entry: CalendarEntry, owned: int, available: int) -> bool:
        if entry.reserve > 0:
            slider_point = self._sale_slider_point(owned, entry.reserve)
            if slider_point is None:
                return False
            amount = owned - entry.reserve
            self.task.operate_click(*slider_point, after_sleep=0.5)
            self._status("出售保留量", f"{entry.item}:约{entry.reserve}")
            self.task.log_info(
                f"卖：{entry.item}拥有{owned}个，滑条选择出售约{amount}个，"
                f"目标保留约{entry.reserve}个。"
            )
            return True
        if bool(self.task.config.get("出售保险", False)):
            self.task.operate_click(*SALE_MIN_POINT, after_sleep=0.5)
        else:
            self.task.operate_click(
                *SALE_MAX_POINT, after_sleep=0.5, require_fresh_target=True,
                retry_target=lambda: self._reread_sale_max(entry, owned, available),
            )
        return True

    @staticmethod
    def _sale_slider_point(
        owned: int, reserve: int
    ) -> tuple[float, float] | None:
        """Map the desired sale amount onto the one-to-all sale slider."""

        if owned <= reserve or owned <= 0:
            return None
        amount = owned - reserve
        ratio = 0.0 if owned == 1 else (amount - 1) / (owned - 1)
        ratio = max(0.0, min(1.0, ratio))
        left, top, right, bottom = SALE_SLIDER_REGION
        return left + ((right - left) * ratio), (top + bottom) / 2
