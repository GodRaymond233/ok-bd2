from __future__ import annotations

from datetime import date, datetime
from time import monotonic

import numpy as np

from src.interaction.BD2Interaction import retry_unsent_step
from src.tasks.map_trade.calendar import (
    PURCHASE_STOCK_REFRESH_HOUR,
    UTC_PLUS_8,
    purchase_stock_date,
)
from src.tasks.map_trade.models import (
    ScreenState,
)
from src.tasks.map_trade.trader_constants import (
    BUY_ALL_FAVORITES_INTERVAL,
    BUY_ALL_FAVORITES_KEYWORD,
    BUY_ALL_FAVORITES_STABLE_HITS,
    BUY_ALL_FAVORITES_TIMEOUT,
    BUY_CONFIRM_DIALOG_REGION,
    BUY_CONFIRM_INTERVAL,
    BUY_CONFIRM_KEYWORDS,
    BUY_CONFIRM_POINT,
    BUY_CONFIRM_POST_CLICK_DELAY,
    BUY_CONFIRM_PRE_CLICK_DELAY,
    BUY_CONFIRM_TIMEOUT,
    BUY_REOPEN_MAX_OFFSET,
    BUY_REOPEN_TIMEOUT,
    BUY_TO_SELL_INTERVAL,
    BUY_TO_SELL_POST_CLICK_DELAY,
    BUY_TO_SELL_PRE_CLICK_DELAY,
    BUY_TO_SELL_SOLD_OUT_STABLE_HITS,
    BUY_TO_SELL_SOLD_OUT_TEMPLATE,
    BUY_TO_SELL_TIMEOUT,
    SELL_MODE_POINT,
    SHOP_MODE_TITLE_REGION,
)
from src.tasks.map_trade.vision import normalize_text
from src.utils.network_spinner import network_spinner_visible, wait_network_idle

# 点击"购买全部收藏"后等待确认弹窗出现前的停顿。
BUY_ALL_FAVORITES_CLICK_AFTER_SLEEP = 0.3


class BuyFlowMixin:
    def _purchase_record_for_stock(self, stock_date):
        from src.tasks import run_history

        record = run_history.read_stage(self.task, "购买全部收藏")
        if record.get("state") != "pending":
            return record
        evidence = record.get("evidence", {})
        try:
            recorded = evidence.get("stock_date")
            if recorded is not None:
                previous_stock = date.fromisoformat(recorded)
            else:
                submitted = float(record["time"])
                if submitted <= 0 or submitted > self._current_market_time().timestamp():
                    raise ValueError("invalid purchase time")
                previous_stock = purchase_stock_date(datetime.fromtimestamp(submitted, UTC_PLUS_8))
        except (ValueError, TypeError, KeyError, OverflowError, OSError) as error:
            raise RuntimeError("前次购买库存批次无法核验，请保留记录并核对该笔购买") from error
        if previous_stock > stock_date:
            raise RuntimeError("前次购买库存日期晚于当前日期，请核对系统时间与记录")
        if previous_stock < stock_date:
            run_history.default_store().retire_stages(
                run_history.stage_owner(self.task), {"购买全部收藏": record},
                f"旧库存批次{previous_stock.isoformat()}结果未知；当前批次{stock_date.isoformat()}",
            )
            self.task.log_info("买：旧库存批次的未决记录已保留归档，重新核验当前库存。")
            return {}
        return record

    def _save_purchase_stage(self, state, stock_date, **evidence):
        from src.tasks import run_history

        run_history.save_stage(
            self.task, "购买全部收藏", state,
            scope=f"purchase:{stock_date.isoformat()}",
            evidence={"stock_date": stock_date.isoformat(), **evidence},
        )

    def _record_purchase_failure(self):
        from src.diagnostics.runtime import capture_failure_frame
        from src.tasks import run_history

        record = run_history.read_stage(self.task, "购买全部收藏")
        evidence = record.get("evidence", {})
        capture_failure_frame(self.task, "purchase_unconfirmed", recognition={
            "file": str(run_history.default_store().path),
            "state": record.get("state"), "scope": record.get("scope"),
            "time": record.get("time"), "stock_date": evidence.get("stock_date"),
            "submission": evidence.get("submission", "unknown"),
        })

    def run_buy(self) -> bool:
        """Enter the Q_sp6 discounted shop, optionally rebuild favorites, and buy stock.

        @returns True when purchase completed or daily stock was already sold out.
        """
        stock_date = purchase_stock_date(self._current_market_time())
        self._status("购买库存日期", stock_date.isoformat())
        self.task.log_info(
            f"买：按{stock_date.isoformat()}库存批次执行（每日"
            f"{PURCHASE_STOCK_REFRESH_HOUR:02d}:00刷新）。"
        )
        entered = self.navigator.enter_q_sp6_buy_flow()
        if not entered.success:
            self.task.log_warning(f"买：{entered.message}")
            return False
        if entered.state != ScreenState.SHOP:
            self.task.log_warning(
                f"买：砍价后状态为{entered.state.value}，未确认商店页，停止购买。"
            )
            return False
        purchase_state = self._wait_for_buy_all_favorites_state()
        if purchase_state is None:
            return False
        if stock_date != purchase_stock_date(self._current_market_time()):
            self.task.log_warning("买：入场期间库存批次已刷新，请返回后重新核验。")
            return False
        record = self._purchase_record_for_stock(stock_date)
        if purchase_state[0] is None:
            self._save_purchase_stage("done", stock_date, result="已售罄")
            self._buy_completed_in_current_shop = True
            return True
        if record.get("state") == "pending":
            completed = self.buy_all_favorites()
            self._buy_completed_in_current_shop = completed
            return completed
        rebuild_cycle = str(self.task.config.get("收藏重建周期", "每周"))
        every_run = rebuild_cycle == "每次"
        if rebuild_cycle == "永不":
            self.task.log_info("买：收藏重建周期设为永不，跳过收藏调整。")
        elif not self.progress.should_rebuild_favorites(every_run=every_run):
            self.task.log_info("买：本周收藏已经按本地表重建，跳过收藏调整。")
        else:
            if every_run:
                self.progress.clear_favorite_cards()
            if not self.rebuild_favorites():
                self._status("购买阶段", "收藏重建失败")
                return False
        completed = self.buy_all_favorites()
        self._buy_completed_in_current_shop = completed
        return completed

    def _switch_from_completed_buy_to_sell(
        self,
        timeout: float = BUY_TO_SELL_TIMEOUT,
    ) -> bool:
        end_at = monotonic() + max(0.0, timeout)
        sold_out_hits = 0
        last_title = ""
        while True:
            frame = self.vision.capture()
            title = self.vision.ocr_text(
                frame,
                "商店买卖页标题",
                relative_roi=SHOP_MODE_TITLE_REGION,
            )
            last_title = title or last_title
            normalized_title = normalize_text(self.vision.simplify(title))
            if "出售" in normalized_title:
                self._status("商店页面", "出售")
                self.task.log_info("卖：购买完成后已处于出售页，直接继续出售。")
                return True

            last_match = self.vision.match(frame, BUY_TO_SELL_SOLD_OUT_TEMPLATE)
            matched = self.vision.passes(last_match, BUY_TO_SELL_SOLD_OUT_TEMPLATE)
            sold_out_hits = sold_out_hits + 1 if matched else 0
            self._status(
                "买后售罄模板",
                (
                    f"{'命中' if matched else '未命中'} "
                    f"{sold_out_hits}/{BUY_TO_SELL_SOLD_OUT_STABLE_HITS}; "
                    f"m={last_match.score:.3f}, p={last_match.pixel_score:.3f}, "
                    f"z={last_match.zncc_score:.3f}"
                ),
            )
            if sold_out_hits >= BUY_TO_SELL_SOLD_OUT_STABLE_HITS:
                self.task.log_info(
                    "卖：售罄模板连续命中，等待0.5秒后点击出售入口。"
                )
                self.task.sleep(BUY_TO_SELL_PRE_CLICK_DELAY)
                self.task.operate_click(
                    *SELL_MODE_POINT,
                    after_sleep=BUY_TO_SELL_POST_CLICK_DELAY,
                )
                return self._ensure_sell_page()
            if monotonic() >= end_at:
                break
            self.task.sleep(BUY_TO_SELL_INTERVAL)
        score_text = (
            f"m={last_match.score:.3f}, p={last_match.pixel_score:.3f}, "
            f"z={last_match.zncc_score:.3f}"
        )
        self.task.log_warning(
            "卖：买后等待售罄模板稳定命中超时，未切换出售页，"
            f"title={last_title or '-'}, match={score_text}。"
        )
        return False

    def buy_all_favorites(self) -> bool:
        """Purchase all favorite shop items with durable pending-stage protection.

        @returns True when purchase finished or stock was already sold out.
        """
        stock_date = purchase_stock_date(self._current_market_time())
        record = self._purchase_record_for_stock(stock_date)
        located = self._wait_for_buy_all_favorites_state()
        if located is None:
            self.task.log_warning("买：商店页面未稳定显示可购买按钮或售罄状态。")
            return False
        if stock_date != purchase_stock_date(self._current_market_time()):
            return False
        button_center, frame = located
        if button_center is None:
            self._save_purchase_stage("done", stock_date, result="已售罄")
            return True
        if record.get("state") == "pending":
            if self._wait_for_purchase_completion():
                current = self._wait_for_buy_all_favorites_state()
                if (current is not None and current[0] is None
                        and purchase_stock_date(self._current_market_time()) == stock_date):
                    self._save_purchase_stage("done", stock_date, result="前次购买已核验售罄")
                    return True
            self.task.log_warning("买：前次购买提交结果未知，售罄/完成未确认，禁止重复购买。")
            self._record_purchase_failure()
            return False
        self._status(
            "一键购买全部收藏按钮点击中心",
            f"center=({button_center[0]},{button_center[1]})",
        )
        if not self._open_purchase_confirmation(button_center, frame, stock_date):
            self.task.log_warning(
                "买：点击一键购买全部收藏后，未同时识别到确认标题和询问文字。"
            )
            return False
        self.task.log_info(
            f"买：购买确认弹窗OCR完成，等待{BUY_CONFIRM_PRE_CLICK_DELAY:.1f}秒后点击确认。"
        )
        self.task.sleep(BUY_CONFIRM_PRE_CLICK_DELAY)
        if purchase_stock_date(self._current_market_time()) != stock_date:
            self.task.log_warning("买：确认期间库存批次已刷新，本次未提交，请返回后重新核验库存。")
            return False
        self._save_purchase_stage(
            "pending", stock_date, target="全部收藏", submission="armed",
        )
        from src.tasks import run_history

        armed = run_history.read_stage(self.task, "购买全部收藏")
        attempted = False

        def same_stock():
            return purchase_stock_date(self._current_market_time()) == stock_date

        def submit_current_stock():
            nonlocal attempted
            if attempted and (run_history.read_stage(self.task, "购买全部收藏") != armed
                              or not self._wait_for_purchase_confirmation()):
                return False
            if not same_stock():
                return False
            attempted = True
            self.task.operate_click(*BUY_CONFIRM_POINT, after_sleep=0, retry_guard=same_stock)
            return True

        try:
            submitted = retry_unsent_step(self.task, self.task.operate, submit_current_stock)
        except Exception as error:
            if getattr(error, "input_not_dispatched", False):
                run_history.default_store().retire_stages(
                    run_history.stage_owner(self.task), {"购买全部收藏": armed},
                    "输入准入失败，购买确认回调未执行",
                )
            self._record_purchase_failure()
            raise
        if not submitted:
            run_history.default_store().retire_stages(
                run_history.stage_owner(self.task), {"购买全部收藏": armed},
                "输入恢复时未复核购买确认，点击未发送",
            )
            self.task.log_warning("买：输入恢复时未确认相同的库存批次与购买弹窗，未提交购买。")
            return False
        self._save_purchase_stage(
            "pending", stock_date, target="全部收藏", submission="sent",
        )
        self.task.sleep(BUY_CONFIRM_POST_CLICK_DELAY)
        if not self._wait_for_purchase_completion():
            self.task.log_warning(
                "买：确认点击后未观察到售罄模板或购买完成页面，未记为购买成功。"
            )
            self._record_purchase_failure()
            return False
        if stock_date != purchase_stock_date(self._current_market_time()):
            self.task.log_warning("买：结果核验跨越库存刷新，保留原批次未决记录。")
            self._record_purchase_failure()
            return False
        self.task.log_info("买：已确认购买全部收藏商品。")
        self._save_purchase_stage("done", stock_date, result="购买完成已确认")
        return True

    def _wait_for_purchase_completion(
        self,
        timeout: float = BUY_CONFIRM_TIMEOUT,
    ) -> bool:
        """Require bounded post-confirm evidence before closing the buy phase."""

        end_at = monotonic() + max(0.0, timeout)
        sold_out_hits = 0
        success_text_hits = 0
        last_text = ""
        while True:
            frame = self.vision.capture()
            text = self.vision.ocr_text(frame, "购买完成确认", relative_roi=SHOP_MODE_TITLE_REGION)
            normalized = normalize_text(self.vision.simplify(text))
            last_text = text or last_text
            if any(keyword in normalized for keyword in ("购买成功", "购买完成", "已购买")):
                success_text_hits += 1
                self._status(
                    "购买完成确认",
                    f"{success_text_hits}/{BUY_TO_SELL_SOLD_OUT_STABLE_HITS}",
                )
                if success_text_hits >= BUY_TO_SELL_SOLD_OUT_STABLE_HITS:
                    return True
            else:
                success_text_hits = 0
            match = self.vision.match(frame, BUY_TO_SELL_SOLD_OUT_TEMPLATE)
            passed = self.vision.passes(match, BUY_TO_SELL_SOLD_OUT_TEMPLATE)
            sold_out_hits = sold_out_hits + 1 if passed else 0
            self._status(
                "购买完成售罄确认",
                f"{'命中' if passed else '未命中'} "
                f"{sold_out_hits}/{BUY_TO_SELL_SOLD_OUT_STABLE_HITS}",
            )
            if sold_out_hits >= BUY_TO_SELL_SOLD_OUT_STABLE_HITS:
                return True
            if monotonic() >= end_at:
                break
            self.task.sleep(BUY_CONFIRM_INTERVAL)
        self.task.log_warning(
            f"买：购买确认后完成证据超时，OCR={last_text or '-'}。"
        )
        return False

    def _open_purchase_confirmation(self, center, frame, stock_date) -> bool:
        """Open the free confirmation dialog, repeating one unanswered click at most."""
        shape = frame.shape
        target = None if network_spinner_visible(frame) else center

        def press():
            nonlocal target
            point, target = target or self._relocate_buy_all_favorites(center, stock_date), None
            if point is None:
                return False
            self.vision.click_client(
                point, shape, after_sleep=BUY_ALL_FAVORITES_CLICK_AFTER_SLEEP,
            )
            return True

        if not retry_unsent_step(self.task, press):
            return False
        if self._wait_for_purchase_confirmation(BUY_REOPEN_TIMEOUT):
            return True
        self._status("一键购买全部收藏补点", "未见确认弹窗，重新核对按钮")
        retry_unsent_step(self.task, press)
        return self._wait_for_purchase_confirmation()

    def _relocate_buy_all_favorites(self, center, stock_date):
        """The same button on a fresh frame with no dialog, or None."""
        wait_network_idle(self.vision.capture, self.task.sleep)
        located = self._wait_for_buy_all_favorites_state(BUY_REOPEN_TIMEOUT)
        if (located is None or located[0] is None
                or purchase_stock_date(self._current_market_time()) != stock_date):
            return None
        point, frame = located
        # The dialog title contains the button text, so a late dialog must not pass as the button.
        if (self._purchase_confirmation_hits(frame)[0]
                or any(abs(new - old) > BUY_REOPEN_MAX_OFFSET * size for new, old, size in zip(
                    point, center, (frame.shape[1], frame.shape[0]), strict=True))):
            return None
        return point

    def _purchase_confirmation_hits(self, frame) -> tuple[int, str]:
        text = self.vision.ocr_text(
            frame, "购买全部收藏确认", relative_roi=BUY_CONFIRM_DIALOG_REGION,
        )
        normalized = normalize_text(self.vision.simplify(text))
        return sum(
            normalize_text(self.vision.simplify(keyword)) in normalized
            for keyword in BUY_CONFIRM_KEYWORDS
        ), text

    def _wait_for_buy_all_favorites_state(
        self,
        timeout: float = BUY_ALL_FAVORITES_TIMEOUT,
    ) -> tuple[tuple[int, int] | None, np.ndarray] | None:
        """返回按钮与当前帧；中心为 None 表示售罄，整体 None 表示超时。"""
        end_at = monotonic() + max(0.0, timeout)
        consecutive_hits = 0
        sold_out_hits = 0
        last_text = ""
        expected = normalize_text(self.vision.simplify(BUY_ALL_FAVORITES_KEYWORD))
        while True:
            frame = self.vision.capture()
            boxes = self.vision.ocr_boxes(
                frame,
                "一键购买全部收藏按钮",
            )
            texts = [str(getattr(box, "name", "")) for box in boxes]
            text = " ".join(value for value in texts if value)
            self._status("一键购买全部收藏按钮 OCR", text or "-")
            last_text = text or last_text
            sold_out = self.vision.match(frame, BUY_TO_SELL_SOLD_OUT_TEMPLATE)
            sold_out_passed = self.vision.passes(sold_out, BUY_TO_SELL_SOLD_OUT_TEMPLATE)
            sold_out_hits = sold_out_hits + 1 if sold_out_passed else 0
            self._status(
                "买前售罄模板",
                (
                    f"{'命中' if sold_out_passed else '未命中'} "
                    f"{sold_out_hits}/{BUY_TO_SELL_SOLD_OUT_STABLE_HITS}; "
                    f"m={sold_out.score:.3f}, p={sold_out.pixel_score:.3f}, "
                    f"z={sold_out.zncc_score:.3f}"
                ),
            )
            if sold_out_hits >= BUY_TO_SELL_SOLD_OUT_STABLE_HITS:
                self.task.log_info("买：售罄模板连续命中，判定本日库存已购买，跳过购买。")
                return None, frame
            matched_center = next(
                (
                    center
                    for box in boxes
                    if expected
                    in normalize_text(
                        self.vision.simplify(str(getattr(box, "name", "")))
                    )
                    if (center := self._ocr_box_center(box)) is not None
                ),
                None,
            )
            # 售罄时按钮仍可能显示，任一售罄帧都必须阻止按钮点击。
            if matched_center is not None and not sold_out_passed:
                consecutive_hits += 1
            else:
                consecutive_hits = 0
            self._status(
                "一键购买全部收藏按钮 OCR稳定",
                f"{consecutive_hits}/{BUY_ALL_FAVORITES_STABLE_HITS}",
            )
            if consecutive_hits >= BUY_ALL_FAVORITES_STABLE_HITS:
                return matched_center, frame
            if monotonic() >= end_at:
                break
            self.task.sleep(BUY_ALL_FAVORITES_INTERVAL)
        self.task.log_warning(
            f"买：购买按钮或售罄状态确认超时，OCR={last_text or '-'}。"
        )
        return None

    def _wait_for_purchase_confirmation(
        self,
        timeout: float = BUY_CONFIRM_TIMEOUT,
    ) -> bool:
        end_at = monotonic() + max(0.0, timeout)
        last_text = ""
        while True:
            matched, text = self._purchase_confirmation_hits(self.vision.capture())
            last_text = text or last_text
            self._status(
                "购买全部收藏确认 OCR命中",
                f"{matched}/{len(BUY_CONFIRM_KEYWORDS)}",
            )
            if matched == len(BUY_CONFIRM_KEYWORDS):
                return True
            if monotonic() >= end_at:
                break
            self.task.sleep(BUY_CONFIRM_INTERVAL)
        self.task.log_warning(
            f"买：购买全部收藏确认OCR超时，OCR={last_text or '-'}。"
        )
        return False
