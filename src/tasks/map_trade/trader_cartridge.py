from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher
from time import monotonic

import numpy as np

from src.interaction.BD2Interaction import retry_unsent_step
from src.tasks.map_trade.data import (
    SHOP_CARTRIDGE_BRIGHTNESS,
    SHOP_CARTRIDGE_PAGE_INDEX,
    SHOP_CARTRIDGE_PAGES,
    SHOP_CARTRIDGE_ROW_INDEX,
    SHOP_CHARACTER_EVENT_IDS,
    SHOP_EVENT_CHARACTER_NUMBERS,
    SHOP_FAVORITE_POINTS,
    SHOP_PURCHASE_REFERENCES,
    ShopCartridgePage,
    shop_purchase_reference,
)
from src.tasks.map_trade.models import (
    MatchResult,
    TemplateSpec,
)
from src.tasks.map_trade.trader_constants import (
    BUY_ALL_FAVORITES_KEYWORD,
    SHOP_CARTRIDGE_CANDIDATE_SCORE,
    SHOP_CARTRIDGE_CATEGORY_PATTERN,
    SHOP_CARTRIDGE_CATEGORY_PREFIX,
    SHOP_CARTRIDGE_CONFIRM_SCORE,
    SHOP_CARTRIDGE_FALLBACK_NAME_MARGIN,
    SHOP_CARTRIDGE_MIN_MARGIN,
    SHOP_CARTRIDGE_NAME_MIN_SIMILARITY,
    SHOP_CARTRIDGE_OCR_MIN_CONFIDENCE,
    SHOP_CARTRIDGE_OCR_RELATIVE_ROI,
    SHOP_CARTRIDGE_OCR_ROW_LINK_RADIUS,
    SHOP_CARTRIDGE_RECOGNITION_REGION,
    SHOP_CARTRIDGE_ROW_CLUSTER_RADIUS,
    SHOP_CARTRIDGE_SCALE_RATIOS,
    SHOP_CARTRIDGE_SCROLL_POINT,
    SHOP_DOWN_SCROLL_INTERVAL,
    SHOP_FIRST_PAGE_MAX_UP_SCROLLS,
    SHOP_LIST_TOP_EXTRA_UP_SCROLLS,
    SHOP_UP_SCROLL_RECOGNITION_INTERVAL,
    STAR_ADD_TOAST_KEYWORD,
    STAR_PIXEL_THRESHOLD,
    STAR_POST_CLICK_DELAY,
    STAR_REMOVE_TOAST_KEYWORD,
    STAR_ROI_HALF_SIZE_X,
    STAR_ROI_HALF_SIZE_Y,
    STAR_TEMPLATE_FILE,
    STAR_TEMPLATE_THRESHOLD,
    STAR_VERIFY_ATTEMPTS,
    STAR_VERIFY_INTERVAL,
    STAR_YELLOW_PIXEL_THRESHOLD,
    ShopCartridgeDetection,
    ShopCartridgeOcrRow,
    ShopCartridgeOcrText,
    ShopCartridgeTemplateCandidate,
)
from src.tasks.map_trade.vision import normalize_text
from src.utils.calibration import FHD_1080

# 点击商店卡带后等待其变为选中态的窗口与轮询间隔。
SHOP_CARTRIDGE_SELECT_CONFIRM_TIMEOUT = 4.0
SHOP_CARTRIDGE_SELECT_POLL_INTERVAL = 0.25


class ShopCartridgeNavigationMixin:
    def rebuild_favorites(self) -> bool:
        if not self._reset_shop_to_first_page():
            return False

        for page in SHOP_CARTRIDGE_PAGES:
            if page.scroll_down_from_previous:
                self._scroll_shop_cartridges(
                    scroll_amount=-1,
                    count=page.scroll_down_from_previous,
                    interval=SHOP_DOWN_SCROLL_INTERVAL,
                    after_sleep=0.5,
                )
            if not self._show_shop_page(page):
                labels = "、".join(
                    SHOP_PURCHASE_REFERENCES[value].label
                    for value in page.confirmation_shop_ids
                )
                self.task.log_warning(
                    f"买：向下滚动后未确认第{page.page_number}页边界卡带：{labels}。"
                )
                return False

            for shop_id in page.shop_ids:
                reference = SHOP_PURCHASE_REFERENCES[shop_id]
                if self.progress.favorite_card_complete(shop_id):
                    self.task.log_info(f"买：{reference.label}已有本次完成记录，跳过。")
                    continue
                if not self._select_purchase_cartridge(shop_id):
                    self.task.log_warning(f"买：未能选择{reference.label}。")
                    return False
                if not self._align_favorite_slots(shop_id):
                    self.task.log_warning(f"买：{reference.label}收藏位置核对失败。")
                    return False
                self.progress.mark_favorite_card(shop_id)
                self._status("收藏重建进度", f"{reference.label} 已完成")

        self.progress.mark_favorites_built()
        self.task.log_info("买：31张商品卡带的收藏位置已全部核对完成。")
        return True

    def _show_shop_page(self, page: ShopCartridgePage, *, phase: str = "买") -> bool:
        """确认目标页边界卡带；落点偏差时按 OCR 实测顶部行号修正一次再确认。"""
        if self._wait_for_shop_page(page.confirmation_shop_ids):
            return True
        frame = self.vision.capture()
        top_row_index = self._shop_list_top_row_index(frame)
        if top_row_index is None:
            return False
        delta = SHOP_CARTRIDGE_ROW_INDEX[page.shop_ids[0]] - top_row_index
        if delta != 0:
            self.task.log_info(
                f"{phase}：第{page.page_number}页落点偏差，按OCR顶部行号修正{delta:+d}格。"
            )
            self._scroll_shop_cartridges(
                scroll_amount=-1 if delta > 0 else 1,
                count=abs(delta),
                interval=0.0,
                after_sleep=SHOP_UP_SCROLL_RECOGNITION_INTERVAL,
            )
        return self._wait_for_shop_page(page.confirmation_shop_ids)

    def _reset_shop_to_first_page(self) -> bool:
        for attempt in range(SHOP_FIRST_PAGE_MAX_UP_SCROLLS + 1):
            frame = self.vision.capture()
            if self._cartridge_visible("S1", frame):
                self._status("商品卡带页", "第1页")
                return True
            if attempt >= SHOP_FIRST_PAGE_MAX_UP_SCROLLS:
                break
            self._scroll_shop_cartridges(
                scroll_amount=1,
                count=1,
                interval=0.0,
                after_sleep=SHOP_UP_SCROLL_RECOGNITION_INTERVAL,
            )
        self.task.log_warning("买：向上逐格滚动后仍未识别到剧情游戏卡1。")
        return False

    def _shop_list_top_row_index(self, frame: np.ndarray) -> int | None:
        """返回当前可见区域最上面一张卡带的全局行号（OCR 估算，一格滚轮约一行）。"""
        for row in self._shop_cartridge_ocr_rows(frame):
            position = SHOP_CARTRIDGE_ROW_INDEX.get(row.shop_id)
            if position is not None:
                return position
        return None

    def _ensure_sell_list_at_top(self) -> bool:
        """出售会话起点定位到第 1 页：先认 S1，不在则 OCR 估算位置快速上滚。"""
        for _attempt in range(3):
            frame = self.vision.capture()
            if self._cartridge_visible("S1", frame):
                self._status("商品卡带页", "第1页")
                self._sell_cartridge_page = 0
                return True
            top_row_index = self._shop_list_top_row_index(frame)
            if top_row_index is None:
                break
            self._scroll_shop_cartridges(
                scroll_amount=1,
                count=min(
                    top_row_index + SHOP_LIST_TOP_EXTRA_UP_SCROLLS,
                    SHOP_FIRST_PAGE_MAX_UP_SCROLLS,
                ),
                interval=0.0,
                after_sleep=SHOP_UP_SCROLL_RECOGNITION_INTERVAL,
            )
        # OCR 估算失败时的兜底：逐格上滚认 S1。
        if self._reset_shop_to_first_page():
            self._sell_cartridge_page = 0
            return True
        return False

    def _select_shop_cartridge_downward(self, shop_id: str) -> bool:
        """出售会话内单调向下选卡带：按目标页与当前页的差值一口气下滚。"""
        if self._cartridge_visible(shop_id, self.vision.capture()):
            # Seeing the target does not establish the viewport's boundary rows.
            self._sell_cartridge_page = None
            return self._select_purchase_cartridge(shop_id)
        if self._sell_cartridge_page is None:
            if not self._ensure_sell_list_at_top():
                return False
        target = SHOP_CARTRIDGE_PAGE_INDEX[shop_id]
        if target < self._sell_cartridge_page:
            # 目标在当前位置上方（如价表顺序异常）：重新定位到顶部再向下。
            if not self._ensure_sell_list_at_top():
                # 定位失败时列表位置不可信，作废会话页号避免后续条目
                # 从错误基准起算滚动距离。
                self._sell_cartridge_page = None
                return False
        current = self._sell_cartridge_page
        if target > current:
            steps = sum(
                page.scroll_down_from_previous
                for page in SHOP_CARTRIDGE_PAGES[current + 1 : target + 1]
            )
            self._scroll_shop_cartridges(
                scroll_amount=-1,
                count=steps,
                interval=0.0,
                after_sleep=0.5,
            )
        page = SHOP_CARTRIDGE_PAGES[target]
        if not self._show_shop_page(page, phase="卖"):
            # 页号已失真，强制下次重新定位，不能沿用本次滚动距离。
            self._sell_cartridge_page = None
            if self._cartridge_visible(shop_id, self.vision.capture()):
                return self._select_purchase_cartridge(shop_id)
            labels = "、".join(
                SHOP_PURCHASE_REFERENCES[value].label
                for value in page.confirmation_shop_ids
            )
            self.task.log_warning(
                f"卖：向下滚动后未确认第{page.page_number}页边界卡带：{labels}。"
            )
            return False
        self._sell_cartridge_page = target
        return self._select_purchase_cartridge(shop_id)

    def _scroll_shop_cartridges(
        self,
        scroll_amount: int,
        count: int,
        interval: float,
        after_sleep: float,
    ) -> None:
        self.task.scroll_client(
            SHOP_CARTRIDGE_SCROLL_POINT,
            scroll_amount,
            count=count,
            interval=interval,
            after_sleep=after_sleep,
        )

    def _wait_for_shop_page(
        self,
        confirmation_shop_ids: tuple[str, ...],
        timeout: float = 4.0,
        interval: float = 0.25,
    ) -> bool:
        end_at = monotonic() + max(0.0, timeout)
        while monotonic() <= end_at:
            frame = self.vision.capture()
            confirmed = self._confirmed_shop_cartridge_detections(frame)
            if all(shop_id in confirmed for shop_id in confirmation_shop_ids):
                self._status("商品卡带页确认", "、".join(confirmation_shop_ids))
                return True
            self.task.sleep(interval)
        return False

    def _cartridge_spec(self, shop_id: str) -> TemplateSpec:
        return self._cartridge_specs(shop_id)[0]

    def _cartridge_specs(self, shop_id: str) -> tuple[TemplateSpec, ...]:
        """Build every calibrated visual variant for a cartridge.

        S1 has both selected/normal and dimmed/unselected crops.  Keeping the
        first spec as the public/default spec preserves the selected-state
        brightness check while allowing competition to match either state.
        """
        reference = SHOP_PURCHASE_REFERENCES[shop_id]
        return tuple(
            TemplateSpec(
                name=reference.label,
                file_name=file_name,
                threshold=SHOP_CARTRIDGE_CONFIRM_SCORE,
                relative_roi=SHOP_CARTRIDGE_RECOGNITION_REGION,
                scale_ratios=SHOP_CARTRIDGE_SCALE_RATIOS,
            )
            for file_name in reference.cartridge_templates
        )

    @staticmethod
    def _shop_cartridge_chapter_name(shop_id: str) -> str:
        label = SHOP_PURCHASE_REFERENCES[shop_id].label
        return label.split(" ", 1)[1] if " " in label else ""

    @staticmethod
    def _shop_cartridge_text_similarity(actual: str, expected: str) -> float:
        actual_normalized = normalize_text(actual)
        expected_normalized = normalize_text(expected)
        if not actual_normalized or not expected_normalized:
            return 0.0
        return SequenceMatcher(None, actual_normalized, expected_normalized).ratio()

    @staticmethod
    def _shop_cartridge_ocr_confidence(box) -> float:
        raw = getattr(box, "confidence", getattr(box, "score", 0.0))
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return 0.0
        if value > 1.0:
            value /= 100.0
        return max(0.0, min(1.0, value))

    @classmethod
    def _resolve_unmapped_character_event_row(
        cls,
        chapter_candidates: list[ShopCartridgeOcrText],
    ) -> tuple[str, ShopCartridgeOcrText, float] | None:
        """Resolve an unmapped ``角色游戏卡 N`` row to E1/E2/E3/E5/E7 by unique chapter name."""
        if not chapter_candidates:
            return None
        scored: list[tuple[float, float, str, ShopCartridgeOcrText]] = []
        for candidate_id in SHOP_EVENT_CHARACTER_NUMBERS:
            expected_name = cls._shop_cartridge_chapter_name(candidate_id)
            chapter = max(
                chapter_candidates,
                key=lambda value: (
                    cls._shop_cartridge_text_similarity(value.text, expected_name),
                    value.confidence,
                ),
            )
            similarity = cls._shop_cartridge_text_similarity(chapter.text, expected_name)
            scored.append((similarity, chapter.confidence, candidate_id, chapter))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_similarity, _, best_shop_id, best_chapter = scored[0]
        second_similarity = scored[1][0] if len(scored) > 1 else 0.0
        if (
            best_similarity >= SHOP_CARTRIDGE_NAME_MIN_SIMILARITY
            and best_similarity - second_similarity >= SHOP_CARTRIDGE_FALLBACK_NAME_MARGIN
        ):
            return best_shop_id, best_chapter, best_similarity
        return None

    def _shop_cartridge_ocr_rows(
        self,
        frame: np.ndarray,
    ) -> tuple[ShopCartridgeOcrRow, ...]:
        height, width = frame.shape[:2]
        scale_x = width / FHD_1080.width
        scale_y = height / FHD_1080.height
        texts: list[ShopCartridgeOcrText] = []
        for box in self.vision.ocr_boxes(
            frame,
            "商品卡带竞争",
            relative_roi=SHOP_CARTRIDGE_OCR_RELATIVE_ROI,
        ):
            try:
                x = float(box.x)
                y = float(box.y)
                box_width = float(box.width)
                box_height = float(box.height)
            except (AttributeError, TypeError, ValueError):
                continue
            texts.append(
                ShopCartridgeOcrText(
                    text=str(getattr(box, "name", "")),
                    confidence=self._shop_cartridge_ocr_confidence(box),
                    center=(x + box_width / 2, y + box_height / 2),
                )
            )

        rows: list[ShopCartridgeOcrRow] = []
        for category in texts:
            match = SHOP_CARTRIDGE_CATEGORY_PATTERN.search(
                normalize_text(category.text)
            )
            if match is None:
                continue
            prefix = SHOP_CARTRIDGE_CATEGORY_PREFIX[match.group(1)]
            raw_shop_id = f"{prefix}{int(match.group(2))}"
            shop_id = SHOP_CHARACTER_EVENT_IDS.get(raw_shop_id, raw_shop_id)
            chapter_candidates = [
                value
                for value in texts
                if 8 * scale_y
                <= value.center[1] - category.center[1]
                <= 45 * scale_y
                and abs(value.center[0] - category.center[0]) <= 80 * scale_x
                and SHOP_CARTRIDGE_CATEGORY_PATTERN.search(
                    normalize_text(value.text)
                )
                is None
            ]
            if shop_id not in SHOP_PURCHASE_REFERENCES:
                if prefix != "R":
                    continue
                resolved = self._resolve_unmapped_character_event_row(
                    chapter_candidates
                )
                if resolved is None:
                    continue
                shop_id, chapter, name_similarity = resolved
                rows.append(
                    ShopCartridgeOcrRow(
                        shop_id=shop_id,
                        category=category,
                        chapter=chapter,
                        name_similarity=name_similarity,
                    )
                )
                continue
            expected_name = self._shop_cartridge_chapter_name(shop_id)
            chapter = max(
                chapter_candidates,
                key=lambda value: (
                    self._shop_cartridge_text_similarity(value.text, expected_name),
                    value.confidence,
                ),
                default=None,
            )
            rows.append(
                ShopCartridgeOcrRow(
                    shop_id=shop_id,
                    category=category,
                    chapter=chapter,
                    name_similarity=(
                        self._shop_cartridge_text_similarity(
                            chapter.text,
                            expected_name,
                        )
                        if chapter is not None
                        else 0.0
                    ),
                )
            )
        return tuple(sorted(rows, key=lambda value: value.category.center[1]))

    def _shop_cartridge_template_candidates(
        self,
        frame: np.ndarray,
    ) -> tuple[ShopCartridgeTemplateCandidate, ...]:
        height, width = frame.shape[:2]
        peak_radius = max(5, round(20 * min(width / FHD_1080.width, height / FHD_1080.height)))
        candidates: list[ShopCartridgeTemplateCandidate] = []
        for shop_id in SHOP_PURCHASE_REFERENCES:
            for spec in self._cartridge_specs(shop_id):
                matches = self.vision.match_all(
                    frame,
                    spec,
                    minimum_score=SHOP_CARTRIDGE_CANDIDATE_SCORE,
                    peak_radius=peak_radius,
                    max_results=30,
                )
                candidates.extend(
                    ShopCartridgeTemplateCandidate(shop_id, result)
                    for result in matches
                )
        return tuple(candidates)

    def _shop_cartridge_competition(
        self,
        frame: np.ndarray,
    ) -> tuple[ShopCartridgeDetection, ...]:
        height = frame.shape[0]
        cluster_radius = max(
            5,
            round(SHOP_CARTRIDGE_ROW_CLUSTER_RADIUS * height / FHD_1080.height),
        )
        ocr_link_radius = max(
            5,
            round(SHOP_CARTRIDGE_OCR_ROW_LINK_RADIUS * height / FHD_1080.height),
        )
        ocr_rows = self._shop_cartridge_ocr_rows(frame)
        clusters: list[list[ShopCartridgeTemplateCandidate]] = []
        for candidate in sorted(
            self._shop_cartridge_template_candidates(frame),
            key=lambda value: value.result.score,
            reverse=True,
        ):
            for cluster in clusters:
                if (
                    abs(candidate.result.center[1] - cluster[0].result.center[1])
                    <= cluster_radius
                ):
                    cluster.append(candidate)
                    break
            else:
                clusters.append([candidate])

        detections: list[ShopCartridgeDetection] = []
        for cluster in clusters:
            best_by_shop: dict[str, ShopCartridgeTemplateCandidate] = {}
            for candidate in cluster:
                current = best_by_shop.get(candidate.shop_id)
                if current is None or candidate.result.score > current.result.score:
                    best_by_shop[candidate.shop_id] = candidate
            ranked = sorted(
                best_by_shop.values(),
                key=lambda value: value.result.score,
                reverse=True,
            )
            if not ranked or ranked[0].result.score < SHOP_CARTRIDGE_CONFIRM_SCORE:
                continue
            nearest_ocr = min(
                ocr_rows,
                key=lambda value: abs(
                    value.category.center[1] - ranked[0].result.center[1]
                ),
                default=None,
            )
            if nearest_ocr is not None and (
                abs(nearest_ocr.category.center[1] - ranked[0].result.center[1])
                > ocr_link_radius
            ):
                nearest_ocr = None
            detections.append(
                ShopCartridgeDetection(
                    best=ranked[0],
                    runner_up=ranked[1] if len(ranked) > 1 else None,
                    ocr=nearest_ocr,
                )
            )
        return tuple(
            sorted(detections, key=lambda value: value.best.result.center[1])
        )

    def _shop_cartridge_detection_passes(
        self,
        detection: ShopCartridgeDetection,
    ) -> bool:
        ocr = detection.ocr
        return (
            self._cartridge_match_passes(
                detection.best.result,
                self._cartridge_spec(detection.best.shop_id),
            )
            and detection.margin >= SHOP_CARTRIDGE_MIN_MARGIN
            and ocr is not None
            and ocr.shop_id == detection.best.shop_id
            and ocr.category.confidence >= SHOP_CARTRIDGE_OCR_MIN_CONFIDENCE
            and ocr.name_similarity >= SHOP_CARTRIDGE_NAME_MIN_SIMILARITY
        )

    def _confirmed_shop_cartridge_detections(
        self,
        frame: np.ndarray,
    ) -> dict[str, ShopCartridgeDetection]:
        candidates: dict[str, list[ShopCartridgeDetection]] = {}
        for detection in self._shop_cartridge_competition(frame):
            runner = detection.runner_up.shop_id if detection.runner_up else "-"
            ocr_id = detection.ocr.shop_id if detection.ocr else "-"
            name_similarity = detection.ocr.name_similarity if detection.ocr else 0.0
            self._status(
                f"卡带竞争 {detection.best.shop_id}",
                (
                    f"match={detection.best.result.score:.3f}, runner={runner}, "
                    f"margin={detection.margin:.3f}, OCR={ocr_id}, "
                    f"name={name_similarity:.3f}"
                ),
            )
            if self._shop_cartridge_detection_passes(detection):
                candidates.setdefault(detection.best.shop_id, []).append(detection)

        confirmed: dict[str, ShopCartridgeDetection] = {}
        for shop_id, detections in candidates.items():
            if len(detections) == 1:
                confirmed[shop_id] = detections[0]
            else:
                self.task.log_warning(
                    f"买：卡带竞争结果中{shop_id}出现{len(detections)}个有效位置，拒绝猜测。"
                )
        return confirmed

    def _cartridge_visible(self, shop_id: str, frame: np.ndarray) -> bool:
        return shop_id in self._confirmed_shop_cartridge_detections(frame)

    def _cartridge_match_passes(
        self,
        result: MatchResult,
        spec: TemplateSpec,
    ) -> bool:
        # Cartridge crops are tightly calibrated local references.  Keep their
        # dedicated floor even when the task-wide threshold is configured lower,
        # otherwise a cartridge that is only partly visible at a page edge can be
        # mistaken for a complete row entry.
        return result.score >= max(spec.threshold, self.vision.threshold_for(spec))

    def _wait_for_cartridge_match(
        self,
        shop_id: str,
        timeout: float = 3.0,
        interval: float = 0.25,
    ) -> tuple[np.ndarray, TemplateSpec, MatchResult] | None:
        end_at = monotonic() + max(0.0, timeout)
        while monotonic() <= end_at:
            frame = self.vision.capture()
            detection = self._confirmed_shop_cartridge_detections(frame).get(shop_id)
            if detection is not None:
                return frame, self._cartridge_spec(shop_id), detection.best.result
            self.task.sleep(interval)
        return None

    def _select_purchase_cartridge(self, shop_id: str) -> bool:
        def select():
            found = self._wait_for_cartridge_match(shop_id)
            if found is None:
                return None
            frame, _, result = found
            self.vision.click_client(result.center, frame.shape, after_sleep=0.5)
            return found

        # 点击可能被游戏吞掉；确认窗耗尽后重新定位一次。
        for _ in range(2):
            found = retry_unsent_step(self.task, select)
            if found is None:
                continue
            end_at = monotonic() + SHOP_CARTRIDGE_SELECT_CONFIRM_TIMEOUT
            while monotonic() <= end_at:
                if self._purchase_card_selected(self.vision.capture(), shop_id):
                    return True
                self.task.sleep(SHOP_CARTRIDGE_SELECT_POLL_INTERVAL)
        return False

    def _purchase_card_selected(self, frame, shop_id: str) -> bool:
        selected = self._confirmed_shop_cartridge_detections(frame).get(shop_id)
        if selected is None:
            return False
        dimmed = SHOP_PURCHASE_REFERENCES[shop_id].dimmed_primary_template
        brightness = self.vision.template_brightness_ratio(
            frame,
            self._cartridge_spec(shop_id),
            selected.best.result,
            minimum_template_gray=SHOP_CARTRIDGE_BRIGHTNESS.foreground_min_gray,
        )
        ratio = SHOP_CARTRIDGE_BRIGHTNESS.normalized_ratio(brightness, dimmed_template=dimmed)
        self._status(f"卡带亮度 {shop_id}", f"{ratio:.3f}")
        return SHOP_CARTRIDGE_BRIGHTNESS.is_selected(brightness, dimmed_template=dimmed)

    def _favorite_labels(self, frame) -> set[str]:
        return {
            normalize_text(self.vision.simplify(box.name))
            for box in self.vision.ocr_boxes(frame, "购买页与收藏提示")
        }

    def _favorite_product(self, frame, center) -> str:
        height, width = frame.shape[:2]
        x, y = center[0] / width, center[1] / height
        boxes = self.vision.ocr_boxes(
            frame,
            "星标右侧商品名",
            relative_roi=(x + 0.010, y - 0.021, x + 0.114, y + 0.017),
            target_height=0,
            ocr_scale=3,
            minimum_threshold=0.55,
        )
        return normalize_text(self.vision.simplify(boxes[0].name)) if len(boxes) == 1 else ""

    def _inspect_favorite_slot(
        self,
        frame: np.ndarray,
        slot: int,
        point: tuple[float, float],
        *,
        skip_if_absent: bool,
        expected: str | None = None,
    ) -> tuple[str | None, tuple[int, int] | None, str]:
        state, center = self._star_state(frame, slot, point, expected_yellow=True)
        if skip_if_absent and state in (None, "gray"):
            return state, center, ""
        if expected is not None and state != expected:
            return state, center, ""
        product = self._favorite_product(frame, center) if center is not None else ""
        return state, center, product

    def _align_favorite_slots(self, shop_id: str) -> bool:
        targets = SHOP_PURCHASE_REFERENCES[shop_id].favorite_slots
        products = {}
        frame = self.vision.capture()
        for slot, point in SHOP_FAVORITE_POINTS.items():
            expected = "yellow" if slot in targets else "gray"
            state, center, product = self._inspect_favorite_slot(
                frame, slot, point, skip_if_absent=slot not in targets,
            )
            if state in (None, "gray") and slot not in targets:
                continue
            if center is None or not product:
                self.task.log_warning(f"买：{shop_id} #{slot} 星标或商品不明确。")
                return False
            products[slot] = product
            if state != expected and not self._align_single_favorite_slot(
                shop_id, slot, product, expected
            ):
                self.task.log_warning(f"买：{shop_id} #{slot} {product} 收藏状态未确认。")
                return False

        # 提示可能残留。完成记录只能依据同一张新帧上的实际星色与商品。
        frame = self.vision.capture()
        if not any(
            BUY_ALL_FAVORITES_KEYWORD in label for label in self._favorite_labels(frame)
        ) or not self._purchase_card_selected(frame, shop_id):
            return False
        for slot, point in SHOP_FAVORITE_POINTS.items():
            expected = "yellow" if slot in targets else "gray"
            state, _center, product = self._inspect_favorite_slot(
                frame, slot, point, skip_if_absent=slot not in products, expected=expected,
            )
            if slot not in products and state in (None, "gray"):
                continue
            if state != expected or product != products.get(slot):
                self.task.log_warning(f"买：{shop_id} #{slot} 最终商品或星色不符。")
                return False
        return True

    def _align_single_favorite_slot(self, shop_id, slot, product, expected) -> bool:
        point = SHOP_FAVORITE_POINTS[slot]

        def toggle():
            frame = self.vision.capture()
            before = self._favorite_labels(frame)
            state, center = self._star_state(frame, slot, point, expected_yellow=True)
            if (
                center is None
                or not any(BUY_ALL_FAVORITES_KEYWORD in label for label in before)
                or self._favorite_product(frame, center) != product
                or not self._purchase_card_selected(frame, shop_id)
            ):
                return False
            if state == expected:
                return True
            self.vision.click_client(center, frame.shape, after_sleep=STAR_POST_CLICK_DELAY)
            return before

        before = retry_unsent_step(self.task, toggle)
        if isinstance(before, bool):
            return before
        return self._wait_for_star_state(slot, point, expected, product, before)

    def _star_spec(self, slot: int, point: tuple[float, float]) -> TemplateSpec:
        half_x = STAR_ROI_HALF_SIZE_X / FHD_1080.width
        half_y = STAR_ROI_HALF_SIZE_Y / FHD_1080.height
        return TemplateSpec(
            name=f"星标#{slot}",
            file_name=STAR_TEMPLATE_FILE,
            threshold=STAR_TEMPLATE_THRESHOLD,
            green_mask=True,
            relative_roi=(
                max(0.0, point[0] - half_x),
                max(0.0, point[1] - half_y),
                min(1.0, point[0] + half_x),
                min(1.0, point[1] + half_y),
            ),
            scale_ratios=SHOP_CARTRIDGE_SCALE_RATIOS,
            min_pixel_score=STAR_PIXEL_THRESHOLD,
        )

    def _star_state(
        self,
        frame: np.ndarray,
        slot: int,
        point: tuple[float, float],
        *,
        expected_yellow: bool = False,
    ) -> tuple[str | None, tuple[int, int] | None]:
        spec = self._star_spec(slot, point)
        result = self.vision.match(frame, spec)
        self._status(
            f"星标#{slot}",
            f"match={result.score:.3f}, pixel={result.pixel_score:.3f}",
        )
        if not self.vision.passes(result, spec):
            if expected_yellow:
                fallback = replace(spec, min_pixel_score=STAR_YELLOW_PIXEL_THRESHOLD)
                candidate = self.vision.match(frame, fallback)
                if self.vision.passes(candidate, fallback) and self.vision.star_is_yellow(
                    frame, candidate
                ):
                    self._status(
                        f"星标#{slot}",
                        f"黄星复核: match={candidate.score:.3f}, pixel={candidate.pixel_score:.3f}",
                    )
                    result = candidate
                else:
                    return None, None
            else:
                return None, None
        x, y = result.center
        left, top, right, bottom = spec.relative_roi
        if not (left < x / frame.shape[1] < right and top < y / frame.shape[0] < bottom):
            return None, None
        return ("yellow" if self.vision.star_is_yellow(frame, result) else "gray"), result.center

    def _wait_for_star_state(
        self,
        slot: int,
        point: tuple[float, float],
        expected: str,
        product: str,
        before: set[str],
    ) -> bool:
        add, remove = (
            f"已将商品{product}{key}" for key in (STAR_ADD_TOAST_KEYWORD, STAR_REMOVE_TOAST_KEYWORD)
        )
        success, wrong = (add, remove) if expected == "yellow" else (remove, add)
        has_toast = False
        opposite_seen = False
        for attempt in range(STAR_VERIFY_ATTEMPTS):
            frame = self.vision.capture()
            state, center = self._star_state(
                frame, slot, point, expected_yellow=expected == "yellow"
            )
            if state == expected:
                return self._favorite_product(frame, center) == product
            opposite_seen |= state is not None
            if not opposite_seen:
                new = self._favorite_labels(frame) - before
                if wrong in new:
                    return False
                has_toast |= success in new
            if attempt + 1 < STAR_VERIFY_ATTEMPTS:
                self.task.sleep(STAR_VERIFY_INTERVAL)
        return has_toast and not opposite_seen

    def select_shop_tab(self, shop: str) -> bool:
        try:
            reference = shop_purchase_reference(shop)
        except KeyError:
            self.task.log_warning(f"卖：价表商店没有本地商品卡带映射：{shop}。")
            return False
        return retry_unsent_step(
            self.task, self._select_shop_cartridge_downward, reference.shop_id,
        )

    def refresh_shop_cartridge(self, shop: str) -> bool:
        """切到相邻可见卡带再切回当前卡带，促使游戏重新请求/渲染完整商品列表。"""
        try:
            reference = shop_purchase_reference(shop)
            target_shop_id = reference.shop_id
        except KeyError:
            target_shop_id = shop

        frame = self.vision.capture()
        detections = self._confirmed_shop_cartridge_detections(frame)
        if not detections:
            return False

        visible_ids = list(detections.keys())
        neighbor_id = None
        if target_shop_id in visible_ids:
            idx = visible_ids.index(target_shop_id)
            if idx > 0:
                neighbor_id = visible_ids[idx - 1]
            elif idx + 1 < len(visible_ids):
                neighbor_id = visible_ids[idx + 1]
        if neighbor_id is None:
            for sid in visible_ids:
                if sid != target_shop_id:
                    neighbor_id = sid
                    break

        if neighbor_id is None:
            self.task.log_info(f"卖：卡带{shop}刷新未找到相邻卡带，跳过切换。")
            return False

        self.task.log_info(
            f"卖：临时切换至相邻卡带{neighbor_id}以刷新{target_shop_id}商品列表。"
        )
        if not self._select_purchase_cartridge(neighbor_id):
            return False
        self.task.sleep(0.5)
        if not self._select_purchase_cartridge(target_shop_id):
            return False
        self.task.sleep(0.5)
        return True
