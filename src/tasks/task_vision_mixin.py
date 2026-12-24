"""Shared vision state and template/OCR helpers for daily-style tasks."""

from __future__ import annotations

from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.tasks.map_trade.models import MatchResult, TemplateSpec
from src.utils import task_vision
from src.utils.calibration import FHD_1080, HD_720
from src.utils.image_utils import to_gray
from src.utils.ocr_utils import keyword_match_count, normalize_ocr_text

REFERENCE_WIDTH = FHD_1080.width
REFERENCE_HEIGHT = FHD_1080.height
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = PROJECT_ROOT / "recognition-assets" / "template-assets"

LOADING_TEMPLATE = TemplateSpec(
    name="ui_loading_black",
    file_name="image/UI_loading_black.png",
    threshold_key="加载页面阈值",
    default_threshold=0.72,
)
MATCH_OOM_PAUSE_SECONDS = 2.0


class TaskVisionMixin:
    match_min_size: int = 8
    ocr_threshold_key: str = "日常 OCR 阈值"
    ocr_error_key: str | None = None

    def _init_vision_state(self) -> None:
        self._templates: dict[str, np.ndarray] = {}
        self._missing_template_names: set[str] = set()
        self._match_error_names: set[str] = set()
        self._match_pause_until = 0.0

    _normalize_text = staticmethod(normalize_ocr_text)
    _to_gray = staticmethod(to_gray)

    def _status_set(self, key: str, value) -> None:
        try:
            self.info_set(key, value)
        except AttributeError:
            pass

    def _click_reference(self, x: int, y: int, after_sleep: float = 0.0):
        self.operate_click(
            max(0.0, min(1.0, x / REFERENCE_WIDTH)),
            max(0.0, min(1.0, y / REFERENCE_HEIGHT)),
            after_sleep=after_sleep,
        )

    def _probe_template_or_ocr_frame(
        self,
        frame,
        *,
        task_name: str | None,
        spec: TemplateSpec,
        keywords: list[str],
        name: str,
        reject_template_on_home: bool = False,
    ) -> tuple[bool, str]:
        result = self._match(frame, spec)
        text = self._ocr_text(frame, name=name)
        self.info_set(f"{name} 模板", f"{result.score:.3f}")
        if (
            reject_template_on_home
            and self._passes(result, spec)
            and self._frame_confirms_home(frame, name)
        ):
            # BUG-20260901-02：金色签到弹窗模板在主页/切页帧打出 0.771 误越过 0.76 阈值；
            # 确认主页三信号的帧不算命中。
            self.info_set(f"{name} 模板", f"{result.score:.3f} 主页帧误命中，忽略")
            prefix = f"{task_name}：" if task_name else ""
            self.log_info(
                f"{prefix}{spec.name} 模板在主页帧误命中（{result.score:.3f}），"
                "忽略并继续等待。"
            )
            return False, text
        matched = self._passes(result, spec) or self._keyword_match_count(text, keywords) >= 1
        return matched, text

    def _wait_loading_or_template(
        self,
        task_name: str,
        spec: TemplateSpec,
        name: str,
        interval: float = 0.35,
    ) -> tuple[str, bool]:
        """Wait until either the target template or the loading screen appears.

        @param task_name Task label used for status keys and logs.
        @param spec Target template specification.
        @param name Info key used to report the match score.
        @param interval Poll interval in seconds.
        @returns Tuple of ``(state, matched)`` where state is target/loading/stuck/none.
        """
        end_at = monotonic() + float(self.config.get("loading 出现等待秒数", 6.0))
        while monotonic() <= end_at:
            frame = self.capture_frame()
            result = self._match(frame, spec)
            self.info_set(name, f"{result.score:.3f}")
            if self._passes(result, spec):
                return "target", True

            loading = self._match(frame, LOADING_TEMPLATE)
            self.info_set(f"{task_name}_loading_appear", f"{loading.score:.3f}")
            if self._passes(loading, LOADING_TEMPLATE):
                return self._wait_loading_gone_or_template(
                    task_name,
                    spec,
                    name,
                    interval=interval,
                )
            self.sleep(interval)

        return "none", False

    def _wait_loading_gone_or_template(
        self,
        task_name: str,
        spec: TemplateSpec,
        name: str,
        interval: float = 0.35,
    ) -> tuple[str, bool]:
        end_at = monotonic() + float(self.config.get("loading 消失等待秒数", 35.0))
        while monotonic() <= end_at:
            frame = self.capture_frame()
            result = self._match(frame, spec)
            self.info_set(name, f"{result.score:.3f}")
            if self._passes(result, spec):
                return "target", True

            loading = self._match(frame, LOADING_TEMPLATE)
            self.info_set(f"{task_name}_loading_gone", f"{loading.score:.3f}")
            if not self._passes(loading, LOADING_TEMPLATE):
                return "loading", False
            self.sleep(interval)

        self.log_info(f"{task_name}：UI_loading_black.png 未在限定时间内消失。")
        return "stuck", False

    def _wait_loading_or_template_or_ocr(
        self,
        task_name: str,
        spec: TemplateSpec,
        keywords: list[str],
        name: str,
        interval: float = 0.5,
        reject_template_on_home: bool = False,
    ) -> tuple[str, bool, str]:
        end_at = monotonic() + float(self.config.get("loading 出现等待秒数", 6.0))
        last_text = ""
        while monotonic() <= end_at:
            frame = self.capture_frame()
            matched, last_text = self._probe_template_or_ocr_frame(
                frame,
                task_name=task_name,
                spec=spec,
                keywords=keywords,
                name=name,
                reject_template_on_home=reject_template_on_home,
            )
            if matched:
                return "target", True, last_text

            loading = self._match(frame, LOADING_TEMPLATE)
            self.info_set(f"{task_name}_loading_appear", f"{loading.score:.3f}")
            if self._passes(loading, LOADING_TEMPLATE):
                return self._wait_loading_gone_or_template_or_ocr(
                    task_name,
                    spec,
                    keywords,
                    name,
                    last_text=last_text,
                    interval=interval,
                    reject_template_on_home=reject_template_on_home,
                )
            self.sleep(interval)

        return "none", False, last_text

    def _wait_loading_gone_or_template_or_ocr(
        self,
        task_name: str,
        spec: TemplateSpec,
        keywords: list[str],
        name: str,
        last_text: str = "",
        interval: float = 0.5,
        reject_template_on_home: bool = False,
    ) -> tuple[str, bool, str]:
        end_at = monotonic() + float(self.config.get("loading 消失等待秒数", 35.0))
        while monotonic() <= end_at:
            frame = self.capture_frame()
            matched, last_text = self._probe_template_or_ocr_frame(
                frame,
                task_name=task_name,
                spec=spec,
                keywords=keywords,
                name=name,
                reject_template_on_home=reject_template_on_home,
            )
            if matched:
                return "target", True, last_text

            loading = self._match(frame, LOADING_TEMPLATE)
            self.info_set(f"{task_name}_loading_gone", f"{loading.score:.3f}")
            if not self._passes(loading, LOADING_TEMPLATE):
                return "loading", False, last_text
            self.sleep(interval)

        self.log_info(f"{task_name}：UI_loading_black.png 未在限定时间内消失。")
        return "stuck", False, last_text

    def _wait_for_template(
        self,
        spec: TemplateSpec,
        timeout: float,
        name: str,
        interval: float = 0.35,
    ) -> bool:
        """Poll frames until the specified template passes its match criteria.

        @param spec Template specification to match.
        @param timeout Maximum wait duration in seconds.
        @param name Info key used to report the match score.
        @param interval Poll interval in seconds.
        @returns True if matched before timeout, False otherwise.
        """
        end_at = monotonic() + max(0.0, timeout)
        last_score = -1.0
        while monotonic() <= end_at:
            frame = self.capture_frame()
            result = self._match(frame, spec)
            last_score = result.score
            self.info_set(name, f"{result.score:.3f}")
            if self._passes(result, spec):
                return True
            self.sleep(interval)

        self.info_set(name, f"{last_score:.3f}")
        return False

    def _wait_for_template_or_ocr(
        self,
        spec: TemplateSpec,
        keywords: list[str],
        timeout: float,
        name: str,
        interval: float = 0.5,
        reject_template_on_home: bool = False,
    ) -> tuple[bool, str]:
        """Poll frames until either the template matches or an OCR keyword hits.

        @param spec Template specification to match.
        @param keywords OCR keywords accepted as an alternative match.
        @param timeout Maximum wait duration in seconds.
        @param name Info key and OCR label name.
        @param interval Poll interval in seconds.
        @param reject_template_on_home Ignore template hits on confirmed home frames.
        @returns Tuple of ``(matched, last_ocr_text)``.
        """
        end_at = monotonic() + max(0.0, timeout)
        last_text = ""
        while monotonic() <= end_at:
            frame = self.capture_frame()
            matched, last_text = self._probe_template_or_ocr_frame(
                frame,
                task_name=None,
                spec=spec,
                keywords=keywords,
                name=name,
                reject_template_on_home=reject_template_on_home,
            )
            if matched:
                return True, last_text
            self.sleep(interval)
        return False, last_text

    def _wait_for_ocr_keywords(
        self,
        keywords: list[str],
        timeout: float,
        minimum_matches: int,
        name: str,
        interval: float = 0.5,
    ) -> tuple[bool, str]:
        """Poll frames until enough OCR keywords are detected on one frame.

        @param keywords OCR keywords to count.
        @param timeout Maximum wait duration in seconds.
        @param minimum_matches Minimum keyword hits required to succeed.
        @param name Info key and OCR label name.
        @param interval Poll interval in seconds.
        @returns Tuple of ``(matched, last_ocr_text)``.
        """
        end_at = monotonic() + max(0.0, timeout)
        last_text = ""
        while monotonic() <= end_at:
            frame = self.capture_frame()
            text = self._ocr_text(frame, name=name)
            last_text = text
            count = self._keyword_match_count(text, keywords)
            self.info_set(f"{name} 关键字", f"{count}/{len(keywords)}")
            if count >= minimum_matches:
                return True, text
            self.sleep(interval)
        return False, last_text

    @staticmethod
    def _empty_match() -> MatchResult:
        return MatchResult(-1.0, (0, 0), (0, 0))

    def _match_best(
        self,
        frame,
        specs: tuple[TemplateSpec, ...],
    ) -> tuple[MatchResult, TemplateSpec]:
        best = self._empty_match()
        best_spec = specs[0]
        for spec in specs:
            result = self._match(frame, spec)
            if result.score > best.score:
                best = result
                best_spec = spec
        return best, best_spec

    def _match(self, frame, spec: TemplateSpec) -> MatchResult:
        """Match a template against ``frame`` with OOM pause and missing-asset guards.

        @param frame Source image frame.
        @param spec Template specification to evaluate.
        @returns ``MatchResult`` (empty sentinel when paused or on error).
        """
        empty = self._empty_match()
        if monotonic() < getattr(self, "_match_pause_until", 0.0):
            return empty

        try:
            return task_vision.match_template(
                frame,
                spec,
                getattr(self, "config", {}),
                TEMPLATE_DIR,
                cache=getattr(self, "_templates", None),
                min_size=int(getattr(self, "match_min_size", 8)),
                loader=lambda _template_dir, spec: (
                    self._load_template(spec),
                    self._load_template_mask(spec),
                ),
            )
        except RuntimeError as exc:
            missing = getattr(self, "_missing_template_names", None)
            if missing is None:
                missing = set()
                self._missing_template_names = missing
            if spec.name not in missing:
                missing.add(spec.name)
                self.log_warning(str(exc), notify=True)
            return empty
        except (cv2.error, MemoryError) as exc:
            self._match_pause_until = monotonic() + MATCH_OOM_PAUSE_SECONDS
            message = f"图像匹配内存不足，暂停识别2秒：{spec.name}"
            self.info_set("匹配错误", message)
            match_errors = getattr(self, "_match_error_names", None)
            if match_errors is None:
                match_errors = set()
                self._match_error_names = match_errors
            if spec.name not in match_errors:
                match_errors.add(spec.name)
                self.log_warning(f"{message}；{exc}", notify=True)
            return empty

    def _load_template(self, spec: TemplateSpec) -> np.ndarray:
        return task_vision.load_template(
            TEMPLATE_DIR, spec, cache=getattr(self, "_templates", None)
        )[0]

    def _load_template_mask(self, spec: TemplateSpec) -> np.ndarray | None:
        return task_vision.load_template(
            TEMPLATE_DIR, spec, cache=getattr(self, "_templates", None)
        )[1]

    def _passes(self, result: MatchResult, spec: TemplateSpec) -> bool:
        """Check whether a match result meets the template's configured thresholds.

        @param result Candidate ``MatchResult`` from ``_match``.
        @param spec Template specification holding threshold keys and defaults.
        @returns True when the match passes all active thresholds.
        """
        return task_vision.passes_match(
            result, spec, getattr(self, "config", {})
        )

    def _ocr_text(self, frame, name: str) -> str:
        return " ".join(self._ocr_labels(frame, name))

    def _ocr_labels(self, frame, name: str) -> list[str]:
        threshold_key = getattr(self, "ocr_threshold_key", None) or "日常 OCR 阈值"
        error_key = getattr(self, "ocr_error_key", None) or f"{name} OCR 错误"
        try:
            boxes = self.ocr(
                frame=frame,
                threshold=float(self.config.get(threshold_key, 0.2)),
                target_height=HD_720.height,
                log=False,
                name=name,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.info_set(error_key, str(exc))
            return []

        return [box.name for box in boxes if getattr(box, "name", "")]

    @staticmethod
    def _keyword_match_count(text: str, keywords: list[str]) -> int:
        return keyword_match_count(text, keywords)
