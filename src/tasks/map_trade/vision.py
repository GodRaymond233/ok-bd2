from __future__ import annotations

import re
from dataclasses import replace
from math import ceil
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Iterable

import cv2
import numpy as np
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.tasks.map_trade.models import (
    MAP_TRADE_REFERENCE,
    MatchResult,
    TemplateSpec,
)
from src.utils import task_vision
from src.utils.calibration import FHD_1080
from src.utils.image_utils import (
    candidate_scales,
    independent_match_candidates,
    independent_pixel_valid_matches,
    relative_roi_frame,
    resize_mask,
    resize_template,
    resize_template_with_interpolation,
    scale_reference_roi,
    stabilize_template_match,
    template_match_response,
    to_gray,
)
from src.utils.ocr_utils import ocr_box_geometry, ocr_box_pixel_center
from src.utils.template_resolution import (
    offline_template_scale,
    offline_template_search_region,
    offline_template_uses_main_region,
)
from src.utils.vision_models import FrameGeometry, MatchCandidateEvidence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TEMPLATE_DIR = PROJECT_ROOT / "recognition-assets" / "template-assets"
COUNT_PATTERN = re.compile(r"(?<!\d)(\d+)\s*[/：:|\-~]\s*(\d+)(?!\d)")
# Runtime points and ROIs use the FHD client calibration. Template scaling is
# resolved independently from each asset path by ``template_resolution``.
FRAME_REFERENCE_WIDTH = FHD_1080.width
FRAME_REFERENCE_HEIGHT = FHD_1080.height
FRAME_EXPECTED_ASPECT = 16 / 9
FRAME_MINIMUM_WIDTH = 960
FRAME_MINIMUM_HEIGHT = 540
FRAME_ASPECT_TOLERANCE = 0.02
FRAME_DARK_BORDER_MAX_GRAY = 12
FRAME_DARK_BORDER_MAX_STD = 8.0
FRAME_DARK_BORDER_MIN_FRACTION = 0.995
FRAME_DARK_BORDER_MIN_PIXELS = 8
FRAME_DARK_BORDER_MIN_FRACTION_OF_AXIS = 0.01
# template_color_ratios 的 BGR 通道门槛：主通道需比其他通道高出的最小差值、
# 主通道最低亮度、以及判定"中性色"允许的最大通道间极差。
COLOR_CHANNEL_DOMINANCE_MARGIN = 8
COLOR_CHANNEL_MINIMUM = 60
NEUTRAL_CHANNEL_SPREAD_MAXIMUM = 10
# template_hsv_color_ratios 的 HSV 门槛（OpenCV H 0-179 / S、V 0-255）。
HSV_YELLOW_HUE_MINIMUM = 8
HSV_YELLOW_HUE_MAXIMUM = 38
HSV_YELLOW_SATURATION_MINIMUM = 60
HSV_YELLOW_VALUE_MINIMUM = 75
HSV_NEUTRAL_SATURATION_MAXIMUM = 55
HSV_NEUTRAL_VALUE_MINIMUM = 50
HSV_BRIGHT_VALUE_MINIMUM = 130
# star_is_yellow 的灰星/彩星区分门槛：饱和度超阈像素占比达到下限才判为黄色。
STAR_YELLOW_SATURATION_MINIMUM = 77
STAR_YELLOW_SATURATION_RATIO_MINIMUM = 0.15
# A compact replay fixture may intentionally retain only a few UI ROIs and
# leave the rest black.  Treating that sparse diagnostic background as
# letterboxing would suppress the recognizer before it can inspect the ROIs.
# Real black bars are only actionable when the frame also contains a
# substantial visible scene.
FRAME_DARK_BORDER_MIN_SCENE_FRACTION = 0.30


def normalize_text(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff%]", "", str(value).lower())


def parse_used_limit(
    text: str, known_limit: int | None = None, expected_used: int | None = None,
) -> tuple[int, int] | None:
    """Resolve a unique count consistent with the HUD limit and action history."""
    matches = {(int(used), int(limit)) for used, limit in COUNT_PATTERN.findall(str(text))}
    if matches:
        if len(matches) != 1:
            return None
        used, limit = matches.pop()
        if limit <= 0 or used > limit or (known_limit is not None and limit != known_limit):
            return None
        if expected_used is not None and used != expected_used:
            return None
        return used, limit
    # Small HUD slashes can resemble Y/V; only restore a known capacity.
    separator_match = re.fullmatch(r"\s*(\d+)\s*[YyVv]\s*(\d+)\s*", str(text))
    if separator_match is not None and known_limit is not None:
        used, limit = map(int, separator_match.groups())
        if limit == known_limit and 0 <= used <= limit and limit > 0:
            if expected_used is None or used == expected_used:
                return used, limit
        return None
    digits = "".join(str(text).split())
    tail = str(known_limit) if known_limit is not None and known_limit > 0 else ""
    if not tail or not re.fullmatch(r"[0-9]+", digits) or not digits.endswith(tail):
        return None
    head = digits[:-len(tail)]
    if not head:
        return None
    candidates = {int(head)}
    # A missing slash and a slash read as 1 can yield different valid counts.
    if len(head) > 1 and head.endswith("1"):
        candidates.add(int(head[:-1]))
    candidates = {used for used in candidates if 0 <= used <= known_limit}
    if expected_used is not None:
        candidates &= {expected_used}
    if len(candidates) != 1:
        return None
    return candidates.pop(), known_limit


class Vision:
    def __init__(self, task) -> None:
        self.task = task
        self._templates: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        self._last_frame_geometry: FrameGeometry | None = None
        self._last_candidate_evidence: dict[str, tuple[MatchCandidateEvidence, ...]] = {}

    @staticmethod
    def _dark_border_run(gray: np.ndarray, *, from_start: bool) -> int:
        """Measure a contiguous uniform-dark border without mistaking scenery for it."""

        values = gray if from_start else gray[::-1]
        maximum = max(1, min(values.shape[0] // 4, 160))
        run = 0
        for index in range(maximum):
            strip = values[index]
            dark_fraction = float(np.mean(strip <= FRAME_DARK_BORDER_MAX_GRAY))
            if (
                dark_fraction < FRAME_DARK_BORDER_MIN_FRACTION
                or float(np.std(strip)) > FRAME_DARK_BORDER_MAX_STD
            ):
                break
            run += 1
        return run

    @staticmethod
    def _meaningful_border_run(run: int, axis_length: int) -> int:
        """Ignore a one-pixel capture seam while retaining real letterboxing."""

        minimum = max(
            FRAME_DARK_BORDER_MIN_PIXELS,
            ceil(max(1, int(axis_length)) * FRAME_DARK_BORDER_MIN_FRACTION_OF_AXIS),
        )
        return int(run) if int(run) >= minimum else 0

    @classmethod
    def _measure_black_bar_bounds(
        cls, gray: np.ndarray, frame_width: int, frame_height: int,
    ) -> tuple[int, int, int, int, bool]:
        scene_fraction = float(np.mean(gray > FRAME_DARK_BORDER_MAX_GRAY))
        if scene_fraction < FRAME_DARK_BORDER_MIN_SCENE_FRACTION:
            return 0, 0, frame_width, frame_height, False
        measured = {
            "top": cls._meaningful_border_run(
                cls._dark_border_run(gray, from_start=True), frame_height,
            ),
            "bottom": cls._meaningful_border_run(
                cls._dark_border_run(gray, from_start=False), frame_height,
            ),
            "left": cls._meaningful_border_run(
                cls._dark_border_run(gray.T, from_start=True), frame_width,
            ),
            "right": cls._meaningful_border_run(
                cls._dark_border_run(gray.T, from_start=False), frame_width,
            ),
        }
        # Genuine letterboxing pulls the content region back toward 16:9; a dark
        # scene vignette touching the edge does not.
        content_left, content_top = 0, 0
        content_right, content_bottom = frame_width, frame_height
        has_black_bars = False
        for side in ("top", "bottom", "left", "right"):
            run = measured[side]
            if run <= 0:
                continue
            trial = {
                "top": (content_left, content_top + run, content_right, content_bottom),
                "bottom": (content_left, content_top, content_right, content_bottom - run),
                "left": (content_left + run, content_top, content_right, content_bottom),
                "right": (content_left, content_top, content_right - run, content_bottom),
            }[side]
            current_delta = abs(
                (content_right - content_left) / max(1, content_bottom - content_top)
                - FRAME_EXPECTED_ASPECT
            )
            trial_delta = abs(
                max(1, trial[2] - trial[0]) / max(1, trial[3] - trial[1]) - FRAME_EXPECTED_ASPECT
            )
            if trial_delta <= current_delta:
                content_left, content_top, content_right, content_bottom = trial
                has_black_bars = True
        return content_left, content_top, content_right, content_bottom, has_black_bars

    @staticmethod
    def _rois_clipped_by_content(
        required_relative_rois: tuple[tuple[float, float, float, float], ...],
        frame_width: int,
        frame_height: int,
        content_bounds: tuple[int, int, int, int],
    ) -> bool:
        content_left, content_top, content_right, content_bottom = content_bounds
        for roi_left, roi_top, roi_right, roi_bottom in required_relative_rois:
            if (
                round(frame_width * max(0.0, min(1.0, roi_left))) < content_left
                or round(frame_height * max(0.0, min(1.0, roi_top))) < content_top
                or round(frame_width * max(0.0, min(1.0, roi_right))) > content_right
                or round(frame_height * max(0.0, min(1.0, roi_bottom))) > content_bottom
            ):
                return True
        return False

    @classmethod
    def evaluate_frame_geometry(
        cls,
        frame: np.ndarray,
        *,
        minimum_size: tuple[int, int] = (FRAME_MINIMUM_WIDTH, FRAME_MINIMUM_HEIGHT),
        required_relative_rois: tuple[tuple[float, float, float, float], ...] = (),
    ) -> FrameGeometry:
        """Assess aspect, effective content bounds, scale and unsafe frame geometry.

        @param frame BGR or grayscale image array.
        @param minimum_size Minimum accepted ``(width, height)`` for effective content.
        @param required_relative_rois Normalized ROIs that must remain inside content bounds.
        @returns FrameGeometry describing content bounds, scales, and rejection reasons.
        @raises ValueError If ``frame`` has unsupported shape or non-positive dimensions.
        """

        if not isinstance(frame, np.ndarray) or frame.ndim not in {2, 3}:
            raise ValueError(f"Unsupported frame shape: {getattr(frame, 'shape', None)}")
        gray = to_gray(frame)
        frame_height, frame_width = gray.shape[:2]
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive")

        content_left, content_top, content_right, content_bottom, has_black_bars = (
            cls._measure_black_bar_bounds(gray, frame_width, frame_height)
        )
        content_width = max(1, content_right - content_left)
        content_height = max(1, content_bottom - content_top)
        aspect_ratio = frame_width / frame_height
        effective_aspect_ratio = content_width / content_height
        minimum_width, minimum_height = minimum_size
        reasons: list[str] = []
        if content_width < int(minimum_width) or content_height < int(minimum_height):
            reasons.append(
                f"画面物理尺寸过小：{content_width}x{content_height}，"
                f"最低{int(minimum_width)}x{int(minimum_height)}"
            )
        if abs(aspect_ratio - FRAME_EXPECTED_ASPECT) > FRAME_ASPECT_TOLERANCE:
            reasons.append(f"画面比例不是16:9：{aspect_ratio:.4f}")
        if has_black_bars:
            reasons.append(
                "检测到黑边："
                f"content=({content_left},{content_top},{content_width},{content_height})"
            )
        if abs(effective_aspect_ratio - FRAME_EXPECTED_ASPECT) > FRAME_ASPECT_TOLERANCE:
            reasons.append(f"有效内容比例异常：{effective_aspect_ratio:.4f}")
        if cls._rois_clipped_by_content(
            required_relative_rois,
            frame_width,
            frame_height,
            (content_left, content_top, content_right, content_bottom),
        ):
            reasons.append("目标槽位超出有效内容区域，画面疑似裁切")

        return FrameGeometry(
            frame_width=frame_width,
            frame_height=frame_height,
            content_left=content_left,
            content_top=content_top,
            content_width=content_width,
            content_height=content_height,
            scale_x=content_width / FRAME_REFERENCE_WIDTH,
            scale_y=content_height / FRAME_REFERENCE_HEIGHT,
            client_scale=min(
                content_width / FRAME_REFERENCE_WIDTH,
                content_height / FRAME_REFERENCE_HEIGHT,
            ),
            aspect_ratio=aspect_ratio,
            effective_aspect_ratio=effective_aspect_ratio,
            rejection_reasons=tuple(dict.fromkeys(reasons)),
        )

    def assess_frame(
        self,
        frame: np.ndarray,
        *,
        minimum_size: tuple[int, int] = (FRAME_MINIMUM_WIDTH, FRAME_MINIMUM_HEIGHT),
        required_relative_rois: tuple[tuple[float, float, float, float], ...] = (),
        purpose: str = "画面",
    ) -> FrameGeometry:
        geometry = self.evaluate_frame_geometry(
            frame,
            minimum_size=minimum_size,
            required_relative_rois=required_relative_rois,
        )
        self._last_frame_geometry = geometry
        geometry_status = (
            "通过"
            if geometry.accepted
            else "拒绝：" + "|".join(geometry.rejection_reasons)
        )
        self._status(
            f"{purpose}几何",
            (
                f"frame={geometry.frame_width}x{geometry.frame_height}; "
                f"content={geometry.content_rect}; "
                f"scale=({geometry.scale_x:.4f},{geometry.scale_y:.4f}); "
                f"aspect={geometry.aspect_ratio:.4f}; "
                f"{geometry_status}"
            ),
        )
        return geometry

    @property
    def last_frame_geometry(self) -> FrameGeometry | None:
        return self._last_frame_geometry

    @property
    def last_candidate_evidence(self) -> dict[str, tuple[MatchCandidateEvidence, ...]]:
        return {name: tuple(values) for name, values in self._last_candidate_evidence.items()}

    @staticmethod
    def reference_point(x: float, y: float, width: int, height: int) -> tuple[int, int]:
        return (
            round(width * x / MAP_TRADE_REFERENCE.width),
            round(height * y / MAP_TRADE_REFERENCE.height),
        )

    @staticmethod
    def reference_roi(
        roi: tuple[int, int, int, int], width: int, height: int
    ) -> tuple[int, int, int, int]:
        left, top, roi_width, roi_height = scale_reference_roi(
            roi,
            (width, height),
            MAP_TRADE_REFERENCE.size,
        )
        return left, top, max(1, roi_width), max(1, roi_height)

    def capture(self):
        """Capture a fresh frame from the underlying task and advance the sequence counter.

        @returns Captured image frame array.
        """
        frame = self.task.capture_frame()
        self._capture_sequence = getattr(self, "_capture_sequence", 0) + 1
        self._captured_frame_id = id(frame)
        return frame

    def record_rejection(self, frame, bounds, reason, **details) -> None:
        """Freeze a bounded, lossless ROI from the frame that made the decision."""
        from src.diagnostics.runtime import capture_failure_frame

        height, width = frame.shape[:2]
        left, top, right, bottom = bounds
        left, top = max(0, int(left)), max(0, int(top))
        right, bottom = min(width, int(right)), min(height, int(bottom))
        if right <= left or bottom <= top:
            return
        sequence = (getattr(self, "_capture_sequence", None)
                    if getattr(self, "_captured_frame_id", None) == id(frame) else None)
        capture_failure_frame(
            self.task, reason, frame[top:bottom, left:right], lossless=True,
            recognition={"source_size": (width, height), "roi": (left, top, right, bottom),
                         "capture_source": getattr(self.task, "capture_method_name", None),
                         "frame_sequence": sequence,
                         **details},
        )

    def threshold_for(self, spec: TemplateSpec) -> float:
        key = getattr(self.task, "vision_threshold_key", "跑图跑商识图阈值")
        try:
            value = float(
                self.task.config.get(
                    key,
                    self.task.config.get("跑图跑商识图阈值", spec.threshold),
                )
            )
        except (TypeError, ValueError):
            return spec.threshold
        value = max(0.05, min(0.99, value))
        if spec.minimum_safe_threshold is not None:
            value = max(value, spec.minimum_safe_threshold)
        return value

    def click_client(
        self, point: tuple[int, int], frame_shape: tuple[int, ...], after_sleep: float = 0.0,
        *, down_time: float | None = None,
    ) -> None:
        """Click a client-pixel coordinate by converting it to clamped relative ratios.

        @param point Target ``(x, y)`` coordinate in pixels.
        @param frame_shape Shape tuple of the frame where ``point`` was measured.
        @param after_sleep Seconds to sleep after clicking.
        @param down_time Optional mouse-down duration override.
        @returns None.
        """
        height, width = frame_shape[:2]
        options = {} if down_time is None else {"down_time": down_time}
        self.task.operate_click(
            max(0.0, min(1.0, point[0] / max(1, width))),
            max(0.0, min(1.0, point[1] / max(1, height))),
            after_sleep=after_sleep,
            require_fresh_target=True,
            **options,
        )

    def _load(self, spec: TemplateSpec) -> tuple[np.ndarray, np.ndarray | None]:
        return task_vision.load_template(TEMPLATE_DIR, spec, cache=self._templates)

    _gray = staticmethod(to_gray)

    @staticmethod
    def _candidate_scales(
        base_scale: float, scale_ratios: tuple[float, ...] = (1.0,)
    ) -> tuple[float, ...]:
        return tuple(candidate_scales(base_scale, scale_ratios))

    _relative_roi = staticmethod(relative_roi_frame)

    @staticmethod
    def bright_neutral_ratio(
        frame: np.ndarray,
        relative_roi: tuple[float, float, float, float],
        minimum_gray: int = 170,
        maximum_channel_spread: int = 35,
    ) -> float:
        """Measure white/gray highlight pixels inside a relative client region."""

        _left, _top, region = Vision._relative_roi(frame, relative_roi)
        if region.size == 0:
            return 0.0
        if region.ndim == 2:
            return float(np.mean(region >= minimum_gray))
        color = region[..., :3].astype(np.int16)
        channel_min = np.min(color, axis=2)
        channel_spread = np.max(color, axis=2) - channel_min
        highlighted = (channel_min >= minimum_gray) & (
            channel_spread <= maximum_channel_spread
        )
        return float(np.mean(highlighted))

    _resize_template = staticmethod(resize_template)
    _resize_mask = staticmethod(resize_mask)

    @staticmethod
    def _candidate_rank(result: MatchResult) -> tuple[float, ...]:
        """Rank retained candidates without allowing one metric to dominate."""

        values = (
            result.score,
            result.zncc_score,
            result.gradient_zncc_score,
            result.edge_score,
            result.pixel_score,
        )
        finite = [value for value in values if np.isfinite(value) and value > -1.0]
        composite = sum(finite) / len(finite) if finite else -1.0
        return (
            composite,
            result.score,
            result.gradient_zncc_score,
            result.zncc_score,
            result.edge_score,
            result.pixel_score,
        )

    @staticmethod
    def _interpolation_modes(scale: float) -> tuple[tuple[int, str], ...]:
        """Return a small deterministic interpolation set for one template scale."""

        if abs(float(scale) - 1.0) < 0.001:
            return ((cv2.INTER_NEAREST, "native"),)
        if scale < 1.0:
            return (
                (cv2.INTER_AREA, "area"),
                (cv2.INTER_LINEAR, "linear"),
                (cv2.INTER_CUBIC, "cubic"),
            )
        return (
            (cv2.INTER_LINEAR, "linear"),
            (cv2.INTER_CUBIC, "cubic"),
        )

    def _matching_region(
        self,
        frame: np.ndarray,
        spec: TemplateSpec,
        *,
        search_roi: tuple[int, int, int, int] | None = None,
        gray_frame: np.ndarray | None = None,
        geometry: FrameGeometry | None = None,
    ) -> tuple[int, int, np.ndarray, int, int]:
        gray = gray_frame if gray_frame is not None else self._gray(frame)
        frame_height, frame_width = gray.shape[:2]
        left = top = 0
        search = gray
        if search_roi is not None:
            roi_x, roi_y, roi_width, roi_height = search_roi
            left = max(0, min(frame_width, int(roi_x)))
            top = max(0, min(frame_height, int(roi_y)))
            right = max(left, min(frame_width, int(roi_x) + max(0, int(roi_width))))
            bottom = max(top, min(frame_height, int(roi_y) + max(0, int(roi_height))))
            search = gray[top:bottom, left:right]
        elif geometry is not None:
            content_left = max(0, min(frame_width, geometry.content_left))
            content_top = max(0, min(frame_height, geometry.content_top))
            content_right = max(
                content_left,
                min(frame_width, content_left + geometry.content_width),
            )
            content_bottom = max(
                content_top,
                min(frame_height, content_top + geometry.content_height),
            )
            content = gray[content_top:content_bottom, content_left:content_right]
            if offline_template_uses_main_region(spec.file_name):
                region_left, region_top, region_right, region_bottom = (
                    offline_template_search_region(
                        spec.file_name,
                        max(1, geometry.content_width),
                        max(1, geometry.content_height),
                    )
                )
                left = content_left + region_left
                top = content_top + region_top
                search = gray[top : content_top + region_bottom, left : content_left + region_right]
            elif spec.relative_roi is not None:
                roi_left, roi_top, roi = self._relative_roi(content, spec.relative_roi)
                left = content_left + roi_left
                top = content_top + roi_top
                search = roi
            elif spec.roi is not None:
                roi_left, roi_top, roi_width, roi_height = self.reference_roi(
                    spec.roi,
                    max(1, geometry.content_width),
                    max(1, geometry.content_height),
                )
                left = content_left + roi_left
                top = content_top + roi_top
                search = gray[top : top + roi_height, left : left + roi_width]
            else:
                left, top, search = content_left, content_top, content
        elif offline_template_uses_main_region(spec.file_name):
            left, top, right, bottom = offline_template_search_region(
                spec.file_name,
                frame_width,
                frame_height,
            )
            search = gray[top:bottom, left:right]
        elif spec.relative_roi is not None:
            left, top, search = self._relative_roi(gray, spec.relative_roi)
        elif spec.roi is not None:
            left, top, width, height = self.reference_roi(
                spec.roi,
                frame_width,
                frame_height,
            )
            search = gray[top : top + height, left : left + width]
        return left, top, search, frame_width, frame_height

    @staticmethod
    def _center_bounds(
        spec: TemplateSpec,
        *,
        frame_width: int,
        frame_height: int,
        left: int,
        top: int,
        geometry: FrameGeometry | None = None,
    ) -> tuple[int, int, int, int] | None:
        if spec.candidate_center_roi is None:
            return None
        center_left, center_top, center_right, center_bottom = spec.candidate_center_roi
        coordinate_width = geometry.content_width if geometry is not None else frame_width
        coordinate_height = geometry.content_height if geometry is not None else frame_height
        coordinate_left = geometry.content_left if geometry is not None else 0
        coordinate_top = geometry.content_top if geometry is not None else 0
        return (
            coordinate_left + round(coordinate_width * center_left) - left,
            coordinate_top + round(coordinate_height * center_top) - top,
            coordinate_left + round(coordinate_width * center_right) - left,
            coordinate_top + round(coordinate_height * center_bottom) - top,
        )

    def _sample_evidence_variant(
        self,
        search: np.ndarray,
        template: np.ndarray,
        mask: np.ndarray | None,
        *,
        left: int,
        top: int,
        scale: float,
        interpolation: int,
        interpolation_name: str,
        minimum_score: float,
        center_bounds: tuple[int, int, int, int] | None,
        peak_radius: int,
        limit: int,
    ) -> list[MatchCandidateEvidence]:
        scaled = resize_template_with_interpolation(template, scale, interpolation)
        scaled_mask = resize_mask(mask, scale)
        scaled_height, scaled_width = scaled.shape[:2]
        if (
            scaled_height < 4
            or scaled_width < 4
            or scaled_height > search.shape[0]
            or scaled_width > search.shape[1]
        ):
            return []
        try:
            response = template_match_response(search, scaled, scaled_mask)
        except cv2.error:
            return []
        raw_candidates = independent_match_candidates(
            response,
            search,
            scaled,
            scaled_mask,
            template_threshold=max(-1.0, min(1.0, float(minimum_score))),
            center_bounds=center_bounds,
            suppression_radius=peak_radius,
            max_matches=limit,
        )
        return [
            MatchCandidateEvidence(
                result=MatchResult(
                    score=candidate.score,
                    position=(left + candidate.location[0], top + candidate.location[1]),
                    size=(scaled_width, scaled_height),
                    pixel_score=candidate.pixel_score,
                    zncc_score=candidate.zncc_score,
                    gradient_zncc_score=candidate.gradient_zncc_score,
                    edge_score=candidate.edge_score,
                    scale=float(scale),
                ),
                scale=float(scale),
                interpolation=interpolation_name,
            )
            for candidate in raw_candidates
        ]

    def _merge_evidence_candidates(
        self,
        candidates: list[MatchCandidateEvidence],
        *,
        peak_radius: int,
        limit: int,
        preserve_variants: bool,
    ) -> tuple[MatchCandidateEvidence, ...]:
        independent: list[MatchCandidateEvidence] = []
        radius_sq = peak_radius**2
        for candidate in sorted(
            candidates,
            key=lambda value: self._candidate_rank(value.result),
            reverse=True,
        ):
            if not preserve_variants and any(
                (candidate.result.center[0] - kept.result.center[0]) ** 2
                + (candidate.result.center[1] - kept.result.center[1]) ** 2
                <= radius_sq
                for kept in independent
            ):
                continue
            independent.append(candidate)
            if not preserve_variants and len(independent) >= limit:
                break
        return tuple(independent)

    def match_evidence_all(
        self,
        frame: np.ndarray,
        spec: TemplateSpec,
        *,
        minimum_score: float = 0.35,
        peak_radius: int = 5,
        max_results: int = 30,
        search_roi: tuple[int, int, int, int] | None = None,
        gray_frame: np.ndarray | None = None,
        geometry: FrameGeometry | None = None,
        purpose: str = "专用识别",
        preserve_variants: bool = False,
    ) -> tuple[MatchCandidateEvidence, ...]:
        """Collect response peaks before applying pixel or ZNCC identity gates.

        With preserve_variants, max_results limits each scale/interpolation;
        the caller validates identity before merging nearby candidates.

        @param frame Captured image frame.
        @param spec Template specification to match.
        @param minimum_score Lower bound on raw template correlation score.
        @param peak_radius Non-maximum suppression radius in pixels.
        @param max_results Maximum candidates kept overall (or per variant).
        @param search_roi Optional pixel ``(x, y, width, height)`` search crop.
        @param gray_frame Optional precomputed grayscale copy of ``frame``.
        @param geometry Optional pre-evaluated FrameGeometry.
        @param purpose Label used for diagnostic status reporting.
        @param preserve_variants Keep per-scale/interpolation candidates unmerged.
        @returns Retained MatchCandidateEvidence records ranked by composite score.
        """

        if geometry is None:
            required = (spec.relative_roi,) if spec.relative_roi is not None else ()
            geometry = self.assess_frame(
                frame, required_relative_rois=required, purpose=purpose,
            )
        if not geometry.accepted:
            self._last_candidate_evidence[spec.name] = ()
            return ()

        template, mask = self._load(spec)
        left, top, search, frame_width, frame_height = self._matching_region(
            frame, spec, search_roi=search_roi, gray_frame=gray_frame, geometry=geometry,
        )
        if search.size == 0:
            self._last_candidate_evidence[spec.name] = ()
            return ()
        center_bounds = self._center_bounds(
            spec,
            frame_width=frame_width,
            frame_height=frame_height,
            left=left,
            top=top,
            geometry=geometry,
        )
        base_scale = offline_template_scale(
            spec.file_name,
            geometry.content_width,
            geometry.content_height,
            reference_scale=spec.reference_scale,
        )
        peak_radius = max(1, int(peak_radius))
        limit = max(1, int(max_results))
        candidates: list[MatchCandidateEvidence] = []
        for scale in self._candidate_scales(base_scale, spec.scale_ratios):
            for interpolation, interpolation_name in self._interpolation_modes(scale):
                candidates.extend(
                    self._sample_evidence_variant(
                        search,
                        template,
                        mask,
                        left=left,
                        top=top,
                        scale=scale,
                        interpolation=interpolation,
                        interpolation_name=interpolation_name,
                        minimum_score=minimum_score,
                        center_bounds=center_bounds,
                        peak_radius=peak_radius,
                        limit=limit,
                    )
                )
        retained = self._merge_evidence_candidates(
            candidates,
            peak_radius=peak_radius,
            limit=limit,
            preserve_variants=preserve_variants,
        )
        self._last_candidate_evidence[spec.name] = retained
        summary = (
            "; ".join(
                (
                    f"s={value.scale:.3f}/{value.interpolation or '-'}"
                    f"@{value.result.position}:"
                    f"m={value.result.score:.3f},p={value.result.pixel_score:.3f},"
                    f"z={value.result.zncc_score:.3f},"
                    f"g={value.result.gradient_zncc_score:.3f},"
                    f"e={value.result.edge_score:.3f}"
                )
                for value in retained[:8]
            )
            if retained
            else "-"
        )
        self._status(f"{purpose}候选证据", f"{spec.name}: {summary}")
        return retained

    def match_slot_evidence(
        self,
        frame: np.ndarray,
        spec: TemplateSpec,
        center: tuple[int, int],
        *,
        radius: tuple[int, int] | int,
        geometry: FrameGeometry | None = None,
        minimum_score: float = 0.35,
        max_results: int = 12,
        purpose: str = "固定槽位",
        preserve_variants: bool = False,
    ) -> tuple[MatchCandidateEvidence, ...]:
        """Search a compact client-space rectangle around one calibrated slot."""

        if isinstance(radius, tuple):
            radius_x, radius_y = radius
        else:
            radius_x = radius_y = radius
        radius_x = max(2, int(radius_x))
        radius_y = max(2, int(radius_y))
        search_roi = (
            int(center[0] - radius_x),
            int(center[1] - radius_y),
            int(radius_x * 2 + 1),
            int(radius_y * 2 + 1),
        )
        if preserve_variants and geometry is not None:
            left = max(0, geometry.content_left, search_roi[0])
            top = max(0, geometry.content_top, search_roi[1])
            right = min(frame.shape[1], geometry.content_left + geometry.content_width,
                        search_roi[0] + search_roi[2])
            bottom = min(frame.shape[0], geometry.content_top + geometry.content_height,
                         search_roi[1] + search_roi[3])
            search_roi = (left, top, max(0, right - left), max(0, bottom - top))
        return self.match_evidence_all(
            frame,
            spec if preserve_variants else replace(spec, candidate_center_roi=None),
            minimum_score=minimum_score,
            peak_radius=5 if preserve_variants else max(1, min(radius_x, radius_y) // 3),
            max_results=max_results,
            search_roi=search_roi,
            geometry=geometry,
            purpose=purpose,
            preserve_variants=preserve_variants,
        )

    def match(self, frame: np.ndarray, spec: TemplateSpec) -> MatchResult:
        """Run single-best template matching for ``spec`` against ``frame``.

        @param frame Captured image frame.
        @param spec Template specification to locate.
        @returns Best MatchResult found (scores and client-space bounds).
        """
        return task_vision.match_template(
            frame,
            spec,
            self.task.config,
            TEMPLATE_DIR,
            cache=self._templates,
            min_size=4,
            skip_scale_errors=True,
            template_threshold=self.threshold_for(spec),
            roi_reference_size=MAP_TRADE_REFERENCE.size,
            loader=lambda _template_dir, spec: self._load(spec),
        )

    def match_all(
        self,
        frame: np.ndarray,
        spec: TemplateSpec,
        minimum_score: float,
        peak_radius: int = 5,
        max_results: int = 60,
        search_roi: tuple[int, int, int, int] | None = None,
        gray_frame: np.ndarray | None = None,
    ) -> tuple[MatchResult, ...]:
        """Return independent template peaks in full-client coordinates.

        ``search_roi`` is an optional x/y/width/height crop supplied by a
        higher-level recognizer. Template scaling still uses the full frame,
        while returned positions remain full-frame coordinates. ``gray_frame``
        lets one polling pass reuse a single full-frame conversion across ROIs.

        @param frame Captured image frame.
        @param spec Template specification to match.
        @param minimum_score Lower bound on template score.
        @param peak_radius Non-maximum suppression radius in pixels.
        @param max_results Maximum independent matches returned.
        @param search_roi Optional pixel ``(x, y, width, height)`` search crop.
        @param gray_frame Optional precomputed grayscale copy of ``frame``.
        @returns Tuple of independent MatchResult entries sorted by score.
        """

        template, mask = self._load(spec)
        left, top, search, frame_width, frame_height = self._matching_region(
            frame, spec, search_roi=search_roi, gray_frame=gray_frame,
        )
        if search.size == 0:
            return ()

        radius = max(1, int(peak_radius))
        limit = max(1, int(max_results))
        score_floor = max(-1.0, min(1.0, float(minimum_score)))
        center_bounds = self._center_bounds(
            spec, frame_width=frame_width, frame_height=frame_height, left=left, top=top,
        )
        candidates: list[MatchResult] = []
        base_scale = offline_template_scale(
            spec.file_name,
            frame_width,
            frame_height,
            reference_scale=spec.reference_scale,
        )
        for scale in self._candidate_scales(base_scale, spec.scale_ratios):
            scaled = self._resize_template(template, scale)
            scaled_mask = self._resize_mask(mask, scale)
            height, width = scaled.shape[:2]
            if height < 4 or width < 4 or height > search.shape[0] or width > search.shape[1]:
                continue
            try:
                response = template_match_response(search, scaled, scaled_mask)
            except cv2.error:
                continue
            scale_candidates = independent_pixel_valid_matches(
                response,
                search,
                scaled,
                scaled_mask,
                template_threshold=score_floor,
                pixel_threshold=(spec.min_pixel_score or 0.0),
                zncc_threshold=spec.min_zncc_score,
                center_bounds=center_bounds,
                suppression_radius=radius,
                max_matches=limit,
            )
            for candidate in scale_candidates:
                x, y = candidate.location
                candidates.append(
                    MatchResult(
                        score=candidate.score,
                        position=(left + x, top + y),
                        size=(width, height),
                        pixel_score=candidate.pixel_score,
                        zncc_score=candidate.zncc_score,
                    )
                )

        independent: list[MatchResult] = []
        for candidate in sorted(candidates, key=lambda value: value.score, reverse=True):
            if any(
                (candidate.center[0] - kept.center[0]) ** 2
                + (candidate.center[1] - kept.center[1]) ** 2
                <= radius**2
                for kept in independent
            ):
                continue
            independent.append(candidate)
            if len(independent) >= limit:
                break
        return tuple(independent)

    def passes(self, result: MatchResult, spec: TemplateSpec) -> bool:
        """Evaluate whether a match result satisfies all acceptance gates of ``spec``.

        @param result Candidate MatchResult returned by ``match`` or ``match_all``.
        @param spec Template specification providing thresholds.
        @returns True when ``result`` passes score, pixel, and ZNCC gates.
        """
        return task_vision.passes_match(
            result,
            spec,
            self.task.config,
            threshold=self.threshold_for(spec),
        )

    def _matched_color_region(
        self,
        frame: np.ndarray,
        spec: TemplateSpec,
        result: MatchResult,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return the matched BGR crop and its active mask, or None for invalid bounds."""

        left, top = result.position
        width, height = result.size
        right = left + width
        bottom = top + height
        if (
            width <= 0
            or height <= 0
            or left < 0
            or top < 0
            or right > frame.shape[1]
            or bottom > frame.shape[0]
        ):
            return None
        crop = frame[top:bottom, left:right]
        if crop.ndim == 2:
            color = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        elif crop.shape[2] == 4:
            color = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)
        else:
            color = crop[:, :, :3]

        _template, mask = self._load(spec)
        if mask is None:
            active = np.ones((height, width), dtype=bool)
        else:
            active = cv2.resize(
                mask,
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
        if not np.any(active):
            return None
        return color, active

    def template_color_ratios(
        self,
        frame: np.ndarray,
        spec: TemplateSpec,
        result: MatchResult,
    ) -> tuple[float, float, float] | None:
        """Measure green, red, and neutral pixels under a template mask."""
        region = self._matched_color_region(frame, spec, result)
        if region is None:
            return None
        color, active = region

        pixels = color[active].astype(np.int16)
        blue, green, red = pixels.T
        green_pixels = (
            (green - np.maximum(blue, red) >= COLOR_CHANNEL_DOMINANCE_MARGIN)
            & (green >= COLOR_CHANNEL_MINIMUM)
        )
        red_pixels = (
            (red - np.maximum(blue, green) >= COLOR_CHANNEL_DOMINANCE_MARGIN)
            & (red >= COLOR_CHANNEL_MINIMUM)
        )
        neutral_pixels = (
            np.max(pixels, axis=1) - np.min(pixels, axis=1) <= NEUTRAL_CHANNEL_SPREAD_MAXIMUM
        )
        return (
            float(np.mean(green_pixels)),
            float(np.mean(red_pixels)),
            float(np.mean(neutral_pixels)),
        )

    def template_hsv_color_ratios(
        self,
        frame: np.ndarray,
        spec: TemplateSpec,
        result: MatchResult,
    ) -> tuple[float, float, float] | None:
        """Measure yellow, neutral, and bright pixels under a match mask."""

        region = self._matched_color_region(frame, spec, result)
        if region is None:
            return None
        color, active = region

        hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
        hue, saturation, value = hsv[active].T
        yellow = (
            (hue >= HSV_YELLOW_HUE_MINIMUM)
            & (hue <= HSV_YELLOW_HUE_MAXIMUM)
            & (saturation >= HSV_YELLOW_SATURATION_MINIMUM)
            & (value >= HSV_YELLOW_VALUE_MINIMUM)
        )
        neutral = (saturation <= HSV_NEUTRAL_SATURATION_MAXIMUM) & (
            value >= HSV_NEUTRAL_VALUE_MINIMUM
        )
        bright = value >= HSV_BRIGHT_VALUE_MINIMUM
        return (
            float(np.mean(yellow)),
            float(np.mean(neutral)),
            float(np.mean(bright)),
        )

    def template_brightness_ratio(
        self,
        frame: np.ndarray,
        spec: TemplateSpec,
        result: MatchResult,
        minimum_template_gray: int = 0,
    ) -> float:
        template, mask = self._load(spec)
        width, height = result.size
        if width <= 0 or height <= 0:
            return 0.0
        scaled = cv2.resize(template, (width, height), interpolation=cv2.INTER_AREA)
        scaled_mask = (
            cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            if mask is not None
            else None
        )
        x, y = result.position
        gray = self._gray(frame)
        region = gray[max(0, y) : y + height, max(0, x) : x + width]
        if region.shape != scaled.shape:
            return 0.0
        return self.foreground_brightness_ratio(
            scaled,
            region,
            minimum_reference_gray=minimum_template_gray,
            mask=scaled_mask,
        )

    @classmethod
    def foreground_brightness_ratio(
        cls,
        reference: np.ndarray,
        sample: np.ndarray,
        minimum_reference_gray: int = 0,
        mask: np.ndarray | None = None,
    ) -> float:
        reference_gray = cls._gray(reference)
        sample_gray = cls._gray(sample)
        if reference_gray.shape != sample_gray.shape or reference_gray.size == 0:
            return 0.0
        active = reference_gray >= max(0, min(255, int(minimum_reference_gray)))
        if mask is not None:
            if mask.shape != reference_gray.shape:
                return 0.0
            active &= mask > 0
        if not np.any(active):
            return 0.0
        template_mean = float(np.mean(reference_gray[active]))
        region_mean = float(np.mean(sample_gray[active]))
        return region_mean / template_mean if template_mean > 0 else 0.0

    def wait_template(
        self, spec: TemplateSpec, timeout: float, interval: float = 0.4
    ) -> MatchResult | None:
        end_at = monotonic() + max(0.0, timeout)
        while monotonic() <= end_at:
            frame = self.capture()
            result = self.match(frame, spec)
            self._status(spec.name, f"{result.score:.3f}/{result.pixel_score:.3f}")
            if self.passes(result, spec):
                return result
            self.task.sleep(interval)
        return None

    def click_template(
        self,
        spec: TemplateSpec,
        timeout: float = 2.0,
        after_sleep: float = 0.8,
    ) -> bool:
        """Wait for a template match to pass and click its detected center.

        @param spec Template specification to wait for and click.
        @param timeout Maximum wait duration in seconds.
        @param after_sleep Seconds to sleep after clicking.
        @returns True if matched and clicked; False on timeout.
        """
        match = self.wait_template(spec, timeout)
        if match is None:
            return False
        self._status(
            f"{spec.name}点击中心",
            (
                f"center=({match.center[0]},{match.center[1]}), "
                f"match={match.score:.3f}, pixel={match.pixel_score:.3f}"
            ),
        )
        frame = self.capture()
        self.click_client(match.center, frame.shape, after_sleep=after_sleep)
        return True

    def click_stable_template(
        self,
        spec: TemplateSpec,
        timeout: float = 2.0,
        after_sleep: float = 0.8,
        *,
        valid_center=None,
    ) -> bool:
        """Click a template only after its center stabilizes across about one second."""

        end_at = monotonic() + max(0.0, timeout)
        while monotonic() <= end_at:
            frame = self.capture()
            result = self.match(frame, spec)
            if not self.passes(result, spec) or (
                valid_center and not valid_center(result.center, frame.shape)
            ):
                self._status(spec.name, f"{result.score:.3f}/{result.pixel_score:.3f}")
                self.task.sleep(0.35)
                continue

            def sample_match():
                nonlocal frame
                frame = self.capture()
                return self.match(frame, spec), frame.shape

            stabilized = stabilize_template_match(
                result,
                frame.shape,
                sample_match=sample_match,
                passes=lambda candidate: self.passes(candidate, spec) and (
                    not valid_center or valid_center(candidate.center, frame.shape)
                ),
                sleep=self.task.sleep,
                on_sample=lambda candidate: self._status(
                    spec.name,
                    f"{candidate.score:.3f}/{candidate.pixel_score:.3f}",
                ),
            )
            if stabilized is None:
                self._status(f"{spec.name}稳定识别", "未形成稳定位置")
                return False
            consensus, frame_shape = stabilized
            if monotonic() > end_at or (
                valid_center and not valid_center(consensus.center, frame_shape)
            ):
                return False
            self._status(
                f"{spec.name}稳定识别",
                (
                    f"center=({consensus.center[0]},{consensus.center[1]}), "
                    f"hits={consensus.hit_count}/{consensus.sample_count}, "
                    f"match={consensus.average_score:.3f}, "
                    f"pixel={consensus.average_pixel_score:.3f}, "
                    f"spread={consensus.center_spread:.1f}"
                ),
            )
            self.click_client(consensus.center, frame_shape, after_sleep=after_sleep)
            return True
        return False

    def ocr_boxes(
        self,
        frame: np.ndarray,
        name: str,
        roi: tuple[int, int, int, int] | None = None,
        relative_roi: tuple[float, float, float, float] | None = None,
        target_height: int | None = None,
        minimum_threshold: float | None = None,
        ocr_scale: float = 1.0,
        *,
        raise_on_error: bool = False,
    ) -> list:
        """Read client-coordinate OCR boxes; strict callers distinguish failure from no text.

        @param frame Captured image frame.
        @param name Label used for OCR logging and diagnostics.
        @param roi Optional reference-resolution ``(x, y, width, height)`` crop.
        @param relative_roi Optional normalized ``(left, top, right, bottom)`` crop.
        @param target_height Target height passed to the OCR engine (``None`` keeps
            full-frame calls native at ``0`` and ROI crops at ``720``; ``0`` preserves size).
        @param minimum_threshold Optional lower bound overriding configured OCR threshold.
        @param ocr_scale Positive upscale factor applied before OCR.
        @param raise_on_error Re-raise ROI/engine errors instead of returning an empty list.
        @returns List of OCR box objects translated back to client pixel coordinates.
        @raises ValueError If both ROIs are given, ``ocr_scale <= 0``, or strict ROI is empty.
        """
        offset_x = offset_y = 0
        target = frame
        if roi is not None and relative_roi is not None:
            raise ValueError("roi and relative_roi cannot be used together")
        if relative_roi is not None:
            offset_x, offset_y, target = self._relative_roi(frame, relative_roi)
        elif roi is not None:
            height, width = frame.shape[:2]
            offset_x, offset_y, roi_width, roi_height = self.reference_roi(roi, width, height)
            target = frame[offset_y : offset_y + roi_height, offset_x : offset_x + roi_width]
        if target.size == 0:
            height, width = frame.shape[:2]
            region = relative_roi if relative_roi is not None else roi
            self._status(
                f"{name} OCR错误",
                f"识别区域超出画面：roi={region}, frame={width}x{height}",
            )
            if raise_on_error:
                raise ValueError(f"{name} OCR区域超出画面")
            return []
        if ocr_scale <= 0:
            raise ValueError("ocr_scale must be positive")
        if ocr_scale != 1.0:
            target = cv2.resize(
                target,
                None,
                fx=ocr_scale,
                fy=ocr_scale,
                interpolation=cv2.INTER_CUBIC,
            )
        try:
            key = getattr(self.task, "ocr_threshold_key", "跑图跑商 OCR 阈值")
            configured_threshold = float(
                self.task.config.get(
                    key,
                    self.task.config.get("跑图跑商 OCR 阈值", 0.2),
                )
            )
            if minimum_threshold is not None:
                configured_threshold = max(
                    configured_threshold,
                    float(minimum_threshold),
                )
            if target_height is None:
                target_height = 0 if roi is None and relative_roi is None else 720
            boxes = self.task.ocr(
                frame=target,
                threshold=configured_threshold,
                target_height=max(0, int(target_height)),
                log=False,
                name=name,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self._status(f"{name} OCR错误", str(exc))
            if raise_on_error:
                raise
            return []
        if not offset_x and not offset_y and ocr_scale == 1.0:
            return list(boxes)
        adjusted = []
        for box in boxes:
            geometry = ocr_box_geometry(box)
            values = {
                "name": getattr(box, "name", ""),
                "confidence": getattr(box, "confidence", getattr(box, "score", None)),
                "x": geometry[0] / ocr_scale + offset_x if geometry is not None else None,
                "y": geometry[1] / ocr_scale + offset_y if geometry is not None else None,
                "width": geometry[2] / ocr_scale if geometry is not None else None,
                "height": geometry[3] / ocr_scale if geometry is not None else None,
            }
            if geometry is not None:
                values["box"] = (
                    values["x"],
                    values["y"],
                    values["width"],
                    values["height"],
                )
            adjusted.append(SimpleNamespace(**values))
        return adjusted

    def ocr_text(
        self,
        frame: np.ndarray,
        name: str,
        roi: tuple[int, int, int, int] | None = None,
        relative_roi: tuple[float, float, float, float] | None = None,
        target_height: int | None = None,
        minimum_threshold: float | None = None,
        ocr_scale: float = 1.0,
        *,
        raise_on_error: bool = False,
    ) -> str:
        """Join OCR text, optionally preserving errors for safety-critical state observations.

        @param frame Captured image frame.
        @param name Label used for OCR logging and diagnostics.
        @param roi Optional reference-resolution ``(x, y, width, height)`` crop.
        @param relative_roi Optional normalized ``(left, top, right, bottom)`` crop.
        @param target_height Target height passed to the OCR engine (``None`` keeps
            full-frame calls native at ``0`` and ROI crops at ``720``).
        @param minimum_threshold Optional lower bound overriding configured OCR threshold.
        @param ocr_scale Positive upscale factor applied before OCR.
        @param raise_on_error Propagate OCR failures when True.
        @returns Space-joined OCR text string.
        """
        values = [
            str(getattr(box, "name", ""))
            for box in self.ocr_boxes(
                frame,
                name,
                roi,
                relative_roi=relative_roi,
                target_height=target_height,
                minimum_threshold=minimum_threshold,
                ocr_scale=ocr_scale,
                raise_on_error=raise_on_error,
            )
        ]
        text = " ".join(value for value in values if value)
        self._status(f"{name} OCR", text or "-")
        return text

    def click_ocr(
        self,
        patterns: Iterable[str],
        roi: tuple[int, int, int, int] | None = None,
        after_sleep: float = 0.8,
        name: str = "跑图跑商",
    ) -> bool:
        """Capture a frame, match OCR boxes against regex patterns, and click the first hit.

        @param patterns Iterable of case-insensitive regex pattern strings.
        @param roi Optional reference-resolution ``(x, y, width, height)`` search crop.
        @param after_sleep Seconds to sleep after clicking.
        @param name Label used for OCR diagnostics.
        @returns True if a matching OCR box with a valid center was clicked.
        """
        frame = self.capture()
        compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
        for box in self.ocr_boxes(frame, name, roi):
            text = self.simplify(str(getattr(box, "name", "")))
            if not any(pattern.search(text) for pattern in compiled):
                continue
            center = ocr_box_pixel_center(box)
            if center is None:
                continue
            self.click_client(center, frame.shape, after_sleep)
            return True
        return False

    def simplify(self, text: str) -> str:
        # 国服 OCR 按简体文案匹配，此处仅归一输入类型。
        return str(text)

    @staticmethod
    def star_is_yellow(image: np.ndarray, match: MatchResult) -> bool:
        x, y = match.position
        width, height = match.size
        crop = image[max(0, y) : y + height, max(0, x) : x + width]
        if crop.size == 0:
            return False
        if crop.shape[2] == 4:
            crop = crop[:, :, :3]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        saturation_ratio = (
            float(np.count_nonzero(hsv[:, :, 1] > STAR_YELLOW_SATURATION_MINIMUM))
            / hsv[:, :, 1].size
        )
        return saturation_ratio >= STAR_YELLOW_SATURATION_RATIO_MINIMUM

    def _status(self, key: str, value) -> None:
        try:
            self.task.info_set(key, value)
        except AttributeError:
            pass
