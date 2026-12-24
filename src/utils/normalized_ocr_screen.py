"""Shared normalized OCR label view over a captured game frame."""

from __future__ import annotations

import re

from src.utils.ocr_utils import normalize_ocr_text


class NormalizedOcrScreen:
    """Index normalized OCR labels and their relative ``(0..1, 0..1)`` centers on one frame."""

    def __init__(
        self,
        frame,
        boxes,
        *,
        require_nonempty_name: bool = False,
        require_positive_height: bool = True,
    ) -> None:
        self.frame = frame
        height, width = frame.shape[:2]
        self.width = width
        self.height = height
        self.boxes = list(boxes)
        self.labels: list[tuple[str, float, float]] = []
        for box in self.boxes:
            raw_name = getattr(box, "name", "") or ""
            if require_nonempty_name and not str(raw_name).strip():
                continue
            if getattr(box, "width", 0) <= 0:
                continue
            if require_positive_height and getattr(box, "height", 0) <= 0:
                continue
            text = normalize_ocr_text(raw_name)
            center_x = (box.x + box.width / 2) / width
            center_y = (box.y + box.height / 2) / height
            self.labels.append((text, center_x, center_y))

    @property
    def text(self) -> str:
        return " ".join(text for text, _, _ in self.labels)

    def labels_in(
        self,
        bounds: tuple[float, float, float, float],
    ) -> list[tuple[str, float, float]]:
        left, top, right, bottom = bounds
        return [
            (text, x, y)
            for text, x, y in self.labels
            if left < x < right and top < y < bottom
        ]

    def matches(self, pattern: str, bounds: tuple[float, float, float, float]):
        found = [
            (re.fullmatch(pattern, text), (x, y))
            for text, x, y in self.labels_in(bounds)
        ]
        return [(match, point) for match, point in found if match]

    def find(self, pattern: str, bounds: tuple[float, float, float, float]):
        """Return the unique regex match inside ``bounds``; ambiguous reads return None."""
        matched = self.matches(pattern, bounds)
        return matched[0] if len(matched) == 1 else (None, None)

    def contains(
        self,
        keyword: str,
        bounds: tuple[float, float, float, float] | None = None,
    ) -> bool:
        entries = self.labels if bounds is None else self.labels_in(bounds)
        target = normalize_ocr_text(keyword)
        return any(target in text for text, _, _ in entries)
