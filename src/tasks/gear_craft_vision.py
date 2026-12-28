"""Pure-vision helpers for the equipment craft screens.

This module only interprets a captured frame and OCR boxes.  It never clicks,
never calls an OCR engine, and never imports the game automation stack, so it
can be unit-tested with synthetic frames and SimpleNamespace-like boxes.

Coordinate convention
---------------------
All point fields are normalized relative to the frame, origin at the top-left:
````
    x = box_center_x / frame_width
    y = box_center_y / frame_height
```
OCR boxes are expected in the same pixel-coordinate convention as
`EquipmentScreen` (x/y are the box's top-left corner, width/height its size).

Layout points were measured on the supplied 2730x1535 screenshots.  In
particular, the MAX label's OCR box is y=0.8213..0.8491 in all three captures,
so the clickable center is about (0.376, 0.836), not (0.368, 0.793); a probe at
y=0.793 lands on the dark background above the pill.  The craft action uses
the requested point (0.69, 0.94), which lies inside the bright button and,
importantly, to the left of the progress screen's overlapping bright "中止"
button.

Brightness is a visual heuristic, not an OCR-verified fact
----------------------------------------------------------
`CRAFT_BRIGHT_MEDIAN_THRESHOLD = 150.0` was calibrated from grayscale medians
of a small patch around (0.69, 0.94): the bright detail button measured about
219 (enabled), while the progress button measured about 105 and the completed
button about 84 (both disabled/grey).  Other themes or scaling can shift those
numbers; treat `craft.enabled` as a heuristic unless corroborated with game
state.

Screen kinds
------------
- `detail`: the normal recipe detail/quantity screen (bright or grey button).
- `progress`: a central "进行中… done / total" line was parsed.
- `result`: completion state that still shows a transient reward list
  ("...佣兵剑×1048" style rows) while the craft button is disabled.
- `list`: top title 装备制作 plus either "立刻前往装备" or a grid-like card
  layout, without recipe-detail fields.
- `unknown`: any frame that cannot be classified with the evidence available.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Layout constants (normalized frame coordinates, measured from the captures)
# ---------------------------------------------------------------------------

#: Center of the MAX preset in the MIN / -10 / +10 / MAX row.
MAX_POINT: tuple[float, float] = (0.376, 0.836)
#: Center of the bottom circular minus / plus quantity buttons.
MINUS_POINT: tuple[float, float] = (0.1355, 0.938)
PLUS_POINT: tuple[float, float] = (0.400, 0.938)
#: Center of the top-left back arrow.
BACK_POINT: tuple[float, float] = (0.090, 0.046)

#: Point inside the craft button.  Deliberately left of the progress screen's
#: overlapping bright 中止 button (which starts around x=0.828).
CRAFT_POINT: tuple[float, float] = (0.69, 0.94)
#: Center of the first N recipe card (N 佣兵剑) in the normal list layout.
FIRST_N_RECIPE_POINT: tuple[float, float] = (0.4072, 0.7363)
#: Center of the first N recipe card when the list has no bottom footer
#: (entered from the equipment bag; the viewport/N block sits ~69px lower).
FIRST_N_RECIPE_POINT_NO_FOOTER: tuple[float, float] = (0.4065, 0.8005)
#: Offsets from the first-column green N badge / N section header to the card.
_N_BADGE_TO_CARD: tuple[float, float] = (-0.0214, 0.0397)
_N_HEADER_TO_CARD: tuple[float, float] = (0.0241, 0.0779)
#: Half extents of the brightness sample patch around CRAFT_POINT.
CRAFT_SAMPLE_HALF_WIDTH = 0.012
CRAFT_SAMPLE_HALF_HEIGHT = 0.012
#: Visual heuristic threshold on median grayscale (see module docstring).
CRAFT_BRIGHT_MEDIAN_THRESHOLD = 150.0

_TITLE_KEYWORDS = ("装备制作", "裝備製作")
_LIST_KEYWORDS = ("立刻前往装备", "立即前往装备", "前往装备")
#: Result reward rows such as "佣兵剑×1048" only in the mid-left region.
_REWARD_RE = re.compile(r"[×xX✕✖*]\s*[0-9][0-9,]*")
_RESULT_KEYWORDS = ("制作完成", "製作完成", "获得奖励", "獲得獎勵")


@dataclass
class CraftAction:
    """State of the craft button.

    `point` is the normalized click point inside the craft button when an
    internal craft screen (detail/progress/result) was recognized; otherwise
    None.  `enabled` is True for a bright button, False for grey/dim, None
    when no usable frame/patch was available or no craft screen was found.
    `cost` is the integer parsed from bottom-right OCR text like "制作6,000",
    or None when the OCR only saw "制作" without a number.
    """

    point: tuple[float, float] | None = None
    enabled: bool | None = None
    cost: int | None = None


@dataclass
class CraftScreen:
    """Parsed representation of one craft-screen OCR/frame observation."""

    frame: Any
    boxes: Sequence[Any]
    kind: str = "unknown"
    owned_count: int | None = None
    quantity: int | None = None
    materials: tuple[tuple[int, int], ...] = ()
    craft: CraftAction = field(default_factory=CraftAction)
    progress_done: int | None = None
    progress_total: int | None = None
    max_point: tuple[float, float] | None = None
    minus_point: tuple[float, float] | None = None
    plus_point: tuple[float, float] | None = None
    back_point: tuple[float, float] | None = None
    first_n_recipe_point: tuple[float, float] | None = None
    target_verified: bool = False

    @staticmethod
    def read(frame: Any, boxes: Sequence[Any]) -> CraftScreen:
        """Parse `frame` + OCR `boxes` (same result as read_craft_screen)."""
        return read_craft_screen(frame, boxes)


@dataclass(frozen=True)
class _OcrLine:
    text: str       # NFKC normalized, whitespace collapsed to single spaces
    compact: str    # all whitespace removed, for spaced CJK/digit keywords
    cx: float
    cy: float
    order: int


def _normalize_ocr_text(value: Any) -> str:
    """NFKC-normalize OCR text, lowercase Latin, collapse whitespace."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def _to_int(token: str) -> int | None:
    digits = token.replace(",", "").strip()
    if not digits or not digits.isdigit():
        return None
    try:
        return int(digits)
    except (TypeError, ValueError):
        return None


def _iter_ocr_lines(boxes: Sequence[Any] | None, width: int, height: int) -> list[_OcrLine]:
    """Read real Vision / SimpleNamespace OCR boxes defensively."""
    lines: list[_OcrLine] = []
    if boxes is None or width <= 0 or height <= 0:
        return lines
    try:
        iterator: Iterable[Any] = iter(boxes)
    except TypeError:
        return lines
    for order, box in enumerate(iterator):
        try:
            name = getattr(box, "name", None)
            if name is None:
                continue
            x = float(getattr(box, "x", 0.0))
            y = float(getattr(box, "y", 0.0))
            bw = float(getattr(box, "width", 0.0))
            bh = float(getattr(box, "height", 0.0))
        except (AttributeError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x, y, bw, bh)):
            continue
        if bw <= 0 or bh <= 0:
            continue
        cx = (x + bw / 2.0) / float(width)
        cy = (y + bh / 2.0) / float(height)
        if not (math.isfinite(cx) and math.isfinite(cy)):
            continue
        # Ignore boxes entirely outside a generous margin around the frame.
        if cx < -0.25 or cx > 1.25 or cy < -0.25 or cy > 1.25:
            continue
        text = _normalize_ocr_text(name)
        if not text:
            continue
        compact = re.sub(r"\s+", "", text)
        lines.append(_OcrLine(text=text, compact=compact, cx=cx, cy=cy, order=order))
    return lines


def _parse_owned_count(lines: Sequence[_OcrLine]) -> int | None:
    """Read N from the top-left 拥有N个 row only (never from rewards/materials)."""
    anchors = [
        line for line in lines
        if "拥有" in line.compact and 0.08 <= line.cy <= 0.28 and line.cx < 0.45
    ]
    # First try each box on its own.
    for anchor in anchors:
        match = re.search(r"拥有[：:]?([0-9][0-9,]*)个?", anchor.compact)
        if match:
            value = _to_int(match.group(1))
            if value is not None:
                return value
    # OCR may split "拥有" and "2000个" (or the number and 个) into boxes.
    for anchor in anchors:
        row = [
            line for line in lines
            if abs(line.cy - anchor.cy) <= 0.035
            and anchor.cx - 0.03 <= line.cx < 0.42
            and line.cx >= anchor.cx - 0.03
        ]
        row.sort(key=lambda line: (line.cx, line.order))
        joined = "".join(line.compact for line in row)
        match = re.search(r"拥有[：:]?([0-9][0-9,]*)个?", joined)
        if match:
            value = _to_int(match.group(1))
            if value is not None:
                return value
    return None


def _parse_quantity(lines: Sequence[_OcrLine]) -> int | None:
    """Read quantity only from the bottom-center quantity text (e.g. 2000个)."""
    candidates = [
        line for line in lines
        if 0.18 <= line.cx <= 0.36 and 0.84 <= line.cy <= 0.925
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda line: (line.cx, line.order))
    joined = "".join(line.compact for line in candidates)
    match = re.search(r"([0-9][0-9,]*)个", joined)
    if match:
        value = _to_int(match.group(1))
        if value is not None:
            return value
    # Bare-number fallback if OCR dropped 个.
    for line in candidates:
        match = re.fullmatch(r"([0-9][0-9,]*)个?", line.compact)
        if match:
            value = _to_int(match.group(1))
            if value is not None:
                return value
    return None


_CLEAN_NUMBER_RE = re.compile(
    r"^(?:0|[1-9][0-9]*|[1-9][0-9]{0,2}(?:,[0-9]{3})+)$"
)
_GLUED_MATERIAL_RE = re.compile(r"^[0-9][0-9,]*(?:/[0-9][0-9,]*)+$")


def _parse_clean_number(token: str) -> int | None:
    """Parse a canonical non-negative integer, rejecting leading zeros."""
    if not _CLEAN_NUMBER_RE.fullmatch(token):
        return None
    return _to_int(token)


def _parse_glued_materials(
    token: str, quantity: int | None
) -> list[tuple[int, int]]:
    """Split a whitespace-free glued run such as ``A/B1C1/D`` safely.

    Every ``need`` must be a positive multiple of the selected ``quantity`` and
    every ``have`` must be canonical (no illegal leading zeros).  If more than
    one split is possible, the adjacent (last) ``need`` is used only when it
    leaves exactly one candidate for every ambiguous middle segment; otherwise
    the whole token is rejected rather than fabricating a pair.
    """
    if (not isinstance(quantity, int) or isinstance(quantity, bool)
            or quantity <= 0):
        return []
    if token.count("/") < 2 or not _GLUED_MATERIAL_RE.fullmatch(token):
        return []
    segments = token.split("/")
    first_have = _parse_clean_number(segments[0])
    last_need = _parse_clean_number(segments[-1])
    if first_have is None or last_need is None:
        return []
    if last_need <= 0 or last_need % quantity != 0:
        return []
    split_options: list[list[tuple[int, int]]] = []
    for segment in segments[1:-1]:
        options: list[tuple[int, int]] = []
        for pos in range(1, len(segment)):
            need = _parse_clean_number(segment[:pos])
            have = _parse_clean_number(segment[pos:])
            if need is None or have is None or need <= 0:
                continue
            if need % quantity != 0:
                continue
            options.append((need, have))
        if not options:
            return []
        split_options.append(options)
    if any(len(options) > 1 for options in split_options):
        resolved: list[list[tuple[int, int]]] = []
        for options in split_options:
            matches = [option for option in options if option[0] == last_need]
            if len(matches) != 1:
                return []
            resolved.append(matches)
        split_options = resolved
    pairs: list[tuple[int, int]] = []
    have = first_have
    for options in split_options:
        need, next_have = options[0]
        pairs.append((have, need))
        have = next_have
    pairs.append((have, last_need))
    return pairs


def _parse_materials(
    lines: Sequence[_OcrLine],
    quantity: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Parse (have, need) pairs from the lower-left material count area."""
    candidates = [
        line for line in lines
        if 0.04 <= line.cx <= 0.42 and 0.66 <= line.cy <= 0.82
    ]
    if not candidates:
        return ()
    if quantity is None:
        quantity = _parse_quantity(lines)
    # Group near-identical y rows; OCR often merges both pairs into one box, or
    # emits one box per material.  Preserve left-to-right order.
    candidates.sort(key=lambda line: (round(line.cy / 0.03), line.cx, line.order))
    joined = " ".join(line.text for line in candidates)

    def parse_normal(text: str) -> list[tuple[int, int]]:
        found: list[tuple[int, int]] = []
        for match in re.finditer(
                r"([0-9][0-9,]*)\s*/\s*([0-9][0-9,]*)", text):
            have = _to_int(match.group(1))
            need = _to_int(match.group(2))
            if have is not None and need is not None:
                found.append((have, need))
        return found

    # A single whitespace-free token with >=2 slashes is a glued material run
    # (e.g. "399360/600093192/6000").  Never let the generic regex turn its
    # merged middle digits into a bogus single (have, need) pair.
    glued_spans = [
        match.span() for match in re.finditer(r"\S+", joined)
        if match.group(0).count("/") >= 2
    ]
    if not glued_spans:
        return tuple(parse_normal(joined))

    pairs: list[tuple[int, int]] = []
    cursor = 0
    for start, end in glued_spans:
        pairs.extend(parse_normal(joined[cursor:start]))
        pairs.extend(_parse_glued_materials(joined[start:end], quantity))
        cursor = end
    pairs.extend(parse_normal(joined[cursor:]))
    return tuple(pairs)


def _parse_progress(lines: Sequence[_OcrLine]) -> tuple[int | None, int | None]:
    """Parse "进行中…600 / 2000" from the central progress region."""
    candidates = [
        line for line in lines
        if 0.20 <= line.cx <= 0.80 and 0.45 <= line.cy <= 0.72
    ]
    if not candidates:
        return None, None
    candidates.sort(key=lambda line: (round(line.cy / 0.03), line.cx, line.order))
    joined = "".join(line.compact for line in candidates)
    match = re.search(
        r"进行中[^0-9]{0,12}([0-9][0-9,]*)/([0-9][0-9,]*)", joined
    )
    if not match:
        return None, None
    done = _to_int(match.group(1))
    total = _to_int(match.group(2))
    if done is None or total is None or total <= 0:
        return None, None
    return done, total


def _parse_cost(lines: Sequence[_OcrLine]) -> int | None:
    """Parse cost from bottom-right text such as '制作6,000'."""
    candidates = [
        line for line in lines
        if 0.52 <= line.cx <= 0.93 and 0.88 <= line.cy <= 0.975
    ]
    if not candidates:
        return None
    # Prefer boxes on the button row (actual center y about 0.936).  Filter to
    # the main bottom row if available so text above cannot interfere.
    bottom = [line for line in candidates if line.cy >= 0.90]
    row = bottom or candidates
    row.sort(key=lambda line: (line.cx, line.order))
    joined = "".join(line.compact for line in row)
    match = re.search(r"制作[^0-9]{0,6}([0-9][0-9,]*)", joined)
    if match:
        value = _to_int(match.group(1))
        if value is not None:
            return value
    # Fallback: OCR recognized only the number next to the craft label.
    numeric = [
        line for line in row
        if line.cx >= 0.60 and re.fullmatch(r"[0-9][0-9,]*", line.compact)
    ]
    if numeric:
        numeric.sort(key=lambda line: (line.cx, line.order))
        return _to_int(numeric[0].compact)
    return None


def _has_top_title(lines: Sequence[_OcrLine]) -> bool:
    """True when the top title band contains 装备制作."""
    for line in lines:
        if line.cy <= 0.16 and 0.05 <= line.cx <= 0.62:
            if any(keyword in line.compact for keyword in _TITLE_KEYWORDS):
                return True
    return False


def _has_list_marker(lines: Sequence[_OcrLine]) -> bool:
    return any(
        any(keyword in line.compact for keyword in _LIST_KEYWORDS)
        for line in lines
    )


def _has_result_evidence(lines: Sequence[_OcrLine]) -> bool:
    reward_rows = 0
    for line in lines:
        if 0.04 <= line.cx <= 0.48 and 0.28 <= line.cy <= 0.67:
            if _REWARD_RE.search(line.text):
                reward_rows += 1
            elif any(keyword in line.compact for keyword in _RESULT_KEYWORDS):
                reward_rows += 1
    return reward_rows >= 1


def _target_n_recipe_verified(lines: Sequence[_OcrLine]) -> bool:
    """Confirm the recipe name row specifically identifies N 佣兵剑.

    The generic craft title and the presence of a recipe detail are not an
    identity check: SR/R/UR recipes use the same layout.  Only OCR evidence in
    the recipe-name band is accepted.  Adjacent boxes on one row are joined so
    OCR splitting "N" and "佣兵剑" does not reject a valid detail page.
    """
    region = [
        line for line in lines
        if 0.07 <= line.cx <= 0.46 and 0.06 <= line.cy <= 0.21
    ]
    region.sort(key=lambda line: (line.cy, line.cx, line.order))
    rows: list[list[_OcrLine]] = []
    for line in region:
        if rows and abs(line.cy - rows[-1][0].cy) <= 0.025:
            rows[-1].append(line)
        else:
            rows.append([line])
    for row in rows:
        row.sort(key=lambda line: (line.cx, line.order))
        joined = "".join(line.compact for line in row)
        joined = joined.replace("傭", "佣").replace("劍", "剑").replace("级", "級")
        # SR/UR/R/传说/史诗 are not accepted: an N must directly qualify the
        # weapon name.  Boundary prevents matching the trailing n of another
        # Latin grade token.
        if re.search(r"(?:^|[^a-z])n(?:級)?佣兵剑", joined):
            return True
    return False


def _gray_frame(frame: Any) -> np.ndarray | None:
    """Convert an RGB/BGR/gray/float frame to a uint8 grayscale array."""
    if frame is None:
        return None
    try:
        arr = np.asarray(frame)
    except Exception:
        return None
    if arr.size == 0 or arr.ndim not in (2, 3):
        return None
    if arr.dtype != np.uint8:
        try:
            if np.issubdtype(arr.dtype, np.floating):
                finite = arr[np.isfinite(arr)]
                if finite.size == 0:
                    return None
                peak = float(finite.max())
                scale = 255.0 if peak <= 1.0 else 1.0
                arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
                arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
            elif np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            else:
                return None
        except (TypeError, ValueError):
            return None
    if arr.ndim == 2:
        return arr
    channels = arr.shape[2]
    if channels == 1:
        return arr[:, :, 0]
    if channels >= 3:
        try:
            return cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
        except cv2.error:
            return None
    return None


def _bgr_frame(frame: Any) -> np.ndarray | None:
    """Return a uint8 BGR view for color heuristics, or None if unusable."""
    if frame is None:
        return None
    try:
        arr = np.asarray(frame)
    except Exception:
        return None
    if arr.size == 0 or arr.ndim != 3 or arr.shape[2] < 3:
        return None
    if arr.dtype != np.uint8:
        try:
            if np.issubdtype(arr.dtype, np.floating):
                finite = arr[np.isfinite(arr)]
                if finite.size == 0:
                    return None
                peak = float(finite.max())
                scale = 255.0 if peak <= 1.0 else 1.0
                arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
                arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
            elif np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            else:
                return None
        except (TypeError, ValueError):
            return None
    return arr[:, :, :3]


def _clamp_recipe_point(x: float, y: float) -> tuple[float, float]:
    return (
        min(0.98, max(0.02, float(x))),
        min(0.98, max(0.02, float(y))),
    )


def _find_first_n_recipe_point(
    frame: Any,
    lines: Sequence[_OcrLine],
    *,
    has_list_marker: bool,
) -> tuple[float, float]:
    """Locate the first N recipe card dynamically, with layout fallbacks.

    The list entered from the equipment bag has no bottom "立刻前往装备"
    footer, shifting the whole N block ~69px lower than the tavern-entry
    layout.  Detect the green N section header and/or the first-column green
    N card badges so both layouts resolve to the actual N 佣兵剑 card center.
    """
    fallback = (
        FIRST_N_RECIPE_POINT if has_list_marker else FIRST_N_RECIPE_POINT_NO_FOOTER
    )
    bgr = _bgr_frame(frame)
    if bgr is None:
        return _clamp_recipe_point(*fallback)
    height, width = bgr.shape[:2]
    if width < 20 or height < 20:
        return _clamp_recipe_point(*fallback)

    blue = bgr[:, :, 0].astype(np.int16)
    green = bgr[:, :, 1].astype(np.int16)
    red = bgr[:, :, 2].astype(np.int16)
    mask = (
        (green > 100)
        & ((green - red) > 18)
        & ((green - blue) > 18)
    ).astype(np.uint8)
    try:
        num, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    except cv2.error:
        return _clamp_recipe_point(*fallback)

    frame_area = float(width * height)
    min_area = max(8, int(0.000015 * frame_area))
    max_area = max(min_area, int(0.002 * frame_area))
    badges: list[tuple[float, float, int]] = []
    green_headers: list[tuple[float, float, int]] = []
    for idx in range(1, num):
        x, y, bw, bh, area = (int(v) for v in stats[idx])
        if bw <= 0 or bh <= 0 or area < min_area or area > max_area:
            continue
        if area / float(bw * bh) < 0.12:
            continue
        cx, cy = centroids[idx]
        nx, ny = float(cx) / width, float(cy) / height
        if not (0.15 <= ny <= 0.90):
            continue
        nw, nh = float(bw) / width, float(bh) / height
        if (0.415 <= nx <= 0.440
                and 0.006 <= nw <= 0.018
                and 0.010 <= nh <= 0.026):
            badges.append((nx, ny, area))
        elif (0.372 <= nx <= 0.395
                and 0.006 <= nw <= 0.020
                and 0.010 <= nh <= 0.030):
            green_headers.append((nx, ny, area))

    headers: list[tuple[float, float]] = []
    if green_headers:
        best = max(green_headers, key=lambda item: (item[2], -item[1]))
        headers.append((best[0], best[1]))
    headers.extend(
        (line.cx, line.cy)
        for line in lines
        if line.compact == "n"
        and 0.370 <= line.cx <= 0.400
        and 0.15 <= line.cy <= 0.90
    )

    if headers:
        for _header_cx, header_cy in headers:
            below = [
                badge for badge in badges
                if header_cy + 0.015 < badge[1] < header_cy + 0.09
            ]
            if below:
                badge_cx, badge_cy, _ = min(below, key=lambda item: item[1])
                return _clamp_recipe_point(
                    badge_cx + _N_BADGE_TO_CARD[0],
                    badge_cy + _N_BADGE_TO_CARD[1],
                )
        header_cx, header_cy = headers[0]
        return _clamp_recipe_point(
            header_cx + _N_HEADER_TO_CARD[0],
            header_cy + _N_HEADER_TO_CARD[1],
        )

    if badges:
        badge_cx, badge_cy, _ = min(badges, key=lambda item: item[1])
        return _clamp_recipe_point(
            badge_cx + _N_BADGE_TO_CARD[0],
            badge_cy + _N_BADGE_TO_CARD[1],
        )
    return _clamp_recipe_point(*fallback)


def _craft_button_enabled(frame: Any) -> bool | None:
    """Sample the craft button patch; True=bright(cream), False=grey/dim.

    This is intentionally a brightness heuristic (median > 150), see the
    module docstring.  Returns None only for unusable frames.
    """
    gray = _gray_frame(frame)
    if gray is None:
        return None
    height, width = gray.shape[:2]
    if width < 4 or height < 4:
        return None
    cx, cy = CRAFT_POINT
    x0 = max(0, int(math.floor((cx - CRAFT_SAMPLE_HALF_WIDTH) * width)))
    x1 = min(width, int(math.ceil((cx + CRAFT_SAMPLE_HALF_WIDTH) * width)))
    y0 = max(0, int(math.floor((cy - CRAFT_SAMPLE_HALF_HEIGHT) * height)))
    y1 = min(height, int(math.ceil((cy + CRAFT_SAMPLE_HALF_HEIGHT) * height)))
    if x1 <= x0 or y1 <= y0:
        return None
    patch = gray[y0:y1, x0:x1]
    try:
        median = float(np.median(patch))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(median):
        return None
    return median > CRAFT_BRIGHT_MEDIAN_THRESHOLD


def _has_equipment_grid(frame: Any) -> bool:
    """Visual fallback for list pages: repeated card-like rectangles.

    Heuristic, not a claim of live-game validation: look in the middle content
    area for at least 6 similar rectangular outlines arranged in >=2 columns
    and >=2 rows.  The parser only calls this when a top 装备制作 title was
    recognized and no recipe-detail fields were found.
    """
    gray = _gray_frame(frame)
    if gray is None:
        return False
    height, width = gray.shape[:2]
    if height < 80 or width < 120:
        return False
    x0, x1 = int(0.05 * width), int(0.95 * width)
    y0, y1 = int(0.12 * height), int(0.88 * height)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return False
    rh, rw = roi.shape[:2]
    scale = min(1.0, 720.0 / float(max(rh, rw)))
    if scale < 1.0:
        roi = cv2.resize(
            roi,
            (max(1, int(rw * scale)), max(1, int(rh * scale))),
            interpolation=cv2.INTER_AREA,
        )
    try:
        blur = cv2.GaussianBlur(roi, (3, 3), 0)
        edges = cv2.Canny(blur, 25, 75)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    except cv2.error:
        return False
    rh, rw = roi.shape[:2]
    roi_area = float(rh * rw)
    if roi_area <= 0:
        return False
    candidates: list[tuple[int, int, int, int]] = []
    for contour in contours:
        bx, by, bw, bh = cv2.boundingRect(contour)
        if bw <= 0 or bh <= 0:
            continue
        area_fraction = (bw * bh) / roi_area
        if not (0.004 <= area_fraction <= 0.18):
            continue
        aspect = bw / float(bh)
        if not (0.45 <= aspect <= 2.2):
            continue
        candidates.append((bx, by, bw, bh))
    if len(candidates) < 6:
        return False
    candidates.sort(key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for box in candidates:
        cx = box[0] + box[2] / 2.0
        cy = box[1] + box[3] / 2.0
        duplicate = False
        for other in kept:
            ocx = other[0] + other[2] / 2.0
            ocy = other[1] + other[3] / 2.0
            if (abs(cx - ocx) < max(box[2], other[2]) * 0.45
                    and abs(cy - ocy) < max(box[3], other[3]) * 0.45):
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    if len(kept) < 6:
        return False
    widths = np.array([b[2] for b in kept], dtype=float)
    heights = np.array([b[3] for b in kept], dtype=float)
    med_w = float(np.median(widths))
    med_h = float(np.median(heights))
    if med_w <= 0 or med_h <= 0:
        return False
    similar = [
        b for b in kept
        if 0.55 <= b[2] / med_w <= 1.75 and 0.55 <= b[3] / med_h <= 1.75
    ]
    if len(similar) < 6:
        return False
    centers = [(b[0] + b[2] / 2.0, b[1] + b[3] / 2.0) for b in similar]

    def clusters(values: Sequence[float], tolerance: float) -> list[list[float]]:
        groups: list[list[float]] = []
        for value in sorted(values):
            for group in groups:
                if abs(value - sum(group) / len(group)) <= tolerance:
                    group.append(value)
                    break
            else:
                groups.append([value])
        return groups

    columns = clusters([c[0] for c in centers], med_w * 0.40)
    rows = clusters([c[1] for c in centers], med_h * 0.40)
    return len(columns) >= 2 and len(rows) >= 2


def read_craft_screen(frame: Any, boxes: Sequence[Any]) -> CraftScreen:
    """Parse a captured craft frame and its OCR boxes into CraftScreen.

    Parameters
    ----------
    frame:
        Captured image as an array (H, W) / (H, W, C), typically BGR uint8
        from OpenCV.  Used only for brightness and list-grid heuristics.
    boxes:
        OCR boxes with attributes `name`, `x`, `y`, `width`, `height` in
        frame pixel coordinates (real Vision boxes or SimpleNamespace test
        doubles).

    Returns
    -------
    CraftScreen
        Never raises for ordinary OCR noise, missing boxes, or unusable
        frames; ambiguous evidence yields `kind == "unknown"` and optional
        fields left as None / empty tuple.
    """
    gray = _gray_frame(frame)
    if gray is not None:
        height, width = gray.shape[:2]
    else:
        height = width = 0
    lines = _iter_ocr_lines(boxes, width, height)

    owned_count = _parse_owned_count(lines)
    quantity = _parse_quantity(lines)
    materials = _parse_materials(lines, quantity=quantity)
    progress_done, progress_total = _parse_progress(lines)
    cost = _parse_cost(lines)
    measured_enabled = _craft_button_enabled(frame)

    has_title = _has_top_title(lines)
    list_marker = _has_list_marker(lines)
    result_evidence = _has_result_evidence(lines)

    # A bottom-row OCR label containing 制作 (distinct from the top title).
    craft_label_present = any(
        line.cy >= 0.88 and 0.52 <= line.cx <= 0.93 and "制作" in line.compact
        for line in lines
    )
    detail_signals = (
        owned_count is not None
        or quantity is not None
        or bool(materials)
        or craft_label_present
    )

    kind = "unknown"
    if progress_done is not None and progress_total is not None:
        kind = "progress"
    elif (result_evidence and measured_enabled is not True
          and ((owned_count is not None and owned_count > 0)
               or (owned_count is None and (has_title or craft_label_present)))):
        # Completion overlay: owned count increased, reward rows still visible
        # and the craft button is dimmed.  owned_count == 0 is not a completion.
        kind = "result"
    elif has_title and list_marker and not (
            owned_count is not None or quantity is not None or bool(materials)):
        kind = "list"
    elif has_title and detail_signals:
        kind = "detail"
    elif (owned_count is not None
          and (bool(materials) or quantity is not None)):
        # Title OCR may have been transiently covered by a banner; strong
        # recipe-detail fields still identify the page.
        kind = "detail"
    elif has_title and _has_equipment_grid(frame):
        kind = "list"
    elif has_title and list_marker:
        kind = "list"

    internal = kind in ("detail", "progress", "result")
    target_verified = (
        _target_n_recipe_verified(lines) if kind in ("detail", "progress", "result") else False
    )
    craft = CraftAction(
        point=CRAFT_POINT if internal else None,
        enabled=measured_enabled if internal else None,
        cost=cost,
    )

    if kind == "unknown":
        back_point = None
        max_point = minus_point = plus_point = None
        first_n_recipe_point = None
    else:
        back_point = BACK_POINT
        first_n_recipe_point = (
            _find_first_n_recipe_point(
                frame, lines, has_list_marker=list_marker,
            )
            if kind == "list" else None
        )
        if internal:
            max_point = MAX_POINT
            minus_point = MINUS_POINT
            plus_point = PLUS_POINT
        else:
            max_point = minus_point = plus_point = None

    return CraftScreen(
        frame=frame,
        boxes=boxes,
        kind=kind,
        owned_count=owned_count,
        quantity=quantity,
        materials=materials,
        craft=craft,
        progress_done=progress_done,
        progress_total=progress_total,
        max_point=max_point,
        minus_point=minus_point,
        plus_point=plus_point,
        back_point=back_point,
        first_n_recipe_point=first_n_recipe_point,
        target_verified=target_verified,
    )
