"""Read each footer amount between its currency icon and the next icon."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.tasks.daily_settlement_vision import ROW_STONE, parse_amount
from src.utils.top_banner import top_banner_present

WORK_WIDTH, WORK_HEIGHT = 1440, 812
CURRENCIES = ("base", "rice", "torch")
TEMPLATE_DIR = (Path(__file__).resolve().parents[2] / "recognition-assets"
                / "template-assets" / "daily_settlement")
# Right-aligned resource capsules move when any of their balances changes width.
TOP_ICON_BANDS = ((850 / 1440, 1005 / 1440), (1005 / 1440, 1110 / 1440))
TOP_ICON_Y = (22 / 812, 53 / 812)
FOOTER_END = 1346 / 1440


@lru_cache(maxsize=1)
def _templates():
    images = {}
    for location, keys, shape in (("top", CURRENCIES[:2], (23, 23)),
                                  ("footer", CURRENCIES, (19, 17))):
        for key in keys:
            try:
                image = cv2.imdecode(
                    np.fromfile(TEMPLATE_DIR / f"{location}-{key}.png", dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
            except (OSError, cv2.error):
                return None
            if image is None or image.shape != (*shape, 3):
                return None
            images[location, key] = image
    return images


def _top_icons(frame, templates):
    anchors = {}
    top, bottom = (round(v * WORK_HEIGHT) for v in TOP_ICON_Y)
    for key, band in zip(CURRENCIES, TOP_ICON_BANDS):
        left, right = (round(v * WORK_WIDTH) for v in band)
        reference = templates["top", key]
        scores = cv2.matchTemplate(frame[top:bottom, left:right], reference,
                                   cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        scores[:, max(0, x - 10):x + 11] = -1
        tile = frame[top + y:top + y + 23, left + x:left + x + 23]
        error = np.abs(tile.astype(float) - reference)
        # Correlation alone can accept a partially covered icon or a second copy.
        if (score < .97 or scores.max() > .88 or error.mean() > 15
                or error.mean(axis=2).max() > 95):
            return None
        anchors[key] = (left + x + 11, top + y + 11)
    return anchors


def _footer_complete(frame, box, view, left, y, bg):
    if box.width / view.width > .07:
        return False
    label_left = round(box.x / view.width * WORK_WIDTH)
    if not 0 <= label_left < left < round(FOOTER_END * WORK_WIDTH):
        return False
    label = frame[y - 12:y + 14, label_left:left]
    ink = label[np.abs(label.astype(float) - bg).max(axis=2) > 32]
    # A title OCR box may absorb a cost icon. Its ink must stay monochrome.
    if ink.size and (ink.max() > 232 or np.ptp(ink.astype(int), axis=1).max() > 45):
        return False
    end = round(FOOTER_END * WORK_WIDTH)
    for row in frame[y - 12:y + 14]:
        bright = np.flatnonzero(row[end:round(.962 * WORK_WIDTH)].min(axis=1) > 140)
        if not len(bright):
            return False
        right = end + bright[-1]
        if not 1352 / 1440 <= right / WORK_WIDTH <= 1365 / 1440:
            return False
        # Ignore the outer two pixels of the button's rounded border.
        rim = row[end:right - 2].astype(float)
        if len(rim) and (np.abs(rim - bg).max(axis=1) > 36).any():
            return False
    return True


def _icon_score(frame, candidate, cx, cy):
    reference = frame[cy - 5 : cy + 6, cx - 5 : cx + 6]
    if reference.shape[:2] != (11, 11) or np.ptp(reference) < 32:
        return 0.0
    return max(
        float(cv2.matchTemplate(candidate, cv2.resize(reference, (size, size)),
                                cv2.TM_CCOEFF_NORMED).max())
        for size in (7, 9, 11)
    )


def footer_costs(view, recognize):
    if (not view.settlement_page or view.button_enabled is not True or view.paid
            or top_banner_present(view.frame)):
        return None
    box = view.button_box
    # Work at the recording's scale so glyph widths and matching windows are comparable.
    frame = cv2.resize(view.frame[:, :, :3], (WORK_WIDTH, WORK_HEIGHT),
                       interpolation=cv2.INTER_AREA)
    templates = _templates()
    anchors = _top_icons(frame, templates) if templates else None
    if anchors is None:
        return None
    left = round((box.x + box.width) * WORK_WIDTH / view.width) + 2
    y = round(view.button[1] * WORK_HEIGHT)
    strip = frame[y - 12 : y + 14, left:round(FOOTER_END * WORK_WIDTH)]
    if strip.size == 0:
        return None
    bg = np.median(strip, axis=(0, 1))
    if not _footer_complete(frame, box, view, left, y, bg):
        return None
    ink = np.abs(strip.astype(float) - bg).max(axis=2) > 32
    cols = np.flatnonzero(ink.any(axis=0))
    if not len(cols):
        return {}
    runs = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1)
    groups = []
    for run in runs:
        pixels = strip[:, run][ink[:, run]]
        # Digits are dark monochrome ink. Each illustrated currency icon has a
        # white highlight or a colored core, even when OCR joins adjacent prices.
        if pixels.max() > 232 or np.ptp(pixels.astype(int), axis=1).max() > 45:
            mid = left + round(float(run.mean()))
            candidate = frame[y - 10 : y + 12, mid - 11 : mid + 12]
            hsv = cv2.cvtColor(candidate, cv2.COLOR_BGR2HSV)
            colored = hsv[:, :, 1] >= 55
            hue = hsv[:, :, 0]
            if (colored & (hue < 35)).sum() >= 5:
                key = "torch"
                row = view.row(ROW_STONE)
                if not row:
                    return None
                row_y = round((row[1] + 0.01) * 812)
                row_x = round(0.897 * 1440)
                tile = frame[row_y - 8 : row_y + 9, row_x : round(0.927 * 1440)]
                tint = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
                yy, xx = np.where(
                    (tint[:, :, 0] < 35) & (tint[:, :, 1] > 90) & (tint[:, :, 2] > 110)
                )
                if len(xx) < 5:
                    return None
                cx, cy = row_x + round(xx.mean()), row_y - 8 + round(yy.mean())
                score = _icon_score(frame, candidate, cx, cy)
            else:
                # The dispatch material has a turquoise center. The rice bowl has a blue rim.
                turquoise = ((hue >= 55) & (hue <= 100) & (hsv[:, :, 1] >= 65)
                             & (hsv[:, :, 2] >= 90)).sum()
                if 0 < turquoise < 4:
                    return None
                key = "base" if turquoise >= 4 else "rice"
                cx, cy = anchors[key]
                score = _icon_score(frame, candidate, cx, cy)
            tile = frame[y - 12:y + 14, mid - 12:mid + 13]
            matches = [float(cv2.matchTemplate(tile, templates["footer", currency],
                                              cv2.TM_CCOEFF_NORMED).max())
                       for currency in CURRENCIES]
            index = CURRENCIES.index(key)
            if (matches[index] < .90
                    or matches[index] - max(s for i, s in enumerate(matches) if i != index) < .08
                    or (groups and index <= CURRENCIES.index(groups[-1][0]))):
                return None
            if score < 0.58:
                return None
            groups.append((key, []))
        elif not groups:
            return None
        else:
            groups[-1][1].extend((run[0], run[-1]))
    costs = {}
    for key, digits in groups:
        if not digits or key in costs:
            return None
        lo, hi = digits[0], digits[-1] + 1
        ys = np.flatnonzero(ink[:, lo:hi].any(axis=1))
        crop = strip[max(0, ys[0] - 2) : ys[-1] + 3, max(0, lo - 2) : hi + 2]
        reads = recognize([crop])
        if len(reads) != 1 or reads[0][1] < 0.8:
            return None
        number = parse_amount(reads[0][0])
        if number is None or number <= 0:
            return None
        costs[key] = number
    return costs
