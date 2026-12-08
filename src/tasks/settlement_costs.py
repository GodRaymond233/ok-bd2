"""Read each footer amount between its currency icon and the next icon."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.tasks.daily_settlement_vision import parse_amount
from src.utils.top_banner import top_banner_present

WORK_WIDTH, WORK_HEIGHT = 1440, 812
CURRENCIES = ("base", "rice", "torch")
TEMPLATE_DIR = (Path(__file__).resolve().parents[2] / "recognition-assets"
                / "template-assets" / "daily_settlement")


@lru_cache(maxsize=1)
def _templates():
    images = {}
    for key in CURRENCIES:
        try:
            image = cv2.imdecode(
                np.fromfile(TEMPLATE_DIR / f"footer-{key}.png", dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
        except (OSError, cv2.error):
            return None
        if image is None or image.shape != (19, 17, 3):
            return None
        images[key] = image
    return images


def _button_right(frame, label_left, label_right, y):
    # Find the capsule in the current frame; its width changes with cost digits.
    top, bottom = max(0, y - 20), min(WORK_HEIGHT, y + 22)
    start, end = max(0, label_left - 60), round(.98 * WORK_WIDTH)
    white = (frame[top:bottom, start:end].min(axis=2) > 140).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    candidates = [start + x + w for x, by, w, h, area in stats[1:]
                  if start + x <= label_left < label_right < start + x + w
                  and by <= y - top < by + h and h >= 25 and area >= w * h * .5
                  and x + w < end - start]
    if len(candidates) != 1:
        return None
    right = int(candidates[0])
    # A fully visible rounded capsule recedes above and below the center line.
    # A straight cut through its cost text cannot establish a complete price.
    if all(frame[row, right - 3].min() > 140 for row in (y - 18, y + 18)):
        return None
    return right


def footer_costs(view, recognize):
    if (not view.settlement_page or view.button_enabled is not True or view.paid
            or top_banner_present(view.frame)):
        return None
    box = view.button_box
    if box is None or box.width / view.width > .07:
        return None
    # Work at the recording's scale so glyph widths and matching windows are comparable.
    frame = cv2.resize(view.frame[:, :, :3], (WORK_WIDTH, WORK_HEIGHT),
                       interpolation=cv2.INTER_AREA)
    templates = _templates()
    if templates is None:
        return None
    left = round((box.x + box.width) * WORK_WIDTH / view.width) + 2
    label_left = round(box.x * WORK_WIDTH / view.width)
    y = round(view.button[1] * WORK_HEIGHT)
    if not (20 <= y < WORK_HEIGHT - 22):
        return None
    right = _button_right(frame, label_left, left, y)
    if right is None or right - 6 <= left:
        return None
    strip = frame[y - 12:y + 14, left:right - 6]
    if strip.size == 0:
        return None
    bg = np.median(strip, axis=(0, 1))
    label = frame[y - 12:y + 14, label_left:left]
    label_ink = label[np.abs(label.astype(float) - bg).max(axis=2) > 32]
    if label_ink.size and (label_ink.max() > 232
                           or np.ptp(label_ink.astype(int), axis=1).max() > 45):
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
            tile = frame[y - 12:y + 14, mid - 12:mid + 13]
            matches = [float(cv2.matchTemplate(tile, templates[currency],
                                              cv2.TM_CCOEFF_NORMED).max())
                       for currency in CURRENCIES]
            index = int(np.argmax(matches))
            key = CURRENCIES[index]
            if (matches[index] < .80
                    or matches[index] - max(s for i, s in enumerate(matches) if i != index) < .12
                    or any(existing == key for existing, _ in groups)):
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
