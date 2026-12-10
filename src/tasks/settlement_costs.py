"""Read each footer amount between its currency icon and the next icon."""

import cv2
import numpy as np

from src.tasks.daily_settlement_vision import ROW_STONE, parse_amount


def _top_bar_icon_center(frame, key):
    cy = round(0.0456 * 812)
    cx = round((0.6472 if key == "base" else 0.7236) * 1440)
    x0, x1 = (round(0.605 * 1440), round(0.670 * 1440)) if key == "base" else (
        round(0.695 * 1440), round(0.750 * 1440)
    )
    y0, y1 = 26, 48
    strip = frame[y0:y1, x0:x1]
    bright = strip.max(axis=2) > 120
    cols = np.flatnonzero(bright.any(axis=0))
    if not len(cols):
        return cx, cy
    for run in np.split(cols, np.where(np.diff(cols) > 1)[0] + 1):
        if len(run) < 10:
            continue
        pixels = strip[:, run][bright[:, run]]
        if np.ptp(pixels.astype(int), axis=1).max() > 25:
            ys = np.flatnonzero(bright[:, run].any(axis=1))
            return x0 + round(float(run.mean())), y0 + round(float(ys.mean()))
    return cx, cy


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
    if not view.settlement_page or view.button_enabled is not True:
        return None
    box = view.button_box
    # Work at the recording's scale so glyph widths and matching windows are comparable.
    frame = cv2.resize(view.frame[:, :, :3], (1440, 812), interpolation=cv2.INTER_AREA)
    left = round((box.x + box.width) * 1440 / view.width) + 2
    y = round(view.button[1] * 812)
    strip = frame[y - 12 : y + 14, left:1346]
    if strip.size == 0:
        return None
    bg = np.median(strip, axis=(0, 1))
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
                cx, cy = _top_bar_icon_center(frame, key)
                score = _icon_score(frame, candidate, cx, cy)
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
