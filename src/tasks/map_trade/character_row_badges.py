"""Recognize numbered badges and playing bars within the character cartridge row."""

from functools import lru_cache
from pathlib import Path

import cv2

from src.tasks.map_trade.models import MatchResult
from src.tasks.map_trade.navigator_constants import (
    CHARACTER_BADGE_MIN_MARGIN,
    CHARACTER_BADGE_MIN_SCORE,
    EVENT_IDLE_MAX_RATIO,
    EVENT_PLAYING_BAR_OFFSET,
    EVENT_PLAYING_MIN_RATIO,
    EVENT_ROW_BADGE_SPECS,
    StoryBadgeCandidate,
    StoryBadgeDetection,
)
from src.utils.calibration import FHD_1080
from src.utils.image_utils import read_template_image, resize_template, template_match_response


@lru_cache(maxsize=64)
def _templates(spec):
    path = (Path(__file__).resolve().parents[3] / "recognition-assets/template-assets"
            / spec.file_name)
    image = read_template_image(path)
    if image is None:
        return ()
    return tuple(resize_template(image[:, :, :3], scale) for scale in spec.scale_ratios)


def _reference_band(frame, row):
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3 or frame.shape[0] < 100:
        return None
    factor = frame.shape[0] / FHD_1080.height
    top, bottom = (round(row.offset(dy) * frame.shape[0]) for dy in (35, 92))
    if top < 0 or bottom > frame.shape[0] or top >= bottom:
        return None
    band = cv2.resize(frame[top:bottom, :, :3], (round(frame.shape[1] / factor), 57),
                      interpolation=cv2.INTER_AREA if factor > 1 else cv2.INTER_CUBIC)
    return band, factor, top


def _rank(band, factor, top, center, specs):
    x, y = center
    left, right = max(0, round(x - 27)), min(band.shape[1], round(x + 27))
    upper, lower = max(0, round(y - 27)), min(band.shape[0], round(y + 27))
    region = band[upper:lower, left:right]
    ranked = []
    for number, spec in specs:
        templates = _templates(spec)
        if not templates:
            return None
        best = None
        for template in templates:
            height, width = template.shape[:2]
            if region.shape[0] < height or region.shape[1] < width:
                continue
            _, score, _, location = cv2.minMaxLoc(template_match_response(region, template))
            if best is None or score > best.score:
                anchor = (round((left + location[0] + width / 2) * factor),
                          top + round((upper + location[1] + height / 2) * factor))
                side = max(1, round(29 * factor))
                best = MatchResult(float(score), (anchor[0] - side // 2, anchor[1] - side // 2),
                                   (side, side), scale=factor, pixel_score=score, zncc_score=score)
        if best is None:
            return None
        ranked.append(StoryBadgeCandidate(number, best))
    ranked.sort(key=lambda candidate: candidate.result.score, reverse=True)
    if len(ranked) < 2:
        return None
    detection = StoryBadgeDetection(ranked[0], ranked[1])
    if (detection.best.result.score < CHARACTER_BADGE_MIN_SCORE
            or detection.margin < CHARACTER_BADGE_MIN_MARGIN):
        return None
    return detection


def rank_badges_at(frame, center, row, specs=EVENT_ROW_BADGE_SPECS):
    band = _reference_band(frame, row)
    if band is None:
        return None
    image, factor, top = band
    return _rank(image, factor, top, (center[0] / factor, (center[1] - top) / factor), specs)


def badges_in_row(frame, row, specs=EVENT_ROW_BADGE_SPECS):
    """Slide across the row, then discriminate every peak against every known number."""
    prepared = _reference_band(frame, row)
    if prepared is None:
        return ()
    band, factor, top = prepared
    found = []
    for number, spec in specs:
        templates = _templates(spec)
        if not templates:
            return None
        for template in templates:
            height, width = template.shape[:2]
            response = template_match_response(band, template)
            while True:
                _, score, _, location = cv2.minMaxLoc(response)
                if score < CHARACTER_BADGE_MIN_SCORE:
                    break
                x, y = location
                response[max(0, y - 14):y + 15, max(0, x - 14):x + 15] = -1
                center = (x + width / 2, y + height / 2)
                source_x = center[0] * factor
                if any(abs(source_x - candidate.best.result.center[0]) < 20 * factor
                       for candidate in found):
                    continue
                detection = _rank(band, factor, top, center, specs)
                if detection is not None and detection.best.number == number:
                    found.append(detection)
    return tuple(sorted(found, key=lambda detection: detection.best.result.center[0]))


MIN_CLIPPED_PLAYING_BAR_WIDTH = 12


def _yellow(frame):
    hsv = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2HSV)
    rich_gold = cv2.inRange(hsv, (15, 90, 100), (40, 255, 255))
    # 「游戏中」底条高光脉动峰值会过曝成亮白金色（H≈25-26, S≈50-77, V≈250），
    # 而空闲底条为冷蓝白（H≈110）或纯白（S≈0），高亮度暖金色区间互不相交。
    bright_gold = cv2.inRange(hsv, (15, 40, 200), (40, 255, 255))
    return (rich_gold | bright_gold) != 0


def playing_state(frame, badge_center, row):
    factor = frame.shape[0] / FHD_1080.height
    x, y = badge_center
    dx1, dy1, dx2, dy2 = EVENT_PLAYING_BAR_OFFSET
    left, right = round(x + dx1 * factor), round(x + dx2 * factor)
    top, bottom = round(y + dy1 * factor), round(y + dy2 * factor)
    if left < 0 or top < 0 or bottom > frame.shape[0]:
        return "unknown"
    if right > frame.shape[1]:
        visible_right = frame.shape[1]
        if visible_right - left < max(1, round(MIN_CLIPPED_PLAYING_BAR_WIDTH * factor)):
            return "unknown"
        right = visible_right
    ratio = float(_yellow(frame[top:bottom, left:right]).mean())
    if ratio >= EVENT_PLAYING_MIN_RATIO:
        return "playing"
    return "idle" if ratio <= EVENT_IDLE_MAX_RATIO else "unknown"


def playing_badges(frame, row, badges):
    """Return playing identities plus uncertainty from unrecognized or clipped cards."""
    playing = tuple(badge for badge in badges
                    if playing_state(frame, badge.best.result.center, row) == "playing")
    factor = frame.shape[0] / FHD_1080.height
    top, bottom = (round(row.offset(63 + dy) * frame.shape[0]) for dy in (76, 82))
    if top < 0 or bottom > frame.shape[0] or top >= bottom:
        return playing, True
    yellow = _yellow(frame[top:bottom])
    for badge in playing:
        center = badge.best.result.center[0]
        left, right = max(0, round(center - 5 * factor)), round(center + 110 * factor)
        yellow[:, left:right] = False
    uncertain = bool(yellow.any()) or any(
        playing_state(frame, badge.best.result.center, row) == "unknown" for badge in badges
    )
    return playing, uncertain
