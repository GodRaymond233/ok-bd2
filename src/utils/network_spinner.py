"""Detect the client's screen-centre "request in flight" spinner.

The result may only delay or refuse an input. It never proves that an earlier
click was lost, so it must not be used as a reason to send a consuming click again.
"""

from time import monotonic

import cv2
import numpy as np

from src.utils.calibration import FHD_1080

SPINNER_CENTER = (0.5, 420 / FHD_1080.height)
RING_MIN_COVERAGE = 0.70
STAR_MIN_CONTRAST = 20.0
NETWORK_IDLE_TIMEOUT = 20.0
NETWORK_IDLE_FRAMES = 2
NETWORK_IDLE_INTERVAL = 0.25
MIN_CROP_SIZE = 24
SAMPLE_CENTERS = (34.0, 35.5, 37.0)
STAR_RADII = (0, 1.5, 3)

# Offsets inside a 72x72 patch normalised to a 1080-pixel-high client.
_HALF, _RADIUS, _GAP, _RIDGE = 36, 21.5, 6.5, 5.0
_ANGLES = np.deg2rad(np.arange(0, 360, 5))
_COS, _SIN = np.cos(_ANGLES), np.sin(_ANGLES)


def spinner_evidence(frame) -> tuple[float, float]:
    """Measure the request-in-flight spinner at the fixed screen-center position.

    @param frame BGR game screenshot array.
    @returns Tuple ``(ring_coverage, center_star_contrast)`` in ``(0..1, float)``.
    """
    height, width = frame.shape[:2]
    scale = height / FHD_1080.height
    size = round(2 * _HALF * scale)
    left = round(SPINNER_CENTER[0] * width - _HALF * scale)
    top = round(SPINNER_CENTER[1] * height - _HALF * scale)
    crop = frame[max(0, top):top + size, max(0, left):left + size, :3]
    if size < MIN_CROP_SIZE or crop.shape[:2] != (size, size):
        return 0.0, 0.0
    crop = cv2.resize(
        crop, (2 * _HALF, 2 * _HALF),
        interpolation=cv2.INTER_AREA if scale > 1 else cv2.INTER_LINEAR,
    )
    # Only white overlays raise the darkest channel; the green HP bar here does not.
    gray = cv2.GaussianBlur(crop.min(axis=2).astype(np.float32), (0, 0), 0.7)

    def circle(cx, cy, radius):
        return cv2.remap(
            gray, (cx + radius * _COS).astype(np.float32)[None],
            (cy + radius * _SIN).astype(np.float32)[None], cv2.INTER_LINEAR,
        )[0]

    best = (0.0, 0.0)
    for cx in SAMPLE_CENTERS:
        for cy in SAMPLE_CENTERS:
            ring = circle(cx, cy, _RADIUS)
            sides = np.maximum(circle(cx, cy, _RADIUS - _GAP), circle(cx, cy, _RADIUS + _GAP))
            coverage = float((ring - sides > _RIDGE).mean())
            star = float(
                np.mean([circle(cx, cy, radius).mean() for radius in STAR_RADII])
                - np.median(np.r_[circle(cx, cy, 9.5), circle(cx, cy, 12)])
            )
            best = max(best, (coverage, star))
    return best


def network_spinner_visible(frame) -> bool:
    """Return whether the network request spinner passes ring and star thresholds.

    @param frame BGR game screenshot array.
    @returns ``True`` if the spinner is confidently visible.
    """
    coverage, star = spinner_evidence(frame)
    return coverage >= RING_MIN_COVERAGE and star >= STAR_MIN_CONTRAST


def wait_network_idle(capture, sleep, timeout=NETWORK_IDLE_TIMEOUT) -> bool | None:
    """Wait until an active network spinner clears across consecutive frames.

    @param capture Callable returning the latest BGR screenshot.
    @param sleep Callable sleeping between spinner checks.
    @param timeout Maximum wait duration in seconds.
    @returns ``None`` if no spinner initially, ``True`` once cleared, ``False`` on timeout.
    """
    end_at = monotonic() + timeout
    if not network_spinner_visible(capture()):
        return None
    clear = 0
    while monotonic() < end_at:
        sleep(NETWORK_IDLE_INTERVAL)
        clear = 0 if network_spinner_visible(capture()) else clear + 1
        if clear >= NETWORK_IDLE_FRAMES:
            return True
    return False
