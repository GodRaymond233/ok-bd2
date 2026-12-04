"""Detect the colored mission notifications that cover the middle of the top bar."""

import cv2


def top_banner_present(frame):
    """Return the banner's horizontal span in client ratios, or None."""
    if frame is None or not frame.size:
        return None
    h, w = frame.shape[:2]
    band = frame[round(0.028 * h) : round(0.062 * h), :, :3]
    if not band.size:
        return None
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    columns = ((hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 70)).mean(axis=0) >= 0.5
    if columns[round(0.25 * w) : round(0.75 * w)].mean() < 0.5:
        return None
    # Text and glints split the colored band; the measured outer edges include them.
    return 0.219, 0.781
