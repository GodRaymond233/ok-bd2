from difflib import SequenceMatcher


def normalize_ocr_text(value: object, *, alnum_only: bool = False) -> str:
    """Normalize OCR text while preserving the punctuation used by regex callers.

    @param value Raw OCR string or object convertible with ``str()``.
    @param alnum_only When True, strip all non-alphanumeric characters.
    @returns Lowercased text without whitespace (or punctuation when ``alnum_only``).
    """
    lowered = str(value).lower()
    if alnum_only:
        return "".join(character for character in lowered if character.isalnum())
    return "".join(lowered.split())


def normalize_ui_label(value: object) -> str:
    """Allow separators on navigation labels, retaining digits and currency symbols."""
    return normalize_ocr_text(value).translate(_LABEL_SEPARATORS)


_LABEL_SEPARATORS = str.maketrans("", "", "·•‧・.,，。、!！?？:：|｜丨")


def ui_label_center_x(name, target, neighbors, box, center_x, width):
    """Interpolate only inside a unique sequence of known neighboring labels."""
    if name.count(target) != 1 or width <= 0:
        return None
    if name == target:
        return center_x
    left, right = name.split(target)
    for part in (left, right):
        while part:
            token = next((word for word in neighbors if part.startswith(word)), None)
            if not token:
                return None
            part = part[len(token):]
    ratio = (len(left) + len(target) / 2) / len(name)
    return center_x + (ratio - 0.5) * box.width / width


def fuzzy_substring_match(
    normalized_text: str,
    normalized_keyword: str,
    minimum_ratio: float,
) -> bool:
    """Match a normalized keyword against similarly sized windows of OCR text.

    @param normalized_text Normalized OCR haystack string.
    @param normalized_keyword Normalized keyword needle string.
    @param minimum_ratio Minimum ``SequenceMatcher`` similarity ratio (clamped to ``0.01..1.0``).
    @returns ``True`` if an exact or sufficiently similar substring window matches.
    """
    if not normalized_text or not normalized_keyword:
        return False
    if normalized_keyword in normalized_text:
        return True

    ratio = max(0.01, min(1.0, float(minimum_ratio)))
    keyword_length = len(normalized_keyword)
    minimum_window = max(1, round(keyword_length * ratio))
    maximum_window = max(minimum_window, round(keyword_length / ratio))
    maximum_window = min(maximum_window, len(normalized_text))

    for window_length in range(minimum_window, maximum_window + 1):
        for start in range(len(normalized_text) - window_length + 1):
            window = normalized_text[start : start + window_length]
            if SequenceMatcher(None, normalized_keyword, window).ratio() >= ratio:
                return True
    return False


def keyword_match_count(
    text: object,
    keywords: list[str] | tuple[str, ...],
    *,
    alnum_only: bool = False,
    fuzzy_ratio: float | None = None,
) -> int:
    """Count unique configured keywords present in OCR text.

    OCR 只识别简体中文（2026-08-29 用户决策，取消繁体识别）：关键字与 OCR 文本
    均按简体精确/模糊匹配，不再做繁转简归一。

    @param text Raw OCR text.
    @param keywords Iterable of simplified-Chinese keywords to search for.
    @param alnum_only When True, normalize using alphanumeric characters only.
    @param fuzzy_ratio Optional similarity ratio enabling fuzzy substring matching.
    @returns Number of configured keywords matching ``text``.
    """
    normalized_text = normalize_ocr_text(text, alnum_only=alnum_only)
    matches = 0
    for keyword in keywords:
        normalized_keyword = normalize_ocr_text(keyword, alnum_only=alnum_only)
        if fuzzy_ratio is None:
            matched = bool(normalized_keyword and normalized_keyword in normalized_text)
        else:
            matched = fuzzy_substring_match(
                normalized_text,
                normalized_keyword,
                fuzzy_ratio,
            )
        matches += int(matched)
    return matches


def ocr_box_geometry(box: object) -> tuple[float, float, float, float] | None:
    """Extract ``(x, y, width, height)`` floats from an OCR box or ``box.box`` fallback.

    @param box OCR result object exposing ``x/y/width/height`` attributes or a 4-tuple ``box``.
    @returns ``(x, y, width, height)`` in frame pixels, or ``None`` if coordinates are missing.
    """
    values = [getattr(box, key, None) for key in ("x", "y", "width", "height")]
    if any(value is None for value in values):
        raw_box = getattr(box, "box", None)
        if raw_box is None or len(raw_box) < 4:
            return None
        values = list(raw_box[:4])
    try:
        x, y, width, height = (float(value) for value in values)
    except (TypeError, ValueError):
        return None
    return x, y, width, height


def ocr_box_center(
    box: object,
    *,
    require_positive_size: bool = False,
) -> tuple[float, float] | None:
    """Return the floating-point center ``(cx, cy)`` of an OCR box in pixels.

    @param box OCR result object.
    @param require_positive_size Reject zero/negative width or height boxes when True.
    @returns ``(cx, cy)`` in pixels, or ``None`` if geometry is invalid.
    """
    geometry = ocr_box_geometry(box)
    if geometry is None:
        return None
    x, y, width, height = geometry
    if require_positive_size and (width <= 0 or height <= 0):
        return None
    return x + width / 2.0, y + height / 2.0


def ocr_box_pixel_center(
    box: object,
    *,
    require_positive_size: bool = False,
) -> tuple[int, int] | None:
    """Return the rounded integer pixel center ``(cx, cy)`` of an OCR box.

    @param box OCR result object.
    @param require_positive_size Reject zero/negative width or height boxes when True.
    @returns ``(round(cx), round(cy))`` in pixels, or ``None`` if geometry is invalid.
    """
    center = ocr_box_center(box, require_positive_size=require_positive_size)
    if center is None:
        return None
    return round(center[0]), round(center[1])


def ocr_box_relative_center(
    box: object,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float] | None:
    """Return the normalized ``(0..1, 0..1)`` center of an OCR box within a frame.

    @param box OCR result object.
    @param frame_width Frame width in pixels.
    @param frame_height Frame height in pixels.
    @returns Normalized ``(rx, ry)`` center, or ``None`` if dimensions or box are invalid.
    """
    if frame_width <= 0 or frame_height <= 0:
        return None
    center = ocr_box_center(box)
    if center is None:
        return None
    return center[0] / frame_width, center[1] / frame_height
