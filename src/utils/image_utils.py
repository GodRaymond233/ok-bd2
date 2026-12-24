from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, isfinite, prod
from pathlib import Path
from statistics import fmean, median

import cv2
import numpy as np

from src.utils.calibration import FHD_1080

RESIZED_TEMPLATE_CACHE_ENTRIES = 128
RESIZED_TEMPLATE_CACHE_MAX_ENTRY_BYTES = 128 * 1024


def read_template_image(path: str | Path) -> np.ndarray | None:
    """Read all template channels, including from Unicode paths on Windows."""
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        if encoded.size == 0:
            return None
        return cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    except (OSError, cv2.error):
        return None


def green_mask_from_template(
    template: np.ndarray,
    tolerance: int = 0,
) -> np.ndarray:
    """Build the project green-screen mask (plus transparent alpha) for a crop."""

    if template.ndim < 3:
        return np.full(template.shape[:2], 255, dtype=np.uint8)

    color = template[:, :, :3]
    tolerance = max(0, int(tolerance))
    green_pixels = (
        (color[:, :, 0] <= tolerance)
        & (color[:, :, 1] >= 255 - tolerance)
        & (color[:, :, 2] <= tolerance)
    )
    if template.shape[2] >= 4:
        green_pixels |= template[:, :, 3] == 0
    return np.where(green_pixels, 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class PixelValidMatch:
    """Highest template-score candidate that also passes pixel validation."""

    score: float
    pixel_score: float
    location: tuple[int, int]
    zncc_score: float = -1.0


@dataclass(frozen=True)
class TemplateCandidate:
    """A response peak with all structural evidence retained."""

    score: float
    pixel_score: float
    zncc_score: float
    gradient_zncc_score: float
    edge_score: float
    location: tuple[int, int]


@dataclass(frozen=True)
class StableMatchObservation:
    """One valid template hit within a temporal stabilization window."""

    sample_index: int
    center: tuple[int, int]
    score: float
    pixel_score: float


@dataclass(frozen=True)
class StableMatchConsensus:
    """A spatially stable cluster selected from multiple captured frames."""

    center: tuple[int, int]
    hit_count: int
    sample_count: int
    average_score: float
    average_pixel_score: float
    center_spread: float


STABLE_MATCH_SAMPLE_INTERVAL = 0.1
STABLE_MATCH_WINDOW_SAMPLES = 11
STABLE_MATCH_MAX_SAMPLES = 21
STABLE_MATCH_MINIMUM_HITS = 6
STABLE_MATCH_TRAILING_HITS = 3
STABLE_MATCH_CLUSTER_RADIUS_REFERENCE = 24.0
STABLE_MATCH_MAXIMUM_SPREAD_REFERENCE = 12.0


def stable_match_consensus(
    observations: Iterable[StableMatchObservation],
    *,
    sample_count: int,
    cluster_radius: float,
    maximum_center_spread: float,
    minimum_hits: int = STABLE_MATCH_MINIMUM_HITS,
    required_trailing_hits: int = STABLE_MATCH_TRAILING_HITS,
) -> StableMatchConsensus | None:
    """Choose a persistent, high-confidence and spatially stable match cluster."""

    total_samples = max(0, int(sample_count))
    values = tuple(observations)
    if total_samples <= 0 or not values:
        return None

    clusters: list[list[StableMatchObservation]] = []
    for observation in sorted(values, key=lambda value: value.sample_index):
        nearest = None
        nearest_distance = float("inf")
        for cluster in clusters:
            center_x = float(median(value.center[0] for value in cluster))
            center_y = float(median(value.center[1] for value in cluster))
            distance = max(
                abs(observation.center[0] - center_x),
                abs(observation.center[1] - center_y),
            )
            if distance <= cluster_radius and distance < nearest_distance:
                nearest = cluster
                nearest_distance = distance
        if nearest is None:
            clusters.append([observation])
        else:
            nearest.append(observation)

    trailing_start = max(0, total_samples - max(0, int(required_trailing_hits)))
    required_indexes = set(range(trailing_start, total_samples))
    candidates: list[tuple[tuple[float, ...], StableMatchConsensus]] = []
    for cluster in clusters:
        if len(cluster) < max(1, int(minimum_hits)):
            continue
        indexes = {value.sample_index for value in cluster}
        if not required_indexes.issubset(indexes):
            continue
        center_x = float(median(value.center[0] for value in cluster))
        center_y = float(median(value.center[1] for value in cluster))
        spread = max(
            max(abs(value.center[0] - center_x), abs(value.center[1] - center_y))
            for value in cluster
        )
        if spread > maximum_center_spread:
            continue
        average_score = fmean(value.score for value in cluster)
        pixel_scores = [value.pixel_score for value in cluster if value.pixel_score >= 0]
        average_pixel = fmean(pixel_scores) if pixel_scores else average_score
        consensus = StableMatchConsensus(
            center=(round(center_x), round(center_y)),
            hit_count=len(cluster),
            sample_count=total_samples,
            average_score=average_score,
            average_pixel_score=average_pixel,
            center_spread=float(spread),
        )
        candidates.append(
            (
                (
                    float(consensus.hit_count),
                    (average_score + average_pixel) / 2,
                    -consensus.center_spread,
                ),
                consensus,
            )
        )

    if not candidates:
        return None
    return max(candidates, key=lambda value: value[0])[1]


def stabilize_template_match(
    initial_match,
    initial_frame_shape: tuple[int, ...],
    *,
    sample_match: Callable[[], tuple[object, tuple[int, ...]]],
    passes: Callable[[object], bool],
    sleep: Callable[[float], None],
    on_sample: Callable[[object], None] | None = None,
    sample_interval: float = STABLE_MATCH_SAMPLE_INTERVAL,
    window_samples: int = STABLE_MATCH_WINDOW_SAMPLES,
    maximum_samples: int = STABLE_MATCH_MAX_SAMPLES,
    minimum_hits: int = STABLE_MATCH_MINIMUM_HITS,
    required_trailing_hits: int = STABLE_MATCH_TRAILING_HITS,
) -> tuple[StableMatchConsensus, tuple[int, ...]] | None:
    """Observe stable positions in a bounded rolling sample window.

    @param initial_match Initial passing match object exposing ``position``, ``size``, ``score``.
    @param initial_frame_shape Shape tuple of the initial frame.
    @param sample_match Callable returning ``(match, frame_shape)`` for the next sample.
    @param passes Predicate deciding whether a sampled match is valid.
    @param sleep Callable sleeping between samples.
    @param on_sample Optional observer called with every sampled match.
    @param sample_interval Delay in seconds between samples.
    @param window_samples Rolling window size evaluated for consensus.
    @param maximum_samples Maximum total samples before giving up.
    @param minimum_hits Minimum hits required within the rolling window.
    @param required_trailing_hits Required consecutive hits at the tail of the window.
    @returns ``(StableMatchConsensus, last_frame_shape)`` or ``None`` if unstable.
    """

    wanted_window = max(2, int(window_samples))
    wanted_maximum = max(wanted_window, int(maximum_samples))
    samples: list[tuple[object, tuple[int, ...]] | None] = [
        (initial_match, initial_frame_shape)
    ]
    last_shape = initial_frame_shape
    if on_sample is not None:
        on_sample(initial_match)

    for _sample_index in range(1, wanted_maximum):
        sleep(max(0.0, float(sample_interval)))
        result, frame_shape = sample_match()
        last_shape = frame_shape
        if on_sample is not None:
            on_sample(result)
        samples.append((result, frame_shape) if passes(result) else None)
        if len(samples) < wanted_window:
            continue

        window = samples[-wanted_window:]
        observations = []
        for index, value in enumerate(window):
            if value is None:
                continue
            match, _shape = value
            center = (
                int(match.position[0] + match.size[0] // 2),
                int(match.position[1] + match.size[1] // 2),
            )
            observations.append(
                StableMatchObservation(
                    sample_index=index,
                    center=center,
                    score=float(match.score),
                    pixel_score=float(getattr(match, "pixel_score", -1.0)),
                )
            )

        frame_height, frame_width = last_shape[:2]
        client_scale = min(frame_width / FHD_1080.width, frame_height / FHD_1080.height)
        consensus = stable_match_consensus(
            observations,
            sample_count=len(window),
            cluster_radius=max(2.0, STABLE_MATCH_CLUSTER_RADIUS_REFERENCE * client_scale),
            maximum_center_spread=max(
                1.0,
                STABLE_MATCH_MAXIMUM_SPREAD_REFERENCE * client_scale,
            ),
            minimum_hits=minimum_hits,
            required_trailing_hits=required_trailing_hits,
        )
        if consensus is not None:
            return consensus, last_shape

    return None


def sanitize_template_response(response: np.ndarray) -> np.ndarray:
    """Reject non-finite and mathematically invalid normalized scores in place."""

    np.nan_to_num(response, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
    response[(response < -1.000001) | (response > 1.000001)] = -1.0
    return response


def template_match_response(
    search: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Run the project's normalized matcher and return a sanitized response."""

    method = cv2.TM_CCORR_NORMED if mask is not None else cv2.TM_CCOEFF_NORMED
    response = cv2.matchTemplate(search, template, method, mask=mask)
    return sanitize_template_response(response)


def candidate_scales(
    base_scale: float,
    scale_ratios: Iterable[float] = (1.0,),
    minimum: float = 0.2,
) -> list[float]:
    """Build stable template scales from a calibrated client scale."""
    lower_bound = max(0.001, float(minimum))
    return [round(max(lower_bound, float(base_scale) * float(ratio)), 3) for ratio in scale_ratios]


def resize_template(template: np.ndarray, scale: float) -> np.ndarray:
    """Resize a template with interpolation suited to shrinking or enlarging."""
    return resize_template_with_interpolation(template, scale)


def resize_template_with_interpolation(
    template: np.ndarray,
    scale: float,
    interpolation: int | None = None,
) -> np.ndarray:
    """Resize a template, optionally forcing one interpolation kernel."""
    if abs(float(scale) - 1.0) < 0.001:
        return template
    if interpolation is None:
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return _resize_template_image(template, scale, interpolation)


def resize_mask(mask: np.ndarray | None, scale: float) -> np.ndarray | None:
    """Resize a template mask without introducing interpolated mask values."""
    if mask is None or abs(float(scale) - 1.0) < 0.001:
        return mask
    return _resize_template_image(mask, scale, cv2.INTER_NEAREST)


def _resize_template_image(image: np.ndarray, scale: float, interpolation: int) -> np.ndarray:
    if isfinite(scale) and scale > 0:
        height, width = image.shape[:2]
        output_bytes = (ceil(height * scale) * ceil(width * scale)
                        * prod(image.shape[2:]) * image.dtype.itemsize)
        if image.nbytes + output_bytes <= RESIZED_TEMPLATE_CACHE_MAX_ENTRY_BYTES:
            # Content keys also handle mutable templates and non-contiguous crops.
            # Return an owned result so consumers cannot change a cached match input.
            return _cached_template_resize(
                image.tobytes(), image.shape, image.dtype.str, scale, interpolation,
            ).copy()
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)


@lru_cache(maxsize=RESIZED_TEMPLATE_CACHE_ENTRIES)
def _cached_template_resize(
    raw_bytes: bytes, shape: tuple[int, ...], dtype: str, scale: float, interpolation: int,
) -> np.ndarray:
    image = np.frombuffer(raw_bytes, dtype=dtype).reshape(shape)
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)


def to_gray(image: np.ndarray) -> np.ndarray:
    """Return a gray image from gray, BGR, or BGRA input."""
    if image.ndim == 2:
        return image
    if image.ndim != 3 or image.shape[2] not in {3, 4}:
        raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")
    conversion = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(image, conversion)


def pixel_similarity(
    region: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Return normalized absolute-difference similarity, optionally under a mask."""
    if region.shape != template.shape:
        return -1.0
    difference = np.abs(region.astype(np.float32) - template.astype(np.float32))
    if mask is not None:
        active = mask > 0
        if not np.any(active):
            return -1.0
        difference = difference[active]
    return float(1.0 - np.mean(difference) / 255.0)


def masked_zncc(
    region: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Return zero-mean normalized correlation under an optional binary mask."""

    if region.shape != template.shape:
        return -1.0

    region_values = region.astype(np.float64, copy=False)
    template_values = template.astype(np.float64, copy=False)
    if mask is not None:
        if mask.shape != region.shape:
            return -1.0
        active = mask > 0
        if np.count_nonzero(active) < 2:
            return -1.0
        region_values = region_values[active]
        template_values = template_values[active]
    else:
        region_values = region_values.reshape(-1)
        template_values = template_values.reshape(-1)
        if region_values.size < 2:
            return -1.0

    region_centered = region_values - np.mean(region_values)
    template_centered = template_values - np.mean(template_values)
    denominator = float(
        np.linalg.norm(region_centered) * np.linalg.norm(template_centered)
    )
    if not np.isfinite(denominator) or denominator <= np.finfo(np.float64).eps:
        return -1.0

    score = float(np.dot(region_centered, template_centered) / denominator)
    return float(np.clip(score, -1.0, 1.0))


def _gradient_magnitude(image: np.ndarray) -> np.ndarray:
    gray = to_gray(image).astype(np.float32, copy=False)
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gradient_x, gradient_y)


def gradient_zncc(
    region: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Compare local edge strength while ignoring absolute brightness."""

    if region.shape != template.shape:
        return -1.0
    region_gradient = _gradient_magnitude(region)
    template_gradient = _gradient_magnitude(template)
    return masked_zncc(region_gradient, template_gradient, mask)


def edge_consistency(
    region: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    tolerance: int = 1,
) -> float:
    """Return a tolerant F1 score for the two binary edge maps."""

    if region.shape != template.shape:
        return -1.0
    region_gray = to_gray(region)
    template_gray = to_gray(template)
    region_edges = cv2.Canny(region_gray, 40, 120) > 0
    template_edges = cv2.Canny(template_gray, 40, 120) > 0
    if mask is not None:
        if mask.shape != region_edges.shape:
            return -1.0
        active = mask > 0
        region_edges &= active
        template_edges &= active
    template_count = int(np.count_nonzero(template_edges))
    region_count = int(np.count_nonzero(region_edges))
    if template_count == 0 or region_count == 0:
        return 0.0

    # Dilating only for overlap tolerates resize displacement while keeping
    # the score sensitive to a wrong shape. Calibrated callers may scale the
    # default one-pixel tolerance with the client resolution.
    diameter = 2 * max(1, int(tolerance)) + 1
    kernel = np.ones((diameter, diameter), dtype=np.uint8)
    region_dilated = cv2.dilate(region_edges.astype(np.uint8), kernel) > 0
    template_dilated = cv2.dilate(template_edges.astype(np.uint8), kernel) > 0
    true_positive = min(
        int(np.count_nonzero(template_edges & region_dilated)),
        int(np.count_nonzero(region_edges & template_dilated)),
    )
    precision = true_positive / region_count
    recall = true_positive / template_count
    if precision + recall <= 0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def template_candidate_evidence(
    region: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Return pixel, raw ZNCC, gradient ZNCC and edge evidence."""

    return (
        pixel_similarity(region, template, mask),
        masked_zncc(region, template, mask),
        gradient_zncc(region, template, mask),
        edge_consistency(region, template, mask),
    )


def _iter_response_peaks(
    response: np.ndarray,
    template_shape: tuple[int, ...],
    template_threshold: float,
    center_bounds: tuple[int, int, int, int] | None,
    suppression_radius: int | tuple[int, int] | None,
    maximum_candidates: int,
) -> Iterator[tuple[float, tuple[int, int]]]:
    """Yield independent peaks in score order within the permitted center region."""
    if response.ndim != 2 or response.size == 0:
        return
    working = sanitize_template_response(response.copy())
    height, width = template_shape[:2]
    if center_bounds is not None:
        center_left, center_top, center_right, center_bottom = center_bounds
        x_start = max(0, int(np.ceil(center_left - width / 2)))
        y_start = max(0, int(np.ceil(center_top - height / 2)))
        x_stop = min(working.shape[1], int(np.ceil(center_right - width / 2)))
        y_stop = min(working.shape[0], int(np.ceil(center_bottom - height / 2)))
        if x_start >= x_stop or y_start >= y_stop:
            return
        allowed = np.full(working.shape, -1.0, dtype=working.dtype)
        allowed[y_start:y_stop, x_start:x_stop] = working[y_start:y_stop, x_start:x_stop]
        working = allowed

    if suppression_radius is None:
        suppression_x = max(2, width // 2)
        suppression_y = max(2, height // 2)
    elif isinstance(suppression_radius, tuple):
        suppression_x = max(1, int(suppression_radius[0]))
        suppression_y = max(1, int(suppression_radius[1]))
    else:
        suppression_x = suppression_y = max(1, int(suppression_radius))

    for _ in range(max(1, int(maximum_candidates))):
        _minimum, score, _minimum_location, location = cv2.minMaxLoc(working)
        if score < template_threshold:
            return
        x, y = int(location[0]), int(location[1])
        yield float(score), (x, y)
        left = max(0, x - suppression_x)
        top = max(0, y - suppression_y)
        right = min(working.shape[1], x + suppression_x + 1)
        bottom = min(working.shape[0], y + suppression_y + 1)
        working[top:bottom, left:right] = -1.0


def _iter_response_peak_regions(
    response: np.ndarray,
    search: np.ndarray,
    template: np.ndarray,
    *,
    template_threshold: float,
    center_bounds: tuple[int, int, int, int] | None,
    suppression_radius: int | tuple[int, int] | None,
    max_independent_candidates: int,
) -> Iterator[tuple[float, tuple[int, int], np.ndarray]]:
    height, width = template.shape[:2]
    for score, (x, y) in _iter_response_peaks(
        response,
        template.shape,
        template_threshold,
        center_bounds,
        suppression_radius,
        max_independent_candidates,
    ):
        region = search[y : y + height, x : x + width]
        if region.shape != template.shape:
            break
        yield score, (x, y), region


def independent_match_candidates(
    response: np.ndarray,
    search: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None,
    *,
    template_threshold: float = -1.0,
    center_bounds: tuple[int, int, int, int] | None = None,
    suppression_radius: int | tuple[int, int] | None = None,
    max_matches: int = 60,
    max_independent_candidates: int = 4096,
) -> tuple[TemplateCandidate, ...]:
    """Enumerate response peaks without applying pixel/ZNCC vetoes.

    Specialized recognizers use this function to retain weak-but-plausible
    low-resolution candidates.  The existing ``independent_pixel_valid_matches``
    remains the strict compatibility path for generic callers.
    """

    matches: list[TemplateCandidate] = []
    for score, (x, y), region in _iter_response_peak_regions(
        response,
        search,
        template,
        template_threshold=template_threshold,
        center_bounds=center_bounds,
        suppression_radius=suppression_radius,
        max_independent_candidates=max_independent_candidates,
    ):
        pixel_score, zncc_score, gradient_score, edge_score = template_candidate_evidence(
            region,
            template,
            mask,
        )
        matches.append(
            TemplateCandidate(
                score=float(score),
                pixel_score=float(pixel_score),
                zncc_score=float(zncc_score),
                gradient_zncc_score=float(gradient_score),
                edge_score=float(edge_score),
                location=(x, y),
            )
        )
        if len(matches) >= max(1, int(max_matches)):
            break
    return tuple(matches)


def best_pixel_valid_match(
    response: np.ndarray,
    search: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None,
    *,
    template_threshold: float,
    pixel_threshold: float,
    zncc_threshold: float | None = None,
    center_bounds: tuple[int, int, int, int] | None = None,
    max_independent_candidates: int = 128,
) -> PixelValidMatch | None:
    """Return the best independent peak that passes template and pixel gates.

    Invalid masked-match values are rejected rather than clamped. Candidates
    are examined in descending template-score order, making the first
    pixel-valid result equivalent to filtering all independent candidates by
    pixel similarity and sorting the survivors by template score.

    @param response Template match response map.
    @param search Search image array used for pixel/ZNCC validation.
    @param template Template image array.
    @param mask Optional binary mask matching ``template``.
    @param template_threshold Minimum normalized template correlation score.
    @param pixel_threshold Minimum pixel similarity score.
    @param zncc_threshold Optional minimum masked ZNCC score.
    @param center_bounds Optional ``(left, top, right, bottom)`` allowed center bounds.
    @param max_independent_candidates Upper bound on peaks inspected.
    @returns Best ``PixelValidMatch`` or ``None`` if no peak passes all gates.
    """

    matches = independent_pixel_valid_matches(
        response,
        search,
        template,
        mask,
        template_threshold=template_threshold,
        pixel_threshold=pixel_threshold,
        zncc_threshold=zncc_threshold,
        center_bounds=center_bounds,
        max_matches=1,
        max_independent_candidates=max_independent_candidates,
    )
    return matches[0] if matches else None


def independent_pixel_valid_matches(
    response: np.ndarray,
    search: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None,
    *,
    template_threshold: float,
    pixel_threshold: float,
    zncc_threshold: float | None = None,
    center_bounds: tuple[int, int, int, int] | None = None,
    suppression_radius: int | tuple[int, int] | None = None,
    max_matches: int = 60,
    max_independent_candidates: int = 4096,
) -> tuple[PixelValidMatch, ...]:
    """Enumerate independent dual-valid candidates in template-score order.

    @param response Template match response map.
    @param search Search image array used for pixel/ZNCC validation.
    @param template Template image array.
    @param mask Optional binary mask matching ``template``.
    @param template_threshold Minimum normalized template correlation score.
    @param pixel_threshold Minimum pixel similarity score.
    @param zncc_threshold Optional minimum masked ZNCC score.
    @param center_bounds Optional ``(left, top, right, bottom)`` allowed center bounds.
    @param suppression_radius Non-maximum suppression radius (int or ``(rx, ry)``).
    @param max_matches Maximum number of valid matches to return.
    @param max_independent_candidates Upper bound on response peaks inspected.
    @returns Tuple of ``PixelValidMatch`` entries sorted by descending template score.
    """

    matches: list[PixelValidMatch] = []
    for score, (x, y), region in _iter_response_peak_regions(
        response,
        search,
        template,
        template_threshold=template_threshold,
        center_bounds=center_bounds,
        suppression_radius=suppression_radius,
        max_independent_candidates=max_independent_candidates,
    ):
        candidate_pixel_score = pixel_similarity(region, template, mask)
        candidate_zncc_score = (
            masked_zncc(region, template, mask)
            if zncc_threshold is not None
            else -1.0
        )
        if candidate_pixel_score >= pixel_threshold and (
            zncc_threshold is None or candidate_zncc_score >= zncc_threshold
        ):
            matches.append(
                PixelValidMatch(
                    score=float(score),
                    pixel_score=float(candidate_pixel_score),
                    location=(x, y),
                    zncc_score=float(candidate_zncc_score),
                )
            )
            if len(matches) >= max(1, int(max_matches)):
                break

    return tuple(matches)


def crop_relative(
    image: np.ndarray,
    bounds: tuple[float, float, float, float],
) -> np.ndarray:
    """Crop fractional left/top/right/bottom bounds from an image."""
    _left, _top, crop = relative_roi_frame(image, bounds)
    return crop


def relative_roi_frame(
    image: np.ndarray,
    bounds: tuple[float, float, float, float],
) -> tuple[int, int, np.ndarray]:
    """Return a clamped relative ROI and its full-frame top-left offset."""
    height, width = image.shape[:2]
    left = max(0, min(width, round(width * bounds[0])))
    top = max(0, min(height, round(height * bounds[1])))
    right = max(left, min(width, round(width * bounds[2])))
    bottom = max(top, min(height, round(height * bounds[3])))
    return left, top, image[top:bottom, left:right]


def scale_reference_roi(
    roi: tuple[int, int, int, int],
    target_size: tuple[int, int],
    reference_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Scale and clamp a reference x/y/width/height ROI to a target frame.

    Horizontal position and width are scaled by the target/reference width;
    vertical position and height are scaled independently by height.  Keeping
    this calculation centralized prevents OCR callers from scaling only the
    crop size while accidentally retaining a fixed-pixel origin.
    """

    target_width, target_height = target_size
    reference_width, reference_height = reference_size
    if target_width < 0 or target_height < 0:
        raise ValueError("Target dimensions cannot be negative.")
    if reference_width <= 0 or reference_height <= 0:
        raise ValueError("Reference dimensions must be positive.")

    x, y, roi_width, roi_height = roi
    left = max(0, min(target_width, round(x * target_width / reference_width)))
    top = max(0, min(target_height, round(y * target_height / reference_height)))
    right = max(
        left,
        min(target_width, round((x + roi_width) * target_width / reference_width)),
    )
    bottom = max(
        top,
        min(target_height, round((y + roi_height) * target_height / reference_height)),
    )
    return left, top, right - left, bottom - top


def reference_roi_frame(
    image: np.ndarray,
    roi: tuple[int, int, int, int] | None,
    reference_size: tuple[int, int],
) -> tuple[int, int, np.ndarray]:
    """Scale an x/y/width/height reference ROI with its position and size."""
    if roi is None:
        return 0, 0, image

    height, width = image.shape[:2]
    left, top, roi_width, roi_height = scale_reference_roi(
        roi,
        (width, height),
        reference_size,
    )
    right = left + roi_width
    bottom = top + roi_height
    return left, top, image[top:bottom, left:right]


def points_within(
    point_a: tuple[float, float] | None,
    point_b: tuple[float, float] | None,
    tolerance: float,
) -> bool:
    """Return True when two 2D points exist and lie within Chebyshev distance ``tolerance``."""
    if point_a is None or point_b is None:
        return False
    return max(abs(point_a[0] - point_b[0]), abs(point_a[1] - point_b[1])) <= tolerance


def measure_claim_button_brightness(frame: np.ndarray, box: object) -> float | None:
    """Sample median BGR brightness just below a button's OCR text box to avoid dark glyphs."""
    height, width = frame.shape[:2]
    left = max(0, round(box.x + box.width * 0.15))
    right = min(width, round(box.x + box.width * 0.85))
    top = max(0, round(box.y + box.height))
    bottom = min(height, round(top + box.height * 0.35))
    fill = frame[top:bottom, left:right, :3]
    return float(np.median(fill)) if fill.size else None
