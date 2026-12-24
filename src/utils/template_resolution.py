from pathlib import Path, PurePosixPath

from src.utils.calibration import FHD_1080, HD_720

OFFLINE_TEMPLATE_ROOT_NAME = "template-assets"
OFFLINE_GREEN_TEMPLATE_DIR = "green"
OFFLINE_TEMPLATE_REFERENCE_RESOLUTIONS = {
    "image": HD_720.size,
    "root": FHD_1080.size,
}
OFFLINE_TEMPLATE_REFERENCE_SCALES = {
    "image": 1.25,
    "root": 1.0,
}
MAIN_TEMPLATE_RELATIVE_REGION = (
    120 / FHD_1080.width,
    117 / FHD_1080.height,
    419 / FHD_1080.width,
    326 / FHD_1080.height,
)


def _offline_template_parts(template_path: str | Path) -> tuple[str, ...]:
    normalized = str(template_path).replace("\\", "/")
    return tuple(part.casefold() for part in PurePosixPath(normalized).parts)


def _offline_template_group(template_path: str | Path) -> str:
    folded = _offline_template_parts(template_path)
    root_name = OFFLINE_TEMPLATE_ROOT_NAME.casefold()

    if root_name in folded:
        root_index = folded.index(root_name)
        is_image_asset = (
            root_index + 1 < len(folded) and folded[root_index + 1] == "image"
        )
    else:
        is_image_asset = bool(folded and folded[0] == "image")

    return "image" if is_image_asset else "root"


def offline_template_requires_green_mask(template_path: str | Path) -> bool:
    """Return whether a template is marked as green-screen by its folder."""
    folded = _offline_template_parts(template_path)
    root_name = OFFLINE_TEMPLATE_ROOT_NAME.casefold()
    green_name = OFFLINE_GREEN_TEMPLATE_DIR.casefold()

    if root_name in folded:
        relative_parts = folded[folded.index(root_name) + 1 :]
    else:
        relative_parts = folded

    return len(relative_parts) >= 3 and relative_parts[:2] == ("image", green_name)


def offline_template_uses_main_region(template_path: str | Path) -> bool:
    """Return whether a template is subject to the shared Main* search region."""
    normalized = str(template_path).replace("\\", "/")
    return PurePosixPath(normalized).name.casefold().startswith("main")


def offline_template_search_region(
    template_path: str | Path,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    """Return the full-client search bounds required for an offline template."""
    width = max(1, int(frame_width))
    height = max(1, int(frame_height))
    if not offline_template_uses_main_region(template_path):
        return 0, 0, width, height

    left = round(width * MAIN_TEMPLATE_RELATIVE_REGION[0])
    top = round(height * MAIN_TEMPLATE_RELATIVE_REGION[1])
    right = round(width * MAIN_TEMPLATE_RELATIVE_REGION[2])
    bottom = round(height * MAIN_TEMPLATE_RELATIVE_REGION[3])
    left = max(0, min(width - 1, left))
    top = max(0, min(height - 1, top))
    right = max(left + 1, min(width, right))
    bottom = max(top + 1, min(height, bottom))
    return left, top, right, bottom


def offline_template_scale(
    template_path: str | Path,
    frame_width: int,
    frame_height: int,
    reference_scale: float | None = None,
) -> float:
    """Scale a template from its calibrated 1080p baseline to the client."""
    group = _offline_template_group(template_path)
    if group == "image":
        baseline_scale = OFFLINE_TEMPLATE_REFERENCE_SCALES[group]
    else:
        baseline_scale = (
            max(0.01, float(reference_scale))
            if reference_scale is not None
            else OFFLINE_TEMPLATE_REFERENCE_SCALES[group]
        )
    client_scale = min(
        max(1, int(frame_width)) / FHD_1080.width,
        max(1, int(frame_height)) / FHD_1080.height,
    )
    return baseline_scale * client_scale
