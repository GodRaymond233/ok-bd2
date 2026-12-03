from __future__ import annotations

import numpy as np

from src.utils.calibration import FHD_1080
from src.utils.image_utils import relative_roi_frame

REFERENCE_WIDTH = FHD_1080.width
REFERENCE_HEIGHT = FHD_1080.height

# 快速切换入口位于底部按钮带或餐厅左上角；分别搜索，排除两者之间的场景内容。
QUICK_SWITCH_SEARCH_REGIONS = (
    (0.15, 0.85, 0.65, 1.0),
    (0.16, 0.08, 0.24, 0.19),
)

RECENT_CATEGORY_LABEL = "最近"
WEEKLY_REWARD_CATEGORY_LABEL = "每周奖励"
SHOPKEEPER_CATEGORY_LABEL = "店长游戏卡"
STORY_CATEGORY_LABEL = "剧情游戏卡"
CHARACTER_CATEGORY_LABEL = "角色游戏卡"
BATTLE_GAMEPLAY_CATEGORY_LABEL = "战斗玩法游戏卡带"
LIFE_GAMEPLAY_CATEGORY_LABEL = "生活玩法游戏卡带"
EVENT_CATEGORY_LABEL = "活动游戏卡"

QUICK_SWITCH_PAGE_LABELS = (
    RECENT_CATEGORY_LABEL,
    WEEKLY_REWARD_CATEGORY_LABEL,
    SHOPKEEPER_CATEGORY_LABEL,
    STORY_CATEGORY_LABEL,
    CHARACTER_CATEGORY_LABEL,
    BATTLE_GAMEPLAY_CATEGORY_LABEL,
    LIFE_GAMEPLAY_CATEGORY_LABEL,
)

# 2026-12-03 PC UI calibration (每周奖励 added; bottom toggle shifts bar up ~47px).
RECENT_CATEGORY_HIGHLIGHT_REGION = (
    14 / REFERENCE_WIDTH,
    795 / REFERENCE_HEIGHT,
    221 / REFERENCE_WIDTH,
    865 / REFERENCE_HEIGHT,
)
WEEKLY_REWARD_CATEGORY_HIGHLIGHT_REGION = (
    221 / REFERENCE_WIDTH,
    795 / REFERENCE_HEIGHT,
    428 / REFERENCE_WIDTH,
    865 / REFERENCE_HEIGHT,
)
SHOPKEEPER_CATEGORY_HIGHLIGHT_REGION = (
    428 / REFERENCE_WIDTH,
    795 / REFERENCE_HEIGHT,
    636 / REFERENCE_WIDTH,
    865 / REFERENCE_HEIGHT,
)

BATTLE_GAMEPLAY_CATEGORY_POINT = (
    1154 / REFERENCE_WIDTH,
    830 / REFERENCE_HEIGHT,
)
BATTLE_GAMEPLAY_CATEGORY_HIGHLIGHT_REGION = (
    1050 / REFERENCE_WIDTH,
    795 / REFERENCE_HEIGHT,
    1257 / REFERENCE_WIDTH,
    865 / REFERENCE_HEIGHT,
)
BATTLE_GAMEPLAY_CATEGORY_OCR_ROI = (1050, 795, 207, 70)

LIFE_GAMEPLAY_CATEGORY_POINT = (
    1361 / REFERENCE_WIDTH,
    830 / REFERENCE_HEIGHT,
)
LIFE_GAMEPLAY_CATEGORY_HIGHLIGHT_REGION = (
    1257 / REFERENCE_WIDTH,
    795 / REFERENCE_HEIGHT,
    1465 / REFERENCE_WIDTH,
    865 / REFERENCE_HEIGHT,
)
LIFE_GAMEPLAY_CATEGORY_OCR_ROI = (1257, 795, 208, 70)

GAMEPLAY_CATEGORY_HIGHLIGHT_MIN_RATIO = 0.05
# Only fixed slot selections wait here; recognition-derived center clicks do not.
FIXED_CARTRIDGE_SLOT_PRE_CLICK_DELAY_SECONDS = 0.8


def category_highlight_ratio(
    frame: np.ndarray,
    relative_roi: tuple[float, float, float, float],
    minimum_gray: int = 170,
    maximum_channel_spread: int = 35,
) -> float:
    """Measure the neutral-white selected state of one quick-switch category."""

    _left, _top, region = relative_roi_frame(frame, relative_roi)
    if region.size == 0:
        return 0.0
    if region.ndim == 2:
        return float(np.mean(region >= minimum_gray))
    color = region[..., :3].astype(np.int16)
    channel_min = np.min(color, axis=2)
    channel_spread = np.max(color, axis=2) - channel_min
    highlighted = (channel_min >= minimum_gray) & (
        channel_spread <= maximum_channel_spread
    )
    return float(np.mean(highlighted))
