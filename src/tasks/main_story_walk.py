"""主线野外「自动推主线」流程。

实机流程（1920x1080，坐标取自 2026-11-18 用户提供的野外截图 3837x2158）：

    野外：右上角任务追踪条
        「主线」标题
        「E 前往丢弃铁假面的地方」 ← 目标行左侧的 E 就是游戏自己的推进热键
        ↓ 点目标行（或点那个 E 键帽），角色自动寻路
    途中：战斗 → 让它自己打（回合停住就点 BATTLE）；剧情 → 点击右上角跳过按钮并确认
        ↓ 目标文字换成下一句
    继续推进，直到整章完成
        ↓ 很久都没有任何推进（多半是解谜/机关/对话选项）
    存图 → 托盘通知 → 置顶弹框 → 停任务等玩家处理

这是「主线快速探索」任务在找不到快速探索入口时走的备用模式（由
``main_story_mode`` 决定）。这里没有固定按钮序列，每一步都以**当前帧的证据**为准。
判定「有没有在推进」只认两个信号：目标文字变化、界面状态变化。画面活动只用来
决定「现在能不能推」——自动寻路时镜头在走，这时候不去点，免得打断寻路。
点击本身**不算**推进，否则卡在解谜上永远报不出来。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from enum import Enum
from time import monotonic

import cv2
import numpy as np

from src.tasks.main_story import (
    ALL_CLEAR_ROI,
    BATTLE_TURN_CLICKS,
    BATTLE_TURN_INTERVAL,
    CLICK_CONFIRM_SECONDS,
    CUTSCENE_SKIP_HINT_ROI,
    CUTSCENE_SKIP_POINT,
    FAILED_KEYWORDS,
    LIST_BUTTON_ROI,
    QUEST_START_ROI,
    REWARD_POPUP_HINT_ROI,
    REWARD_POPUP_TITLE_ROI,
    SKIP_CONFIRM_BODY_ROI,
    SKIP_CONFIRM_ROUNDS,
    SKIP_CONFIRM_TITLE_ROI,
    STORY_SUBTITLE_ROIS,
    VICTORY_KEYWORDS,
    VICTORY_LEAVE_POINT,
    VICTORY_LEAVE_ROI,
    VICTORY_TITLE_ROI,
    MainStoryVisionMixin,
    _looks_like_all_clear,
    _looks_like_battle_hud,
    _looks_like_battle_turn,
    _looks_like_cutscene,
    _looks_like_quest_start,
    _looks_like_reward_popup,
    _looks_like_skip_confirm,
    _looks_like_story_subtitle,
    _main_story_roi,
)
from src.tasks.task_vision_mixin import (
    REFERENCE_HEIGHT,
    REFERENCE_WIDTH,
    TEMPLATE_DIR,
)
from src.utils import task_vision
from src.utils.image_utils import points_within
from src.utils.ocr_utils import keyword_match_count, normalize_ocr_text
from src.utils.topmost_alert import show_topmost_alert
from src.utils.vision_models import EMPTY_MATCH, MatchResult, TemplateSpec

# 追踪条标题「主线」：实测在参考分辨率 y≈129–150、x≈1600 起。
TRACKER_HEADER_ROI = _main_story_roi(1580, 120, 1720, 154)

# 追踪条当前目标行：实测文字 (1580,153)-(1785,179)，左边 (1551,152)-(1577,179)
# 是按键提示「E」，右边 x≥1809 是展开按钮「+」——ROI 两头都留了余量。
TRACKER_OBJECTIVE_ROI = _main_story_roi(1550, 150, 1800, 188)

# 点这一行＝让游戏重新寻路到当前目标；实测行中心，避开「+」。
TRACKER_OBJECTIVE_POINT = (1682, 166)

# 目标行左边那个「E」键帽的中心：手机版点它和按 E 是同一件事。
TRACKER_E_POINT = (1564, 166)

TRACKER_HEADER_KEYWORDS = ("主线",)

# 战斗失败结算页的按钮条：实机未截到失败页，只按文字找「重试」，不设兜底点。
RETRY_BUTTON_ROI = _main_story_roi(1150, 930, 1900, 1060)
RETRY_KEYWORDS = ("重试", "重新挑战", "再次挑战", "retry")

# 画面活动采样区：避开右上追踪条与右下技能轮盘，只留中间的游戏场景。
ACTIVITY_ROI = _main_story_roi(200, 300, 1700, 860)
ACTIVITY_SAMPLE_SIZE = (192, 72)

# 野外交互提示的搜索区：走到 NPC/机关旁边时游戏会在物件旁画一个「F」键帽
# （2026-11-18 实机「F 可疑物品」截图）。去掉顶部货币栏、左上小地图与队伍栏、
# 底部技能区，也不搜右上角追踪条——追踪条目标行左边的「E」键帽和 F 是同一套
# 皮肤，实测能到 0.90 分，混进来就会把「点追踪条」错当成「交互」。
INTERACT_PROMPT_ROI = _main_story_roi(200, 150, 1500, 850)

# 右下角那个圆形「!」按钮是手机版的同一个交互入口，键帽「F」画在它下方。
INTERACT_HUD_ROI = _main_story_roi(1300, 780, 1520, 960)
# 圆形按钮中心在键帽上方约 45 参考像素处。
INTERACT_HUD_BUTTON_OFFSET = (0, -45)

# 模板是 2026-11-18 实机 3840x2160 截图里「F」键帽的原尺寸裁切（键帽 35x39）。
# 客户端实际是 4K 画面，所以它的宽在 1080p 参考尺寸下是 42 * 1920/3840 ≈ 21 像素，
# 即 reference_scale=0.5；匹配器再按帧尺寸换算到客户端分辨率。
# 只匹配键帽内部，排除外围场景背景。两张不同背景的实机F字形匹配
# 均超过0.97；E字形仅0.875，且追踪条不在场景搜索区内。
INTERACT_WORLD_KEYCAP = TemplateSpec(
    "野外交互键F",
    "field/field_keycap_F.png",
    0.94,
    relative_roi=INTERACT_PROMPT_ROI,
    reference_scale=0.5,
    scale_ratios=(0.95, 1.0, 1.05),
    min_pixel_score=0.90,
    crop=(.15, .15, .85, .85),
)
INTERACT_HUD_KEYCAP = TemplateSpec(
    "右下角交互键F",
    "field/field_keycap_F.png",
    0.94,
    relative_roi=INTERACT_HUD_ROI,
    reference_scale=0.5,
    scale_ratios=(0.95, 1.0, 1.05),
    min_pixel_score=0.90,
    crop=(.15, .15, .85, .85),
)

# 两个独立的剧情控件来自实机，只有图标和其下方的 F2 键帽配对才触发跳过。
STORY_SKIP_ICON = TemplateSpec(
    "剧情跳过图标", "field/story_skip_icon.png", .73,
    relative_roi=_main_story_roi(1596, 35, 1685, 85),
    reference_scale=.5, scale_ratios=(.93, 1., 1.07), min_pixel_score=.79,
)
STORY_SKIP_KEYCAP = TemplateSpec(
    "剧情跳过键帽", "field/story_keycap_f2.png", .82,
    relative_roi=CUTSCENE_SKIP_HINT_ROI,
    reference_scale=.5, scale_ratios=(.93, 1., 1.07), min_pixel_score=.83,
)
STORY_BUBBLE_ARROW = TemplateSpec(
    "剧情对白继续箭头", "field/story_dialogue_arrow.png", .72,
    reference_scale=.5, scale_ratios=(.93, 1., 1.07), min_pixel_score=.82,
)
STORY_SUBTITLE_ARROW = TemplateSpec(
    "剧情字幕继续箭头", "field/story_subtitle_continue.png", .82,
    relative_roi=_main_story_roi(806, 950, 1114, 1042),
    reference_scale=.5, scale_ratios=(.93, 1., 1.07), min_pixel_score=.84,
)
# Some interludes render just one short line in the middle of a black screen.
STORY_CENTER_TEXT_ROI = _main_story_roi(660, 466, 1260, 614)
STORY_CLICK_ATTEMPTS = 2
CUTSCENE_MAX_SKIPS = 12
STORY_CLICK_CONFIRM_SECONDS = 3.0
STORY_POINT_TOLERANCE = 8.0

# 2026-12-09 实机（issue #87）：点「F」可能进的不是主线剧情，而是身旁普通 NPC 的
# 镜头聚焦对话页——左上角只剩一个「<」返回键，右下角是带 F1 键帽的圆形对话按钮。
# 追踪条的目标就是这个 NPC 时脚本没法自己推进，认出来就停任务交给玩家。
# 两张模板都取自该现场截图（1080p 原尺寸）。
NPC_TALK_BACK = TemplateSpec(
    "NPC对话返回键", "field/npc_back_arrow.png", .80,
    relative_roi=_main_story_roi(120, 15, 220, 95),
    reference_scale=1., scale_ratios=(.95, 1., 1.05), min_pixel_score=.85,
    crop=(.15, .15, .85, .85),
)
NPC_TALK_KEYCAP = TemplateSpec(
    "NPC对话键F1", "field/npc_keycap_f1.png", .80,
    relative_roi=_main_story_roi(1660, 860, 1790, 960),
    reference_scale=1., scale_ratios=(.95, 1., 1.05), min_pixel_score=.85,
    crop=(.15, .15, .85, .85),
)
# 追踪条点下去后给游戏这么久决定「原地交互」还是「走开」。
INTERACT_TRACKER_SETTLE_SECONDS = 2.5
# 进入 NPC 聊天页连续确认这么久才停任务（躲开点击后的过场切换帧）。
NPC_TALK_CONFIRM_SECONDS = 3.0

# 点提示条时落在键帽右侧的标签按钮里（实测标签从键帽右边一直延伸出去）。
INTERACT_PROMPT_OFFSET = (60, 0)

# 站定多久后才去点提示（太早会打扰还在走路的角色）。
INTERACT_SETTLE_SECONDS = 1.0
# 两次交互之间至少隔这么久，免得同一个提示被反复点。
INTERACT_COOLDOWN_SECONDS = 3.0
# 点完提示后等「提示消失/界面切换」的秒数；没消失说明这一下没被接受。
INTERACT_CONFIRM_SECONDS = 3.0
# 点完先停一下再取帧，否则截到的还是点之前那帧。
INTERACT_CLICK_SETTLE_SECONDS = 0.8
# 提示消失需连续两帧确认；失败重试受限，避免提示条与追踪条来回点。
INTERACT_MAX_FAILURES = 3
INTERACT_STABLE_DISTANCE = 5.0

# 目标文字允许一字之差（OCR 形近误读），低于这个相似度才算「目标变了」。
OBJECTIVE_MATCH_RATIO = 0.8

WALK_POLL_SECONDS = 0.5
FIRST_ADVANCE_SECONDS = 1.5
PROBE_FLUSH_EVERY = 20
WALK_ADVANCE_MODES = ("点击追踪条", "按 E 键", "两者都试")


class MainStoryWalkState(str, Enum):
    FIELD = "野外推进"
    BATTLE = "战斗内"
    BATTLE_TURN = "战斗-待开回合"
    VICTORY = "战斗结算"
    REWARD = "奖励弹窗"
    CUTSCENE = "剧情过场"
    SKIP_CONFIRM = "跳过对话确认"
    STORY_DIALOG = "剧情演出"
    ALL_CLEAR = "主线已完成"
    LOBBY = "不在野外场景"
    NPC_TALK = "NPC对话界面"
    UNKNOWN = "无法识别"


BATTLE_STATES = (MainStoryWalkState.BATTLE, MainStoryWalkState.BATTLE_TURN)


@dataclass(frozen=True)
class StoryAction:
    state: MainStoryWalkState
    point: tuple[float, float] | None
    line: str = ""
    subtitle_arrow: bool = False

    def same_step(self, other: StoryAction) -> bool:
        return self.state is other.state and (
            not self.line or not other.line or not objective_changed(self.line, other.line)
        )

    def confirms(self, previous: StoryAction | None) -> bool:
        if previous is None or self.state is not previous.state:
            return False
        if self.subtitle_arrow != previous.subtitle_arrow:
            return False
        if (
            self.state is not MainStoryWalkState.CUTSCENE
            and not self.subtitle_arrow
            and not self.same_step(previous)
        ):
            return False
        if self.point is None or previous.point is None:
            return self.point is previous.point
        return points_within(self.point, previous.point, STORY_POINT_TOLERANCE)

    def follows_skip(self, prior_dialogue: StoryAction | None) -> bool:
        """Allow a confirmed subtitle arrow to take over from the skip control."""

        if self.point is None:
            return False
        if self.subtitle_arrow:
            return True
        if not self.line:
            return False
        if prior_dialogue is None:
            return True  # 字幕和继续箭头此前均未识别到。
        if prior_dialogue.line:
            return objective_changed(prior_dialogue.line, self.line)
        # 旧对白文字未读出时，只有明显换了布局才能确认已离开旧对白。
        return (prior_dialogue.point is not None
                and abs(prior_dialogue.point[1] - self.point[1]) >= REFERENCE_HEIGHT * .15)

    @property
    def label(self) -> str:
        return "跳过剧情" if self.state is MainStoryWalkState.CUTSCENE else "推进对白"


def _story_bubble_bounds(frame) -> tuple[float, float, float, float] | None:
    """Locate a single broad, pale dialogue bubble centered above the characters."""

    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3 or not frame.size:
        return None
    width, height = 960, 540
    thumbnail = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    blue, green, red = np.moveaxis(thumbnail[:, :, :3].astype(np.int16), 2, 0)
    mask = np.uint8(
        (red >= 185) & (green >= 170)
        & (red - green >= 1) & (red - green <= 27)
        & (green - blue >= 5) & (green - blue <= 33)
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = [
        (x / width, y / height, (x + w) / width, (y + h) / height)
        for x, y, w, h, area in stats[1:]
        if 135 <= x <= 400 and 78 <= y <= 255 and x + w <= 825 and y + h <= 405
        and 205 <= w <= 470 and 50 <= h <= 170 and 2.0 <= w / h <= 5.5
        and area >= .49 * w * h
    ]
    return candidates[0] if len(candidates) == 1 else None


def _looks_like_tracker_header(text: object) -> bool:
    """右上角追踪条标题是不是「主线」。"""

    return keyword_match_count(
        text, TRACKER_HEADER_KEYWORDS, fuzzy_ratio=0.75,
    ) >= 1


def objective_signature(text: object) -> str:
    """把目标行 OCR 文本归一成可比较的签名。

    目标行最左边是按键提示「E」，OCR 常常和正文连成一个字符串（实机读作
    「E 前往丢弃铁假面的地方」）。E 是游戏热键提示、不是目标内容，去掉它，
    否则「E 出现/消失」会被误当成目标变化，把卡住计时一直刷掉。
    """

    merged = normalize_ocr_text(text)
    if merged.startswith("e") and len(merged) > 1:
        merged = merged[1:]
    return merged


def objective_changed(
    previous: str,
    current: str,
    ratio: float = OBJECTIVE_MATCH_RATIO,
) -> bool:
    """目标是不是换了新的一句。OCR 漏读（空串）不参与判断。"""

    if not previous or not current:
        return False
    if previous == current:
        return False
    previous_counts = re.findall(r"\d+/\d+", previous)
    current_counts = re.findall(r"\d+/\d+", current)
    if previous_counts and current_counts and previous_counts != current_counts:
        return True
    return SequenceMatcher(None, previous, current).ratio() < ratio


def screen_signature(frame) -> np.ndarray | None:
    """画面活动采样：中间场景区灰度缩略图。"""

    if frame is None:
        return None
    array = np.asarray(frame)
    if array.ndim < 2 or array.size == 0:
        return None
    height, width = array.shape[:2]
    x1 = int(ACTIVITY_ROI[0] * width)
    y1 = int(ACTIVITY_ROI[1] * height)
    x2 = int(ACTIVITY_ROI[2] * width)
    y2 = int(ACTIVITY_ROI[3] * height)
    crop = array[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    # Downsample before converting to gray to keep the per-frame cost small and
    # the motion threshold comparable across client resolutions.
    sample = cv2.resize(crop, ACTIVITY_SAMPLE_SIZE, interpolation=cv2.INTER_AREA)
    if sample.ndim == 3:
        sample = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    return sample.astype(np.float32)


def screen_delta(previous, current) -> float:
    """两帧采样图的平均绝对差；拿不到可比数据时按「没动」处理。"""

    if previous is None or current is None:
        return 0.0
    left = np.asarray(previous, dtype=np.float32)
    right = np.asarray(current, dtype=np.float32)
    if left.shape != right.shape or left.size == 0:
        return 0.0
    return float(np.abs(left - right).mean())


def scene_motion_delta(previous, current) -> float:
    """Measure changes spread across the scene after removing smooth lighting."""
    shape = ACTIVITY_SAMPLE_SIZE[::-1]
    if getattr(previous, "shape", None) != shape or getattr(current, "shape", None) != shape:
        return 0.0
    previous_edges = previous - cv2.GaussianBlur(previous, (5, 5), 0)
    current_edges = current - cv2.GaussianBlur(current, (5, 5), 0)
    if max(previous_edges.std(), current_edges.std()) < 2:
        # A nearly flat frame has no reliable structure to compare. A large
        # brightness change can still indicate a transition.
        return screen_delta(previous, current)
    diff = np.abs(previous_edges - current_edges)
    # A moving camera shifts many tiles. A passing NPC or a particle usually
    # changes only a few, which cannot dominate the median.
    tiles = diff.reshape(4, 18, 6, 32).mean(axis=(1, 3))
    return float(np.median(tiles))


def _looks_like_retry_button(text: object) -> bool:
    """失败结算页的「重试」按钮。"""

    return keyword_match_count(text, RETRY_KEYWORDS, fuzzy_ratio=0.75) >= 1


def stuck_due(last_progress_at: float, now: float, timeout: float) -> bool:
    """从最后一次推进到现在是否已经超过卡住门槛。"""

    if timeout <= 0:
        return False
    return now - last_progress_at >= timeout


def classify_main_story_walk_state(
    *,
    skip_confirm_text: object = "",
    cutscene_text: object = "",
    reward_text: object = "",
    victory_text: object = "",
    battle_text: object = "",
    tracker_start_text: object = "",
    all_clear_text: object = "",
    tracker_header_text: object = "",
    objective_text: object = "",
    story_text: object = "",
) -> MainStoryWalkState:
    """把各 ROI 的 OCR 文本归到一个界面状态。

    判定顺序的每一条都有实机依据：

    - 跳过确认排在过场之前：点 F2 后右上角「F2」提示还压在弹窗背后，
      先认过场就会一直点跳过图标、永远点不到「确认」。
    - 结算「离开」/战斗 HUD 排在追踪条之前：野外战斗时追踪条仍可能可见，
      先认追踪条会把战斗当成野外、在战斗中乱点追踪条。
    - 「开始XX难度」先于野外判定：大厅的追踪条也在右上角，文字是
      「开始困难难度」——那是「起点不对」，不是野外目标。
    - 野外判定在剧情字幕之前：野外 HUD 上的技能名/杂字（≥4 个汉字的可能）
      不该把正常野外帧抢成剧情演出；万一是野外误判，点 (960,990) 也只落在
      空地上，没有副作用。
    """

    if _looks_like_skip_confirm(skip_confirm_text):
        return MainStoryWalkState.SKIP_CONFIRM

    if _looks_like_cutscene(cutscene_text):
        return MainStoryWalkState.CUTSCENE

    if _looks_like_reward_popup(reward_text):
        return MainStoryWalkState.REWARD

    if keyword_match_count(victory_text, VICTORY_KEYWORDS):
        return MainStoryWalkState.VICTORY

    if _looks_like_battle_turn(battle_text, victory_text):
        return MainStoryWalkState.BATTLE_TURN

    if _looks_like_battle_hud(battle_text, victory_text):
        return MainStoryWalkState.BATTLE

    if _looks_like_quest_start(tracker_start_text):
        return MainStoryWalkState.LOBBY

    if _looks_like_all_clear(all_clear_text):
        return MainStoryWalkState.ALL_CLEAR

    if _looks_like_tracker_header(tracker_header_text):
        return MainStoryWalkState.FIELD

    if len(objective_signature(objective_text)) >= 2:
        return MainStoryWalkState.FIELD

    if _looks_like_story_subtitle(story_text):
        return MainStoryWalkState.STORY_DIALOG

    return MainStoryWalkState.UNKNOWN


class MainStoryWalkConfigMixin:
    """自动推主线的配置项，键名统一以「推主线」开头，避免与其它任务冲突。"""

    MAIN_STORY_WALK_CONFIG_KEYS = (
        "推主线推进方式",
        "推主线自动交互",
        "推主线停滞秒数",
        "推主线推进间隔秒数",
        "推主线静止阈值",
        "推主线等待秒数",
        "推主线战斗等待秒数",
        "推主线战斗失败重试次数",
        "推主线时间上限分钟",
        "推主线 OCR 阈值",
        "主线置顶弹框",
        "推主线调试记录",
    )

    def _install_main_story_walk_config(self) -> None:
        self.default_config.update(
            {
                "启用": True,
                "推主线推进方式": "点击追踪条",
                "推主线自动交互": True,
                "推主线停滞秒数": 240.0,
                "推主线推进间隔秒数": 10.0,
                "推主线静止阈值": 6.0,
                "推主线等待秒数": 20.0,
                "推主线战斗等待秒数": 300.0,
                "推主线战斗失败重试次数": 1,
                "推主线时间上限分钟": 0.0,
                "推主线 OCR 阈值": 0.2,
                "主线置顶弹框": True,
                "推主线调试记录": False,
            }
        )
        self.config_description.update(
            {
                "启用": "是否执行主线野外自动推进。",
                "推主线推进方式": (
                    "怎么让游戏继续走：点右上角追踪条的目标行，或点目标行左边的 E "
                    "键帽（这个客户端不响应脚本注入的按键，两种方式都是点击）。"
                    "「两者都试」会先点目标行再点 E 键帽。"
                ),
                "推主线自动交互": (
                    "野外画面出现「F」交互键帽（走到 NPC、可疑物品、机关旁边时游戏会"
                    "显示）就自己点提示条，并确认提示真的消失才算成功；关掉后只会点"
                    "追踪条。"
                ),
                "推主线停滞秒数": (
                    "目标文字与界面状态都不变化超过这么久，就判定卡住：存图、托盘通知、"
                    "弹置顶框并停止任务。自动寻路途中目标本来就不变，所以要给足走完一段"
                    "路的时间（默认 240 秒）；解谜/机关/对话选项多半靠它兜底。"
                ),
                "推主线推进间隔秒数": (
                    "画面静止多久后再「推」一次。正在寻路时（画面在动）不会去点，"
                    "避免把自动寻路打断。"
                ),
                "推主线静止阈值": (
                    "画面活动量（0–255 的平均像素差）低于它算静止、高于它算「还在动」。"
                    "打开「推主线调试记录」可按实际分布校准。"
                ),
                "推主线等待秒数": (
                    "认不出界面（加载中、过场切换）时连续等待的秒数，超过才报错。"
                ),
                "推主线战斗等待秒数": (
                    "单场战斗从进战场到结算的兜底秒数；战斗停在「TURN. N / BATTLE」"
                    "时任务会自己点 BATTLE，这里只是点满次数仍打不完时的上限。"
                ),
                "推主线战斗失败重试次数": (
                    "战斗失败后在失败结算页找「重试」再打几次；用完后弹框停机。"
                ),
                "推主线时间上限分钟": "运行多久后停止，0 表示不限。",
                "推主线 OCR 阈值": "追踪条与按钮文字识别的最低置信度。",
                "主线置顶弹框": (
                    "卡住时是否弹一个置顶消息框压在游戏之上（同时总会发系统通知）。"
                ),
                "推主线调试记录": (
                    "把每轮的状态、目标文字、画面差值写进 "
                    "probe_outputs/main_story_walk_probe.txt，用于校准静止阈值。"
                ),
            }
        )
        self.config_type.update(
            {
                "推主线推进方式": {
                    "type": "drop_down",
                    "options": list(WALK_ADVANCE_MODES),
                },
                "推主线停滞秒数": {"min": 60.0, "max": 1200.0, "step": 30.0},
                "推主线推进间隔秒数": {"min": 3.0, "max": 60.0, "step": 1.0},
                "推主线静止阈值": {"min": 0.0, "max": 30.0, "step": 0.5},
                "推主线等待秒数": {"min": 5.0, "max": 120.0, "step": 1.0},
                "推主线战斗等待秒数": {"min": 30.0, "max": 900.0, "step": 10.0},
                "推主线战斗失败重试次数": {"min": 0, "max": 3, "step": 1},
                "推主线时间上限分钟": {"min": 0.0, "max": 1440.0, "step": 5.0},
                "推主线 OCR 阈值": {"min": 0.05, "max": 0.95, "step": 0.01},
            }
        )


@dataclass
class _WalkRuntimeState:
    """自动推主线主循环的运行期状态与计数。"""

    advance_mode: str
    interact: bool
    stuck_seconds: float
    advance_interval: float
    still_threshold: float
    confirm_seconds: float
    battle_wait: float
    max_retries: int
    threshold: float
    probe: bool
    deadline: float | None
    started_at: float
    last_progress_at: float
    last_state: MainStoryWalkState | None = None
    last_objective: str = ""
    objective_readable: bool = False
    last_evidence: str = ""
    last_frame_signature: object = None
    still_since: float | None = None
    battle_since: float | None = None
    waiting_since: float | None = None
    battle_turn_clicks: int = 0
    last_delta_reported: int = -1
    last_still_reported: int = -1
    previous_story: object = None
    submitted_story: object = None
    submitted_cutscene_signature: object = None
    dialogue_before_skip: object = None
    story_attempts: int = 0
    cutscene_skips: int = 0
    story_retry_at: float = 0.0
    skip_confirm_rounds: int = 0
    battles: int = 0
    advances: int = 0
    failures: int = 0
    interactions: int = 0
    last_interact_at: float = 0.0
    tracker_confirmed: object = None
    prompt_point: object = None
    prompt_since: float | None = None
    interact_failures: int = 0
    cycles: int = 0
    probe_lines: list[str] | None = None

    def __post_init__(self) -> None:
        if self.probe_lines is None:
            self.probe_lines = []


class MainStoryWalkFeatureMixin(MainStoryVisionMixin):
    """自动推主线的状态机主体。"""

    def run_main_story_walk(self) -> bool:
        minute_limit = float(self.config.get("推主线时间上限分钟", 0.0) or 0.0)
        started_at = monotonic()
        ctx = _WalkRuntimeState(
            advance_mode=str(self.config.get("推主线推进方式", "点击追踪条") or ""),
            interact=bool(self.config.get("推主线自动交互", True)),
            stuck_seconds=float(self.config.get("推主线停滞秒数", 240.0)),
            advance_interval=float(self.config.get("推主线推进间隔秒数", 10.0)),
            still_threshold=float(self.config.get("推主线静止阈值", 6.0)),
            confirm_seconds=float(self.config.get("推主线等待秒数", 20.0)),
            battle_wait=float(self.config.get("推主线战斗等待秒数", 300.0)),
            max_retries=int(self.config.get("推主线战斗失败重试次数", 1) or 0),
            threshold=float(self.config.get("推主线 OCR 阈值", 0.2)),
            probe=bool(self.config.get("推主线调试记录", False)),
            deadline=started_at + minute_limit * 60 if minute_limit > 0 else None,
            started_at=started_at,
            last_progress_at=started_at,
        )
        self._walk_set_stats(ctx.battles, ctx.advances, ctx.failures, ctx.interactions)

        while True:
            if ctx.deadline is not None and monotonic() >= ctx.deadline:
                self.log_info("自动推主线：到达时间上限，结束。")
                return True

            frame = self.capture_frame()
            state, evidence, objective_text, tracker_seen, story_action = self._walk_observe_frame(
                ctx, frame,
            )
            now = monotonic()
            frame_signature, delta, story_confirmed = self._walk_update_motion_and_story(
                ctx, frame, state, story_action,
            )
            self._walk_update_state_transition(ctx, state, story_action, now)
            signature = self._walk_update_objective_and_motion(
                ctx, objective_text, delta, now,
            )

            outcome = self._dispatch_walk_state(
                ctx, frame, state, evidence, objective_text,
                tracker_seen, story_action, story_confirmed, frame_signature, now,
            )
            if isinstance(outcome, bool):
                return outcome
            if outcome == "continue":
                continue

            post_outcome = self._walk_post_step_checks(
                ctx, frame, state, evidence, objective_text, signature, delta,
            )
            if isinstance(post_outcome, bool):
                return post_outcome

            self.sleep(WALK_POLL_SECONDS)

    def _walk_observe_frame(
        self,
        ctx: _WalkRuntimeState,
        frame,
    ):
        state, evidence, objective_text, tracker_seen, story_action = self._walk_state(
            frame, ctx.threshold,
        )
        if state is MainStoryWalkState.UNKNOWN and ctx.interact:
            # 有些野外场景右上角根本不显示追踪条（只有小地图、队伍栏和货币栏），
            # 这时画面上的「F」键帽就是最硬的「人站在野外」证据。
            target = self._walk_interact_target(frame)
            if target is not None:
                state = MainStoryWalkState.FIELD
                evidence = f"野外F键帽({target[1]})"
        if evidence != ctx.last_evidence:
            ctx.last_evidence = evidence
            self.info_set("推主线当前界面", f"{state.value}｜{evidence}")
        if normalize_ocr_text(objective_text):
            self.info_set("推主线当前目标", objective_text)
        return state, evidence, objective_text, tracker_seen, story_action

    def _walk_update_motion_and_story(
        self,
        ctx: _WalkRuntimeState,
        frame,
        state: MainStoryWalkState,
        story_action,
    ):
        frame_signature = screen_signature(frame)
        delta = scene_motion_delta(ctx.last_frame_signature, frame_signature)
        ctx.last_frame_signature = frame_signature
        # 画面差值每轮都变，写状态面板会刷屏；整数量级变化才写一次。
        if int(delta) != ctx.last_delta_reported:
            ctx.last_delta_reported = int(delta)
            self.info_set("推主线画面差值", f"{delta:.1f}")
        story_confirmed = story_action is not None and story_action.confirms(ctx.previous_story)
        if (story_confirmed and ctx.submitted_story is not None
                and ctx.submitted_story.state is MainStoryWalkState.CUTSCENE
                and state is MainStoryWalkState.STORY_DIALOG):
            story_confirmed = story_action.follows_skip(ctx.dialogue_before_skip)
        ctx.previous_story = story_action
        if story_action is None and state is not MainStoryWalkState.UNKNOWN:
            ctx.submitted_story = None
            ctx.submitted_cutscene_signature = None
            ctx.cutscene_skips = 0
        return frame_signature, delta, story_confirmed

    def _walk_update_state_transition(
        self,
        ctx: _WalkRuntimeState,
        state: MainStoryWalkState,
        story_action,
        now: float,
    ) -> None:
        previous_state = ctx.last_state
        if state is ctx.last_state:
            return
        ctx.last_state = state
        ctx.waiting_since = None
        ctx.still_since = None
        if state in BATTLE_STATES:
            # 只有"从别的界面走进战斗"才算一场新战斗；BATTLE↔BATTLE_TURN
            # 之间来回切不重置计时与回合点击次数。
            if previous_state not in BATTLE_STATES:
                ctx.battle_since = now
                ctx.battle_turn_clicks = 0
                ctx.battles += 1
                ctx.last_progress_at = now
                self._walk_set_stats(ctx.battles, ctx.advances, ctx.failures, ctx.interactions)
                self.log_info(f"自动推主线：进入战斗（第 {ctx.battles} 场），让它自己打。")
        elif (state not in (MainStoryWalkState.FIELD, MainStoryWalkState.UNKNOWN)
              and story_action is None):
            # 野外之外的任何界面切换都是一次推进（走进战斗、开始结算…）。
            ctx.last_progress_at = now
        if state is not MainStoryWalkState.FIELD:
            ctx.tracker_confirmed = None
        if state is not MainStoryWalkState.SKIP_CONFIRM:
            ctx.skip_confirm_rounds = 0
        if state not in (MainStoryWalkState.CUTSCENE, MainStoryWalkState.UNKNOWN):
            ctx.submitted_cutscene_signature = None
            ctx.cutscene_skips = 0

    def _walk_update_objective_and_motion(
        self,
        ctx: _WalkRuntimeState,
        objective_text: str,
        delta: float,
        now: float,
    ) -> str:
        signature = objective_signature(objective_text)
        if signature:
            ctx.objective_readable = True
            if not ctx.last_objective:
                ctx.last_objective = signature
                ctx.last_progress_at = now
        if objective_changed(ctx.last_objective, signature):
            ctx.last_objective = signature
            ctx.last_progress_at = now
            ctx.interact_failures = 0
            ctx.tracker_confirmed = None
            self.log_info(f"自动推主线：目标更新为「{objective_text}」。")

        # 画面在动只说明"游戏自己在走"，不算目标推进：否则一段循环动画
        # （NPC 抖动、粒子特效）会把真正的卡死一直遮住。推进只认目标文字
        # 和界面状态的改变，所以停滞秒数要给得足够走完一段寻路。
        # 例外：目标行一次都没读出来时没有别的推进信号，只能退回画面活动，
        # 否则正常的寻路也会被误判成卡住。
        if delta >= ctx.still_threshold:
            ctx.still_since = None
            if not ctx.objective_readable:
                ctx.last_progress_at = now
        elif ctx.still_since is None:
            ctx.still_since = now
        return signature

    def _dispatch_walk_state(
        self,
        ctx: _WalkRuntimeState,
        frame,
        state: MainStoryWalkState,
        evidence: str,
        objective_text: str,
        tracker_seen: bool,
        story_action,
        story_confirmed: bool,
        frame_signature,
        now: float,
    ) -> bool | str | None:
        if state is MainStoryWalkState.FIELD:
            return self._handle_walk_field_state(
                ctx, frame, evidence, objective_text, tracker_seen, now,
            )
        if state in BATTLE_STATES:
            return self._handle_walk_battle_state(
                ctx, frame, state, evidence, objective_text, now,
            )
        if state is MainStoryWalkState.VICTORY:
            return self._handle_walk_victory_state(
                ctx, frame, state, evidence, objective_text, now,
            )
        if state is MainStoryWalkState.REWARD:
            return self._handle_walk_reward_state(
                ctx, frame, state, evidence, objective_text,
            )
        if state is MainStoryWalkState.SKIP_CONFIRM:
            self._handle_walk_skip_confirm_state(ctx, frame, now)
            return None
        if story_confirmed:
            return self._handle_walk_dialog_or_cutscene(
                ctx, frame, state, evidence, objective_text,
                story_action, frame_signature, now,
            )
        return self._handle_walk_terminal_or_wait_state(
            ctx, frame, state, evidence, objective_text, now,
        )

    def _handle_walk_field_state(
        self,
        ctx: _WalkRuntimeState,
        frame,
        evidence: str,
        objective_text: str,
        tracker_seen: bool,
        now: float,
    ) -> bool | str | None:
        ctx.battle_since = None
        target = self._walk_interact_target(frame) if ctx.interact else None
        self._walk_update_interact_prompt(ctx, target, now)
        needed = ctx.advance_interval if ctx.advances else FIRST_ADVANCE_SECONDS
        still_seconds = now - ctx.still_since if ctx.still_since is not None else 0.0
        if int(still_seconds) != ctx.last_still_reported:
            ctx.last_still_reported = int(still_seconds)
            self.info_set("推主线静止秒数", f"{still_seconds:.0f}")
        # 走到 NPC/机关旁边时游戏会停下来等一个「F」，这时点追踪条没用：
        # 先看画面上有没有 F 键帽，有就点提示条并确认提示真的消失了。
        #
        # 但 F 不一定是主线要的（issue #87）：刚交完任务的 NPC 头上会留着
        # 「F 对话」，点进去是普通聊天页，目标并不会推进。所以点 F 之前先点
        # 一次追踪条：目标就在眼前，角色不会动，F 还在；目标在别处，角色
        # 自己走开，F 跟着消失——那就让它走，不点。
        interact_ready = (
            ctx.interact
            and target is not None
            and ctx.prompt_since is not None
            and now - ctx.prompt_since >= INTERACT_SETTLE_SECONDS
            and now - ctx.last_interact_at >= INTERACT_COOLDOWN_SECONDS
        )
        if interact_ready:
            if tracker_seen and not ctx.tracker_confirmed:
                # 追踪条只用来分辨一次；点完后 F 还在原地才算「目标就在眼前」，
                # 否则同一个提示会被反复拿去问追踪条，真正的交互永远点不到。
                ctx.tracker_confirmed = ctx.prompt_point
                ctx.advances += 1
                self._walk_set_stats(ctx.battles, ctx.advances, ctx.failures, ctx.interactions)
                self.log_info(
                    "自动推主线：发现F交互提示，先点追踪条确认目标"
                    "是不是眼前这个交互。",
                )
                self._walk_advance("点击追踪条")
                ctx.still_since = now
                ctx.last_still_reported = 0
                self.sleep(INTERACT_TRACKER_SETTLE_SECONDS)
                return "continue"
            ctx.last_interact_at = now
            if self._walk_try_interact(frame, ctx.threshold):
                ctx.interactions += 1
                self._walk_set_stats(ctx.battles, ctx.advances, ctx.failures, ctx.interactions)
                now = monotonic()
                ctx.last_progress_at = now
                ctx.still_since = now
                ctx.last_still_reported = 0
                ctx.prompt_point = None
                ctx.prompt_since = None
                ctx.tracker_confirmed = None
                ctx.interact_failures = 0
            else:
                ctx.interact_failures += 1
                if ctx.interact_failures >= INTERACT_MAX_FAILURES:
                    return self._main_story_walk_stuck(
                        frame, "发现F交互提示，但连续3次点击后没有推进，请检查交互条件",
                        evidence, objective_text,
                    )
        if (
            tracker_seen
            and target is None
            and ctx.still_since is not None
            and now - ctx.still_since >= needed
        ):
            ctx.advances += 1
            self._walk_set_stats(ctx.battles, ctx.advances, ctx.failures, ctx.interactions)
            self.log_info(
                f"自动推主线：画面静止 {still_seconds:.0f} 秒，"
                f"推进一次（第 {ctx.advances} 次，方式={ctx.advance_mode}）。",
            )
            self._walk_advance(ctx.advance_mode)
            ctx.still_since = now
            ctx.last_still_reported = 0
        return None

    def _walk_update_interact_prompt(self, ctx: _WalkRuntimeState, target, now: float) -> None:
        if target is None:
            ctx.prompt_point = None
            ctx.prompt_since = None
            ctx.tracker_confirmed = None
            return
        point = target[0]
        if points_within(point, ctx.prompt_point, INTERACT_STABLE_DISTANCE):
            return
        ctx.prompt_since = now
        ctx.interact_failures = 0
        ctx.prompt_point = point
        # 换了一个新的提示：重新用追踪条确认它是不是眼前这个目标。
        if ctx.tracker_confirmed is not None and not points_within(
            ctx.tracker_confirmed, point, INTERACT_STABLE_DISTANCE,
        ):
            ctx.tracker_confirmed = None

    def _handle_walk_battle_state(
        self,
        ctx: _WalkRuntimeState,
        frame,
        state: MainStoryWalkState,
        evidence: str,
        objective_text: str,
        now: float,
    ) -> bool | None:
        if state is MainStoryWalkState.BATTLE_TURN and ctx.battle_turn_clicks < BATTLE_TURN_CLICKS:
            ctx.battle_turn_clicks += 1
            ctx.last_progress_at = now
            self.log_info(
                f"自动推主线：战斗停在开回合前，点「BATTLE」"
                f"（本场第 {ctx.battle_turn_clicks}/{BATTLE_TURN_CLICKS} 次）。",
            )
            point = self._main_story_battle_turn_point(frame, ctx.threshold)
            self._click_reference(*point)
            self.sleep(BATTLE_TURN_INTERVAL)
        if ctx.battle_since is not None and now - ctx.battle_since > ctx.battle_wait:
            return self._main_story_walk_stuck(
                frame,
                f"战斗超过 {ctx.battle_wait:.0f} 秒仍未结算",
                evidence,
                objective_text,
            )
        return None

    def _handle_walk_victory_state(
        self,
        ctx: _WalkRuntimeState,
        frame,
        state: MainStoryWalkState,
        evidence: str,
        objective_text: str,
        now: float,
    ) -> bool | None:
        ctx.battle_since = None
        title = self._main_story_ocr(
            frame, VICTORY_TITLE_ROI, "推主线结算标题", ctx.threshold,
        )
        if not keyword_match_count(title, FAILED_KEYWORDS):
            ctx.failures = 0
            self._walk_set_stats(ctx.battles, ctx.advances, ctx.failures, ctx.interactions)
            self.log_info("自动推主线：结算完成，点「离开」。")
            if not self._walk_click_and_confirm(
                state, VICTORY_LEAVE_POINT, ctx.threshold, "离开",
            ):
                return self._main_story_walk_stuck(
                    frame, "点击「离开」后界面无变化", evidence, objective_text,
                )
            return None
        ctx.failures += 1
        self._walk_set_stats(ctx.battles, ctx.advances, ctx.failures, ctx.interactions)
        self.log_info(f"自动推主线：本场战斗失败（连续 {ctx.failures} 次）。")
        if ctx.failures > ctx.max_retries:
            return self._main_story_walk_stuck(
                frame,
                f"连续 {ctx.failures} 场战斗失败，疑似打不过该节点",
                evidence,
                objective_text,
            )
        point = self._walk_retry_point(frame, ctx.threshold)
        if point is None:
            return self._main_story_walk_stuck(
                frame,
                "战斗失败，但失败结算页没读到「重试」按钮",
                evidence,
                objective_text,
            )
        self.log_info("自动推主线：点「重试」再打一次。")
        if not self._walk_click_and_confirm(
            state, point, ctx.threshold, "重试",
        ):
            return self._main_story_walk_stuck(
                frame,
                "点击「重试」后失败结算页没有变化",
                evidence,
                objective_text,
            )
        ctx.last_progress_at = now
        return None

    def _handle_walk_reward_state(
        self,
        ctx: _WalkRuntimeState,
        frame,
        state: MainStoryWalkState,
        evidence: str,
        objective_text: str,
    ) -> bool | None:
        self.log_info("自动推主线：奖励弹窗，点击关闭。")
        point = self._main_story_reward_click_point(frame, ctx.threshold)
        if not self._walk_click_and_confirm(
            state, point, ctx.threshold, "奖励弹窗",
        ):
            return self._main_story_walk_stuck(
                frame, "点击「奖励弹窗」后界面无变化", evidence, objective_text,
            )
        return None

    def _handle_walk_skip_confirm_state(
        self,
        ctx: _WalkRuntimeState,
        frame,
        now: float,
    ) -> None:
        if ctx.skip_confirm_rounds >= SKIP_CONFIRM_ROUNDS:
            return
        ctx.skip_confirm_rounds += 1
        ctx.last_progress_at = now
        self.log_info("自动推主线：「跳过对话」确认框，点「确认」。")
        point = self._main_story_skip_confirm_point(frame, ctx.threshold)
        self._click_reference(*point)
        self.sleep(1.0)

    def _handle_walk_dialog_or_cutscene(
        self,
        ctx: _WalkRuntimeState,
        frame,
        state: MainStoryWalkState,
        evidence: str,
        objective_text: str,
        story_action,
        frame_signature,
        now: float,
    ) -> bool | None:
        cutscene_switched = (
            state is MainStoryWalkState.CUTSCENE
            and ctx.submitted_story is not None
            and (
                ctx.submitted_story.state is not MainStoryWalkState.CUTSCENE
                or (
                    ctx.cutscene_skips < CUTSCENE_MAX_SKIPS
                    and (
                        not story_action.same_step(ctx.submitted_story)
                        or scene_motion_delta(
                            ctx.submitted_cutscene_signature, frame_signature,
                        )
                        >= ctx.still_threshold
                    )
                )
            )
        )
        step_changed = ctx.submitted_story is None or (
            cutscene_switched
            if state is MainStoryWalkState.CUTSCENE
            else not story_action.same_step(ctx.submitted_story)
        )
        if step_changed:
            if ctx.submitted_story is not None:
                ctx.last_progress_at = now
            ctx.story_attempts = 0
        if ctx.story_attempts != 0 and now < ctx.story_retry_at:
            return None
        if ctx.story_attempts >= STORY_CLICK_ATTEMPTS:
            return self._main_story_walk_stuck(
                frame, f"{story_action.label}后剧情未推进", evidence, objective_text,
            )
        point = story_action.point or self._main_story_subtitle_point(frame, ctx.threshold)
        if state is MainStoryWalkState.CUTSCENE:
            if ctx.story_attempts == 0:
                ctx.dialogue_before_skip = self._walk_dialogue_before_skip(frame, ctx.threshold)
            ctx.submitted_cutscene_signature = frame_signature
            ctx.cutscene_skips += 1
        ctx.story_attempts += 1
        ctx.submitted_story = story_action
        ctx.story_retry_at = now + STORY_CLICK_CONFIRM_SECONDS
        self.log_info(f"自动推主线：{story_action.label}（第 {ctx.story_attempts} 次）。")
        self._click_reference(*point)
        self.sleep(0.8)
        return None

    def _handle_walk_terminal_or_wait_state(
        self,
        ctx: _WalkRuntimeState,
        frame,
        state: MainStoryWalkState,
        evidence: str,
        objective_text: str,
        now: float,
    ) -> bool | None:
        if state is MainStoryWalkState.ALL_CLEAR:
            self.save_frame("main_story_walk_all_clear", frame)
            self.info_set("推主线停止原因", "主线已完成")
            self.log_info("自动推主线：主线已全部完成，任务正常结束。")
            return True
        if state is MainStoryWalkState.LOBBY:
            if ctx.waiting_since is None:
                ctx.waiting_since = now
            if now - ctx.waiting_since >= ctx.confirm_seconds:
                return self._main_story_walk_stuck(
                    frame,
                    "未识别到主线野外场景（追踪条显示「开始难度」＝还站在大厅，"
                    "请先进入主线野外场景再启动）",
                    evidence,
                    objective_text,
                )
            return None
        if state is MainStoryWalkState.NPC_TALK:
            # 身旁普通 NPC 的聊天页：追踪条目标就是它时，脚本再怎么点也推进
            # 不了主线，直接停任务让玩家处理（issue #87）。
            if ctx.waiting_since is None:
                ctx.waiting_since = now
            if now - ctx.waiting_since >= NPC_TALK_CONFIRM_SECONDS:
                return self._main_story_walk_stuck(
                    frame,
                    "停在了NPC对话界面，自动推主线无法从这里继续；"
                    "请手动结束对话（点左上角返回）后再启动本任务",
                    evidence,
                    objective_text,
                )
            return None
        if state is MainStoryWalkState.UNKNOWN:
            if ctx.waiting_since is None:
                ctx.waiting_since = now
            if now - ctx.waiting_since >= ctx.confirm_seconds:
                reason = "界面持续无法识别"
                if ctx.submitted_story is not None:
                    reason = f"{ctx.submitted_story.label}后无法确认剧情是否推进"
                return self._main_story_walk_stuck(
                    frame, reason, evidence, objective_text,
                )
        return None

    def _walk_post_step_checks(
        self,
        ctx: _WalkRuntimeState,
        frame,
        state: MainStoryWalkState,
        evidence: str,
        objective_text: str,
        signature: str,
        delta: float,
    ) -> bool | None:
        now = monotonic()
        if ctx.submitted_story is not None and now >= ctx.story_retry_at + ctx.confirm_seconds:
            reason = f"{ctx.submitted_story.label}后无法确认剧情是否推进"
            return self._main_story_walk_stuck(
                frame, reason, evidence, objective_text,
            )
        if state is not MainStoryWalkState.FIELD:
            ctx.prompt_point = None
            ctx.prompt_since = None
            ctx.interact_failures = 0
        if state not in BATTLE_STATES and stuck_due(
            ctx.last_progress_at, now, ctx.stuck_seconds,
        ):
            return self._main_story_walk_stuck(
                frame,
                f"主线目标 {ctx.stuck_seconds:.0f} 秒没有推进",
                evidence,
                objective_text,
            )
        ctx.cycles += 1
        if ctx.probe and ctx.probe_lines is not None:
            ctx.probe_lines.append(
                f"{now - ctx.started_at:8.1f}s {state.value} "
                f"delta={delta:5.1f} 目标={signature or '-'}",
            )
            if ctx.cycles % PROBE_FLUSH_EVERY == 0:
                self.write_probe_text(
                    "main_story_walk_probe.txt",
                    ctx.probe_lines[-200:],
                    info_label="推主线调试文件",
                )
        return None

    def _walk_state(
        self,
        frame,
        threshold: float,
    ) -> tuple[MainStoryWalkState, str, str, bool, StoryAction | None]:
        """识别当前界面及可见的剧情点击目标。"""

        header = self._main_story_ocr(
            frame, TRACKER_HEADER_ROI, "推主线追踪条标题", threshold,
        )
        objective = self._main_story_ocr(
            frame, TRACKER_OBJECTIVE_ROI, "推主线当前目标", threshold,
        )
        reward_hint = self._main_story_ocr(
            frame, REWARD_POPUP_HINT_ROI, "推主线奖励提示", threshold,
        )
        reward_title = self._main_story_ocr(
            frame, REWARD_POPUP_TITLE_ROI, "推主线奖励标题", threshold,
        )
        victory = self._main_story_ocr(
            frame, VICTORY_LEAVE_ROI, "推主线结算离开", threshold,
        )
        battle = self._main_story_ocr(
            frame, LIST_BUTTON_ROI, "推主线战斗按钮", threshold,
        )
        tracker_start = self._main_story_ocr(
            frame, QUEST_START_ROI, "推主线追踪条开始难度", threshold,
        )
        all_clear = self._main_story_ocr(
            frame, ALL_CLEAR_ROI, "推主线完成提示", threshold,
        )

        skip_confirm = cutscene = story = ""
        cutscene_bars = False
        story_action = None
        state = classify_main_story_walk_state(
            reward_text=f"{reward_title} {reward_hint}",
            victory_text=victory,
            battle_text=battle,
            tracker_start_text=tracker_start,
            all_clear_text=all_clear,
            tracker_header_text=header,
            objective_text=objective,
        )
        if state is MainStoryWalkState.UNKNOWN:
            # 过场/跳过确认/剧情字幕只在认不出界面时才补测：野外每轮都测
            # 等于十几次 OCR，而且字幕 ROI 在野外会读到 HUD 上的杂字。
            # NPC 聊天页要先认：它的中央对白会被下面的字幕/跳过确认 OCR 读到，
            # 抢先判定就不会把它当成认不出的界面干等。
            if self._walk_npc_talk_visible(frame):
                evidence = "NPC对话页（左上返回+右下F1键帽）"
                return (
                    MainStoryWalkState.NPC_TALK, evidence, objective,
                    bool(normalize_ocr_text(header) or normalize_ocr_text(objective)), None,
                )
            skip_confirm = self._main_story_ocr(
                frame, SKIP_CONFIRM_TITLE_ROI, "推主线跳过对话标题", threshold,
            ) + self._main_story_ocr(
                frame, SKIP_CONFIRM_BODY_ROI, "推主线跳过对话正文", threshold,
            )
            cutscene = self._main_story_ocr(
                frame, CUTSCENE_SKIP_HINT_ROI, "推主线跳过剧情", threshold,
            )
            story = " ".join(
                self._main_story_ocr(frame, bounds, "推主线剧情字幕", threshold)
                for bounds in STORY_SUBTITLE_ROIS
            )
            state = classify_main_story_walk_state(
                skip_confirm_text=skip_confirm,
                cutscene_text=cutscene,
                reward_text=f"{reward_title} {reward_hint}",
                victory_text=victory,
                battle_text=battle,
                tracker_start_text=tracker_start,
                all_clear_text=all_clear,
                tracker_header_text=header,
                objective_text=objective,
                story_text=story,
            )
            if state in (MainStoryWalkState.UNKNOWN, MainStoryWalkState.STORY_DIALOG,
                         MainStoryWalkState.CUTSCENE):
                story_choices = any(
                    hint in skip_confirm + story for hint in ("请选择回答", "请选择对话")
                )
                if story_choices:
                    state = MainStoryWalkState.UNKNOWN
                else:
                    story_action, visual_skip = self._walk_story_action(
                        frame, state, story, threshold, center_text=skip_confirm,
                    )
                    if visual_skip:
                        cutscene = f"跳过图标+F2键帽（OCR={cutscene or '-'}）"
                    elif story_action is None:
                        cutscene_bars = self._main_story_cutscene_bars(frame)
            if story_action is not None:
                state = story_action.state
                if state is MainStoryWalkState.STORY_DIALOG and story_action.point is not None:
                    story = f"对白继续：{story_action.line or '继续箭头'}"

        evidence = (
            f"标题={header or '-'};目标={objective or '-'};离开={victory or '-'};"
            f"战斗={battle or '-'};奖励={reward_hint or '-'};开始={tracker_start or '-'};"
            f"完成={all_clear or '-'};跳确认={skip_confirm or '-'};"
            f"过场={cutscene or ('黑边' if cutscene_bars else '-')};字幕={story or '-'}"
        )
        tracker_seen = bool(
            normalize_ocr_text(header) or normalize_ocr_text(objective),
        )
        return state, evidence, objective, tracker_seen, story_action

    def _walk_npc_talk_visible(self, frame) -> bool:
        """是不是身旁普通 NPC 的聊天页：左上「<」返回键和右下 F1 键帽同时在。"""

        if frame is None or getattr(frame, "size", 0) == 0:
            return False
        for spec in (NPC_TALK_BACK, NPC_TALK_KEYCAP):
            if not task_vision.passes_match(
                self._walk_match_spec(frame, spec), spec, getattr(self, "config", {}),
            ):
                return False
        return True

    def _walk_story_action(
        self, frame, state, story, threshold, center_text: str = "",
    ) -> tuple[StoryAction | None, bool]:
        cutscene_line = story.strip() if normalize_ocr_text(story) else center_text.strip()
        skip_point = self._walk_story_skip_point(frame)
        if skip_point is not None:
            return StoryAction(MainStoryWalkState.CUTSCENE, skip_point, cutscene_line), True
        if state is MainStoryWalkState.CUTSCENE:
            return StoryAction(state, CUTSCENE_SKIP_POINT, cutscene_line), False
        bubble_action = self._walk_story_bubble_action(frame, threshold)
        if bubble_action is not None:
            return bubble_action, False
        subtitle = self._walk_subtitle_action(frame, story, threshold)
        return (subtitle if subtitle.point is not None or subtitle.line else None), False

    def _walk_subtitle_action(self, frame, story: str, threshold: float) -> StoryAction:
        arrow = self._walk_match_spec(frame, STORY_SUBTITLE_ARROW)
        if task_vision.passes_match(arrow, STORY_SUBTITLE_ARROW, self.config):
            # 字幕只用于区分前后两句。短字幕或 OCR 漏读时仍可点已经定位的箭头。
            line = self._walk_centered_story_text(frame, threshold)
            if not line:
                line = "".join(re.findall(r"[\u3400-\u9fff]", story))
            return StoryAction(
                MainStoryWalkState.STORY_DIALOG,
                self._walk_reference_point(frame, arrow),
                line,
                subtitle_arrow=True,
            )
        line = (
            normalize_ocr_text(story, alnum_only=True) if _looks_like_story_subtitle(story) else ""
        )
        return StoryAction(MainStoryWalkState.STORY_DIALOG, None, line)

    def _walk_centered_story_text(self, frame, threshold: float) -> str:
        # 黑底旁白用独立的中央 OCR 区域来跟踪当前句子。
        if np.mean(np.max(frame[::16, ::16, :3], axis=2) <= 24) < .98:
            return ""
        text = self._main_story_ocr(frame, STORY_CENTER_TEXT_ROI, "推主线黑底旁白", threshold)
        han = re.findall(r"[\u3400-\u9fff]", text)
        if len(han) >= 2 or (han and text.endswith(("。", "！", "？", "…"))):
            return normalize_ocr_text(text, alnum_only=True)
        return ""

    def _walk_dialogue_before_skip(self, frame, threshold: float) -> StoryAction | None:
        bubble = self._walk_story_bubble_action(frame, threshold, allow_unreadable=True)
        if bubble is not None:
            return bubble
        story = " ".join(
            self._main_story_ocr(frame, bounds, "推主线剧情字幕", threshold)
            for bounds in STORY_SUBTITLE_ROIS
        )
        subtitle = self._walk_subtitle_action(frame, story, threshold)
        return subtitle if subtitle.line or subtitle.point is not None else None

    def _walk_story_skip_point(self, frame) -> tuple[float, float] | None:
        icon = self._walk_match_spec(frame, STORY_SKIP_ICON)
        if not task_vision.passes_match(icon, STORY_SKIP_ICON, self.config):
            return None
        keycap = self._walk_match_spec(frame, STORY_SKIP_KEYCAP)
        if not task_vision.passes_match(keycap, STORY_SKIP_KEYCAP, self.config):
            return None
        x, y = self._walk_reference_point(frame, icon)
        key_x, key_y = self._walk_reference_point(frame, keycap)
        return (x, y) if abs(x - key_x) <= STORY_POINT_TOLERANCE and 34 <= key_y - y <= 57 else None

    def _walk_story_bubble_action(
        self, frame, threshold: float, *, allow_unreadable: bool = False,
    ) -> StoryAction | None:
        bounds = _story_bubble_bounds(frame)
        if bounds is None:
            return None
        x1, y1, x2, y2 = bounds
        width, height = x2 - x1, y2 - y1
        arrow_area = (x2 - .24 * width, y1 + .42 * height, x2 - .02 * width, y1 + .90 * height)
        spec = replace(STORY_BUBBLE_ARROW, relative_roi=arrow_area)
        arrow = self._walk_match_spec(frame, spec)
        if not task_vision.passes_match(arrow, spec, self.config):
            return None
        text_area = (x1 + .18 * width, y1 + .16 * height, x2 - .05 * width, y1 + .62 * height)
        line = self._main_story_ocr(frame, text_area, "推主线中央对白", threshold)
        line = normalize_ocr_text(line, alnum_only=True) if _looks_like_story_subtitle(line) else ""
        if not line and not allow_unreadable:
            return None
        return StoryAction(
            MainStoryWalkState.STORY_DIALOG,
            self._walk_reference_point(frame, arrow),
            line,
        )

    def _walk_interact_target(self, frame):
        """找画面里的「F」交互键帽：找到返回 (参考坐标, 模板名, 匹配分)。

        键帽是游戏自己在物件旁画的，位置随物件走，所以只能整块场景搜；
        分数不过阈值就当作没有提示，绝不点「大概位置」。
        """

        spec = INTERACT_WORLD_KEYCAP
        return self._walk_keycap_target(frame, spec)

    def _walk_hud_interact_target(self, frame):
        """右下角圆形「!」按钮下面那个「F」：只在它真的画出来时才算数。"""

        spec = INTERACT_HUD_KEYCAP
        return self._walk_keycap_target(frame, spec)

    def _walk_keycap_target(self, frame, spec):
        """跑一次键帽模板，过阈值就换算成参考坐标返回 (点, 名字, 分数)。"""

        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        best = self._walk_match_spec(frame, spec)
        if best is None or best.score <= 0:
            return None
        if not task_vision.passes_match(
            best, spec, getattr(self, "config", {}),
        ):
            return None
        return self._walk_reference_point(frame, best), spec.name, best.score

    def _walk_reference_point(self, frame, match) -> tuple[float, float]:
        """匹配结果的中心点换算成 1080p 参考坐标。"""

        height, width = frame.shape[:2]
        x, y = match.position
        box_width, box_height = match.size
        return (
            (x + box_width / 2) * REFERENCE_WIDTH / max(1, width),
            (y + box_height / 2) * REFERENCE_HEIGHT / max(1, height),
        )

    def _walk_match_spec(self, frame, spec) -> MatchResult:
        """跑一次模板匹配；模板缺失/内存不足都只记一次，不打断主循环。"""

        cache = self.__dict__.get("_walk_templates")
        if cache is None:
            cache = self.__dict__.setdefault("_templates", {})
        try:
            return task_vision.match_template(
                frame,
                spec,
                getattr(self, "config", {}),
                TEMPLATE_DIR,
                cache=cache,
                min_size=8,
                skip_scale_errors=True,
            )
        except RuntimeError as exc:
            if not getattr(self, "_walk_missing_template", False):
                self._walk_missing_template = True
                self.log_warning(str(exc), notify=True)
            return EMPTY_MATCH
        except (cv2.error, MemoryError, ValueError) as exc:
            self.info_set("推主线交互匹配错误", str(exc))
            return EMPTY_MATCH

    def _walk_try_interact(self, frame, threshold: float) -> bool:
        """画面上有「F」提示就用鼠标点它。

        这个客户端不处理 PostMessage 注入的按键（实测 F/E/ESC 发了都不动），
        鼠标消息却照收，所以交互一律走点击——手机版本来就是点这几个按钮。
        点完必须看到「提示条消失」或「界面离开野外」才算成立，否则换下一个
        入口再点一次；两个入口都没反应就交回主循环，不盲试。
        """

        target = self._walk_interact_target(frame)
        if target is None:
            return False
        point, name, score = target
        self.log_info(
            f"自动推主线：检测到交互提示「{name}」（匹配 {score:.2f}，"
            f"位于参考坐标 {point[0]:.0f},{point[1]:.0f}），点提示条交互。",
        )
        attempts = [
            (
                "提示条",
                (
                    point[0] + INTERACT_PROMPT_OFFSET[0],
                    point[1] + INTERACT_PROMPT_OFFSET[1],
                ),
            ),
        ]
        hud = self._walk_hud_interact_target(frame)
        if hud is not None:
            hud_point = hud[0]
            attempts.append(
                (
                    "右下角交互按钮",
                    (
                        hud_point[0] + INTERACT_HUD_BUTTON_OFFSET[0],
                        hud_point[1] + INTERACT_HUD_BUTTON_OFFSET[1],
                    ),
                ),
            )
        for action, (click_x, click_y) in attempts:
            self._click_reference(click_x, click_y)
            self.sleep(INTERACT_CLICK_SETTLE_SECONDS)
            if self._walk_prompt_consumed(threshold):
                self.log_info(f"自动推主线：点「{action}」后交互生效。")
                return True
            self.log_info(f"自动推主线：点「{action}」后提示还在，换下一个入口。")
        return False

    def _walk_prompt_consumed(self, threshold: float) -> bool:
        """点完交互入口后的确认：提示条消失或者界面离开野外才算真的点到了。"""

        deadline = monotonic() + max(1.0, INTERACT_CONFIRM_SECONDS)
        absent_frames = 0
        while monotonic() < deadline:
            self.sleep(0.5)
            try:
                frame = self.capture_frame()
            except Exception as exc:
                self.info_set("推主线截图错误", str(exc))
                continue
            state, *_rest = self._walk_state(frame, threshold)
            if state not in (MainStoryWalkState.FIELD, MainStoryWalkState.UNKNOWN):
                return True
            if state is MainStoryWalkState.FIELD and self._walk_interact_target(frame) is None:
                absent_frames += 1
                if absent_frames >= 2:
                    return True
            else:
                absent_frames = 0
        return False

    def _walk_advance(self, mode: str) -> None:
        """让游戏继续走：点追踪条目标行（行左边的「E」也是点这一行）。

        这个客户端不吃注入的按键，所以「按 E 键」也只实现成点那个 E 键帽——
        手机版点它和按 E 触发的是同一段逻辑。坐标取实测点，避开「+」。
        """

        if mode in ("点击追踪条", "两者都试", ""):
            self._click_reference(*TRACKER_OBJECTIVE_POINT)
            if mode == "两者都试":
                self.sleep(0.5)
        if mode in ("按 E 键", "两者都试"):
            self._click_reference(*TRACKER_E_POINT)

    def _walk_retry_point(self, frame, threshold: float) -> tuple[float, float] | None:
        """失败结算页「重试」在哪儿：只认 OCR 到的重试文字，没有兜底点。"""

        boxes, crop = self._main_story_ocr_boxes(
            frame, RETRY_BUTTON_ROI, "推主线重试按钮", threshold,
        )
        for box in boxes:
            if not _looks_like_retry_button(getattr(box, "name", "")):
                continue
            return self._main_story_box_point(RETRY_BUTTON_ROI, crop, box)
        return None

    def _walk_click_and_confirm(
        self,
        previous: MainStoryWalkState,
        point: tuple[float, float],
        threshold: float,
        action: str,
    ) -> bool:
        """点一下并确认界面离开了 previous；输入被吞就重试，不一次定生死。"""

        return self._main_story_confirm_click(
            point,
            action,
            wait_change=lambda: self._walk_wait_change(previous, CLICK_CONFIRM_SECONDS, threshold),
            log_prefix="自动推主线",
        )

    def _walk_wait_change(
        self,
        previous: MainStoryWalkState,
        timeout: float,
        threshold: float,
    ) -> bool:
        return self._main_story_wait_state_change(
            previous,
            timeout,
            threshold,
            read_state=lambda frame, thr: (self._walk_state(frame, thr)[0], None),
            capture_error_label="推主线截图错误",
        )

    def _walk_set_stats(
        self,
        battles: int,
        advances: int,
        failures: int,
        interactions: int = 0,
    ) -> None:
        self.info_set("推主线战斗次数", battles)
        self.info_set("推主线推进次数", advances)
        self.info_set("推主线失败次数", failures)
        self.info_set("推主线交互次数", interactions)

    def _main_story_walk_stuck(
        self,
        frame,
        reason: str,
        evidence: str = "",
        objective: str = "",
    ) -> bool:
        """卡住出口：存图 → 托盘通知 → 置顶弹框 → 停任务等玩家处理。"""

        path = self.save_frame("main_story_walk_stuck", frame)
        self.write_probe_text(
            "main_story_walk_stuck.txt",
            [
                f"原因：{reason}",
                f"目标：{objective or '<未识别>'}",
                f"界面：{evidence or '<无>'}",
                f"截图：{path}",
            ],
            info_label="推主线存证文件",
        )
        self.info_set("推主线停止原因", reason)
        message = (
            f"自动推主线已停止：{reason}。\n\n"
            f"当前目标：{objective or '未识别'}\n"
            "可能需要在游戏里手动处理（解谜、机关、对话选项等），"
            "处理完后可以重新启动本任务。\n"
            "如果这是刚启动就停：请确认人物已经站在主线野外场景里"
            "（右上角追踪条写着「主线」和当前目标），"
            "或者改用「主线模式 = 快速探索」进已通关关卡刷取。\n"
            f"截图已保存：{path}"
        )
        self.log_error(
            f"自动推主线卡住：{reason}；已保存 probe_outputs/main_story_walk_stuck.png",
            notify=True,
        )
        if bool(self.config.get("主线置顶弹框", True)):
            show_topmost_alert(message)
        return False
