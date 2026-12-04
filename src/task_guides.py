"""Illustrated task guides shipped with the native client."""

from pathlib import Path

GUIDE_ROOT = Path(__file__).resolve().parents[1] / "docs" / "guides"
# task class name -> (title, guide file stem, summary)
GUIDES = {
    "MapCollectionTask": ("每周跑图", "collection", "选择卡带，按周进度完成采集。"),
    "MapTradeTask": ("每日跑商", "trade", "先确认买卖范围，再开始每日跑商。"),
    "QuickHuntTask": ("快速狩猎", "quick-hunt", "安排米饭用途，按需补充属性圣石。"),
    "DailySettlementTask": ("每日结算", "daily-settlement", "配置首轮免费资源分配与一键结算。"),
    "EquipmentDailyTask": ("装备分解与精炼", "equipment-daily", "分解一件 N/R 装备并精炼一次。"),
    "MissionRewardTask": ("每日及每周奖励", "mission-rewards", "在日常结束后领取任务奖励。"),
    "MainStoryFarmTask": (
        "主线快速探索",
        "main-story",
        "优先循环快速探索；没有快速探索入口时转为野外自动推进。",
    ),
}
