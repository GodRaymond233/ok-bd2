from pathlib import Path

from src.tasks.debug_registry import DEBUG_ONETIME_TASKS, DEBUG_TRIGGER_TASKS

ICON_DIR = Path(__file__).resolve().parents[2] / "icons" / "tasks"
FAILURE_PROMPT_OPTION = "任务失败时弹窗提醒"
DAILY_COLOR = {"light": "#0F6CBD", "dark": "#62ABF5"}

# Groups remain ordinary ok-script task filters.
GROUPS = {
    "日常/周常": ("page-daily", DAILY_COLOR, {
        "DailyBatchTask": "daily-batch", "DailyTask": "guild-tavern",
        "FreeGachaTask": "free-gacha", "QuickHuntTask": "quick-hunt",
        "SquareGoddessTask": "square-goddess", "MapCollectionTask": "map-collection",
        "MapTradeTask": "map-trade", "PVPTask": "mirror-war",
        "EquipmentDailyTask": "equipment-refine", "ActivityDailyTask": "activity-daily",
        "MissionRewardTask": "mission-reward",
    }),
    "领奖与互动": ("group-claim", {"light": "#0A7287", "dark": "#4CC6DC"}, {
        "MailRewardTask": "mail-reward", "GlutalkTask": "glutalk",
    }),
    "自动刷级": ("group-farm", {"light": "#4A52C4", "dark": "#A0A8FF"}, {
        "MainStoryFarmTask": "main-story-farm", "BargainLevelTask": "bargain-level",
        "QuickSuppressionTask": "quick-suppression",
    }),
    "启动": ("group-auto", {"light": "#2E6A9A", "dark": "#82BCEB"}, {
        "AutoLoginTask": "auto-login", "LauncherTask": None,
    }),
    "上游扩展": ("page-lab", {"light": "#6E55C8", "dark": "#B6A8FF"}, {
        "EventClaimTask": "group-lab-event", "PassRewardTask": "dev-pass-reward",
        "EventQuickBattlePreviewTask": "group-lab-event", "ArcadeBrowseTask": "dev-arcade",
        "TowerSweepTask": "dev-tower-sweep", "DoomBookTask": "dev-doom-book",
        "AffinityTalkTask": "dev-affinity-talk", "GearRefineTask": "dev-gear-refine",
        "CloseGameTask": "dev-close-game", "TradeInventoryTask": "dev-trade-inventory",
    }),
    "测试": ("page-tests", {"light": "#4E6377", "dark": "#A2B4C6"}, {
        "BD2MouseClickInputTestTask": "dev-mouse-click",
        "BD2MouseWheelInputTestTask": "dev-mouse-wheel",
        "BD2BackgroundMouseClickInputTestTask": "group-test-input",
        "BD2ClickModeSelectorTask": "group-test-input", "BD2ProbeTask": "group-test-probe",
        "BD2MapCollectionProbeTask": "group-test-probe",
        "BD2MapTradeSellTestTask": "group-test-probe",
        "BD2BusinessCollectTestTask": "group-test-probe", "BD2OneTimeTask": "group-test-probe",
        "BD2DiagnosisTask": "dev-diagnosis",
    }),
}
TASK_ICONS = {cls: stem for _, _, tasks in GROUPS.values() for cls, stem in tasks.items()}


def icon_path(stem):
    return str(ICON_DIR / f"{stem}.svg")


def tinted(stem, tint):
    from ok.ui.qt.kit.icons import load_icon, tinted_icon

    return tinted_icon(load_icon(icon_path(stem)), tint)


def apply_task_icons(executor):
    for task in (*executor.onetime_tasks, *getattr(executor, "trigger_tasks", ())):
        cls = type(task).__name__
        for name, (group_icon, _, tasks) in GROUPS.items():
            if stem := tasks.get(cls):
                task.icon = icon_path(stem)
                task.group_name = name
                task.group_icon = icon_path(group_icon)
                break


def release_guard(config):
    debug = {name for _, name in DEBUG_ONETIME_TASKS + DEBUG_TRIGGER_TASKS}
    return [name for key in ("onetime_tasks", "trigger_tasks")
            for _, name in config.get(key, ()) if name in debug]
