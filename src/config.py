# ruff: noqa: E501

import os
import tomllib
from pathlib import Path

from ok import Box
from ok.util.GlobalConfig import create_basic_options

from src import GAME_EXE, HWND_CLASS
from src.compat.app_shortcuts import disable_framework_shortcuts
from src.compat.child_session import enable_child_session_delivery_guard
from src.compat.executor_cleanup import enable_executor_cleanup
from src.compat.starter_guard import enable_starter_launch_guard
from src.compat.starter_launch import (
    ATTACH,
    CUSTOM,
    LAUNCH_CLIENT,
    LAUNCH_MODE,
    LAUNCH_TARGET,
    SHOW_CLIENT_SWITCH,
    STARTER,
    child_starter_arguments,
    custom_launch_target,
    enable_starter_launch_uri,
)
from src.compat.update_card_ui import STARTUP_UPDATE_CHECK
from src.compat.windows_graphics import WGC_MIN_CAPTURE_SIZE, enable_windows_10_wgc
from src.game_path import CLIENT_GAME_IDS, calculate_pc_exe_path, default_launch_client
from src.interaction.BD2Interaction import BD2Interaction
from src.process_feature import process_feature
from src.telemetry import TELEMETRY_OPTION, TELEMETRY_OPTION_DESCRIPTION
from src.ui.task_icons import DAILY_COLOR, FAILURE_PROMPT_OPTION, GROUPS

# This marker is replaced with the Git tag when PyAppify creates the update
# repository.  Source checkouts always read the project version from pyproject.
version = "release-tag-unset"


def runtime_version(project_file: Path | None = None) -> str:
    """Return the source package version or the inlined update-repository tag."""
    project_file = project_file or Path(__file__).resolve().parents[1] / "pyproject.toml"
    if project_file.is_file():
        with project_file.open("rb") as file:
            return tomllib.load(file)["project"]["version"]
    if version == "release-tag-unset":
        raise RuntimeError("Missing pyproject.toml and PyAppify release tag.")
    return version

enable_executor_cleanup()
enable_child_session_delivery_guard()
disable_framework_shortcuts()
enable_windows_10_wgc()
enable_starter_launch_uri()
enable_starter_launch_guard()

DX11_OPTION = "Launch with DX11"


def validate_basic_option(key, value):
    if key == LAUNCH_CLIENT and value not in CLIENT_GAME_IDS:
        return False, "请选择 001 原版客户端或 002 无和谐客户端"
    if key == LAUNCH_TARGET and value:
        try:
            custom_launch_target(value)
        except (ValueError, OSError) as error:
            return False, str(error)
    if key == DX11_OPTION and bool(value):
        return (
            False,
            "ok-bd2 通过 Neowiz Starter 启动游戏，暂不支持由程序强制传递 DX11 参数。",
        )
    return True, ""


def open_resolution_dialog():
    from src.ui.task_dialogs import ResolutionDialog, open_dialog

    open_dialog(ResolutionDialog, ())


def open_backup_dialog():
    from src.ui.backups import manage_backups

    manage_backups()


def open_voice_patch_dialog():
    from src.ui.task_dialogs import open_dialog
    from src.ui.voice_patch_dialog import VoicePatchDialog

    open_dialog(VoicePatchDialog, ())


basic_options = create_basic_options()
basic_options.validator = validate_basic_option
basic_options.default_config = dict(basic_options.default_config or {})
basic_options.default_config[TELEMETRY_OPTION] = True
basic_options.default_config[FAILURE_PROMPT_OPTION] = True
basic_options.default_config[STARTUP_UPDATE_CHECK] = True
basic_options.default_config["Start/Stop"] = "None"
basic_options.default_config.update({LAUNCH_MODE: STARTER, LAUNCH_TARGET: ""})
basic_options.default_config.update({LAUNCH_CLIENT: default_launch_client(), SHOW_CLIENT_SWITCH: True})
basic_options.config_description = dict(basic_options.config_description or {})
basic_options.config_description[TELEMETRY_OPTION] = TELEMETRY_OPTION_DESCRIPTION
basic_options.config_description[STARTUP_UPDATE_CHECK] = "打开客户端后在后台检查新版，有更新时提示。"
basic_options.config_description[FAILURE_PROMPT_OPTION] = "询问是否生成问题报告；独立任务异常的置顶提醒也跟随此开关。"
basic_options.config_description[LAUNCH_TARGET] = "填写游戏 .exe、.lnk、.url 的绝对路径，或 browndust2、googleplaygames 游戏协议。"
basic_options.config_type = dict(basic_options.config_type or {})
basic_options.config_type[DX11_OPTION] = {"hidden": True}
basic_options.config_type[LAUNCH_MODE] = {"type": "drop_down", "options": [STARTER, ATTACH, CUSTOM], "group": "Game"}
basic_options.config_type[LAUNCH_TARGET] = {"group": "Game"}
basic_options.config_type[LAUNCH_CLIENT] = {"type": "drop_down", "options": list(CLIENT_GAME_IDS), "group": "Game"}
basic_options.config_type[SHOW_CLIENT_SWITCH] = {"group": "Game"}
basic_options.config_type["002 语音补丁"] = {
    "type": "button", "callback": open_voice_patch_dialog, "group": "Game",
}
basic_options.config_type["游戏窗口校准"] = {
    "type": "button", "callback": open_resolution_dialog, "group": "Game",
}
basic_options.config_type["配置备份与恢复"] = {
    "type": "button", "callback": open_backup_dialog, "group": "Application",
}
basic_options.config_type[TELEMETRY_OPTION] = {"group": "Application"}
basic_options.config_type[FAILURE_PROMPT_OPTION] = {"group": "Application"}
basic_options.config_type[STARTUP_UPDATE_CHECK] = {"group": "Application"}

def blur_area(width, height):
    return Box(width * 0, height * 0.9769, to_x=width * 0.0943, to_y=height * 1)


config = {
    "custom_tasks": True,
    "debug": False,
    "gui": {"type": "qt"},
    "game_name": "棕色尘埃 2",
    "child_session": {"resolution": (1920, 1080)},
    "custom_tabs": [["src.ui.daily", "DailyTab"], ["src.ui.report", "ReportTab"]],
    "task_category_icons": {"all": "grid", "onetime": "play", "trigger": "pulse"},
    "task_category_colors": {
        "all": DAILY_COLOR, "onetime": DAILY_COLOR, "trigger": GROUPS["启动"][1],
        **{f"group:{name}": GROUPS[name][1] for name in ("日常/周常", "自动刷级", "领奖与互动", "启动")},
    },
    "config_folder": "configs",
    "global_configs": [basic_options],
    "blur_area": blur_area,
    "gui_icon": "icons/icon.png",
    "wait_until_before_delay": 0,
    "wait_until_check_delay": 0,
    "wait_until_settle_time": 0,
    "ocr": {
        "default": {
            "lib": "onnxocr",
            "auto_simplify": True,
            "params": {
                "use_openvino": True,
                # ok-script forwards only use_openvino/use_npu here;
                # onnxocr-ppocrv6 0.0.1 therefore keeps its safe AsyncInferQueue default (1).
            },
        },
    },
    "windows": {
        "exe": GAME_EXE,
        "hwnd_class": HWND_CLASS,
        "launch_arguments": child_starter_arguments,
        "calculate_pc_exe_path": calculate_pc_exe_path,
        "interaction": [BD2Interaction],
        "capture_method": [
            "WGC",
            "BitBlt_RenderFull",
            "ForegroundBitBlt",
        ],
        "check_hdr": False,
        "force_no_hdr": False,
        "require_bg": True,
        "start_exe": True,
    },
    "start_timeout": 120,
    "window_size": {
        "width": 1280,
        "height": 800,
        "min_width": 1024,
        "min_height": 680,
    },
    "supported_resolution": {
        "ratio": "16:9",
        "min_size": WGC_MIN_CAPTURE_SIZE,
        "resize_to": [
            (3840, 2160),
            (2560, 1440),
            (1920, 1080),
            (1280, 720),
        ],
    },
    "links": {
        "default": {
            "github": "https://github.com/GodRaymond233/ok-bd2",
            "share": "项目下载：https://github.com/GodRaymond233/ok-bd2",
            "faq": "https://godraymond233.github.io/ok-bd2/",
            "download": "https://github.com/GodRaymond233/ok-bd2/releases/latest",
        }
    },
    "about": """
        <p>本软件免费开源，供个人学习 Python、计算机视觉和界面自动化使用。</p>
        <p>使用前请了解游戏服务条款及账号风险，自行决定是否启用自动化。</p>
        <p>本软件使用 MiSans 字体。MiSans © 小米科技有限责任公司。
        字体许可协议随附于 assets/fonts/LICENSE.txt。</p>
    """,
    "log_file": "logs/ok-bd2.log",
    "error_log_file": "logs/ok-bd2_error.log",
    "screenshots_folder": "screenshots",
    "gui_title": "ok-bd2",
    "template_matching": {
        "coco_feature_json": os.path.join("assets", "coco_annotations.json"),
        "default_horizontal_variance": 0.002,
        "default_vertical_variance": 0.002,
        "default_threshold": 0.7,
        "feature_processor": process_feature,
    },
    "template_tab": {
        "generate_label_enum": True,
        "label_enum_relative_path": "src/Labels",
    },
    "version": runtime_version(),
    "my_app": [
        "src.globals",
        "Globals",
    ],
    "onetime_tasks": [
        ["src.tasks.DailyBatchTask", "DailyBatchTask"],
        ["src.tasks.DailyTask", "DailyTask"],
        ["src.tasks.FreeGachaTask", "FreeGachaTask"],
        ["src.tasks.QuickHuntTask", "QuickHuntTask"],
        ["src.tasks.DailySettlementTask", "DailySettlementTask"],
        ["src.tasks.BargainLevelTask", "BargainLevelTask"],
        ["src.tasks.QuickSuppressionTask", "QuickSuppressionTask"],
        ["src.tasks.SquareGoddessTask", "SquareGoddessTask"],
        ["src.tasks.MapCollectionTask", "MapCollectionTask"],
        ["src.tasks.MapTradeTask", "MapTradeTask"],
        ["src.tasks.PVPTask", "PVPTask"],
        ["src.tasks.EquipmentDailyTask", "EquipmentDailyTask"],
        ["src.tasks.ActivityDailyTask", "ActivityDailyTask"],
        ["src.tasks.MissionRewardTask", "MissionRewardTask"],
        ["src.tasks.MailRewardTask", "MailRewardTask"],
        ["src.tasks.MainStoryFarmTask", "MainStoryFarmTask"],
        ["src.tasks.GlutalkTask", "GlutalkTask"],
        ["src.tasks.LauncherTask", "LauncherTask"],
    ],
    "trigger_tasks": [
        ["src.tasks.trigger.AutoLoginTask", "AutoLoginTask"],
    ],
    "scene": ["src.scene.BD2Scene", "BD2Scene"],
    "update_pyappify": {
        "to_version": "1.2.3",
        "zip_url": (
            "https://github.com/GodRaymond233/ok-bd2/releases/download/"
            "v1.2.0/ok-bd2-win32.zip"
        ),
        "sha256": "98d13a723d28e3c6f41c73869024d6bdbca91239719dad547d994dccf95aa862",
    },
}

config["ocr"]["home_observer"] = config["ocr"]["default"]
