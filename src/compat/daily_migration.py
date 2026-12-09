"""Migrate the old batch before ok-script fills defaults and drops retired keys."""

import json
import logging
from pathlib import Path

from src.tasks.quick_hunt_plan import LEGACY_KEYS, PLAN_KEY, load_book
from src.ui.config_store import write_config

VERSION_KEY = "_日常编排版本"
CURRENT_VERSION = 3


def _read(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"任务配置格式无效：{path.name}")
    return data


LEGACY_SIGN_IN_KEY = "公会、小屋、酒馆"
SIGN_IN_KEY = "公会与小屋签到"


def _migrate_pvp_defaults(folder: Path) -> None:
    pvp_file = folder / "PVPTask.json"
    pvp = _read(pvp_file)
    if not pvp:
        return
    if pvp.get("竞技场战斗倍数", 40) == 40 and pvp.get("PVP 后台模式", False) is False:
        pvp["竞技场战斗倍数"] = 1
        pvp["PVP 后台模式"] = True
        write_config(pvp_file, pvp)


def migrate_daily_config(folder):
    folder = Path(folder)
    batch_file = folder / "DailyBatchTask.json"
    batch = _read(batch_file)
    if not batch:
        if _read(folder / "PVPTask.json"):
            _migrate_pvp_defaults(folder)
            write_config(batch_file, {VERSION_KEY: CURRENT_VERSION})
        return
    renamed = LEGACY_SIGN_IN_KEY in batch
    if renamed:
        previous = batch.pop(LEGACY_SIGN_IN_KEY)
        batch.setdefault(SIGN_IN_KEY, previous)
    version = batch.get(VERSION_KEY, 1)
    if version >= CURRENT_VERSION:
        if renamed:
            write_config(batch_file, batch)
        return
    if version < 2:
        hunt = batch.pop("快速狩猎", False) is True
        gacha = batch.pop("免费抽抽乐", False) is True
        settlement_file = folder / "DailySettlementTask.json"
        if hunt or gacha:
            settings = _read(settlement_file)
            if hunt:
                old = _read(folder / "QuickHuntTask.json")
                try:
                    book = load_book(old, settlement=not any(key in old for key in LEGACY_KEYS))
                except ValueError:
                    settings["每日结算米饭策略"] = "不动米饭"
                    logging.warning("旧快速狩猎方案无法读取，已保留米饭，请检查每日结算设置。")
                else:
                    settings[PLAN_KEY] = json.dumps(book, ensure_ascii=False)
                    settings["每日结算米饭策略"] = "自定义刷取方案"
                settings["每日结算圣石目标"] = (
                    old.get("快速狩猎圣石目标", "数量最少的属性")
                    if old.get("快速狩猎圣石洞穴", True) else "不打圣石洞穴"
                )
                settings["每日结算火把分配"] = old.get("快速狩猎火把分配", "用完可用火把")
            else:
                settings.update({
                    "每日结算米饭策略": "不动米饭",
                    "每日结算圣石目标": "不打圣石洞穴",
                })
            write_config(settlement_file, settings)
        batch.pop("广场女神像", None)
        batch.pop("自动PVP", None)
        batch["每日结算"] = hunt or gacha or batch.get("每日结算", False)
    if version < 3:
        _migrate_pvp_defaults(folder)
    batch[VERSION_KEY] = CURRENT_VERSION
    # Mark the batch last so an interrupted multi-file migration can be repeated.
    write_config(batch_file, batch)
