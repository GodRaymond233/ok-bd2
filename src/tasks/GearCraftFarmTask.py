"""Debug-only N sword crafting through the game's fixed-price auto-dismantle dialog."""

from dataclasses import asdict
from time import monotonic
from uuid import uuid4

from src.tasks import run_history
from src.tasks.equipment_daily import (
    ENHANCE_BUDGET,
    EQUIPMENT_DAILY_OWNER,
    EQUIPMENT_MODE_KEY,
    REFINE_MODE_KEY,
)
from src.tasks.EquipmentDailyTask import EquipmentDailyTask
from src.tasks.gear_craft_vision import COUNT, GOLD_BY_LEVEL, LEVEL, SWORD, CraftScreen, Settings

OWNER = "GearCraftFarmTask"
STEP = "佣兵剑制作并自动分解"
PREVIEW = "仅核对报价"
CLEAR = "人工核对码"


class GearCraftFarmTask(EquipmentDailyTask):
    return_home_after_run = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "制作N装刷精炼粉末"
        self.description = "每次制作一批 N 佣兵剑，按目标等级强化并自动分解本批。默认核价后取消。"
        self.group_name = "上游扩展"
        for key in (EQUIPMENT_MODE_KEY, REFINE_MODE_KEY, ENHANCE_BUDGET):
            self.default_config.pop(key, None)
            self.config_type.pop(key, None)
            self.config_description.pop(key, None)
        self.default_config.update({
            PREVIEW: True, "制作件数": 1, "目标强化等级": 5, ENHANCE_BUDGET: 135,
            "金币保留量": 5000000, CLEAR: "",
        })
        self.config_type.update({
            "制作件数": {"min": 1, "max": 2000, "step": 1},
            "目标强化等级": {"min": 1, "max": 9, "step": 1},
            ENHANCE_BUDGET: {"min": 0, "max": 1216000}, "金币保留量": {"min": 0},
        })
        self.config_description.update({
            PREVIEW: "开启时调整强化设置，核对本批费用后取消。关闭后会消耗金币、神药与材料。",
            ENHANCE_BUDGET: "单批总预算。+5 每件 135 金币，2000 件需 270000 金币。",
            CLEAR: "仅在人工核对过未决批次后填入状态中的核对码并运行一次。归档后清空此项。",
        })

    def _read_craft(self):
        frame = self.capture_frame()
        boxes = list(self.ocr(frame=frame, threshold=.55, target_height=1080, log=False))
        screen = CraftScreen(frame, boxes)
        self.info_set("制作页识别", screen.text)
        if screen.sword and not screen.materials and (screen.dialog or screen.detail):
            # 全屏 OCR 可能把相邻的两份材料合成一个框，分别按原图复读。
            for left, right in ((.116, .17), (.172, .226)):
                bounds = (left, .714, right, .757)
                if not screen.matches(r"[0-9,，]+/3", bounds):
                    boxes.extend(self._shared_vision().ocr_boxes(
                        frame, "佣兵剑材料", relative_roi=bounds, target_height=0, ocr_scale=3,
                        minimum_threshold=.55, raise_on_error=True,
                    ))
            screen = CraftScreen(frame, boxes)
        if not screen.dialog:
            return screen
        for label, bounds in (("目标等级", LEVEL), ("制作件数", COUNT)):
            if not screen.labels_in(bounds):
                boxes.extend(self._shared_vision().ocr_boxes(
                    frame, label, relative_roi=bounds, target_height=0, ocr_scale=4,
                    minimum_threshold=.55, raise_on_error=True,
                ))
        return CraftScreen(frame, boxes)

    def _stable(self, read, timeout=6):
        deadline = monotonic() + timeout
        previous = None
        while monotonic() < deadline:
            view = self._read_craft()
            value = read(view)
            if value is not None and value == previous:
                return view
            previous = value
            self.sleep(.25)
        return None

    def _click_control(self, point, name):
        sent = self.operate_click(*point, name=name, after_sleep=.45, require_fresh_target=True)
        return sent is not False

    def _find_sword(self, view):
        if not view.recipe_list:
            return None
        match = self._match_central_template(view.frame, SWORD)
        if match.score >= SWORD.default_threshold:
            return match.center[0] / view.width, match.center[1] / view.height
        return None

    def _open_recipe(self):
        view = self._read_craft()
        if view.detail:
            if not view.open_settings:
                return None
            return view
        if view.dialog or view.contains("强化结果"):
            return None
        if not view.recipe_list:
            bag = self._open_inventory()
            if bag is None:
                return None
            entry = CraftScreen(bag.frame, bag.boxes).entry
            if not entry or not self._click_control(entry, "进入装备制作"):
                return None
            view = self._stable(lambda page: True if page.recipe_list else None)
        if view is None:
            return None
        # 武器页签再次点击会回到全部，两个列表均按图标定位。
        if not self._find_sword(view):
            if not self._click_control((.662, .046), "切换武器页签"):
                return None
            view = self._stable(lambda page: True if page.recipe_list else None)
        for attempt in range(7):
            if view is None:
                return None
            if self._find_sword(view):
                settled = self._stable(self._find_sword)
                if settled is None:
                    return None
                if not self._click_control(self._find_sword(settled), "选择N佣兵剑"):
                    return None
                return self._stable(lambda page: page.materials if page.open_settings else None)
            if attempt == 6:
                return None
            self.scroll_client((.63, .62), -4, count=3, after_sleep=.65)
            view = self._stable(lambda page: True if page.recipe_list else None)
        return None

    def _adjust(self, level, count):
        deadline = monotonic() + 90
        view = self._stable(CraftScreen.controls)
        maximum = None
        seen = set()
        for _ in range(60):
            if view is None or monotonic() >= deadline:
                return False
            enabled, current_level, current_count = view.controls()
            if enabled and (current_level, current_count) == (level, count):
                return True
            state = (enabled, current_level, current_count, maximum)
            if state in seen:
                return False
            seen.add(state)
            if not enabled:
                point = view.enhance_switch()[1]
            elif current_level != level:
                presets = {1: .450, 3: .518, 6: .585, 9: .653}
                nearest = min(presets, key=lambda n: abs(n - level))
                if abs(nearest - level) < abs(current_level - level):
                    point = presets[nearest], .361
                else:
                    point = (.678 if current_level < level else .426), .318
            elif count == 1:
                point = view.find("min", (.415, .56, .48, .61))[1] or (.45, .586)
            elif maximum is None:
                point = view.find("max", (.625, .56, .685, .61))[1] or (.653, .586)
                if not self._click_control(point, "读取弹窗可制作上限"):
                    return False
                view = self._stable(CraftScreen.controls)
                if view is None or not view.controls()[0]:
                    return False
                maximum = view.controls()[2]
                if maximum < count:
                    return False
                continue
            else:
                delta = count - current_count
                if abs(delta) > 100:
                    point = .4484 + .2086 * (count - 1) / (maximum - 1), .543
                elif abs(delta) > 50:
                    point = (.585 if delta > 0 else .518), .586
                else:
                    point = (.678 if delta > 0 else .426), .543
            if not self._click_control(point, "调整自动分解、强化等级与件数"):
                return False
            view = self._stable(CraftScreen.controls)
        return False

    def _leave_craft(self):
        view = self._read_craft()
        if view.detail:
            if not self._click_control((.09, .046), "退出佣兵剑制作"):
                return False
            view = self._stable(lambda page: True if page.recipe_list else None)
        if view is None:
            return False
        if view.recipe_list:
            if not self._click_control((.09, .046), "退出制作列表"):
                return False
            if self._wait_equipment(lambda bag: bag.bag_open) is None:
                return False
        return self._leave_equipment()

    def _submit(self, store, view, settings):
        code = uuid4().hex[:10]
        evidence = asdict(settings)
        evidence["materials"] = list(settings.materials)
        store.save_stage(OWNER, STEP, "pending", code, evidence)
        record = store.stage(OWNER, STEP)
        self.info_set("待核对批次", code)
        try:
            sent = self.operate_click(
                *view.submit, name=STEP, after_sleep=0, require_fresh_target=True,
            )
        except Exception as error:
            if getattr(error, "input_not_dispatched", False):
                store.retire_stages(OWNER, {STEP: record}, "强化点击明确未发出")
            raise
        if sent is False:
            return self._fail(f"未确认强化投递，待核对批次 {code}")
        return self._reconcile(store, record, timeout=180)

    def _reconcile(self, store, record, timeout=10):
        data = record["evidence"]
        code = record["scope"]
        self.info_set("待核对批次", code)
        try:
            batch = Settings(data["level"], data["count"], data["total"], data["quote"],
                             data["gold"], data["tonic"], tuple(data["materials"]))
            numbers = (batch.level, batch.count, batch.total, batch.gold, batch.tonic,
                       batch.quote, *batch.materials)
            if (not all(type(value) is int for value in numbers) or len(batch.materials) != 2
                    or not 1 <= batch.level <= 9 or not 1 <= batch.count <= 2000
                    or not batch.affordable(batch.level, batch.count, batch.quote, 0)):
                return self._fail("上次制作记录数值异常，请人工核对")
        except (KeyError, TypeError):
            return self._fail("上次制作记录不完整，请人工核对")
        cost = 3 * batch.count
        after = (batch.gold - batch.quote, batch.tonic - cost)

        def result(page):
            if page.sword and page.balances == after and page.enhance_result(batch.count):
                return after
            return None

        if (data.get("gold_after"), data.get("tonic_after")) != after:
            page = self._stable(result, timeout)
            if page is None:
                return self._fail(f"本批件数、金币或神药尚未核实，人工核对码 {code}")
            data.update(gold_after=after[0], tonic_after=after[1])
            store.save_stage(OWNER, STEP, "pending", code, data)
        else:
            page = self._read_craft()
        if result(page):
            if not self._click_control(page.enhance_result(batch.count), "关闭已核对的强化结果"):
                return self._fail("强化结果未关闭")
        remaining = tuple(value - cost for value in batch.materials)
        detail = self._stable(
            lambda page: remaining if page.detail and page.materials == remaining else None
        )
        if detail is None:
            return self._fail(f"佣兵剑配方或材料扣数待核对，人工核对码 {code}")
        data["materials_after"] = list(remaining)
        store.save_stage(OWNER, STEP, "done", code, data)
        return self._finish_batch(store, code, data)

    def _finish_batch(self, store, code, data):
        self.info_set("本批已核对", f"{data['count']} 件，消耗 {data['quote']} 金币，"
                      f"神药与两种材料各 {3 * data['count']}")
        self.info_set("预计精炼粉末", data["count"] * (3 + data["level"]))
        self.info_set("待核对批次", "无")
        if not self._leave_craft():
            return self._fail("制作已核对，返回主页待确认")
        store.save_stage(OWNER, STEP, "done", code, {**data, "returned": True})
        self.info_set("状态", "本批制作、强化与自动分解已核对，已返回主页。")
        return True

    def run(self):
        if not self.config.get("启用", True):
            return self._fail("任务未启用")
        store = run_history.default_store()
        pending = store.pending_stages(OWNER, "")
        clear = str(self.config.get(CLEAR, "")).strip()
        if clear:
            if len(pending) == 1 and next(iter(pending.values()))["scope"] == clear:
                store.retire_stages(OWNER, pending, "用户已人工核对本批，保留原始证据")
                self.info_set("状态", "已归档本批，请清空人工核对码后再开始新批次。")
                return False
            return self._fail("人工核对码与待核对批次不匹配，请检查或清空")
        if store.pending_stages(EQUIPMENT_DAILY_OWNER, ""):
            return self._fail("请先核对装备日常的待确认操作")
        if pending:
            if set(pending) != {STEP}:
                self.info_set("待核对批次", [record["scope"] for record in pending.values()])
                return self._fail("存在其他未核对的装备制作或分解记录，请人工核对")
            return self._reconcile(store, pending[STEP])
        last = store.stage(OWNER, STEP)
        if last.get("state") == "done" and not last["evidence"].get("returned"):
            return self._finish_batch(store, last["scope"], last["evidence"])
        keys = ("目标强化等级", "制作件数", ENHANCE_BUDGET, "金币保留量")
        plan = tuple(self.config.get(key) for key in keys)
        level, count, budget, reserve = plan
        preview = self.config.get(PREVIEW, True)
        if (type(preview) is not bool
                or not all(type(n) is int for n in plan)
                or not 1 <= level <= 9 or not 1 <= count <= 2000 or min(budget, reserve) < 0):
            return self._fail("请检查制作件数、强化等级、预算与保留量")
        estimate = GOLD_BY_LEVEL[level] * count
        self.info_set("本批计划", f"N 佣兵剑 +{level} × {count}，预计 {estimate} 金币")
        detail = self._open_recipe()
        if not detail or not detail.materials or min(detail.materials) < count * 3:
            return self._fail("未确认 N 佣兵剑配方或材料不足")
        if (not self._click_control(detail.open_settings, "打开强化设置")
                or not self._adjust(level, count)):
            return self._fail("未能稳定设置自动分解、强化等级或件数")
        view = self._stable(CraftScreen.settings, timeout=15)
        if view is None:
            return self._fail("未连续确认强化设置、材料、余额及报价")
        settings = view.settings()
        self.info_set("游戏报价", f"{settings.quote} 金币，余额 {settings.gold}，"
                      f"神药 {settings.tonic}")
        allowed = (self.config.get(PREVIEW, True) is preview and not self.config.get(CLEAR)
                   and self.config.get("启用", True) is True
                   and tuple(self.config.get(key) for key in keys) == plan
                   and settings.materials == detail.materials
                   and settings.affordable(level, count, budget, reserve))
        if preview or not allowed:
            if (not self._click_control(view.cancel, "取消强化设置")
                    or not self._stable(lambda page: page.open_settings)):
                return self._fail("核价后未确认退出强化设置")
            if not allowed:
                return self._fail("设置、材料、神药、金币预算或保留量未通过复核")
            if not self._leave_craft():
                return self._fail("核价已完成，返回主页待确认")
            self.info_set("状态", "报价核对通过，已取消强化设置并返回主页。")
            return True
        return self._submit(store, view, settings)
