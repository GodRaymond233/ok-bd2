from time import monotonic

from ok.task.exceptions import FinishedException, TaskDisabledException

from src.icons import TaskIcon as FluentIcon
from src.tasks import run_history
from src.tasks.BaseBD2Task import BaseBD2Task
from src.tasks.map_trade.models import TemplateSpec
from src.tasks.quick_hunt import QuickHuntConfigMixin
from src.tasks.task_vision_mixin import TaskVisionMixin
from src.utils.home_confirmation import HOME_DIMMED_P95_THRESHOLD_DEFAULT
from src.utils.ocr_utils import normalize_ocr_text

GUILD_TEMPLATE = TemplateSpec(
    name="guild",
    file_name="guild.png",
    threshold_key="公会入口阈值",
    default_threshold=0.78,
)

GUILD_MAIN_ACTIVE_TEMPLATE = TemplateSpec(
    name="guild_main_active",
    file_name="image/green/MainBotmUnionAcGE.png",
    threshold_key="公会入口阈值",
    default_threshold=0.78,
    green_mask=True,
)

GUILD_FINISHED_TEMPLATE = TemplateSpec(
    name="guild_finished",
    file_name="guild-finished.png",
    threshold_key="公会入口阈值",
    default_threshold=0.78,
)

GUILD_MAIN_FINISHED_TEMPLATE = TemplateSpec(
    name="guild_main_finished",
    file_name="image/green/MainBotmUnionGE.png",
    threshold_key="公会入口阈值",
    default_threshold=0.78,
    green_mask=True,
)

GUILD_ENTRY_TEMPLATES = (
    GUILD_TEMPLATE,
    GUILD_MAIN_ACTIVE_TEMPLATE,
    GUILD_FINISHED_TEMPLATE,
    GUILD_MAIN_FINISHED_TEMPLATE,
)

GUILD_SIGNUP_SUCCESS_TEMPLATE = TemplateSpec(
    name="guild_signup_success",
    file_name="guild-singup-success.png",
    threshold_key="公会签到成功阈值",
    default_threshold=0.76,
)

MY_HOME_TEMPLATE = TemplateSpec(
    name="my_home",
    file_name="my-home.png",
    threshold_key="小屋页面阈值",
    default_threshold=0.76,
)

# OCR 只识别简体中文（2026-08-29 用户决策，取消繁体识别），关键字按国服
# 简体客户端实际文案书写。公会签到第二词国服实测为「奖励已发放至邮箱」。
GUILD_SUCCESS_KEYWORDS = ["签到成功", "奖励已发放至邮箱"]

# 公会页面固定文案（左侧公告/按钮与右上商店，RPT-20260901-233554 实测整页
# OCR 均可读到），用于返回主页失败时判断是否仍滞留公会页。
GUILD_PAGE_KEYWORDS = ["公告事项", "进入公会联合战", "公会商店"]

# 以下点击点均为 1920×1080 参考（_click_reference 按当前客户区归一）。
GUILD_SIGN_IN_ENTRY_REFERENCE_POINT = (370, 155)
GUILD_SIGN_IN_SUCCESS_ACKNOWLEDGE_REFERENCE_POINT = (450, 650)
BACK_BUTTON_REFERENCE_POINT = (100, 50)
# 「我的小屋」左上角那条返回条比公会页更宽，可点的 ‹ 箭头在参考 (172, 48)；
# 共用 (100, 50) 会点进返回条左侧的空白，2026-11-16 实机表现为「点了没反应、
# 一直停在小屋」，随后整批日常被判失败。实测 (344,97)@4K = (172,48.5)@1080p。
MY_HOME_BACK_REFERENCE_POINT = (172, 48)
MY_HOME_ENTRY_REFERENCE_POINT = (166, 158)
MY_HOME_TITLE_RELATIVE_ROI = (0.11, 0.01, 0.25, 0.10)
MY_HOME_TITLE_OCR_RETRIES = 3
MY_HOME_TITLE_OCR_RETRY_INTERVAL = 0.4


class DailyTask(TaskVisionMixin, QuickHuntConfigMixin, BaseBD2Task):
    waits_for_login = True
    include_quick_hunt_config = False

    vision_threshold_key = "快速狩猎模板阈值"

    ocr_threshold_key = "日常 OCR 阈值"

    status_keys = [
        "启用",
        "状态",
        "当前任务",
        "执行公会签到",
        "公会判断",
        "公会入口",
        "公会入口模板",
        "公会入口阈值",
        "公会入口点击次数",
        "公会签到 loading 状态",
        "公会签到_loading_appear",
        "公会签到_loading_gone",
        "guild_sign_in_early 模板",
        "guild_sign_in 模板",
        "公会签到成功",
        "公会签到成功阈值",
        "公会签到 OCR",
        "公会签到返回主页 小屋按钮",
        "公会签到返回主页 亮度",
        "公会签到返回主页 抽抽乐 OCR",
        "公会签到返回主页结果",
        "执行小屋签到",
        "小屋签到 loading 状态",
        "小屋签到_loading_appear",
        "小屋签到_loading_gone",
        "my_home_early",
        "my_home",
        "小屋页面检测",
        "小屋页面阈值",
        "小屋签到返回主页 小屋按钮",
        "小屋签到返回主页 亮度",
        "小屋签到返回主页 抽抽乐 OCR",
        "小屋签到返回主页结果",
        "加载页面阈值",
        "主页压暗阈值",
        "日常 OCR 阈值",
        "loading 出现等待秒数",
        "loading 消失等待秒数",
        "公会签到成功等待秒数",
        "小屋页面等待秒数",
        "主页确认等待秒数",
        "完成",
        "失败",
        "跳过",
        "匹配错误",
        "Log",
        "Warning",
        "Error",
    ]

    status_key_labels = {
        "公会签到_loading_appear": "公会 loading 出现",
        "公会签到_loading_gone": "公会 loading 消失",
        "guild_sign_in_early 模板": "公会签到成功早期模板",
        "guild_sign_in 模板": "公会签到成功模板",
        "小屋签到_loading_appear": "小屋 loading 出现",
        "小屋签到_loading_gone": "小屋 loading 消失",
        "my_home_early": "小屋页面早期检测",
        "my_home": "小屋页面检测分数",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "公会与小屋签到"
        self.daily_display_name = "公会与小屋签到"
        self.description = "执行公会签到和小屋签到。"
        self.icon = FluentIcon.CAR
        self.group_name = "日常/周常"
        self.group_icon = FluentIcon.CALENDAR
        self.visible = True
        self._init_vision_state()
        self._install_quick_hunt_config()
        self.default_config.update(
            {
                '启用': True,
                '执行公会签到': True,
                '执行小屋签到': True,
                '小屋进入最大点击次数': 3,
                '公会进入最大点击次数': 3,
                '公会入口阈值': 0.78,
                '公会签到成功阈值': 0.76,
                '小屋页面阈值': 0.76,
                '加载页面阈值': 0.72,
                '主页压暗阈值': HOME_DIMMED_P95_THRESHOLD_DEFAULT,
                '日常 OCR 阈值': 0.2,
                'loading 出现等待秒数': 6.0,
                'loading 消失等待秒数': 35.0,
                '公会签到成功等待秒数': 8.0,
                '小屋页面等待秒数': 12.0,
                '主页确认等待秒数': 10.0,
            }
        )
        self.config_description.update(
            {
                '执行公会签到': "从主页进入公会，领取每日签到奖励。",
                '执行小屋签到': "从主页进入小屋，确认到达后返回主页。",
                '小屋进入最大点击次数': "小屋入口点击后未确认到达时的补点上限（转场可能吞点击）。",
                '公会进入最大点击次数': "公会入口点击后仍停在主页时的补点上限（转场可能吞点击）。",
            }
        )

    def run(self):
        self.info_set("日常周期", None)
        if not bool(self.config.get("启用", True)):
            self.info_set("状态", "公会、小屋已禁用。")
            self.log_info("公会、小屋已禁用。")
            return True

        self.info_set("状态", "公会、小屋启动。")
        steps = [
            ("公会签到", "执行公会签到", self.run_guild_sign_in),
            ("小屋签到", "执行小屋签到", self.run_my_home_sign_in),
        ]

        success = []
        failed = []
        skipped = []
        stop_remaining = False
        scope = run_history.stage_scope(self)
        self.info_set("日常周期", float(scope.partition(":")[0]))
        for name, config_key, func in steps:
            if not bool(self.config.get(config_key, True)):
                skipped.append(name)
                continue
            if stop_remaining:
                skipped.append(name)
                continue

            self.info_set("当前任务", name)
            self.log_info(f"开始日常子任务：{name}")
            try:
                record = run_history.read_stage(self, name)
                if (self.config.get("_仅执行未完成步骤", False)
                        and record.get("state") == "done" and record.get("scope") == scope):
                    if self.recover_daily_home():
                        success.append(name)
                        self.log_info(f"{name}：本周期已有完成证据，继续剩余步骤。")
                    else:
                        failed.append(name)
                        stop_remaining = True
                        self.log_info(f"{name}：已完成但未恢复主页，停止剩余步骤。")
                    continue
                if func():
                    success.append(name)
                    run_history.save_stage(self, name, "done", scope=scope)
                else:
                    failed.append(name)
                    self._save_flow_diagnostic("daily_step_failed")
                    stop_remaining = not self.recover_daily_home()
                    self.log_info(f"{name} 失败，" + (
                        "未恢复主页，停止剩余子任务。" if stop_remaining
                        else "已确认主页，继续后续独立子任务。"
                    ))
            except (TaskDisabledException, FinishedException):
                raise
            except Exception as exc:
                if name not in failed:
                    failed.append(name)
                if name in success:
                    success.remove(name)
                self._save_flow_diagnostic("daily_step_error")
                stop_remaining = not self.recover_daily_home()
                self.log_error(f"日常子任务失败：{name}", exc)
            finally:
                # Publish completed steps immediately, including when the user stops later.
                self.info_set("完成", str(success))
                self.info_set("失败", str(failed))
                self.info_set("跳过", str(skipped))

        self.info_set("完成", str(success))
        self.info_set("失败", str(failed))
        self.info_set("跳过", str(skipped))
        self.info_set("状态", "公会、小屋结束。")
        self.log_completion(
            f"公会、小屋结束：完成={success}, 失败={failed}, 跳过={skipped}"
        )
        return not failed

    def run_guild_sign_in(self) -> bool:
        if not self.prepare_home("公会签到入口前主页确认"):
            return False

        frame = self.capture_frame()
        guild, guild_spec = self._match_best(frame, GUILD_ENTRY_TEMPLATES)
        self.info_set("公会入口", f"{guild.score:.3f}")
        self.info_set("公会入口模板", guild_spec.file_name)

        guild_ready = self._passes(guild, guild_spec)
        if not guild_ready:
            self._status_set("公会判断", "未识别到公会入口")
            self._status_set("公会签到成功", "否")
            self.log_info("公会签到：未检测到公会入口模板，不点击公会按钮。")
            return False

        self._status_set("公会判断", "已识别入口，进入公会")
        self._sleep_after_recognition()

        entry_clicks = max(1, int(self.config.get("公会进入最大点击次数", 3)))
        loading_state = "none"
        success_found = False
        text = ""
        for attempt in range(1, entry_clicks + 1):
            if attempt == 1:
                self._click_reference(*GUILD_SIGN_IN_ENTRY_REFERENCE_POINT, after_sleep=0.5)
            else:
                point = self._guild_entry_retry_point(attempt)
                if point is None:
                    break
                self.log_info(
                    f"公会签到：仍在主页，按新识别中心第 {attempt} 次点击公会入口。"
                )
                self.operate_click(*point, after_sleep=0.5)
            self._status_set("公会入口点击次数", attempt)
            loading_state, success_found, text = self._wait_loading_or_template_or_ocr(
                "公会签到",
                GUILD_SIGNUP_SUCCESS_TEMPLATE,
                GUILD_SUCCESS_KEYWORDS,
                name="guild_sign_in_early" if attempt == 1 else f"guild_sign_in_early{attempt}",
                reject_template_on_home=True,
            )
            if success_found or loading_state != "none":
                break
        self._status_set("公会签到 loading 状态", loading_state)
        if loading_state == "stuck":
            self._status_set("公会签到成功", "否")
            return False

        if not success_found:
            if loading_state == "none":
                self.log_info("公会签到：未检测到 UI_loading_black.png，继续检测签到结果。")
            success_found, text = self._wait_for_template_or_ocr(
                GUILD_SIGNUP_SUCCESS_TEMPLATE,
                GUILD_SUCCESS_KEYWORDS,
                timeout=float(self.config.get("公会签到成功等待秒数", 8.0)),
                name="guild_sign_in",
                reject_template_on_home=True,
            )
        self.info_set("公会签到 OCR", text or "-")
        if not success_found:
            success_found = self._wait_for_existing_guild_visit()
            if success_found:
                self.info_set("公会签到结果", "公会访问完成，无新奖励提示")
                home_ok = self._return_home_from_guild()
                return home_ok
        self._status_set("公会签到成功", "是" if success_found else "否")
        if success_found:
            self.log_info("公会签到：检测到签到成功提示。")
            self._sleep_after_recognition()
            self._click_reference(
                *GUILD_SIGN_IN_SUCCESS_ACKNOWLEDGE_REFERENCE_POINT, after_sleep=0.5
            )
        else:
            self.log_info("公会签到：未检测到签到成功提示，按流程返回主页。")
            self._save_flow_diagnostic("guild_sign_in_failed")

        # 返回主页是清理动作，不能掩盖签到提示缺失；否则失败会被批处理
        # 与运行历史误记为成功，并在当日跳过补跑。
        home_ok = self._return_home_from_guild()
        return bool(success_found and home_ok)

    def _guild_entry_retry_point(self, attempt: int) -> tuple[float, float] | None:
        """只在新帧仍确认主页时返回公会入口的识别中心。"""
        try:
            frame = self.capture_frame()
        except (TaskDisabledException, FinishedException):
            raise
        except Exception:
            return None
        if not self._frame_confirms_home(frame, f"公会签到第{attempt}次点击前主页确认"):
            return None
        guild, guild_spec = self._match_best(frame, GUILD_ENTRY_TEMPLATES)
        if not self._passes(guild, guild_spec):
            return None
        height, width = frame.shape[:2]
        return guild.center[0] / width, guild.center[1] / height

    def _wait_for_existing_guild_visit(self) -> bool:
        deadline = monotonic() + 3.0
        hits = 0
        while True:
            frame = self.capture_frame()
            fields = self._ocr_labels(frame, "公会重复访问确认")
            text = " ".join(fields)
            labels = {normalize_ocr_text(label) for label in fields}
            normalized = normalize_ocr_text(text)
            # Membership and persistent page labels distinguish this from the home icon
            # and guild search/join screens. Chat connection text alone is not a blocker.
            member_page = (
                self._keyword_match_count(text, GUILD_PAGE_KEYWORDS) >= 2
                and "公会成员" in normalized
                and len(labels & {"退出", "解散"}) == 1
                and not any(word in normalized for word in (
                    "创建公会", "搜索公会", "申请加入", "重新登录", "服务器维护", "是否解散",
                ))
                and not labels.intersection({"确认", "确定", "取消"})
            )
            hits = hits + 1 if member_page else 0
            if hits >= 2:
                self._status_set("公会签到成功", "已访问")
                return True
            if monotonic() >= deadline:
                return False
            self.sleep(0.4)

    def _return_home_from_guild(self) -> bool:
        """Leave the guild page with bounded back-click retries.

        返回键点击可能被切页动画吞掉（BUG-20260901-02：单击定胜负让游戏
        滞留公会页面，本批与后续批次的公会任务全部失败）；主页确认失败且
        全帧 OCR 仍能读到公会页面关键字时才补点返回键，最多 3 次。
        """
        home_ok = False
        frame = self.capture_frame()
        if self._frame_confirms_home(frame, "公会退出前"):
            self._status_set("公会签到返回主页结果", "通过")
            return True
        text = self._ocr_text(frame, name="公会退出前页面")
        if self._keyword_match_count(text, GUILD_PAGE_KEYWORDS) < 1:
            self.log_info("公会签到：未确认公会页面，不点击返回。")
            return False
        for attempt in range(1, 4):
            self._click_reference(*BACK_BUTTON_REFERENCE_POINT, after_sleep=1.0)
            if self.prepare_home("公会签到返回主页", timeout=4.0):
                home_ok = True
                break
            if attempt >= 3:
                break
            text = self._ocr_text(self.capture_frame(), name="公会签到返回页面")
            if self._keyword_match_count(text, GUILD_PAGE_KEYWORDS) < 1:
                self.log_info("公会签到：返回后未见公会页面关键字，不再补点返回键。")
                break
            self.log_info(
                f"公会签到：第{attempt}次返回未生效（仍在公会页面），补点返回键。"
            )
        self._status_set("公会签到返回主页结果", "通过" if home_ok else "失败")
        return home_ok

    def run_my_home_sign_in(self) -> bool:
        if not self.prepare_home("小屋签到入口前主页确认"):
            return False

        entry_clicks = int(self.config.get("小屋进入最大点击次数", 3))
        found = False
        loading_state = "none"
        for attempt in range(1, entry_clicks + 1):
            if attempt > 1:
                self.log_info(
                    f"小屋签到：第 {attempt} 次点击小屋入口（转场可能吞掉点击）。"
                )
            self._click_reference(*MY_HOME_ENTRY_REFERENCE_POINT, after_sleep=0.5)
            loading_state, found = self._wait_loading_or_template(
                "小屋签到",
                MY_HOME_TEMPLATE,
                name=f"my_home_early{attempt}",
            )
            if found:
                break
            if loading_state == "stuck":
                break
            if attempt < entry_clicks:
                # 补点前重新确认仍在主页；已开始转场/加载则停止补点，交给后续模板等待。
                try:
                    retry_frame = self.capture_frame()
                except (TaskDisabledException, FinishedException):
                    raise
                except Exception:
                    retry_frame = None
                if retry_frame is None or not self._frame_confirms_home(
                    retry_frame, "小屋签到重试前主页"
                ):
                    self.log_info(
                        "小屋签到：无法确认仍位于主页（截图失败或已离开主页），"
                        "停止补点，等待小屋模板。"
                    )
                    break
        self._status_set("小屋签到 loading 状态", loading_state)
        if loading_state == "stuck":
            self._status_set("小屋页面检测", "否")
            return False
        if loading_state == "loading":
            self.sleep(1.0)
        elif loading_state == "none":
            self.log_info("小屋签到：未检测到 UI_loading_black.png，继续检测 my-home.png。")

        if not found:
            found = self._wait_for_my_home_arrival(
                timeout=float(self.config.get("小屋页面等待秒数", 12.0)),
            )
        self._status_set("小屋页面检测", "是" if found else "否")
        if found:
            self.log_info("小屋签到：已进入小屋页面，返回主页。")
            self._sleep_after_recognition()
            self._click_reference(*MY_HOME_BACK_REFERENCE_POINT, after_sleep=1.0)
        else:
            self.log_info("小屋签到：未确认小屋页面标题，不执行返回点击。")
            self._status_set("小屋签到返回主页结果", "未执行")
            return False

        home_ok = self.prepare_home("小屋签到返回主页")
        self._status_set("小屋签到返回主页结果", "通过" if home_ok else "失败")
        return home_ok

    def _wait_for_my_home_arrival(self, timeout: float) -> bool:
        vision = self._quick_vision()
        if "_wait_for_template" in self.__dict__:
            if self._wait_for_template(MY_HOME_TEMPLATE, timeout=timeout, name="my_home"):
                return True
            for attempt in range(MY_HOME_TITLE_OCR_RETRIES):
                try:
                    frame = self.capture_frame()
                except (TaskDisabledException, FinishedException):
                    raise
                except Exception:
                    frame = None
                if frame is None:
                    continue
                title = vision.ocr_text(
                    frame,
                    "小屋页面标题",
                    relative_roi=MY_HOME_TITLE_RELATIVE_ROI,
                    target_height=0,
                    ocr_scale=2.0,
                )
                if self._keyword_match_count(title, ["我的小屋"]) >= 1:
                    return True
                if attempt + 1 < MY_HOME_TITLE_OCR_RETRIES:
                    self.sleep(MY_HOME_TITLE_OCR_RETRY_INTERVAL)
            return False

        end_at = monotonic() + max(0.0, timeout)
        while monotonic() <= end_at:
            try:
                frame = self.capture_frame()
            except (TaskDisabledException, FinishedException):
                raise
            except Exception:
                frame = None
            if frame is None:
                self.sleep(0.35)
                continue
            if self._frame_confirms_home(frame, "小屋页面到达误检"):
                self.sleep(0.35)
                continue
            result = self._match(frame, MY_HOME_TEMPLATE)
            self._status_set("my_home", f"{result.score:.3f}")
            if self._passes(result, MY_HOME_TEMPLATE):
                return True
            title = vision.ocr_text(
                frame,
                "小屋页面标题",
                relative_roi=MY_HOME_TITLE_RELATIVE_ROI,
                target_height=0,
                ocr_scale=2.0,
            )
            if self._keyword_match_count(title, ["我的小屋"]) >= 1:
                return True
            self.sleep(0.35)
        return False
