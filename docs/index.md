# ok-bd2 使用指南

<div style="display:flex;align-items:center;gap:1rem;margin:0.25rem 0 1rem 0;">
  <img src="images/icon.png" alt="" width="64" height="64" style="border-radius:14px;background:#f2eeff;padding:6px;box-shadow:0 2px 10px rgba(96,72,216,0.16);flex-shrink:0;">
  <p style="margin:0;">ok-bd2 是棕色尘埃 2（BrownDust II）的 Windows PC 自动化助手。它通过截图识别游戏画面，用鼠标完成签到、每日结算、跑商、跑图和主线探索。</p>
</div>

[下载最新版](https://github.com/GodRaymond233/ok-bd2/releases/latest){ .md-button .md-button--primary }
[选择安装包](getting-started.md){ .md-button }
[English](https://github.com/GodRaymond233/ok-bd2/blob/main/README_en.md){ .md-button }

## 开始使用

!!! important "先在游戏里改这两项"

    1. **文本语言仅支持简体中文**。繁体中文和其他语言暂不支持。即使 ok-bd2 能显示英文，识别游戏时仍需简体中文。
    2. **移动方式选「点击地面移动」**。虚拟摇杆或 WASD 模式会影响镜中之战、跑商与地图采集。

用 Windows 10 / 11 打开 PC 客户端，设置 **FHD 画质、16:9 窗口**，推荐 1920 × 1080。进入游戏主页，在 ok-bd2 的「日常」页选中「公会与小屋签到」，点右侧「运行任务」试跑。

首次批量运行前，取消不需要的任务。特别留意每日结算消耗的米饭、火把和镜中之战使用的鸡尾酒。跑商还会买卖商品和制作料理。

[从安装到第一次签到](getting-started.md) · [任务怎么选](tasks.md) · [识别失败怎么办](troubleshooting.md)

[![日常页的任务勾选、每日结算和镜中之战设置](images/usage/task-overview-showcase-light.png#only-light)](images/usage/task-overview.png)
[![深色日常页的任务勾选、每日结算和镜中之战设置](images/usage/task-overview-showcase-dark.png#only-dark)](images/usage/task-overview-dark.png)

<p style="text-align:center;font-size:0.85em;opacity:0.78;margin-top:-0.4rem;">在左侧勾选日常任务。单独试跑时，选中一项并点击右侧的「运行任务」。点击截图查看原图。</p>

## 按需要查找

| 我想…… | 先看这里 |
| --- | --- |
| 分配米饭和火把，设置镜中之战倍数 | [每日结算与后台战报](guides/daily-settlement.md) · [模拟刷取方案](guides/quick-hunt.md) |
| 用免费活动 AP，处理装备或领奖 | [每日活动](tasks.md#events) · [装备分解与精炼](guides/equipment-daily.md) · [任务、通行证和邮件](guides/mission-rewards.md) |
| 设置采集路线、技能组、商品和料理 | [每周跑图](guides/collection.md) · [每日跑商](guides/trade.md) |
| 推剧情、刷技能等级、推进对话 | [主线快速探索](guides/main-story.md) · [独立任务](tasks.md#standalone) |
| 升级、恢复配置或排查错误 | [版本记录](changelog.md) · [常见问题](troubleshooting.md) · [生成问题报告](troubleshooting.md#report) |

## 社区与反馈

[提交问题](https://github.com/GodRaymond233/ok-bd2/issues/new/choose) · [加入 QQ 群「玩家集结社｜棕尘2」](https://qm.qq.com/q/VYXd1fHUAM)（群号 `1081236717`）

??? note "查看 QQ 群二维码"

    ![玩家集结社棕尘2 加群二维码](images/qq-group-qr.png){ width="240" }

!!! warning "使用风险"

    本项目免费开源，与游戏开发商和发行商无隶属或授权关系。自动化可能违反游戏或平台条款，使用者需自行承担账号、数据和收益风险。使用前请阅读[免责声明](https://github.com/GodRaymond233/ok-bd2#免责声明)和[隐私说明](troubleshooting.md#privacy)。
