<p align="center">
  <img src="icons/icon.png" width="94" alt="ok-bd2">
</p>
<h1 align="center">ok-bd2</h1>
<p align="center">棕色尘埃 2（BrownDust II）Windows 自动化助手，用截图识别和鼠标操作完成日常。</p>

<p align="center">
  <a href="https://github.com/GodRaymond233/ok-bd2/releases/latest"><img src="https://img.shields.io/github/v/release/GodRaymond233/ok-bd2" alt="Latest release"></a>
  <a href="https://github.com/GodRaymond233/ok-bd2/actions/workflows/test.yml"><img src="https://github.com/GodRaymond233/ok-bd2/actions/workflows/test.yml/badge.svg?branch=main" alt="Windows CI"></a>
  <a href="https://godraymond233.github.io/ok-bd2/"><img src="https://github.com/GodRaymond233/ok-bd2/actions/workflows/docs.yml/badge.svg?branch=main" alt="Documentation"></a>
  <a href="https://github.com/GodRaymond233/ok-bd2/releases"><img src="https://img.shields.io/github/downloads/GodRaymond233/ok-bd2/total" alt="Downloads"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/GodRaymond233/ok-bd2" alt="License"></a>
</p>

<p align="center">
  <strong><a href="https://github.com/GodRaymond233/ok-bd2/releases/latest">下载最新版</a></strong> ·
  <a href="https://godraymond233.github.io/ok-bd2/">使用文档</a> ·
  <a href="https://godraymond233.github.io/ok-bd2/troubleshooting/">常见问题</a> ·
  <a href="#问题反馈">反馈与交流群</a> ·
  <a href="README_en.md">English</a>
</p>

> [!IMPORTANT]
> **游戏内文本语言仅支持简体中文**，繁体中文和其他语言暂不支持。请把游戏内移动方式设为 **点击地面移动**。虚拟摇杆或 WASD 模式会影响镜中之战、跑商等场景。切换工具的界面语言不会改变游戏识别语言。

## 安装与第一次运行

1. 在 [最新版 Assets](https://github.com/GodRaymond233/ok-bd2/releases/latest) 中下载文件名含 `setup` 的 **.exe**。国内更新源选 **China**，GitHub 更新源选 **Global**。两者都是完整包，**online** 需要联网下载依赖。[安装包对照、网盘与校验](https://godraymond233.github.io/ok-bd2/getting-started/)
2. 使用 **Windows 10 / 11** 和 PC 客户端。在游戏中选 **FHD 画质、16:9 窗口**，推荐 1920 × 1080。关闭滤镜和悬浮窗，保持窗口在屏幕内，勿最小化、锁屏或休眠。
3. 先手动进入游戏主页。在 ok-bd2 的 **设置 → 游戏** 核对启动方式和客户端。打开 **日常**，选中 **公会与小屋签到**，点击右侧 **运行任务** 试跑单项。
4. 核对左侧勾选项。**仅运行未完成** 会跳过已完成的项目，**运行全部** 会重新执行已勾选的任务。首次运行前请确认米饭、火把和鸡尾酒用量，取消暂未准备好的跑图、跑商等项目。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/usage/task-overview-showcase-dark.png">
  <img src="docs/images/usage/task-overview-showcase-light.png" alt="日常页，左侧勾选任务，右侧配置每日结算与镜中之战，右上角可仅运行未完成的项目" width="100%">
</picture>
<p align="center"><sub>在左侧勾选日常任务。单独试跑时，选中一项并点击右侧的「运行任务」。</sub></p>

## 任务指南

| 想做什么 | 在哪里设置 |
| --- | --- |
| 签到、刷米饭、补圣石、镜中之战 | [每日结算与后台 PVP](https://godraymond233.github.io/ok-bd2/guides/daily-settlement/) · [刷取方案与模拟预览](https://godraymond233.github.io/ok-bd2/guides/quick-hunt/) |
| 花免费活动 AP、分解或精炼装备、领任务奖励和邮件 | [每日活动](https://godraymond233.github.io/ok-bd2/tasks/#events) · [装备日常](https://godraymond233.github.io/ok-bd2/guides/equipment-daily/) · [奖励与邮件](https://godraymond233.github.io/ok-bd2/guides/mission-rewards/) |
| 采集卡带、制作料理、按价表买卖 | [每周跑图](https://godraymond233.github.io/ok-bd2/guides/collection/) · [每日跑商](https://godraymond233.github.io/ok-bd2/guides/trade/) |
| 推剧情、快速探索、练技能、格鲁 TALK | [主线快速探索](https://godraymond233.github.io/ok-bd2/guides/main-story/) · [单独运行的任务](https://godraymond233.github.io/ok-bd2/tasks/#standalone) |

## 问题反馈

选择 **问题报告 → 记录现场**，填写现象，点击 **生成诊断 ZIP**。发送前检查压缩包中的截图，故障画面可能含有账号或聊天信息。详见 [故障排查与报告说明](https://godraymond233.github.io/ok-bd2/troubleshooting/#report)。

- [提交 Bug](https://github.com/GodRaymond233/ok-bd2/issues/new?template=bug_report.yml) · [功能建议](https://github.com/GodRaymond233/ok-bd2/issues/new?template=feature_request.yml) · [私下报告安全问题](SECURITY.md)
- QQ 群 **玩家集结社｜棕尘2**（`1081236717`） · [点击加群](https://qm.qq.com/q/VYXd1fHUAM) · [群二维码](docs/images/qq-group-qr.png)

## 免责声明

本项目免费开源，供个人学习 Python、计算机视觉和界面自动化使用。项目与游戏开发商、发行商及平台无隶属或授权关系，不提供也不认可代练、脚本售卖或商业托管。自动化可能违反游戏或平台条款，使用者需自行承担账号受限、封禁、数据或收益损失等风险。

- 核心任务通过截图识别与鼠标操作运行，不读写游戏内存。可选的 [002 语音补丁](https://godraymond233.github.io/ok-bd2/getting-started/#voice) 需单独确认安装，会写入游戏目录，第三方 BepInEx 插件会在游戏进程内改变语音选择逻辑。
- 安装版默认开启[匿名版本与活跃统计](https://godraymond233.github.io/ok-bd2/troubleshooting/#privacy)，可在 **设置 → 应用** 中关闭。统计内容不含游戏账号、截图或聊天记录。源码运行默认不上报。

## 开发与致谢

基于 [ok-script](https://github.com/ok-oldking/ok-script)、Python 3.12 和 Qt（PySide6）开发。[源码运行与贡献指南](CONTRIBUTING.md) · [项目架构](docs/architecture.md) · [更新记录](https://github.com/GodRaymond233/ok-bd2/releases)

感谢 [ok-script-app](https://github.com/ok-oldking/ok-script-app)、[ok-wuthering-waves](https://github.com/ok-oldking/ok-wuthering-waves)、[ok-nte](https://github.com/BnanZ0/ok-nte) 和 [MaaBD2](https://github.com/JZPPP/MaaBD2) 提供的应用模板、任务设计、打包与地图采集参考。也欢迎了解同框架的 [ok-duet-night-abyss](https://github.com/BnanZ0/ok-duet-night-abyss) 和 [ok-starrailassistant](https://github.com/Shasnow/ok-starrailassistant)。

代码按 [GPL-3.0](LICENSE) 发布。游戏名称、截图、图标和界面素材归各自权利方所有。详见 [第三方声明](THIRD_PARTY_NOTICES.md)。
