<p align="center">
  <img src="icons/icon.png" width="94" alt="ok-bd2">
</p>
<h1 align="center">ok-bd2</h1>
<p align="center">A Windows companion for BrownDust II that automates daily tasks with screen recognition and mouse input.</p>

<p align="center">
  <a href="https://github.com/GodRaymond233/ok-bd2/releases/latest"><img src="https://img.shields.io/github/v/release/GodRaymond233/ok-bd2" alt="Latest release"></a>
  <a href="https://github.com/GodRaymond233/ok-bd2/actions/workflows/test.yml"><img src="https://github.com/GodRaymond233/ok-bd2/actions/workflows/test.yml/badge.svg?branch=main" alt="Windows CI"></a>
  <a href="https://godraymond233.github.io/ok-bd2/"><img src="https://github.com/GodRaymond233/ok-bd2/actions/workflows/docs.yml/badge.svg?branch=main" alt="Documentation"></a>
  <a href="https://github.com/GodRaymond233/ok-bd2/releases"><img src="https://img.shields.io/github/downloads/GodRaymond233/ok-bd2/total" alt="Downloads"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/GodRaymond233/ok-bd2" alt="License"></a>
</p>

<p align="center">
  <strong><a href="https://github.com/GodRaymond233/ok-bd2/releases/latest">Download</a></strong> ·
  <a href="https://godraymond233.github.io/ok-bd2/">Guides in Chinese</a> ·
  <a href="https://github.com/GodRaymond233/ok-bd2/issues/new/choose">Report a problem</a> ·
  <a href="README.md">简体中文</a>
</p>

> [!IMPORTANT]
> Set the **game text to Simplified Chinese (简体中文)** and select **click-to-move (点击地面移动)**. Recognition relies on Chinese text and image templates. Traditional Chinese and other game languages are unsupported. The Global installer changes the update source only.

## First run

1. On Windows 10 or 11, install the PC game. From [Releases](https://github.com/GodRaymond233/ok-bd2/releases/latest), download a **setup .exe**. Choose **Global** for GitHub and PyPI or **China** for CNB. Both include dependencies. The **online** setup downloads them during installation. Skip the launcher ZIP and source archives.
2. Set FHD graphics and a 16:9 game window, preferably 1920 × 1080. Turn off overlays and filters. Keep the window on screen and the desktop unlocked. Avoid moving the mouse while a task runs.
3. Open the game home screen. In ok-bd2, check the client under **Settings → Game**. On the **Daily (日常)** page select **公会与小屋签到** (guild and home check-in) and click **运行任务** to try just that task.
4. Review the checkboxes before starting a batch. **仅运行未完成** skips completed items. **运行全部** reruns the selected tasks. Check resource use and disable any routes you have not prepared.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/usage/task-overview-showcase-dark.png">
  <img src="docs/images/usage/task-overview-showcase-light.png" alt="Daily tasks on the left and settings for Mirror Wars and daily settlement on the right" width="100%">
</picture>
<p align="center"><sub>Check tasks on the left for a batch run. To try one task, select it and click Run Task (运行任务) on the right.</sub></p>

## What you can run

- [Daily settlement and Mirror Wars](https://godraymond233.github.io/ok-bd2/guides/daily-settlement/) use rice, torches and cocktails. [Preview the rice plan](https://godraymond233.github.io/ok-bd2/guides/quick-hunt/) before committing resources.
- [Weekly collection](https://godraymond233.github.io/ok-bd2/guides/collection/) and [trading](https://godraymond233.github.io/ok-bd2/guides/trade/) require specific field skills and starting positions.
- [Other tasks](https://godraymond233.github.io/ok-bd2/tasks/) include events, equipment dismantling and refinement, rewards, mail, story exploration and GLU TALK.

## Troubleshooting and privacy

If a task stalls, open **问题报告 → 记录现场** to capture the current state and pause. Describe the issue and select **生成诊断 ZIP**. Inspect all screenshots for account details and chat before sharing. Include the report ID, version and resolution in a [bug report](https://github.com/GodRaymond233/ok-bd2/issues/new?template=bug_report.yml). Use the [security policy](SECURITY.md) for private reports.

Installed builds enable version and activity statistics by default. You can turn them off under **Settings → Application → 匿名版本与活跃统计**. The payload contains a random identifier, version and update details, event type, channel and Windows version. It excludes game accounts and screenshots. Source checkouts default to no reporting.

## Disclaimer and license

This free, open-source project is for personal study of Python, computer vision and UI automation. It is independent of the game developers, publishers and platforms. Automation may violate their terms and result in account restrictions or lost rewards. Use it at your own risk.

Core automation uses screenshots and mouse input and does not read or modify game memory. The optional **002 voice patch** requires separate confirmation. It installs third-party BepInEx files in the game directory and changes voice selection inside the game process.

Built with [ok-script](https://github.com/ok-oldking/ok-script), Python 3.12 and Qt. See [Contributing](CONTRIBUTING.md), [GPL-3.0](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Game names, screenshots and artwork belong to their respective owners.
