# 发布检查清单

首次配置请先看[发布配置指南](release-setup-guide.zh-CN.md)。此页供维护者发布正式版使用。仅更新文档时，推送到主分支后由 [Documentation 工作流](https://github.com/GodRaymond233/ok-bd2/actions/workflows/docs.yml) 部署站点，无需打标签。

## 发布前

1. 核对本地 `main`、`origin/main`、本次提交范围和拟用的 `vX.Y.Z`。确认本地和远端均无同名标签，工作区没有待提交的改动。
2. 检查模板和截图是否包含个人信息。确认配置、日志、本地样本、虚拟环境和密钥均未进入发布内容。
3. 在 Windows 下运行下列命令，检查依赖锁、导出文件和完整测试结果。

```powershell
.\scripts\run_checks.ps1 -Mode Release
```

## 发布提交和标签

1. 创建标题为 `release: vX.Y.Z` 的发布提交，正文写明面向用户的版本变化。沿用每行一项的 Conventional Commits 格式，保留贡献者署名。若代码已在主线，可使用空提交。
2. 用实际版本替换下方占位符，检查标题和正文。确认目标是当前发布提交后，先推送 `main`，等待该提交的 [test 工作流](https://github.com/GodRaymond233/ok-bd2/actions/workflows/test.yml) 通过。

```powershell
.\scripts\prepare_release_notes.ps1 -ReleaseTag vX.Y.Z -Commit HEAD -ValidateOnly
```

3. 核对远端主线仍指向已验证的提交。在该提交上创建附注标签（`git tag -a`），仅推送本次标签。保留已有标签的指向。
4. 检查标签触发的 test 和 [Build](https://github.com/GodRaymond233/ok-bd2/actions/workflows/build.yml)。源码包版本与交付标签各有用途，详见 [PyAppify 发布流程](pyappify-release-flow.md)。

## 核对交付

- 确认 GitHub 与 CNB 更新仓库都有目标标签，包含对应版本的程序、依赖和资源。
- 在 [Releases](https://github.com/GodRaymond233/ok-bd2/releases) 核对标签、正文、最新版标记和下列五个附件，另行生成的源码归档不计入附件数。
- 分别检查安装与升级能否打开 Qt 主窗口，验证版本显示、旧配置和备份恢复。记录实测的安装包和起始版本。

```text
ok-bd2-win32-China-setup-<版本>.exe
ok-bd2-win32-Global-setup-<版本>.exe
ok-bd2-win32-online-setup-<版本>.exe
ok-bd2-win32.zip
win32_sha256.txt
```

校验安装包时使用对应文件的 [SHA-256](getting-started.md#download)。
