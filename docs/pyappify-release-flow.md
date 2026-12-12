# PyAppify 发布流程

## 从安装器到主界面

用户下载 [China、Global 或 online 安装包](getting-started.md#download)。安装后运行 `ok-bd2.exe`，PyAppify 根据所选更新源同步程序，按需安装依赖，再启动 Qt 客户端。

```text
ok-bd2.exe → PyAppify → main.py → start_application → ok.OK → Qt 主窗口
```

## 源码与更新仓库

主仓库保存源码、测试与文档。[Build 工作流](https://github.com/GodRaymond233/ok-bd2/blob/main/.github/workflows/build.yml) 按 [deploy.txt](https://github.com/GodRaymond233/ok-bd2/blob/main/deploy.txt) 生成更新内容，分别同步到 GitHub 和 CNB 的 `ok-bd2-update` 仓库。首次配置仓库和写入权限见[发布配置指南](release-setup-guide.zh-CN.md)。

- 源码运行时，`src.config.runtime_version()` 从 `pyproject.toml` 读取包版本。更新仓库不含这个文件，构建时将 `src/config.py` 中的 `release-tag-unset` 替换成发布标签。无需为每个交付标签改动源码包版本。
- 构建会将 ok-script、PyAppify 和 PP-OCRv6 放入更新内容，移除对应的重复依赖项。安装版从 `ocr_bundle/onnxocr` 加载 PP-OCRv6。验证会检查模型、字典、许可证以及需要排除的示例和字体。
- Qt 阅读器使用 `docs/guides/` 和清单中的图片。完整文档站由独立的 Documentation 工作流发布到 GitHub Pages。

## 打包模式

在 GitHub 仓库的 **Settings → Secrets and variables → Actions → Variables** 设置 `PACKAGE_BUILD_MODE`，未设置或为空时使用 `fast`。两种模式都按 China 和 Global 两个任务分别打包。

| 模式 | NSIS 压缩 | 取舍 |
| --- | --- | --- |
| `fast` | ZLIB | 缩短构建时间 |
| `compact` | LZMA | 减小安装包体积 |

China 任务生成国内完整包、在线包、启动器 ZIP 和校验文件。Global 任务生成国际完整包。缺少任意一项都会阻止发布。

## 启动器复用

构建会检查上一标签的 `ok-bd2-win32.zip`。没有可复用的附件，或以下输入发生变化时，工作流将重新编译启动器。

- `pyappify.yml` 与 `icons/`
- `.github/workflows/build.yml`
- `scripts/select_pyappify_profile.ps1` 与 `scripts/prepare_pyappify_launcher.ps1`

准备脚本默认使用 PyAppify 1.2.4。安装器包含目标应用版本，启动器 ZIP 沿用固定文件名。正式发布前按[发布检查清单](release-checklist.md)核对提交、标签和附件。

## 只验证安装包

手动运行 [Check installer](https://github.com/GodRaymond233/ok-bd2/actions/workflows/package-check.yml) 时，选择两个更新仓库都已存在的标签。工作流检查所选分支的代码和打包内容，安装器使用指定标签的更新内容。它只上传测试产物，不同步更新仓库，也不发布 GitHub Release。
