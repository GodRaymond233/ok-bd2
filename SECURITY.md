# 安全政策 / Security Policy

## 支持的版本 / Supported Versions

`ok-bd2` 仅对**最新发布的稳定版本**提供安全修复与更新支持。请在反馈前确认你已更新至 [Releases](https://github.com/GodRaymond233/ok-bd2/releases) 中的最新版本。

## 报告安全漏洞 / Reporting a Vulnerability

如果你发现可能影响用户安全的问题（例如安装包供应链风险、任意命令执行、敏感信息未脱敏泄露等），**请勿在公开 Issue 或群聊中直接披露细节**。

请优先通过 GitHub 的私密漏洞上报通道提交：

- [Report a vulnerability](https://github.com/GodRaymond233/ok-bd2/security/advisories/new)

请在报告中尽量提供：

1. 受影响的 `ok-bd2` 版本与安装方式；
2. 问题的复现步骤、触发条件或概念验证（PoC）；
3. 潜在影响范围及（如有）修复建议。

维护者收到后会尽快评估并在确认后优先发布修复版本。

## 安装包验证与杀毒软件误报说明

### 1. 官方下载渠道

请仅从以下官方渠道获取安装包：

- [GitHub Releases](https://github.com/GodRaymond233/ok-bd2/releases)
- [安装指南](https://godraymond233.github.io/ok-bd2/getting-started/#download) 中列出的备用网盘，下载后请与同版本 Release 核对

请勿运行来源不明的二次打包版本。

### 2. 核对文件

使用 PowerShell 的 `Get-FileHash -Algorithm SHA256` 计算安装包摘要，与 GitHub 同版本、同名附件的 SHA-256 比较。三个安装包各有自己的摘要。摘要不符或来源不明时请停止安装。

PyAppify / NSIS 安装包和运行时的窗口截图、鼠标操作可能触发安全软件提示。请保留告警内容并核对来源，不要直接关闭防护。可查阅[构建流程](.github/workflows/build.yml)或按[贡献指南](CONTRIBUTING.md)从源码运行。

## 隐私与数据边界

- 核心任务使用截图识别和鼠标操作，不读写游戏内存。可选的 [002 语音补丁](https://godraymond233.github.io/ok-bd2/getting-started/#voice) 需单独确认，会写入游戏目录并通过第三方插件在游戏进程内改变语音选择逻辑。
- 安装版默认开启[匿名版本与活跃统计](https://godraymond233.github.io/ok-bd2/troubleshooting/#privacy)，包含随机标识符。可在「设置 → 应用」中关闭。源码运行默认不上报。
- 在「问题报告 → 记录现场」中生成的诊断 ZIP 保存在本机，由你决定是否发送。程序会对日志中的路径、邮箱和常见凭据做脱敏。请自行检查描述和每张截图中的昵称、UID、聊天记录及其他隐私。关闭「附带此刻画面」后，包内仍可能保留故障截图。
