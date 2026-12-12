# ok-bd2 发布配置指南

以下是首次配置更新仓库和构建权限的步骤。日常发版请从[发布检查清单](release-checklist.md)开始。

## 1. 创建 GitHub 更新仓库

在 GitHub 创建一个新仓库：

```text
GodRaymond233/ok-bd2-update
```

建议保持空仓库，不要勾选初始化 README、`.gitignore` 或 License。发布流程会
自动把 `deploy.txt` 中列出的文件同步进去。

## 2. 创建 CNB 更新仓库

在 CNB 创建一个新仓库：

```text
GodRaymond233/ok-bd2-update
```

`pyappify.yml` 里的 China 配置使用这个地址：

```text
https://cnb.cool/GodRaymond233/ok-bd2-update.git
```

CNB 支持直接使用浏览器仓库地址作为 Git 地址，也支持 `.git` 后缀格式。

## 3. 创建 GitHub token

在 GitHub 创建一个 Fine-grained personal access token，给它访问
`GodRaymond233/ok-bd2-update` 的权限。

推荐权限：

```text
Repository access: Only selected repositories -> GodRaymond233/ok-bd2-update
Contents: Read and write
Metadata: Read-only
```

生成后复制 token。这个 token 只会作为 GitHub Actions Secret 保存，不要提交到
仓库文件里。

## 4. 创建 CNB token

在 CNB 创建一个可以推送 `GodRaymond233/ok-bd2-update` 的访问令牌。它要能通过
HTTPS Git 写入仓库。

## 5. 添加 GitHub Actions Secrets

打开主仓库：

```text
https://github.com/GodRaymond233/ok-bd2
```

进入：

```text
Settings -> Secrets and variables -> Actions -> New repository secret
```

添加两个 Secret：

```text
OK_GH   = 第 3 步创建的 GitHub token
CNB_GH  = 第 4 步创建的 CNB token
```

不用添加 `GITHUB_TOKEN`，GitHub Actions 会自动提供。

## 6. 确认仓库配置

当前项目已经配置好这些文件：

```text
pyappify.yml
deploy.txt
.update_repo_gitignore
.github/workflows/build.yml
```

如果你以后改 GitHub 用户名或仓库名，需要同步修改：

```text
pyappify.yml
.github/workflows/build.yml
src/config.py
README.md
```

## 7. 验证发布结果

按[发布检查清单](release-checklist.md)核对两个更新仓库的标签、构建结果和五个附件。安装后启动 `ok-bd2.exe`，确认 PyAppify 能完成更新并打开 Qt 主界面。打包模式和同步范围见 [PyAppify 发布流程](pyappify-release-flow.md)。
