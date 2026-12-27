# Project Status — valorant-visual-localization

> 最后更新：2026-12-27

## Current Stage

**仓库初始化阶段（Repo Setup & Cross-Device Workflow）**

- 已建立独立本地 Git 仓库（`projects/active/valorant-visual-localization`，默认分支 `main`）
- 已接入全局 `dev-workflow` 档案（`docs/dev-log.md`、`docs/troubleshooting-log.md`）
- 已完成跨设备架构配置：GitHub 轻代码仓 + Google Drive 重资产目录规范 + Colab 薄运行壳 Notebook

## Next Immediate Steps

1. 在 GitHub 网页端创建 Public 空仓库 `valorant-visual-localization` 并关联远端 `origin` 完成首次推送。
2. 进入 **M0**：录一段 2 分钟 Split 自定义跑图（固定小地图设置）上传 Google Drive `raw/`。
3. 通过 `DEV-001` 实现 M0 视频抽帧与单人小地图 `(x, y, θ)` 真值提取及可视化验收脚本。
