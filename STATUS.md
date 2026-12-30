# Project Status — valorant-visual-localization

> 最后更新：2026-12-30

## Current Stage

**M0：2 分钟管道试水（`DEV-001` 代码已就绪，待实机视频验收）**

- 已完成 GitHub 远端关联（`origin/main`）与本地 `.venv` CPU 环境搭建。
- 已在 `feat/DEV-001-m0-minimap-pipeline` 实现完整 M0 抽帧、小地图时序中值背景差分 + 极坐标视野锥 `(x, y, θ)` 提取、ROI/HUD 黑框校准预览与可视化证伪验收 CLI（`python -m src.minimap.verify`）。
- 已通过合成小地图八方向几何、红点敌方干扰抑制、HUD 掩码全零不变量及端到端视频管道单元测试。

## Next Immediate Steps

1. 录制一段 ~2 分钟 **Split** 单人自定义跑图视频（`16:9`，`Rotate=Fixed` + `Fixed Orientation=Always The Same` + `Keep Player Centered=Off`，关闭开局屏障），放入本地 `data/raw/`。
2. 运行 `.venv\Scripts\python.exe -m src.minimap.verify` 检查生成的 `roi_hud_calibration.png`、`trajectory_overlay.png` 与 `timeseries_diagnostics.png`，确认通过 M0 证伪门禁。
3. 确认验收无误后提交并 `--no-ff` 合并 `DEV-001`，进入 **M1（正式三段录像采集与 `dataset_v1.zip` 流式打包）**。
