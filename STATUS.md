# Project Status — valorant-visual-localization

> 最后更新：2026-12-31

## Current Stage

**M1 实验分支 A：单帧独立流式直出管线（`feat/DEV-002-m1-direct-stream`，基于 M0 `8ad4786`）**

- 已完成 M0 有界内存流式轨迹提取与失效断点重置（`DEV-001`）。
- 已在本分支实现 **M1 方法 A（Direct Stream）**：跨视频规范路径 + SHA-256 内容指纹双重防泄漏门禁、逐视频独立时序中值底图、$O(1)$ 内存流式 `dataset_v1.zip` + `metadata.csv` 打包器与 2D 空间覆盖热力图 / 360° 朝向分布审计 CLI。
- 已通过合成三段跑图/死斗基准视频集端到端验收单测（17/17 通过）。

## Next Immediate Steps

1. 与 `DEV-003`（金标准底图 + 零相位运动学精修）及 `DEV-004`（静止去重 + 空间朝向均衡 + 因果时序索引）横向对比后，择优或融合定版 M1 主线。
2. 录制实机 **Split** `train_roam.mp4`、`val_roam.mp4`、`test_deathmatch.mp4` 跑通 `python -m src.data.build_dataset` 生成正式 `dataset_v1.zip`。
3. 进入 **M2（Colab GPU `ConvNeXt-Tiny` / `DINOv2` 视觉定位训练与跨域评测）**。
