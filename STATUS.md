# Project Status — valorant-visual-localization

> 最后更新：2026-12-31

## Current Stage

**M1 实验分支 C：静止去重 + 三维空间-朝向均衡加权 + 因果时序帧组索引（`feat/DEV-004-m1-balanced-temporal`，基于 M0 `8ad4786`）**

- 已完成 M0 有界内存流式轨迹提取与失效断点重置（`DEV-001`）。
- 已在本分支实现 **M1 方法 C（Balanced Temporal）**：仅作用于 `train` 的面壁/驻留冗余帧去重（保障 `val` / `test_dm` 无偏评测）、三维 `(x, y, θ)` 逆密度重要性权重 `sample_weight` 及不跨越死亡/重生断点的零额外体积因果前驱帧组 `[ctx_prev2_path, ctx_prev1_path, image_path]`。
- 已通过轨迹段零越界、ZIP 前驱帧完整性与加权均匀度提升端到端单测（15/15 通过）。

## Next Immediate Steps

1. 与 `DEV-002`（单帧直出基准）及 `DEV-003`（金标准底图 + 零相位运动学精修）横向对比后，择优或融合定版 M1 主线。
2. 录制实机 **Split** 三段视频生成均衡化 `dataset_v1.zip`。
3. 进入 **M2（支持 `WeightedRandomSampler` 单帧模型与短时序多帧抗遮挡模型训练评测）**。
