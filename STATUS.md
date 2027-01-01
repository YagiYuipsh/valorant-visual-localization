# Project Status — valorant-visual-localization

> 最后更新：2026-12-31

## Current Stage

**M1 实验分支 B：金标准底图共享 + 分段零相位 $SE(2)$ 运动学真值精修（`feat/DEV-003-m1-kinematic-refined`，基于 M0 `8ad4786`）**

- 已完成 M0 有界内存流式轨迹提取与失效断点重置（`DEV-001`）。
- 已在本分支实现 **M1 方法 B（Kinematic Refined）**：跨视频共享 `train` 金标准静态底图（消除死斗红点/刷新热点底图鬼影）、短暂视野锥衰减丢帧恢复、单步跳变尖峰剔除、按死亡/重生切分连续 `tracklet_id` 及对称邻域置信度自适应 $\mathbb{R}^2 \times S^1$ 双向零相位平滑。
- 已通过 $\pm 180^\circ$ 分支切口平滑与合成基准端到端验收单测（16/16 通过）。

## Next Immediate Steps

1. 与 `DEV-002`（单帧直出基准）及 `DEV-004`（静止去重 + 空间朝向均衡 + 因果时序索引）横向对比后，择优或融合定版 M1 主线。
2. 录制实机 **Split** 三段视频生成高精度真值 `dataset_v1.zip`。
3. 进入 **M2（Colab GPU 视觉定位训练与同域/死斗跨域评测）**。
