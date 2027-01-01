# valorant-visual-localization 功能开发记录（Dev Log）

> **作用**：为每次功能迭代/架构优化分配递增代号 `DEV-XXX`，与特性分支 `feat/DEV-XXX-<slug>` 及 Git Commit `[DEV-XXX]` 一一关联，配合 `--no-ff` 合并保留清晰的功能演进拓扑。
>
> *(注：故障排查与 Bug 修复使用 `TS-XXX` 代号，记录于 `docs/troubleshooting-log.md`。)*

---

## DEV-004 · 2026-12-31 · M1 方法 C（Balanced Temporal）：静止去重、三维空间-朝向均衡加权与因果时序帧组管线

- **开发代号**：`DEV-004`
- **关联分支**：`feat/DEV-004-m1-balanced-temporal`
- **需求背景**：针对固定帧率抽样造成的主干道/驻留点位严重过采样偏置，以及单帧画面在走廊相似墙角或死斗武器遮挡下的视觉歧义（Perceptual Aliasing），从 M0 分叉实现空间-朝向均衡与短时序上下文兼容版 M1 管线（方法 C）。
- **核心改动**：
  1. `src/data/balancing.py`：实现仅作用于 `train` 的面壁/驻留冗余帧去重（`val` 与 `test_dm` 保持原分布不删帧以保障评测无偏）、按死亡/重生断点隔离的连续 `tracklet_id` 因果前驱窗口索引（`[ctx_prev2_path, ctx_prev1_path, image_path]`，零重复图片体积开销）及三维 `(grid_x, grid_y, angle_bin)` 逆密度重要性权重 `sample_weight`。
  2. `src/data/build_dataset.py`：双遍 $O(1)$ 图像内存打包 `dataset_v1.zip`，在 `metadata.csv` 与 `dataset_summary.json` 中同时导出因果帧组指针、采样权重及加权前后归一化香农熵均衡度对比。
  3. `src/data/split_guard.py`、`src/data/inspect_dataset.py`、`src/capture/synth_benchmark.py` & `tests/test_m1_dataset.py`：验证跨轨迹段零越界不变量、ZIP 内前驱帧 100% 存在性不变量及加权分布均匀度提升单测。

## DEV-001 · 2026-12-30 · M0 视频抽帧、小地图时序背景差分真值提取与 ROI/HUD 验收管线

- **开发代号**：`DEV-001`
- **关联分支**：`feat/DEV-001-m0-minimap-pipeline`
- **需求背景**：达成里程碑 M0（2 分钟管道试水），在无需人工标注的前提下，从固定朝向（`Rotate=Fixed` + `Always The Same`）且关闭居中跟随的 16:9 跑图视频中稳定提取玩家归一化俯视坐标 `(x, y)` 与朝向角 `θ`，并同时校验小地图裁剪框与防作弊 HUD 黑框掩码。
- **核心改动**：
  1. `configs/split_config.json`：补充固定方向约定、分辨率无关的小地图时序背景差分与极坐标视野锥求角参数（`minimap_extraction`），并将左上角掩码下沿扩展至 `0.42` 以覆盖小地图下方区域名称白字。
  2. `src/capture/extract_frames.py`：实现基于真实时间戳（`CAP_PROP_POS_MSEC`）的流式/落盘视频抽帧器、16:9 比例校验与均匀采样接口。
  3. `src/data/hud_mask.py`：实现防 Shortcut Learning 的多矩形 HUD 黑框遮挡与 `384×216`（`INTER_AREA`）模型输入预处理，以及首帧 ROI/HUD 校准可视化叠加。
  4. `src/minimap/extractor.py`：实现时序中值纯净底图重建（`estimate_video_background`）、红色敌方标记抑制（兼容死斗模式）、亚像素圆心定位及 1D 环形匹配滤波求视野锥朝向角 `θ` 与置信度评分；提供 $O(1)$ 内存流式生成器 `iter_video_trajectory`（失效帧/超时自动重置位置先验）与在线步长稀疏缓冲 `_BoundedAuditSampler`，消除长视频全帧缓存的 OOM 隐患。
  5. `src/minimap/verify.py`：提供一键式 M0 验收 CLI（输出轨迹+箭头俯视叠加图、剔除失效断点的连续帧 `x/y/θ/conf` 时序平滑诊断图、ROI/HUD 校准图、抽样帧对比图与 `trajectory.csv`），并在 `notebooks/colab_runner.ipynb` 支持按 `BRANCH` 切换特性分支验收。
  6. `tests/test_minimap_and_mask.py`：新增合成小地图纹理/玩家图标/半透明视野锥/红点干扰几何还原单测、HUD 掩码全零不变量单测、2000 帧有界内存抽样不变量单测、死亡/黑屏跨图重生恢复单测及端到端视频管道单测。
  7. `.gitignore`：将 `data/` 修正为根目录锚定 `/data/`（及 `/outputs/`、`/checkpoints/`、`/runs/`），避免误忽略 `src/data/` 源码目录。

<!-- 新记录请置顶，参考格式：
## DEV-001 · YYYY-MM-DD · 简明标题

- **开发代号**：`DEV-001`
- **关联分支**：`feat/DEV-001-short-slug`
- **需求背景**：简述要解决的问题或目标。
- **核心改动**：
  1. `path/to/file`：说明关键改动。
-->
