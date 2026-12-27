# valorant-visual-localization AGENTS.md

## Scope

- **Project**: Valorant Monocular Visual Localization (`B-Lite`)
- **Goal**: Predict a player's 2D map coordinates `(x, y)` and heading angle `θ` purely from HUD-masked first-person (POV) gameplay frames, using single-player custom-match minimap recordings for zero-manual-labeling ground truth and Deathmatch recordings for Domain Shift evaluation.
- **Cross-device workflow**:
  - Code, configs, docs, and thin Colab notebooks live in this GitHub repository.
  - Heavy assets (raw `.mp4` videos, packaged `dataset.zip`, model `.pt` checkpoints, rendered demo videos) live exclusively in Google Drive (`MyDrive/valorant-visual-localization/`) and are git-ignored.
  - Core logic MUST be written as modular `.py` files under `src/`; `notebooks/colab_runner.ipynb` is strictly a thin execution wrapper.

## Compliance & Privacy Guardrails

- Offline replay / custom-room visual localization research only.
- **No** real-time match assistance, **no** memory reading, **no** enemy/head hitbox detection.
- This is a **Public** repository: never commit secrets, tokens, `.env` files, raw gameplay videos, or unmasked other-player identifiers.

## Key Directories

- `src/capture/`: Video frame extraction (`extract_frames.py`, M0)
- `src/minimap/`: Single-player minimap `(x, y, θ)` ground-truth extraction & verification (M0)
- `src/data/`: HUD blackout masking, dataset packaging (`dataset.zip` + `metadata.csv`), split validation (M1)
- `src/model/`: PyTorch / `timm` visual localization training, evaluation & video demo export (M2-M3)
- `configs/`: Map crop, HUD mask, and Drive layout configs (`split_config.json`)
- `notebooks/`: Thin Colab runner notebook (`colab_runner.ipynb`)
- `tests/`: Unit tests for config, geometry, masking, and data invariants

## Verification Commands

```powershell
python -m unittest discover -s tests -v
```

## Development Workflow

- 本项目代码迭代与故障修复统一遵循全局 `dev-workflow` Skill（`DEV-XXX` / `TS-XXX` 登记 → 独立分支 → 测试验证 → 用户确认后关联提交 → `--no-ff` 合并回主分支）。
- 档案路径：`docs/dev-log.md`、`docs/troubleshooting-log.md`。
- 严禁未经用户明确确认擅自执行 `git commit` 或 `git push`。
