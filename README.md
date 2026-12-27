# Valorant Visual Localization

Monocular first-person visual localization (2D map coordinate `(x, y)` + heading angle `θ` regression) for **VALORANT**, built as a focused deep-learning computer vision project.

> **Compliance Notice**: Strictly offline computer vision research on self-recorded custom-room & Deathmatch footage. No real-time match overlay, no memory reading, and no enemy/hitbox detection.

## Core Idea

1. **Zero-Manual-Labeling Ground Truth**: Record single-player custom-room roaming footage on **Split** with a fixed, uncentered minimap. Extract the sole player icon `(x, y)` and view-cone angle `θ` automatically.
2. **Shortcut-Free Visual Input**: Apply black-out masks over the minimap and all HUD elements, preserving a `16:9` aspect ratio (`384×216`) so the model must rely purely on 3D architectural cues.
3. **Domain Shift Benchmark**: Train on clean custom-room footage, validate on an independent roaming video (preventing frame-level data leakage), and test generalization under weapons, agents, and VFX noise in **Deathmatch**.

## Cross-Device Architecture (Local IDE + GitHub + Google Drive + Colab)

- **GitHub (Code & Configs)**: Lightweight source code (`src/`), configs (`configs/`), docs, and a thin Colab runner (`notebooks/colab_runner.ipynb`).
- **Google Drive (Heavy Assets)**: Videos, packaged datasets, and trained checkpoints live outside Git:
  ```text
  MyDrive/valorant-visual-localization/
  ├── raw/           # Self-recorded .mp4 clips
  ├── datasets/      # Packaged dataset.zip + metadata.csv (copied to /content/ before GPU training)
  ├── checkpoints/   # Trained PyTorch weights (.pt)
  └── outputs/       # M0 verification plots & final split-screen demo videos
  ```

## Quick Start

### Local (CPU — Development & Tests)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Google Colab (CPU for M0/M1, GPU for M2/M3)
Open `notebooks/colab_runner.ipynb` in Google Colab:
1. Mount Google Drive (automatically ensures the `valorant-visual-localization/` folders exist).
2. Clone or `git pull` the latest code from this Public repository.
3. Run `src/` scripts directly against Drive inputs; copy `dataset.zip` to `/content/` local SSD before GPU training.

## Roadmap

See [PLAN.md](PLAN.md) for detailed milestones (M0–M3), anti-leakage rules, loss design, and falsification gates, and [STATUS.md](STATUS.md) for current progress.
