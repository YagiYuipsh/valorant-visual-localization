"""Configuration loader and cross-device path helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "split_config.json"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load map/mask/Drive JSON configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def norm_box_to_pixels(
    box: list[float] | tuple[float, float, float, float],
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    """Convert normalized [x1, y1, x2, y2] box in [0, 1] to clamped pixel coordinates."""
    if len(box) != 4:
        raise ValueError(f"Expected 4-element box, got {len(box)}")
    x1, y1, x2, y2 = box
    px1 = max(0, min(width, int(round(x1 * width))))
    py1 = max(0, min(height, int(round(y1 * height))))
    px2 = max(0, min(width, int(round(x2 * width))))
    py2 = max(0, min(height, int(round(y2 * height))))
    if px2 <= px1 or py2 <= py1:
        raise ValueError(f"Degenerate pixel box after conversion: {(px1, py1, px2, py2)}")
    return px1, py1, px2, py2


def resolve_data_root(config: dict[str, Any] | None = None) -> Path:
    """Resolve heavy-asset root directory across Colab Drive and local machines.

    Priority:
    1. Environment variable ``VAL_LOC_DATA_ROOT``
    2. Google Drive mount path from config when running on Colab
    3. Local ``<repo>/data`` directory (git-ignored)
    """
    env_root = os.environ.get("VAL_LOC_DATA_ROOT")
    if env_root:
        return Path(env_root)

    cfg = config if config is not None else load_config()
    drive_root = Path(cfg["drive_layout"]["root_dir"])
    if Path("/content/drive/MyDrive").exists():
        return drive_root

    return PROJECT_ROOT / "data"
