"""M1 packaged dataset distribution inspector: 2D spatial heatmap, 360° heading histogram, and HUD audit."""

from __future__ import annotations

import argparse
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config, norm_box_to_pixels, resolve_data_root


def _normalized_entropy(weights_per_bin: np.ndarray) -> float:
    """Compute normalized Shannon entropy H / log(K) in [0, 1] over non-empty support or full grid."""
    arr = np.asarray(weights_per_bin, dtype=np.float64).ravel()
    total = float(np.sum(arr))
    if total <= 0.0 or arr.size <= 1:
        return 0.0
    probs = arr[arr > 0.0] / total
    if probs.size <= 1:
        return 0.0
    h = -float(np.sum(probs * np.log(probs)))
    return float(h / math.log(float(arr.size)))


def _max_circular_gap_deg(angles_deg: np.ndarray) -> float:
    """Return largest uncovered angular arc (in degrees) across [-180, 180)."""
    if angles_deg.size == 0:
        return 360.0
    wrapped = np.sort(((angles_deg + 180.0) % 360.0))
    diffs = np.diff(wrapped)
    wrap_gap = (360.0 - wrapped[-1]) + wrapped[0]
    all_gaps = np.append(diffs, wrap_gap)
    return float(np.max(all_gaps))


def compute_coverage_report(
    df: pd.DataFrame,
    grid_size: int = 10,
    angle_bins: int = 12,
) -> dict[str, Any]:
    """Compute spatial occupancy, entropy uniformity, and 360-degree heading balance per split."""
    if df.empty:
        return {"total_frames": 0, "splits": {}}

    has_weights = "sample_weight" in df.columns
    splits_report: dict[str, Any] = {}

    for split_name, sub in df.groupby("split", sort=False):
        x = np.clip(sub["x_norm"].to_numpy(dtype=np.float64), 0.0, 1.0 - 1e-9)
        y = np.clip(sub["y_norm"].to_numpy(dtype=np.float64), 0.0, 1.0 - 1e-9)
        th_deg = sub["theta_deg"].to_numpy(dtype=np.float64)
        th_rad = np.radians(th_deg)
        w = sub["sample_weight"].to_numpy(dtype=np.float64) if has_weights else np.ones_like(x)

        gx = np.floor(x * grid_size).astype(int)
        gy = np.floor(y * grid_size).astype(int)
        flat_spatial = gy * grid_size + gx
        raw_spatial_hist = np.bincount(flat_spatial, minlength=grid_size * grid_size).astype(np.float64)
        w_spatial_hist = np.bincount(flat_spatial, weights=w, minlength=grid_size * grid_size).astype(np.float64)

        ang_idx = np.floor(((th_deg + 180.0) % 360.0) / (360.0 / angle_bins)).astype(int)
        ang_idx = np.clip(ang_idx, 0, angle_bins - 1)
        raw_ang_hist = np.bincount(ang_idx, minlength=angle_bins).astype(np.float64)
        w_ang_hist = np.bincount(ang_idx, weights=w, minlength=angle_bins).astype(np.float64)

        # Circular resultant vector length R in [0, 1] (closer to 0 => more uniform 360-deg coverage)
        r_raw = float(math.hypot(float(np.mean(np.cos(th_rad))), float(np.mean(np.sin(th_rad)))))
        w_sum = float(np.sum(w))
        r_weighted = (
            float(math.hypot(float(np.sum(w * np.cos(th_rad))) / w_sum, float(np.sum(w * np.sin(th_rad))) / w_sum))
            if w_sum > 0.0
            else r_raw
        )

        occupied_cells = int(np.count_nonzero(raw_spatial_hist > 0))
        occupied_ang_bins = int(np.count_nonzero(raw_ang_hist > 0))

        # Joint 3D uniformity over visited cells (shows within-support balance improvement from weighting)
        joint_idx = flat_spatial * angle_bins + ang_idx
        raw_joint = np.bincount(joint_idx, minlength=grid_size * grid_size * angle_bins).astype(np.float64)
        w_joint = np.bincount(joint_idx, weights=w, minlength=grid_size * grid_size * angle_bins).astype(np.float64)
        visited_joint_mask = raw_joint > 0

        splits_report[str(split_name)] = {
            "num_frames": int(len(sub)),
            "unique_videos": int(sub["source_video"].nunique()),
            "occupied_spatial_cells": occupied_cells,
            "total_spatial_cells": int(grid_size * grid_size),
            "spatial_entropy_raw": round(_normalized_entropy(raw_spatial_hist), 4),
            "spatial_entropy_weighted": round(_normalized_entropy(w_spatial_hist), 4),
            "within_visited_joint_uniformity_raw": round(_normalized_entropy(raw_joint[visited_joint_mask]), 4),
            "within_visited_joint_uniformity_weighted": round(_normalized_entropy(w_joint[visited_joint_mask]), 4),
            "occupied_angle_bins": occupied_ang_bins,
            "total_angle_bins": int(angle_bins),
            "max_angle_gap_deg": round(_max_circular_gap_deg(th_deg), 2),
            "circular_resultant_raw": round(r_raw, 4),
            "circular_resultant_weighted": round(r_weighted, 4),
        }

    return {
        "total_frames": int(len(df)),
        "grid_size": grid_size,
        "angle_bins": angle_bins,
        "has_sample_weights": has_weights,
        "splits": splits_report,
    }


def _decode_image_from_zip(zf: zipfile.ZipFile, member_name: str) -> np.ndarray:
    raw = zf.read(member_name)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode image '{member_name}' from dataset zip")
    return img


def inspect_packaged_dataset(
    zip_path: str | Path,
    out_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    grid_size: int = 10,
    angle_bins: int = 12,
) -> dict[str, Any]:
    """Audit a packaged M1 ``dataset_v1.zip`` and render spatial heatmap, heading histogram, and sample grid."""
    cfg = load_config(config_path)
    zpath = Path(zip_path)
    if not zpath.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {zpath}")

    target_dir = Path(out_dir) if out_dir is not None else zpath.parent / f"{zpath.stem}_inspection"
    target_dir.mkdir(parents=True, exist_ok=True)

    expected_w = int(cfg["model_input"]["width"])
    expected_h = int(cfg["model_input"]["height"])

    with zipfile.ZipFile(zpath, "r") as zf:
        names = set(zf.namelist())
        if "metadata.csv" not in names:
            raise ValueError(f"Archive {zpath} is missing metadata.csv")

        df = pd.read_csv(io.BytesIO(zf.read("metadata.csv")))
        report = compute_coverage_report(df, grid_size=grid_size, angle_bins=angle_bins)

        # Verify every image_path referenced in metadata.csv exists inside zip
        missing_imgs = [p for p in df["image_path"].tolist() if p not in names]
        if missing_imgs:
            raise ValueError(f"{len(missing_imgs)} images referenced in metadata.csv missing from zip")

        bg_members = sorted(n for n in names if n.startswith("backgrounds/") and n.endswith(".png"))
        bg_bgr = _decode_image_from_zip(zf, bg_members[0]) if bg_members else np.full((320, 320, 3), 40, dtype=np.uint8)

        # Sample up to 6 images across splits to verify 384x216 dimensions and zero HUD leakage
        sample_indices = np.linspace(0, len(df) - 1, num=min(6, len(df)), dtype=int).tolist() if len(df) > 0 else []
        sampled_pairs: list[tuple[pd.Series, np.ndarray]] = []
        max_hud_pixel = 0

        for idx in dict.fromkeys(sample_indices):
            row = df.iloc[idx]
            img_bgr = _decode_image_from_zip(zf, str(row["image_path"]))
            h, w = img_bgr.shape[:2]
            if (w, h) != (expected_w, expected_h):
                raise ValueError(f"Unexpected packaged image size {(w, h)} != {(expected_w, expected_h)}")
            for box in cfg["hud_masks_norm"]["boxes"]:
                x1, y1, x2, y2 = norm_box_to_pixels(box, w, h)
                # Inset 8px only on edges adjacent to unmasked gameplay (JPEG 4:2:0 uses 16x16 chroma blocks)
                ix1 = x1 + (8 if x1 > 0 else 0)
                iy1 = y1 + (8 if y1 > 0 else 0)
                ix2 = x2 - (8 if x2 < w else 0)
                iy2 = y2 - (8 if y2 < h else 0)
                if ix2 > ix1 and iy2 > iy1:
                    patch_max = int(np.max(img_bgr[iy1:iy2, ix1:ix2]))
                    max_hud_pixel = max(max_hud_pixel, patch_max)
            sampled_pairs.append((row, img_bgr))

    report["zip_path"] = str(zpath)
    report["max_interior_hud_pixel"] = max_hud_pixel
    report["hud_leakage_free"] = bool(max_hud_pixel <= 6)

    _render_spatial_coverage_plot(df, bg_bgr, grid_size, target_dir / "coverage_heatmap.png")
    _render_heading_histogram_plot(df, angle_bins, target_dir / "heading_distribution.png")
    _render_masked_samples_grid(sampled_pairs, target_dir / "masked_samples_grid.png")

    with (target_dir / "inspection_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def _render_spatial_coverage_plot(
    df: pd.DataFrame,
    bg_bgr: np.ndarray,
    grid_size: int,
    out_path: Path,
) -> None:
    bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
    h, w = bg_rgb.shape[:2]

    fig, (ax_heat, ax_splits) = plt.subplots(1, 2, figsize=(13, 6))
    ax_heat.imshow(bg_rgb)

    train_df = df[df["split"] == "train"] if "train" in set(df["split"]) else df
    if not train_df.empty:
        heat, _, _ = np.histogram2d(
            train_df["y_norm"].to_numpy(),
            train_df["x_norm"].to_numpy(),
            bins=grid_size,
            range=[[0.0, 1.0], [0.0, 1.0]],
        )
        heat_masked = np.ma.masked_where(heat <= 0, heat)
        im = ax_heat.imshow(
            heat_masked,
            extent=[0, w, h, 0],
            cmap="magma",
            alpha=0.62,
            interpolation="nearest",
        )
        plt.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.03, label="Frame Count / Cell")

    ax_heat.set_title(f"Train 2D Occupancy Heatmap ({grid_size}x{grid_size} Grid)")
    ax_heat.axis("off")

    ax_splits.imshow(bg_rgb, alpha=0.75)
    palette = {"train": "#38bdf8", "val": "#4ade80", "test_dm": "#fb7185"}
    for split_name, sub in df.groupby("split", sort=False):
        color = palette.get(str(split_name), "#facc15")
        ax_splits.scatter(
            sub["x_norm"].to_numpy() * w,
            sub["y_norm"].to_numpy() * h,
            s=18,
            alpha=0.80,
            color=color,
            label=f"{split_name} (n={len(sub)})",
        )
    ax_splits.set_xlim(0, w)
    ax_splits.set_ylim(h, 0)
    ax_splits.legend(loc="upper right")
    ax_splits.set_title("Per-Split Spatial Trajectory Distribution")
    ax_splits.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _render_heading_histogram_plot(
    df: pd.DataFrame,
    angle_bins: int,
    out_path: Path,
) -> None:
    splits = list(df["split"].unique())
    n_cols = max(1, len(splits))
    fig, axes = plt.subplots(1, n_cols, figsize=(4.5 * n_cols, 4.2), squeeze=False)
    has_weights = "sample_weight" in df.columns

    for idx, split_name in enumerate(splits):
        ax = axes[0, idx]
        sub = df[df["split"] == split_name]
        angles = sub["theta_deg"].to_numpy(dtype=np.float64)
        ax.hist(
            angles,
            bins=angle_bins,
            range=(-180.0, 180.0),
            color="#3b82f6",
            alpha=0.65,
            edgecolor="#1e3a8a",
            density=True,
            label="Raw",
        )
        if has_weights and split_name == "train":
            ax.hist(
                angles,
                bins=angle_bins,
                range=(-180.0, 180.0),
                weights=sub["sample_weight"].to_numpy(dtype=np.float64),
                histtype="step",
                linewidth=2.0,
                color="#dc2626",
                density=True,
                label="Weighted",
            )
            ax.legend(loc="upper right", fontsize=8)
        ax.set_title(f"{split_name} Heading Density (n={len(sub)})")
        ax.set_xlabel("theta_deg [-180, 180]")
        ax.set_xlim(-180, 180)
        ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _render_masked_samples_grid(
    sampled_pairs: list[tuple[pd.Series, np.ndarray]],
    out_path: Path,
) -> None:
    if not sampled_pairs:
        return
    cols = min(3, len(sampled_pairs))
    rows = int(math.ceil(len(sampled_pairs) / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 2.8 * rows), squeeze=False)

    for i, (row, img_bgr) in enumerate(sampled_pairs):
        r, c = divmod(i, cols)
        axes[r, c].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        axes[r, c].set_title(
            f"[{row['split']}] ({row['x_norm']:.2f}, {row['y_norm']:.2f}) | {row['theta_deg']:.0f}°",
            fontsize=8.5,
        )
        axes[r, c].axis("off")

    for j in range(len(sampled_pairs), rows * cols):
        r, c = divmod(j, cols)
        axes[r, c].axis("off")

    fig.suptitle("Packaged 384x216 HUD-Masked POV Inputs (dataset_v1.zip Audit)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect M1 dataset_v1.zip spatial & angular coverage.")
    parser.add_argument(
        "--zip",
        dest="zip_path",
        type=Path,
        default=None,
        help="Path to dataset_v1.zip (defaults to <data_root>/datasets/dataset_v1.zip).",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output folder for coverage plots.")
    parser.add_argument("--config", type=Path, default=None, help="Optional config JSON path.")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    cfg = load_config(args.config)
    zpath = args.zip_path or (resolve_data_root(cfg) / "datasets" / "dataset_v1.zip")
    report = inspect_packaged_dataset(zpath, out_dir=args.out_dir, config_path=args.config)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
