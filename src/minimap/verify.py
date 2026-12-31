"""M0 falsification & visual audit CLI for single-player minimap (x, y, theta) extraction."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config, resolve_data_root
from src.data.hud_mask import prepare_pov_input, render_calibration_preview
from src.minimap.extractor import (
    angular_diff_deg,
    crop_minimap,
    extract_video_trajectory,
)


def compute_trajectory_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute M0 falsification statistics over an extracted trajectory DataFrame."""
    total = int(len(df))
    if total == 0:
        return {
            "total_frames": 0,
            "valid_frames": 0,
            "valid_ratio": 0.0,
            "status": "FAIL_EMPTY",
        }

    valid_mask = df["is_valid"].to_numpy(dtype=bool)
    valid_df = df[valid_mask].copy()
    valid_count = int(len(valid_df))
    valid_ratio = valid_count / float(total)
    median_conf = float(df["confidence"].median())

    contig_pairs = (valid_mask[:-1] & valid_mask[1:]) if total >= 2 else np.zeros(0, dtype=bool)
    if int(np.count_nonzero(contig_pairs)) >= 1:
        x_arr = df["x_norm"].to_numpy(dtype=np.float64)
        y_arr = df["y_norm"].to_numpy(dtype=np.float64)
        t_arr = df["timestamp_sec"].to_numpy(dtype=np.float64)
        th_arr = df["theta_deg"].to_numpy(dtype=np.float64)

        dx = np.diff(x_arr)[contig_pairs]
        dy = np.diff(y_arr)[contig_pairs]
        dt = np.maximum(1e-3, np.diff(t_arr)[contig_pairs])
        pos_steps = np.hypot(dx, dy)
        speeds = pos_steps / dt
        ang_steps = np.abs(angular_diff_deg(th_arr[1:][contig_pairs], th_arr[:-1][contig_pairs]))

        med_pos_step = float(np.median(pos_steps))
        p95_pos_step = float(np.percentile(pos_steps, 95))
        p95_speed = float(np.percentile(speeds, 95))
        med_ang_step = float(np.median(ang_steps))
    else:
        med_pos_step = 0.0
        p95_pos_step = 0.0
        p95_speed = 0.0
        med_ang_step = 0.0

    status = "PASS" if (valid_ratio >= 0.90 and p95_speed <= 0.30) else "WARN_CHECK_PLOTS"
    return {
        "total_frames": total,
        "valid_frames": valid_count,
        "valid_ratio": round(valid_ratio, 4),
        "median_confidence": round(median_conf, 4),
        "median_pos_step_norm": round(med_pos_step, 5),
        "p95_pos_step_norm": round(p95_pos_step, 5),
        "p95_speed_norm_per_sec": round(p95_speed, 5),
        "median_angle_step_deg": round(med_ang_step, 2),
        "status": status,
    }


def _plot_trajectory_overlay(
    df: pd.DataFrame,
    background_bgr: np.ndarray,
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot clean minimap background with continuous trajectory and heading arrows."""
    bg_rgb = cv2.cvtColor(background_bgr, cv2.COLOR_BGR2RGB)
    h, w = bg_rgb.shape[:2]
    valid_df = df[df["is_valid"]]

    fig, (ax_map, ax_hist) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax_map.imshow(bg_rgb)
    if len(valid_df) > 0:
        px = valid_df["x_norm"].to_numpy() * w
        py = valid_df["y_norm"].to_numpy() * h
        t = valid_df["timestamp_sec"].to_numpy()

        ax_map.plot(px, py, color="#ffffff", alpha=0.35, linewidth=1.2, zorder=2)
        sc = ax_map.scatter(px, py, c=t, cmap="viridis", s=22, zorder=3, edgecolors="none")
        plt.colorbar(sc, ax=ax_map, fraction=0.046, pad=0.03, label="Timestamp (s)")

        # Subsample arrows so directions remain legible without clutter.
        stride = max(1, len(valid_df) // 45)
        arrow_len = 0.055 * min(w, h)
        sub = valid_df.iloc[::stride]
        for _, row in sub.iterrows():
            ax_x = float(row["x_norm"]) * w
            ax_y = float(row["y_norm"]) * h
            dx = float(row["cos_theta"]) * arrow_len
            dy = float(row["sin_theta"]) * arrow_len
            ax_map.annotate(
                "",
                xy=(ax_x + dx, ax_y + dy),
                xytext=(ax_x, ax_y),
                arrowprops={"arrowstyle": "->", "color": "#00ffcc", "lw": 1.5},
                zorder=4,
            )

    ax_map.set_title(
        f"M0 Trajectory & Heading Audit ({summary['valid_frames']}/{summary['total_frames']} valid, "
        f"{summary['valid_ratio'] * 100:.1f}%)"
    )
    ax_map.set_xlim(0, w)
    ax_map.set_ylim(h, 0)
    ax_map.axis("off")

    if len(valid_df) > 0:
        ax_hist.hist(
            valid_df["theta_deg"].to_numpy(),
            bins=24,
            range=(-180.0, 180.0),
            color="#3b82f6",
            edgecolor="#1e3a8a",
            alpha=0.85,
        )
    ax_hist.set_title("Heading Coverage Histogram (deg, 0=+X Right, +90=+Y Down)")
    ax_hist.set_xlabel("theta_deg")
    ax_hist.set_ylabel("Valid Frame Count")
    ax_hist.set_xlim(-180, 180)
    ax_hist.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_timeseries_diagnostics(
    df: pd.DataFrame,
    min_confidence: float,
    out_path: Path,
) -> None:
    """Plot x(t), y(t), theta(t), frame-to-frame step sizes, and confidence(t)."""
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    if len(df) == 0:
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return

    t = df["timestamp_sec"].to_numpy()
    valid = df["is_valid"].to_numpy(dtype=bool)

    axes[0].plot(t, df["x_norm"], label="x_norm", color="#2563eb", lw=1.3)
    axes[0].plot(t, df["y_norm"], label="y_norm", color="#16a34a", lw=1.3)
    if np.any(~valid):
        axes[0].scatter(t[~valid], df["x_norm"][~valid], color="#dc2626", marker="x", s=30, label="invalid")
    axes[0].set_ylabel("Coord [0, 1]")
    axes[0].legend(loc="upper right", ncol=3)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].scatter(t[valid], df["theta_deg"][valid], s=14, color="#7c3aed", label="theta_deg (valid)")
    if np.any(~valid):
        axes[1].scatter(t[~valid], df["theta_deg"][~valid], s=24, color="#dc2626", marker="x", label="invalid")
    axes[1].set_ylabel("Theta (deg)")
    axes[1].set_ylim(-185, 185)
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    pos_step = np.full(len(df), np.nan, dtype=np.float64)
    ang_step = np.full(len(df), np.nan, dtype=np.float64)
    if len(df) >= 2:
        contig = valid[:-1] & valid[1:]
        raw_pos = np.hypot(np.diff(df["x_norm"]), np.diff(df["y_norm"]))
        raw_ang = np.abs(angular_diff_deg(df["theta_deg"].to_numpy()[1:], df["theta_deg"].to_numpy()[:-1]))
        pos_step[1:] = np.where(contig, raw_pos, np.nan)
        ang_step[1:] = np.where(contig, raw_ang, np.nan)

    ax_step_ang = axes[2].twinx()
    axes[2].plot(t, pos_step, color="#0891b2", lw=1.2, label="||d_xy||")
    ax_step_ang.plot(t, ang_step, color="#ea580c", lw=1.0, alpha=0.75, label="|d_theta| (deg)")
    axes[2].set_ylabel("Pos Step")
    ax_step_ang.set_ylabel("Angle Step (deg)")
    axes[2].grid(True, linestyle="--", alpha=0.35)

    axes[3].plot(t, df["confidence"], color="#0f766e", lw=1.3, label="confidence")
    axes[3].axhline(min_confidence, color="#dc2626", linestyle="--", lw=1.1, label=f"threshold={min_confidence}")
    axes[3].set_ylabel("Confidence")
    axes[3].set_xlabel("Timestamp (sec)")
    axes[3].set_ylim(-0.02, 1.05)
    axes[3].legend(loc="lower right")
    axes[3].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("M0 Temporal Continuity & Confidence Falsification Diagnostics", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sample_frames_audit(
    audit_samples: list[tuple[dict[str, Any], np.ndarray]],
    config: dict[str, Any],
    out_path: Path,
) -> None:
    """Render side-by-side zoomed minimap pose fit vs 384x216 HUD-masked POV input."""
    if not audit_samples:
        return

    n = len(audit_samples)
    fig, axes = plt.subplots(n, 2, figsize=(11, 2.7 * n), squeeze=False)
    crop_box = config["minimap_crop_norm"]["box"]

    for idx, (row, frame_bgr) in enumerate(audit_samples):
        mm_bgr = crop_minimap(frame_bgr, crop_box)
        mm_vis = mm_bgr.copy()
        mh, mw = mm_vis.shape[:2]
        cx = int(round(float(row["x_norm"]) * mw))
        cy = int(round(float(row["y_norm"]) * mh))
        ray_len = int(round(0.11 * min(mw, mh)))
        tip_x = int(round(cx + float(row["cos_theta"]) * ray_len))
        tip_y = int(round(cy + float(row["sin_theta"]) * ray_len))

        color = (0, 255, 180) if row["is_valid"] else (0, 60, 255)
        cv2.circle(mm_vis, (cx, cy), 5, color, thickness=2, lineType=cv2.LINE_AA)
        cv2.arrowedLine(mm_vis, (cx, cy), (tip_x, tip_y), color, thickness=2, tipLength=0.28, line_type=cv2.LINE_AA)

        pov_masked = prepare_pov_input(frame_bgr, config)

        axes[idx, 0].imshow(cv2.cvtColor(mm_vis, cv2.COLOR_BGR2RGB))
        axes[idx, 0].set_title(
            f"t={row['timestamp_sec']:.1f}s | xy=({row['x_norm']:.3f}, {row['y_norm']:.3f}) | "
            f"th={row['theta_deg']:.1f} deg | conf={row['confidence']:.2f}",
            fontsize=9,
        )
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(cv2.cvtColor(pov_masked, cv2.COLOR_BGR2RGB))
        axes[idx, 1].set_title(
            f"HUD-Masked Model Input ({pov_masked.shape[1]}x{pov_masked.shape[0]}) — Verify Zero HUD Leakage",
            fontsize=9,
        )
        axes[idx, 1].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_m0_verification(
    video_path: str | Path,
    out_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    extract_fps: float | None = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Execute full M0 verification pipeline and export diagnostic plots + CSV."""
    cfg = load_config(config_path)
    vpath = Path(video_path)
    target_dir = (
        Path(out_dir)
        if out_dir is not None
        else resolve_data_root(cfg) / "outputs" / "m0_verify" / vpath.stem
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    df, bg_bgr, audit_samples = extract_video_trajectory(
        video_path=vpath,
        config=cfg,
        extract_fps=extract_fps,
        max_frames=max_frames,
        audit_samples=6,
    )

    summary = compute_trajectory_summary(df)
    summary["video_path"] = str(vpath)
    summary["output_dir"] = str(target_dir)

    df.to_csv(target_dir / "trajectory.csv", index=False)
    cv2.imwrite(str(target_dir / "clean_minimap_bg.png"), bg_bgr)

    if audit_samples:
        mid_frame = audit_samples[len(audit_samples) // 2][1]
        calib_bgr = render_calibration_preview(mid_frame, cfg)
        cv2.imwrite(str(target_dir / "roi_hud_calibration.png"), calib_bgr)

    min_conf = float(cfg.get("minimap_extraction", {}).get("min_confidence", 0.30))
    _plot_trajectory_overlay(df, bg_bgr, summary, target_dir / "trajectory_overlay.png")
    _plot_timeseries_diagnostics(df, min_conf, target_dir / "timeseries_diagnostics.png")
    _plot_sample_frames_audit(audit_samples, cfg, target_dir / "sample_frames_audit.png")

    with (target_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def _resolve_default_video(cfg: dict[str, Any]) -> Path:
    raw_dir = resolve_data_root(cfg) / "raw"
    candidates = sorted(raw_dir.glob("*.mp4"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise SystemExit(
            f"No --video specified and no .mp4 files found in {raw_dir}.\n"
            f"Place your 2-minute Split recording in {raw_dir} or pass --video <path.mp4>."
        )
    names = ", ".join(p.name for p in candidates)
    raise SystemExit(
        f"Multiple .mp4 files found in {raw_dir} ({names}). Please specify --video <path.mp4>."
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M0 Falsification Gate: extract single-player minimap (x, y, theta) and render audit plots."
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Path to 2-minute Split .mp4 clip (auto-selects if exactly one .mp4 exists in <data_root>/raw/).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional path to map config JSON.")
    parser.add_argument("--fps", type=float, default=None, help="Override extract_fps from config.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Custom output directory for audit plots.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on sampled frames.")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    cfg = load_config(args.config)
    video_path = args.video if args.video is not None else _resolve_default_video(cfg)

    print(f"[M0 Verify] Processing video: {video_path}")
    summary = run_m0_verification(
        video_path=video_path,
        out_dir=args.out_dir,
        config_path=args.config,
        extract_fps=args.fps,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        "\nInspect the generated audit files:\n"
        f"  1. ROI & HUD Mask Calibration : {Path(summary['output_dir']) / 'roi_hud_calibration.png'}\n"
        f"  2. Top-Down Trajectory & Cone : {Path(summary['output_dir']) / 'trajectory_overlay.png'}\n"
        f"  3. Temporal Jitter Diagnostics: {Path(summary['output_dir']) / 'timeseries_diagnostics.png'}\n"
        f"  4. Frame-by-Frame Pose & Mask : {Path(summary['output_dir']) / 'sample_frames_audit.png'}"
    )


if __name__ == "__main__":
    main()
