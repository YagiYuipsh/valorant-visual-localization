"""Stationary pose deduplication, 3D spatial-angular inverse-density balancing, and causal temporal indexing."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.minimap.extractor import angular_diff_deg


def segment_and_deduplicate_poses(
    raw_rows: Sequence[dict[str, Any]],
    split_name: str,
    extract_fps: float = 2.0,
    max_speed_norm_per_sec: float = 0.55,
    teleport_step_norm: float = 0.20,
    dedup_train: bool = True,
    stationary_pos_eps: float = 0.008,
    stationary_ang_eps_deg: float = 4.0,
    max_stationary_streak: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter invalid/glitch frames, segment continuous tracklets, and deduplicate stationary train pauses."""
    n = len(raw_rows)
    if n == 0:
        return [], {
            "sampled_frames": 0,
            "kept_frames": 0,
            "dropped_low_confidence": 0,
            "dropped_speed_spike": 0,
            "dropped_stationary": 0,
            "num_tracklets": 0,
        }

    dt_nominal = 1.0 / max(extract_fps, 1e-3)
    contiguous_dt_cap = 1.6 * dt_nominal

    valid_rows: list[dict[str, Any]] = []
    dropped_low_conf = 0
    dropped_speed_spike = 0

    prev_raw_xy: tuple[float, float] | None = None
    prev_raw_ts: float | None = None

    for row in raw_rows:
        if not bool(row["is_valid"]):
            dropped_low_conf += 1
            prev_raw_xy = None
            prev_raw_ts = None
            continue

        curr_xy = (float(row["x_norm"]), float(row["y_norm"]))
        curr_ts = float(row["timestamp_sec"])
        is_spike = False

        if prev_raw_xy is not None and prev_raw_ts is not None:
            dt = curr_ts - prev_raw_ts
            if 0.0 < dt <= contiguous_dt_cap:
                speed = math.hypot(curr_xy[0] - prev_raw_xy[0], curr_xy[1] - prev_raw_xy[1]) / dt
                if speed > max_speed_norm_per_sec:
                    is_spike = True

        prev_raw_xy = curr_xy
        prev_raw_ts = curr_ts

        if is_spike:
            dropped_speed_spike += 1
            continue

        valid_rows.append(dict(row))

    # Segment into continuous tracklets (breaking across invalid gaps or cross-map respawns)
    tracklets: list[list[dict[str, Any]]] = []
    for row in valid_rows:
        if not tracklets:
            tracklets.append([row])
            continue
        prev_r = tracklets[-1][-1]
        idx_gap = int(row["sample_idx"]) - int(prev_r["sample_idx"])
        t_gap = float(row["timestamp_sec"]) - float(prev_r["timestamp_sec"])
        step_dist = math.hypot(
            float(row["x_norm"]) - float(prev_r["x_norm"]),
            float(row["y_norm"]) - float(prev_r["y_norm"]),
        )
        if idx_gap > 2 or t_gap > (2.2 * dt_nominal) or step_dist > teleport_step_norm:
            tracklets.append([row])
        else:
            tracklets[-1].append(row)

    apply_dedup = bool(dedup_train and split_name == "train")
    kept_out: list[dict[str, Any]] = []
    dropped_stationary = 0

    for trk_id, trk in enumerate(tracklets):
        anchor_xy: tuple[float, float] | None = None
        anchor_deg: float | None = None
        streak = 0

        for row in trk:
            rx = float(row["x_norm"])
            ry = float(row["y_norm"])
            rdeg = float(row["theta_deg"])

            if apply_dedup and anchor_xy is not None and anchor_deg is not None:
                d_pos = math.hypot(rx - anchor_xy[0], ry - anchor_xy[1])
                d_ang = abs(float(angular_diff_deg(rdeg, anchor_deg)))
                if d_pos <= stationary_pos_eps and d_ang <= stationary_ang_eps_deg:
                    streak += 1
                    if streak > max_stationary_streak:
                        dropped_stationary += 1
                        continue
                else:
                    anchor_xy = (rx, ry)
                    anchor_deg = rdeg
                    streak = 1
            else:
                anchor_xy = (rx, ry)
                anchor_deg = rdeg
                streak = 1

            out_r = dict(row)
            out_r["tracklet_id"] = trk_id
            kept_out.append(out_r)

    stats = {
        "sampled_frames": n,
        "kept_frames": len(kept_out),
        "dropped_low_confidence": dropped_low_conf,
        "dropped_speed_spike": dropped_speed_spike,
        "dropped_stationary": dropped_stationary,
        "num_tracklets": len(tracklets),
    }
    return kept_out, stats


def attach_causal_temporal_context(
    kept_rows: Sequence[dict[str, Any]],
    video_stem: str,
    split_name: str,
    tracklet_offset: int = 0,
) -> list[dict[str, Any]]:
    """Attach causal [t-2, t-1, t] image pointers strictly within each continuous tracklet."""
    by_tracklet: dict[int, list[dict[str, Any]]] = {}
    for row in kept_rows:
        tid = int(row["tracklet_id"])
        by_tracklet.setdefault(tid, []).append(dict(row))

    enriched: list[dict[str, Any]] = []
    for local_tid in sorted(by_tracklet.keys()):
        seq = by_tracklet[local_tid]
        for r in seq:
            s_idx = int(r["sample_idx"])
            r["frame_id"] = f"{split_name}_{video_stem}_{s_idx:06d}"
            r["image_path"] = f"images/{split_name}/{video_stem}_{s_idx:06d}.jpg"
            r["global_tracklet_id"] = tracklet_offset + local_tid

        for k, r in enumerate(seq):
            p1 = seq[max(0, k - 1)]
            p2 = seq[max(0, k - 2)]
            t_curr = float(r["timestamp_sec"])
            r["tracklet_step"] = k
            r["ctx_prev1_path"] = p1["image_path"]
            r["ctx_prev2_path"] = p2["image_path"]
            r["ctx_dt1_sec"] = round(t_curr - float(p1["timestamp_sec"]), 4)
            r["ctx_dt2_sec"] = round(t_curr - float(p2["timestamp_sec"]), 4)
            enriched.append(r)

    return enriched


def compute_spatial_angular_weights(
    df: pd.DataFrame,
    grid_size: int = 10,
    angle_bins: int = 8,
    smoothing_alpha: float = 0.5,
    power: float = 0.65,
    min_weight: float = 0.25,
    max_weight: float = 4.0,
) -> pd.DataFrame:
    """Assign inverse-density joint (x, y, theta) sampling weights on train split (mean=1.0)."""
    if df.empty:
        return df.copy()

    out = df.copy()
    x = np.clip(out["x_norm"].to_numpy(dtype=np.float64), 0.0, 1.0 - 1e-9)
    y = np.clip(out["y_norm"].to_numpy(dtype=np.float64), 0.0, 1.0 - 1e-9)
    th = out["theta_deg"].to_numpy(dtype=np.float64)

    gx = np.floor(x * grid_size).astype(int)
    gy = np.floor(y * grid_size).astype(int)
    spatial_bin = gy * grid_size + gx
    ang_bin = np.clip(
        np.floor(((th + 180.0) % 360.0) / (360.0 / angle_bins)).astype(int),
        0,
        angle_bins - 1,
    )
    joint_bin = spatial_bin * angle_bins + ang_bin

    out["spatial_bin"] = spatial_bin
    out["angle_bin"] = ang_bin
    out["sample_weight"] = 1.0

    train_mask = (out["split"] == "train").to_numpy(dtype=bool)
    if np.any(train_mask):
        train_joint = joint_bin[train_mask]
        counts = np.bincount(train_joint, minlength=grid_size * grid_size * angle_bins).astype(np.float64)
        sample_counts = counts[train_joint]
        raw_w = np.power(sample_counts + smoothing_alpha, -power)
        raw_w = raw_w / max(float(np.mean(raw_w)), 1e-8)
        clamped = np.clip(raw_w, min_weight, max_weight)
        norm_w = clamped / max(float(np.mean(clamped)), 1e-8)
        out.loc[train_mask, "sample_weight"] = np.round(norm_w, 5)

    return out
