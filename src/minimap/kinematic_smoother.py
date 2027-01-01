"""Shared golden minimap background & piecewise zero-phase SE(2) kinematic pose refinement (M1 Method B)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.capture.extract_frames import sample_uniform_frames
from src.config import load_config
from src.minimap.extractor import build_median_background, crop_minimap


def build_golden_reference_background(
    video_paths: Sequence[str | Path],
    config: dict[str, Any] | None = None,
    samples_per_video: int | None = None,
) -> np.ndarray:
    """Reconstruct a high-purity static minimap background pooled across clean custom-room clips."""
    if not video_paths:
        raise ValueError("video_paths cannot be empty when building golden reference background")

    cfg = config if config is not None else load_config()
    crop_box = cfg["minimap_crop_norm"]["box"]
    ext_params = cfg.get("minimap_extraction", {})
    per_vid = int(
        samples_per_video
        if samples_per_video is not None
        else max(40, int(ext_params.get("bg_sample_frames", 80)))
    )

    pooled_crops: list[np.ndarray] = []
    for vpath in video_paths:
        frames = sample_uniform_frames(vpath, num_samples=per_vid)
        pooled_crops.extend(crop_minimap(f, crop_box) for f in frames)
        del frames

    return build_median_background(pooled_crops)


def align_background_exposure(
    golden_bg_bgr: np.ndarray,
    target_bg_bgr: np.ndarray,
    max_shift: float = 12.0,
) -> np.ndarray:
    """Compensate minor per-channel recording brightness offsets while preserving clean golden structure."""
    if golden_bg_bgr.shape != target_bg_bgr.shape:
        return target_bg_bgr

    diff = target_bg_bgr.astype(np.float32) - golden_bg_bgr.astype(np.float32)
    # Use per-channel median difference (robust against localized red enemy hotspots in target_bg_bgr)
    med_shift = np.median(diff.reshape(-1, 3), axis=0)
    clamped_shift = np.clip(med_shift, -max_shift, max_shift)
    aligned = np.clip(golden_bg_bgr.astype(np.float32) + clamped_shift[None, None, :], 0.0, 255.0)
    return aligned.astype(np.uint8)


def refine_pose_sequence(
    raw_rows: Sequence[dict[str, Any]],
    extract_fps: float = 2.0,
    max_interp_gap_frames: int = 2,
    teleport_step_norm: float = 0.20,
    recovery_min_icon_conf: float = 0.42,
    sigma_sec: float | None = None,
    window_radius_frames: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Refine raw per-frame minimap poses via transient recovery, tracklet splitting, and zero-phase SE(2) smoothing.

    Returns:
        (kept_refined_rows, stats_dict)
    """
    n = len(raw_rows)
    if n == 0:
        return [], {
            "sampled_frames": 0,
            "kept_frames": 0,
            "recovered_frames": 0,
            "dropped_low_confidence": 0,
            "dropped_spike_outliers": 0,
            "num_tracklets": 0,
        }

    dt_nominal = 1.0 / max(extract_fps, 1e-3)
    kern_sigma_sec = float(sigma_sec if sigma_sec is not None else 0.95 * dt_nominal)

    records = [dict(r) for r in raw_rows]
    for r in records:
        r["raw_x_norm"] = float(r["x_norm"])
        r["raw_y_norm"] = float(r["y_norm"])
        r["raw_theta_deg"] = float(r["theta_deg"])
        r["is_recovered"] = False
        r["_keep"] = bool(r["is_valid"])

    # Stage 1: Recover brief 1..max_interp_gap_frames view-cone dropouts where player icon remained solid.
    recovered_count = 0
    idx = 0
    while idx < n:
        if records[idx]["_keep"]:
            idx += 1
            continue
        gap_start = idx
        while idx < n and not records[idx]["_keep"]:
            idx += 1
        gap_end = idx  # exclusive
        gap_len = gap_end - gap_start

        if 1 <= gap_len <= max_interp_gap_frames and gap_start > 0 and gap_end < n:
            left = records[gap_start - 1]
            right = records[gap_end]
            span_dist = math.hypot(
                float(right["x_norm"]) - float(left["x_norm"]),
                float(right["y_norm"]) - float(left["y_norm"]),
            )
            if span_dist <= teleport_step_norm:
                can_recover_all = True
                for k in range(gap_start, gap_end):
                    alpha = (k - (gap_start - 1)) / float(gap_end - (gap_start - 1))
                    ix = (1.0 - alpha) * float(left["x_norm"]) + alpha * float(right["x_norm"])
                    iy = (1.0 - alpha) * float(left["y_norm"]) + alpha * float(right["y_norm"])
                    icon_ok = float(records[k]["icon_conf"]) >= recovery_min_icon_conf
                    pos_ok = math.hypot(float(records[k]["x_norm"]) - ix, float(records[k]["y_norm"]) - iy) <= 0.06
                    if not (icon_ok and pos_ok):
                        can_recover_all = False
                        break

                if can_recover_all:
                    for k in range(gap_start, gap_end):
                        alpha = (k - (gap_start - 1)) / float(gap_end - (gap_start - 1))
                        interp_c = (1.0 - alpha) * float(left["cos_theta"]) + alpha * float(right["cos_theta"])
                        interp_s = (1.0 - alpha) * float(left["sin_theta"]) + alpha * float(right["sin_theta"])
                        raw_cc = float(records[k]["cone_conf"])
                        blend = min(0.45, raw_cc) if raw_cc > 0.08 else 0.0
                        vc = (1.0 - blend) * interp_c + blend * float(records[k]["cos_theta"])
                        vs = (1.0 - blend) * interp_s + blend * float(records[k]["sin_theta"])
                        norm_v = math.hypot(vc, vs)
                        if norm_v > 1e-6:
                            vc /= norm_v
                            vs /= norm_v
                        else:
                            vc, vs = float(left["cos_theta"]), float(left["sin_theta"])
                        th_rad = math.atan2(vs, vc)
                        records[k]["cos_theta"] = round(vc, 6)
                        records[k]["sin_theta"] = round(vs, 6)
                        records[k]["theta_rad"] = round(th_rad, 6)
                        records[k]["theta_deg"] = round(math.degrees(th_rad), 3)
                        records[k]["is_recovered"] = True
                        records[k]["_keep"] = True
                        recovered_count += 1

    # Stage 2: Reject isolated 1-frame teleport spikes before forming continuous tracklets.
    kept_indices = [i for i, r in enumerate(records) if r["_keep"]]
    spike_dropped = 0
    filtered_indices: list[int] = []
    for pos, r_idx in enumerate(kept_indices):
        if 0 < pos < len(kept_indices) - 1:
            prev_r = records[kept_indices[pos - 1]]
            curr_r = records[r_idx]
            next_r = records[kept_indices[pos + 1]]
            if (
                int(curr_r["sample_idx"]) - int(prev_r["sample_idx"]) <= 2
                and int(next_r["sample_idx"]) - int(curr_r["sample_idx"]) <= 2
            ):
                d_prev = math.hypot(
                    float(curr_r["x_norm"]) - float(prev_r["x_norm"]),
                    float(curr_r["y_norm"]) - float(prev_r["y_norm"]),
                )
                d_next = math.hypot(
                    float(next_r["x_norm"]) - float(curr_r["x_norm"]),
                    float(next_r["y_norm"]) - float(curr_r["y_norm"]),
                )
                d_bridge = math.hypot(
                    float(next_r["x_norm"]) - float(prev_r["x_norm"]),
                    float(next_r["y_norm"]) - float(prev_r["y_norm"]),
                )
                if (
                    d_prev > teleport_step_norm
                    and d_next > teleport_step_norm
                    and d_bridge < 0.6 * teleport_step_norm
                ):
                    curr_r["_keep"] = False
                    spike_dropped += 1
                    continue
        filtered_indices.append(r_idx)

    # Stage 3: Partition kept frames into continuous motion tracklets (breaking across death/respawn cuts).
    tracklets: list[list[int]] = []
    max_gap_sec = (max_interp_gap_frames + 1.5) * dt_nominal
    for r_idx in filtered_indices:
        if not tracklets:
            tracklets.append([r_idx])
            continue
        prev_r = records[tracklets[-1][-1]]
        curr_r = records[r_idx]
        idx_gap = int(curr_r["sample_idx"]) - int(prev_r["sample_idx"])
        t_gap = float(curr_r["timestamp_sec"]) - float(prev_r["timestamp_sec"])
        step_dist = math.hypot(
            float(curr_r["x_norm"]) - float(prev_r["x_norm"]),
            float(curr_r["y_norm"]) - float(prev_r["y_norm"]),
        )
        if idx_gap > (max_interp_gap_frames + 1) or t_gap > max_gap_sec or step_dist > teleport_step_norm:
            tracklets.append([r_idx])
        else:
            tracklets[-1].append(r_idx)

    # Stage 4: Hampel median polish + zero-phase confidence-weighted smoothing on R^2 x S^1 per tracklet.
    refined_out: list[dict[str, Any]] = []
    for trk_id, trk_indices in enumerate(tracklets):
        m = len(trk_indices)
        ts = np.array([float(records[i]["timestamp_sec"]) for i in trk_indices], dtype=np.float64)
        xs = np.array([float(records[i]["x_norm"]) for i in trk_indices], dtype=np.float64)
        ys = np.array([float(records[i]["y_norm"]) for i in trk_indices], dtype=np.float64)
        cs = np.array([float(records[i]["cos_theta"]) for i in trk_indices], dtype=np.float64)
        ss = np.array([float(records[i]["sin_theta"]) for i in trk_indices], dtype=np.float64)
        icon_w = np.maximum(0.10, np.square([float(records[i]["icon_conf"]) for i in trk_indices]))
        cone_w = np.maximum(0.06, np.square([float(records[i]["cone_conf"]) for i in trk_indices]))

        # 5-point Hampel local median filter for residual position glitches
        if m >= 5:
            xs_clean = xs.copy()
            ys_clean = ys.copy()
            for j in range(m):
                lo = max(0, j - 2)
                hi = min(m, j + 3)
                med_x = float(np.median(xs[lo:hi]))
                med_y = float(np.median(ys[lo:hi]))
                devs = np.hypot(xs[lo:hi] - med_x, ys[lo:hi] - med_y)
                mad = float(np.median(devs))
                if math.hypot(xs[j] - med_x, ys[j] - med_y) > max(0.035, 3.5 * 1.4826 * mad):
                    xs_clean[j] = med_x
                    ys_clean[j] = med_y
            xs, ys = xs_clean, ys_clean

        raw_ic = np.array([float(records[i]["icon_conf"]) for i in trk_indices], dtype=np.float64)
        raw_cc = np.array([float(records[i]["cone_conf"]) for i in trk_indices], dtype=np.float64)
        is_rec_arr = np.array([bool(records[i]["is_recovered"]) for i in trk_indices], dtype=bool)

        for j, rec_idx in enumerate(trk_indices):
            # Enforce symmetric neighborhood around j to eliminate one-sided boundary lag at tracklet ends
            r_eff = min(window_radius_frames, j, m - 1 - j)
            if r_eff <= 0:
                x_hat, y_hat = float(xs[j]), float(ys[j])
                c_hat, s_hat = float(cs[j]), float(ss[j])
            else:
                lo = j - r_eff
                hi = j + r_eff + 1
                dt_win = ts[lo:hi] - ts[j]
                gauss = np.exp(-0.5 * np.square(dt_win / max(kern_sigma_sec, 1e-4)))

                # Position: sub-pixel icon centroid is already ~0.5px accurate at high icon_conf;
                # apply light smoothing only when icon_conf dips or frame was recovered.
                pos_blend = 0.65 if is_rec_arr[j] else float(np.clip(1.0 - raw_ic[j], 0.0, 0.55))
                w_pos = gauss * icon_w[lo:hi]
                w_pos_sum = float(np.sum(w_pos))
                x_smooth = float(np.sum(w_pos * xs[lo:hi]) / w_pos_sum) if w_pos_sum > 1e-8 else float(xs[j])
                y_smooth = float(np.sum(w_pos * ys[lo:hi]) / w_pos_sum) if w_pos_sum > 1e-8 else float(ys[j])
                x_hat = (1.0 - pos_blend) * float(xs[j]) + pos_blend * x_smooth
                y_hat = (1.0 - pos_blend) * float(ys[j]) + pos_blend * y_smooth

                # Heading on S^1: combine cone_conf gate with symmetric angular innovation gate
                # (on smooth constant-rate turns, symmetric neighbor mean matches (cs[j], ss[j]) identically!)
                ang_blend = 0.85 if is_rec_arr[j] else float(np.clip(1.15 * (0.78 - raw_cc[j]), 0.08, 0.82))
                w_ang = gauss * cone_w[lo:hi]
                # Exclude center j when computing pure symmetric neighbor prediction for innovation test
                w_nb_only = w_ang.copy()
                w_nb_only[r_eff] = 0.0
                pred_c = float(np.sum(w_nb_only * cs[lo:hi]))
                pred_s = float(np.sum(w_nb_only * ss[lo:hi]))
                pred_norm = math.hypot(pred_c, pred_s)
                if pred_norm > 1e-8:
                    cos_innov = float(np.clip((cs[j] * pred_c + ss[j] * pred_s) / pred_norm, -1.0, 1.0))
                    innov_deg = math.degrees(math.acos(cos_innov))
                    innov_blend = float(np.clip((innov_deg - 6.0) / 14.0, 0.0, 0.85))
                    ang_blend = max(ang_blend, innov_blend)

                vc_nb = float(np.sum(w_ang * cs[lo:hi]))
                vs_nb = float(np.sum(w_ang * ss[lo:hi]))
                nb_norm = math.hypot(vc_nb, vs_nb)
                if nb_norm > 1e-8:
                    vc_nb /= nb_norm
                    vs_nb /= nb_norm
                    vc = (1.0 - ang_blend) * float(cs[j]) + ang_blend * vc_nb
                    vs = (1.0 - ang_blend) * float(ss[j]) + ang_blend * vs_nb
                else:
                    vc, vs = float(cs[j]), float(ss[j])

                v_norm = math.hypot(vc, vs)
                if v_norm > 1e-8:
                    c_hat = vc / v_norm
                    s_hat = vs / v_norm
                else:
                    c_hat, s_hat = float(cs[j]), float(ss[j])

            th_rad = math.atan2(s_hat, c_hat)
            out_row = dict(records[rec_idx])
            out_row.pop("_keep", None)
            out_row["tracklet_id"] = trk_id
            out_row["x_norm"] = round(float(np.clip(x_hat, 0.0, 1.0)), 6)
            out_row["y_norm"] = round(float(np.clip(y_hat, 0.0, 1.0)), 6)
            out_row["theta_rad"] = round(th_rad, 6)
            out_row["theta_deg"] = round(math.degrees(th_rad), 3)
            out_row["sin_theta"] = round(s_hat, 6)
            out_row["cos_theta"] = round(c_hat, 6)
            refined_out.append(out_row)

    dropped_low_conf = sum(1 for r in raw_rows if not bool(r["is_valid"])) - recovered_count
    stats = {
        "sampled_frames": n,
        "kept_frames": len(refined_out),
        "recovered_frames": recovered_count,
        "dropped_low_confidence": max(0, dropped_low_conf),
        "dropped_spike_outliers": spike_dropped,
        "num_tracklets": len(tracklets),
    }
    return refined_out, stats
