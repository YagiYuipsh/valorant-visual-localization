"""Single-player & Deathmatch-compatible minimap (x, y, theta) ground-truth extractor."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import cv2
import numpy as np
import pandas as pd

from src.capture.extract_frames import FrameRecord, iter_sampled_frames, sample_uniform_frames
from src.config import load_config, norm_box_to_pixels


@dataclass
class MinimapPose:
    """Extracted normalized 2D minimap coordinate, heading angle, and confidence."""

    x_norm: float
    y_norm: float
    theta_rad: float
    theta_deg: float
    sin_theta: float
    cos_theta: float
    confidence: float
    icon_conf: float
    cone_conf: float
    is_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def crop_minimap(
    frame_bgr: np.ndarray,
    box_norm: Sequence[float],
) -> np.ndarray:
    """Crop the fixed minimap ROI from a full gameplay frame."""
    height, width = frame_bgr.shape[:2]
    x1, y1, x2, y2 = norm_box_to_pixels(box_norm, width, height)
    return frame_bgr[y1:y2, x1:x2].copy()


def build_median_background(minimap_crops: Sequence[np.ndarray]) -> np.ndarray:
    """Reconstruct a clean, player-free static minimap via per-pixel temporal median."""
    if not minimap_crops:
        raise ValueError("minimap_crops cannot be empty")
    ref_shape = minimap_crops[0].shape
    for idx, crop in enumerate(minimap_crops):
        if crop.shape != ref_shape:
            raise ValueError(f"Inconsistent minimap crop shape at index {idx}: {crop.shape} != {ref_shape}")
    stack = np.stack(minimap_crops, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def angular_diff_deg(a_deg: float | np.ndarray, b_deg: float | np.ndarray) -> float | np.ndarray:
    """Shortest signed angular difference (a - b) wrapped to [-180, 180] degrees."""
    return (np.asarray(a_deg) - np.asarray(b_deg) + 180.0) % 360.0 - 180.0


def extract_minimap_pose(
    minimap_bgr: np.ndarray,
    background_bgr: np.ndarray,
    params: dict[str, Any] | None = None,
    prev_xy: tuple[float, float] | None = None,
) -> MinimapPose:
    """Extract normalized (x, y) and view-cone heading angle theta from a fixed minimap crop.

    Angle convention:
        ``theta_rad = atan2(dy, dx)`` in image pixel coordinates:
        ``0 rad (0 deg)`` points right (+x), ``+pi/2 (+90 deg)`` points down (+y).
    """
    if minimap_bgr.shape != background_bgr.shape:
        raise ValueError(
            f"Minimap crop shape {minimap_bgr.shape} does not match background {background_bgr.shape}"
        )

    cfg_params = params or {}
    icon_radius_ratio = float(cfg_params.get("icon_radius_ratio", 0.012))
    cone_r_in_ratio = float(cfg_params.get("cone_r_in_ratio", 0.025))
    cone_r_out_ratio = float(cfg_params.get("cone_r_out_ratio", 0.115))
    cone_half_window_deg = float(cfg_params.get("cone_half_window_deg", 45.0))
    angular_bins = int(cfg_params.get("angular_bins", 72))
    core_diff_offset = float(cfg_params.get("core_diff_offset", 35.0))
    cone_noise_floor = float(cfg_params.get("cone_noise_floor", 5.0))
    red_marker_margin = float(cfg_params.get("red_marker_margin", 40.0))
    exclude_red_markers = bool(cfg_params.get("exclude_red_markers", True))
    max_step_norm = float(cfg_params.get("max_step_norm", 0.18))
    min_confidence = float(cfg_params.get("min_confidence", 0.30))

    height, width = minimap_bgr.shape[:2]
    min_dim = float(min(height, width))
    r_icon = max(2.0, icon_radius_ratio * min_dim)

    fg_f = minimap_bgr.astype(np.float32)
    bg_f = background_bgr.astype(np.float32)
    delta = fg_f - bg_f

    color_dist = np.linalg.norm(delta, axis=2)

    if exclude_red_markers:
        red_excess = fg_f[..., 2] - np.maximum(fg_f[..., 1], fg_f[..., 0])
        delta_red_excess = delta[..., 2] - np.maximum(delta[..., 1], delta[..., 0])
        is_red = (red_excess > red_marker_margin) & (delta_red_excess > 0.5 * red_marker_margin)
    else:
        is_red = np.zeros((height, width), dtype=bool)

    clean_dist = np.where(is_red, 0.0, color_dist)
    fg_lum = 0.114 * fg_f[..., 0] + 0.587 * fg_f[..., 1] + 0.299 * fg_f[..., 2]

    # Emphasize high-contrast, bright opaque player icon core over faint translucent view cone.
    core_raw = np.maximum(0.0, clean_dist - core_diff_offset) * (fg_lum / 255.0)
    core_energy = np.square(core_raw)

    sigma = max(1.0, 0.75 * r_icon)
    smoothed_core = cv2.GaussianBlur(core_energy, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)

    # Ignore 2-pixel outer frame border artifacts.
    if height > 6 and width > 6:
        smoothed_core[:2, :] = 0.0
        smoothed_core[-2:, :] = 0.0
        smoothed_core[:, :2] = 0.0
        smoothed_core[:, -2:] = 0.0

    search_score = smoothed_core
    if prev_xy is not None and max_step_norm > 0.0:
        px_prev = prev_xy[0] * width
        py_prev = prev_xy[1] * height
        yy, xx = np.ogrid[:height, :width]
        dist_sq = (xx - px_prev) ** 2 + (yy - py_prev) ** 2
        step_px_sq = max(16.0, (max_step_norm * min_dim) ** 2)
        prior = 1.0 + 0.25 * np.exp(-0.5 * dist_sq / step_px_sq)
        search_score = smoothed_core * prior

    flat_idx = int(np.argmax(search_score))
    peak_y, peak_x = divmod(flat_idx, width)
    peak_val = float(smoothed_core[peak_y, peak_x])

    # Sub-pixel centroid refinement inside tight local window around peak.
    r_ref = max(3, int(round(1.6 * r_icon)))
    y0 = max(0, peak_y - r_ref)
    y1 = min(height, peak_y + r_ref + 1)
    x0 = max(0, peak_x - r_ref)
    x1 = min(width, peak_x + r_ref + 1)

    patch_w = core_energy[y0:y1, x0:x1]
    weight_sum = float(np.sum(patch_w))
    if weight_sum > 1e-6:
        gy, gx = np.mgrid[y0:y1, x0:x1]
        cx = float(np.sum(gx * patch_w) / weight_sum)
        cy = float(np.sum(gy * patch_w) / weight_sum)
    else:
        cx, cy = float(peak_x), float(peak_y)

    x_norm = float(np.clip(cx / float(width), 0.0, 1.0))
    y_norm = float(np.clip(cy / float(height), 0.0, 1.0))
    icon_conf = float(np.clip(math.sqrt(max(0.0, peak_val)) / 42.0, 0.0, 1.0))

    # View-cone polar annulus matched filtering around (cx, cy).
    r_in = max(3.5, cone_r_in_ratio * min_dim)
    r_out = max(r_in + 4.0, cone_r_out_ratio * min_dim)
    pad = int(math.ceil(r_out)) + 2

    ay0 = max(0, int(math.floor(cy)) - pad)
    ay1 = min(height, int(math.ceil(cy)) + pad + 1)
    ax0 = max(0, int(math.floor(cx)) - pad)
    ax1 = min(width, int(math.ceil(cx)) + pad + 1)

    ly, lx = np.mgrid[ay0:ay1, ax0:ax1]
    dx = lx.astype(np.float32) - cx
    dy = ly.astype(np.float32) - cy
    radii = np.hypot(dx, dy)

    local_red = is_red[ay0:ay1, ax0:ax1]
    annulus_mask = (radii >= r_in) & (radii <= r_out) & (~local_red)

    theta_rad = 0.0
    cone_conf = 0.0

    if int(np.count_nonzero(annulus_mask)) >= 12:
        local_delta = delta[ay0:ay1, ax0:ax1]
        # White/cyan view cone produces positive green & blue brightness lift over background.
        pos_gb = 0.5 * (
            np.maximum(0.0, local_delta[..., 1]) + np.maximum(0.0, local_delta[..., 0])
        )
        cone_sig = np.maximum(0.0, pos_gb - cone_noise_floor)

        ang = np.arctan2(dy[annulus_mask], dx[annulus_mask])
        vals = cone_sig[annulus_mask]

        bin_idx = np.floor(((ang + math.pi) / (2.0 * math.pi)) * angular_bins).astype(np.int32)
        bin_idx = np.mod(bin_idx, angular_bins)

        bin_counts = np.bincount(bin_idx, minlength=angular_bins)
        bin_sums = np.bincount(bin_idx, weights=vals, minlength=angular_bins)
        valid_bins = bin_counts >= 2

        profile = np.zeros(angular_bins, dtype=np.float64)
        profile[valid_bins] = bin_sums[valid_bins] / bin_counts[valid_bins]

        if np.any(valid_bins):
            baseline = float(np.median(profile[valid_bins]))
            profile = np.maximum(0.0, profile - baseline)

        total_energy = float(np.sum(profile))
        if total_energy > 1e-6:
            bin_width_deg = 360.0 / float(angular_bins)
            half_bins = max(2, int(round(cone_half_window_deg / bin_width_deg)))
            offsets = np.arange(-half_bins, half_bins + 1)
            kernel = np.cos(0.5 * math.pi * offsets / float(half_bins + 1))

            padded = np.pad(profile, pad_width=half_bins, mode="wrap")
            matched = np.correlate(padded, kernel, mode="valid")
            k_star = int(np.argmax(matched))

            win_idx = np.mod(k_star + offsets, angular_bins)
            w_win = profile[win_idx]
            bin_centers = -math.pi + (np.arange(angular_bins) + 0.5) * (2.0 * math.pi / angular_bins)
            ang_win = bin_centers[win_idx]

            vx = float(np.sum(w_win * np.cos(ang_win)))
            vy = float(np.sum(w_win * np.sin(ang_win)))
            if math.hypot(vx, vy) > 1e-6:
                theta_rad = float(math.atan2(vy, vx))

            top_k = min(3, len(w_win))
            cone_amp = float(np.mean(np.sort(w_win)[-top_k:]))
            amp_score = float(np.clip(cone_amp / 7.5, 0.0, 1.0))

            isotropic_frac = float(len(offsets)) / float(angular_bins)
            conc_frac = float(np.sum(w_win) / (total_energy + 1e-6))
            dir_score = float(
                np.clip((conc_frac - isotropic_frac) / max(0.2, 0.80 - isotropic_frac), 0.0, 1.0)
            )
            cone_conf = float(math.sqrt(amp_score * dir_score))

    confidence = float(math.sqrt(icon_conf * cone_conf))
    is_valid = bool(confidence >= min_confidence)
    theta_deg = float(math.degrees(theta_rad))
    sin_theta = float(math.sin(theta_rad))
    cos_theta = float(math.cos(theta_rad))

    return MinimapPose(
        x_norm=round(x_norm, 6),
        y_norm=round(y_norm, 6),
        theta_rad=round(theta_rad, 6),
        theta_deg=round(theta_deg, 3),
        sin_theta=round(sin_theta, 6),
        cos_theta=round(cos_theta, 6),
        confidence=round(confidence, 4),
        icon_conf=round(icon_conf, 4),
        cone_conf=round(cone_conf, 4),
        is_valid=is_valid,
    )


class _BoundedAuditSampler:
    """Online stride-thinning buffer keeping O(max_samples) frames across streams of arbitrary length."""

    def __init__(self, max_samples: int) -> None:
        self.max_samples = max(0, int(max_samples))
        self._cap = 2 * max(self.max_samples, 4)
        self._stride = 1
        self._kept: list[tuple[int, np.ndarray]] = []
        self._last: tuple[int, np.ndarray] | None = None

    @property
    def buffered_count(self) -> int:
        """Return number of distinct frames currently retained in memory."""
        extra = (
            1
            if (self._last is not None and (not self._kept or self._kept[-1][0] != self._last[0]))
            else 0
        )
        return len(self._kept) + extra

    def observe(self, row_idx: int, frame_bgr: np.ndarray) -> None:
        if self.max_samples <= 0:
            return
        self._last = (row_idx, frame_bgr)
        if row_idx % self._stride == 0:
            self._kept.append((row_idx, frame_bgr))
            if len(self._kept) > self._cap:
                self._kept = self._kept[::2]
                self._stride *= 2

    def finalize(self, rows: Sequence[dict[str, Any]]) -> list[tuple[dict[str, Any], np.ndarray]]:
        if self.max_samples <= 0 or not self._kept:
            return []
        candidates = list(self._kept)
        if self._last is not None and candidates[-1][0] != self._last[0]:
            candidates.append(self._last)

        pick_indices = np.linspace(
            0,
            len(candidates) - 1,
            num=min(self.max_samples, len(candidates)),
            dtype=int,
        )
        result: list[tuple[dict[str, Any], np.ndarray]] = []
        seen: set[int] = set()
        for idx in pick_indices.tolist():
            if idx not in seen:
                seen.add(idx)
                row_i, frame = candidates[idx]
                result.append((rows[row_i], frame))
        return result


def estimate_video_background(
    video_path: str | Path,
    config: dict[str, Any] | None = None,
    num_samples: int | None = None,
) -> np.ndarray:
    """Reconstruct a clean static minimap background by uniformly sampling crops across a video."""
    cfg = config if config is not None else load_config()
    crop_box = cfg["minimap_crop_norm"]["box"]
    ext_params = cfg.get("minimap_extraction", {})
    bg_samples = int(num_samples if num_samples is not None else ext_params.get("bg_sample_frames", 80))

    uniform_frames = sample_uniform_frames(video_path, num_samples=bg_samples)
    bg_crops = [crop_minimap(f, crop_box) for f in uniform_frames]
    del uniform_frames
    return build_median_background(bg_crops)


def iter_video_trajectory(
    video_path: str | Path,
    config: dict[str, Any] | None = None,
    background_bgr: np.ndarray | None = None,
    extract_fps: float | None = None,
    max_frames: int | None = None,
) -> Iterator[tuple[FrameRecord, MinimapPose]]:
    """Stream (FrameRecord, MinimapPose) pairs across a video with O(1) frame memory."""
    cfg = config if config is not None else load_config()
    crop_box = cfg["minimap_crop_norm"]["box"]
    ext_params = cfg.get("minimap_extraction", {})
    fps = float(extract_fps if extract_fps is not None else cfg["recording"]["extract_fps"])
    expected_aspect = tuple(cfg["recording"].get("supported_aspect_ratio", [16, 9]))
    max_prior_gap_sec = float(ext_params.get("max_prior_gap_sec", 2.5))

    bg_bgr = background_bgr if background_bgr is not None else estimate_video_background(video_path, config=cfg)

    prev_xy: tuple[float, float] | None = None
    prev_valid_ts: float | None = None

    for rec in iter_sampled_frames(
        video_path,
        extract_fps=fps,
        expected_aspect=(int(expected_aspect[0]), int(expected_aspect[1])),
        max_frames=max_frames,
    ):
        if prev_valid_ts is not None and (rec.timestamp_sec - prev_valid_ts) > max_prior_gap_sec:
            prev_xy = None

        mm_crop = crop_minimap(rec.frame_bgr, crop_box)
        pose = extract_minimap_pose(mm_crop, bg_bgr, params=ext_params, prev_xy=prev_xy)
        if pose.is_valid:
            prev_xy = (pose.x_norm, pose.y_norm)
            prev_valid_ts = rec.timestamp_sec
        else:
            prev_xy = None

        yield rec, pose


def extract_video_trajectory(
    video_path: str | Path,
    config: dict[str, Any] | None = None,
    extract_fps: float | None = None,
    max_frames: int | None = None,
    audit_samples: int = 6,
    background_bgr: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[tuple[dict[str, Any], np.ndarray]]]:
    """Run two-pass background modeling + bounded-memory pose extraction across a gameplay video.

    Returns:
        (trajectory_df, clean_minimap_bg_bgr, audit_frames_with_rows)
    """
    cfg = config if config is not None else load_config()
    bg_bgr = background_bgr if background_bgr is not None else estimate_video_background(video_path, config=cfg)

    rows: list[dict[str, Any]] = []
    sampler = _BoundedAuditSampler(max_samples=audit_samples)

    for rec, pose in iter_video_trajectory(
        video_path=video_path,
        config=cfg,
        background_bgr=bg_bgr,
        extract_fps=extract_fps,
        max_frames=max_frames,
    ):
        row = {
            "sample_idx": rec.sample_idx,
            "raw_frame_idx": rec.raw_frame_idx,
            "timestamp_sec": rec.timestamp_sec,
            **pose.to_dict(),
        }
        row_idx = len(rows)
        rows.append(row)
        sampler.observe(row_idx, rec.frame_bgr)

    df = pd.DataFrame(rows)
    return df, bg_bgr, sampler.finalize(rows)
