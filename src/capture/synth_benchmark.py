"""Synthetic Split-like 3-video benchmark generator for video-free M1/M2 verification."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.config import load_config, norm_box_to_pixels
from src.minimap.extractor import angular_diff_deg


def make_synthetic_split_minimap_bg(width: int, height: int) -> np.ndarray:
    """Create a static Split-like minimap background with corridors, site boxes, and white callout bars."""
    bg = np.full((height, width, 3), 32, dtype=np.uint8)
    # Main playable corridors and rooms
    cv2.rectangle(
        bg,
        (int(0.10 * width), int(0.10 * height)),
        (int(0.90 * width), int(0.90 * height)),
        (86, 90, 95),
        thickness=-1,
    )
    # Central unplayable pillar blocks
    cv2.rectangle(
        bg,
        (int(0.34 * width), int(0.28 * height)),
        (int(0.62 * width), int(0.62 * height)),
        (40, 42, 46),
        thickness=-1,
    )
    # A-Site & B-Site accent outlines
    cv2.rectangle(
        bg,
        (int(0.15 * width), int(0.16 * height)),
        (int(0.31 * width), int(0.34 * height)),
        (70, 175, 225),
        thickness=2,
    )
    cv2.rectangle(
        bg,
        (int(0.68 * width), int(0.64 * height)),
        (int(0.86 * width), int(0.84 * height)),
        (70, 175, 225),
        thickness=2,
    )
    # Bright white map callout text bars (realistic view-cone clutter traps)
    cv2.rectangle(
        bg,
        (int(0.63 * width), int(0.41 * height)),
        (int(0.82 * width), int(0.45 * height)),
        (218, 218, 218),
        thickness=-1,
    )
    cv2.rectangle(
        bg,
        (int(0.18 * width), int(0.68 * height)),
        (int(0.36 * width), int(0.71 * height)),
        (212, 212, 212),
        thickness=-1,
    )
    return bg


def _render_pov_scene_with_hud_trap(
    width: int,
    height: int,
    x_norm: float,
    y_norm: float,
    theta_deg: float,
    is_deathmatch: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render pseudo-3D POV visual landmarks correlated with (x, y, theta) plus HUD shortcut traps."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    horizon_y = int(0.50 * height)

    # Ceiling / sky and floor base tones modulated smoothly by map region (x_norm, y_norm)
    sky_b = int(np.clip(110 + 70 * x_norm, 0, 255))
    sky_g = int(np.clip(95 + 60 * y_norm, 0, 255))
    frame[:horizon_y, :] = (sky_b, sky_g, 85)
    frame[horizon_y:, :] = (65, int(np.clip(70 + 50 * x_norm, 0, 255)), int(np.clip(75 + 55 * y_norm, 0, 255)))

    # Heading-dependent vertical architectural pillars across horizontal FOV (~103 deg)
    landmarks = [
        (-135.0, (70, 190, 230)),
        (-45.0, (210, 140, 70)),
        (45.0, (95, 210, 115)),
        (135.0, (190, 95, 200)),
    ]
    fov_deg = 103.0
    for lm_deg, color in landmarks:
        rel_deg = float(angular_diff_deg(lm_deg, theta_deg))
        if abs(rel_deg) <= 0.6 * fov_deg:
            screen_x = int(round((0.5 + rel_deg / fov_deg) * width))
            half_w = max(14, int(round(0.04 * width * (1.0 - 0.3 * abs(x_norm - 0.5)))))
            top_y = int(round((0.20 + 0.12 * y_norm) * height))
            bot_y = int(round((0.80 - 0.10 * x_norm) * height))
            cv2.rectangle(
                frame,
                (max(0, screen_x - half_w), top_y),
                (min(width, screen_x + half_w), bot_y),
                color,
                thickness=-1,
            )

    if is_deathmatch:
        # Simulate weapon / muzzle / VFX occlusion patch in lower-right unmasked POV area
        wx1, wy1 = int(0.60 * width), int(0.58 * height)
        wx2, wy2 = int(0.84 * width), int(0.83 * height)
        cv2.rectangle(frame, (wx1, wy1), (wx2, wy2), (45, 48, 55), thickness=-1)

    # Deliberate HUD shortcut traps inside top-score & bottom-health HUD zones (must be zeroed by hud_mask!)
    cv2.rectangle(
        frame,
        (int(0.36 * width), int(0.02 * height)),
        (int(0.64 * width), int(0.09 * height)),
        (int(255 * x_norm), int(255 * y_norm), 250),
        thickness=-1,
    )
    cv2.rectangle(
        frame,
        (int(0.10 * width), int(0.88 * height)),
        (int(0.90 * width), int(0.98 * height)),
        (250, int(255 * x_norm), int(255 * y_norm)),
        thickness=-1,
    )

    noise = rng.integers(-3, 4, size=frame.shape, dtype=np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _overlay_minimap_entities(
    bg_bgr: np.ndarray,
    x_norm: float,
    y_norm: float,
    theta_deg: float,
    is_alive: bool,
    cone_alpha: float,
    red_enemies: list[tuple[float, float]],
    clutter_spot: tuple[float, float] | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render player icon, translucent view cone, optional red DM markers, and realistic pixel noise."""
    img = bg_bgr.copy()
    h, w = img.shape[:2]
    min_dim = min(h, w)

    for ex, ey in red_enemies:
        epx = int(round(ex * w))
        epy = int(round(ey * h))
        cv2.circle(img, (epx, epy), max(3, int(round(0.016 * min_dim))), (30, 35, 242), thickness=-1)

    if is_alive:
        cx = int(round(x_norm * w))
        cy = int(round(y_norm * h))

        cone_layer = img.copy()
        cone_radius = int(round(0.13 * min_dim))
        cv2.ellipse(
            cone_layer,
            (cx, cy),
            (cone_radius, cone_radius),
            0.0,
            theta_deg - 38.0,
            theta_deg + 38.0,
            (242, 248, 224),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        cv2.addWeighted(cone_layer, cone_alpha, img, 1.0 - cone_alpha, 0.0, dst=img)

        if clutter_spot is not None:
            # Localized off-axis UI ping / callout glare perturbation inside minimap
            px = int(round(clutter_spot[0] * w))
            py = int(round(clutter_spot[1] * h))
            glare = img.copy()
            cv2.circle(glare, (px, py), max(3, int(round(0.032 * min_dim))), (225, 232, 215), thickness=-1)
            cv2.addWeighted(glare, 0.22, img, 0.78, 0.0, dst=img)

        icon_r = max(4, int(round(0.013 * min_dim)))
        cv2.circle(img, (cx, cy), icon_r + 1, (20, 25, 25), thickness=1, lineType=cv2.LINE_AA)
        cv2.circle(img, (cx, cy), icon_r, (150, 248, 255), thickness=-1, lineType=cv2.LINE_AA)

    noise = rng.normal(0.0, 2.2, size=img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _open_video_writer(stem_path: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
    """Open an MP4 writer when codec is available, falling back cleanly to MJPG AVI."""
    mp4_path = stem_path.with_suffix(".mp4")
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if writer.isOpened():
        return writer, mp4_path
    writer.release()
    if mp4_path.exists():
        mp4_path.unlink()

    avi_path = stem_path.with_suffix(".avi")
    writer = cv2.VideoWriter(str(avi_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to initialize OpenCV VideoWriter for {stem_path}")
    return writer, avi_path


def generate_synthetic_benchmark(
    out_dir: str | Path,
    config: dict[str, Any] | None = None,
    native_fps: float = 8.0,
    resolution: tuple[int, int] = (1280, 720),
    seed: int = 42,
) -> dict[str, Any]:
    """Generate synthetic train_roam, val_roam, and test_deathmatch clips with exact oracle ground truth.

    Designed to stress-test M1 pipelines without real gameplay footage:
      - ``train_roam``: includes stationary wall-staring pause & high-density corridor traffic + wide loop.
      - ``val_roam``: independent figure-eight route (zero route overlap shortcut).
      - ``test_deathmatch``: dense persistent red enemy hotspots, transient view-cone glare/attenuation,
        a 1.5s death blackout, and an instant cross-map respawn.
    """
    cfg = config if config is not None else load_config()
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    vid_w, vid_h = resolution
    mx1, my1, mx2, my2 = norm_box_to_pixels(cfg["minimap_crop_norm"]["box"], vid_w, vid_h)
    mm_w, mm_h = mx2 - mx1, my2 - my1
    clean_mm_bg = make_synthetic_split_minimap_bg(mm_w, mm_h)

    rng = np.random.default_rng(seed)
    oracle_rows: list[dict[str, Any]] = []
    video_paths: dict[str, Path] = {}

    # 1. train_roam: 192 frames @ 8 fps = 24.0s (48 frames @ 2 fps)
    # First 32% frames pause/linger near (0.24, 0.30, 0 deg) to simulate corridor/corner oversampling;
    # remaining frames roam full perimeter across all 360 deg.
    train_writer, train_path = _open_video_writer(target_dir / "train_roam", native_fps, (vid_w, vid_h))
    video_paths["train"] = train_path
    n_train = 192
    try:
        for i in range(n_train):
            t_sec = i / native_fps
            if i < 48:
                # Stationary / micro-jitter pause staring East
                x_gt = 0.24 + 0.001 * math.sin(0.3 * i)
                y_gt = 0.26 + 0.001 * math.cos(0.3 * i)
                th_gt = 2.0 * math.sin(0.2 * i)
            else:
                u = (i - 48) / float(n_train - 48)
                ang = 2.0 * math.pi * u
                x_gt = 0.50 + 0.30 * math.cos(ang)
                y_gt = 0.50 + 0.30 * math.sin(ang)
                th_gt = float(angular_diff_deg(math.degrees(ang + 0.5 * math.pi), 0.0))

            frame = _render_pov_scene_with_hud_trap(vid_w, vid_h, x_gt, y_gt, th_gt, False, rng)
            frame[my1:my2, mx1:mx2] = _overlay_minimap_entities(
                clean_mm_bg, x_gt, y_gt, th_gt, True, 0.24, [], None, rng
            )
            train_writer.write(frame)
            oracle_rows.append(
                {
                    "split": "train",
                    "source_video": train_path.name,
                    "raw_frame_idx": i,
                    "timestamp_sec": round(t_sec, 4),
                    "gt_x_norm": round(x_gt, 6),
                    "gt_y_norm": round(y_gt, 6),
                    "gt_theta_deg": round(th_gt, 3),
                    "is_alive": True,
                }
            )
    finally:
        train_writer.release()

    # 2. val_roam: 96 frames @ 8 fps = 12.0s (24 frames @ 2 fps), independent Lissajous route
    val_writer, val_path = _open_video_writer(target_dir / "val_roam", native_fps, (vid_w, vid_h))
    video_paths["val"] = val_path
    n_val = 96
    try:
        for i in range(n_val):
            t_sec = i / native_fps
            u = i / float(n_val)
            ang = 2.0 * math.pi * u
            x_gt = 0.50 + 0.26 * math.sin(ang)
            y_gt = 0.50 + 0.26 * math.sin(2.0 * ang) * 0.5 + 0.12 * math.cos(ang)
            vx = 0.26 * math.cos(ang)
            vy = 0.26 * math.cos(2.0 * ang) - 0.12 * math.sin(ang)
            th_gt = math.degrees(math.atan2(vy, vx))

            frame = _render_pov_scene_with_hud_trap(vid_w, vid_h, x_gt, y_gt, th_gt, False, rng)
            frame[my1:my2, mx1:mx2] = _overlay_minimap_entities(
                clean_mm_bg, x_gt, y_gt, th_gt, True, 0.23, [], None, rng
            )
            val_writer.write(frame)
            oracle_rows.append(
                {
                    "split": "val",
                    "source_video": val_path.name,
                    "raw_frame_idx": i,
                    "timestamp_sec": round(t_sec, 4),
                    "gt_x_norm": round(x_gt, 6),
                    "gt_y_norm": round(y_gt, 6),
                    "gt_theta_deg": round(th_gt, 3),
                    "is_alive": True,
                }
            )
    finally:
        val_writer.release()

    # 3. test_deathmatch: 192 frames @ 8 fps = 24.0s (48 frames @ 2 fps)
    # Includes persistent enemy hotspots, periodic cone glare/attenuation, death blackout (frames 92..103),
    # and cross-map respawn at frame 104.
    dm_writer, dm_path = _open_video_writer(target_dir / "test_deathmatch", native_fps, (vid_w, vid_h))
    video_paths["test_dm"] = dm_path
    n_dm = 192
    try:
        for i in range(n_dm):
            t_sec = i / native_fps
            is_alive = not (92 <= i <= 103)
            if i < 92:
                u = i / 92.0
                x_gt = 0.22 + 0.46 * u
                y_gt = 0.24 + 0.14 * math.sin(2.0 * math.pi * u)
                th_gt = float(angular_diff_deg(25.0 + 110.0 * u, 0.0))
            else:
                u = max(0.0, (i - 104) / float(n_dm - 104))
                x_gt = 0.78 - 0.48 * u
                y_gt = 0.76 - 0.12 * math.sin(2.0 * math.pi * u)
                th_gt = float(angular_diff_deg(-155.0 + 95.0 * u, 0.0))

            # Persistent DM enemy hotspots + orbiting red markers
            enemies = [
                (0.46 + 0.02 * math.cos(0.1 * i), 0.28 + 0.02 * math.sin(0.1 * i)),
                (0.62 + 0.02 * math.sin(0.08 * i), 0.74 + 0.02 * math.cos(0.08 * i)),
                (0.30 + 0.04 * math.cos(0.2 * i), 0.72 + 0.03 * math.sin(0.2 * i)),
                (0.74, 0.30),
            ]

            # Every ~7th sampled interval, simulate transient view-cone attenuation + off-axis glare
            cone_alpha = 0.22
            clutter_spot: tuple[float, float] | None = None
            if is_alive and (i % 28 in {12, 13, 14, 15}):
                cone_alpha = 0.145
                off_rad = math.radians(th_gt + 42.0)
                clutter_spot = (
                    float(np.clip(x_gt + 0.075 * math.cos(off_rad), 0.05, 0.95)),
                    float(np.clip(y_gt + 0.075 * math.sin(off_rad), 0.05, 0.95)),
                )

            frame = _render_pov_scene_with_hud_trap(vid_w, vid_h, x_gt, y_gt, th_gt, True, rng)
            frame[my1:my2, mx1:mx2] = _overlay_minimap_entities(
                clean_mm_bg, x_gt, y_gt, th_gt, is_alive, cone_alpha, enemies, clutter_spot, rng
            )
            dm_writer.write(frame)
            oracle_rows.append(
                {
                    "split": "test_dm",
                    "source_video": dm_path.name,
                    "raw_frame_idx": i,
                    "timestamp_sec": round(t_sec, 4),
                    "gt_x_norm": round(x_gt, 6),
                    "gt_y_norm": round(y_gt, 6),
                    "gt_theta_deg": round(th_gt, 3),
                    "is_alive": is_alive,
                }
            )
    finally:
        dm_writer.release()

    oracle_df = pd.DataFrame(oracle_rows)
    oracle_csv = target_dir / "oracle_ground_truth.csv"
    oracle_df.to_csv(oracle_csv, index=False)

    return {
        "videos": video_paths,
        "oracle_csv": oracle_csv,
        "oracle_df": oracle_df,
        "clean_minimap_bg": clean_mm_bg,
    }


def evaluate_metadata_against_oracle(
    metadata_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
) -> dict[str, Any]:
    """Quantitatively evaluate extracted M1 metadata labels against exact synthetic oracle ground truth."""
    metrics: dict[str, Any] = {}
    for split_name in ("train", "val", "test_dm"):
        sub_meta = metadata_df[metadata_df["split"] == split_name].copy()
        sub_ora = oracle_df[oracle_df["split"] == split_name].copy()
        if sub_ora.empty:
            continue

        # Match each extracted frame to nearest oracle frame timestamp in the same source video
        alive_oracle_sampled = sub_ora[sub_ora["raw_frame_idx"] % 4 == 0]
        total_alive_expected = int(alive_oracle_sampled["is_alive"].sum())

        pos_errs: list[float] = []
        ang_errs: list[float] = []
        false_positives = 0

        for _, row in sub_meta.iterrows():
            v_ora = sub_ora[sub_ora["source_video"] == row["source_video"]]
            idx = int((v_ora["timestamp_sec"] - float(row["timestamp_sec"])).abs().idxmin())
            ora_row = v_ora.loc[idx]
            if not bool(ora_row["is_alive"]):
                false_positives += 1
                continue
            err_xy = math.hypot(
                float(row["x_norm"]) - float(ora_row["gt_x_norm"]),
                float(row["y_norm"]) - float(ora_row["gt_y_norm"]),
            )
            err_ang = abs(float(angular_diff_deg(float(row["theta_deg"]), float(ora_row["gt_theta_deg"]))))
            pos_errs.append(err_xy)
            ang_errs.append(err_ang)

        metrics[split_name] = {
            "extracted_frames": int(len(sub_meta)),
            "expected_alive_at_2fps": total_alive_expected,
            "false_alive_frames": false_positives,
            "pos_mae_norm": round(float(np.mean(pos_errs)), 5) if pos_errs else None,
            "pos_p95_norm": round(float(np.percentile(pos_errs, 95)), 5) if pos_errs else None,
            "ang_mae_deg": round(float(np.mean(ang_errs)), 3) if ang_errs else None,
            "ang_p95_deg": round(float(np.percentile(ang_errs, 95)), 3) if ang_errs else None,
        }
    return metrics
