"""Unit tests for HUD masking, synthetic minimap (x, y, theta) extraction, and M0 verification."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.config import load_config, norm_box_to_pixels
from src.data.hud_mask import apply_hud_masks, prepare_pov_input
from src.minimap.extractor import (
    _BoundedAuditSampler,
    angular_diff_deg,
    build_median_background,
    extract_minimap_pose,
    extract_video_trajectory,
)
from src.minimap.verify import compute_trajectory_summary, run_m0_verification


def _make_synthetic_minimap_bg(width: int = 320, height: int = 340) -> np.ndarray:
    """Create a textured static minimap background with corridors, site lines, and white callout bars."""
    bg = np.full((height, width, 3), 34, dtype=np.uint8)
    # Gray playable corridors
    cv2.rectangle(bg, (40, 40), (280, 300), (88, 92, 96), thickness=-1)
    cv2.rectangle(bg, (110, 95), (205, 215), (42, 44, 48), thickness=-1)
    # Site boundary accent lines
    cv2.rectangle(bg, (55, 55), (105, 110), (70, 175, 220), thickness=2)
    # Simulated bright white callout label bar on map
    cv2.rectangle(bg, (195, 145), (255, 155), (215, 215, 215), thickness=-1)
    return bg


def _render_player_on_minimap(
    bg_bgr: np.ndarray,
    x_norm: float,
    y_norm: float,
    theta_deg: float,
    cone_half_deg: float = 38.0,
    cone_alpha: float = 0.24,
    draw_cone: bool = True,
    red_enemies: list[tuple[float, float]] | None = None,
    isotropic_flash: bool = False,
) -> np.ndarray:
    """Overlay a synthetic VALORANT-like translucent view cone, opaque player dot, and optional red enemies."""
    img = bg_bgr.copy()
    h, w = img.shape[:2]
    min_dim = min(h, w)
    cx = int(round(x_norm * w))
    cy = int(round(y_norm * h))

    if draw_cone:
        cone_layer = img.copy()
        cone_radius = int(round(0.13 * min_dim))
        cv2.ellipse(
            cone_layer,
            (cx, cy),
            (cone_radius, cone_radius),
            0.0,
            theta_deg - cone_half_deg,
            theta_deg + cone_half_deg,
            (245, 250, 225),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        cv2.addWeighted(cone_layer, cone_alpha, img, 1.0 - cone_alpha, 0.0, dst=img)

    if isotropic_flash:
        flash_layer = img.copy()
        cv2.circle(flash_layer, (cx, cy), int(round(0.11 * min_dim)), (240, 240, 240), thickness=-1)
        cv2.addWeighted(flash_layer, 0.25, img, 0.75, 0.0, dst=img)

    if red_enemies:
        for ex, ey in red_enemies:
            epx = int(round(ex * w))
            epy = int(round(ey * h))
            cv2.circle(img, (epx, epy), max(4, int(round(0.015 * min_dim))), (35, 40, 240), thickness=-1)

    icon_r = max(4, int(round(0.013 * min_dim)))
    cv2.circle(img, (cx, cy), icon_r + 1, (20, 25, 25), thickness=1, lineType=cv2.LINE_AA)
    cv2.circle(img, (cx, cy), icon_r, (150, 248, 255), thickness=-1, lineType=cv2.LINE_AA)
    return img


class TestHudMasking(unittest.TestCase):
    def test_apply_hud_masks_zeros_configured_boxes(self) -> None:
        cfg = load_config()
        frame = np.full((1080, 1920, 3), 210, dtype=np.uint8)
        masked = apply_hud_masks(frame, cfg["hud_masks_norm"]["boxes"])

        for box in cfg["hud_masks_norm"]["boxes"]:
            x1, y1, x2, y2 = norm_box_to_pixels(box, 1920, 1080)
            self.assertEqual(int(np.max(masked[y1:y2, x1:x2])), 0)

        # Center crosshair region must remain unmasked
        self.assertEqual(int(masked[540, 960, 0]), 210)

    def test_prepare_pov_input_preserves_16_9_shape_on_1440p(self) -> None:
        cfg = load_config()
        frame_2k = np.full((1440, 2560, 3), 180, dtype=np.uint8)
        out = prepare_pov_input(frame_2k, cfg)
        self.assertEqual(out.shape, (216, 384, 3))
        self.assertEqual(out.dtype, np.uint8)
        # Top-left masked corner must remain black after INTER_AREA downsampling
        self.assertEqual(int(np.max(out[:60, :70])), 0)


class TestMinimapExtractor(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.params = self.cfg["minimap_extraction"]
        self.bg = _make_synthetic_minimap_bg(320, 340)

    def test_temporal_median_recovers_clean_background(self) -> None:
        crops: list[np.ndarray] = []
        for i in range(24):
            angle_rad = (2.0 * math.pi * i) / 24.0
            x = 0.5 + 0.30 * math.cos(angle_rad)
            y = 0.5 + 0.30 * math.sin(angle_rad)
            deg = math.degrees(angle_rad)
            crops.append(_render_player_on_minimap(self.bg, x, y, deg))

        recovered = build_median_background(crops)
        mean_abs_err = float(np.mean(np.abs(recovered.astype(np.float32) - self.bg.astype(np.float32))))
        self.assertLess(mean_abs_err, 1.0)

    def test_pose_accuracy_across_eight_directions(self) -> None:
        test_cases = [
            (0.26, 0.28, 0.0),
            (0.72, 0.26, 45.0),
            (0.75, 0.46, 90.0),
            (0.68, 0.76, 135.0),
            (0.50, 0.78, 180.0),
            (0.25, 0.74, -135.0),
            (0.24, 0.52, -90.0),
            (0.66, 0.44, -45.0),  # directly adjacent to bright white callout bar
        ]
        for gt_x, gt_y, gt_deg in test_cases:
            with self.subTest(gt_x=gt_x, gt_y=gt_y, gt_deg=gt_deg):
                crop = _render_player_on_minimap(self.bg, gt_x, gt_y, gt_deg)
                pose = extract_minimap_pose(crop, self.bg, params=self.params)
                self.assertTrue(pose.is_valid, f"Expected valid pose, got conf={pose.confidence}")
                self.assertLess(abs(pose.x_norm - gt_x), 0.012)
                self.assertLess(abs(pose.y_norm - gt_y), 0.012)
                ang_err = abs(float(angular_diff_deg(pose.theta_deg, gt_deg)))
                self.assertLess(ang_err, 4.5)
                unit_norm = math.hypot(pose.sin_theta, pose.cos_theta)
                self.assertAlmostEqual(unit_norm, 1.0, places=4)

    def test_red_enemy_markers_ignored_in_deathmatch_conditions(self) -> None:
        gt_x, gt_y, gt_deg = 0.45, 0.32, 30.0
        # Place one red enemy inside the view-cone annulus off-axis and another elsewhere
        enemies = [(0.45, 0.41), (0.74, 0.70)]
        crop = _render_player_on_minimap(self.bg, gt_x, gt_y, gt_deg, red_enemies=enemies)
        pose = extract_minimap_pose(crop, self.bg, params=self.params)

        self.assertTrue(pose.is_valid)
        self.assertLess(abs(pose.x_norm - gt_x), 0.012)
        self.assertLess(abs(pose.y_norm - gt_y), 0.012)
        self.assertLess(abs(float(angular_diff_deg(pose.theta_deg, gt_deg))), 5.0)

    def test_rejects_empty_and_isotropic_no_cone_frames(self) -> None:
        pose_empty = extract_minimap_pose(self.bg.copy(), self.bg, params=self.params)
        self.assertFalse(pose_empty.is_valid)

        iso_crop = _render_player_on_minimap(
            self.bg, 0.50, 0.50, 0.0, draw_cone=False, isotropic_flash=True
        )
        pose_iso = extract_minimap_pose(iso_crop, self.bg, params=self.params)
        self.assertFalse(pose_iso.is_valid)


class TestM0EndToEndPipeline(unittest.TestCase):
    def test_run_m0_verification_on_synthetic_video(self) -> None:
        cfg = load_config()
        vid_w, vid_h = 1280, 720
        mx1, my1, mx2, my2 = norm_box_to_pixels(cfg["minimap_crop_norm"]["box"], vid_w, vid_h)
        mm_bg = _make_synthetic_minimap_bg(mx2 - mx1, my2 - my1)

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            video_path = tmp_dir / "synthetic_split_probe.avi"
            out_dir = tmp_dir / "m0_audit"

            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(video_path), fourcc, 8.0, (vid_w, vid_h))
            self.assertTrue(writer.isOpened(), "OpenCV MJPG VideoWriter failed to open")

            try:
                total_frames = 64  # 8.0 seconds @ 8 fps (~realistic roam speed)
                for idx in range(total_frames):
                    frame = np.full((vid_h, vid_w, 3), 90, dtype=np.uint8)
                    # Add simple 3D-like background gradient in POV center
                    frame[200:600, 350:1100, 0] = 140
                    ang_rad = (2.0 * math.pi * idx) / total_frames
                    x_n = 0.50 + 0.28 * math.cos(ang_rad)
                    y_n = 0.50 + 0.28 * math.sin(ang_rad)
                    th_deg = math.degrees(ang_rad + 0.5 * math.pi)
                    mm_crop = _render_player_on_minimap(mm_bg, x_n, y_n, th_deg)
                    frame[my1:my2, mx1:mx2] = mm_crop
                    writer.write(frame)
            finally:
                writer.release()

            summary = run_m0_verification(
                video_path=video_path,
                out_dir=out_dir,
                extract_fps=2.0,
            )

            self.assertEqual(summary["status"], "PASS")
            self.assertGreaterEqual(summary["valid_ratio"], 0.90)
            for expected_file in (
                "trajectory.csv",
                "summary.json",
                "clean_minimap_bg.png",
                "roi_hud_calibration.png",
                "trajectory_overlay.png",
                "timeseries_diagnostics.png",
                "sample_frames_audit.png",
            ):
                fpath = out_dir / expected_file
                self.assertTrue(fpath.exists(), f"Missing expected M0 output: {expected_file}")
                self.assertGreater(fpath.stat().st_size, 0)

    def test_bounded_audit_sampler_caps_memory_across_long_stream(self) -> None:
        sampler = _BoundedAuditSampler(max_samples=6)
        zero_sampler = _BoundedAuditSampler(max_samples=0)
        dummy_frame = np.zeros((16, 16, 3), dtype=np.uint8)
        rows = [{"sample_idx": i} for i in range(2000)]

        peak_buffered = 0
        for i in range(2000):
            sampler.observe(i, dummy_frame)
            zero_sampler.observe(i, dummy_frame)
            peak_buffered = max(peak_buffered, sampler.buffered_count)
            self.assertEqual(zero_sampler.buffered_count, 0)

        # Memory invariant: never exceed 2 * max_samples + 1 frames regardless of stream length
        self.assertLessEqual(peak_buffered, 13)
        self.assertEqual(zero_sampler.finalize(rows), [])

        picked = sampler.finalize(rows)
        self.assertEqual(len(picked), 6)
        picked_indices = [r["sample_idx"] for r, _ in picked]
        self.assertEqual(picked_indices[0], 0)
        self.assertEqual(picked_indices[-1], 1999)
        self.assertEqual(picked_indices, sorted(set(picked_indices)))

    def test_respawn_after_invalid_gap_resets_prior_and_contiguous_summary(self) -> None:
        cfg = load_config()
        vid_w, vid_h = 1280, 720
        mx1, my1, mx2, my2 = norm_box_to_pixels(cfg["minimap_crop_norm"]["box"], vid_w, vid_h)
        mm_bg = _make_synthetic_minimap_bg(mx2 - mx1, my2 - my1)

        with tempfile.TemporaryDirectory() as tmp_str:
            video_path = Path(tmp_str) / "respawn_gap.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(video_path), fourcc, 4.0, (vid_w, vid_h))
            self.assertTrue(writer.isOpened())

            try:
                # 40 frames @ 4 fps (10s), sampled @ 2 fps -> 20 frames:
                # sampled frames 0..8 near (0.25, 0.30), 9..10 blackout (invalid), 11..19 respawned near (0.75, 0.74)
                for raw_i in range(40):
                    frame = np.full((vid_h, vid_w, 3), 85, dtype=np.uint8)
                    if 18 <= raw_i <= 21:
                        # Blackout / death screen: minimap shows static background without player
                        frame[my1:my2, mx1:mx2] = mm_bg
                    elif raw_i < 18:
                        x_n = 0.24 + 0.004 * raw_i
                        mm_crop = _render_player_on_minimap(mm_bg, x_n, 0.30, 0.0)
                        frame[my1:my2, mx1:mx2] = mm_crop
                    else:
                        x_n = 0.72 + 0.003 * (raw_i - 22)
                        mm_crop = _render_player_on_minimap(mm_bg, x_n, 0.74, -90.0)
                        frame[my1:my2, mx1:mx2] = mm_crop
                    writer.write(frame)
            finally:
                writer.release()

            df, _, audit_list = extract_video_trajectory(
                video_path=video_path,
                config=cfg,
                extract_fps=2.0,
                audit_samples=0,
                background_bgr=mm_bg,
            )
            self.assertEqual(audit_list, [])
            # Invalid blackout frames must be flagged invalid
            self.assertFalse(bool(df.iloc[9]["is_valid"]))
            # Post-respawn frames must snap cleanly to (0.72+, 0.74) without getting stuck near 0.30
            post_valid = df.iloc[12:]
            self.assertTrue(bool(post_valid["is_valid"].all()))
            self.assertLess(abs(float(post_valid.iloc[0]["y_norm"]) - 0.74), 0.02)

            summary = compute_trajectory_summary(df)
            # Contiguous valid step metric must exclude the cross-map jump across the invalid gap
            self.assertLess(summary["p95_pos_step_norm"], 0.05)


if __name__ == "__main__":
    unittest.main()
