"""Unit tests for M1 Method B (Kinematic Refined): golden bg, zero-phase SE(2) smoother, and ZIP packaging."""

from __future__ import annotations

import io
import math
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.capture.synth_benchmark import (
    evaluate_metadata_against_oracle,
    generate_synthetic_benchmark,
)
from src.data.build_dataset import build_kinematic_refined_dataset
from src.data.inspect_dataset import inspect_packaged_dataset
from src.data.split_guard import discover_raw_split_videos
from src.minimap.extractor import angular_diff_deg
from src.minimap.kinematic_smoother import refine_pose_sequence


class TestKinematicSmootherMath(unittest.TestCase):
    def test_zero_phase_s1_smoothing_handles_180_wrap_and_recovers_cone_dropout(self) -> None:
        # Simulate trajectory crossing the +180/-180 branch cut with a 1-frame cone dropout & 1-frame spike
        gt_angles = [172.0, 176.0, 180.0, -176.0, -172.0, -168.0, -164.0]
        raw_rows = []
        for idx, gt_deg in enumerate(gt_angles):
            noisy_deg = gt_deg + (16.0 if idx == 4 else 0.0)
            rad = math.radians(noisy_deg)
            is_dropout = idx == 2
            is_pos_spike = idx == 5
            x_val = 0.30 + 0.02 * idx + (0.38 if is_pos_spike else 0.0)
            raw_rows.append(
                {
                    "sample_idx": idx,
                    "raw_frame_idx": idx * 4,
                    "timestamp_sec": idx * 0.5,
                    "x_norm": x_val,
                    "y_norm": 0.40,
                    "theta_rad": rad,
                    "theta_deg": math.degrees(rad),
                    "sin_theta": math.sin(rad),
                    "cos_theta": math.cos(rad),
                    "confidence": 0.21 if is_dropout else 0.78,
                    "icon_conf": 0.82,
                    "cone_conf": 0.12 if (is_dropout or idx == 4) else 0.80,
                    "is_valid": not is_dropout,
                }
            )

        refined, stats = refine_pose_sequence(raw_rows, extract_fps=2.0)
        self.assertEqual(stats["recovered_frames"], 1)
        self.assertEqual(stats["dropped_spike_outliers"], 1)
        # Recovered frame idx=2 should be near +/-180 deg (not averaged to 0 deg!)
        rec_frame = next(r for r in refined if r["sample_idx"] == 2)
        self.assertTrue(rec_frame["is_recovered"])
        self.assertLess(abs(float(angular_diff_deg(rec_frame["theta_deg"], 180.0))), 5.0)
        # Low-cone-conf glare frame idx=4 (+16 deg raw bias) should be pulled back < 5 deg error
        glare_frame = next(r for r in refined if r["sample_idx"] == 4)
        self.assertLess(abs(float(angular_diff_deg(glare_frame["theta_deg"], -172.0))), 5.0)
        # Every output vector must stay on the unit circle S^1
        for r in refined:
            self.assertAlmostEqual(math.hypot(r["sin_theta"], r["cos_theta"]), 1.0, places=4)


class TestM1KinematicRefinedPipeline(unittest.TestCase):
    def test_end_to_end_kinematic_refined_packaging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            bench = generate_synthetic_benchmark(raw_dir, native_fps=8.0)
            discovered = discover_raw_split_videos(raw_dir)

            out_zip = tmp_dir / "datasets" / "dataset_v1.zip"
            summary = build_kinematic_refined_dataset(
                split_videos=discovered,
                out_zip_path=out_zip,
                extract_fps=2.0,
                share_golden_background=True,
            )
            self.assertEqual(summary["method"], "kinematic_refined")
            self.assertTrue(summary["share_golden_background"])
            self.assertGreaterEqual(summary["splits"]["test_dm"]["num_tracklets"], 2)

            with zipfile.ZipFile(out_zip, "r") as zf:
                self.assertIn("backgrounds/golden_reference_bg.png", zf.namelist())
                meta_df = pd.read_csv(io.BytesIO(zf.read("metadata.csv")))

            oracle_eval = evaluate_metadata_against_oracle(meta_df, bench["oracle_df"])
            self.assertEqual(oracle_eval["test_dm"]["false_alive_frames"], 0)
            self.assertLess(oracle_eval["test_dm"]["pos_mae_norm"], 0.015)

            report = inspect_packaged_dataset(out_zip, out_dir=tmp_dir / "inspect")
            self.assertTrue(report["hud_leakage_free"])


if __name__ == "__main__":
    unittest.main()
