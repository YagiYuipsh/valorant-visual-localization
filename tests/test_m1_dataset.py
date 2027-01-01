"""Unit tests for M1 Method A (Direct Stream) anti-leakage guard, ZIP packaging, and coverage audit."""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from src.capture.synth_benchmark import (
    evaluate_metadata_against_oracle,
    generate_synthetic_benchmark,
)
from src.data.build_dataset import build_direct_stream_dataset
from src.data.inspect_dataset import inspect_packaged_dataset
from src.data.split_guard import discover_raw_split_videos, validate_split_videos


class TestM1SplitGuard(unittest.TestCase):
    def test_rejects_same_video_path_across_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            v1 = Path(tmp) / "clip.mp4"
            v1.write_bytes(b"fake_video_bytes_12345")
            with self.assertRaises(ValueError):
                validate_split_videos({"train": [v1], "val": [v1]})

    def test_rejects_copied_video_with_different_filename_across_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            v_train = Path(tmp) / "train_roam.mp4"
            v_val_copy = Path(tmp) / "val_roam.mp4"
            v_train.write_bytes(b"identical_content_" * 512)
            shutil.copyfile(v_train, v_val_copy)
            with self.assertRaises(ValueError):
                validate_split_videos({"train": [v_train], "val": [v_val_copy]})


class TestM1DirectStreamPipeline(unittest.TestCase):
    def test_end_to_end_direct_stream_packaging_and_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            bench = generate_synthetic_benchmark(raw_dir, native_fps=8.0)
            discovered = discover_raw_split_videos(raw_dir)
            self.assertEqual(set(discovered.keys()), {"train", "val", "test_dm"})

            out_zip = tmp_dir / "datasets" / "dataset_v1.zip"
            summary = build_direct_stream_dataset(
                split_videos=discovered,
                out_zip_path=out_zip,
                extract_fps=2.0,
            )
            self.assertEqual(summary["method"], "direct_stream")
            self.assertTrue(out_zip.is_file())
            self.assertGreater(summary["total_kept_frames"], 80)
            # Death blackout frames in test_dm must be dropped automatically
            self.assertGreaterEqual(summary["splits"]["test_dm"]["dropped_low_confidence"], 2)

            with zipfile.ZipFile(out_zip, "r") as zf:
                meta_df = pd.read_csv(io.BytesIO(zf.read("metadata.csv")))

            oracle_eval = evaluate_metadata_against_oracle(meta_df, bench["oracle_df"])
            self.assertEqual(oracle_eval["test_dm"]["false_alive_frames"], 0)
            self.assertLess(oracle_eval["train"]["pos_mae_norm"], 0.015)
            self.assertLess(oracle_eval["train"]["ang_mae_deg"], 5.5)

            inspect_dir = tmp_dir / "inspect"
            report = inspect_packaged_dataset(out_zip, out_dir=inspect_dir)
            self.assertTrue(report["hud_leakage_free"])
            for plot_name in (
                "coverage_heatmap.png",
                "heading_distribution.png",
                "masked_samples_grid.png",
                "inspection_report.json",
            ):
                self.assertTrue((inspect_dir / plot_name).is_file(), f"Missing {plot_name}")


if __name__ == "__main__":
    unittest.main()
