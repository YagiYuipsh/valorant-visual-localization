"""Unit tests for M1 Method C (Balanced Temporal): stationary dedup, 3D balancing weights, and causal context."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.capture.synth_benchmark import generate_synthetic_benchmark
from src.data.build_dataset import build_balanced_temporal_dataset
from src.data.inspect_dataset import inspect_packaged_dataset
from src.data.split_guard import discover_raw_split_videos


class TestM1BalancedTemporalPipeline(unittest.TestCase):
    def test_stationary_dedup_inverse_density_weights_and_causal_context_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            generate_synthetic_benchmark(raw_dir, native_fps=8.0)
            discovered = discover_raw_split_videos(raw_dir)

            out_zip = tmp_dir / "datasets" / "dataset_v1.zip"
            summary = build_balanced_temporal_dataset(
                split_videos=discovered,
                out_zip_path=out_zip,
                extract_fps=2.0,
                dedup_train=True,
            )
            self.assertEqual(summary["method"], "balanced_temporal")
            # Train split has a 6s stationary pause -> must drop redundant stationary frames
            self.assertGreaterEqual(summary["splits"]["train"]["dropped_stationary"], 6)
            # Val and test_dm evaluation splits must NEVER be deduplicated
            self.assertEqual(summary["splits"]["val"]["dropped_stationary"], 0)
            self.assertEqual(summary["splits"]["test_dm"]["dropped_stationary"], 0)

            with zipfile.ZipFile(out_zip, "r") as zf:
                archive_members = set(zf.namelist())
                meta_df = pd.read_csv(io.BytesIO(zf.read("metadata.csv")))

            # 1. Every causal context image pointer must exist in dataset_v1.zip and stay within same tracklet
            path_to_tracklet = dict(zip(meta_df["image_path"], meta_df["tracklet_id"]))
            for _, row in meta_df.iterrows():
                for col in ("image_path", "ctx_prev1_path", "ctx_prev2_path"):
                    self.assertIn(row[col], archive_members, f"Missing {col}={row[col]} in zip")
                    self.assertEqual(
                        path_to_tracklet[row[col]],
                        row["tracklet_id"],
                        "Causal temporal context must never cross a death/respawn tracklet boundary!",
                    )

            # 2. Train sample_weight must average 1.0 and strictly improve joint distribution uniformity
            train_sub = meta_df[meta_df["split"] == "train"]
            self.assertAlmostEqual(float(train_sub["sample_weight"].mean()), 1.0, places=3)
            val_sub = meta_df[meta_df["split"] == "val"]
            self.assertTrue(np.allclose(val_sub["sample_weight"].to_numpy(), 1.0))

            report = inspect_packaged_dataset(out_zip, out_dir=tmp_dir / "inspect")
            self.assertTrue(report["hud_leakage_free"])
            tr_rep = report["splits"]["train"]
            self.assertGreater(
                tr_rep["within_visited_joint_uniformity_weighted"],
                tr_rep["within_visited_joint_uniformity_raw"],
            )


if __name__ == "__main__":
    unittest.main()
