"""Basic unit tests for repository config and cross-device path helpers."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

from src.config import PROJECT_ROOT, load_config, norm_box_to_pixels, resolve_data_root


class TestConfig(unittest.TestCase):
    def test_load_default_split_config(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg["map_name"], "split")
        self.assertEqual(cfg["model_input"]["width"], 384)
        self.assertEqual(cfg["model_input"]["height"], 216)
        self.assertGreaterEqual(len(cfg["hud_masks_norm"]["boxes"]), 1)

    def test_norm_box_to_pixels_1080p(self) -> None:
        px = norm_box_to_pixels([0.0, 0.0, 0.25, 0.40], 1920, 1080)
        self.assertEqual(px, (0, 0, 480, 432))

    def test_norm_box_rejects_degenerate_box(self) -> None:
        with self.assertRaises(ValueError):
            norm_box_to_pixels([0.5, 0.5, 0.5, 0.8], 1920, 1080)

    def test_resolve_data_root_env_override(self) -> None:
        with mock.patch.dict(os.environ, {"VAL_LOC_DATA_ROOT": "/tmp/val_data"}):
            self.assertEqual(resolve_data_root(), Path("/tmp/val_data"))

    def test_resolve_data_root_local_fallback(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VAL_LOC_DATA_ROOT", None)
            with mock.patch.object(Path, "exists", return_value=False):
                self.assertEqual(resolve_data_root(), PROJECT_ROOT / "data")


if __name__ == "__main__":
    unittest.main()
