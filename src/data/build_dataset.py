"""M1 Method B (Kinematic Refined): shared golden background + zero-phase SE(2) pose refinement packager."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import pandas as pd

from src.capture.extract_frames import iter_sampled_frames
from src.config import load_config, resolve_data_root
from src.data.hud_mask import prepare_pov_input
from src.data.inspect_dataset import inspect_packaged_dataset
from src.data.split_guard import discover_raw_split_videos, validate_split_videos
from src.minimap.extractor import estimate_video_background, iter_video_trajectory
from src.minimap.kinematic_smoother import (
    align_background_exposure,
    build_golden_reference_background,
    refine_pose_sequence,
)


def _encode_jpeg_bytes(img_bgr: Any, quality: int = 95) -> bytes:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("OpenCV JPEG encoding failed")
    return buf.tobytes()


def _encode_png_bytes(img_bgr: Any) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("OpenCV PNG encoding failed")
    return buf.tobytes()


def build_kinematic_refined_dataset(
    split_videos: Mapping[str, Sequence[str | Path]],
    out_zip_path: str | Path,
    config: dict[str, Any] | None = None,
    extract_fps: float | None = None,
    jpeg_quality: int = 95,
    share_golden_background: bool = True,
    max_interp_gap_frames: int = 2,
    max_frames_per_video: int | None = None,
) -> dict[str, Any]:
    """Package gameplay splits with cross-video golden background sharing & zero-phase SE(2) smoothing.

    Method B (Kinematic Refined):
      1. Reconstructs a clean Golden Reference Minimap Background from ``train`` custom-room videos
         and exposure-aligns it onto ``val`` / ``test_dm`` videos so Deathmatch enemy hotspots cannot
         contaminate static minimap background subtraction.
      2. Pass 1 extracts lightweight scalar pose sequences; ``refine_pose_sequence`` splits continuous
         tracklets, recovers brief 1-2 frame view-cone dropouts, removes Hampel spikes, and applies
         bidirectional zero-phase confidence-weighted smoothing on R^2 x S^1 (zero time lag).
      3. Pass 2 streams only accepted/recovered frames in O(1) image memory into ``dataset_v1.zip``.
    """
    cfg = config if config is not None else load_config()
    validated_splits = validate_split_videos(split_videos)
    fps = float(extract_fps if extract_fps is not None else cfg["recording"]["extract_fps"])
    expected_aspect = tuple(cfg["recording"].get("supported_aspect_ratio", [16, 9]))

    zip_target = Path(out_zip_path)
    zip_target.parent.mkdir(parents=True, exist_ok=True)

    golden_bg_bgr = None
    if share_golden_background and "train" in validated_splits:
        golden_bg_bgr = build_golden_reference_background(validated_splits["train"], config=cfg)

    metadata_rows: list[dict[str, Any]] = []
    split_stats: dict[str, dict[str, int]] = {}
    global_tracklet_offset = 0

    with zipfile.ZipFile(zip_target, mode="w", compression=zipfile.ZIP_STORED) as zf:
        if golden_bg_bgr is not None:
            zf.writestr("backgrounds/golden_reference_bg.png", _encode_png_bytes(golden_bg_bgr))

        for split_name, video_list in validated_splits.items():
            agg_stats = {
                "num_videos": len(video_list),
                "sampled_frames": 0,
                "kept_frames": 0,
                "recovered_frames": 0,
                "dropped_low_confidence": 0,
                "dropped_spike_outliers": 0,
                "num_tracklets": 0,
            }

            for video_path in video_list:
                v_stem = video_path.stem
                local_bg = estimate_video_background(video_path, config=cfg)
                if golden_bg_bgr is not None and golden_bg_bgr.shape == local_bg.shape:
                    effective_bg = (
                        golden_bg_bgr
                        if split_name == "train"
                        else align_background_exposure(golden_bg_bgr, local_bg)
                    )
                else:
                    effective_bg = local_bg

                zf.writestr(f"backgrounds/{split_name}_{v_stem}_bg.png", _encode_png_bytes(effective_bg))

                # Pass 1: Extract scalar pose sequence in O(1) image memory.
                raw_pose_rows: list[dict[str, Any]] = []
                for rec, pose in iter_video_trajectory(
                    video_path=video_path,
                    config=cfg,
                    background_bgr=effective_bg,
                    extract_fps=fps,
                    max_frames=max_frames_per_video,
                ):
                    raw_pose_rows.append(
                        {
                            "sample_idx": rec.sample_idx,
                            "raw_frame_idx": rec.raw_frame_idx,
                            "timestamp_sec": rec.timestamp_sec,
                            **pose.to_dict(),
                        }
                    )

                refined_rows, v_stats = refine_pose_sequence(
                    raw_pose_rows,
                    extract_fps=fps,
                    max_interp_gap_frames=max_interp_gap_frames,
                )
                for k in ("sampled_frames", "kept_frames", "recovered_frames", "dropped_low_confidence", "dropped_spike_outliers", "num_tracklets"):
                    agg_stats[k] += int(v_stats[k])

                refined_by_sample_idx = {int(r["sample_idx"]): r for r in refined_rows}

                # Pass 2: Stream accepted frames and encode 384x216 HUD-masked JPEGs directly to ZIP.
                for rec in iter_sampled_frames(
                    video_path,
                    extract_fps=fps,
                    expected_aspect=(int(expected_aspect[0]), int(expected_aspect[1])),
                    max_frames=max_frames_per_video,
                ):
                    ref_row = refined_by_sample_idx.get(rec.sample_idx)
                    if ref_row is None:
                        continue

                    pov_bgr = prepare_pov_input(rec.frame_bgr, cfg)
                    rel_img_path = f"images/{split_name}/{v_stem}_{rec.sample_idx:06d}.jpg"
                    zf.writestr(rel_img_path, _encode_jpeg_bytes(pov_bgr, quality=jpeg_quality))

                    frame_id = f"{split_name}_{v_stem}_{rec.sample_idx:06d}"
                    metadata_rows.append(
                        {
                            "frame_id": frame_id,
                            "image_path": rel_img_path,
                            "split": split_name,
                            "source_video": video_path.name,
                            "sample_idx": rec.sample_idx,
                            "raw_frame_idx": rec.raw_frame_idx,
                            "timestamp_sec": rec.timestamp_sec,
                            "tracklet_id": global_tracklet_offset + int(ref_row["tracklet_id"]),
                            "x_norm": ref_row["x_norm"],
                            "y_norm": ref_row["y_norm"],
                            "theta_rad": ref_row["theta_rad"],
                            "theta_deg": ref_row["theta_deg"],
                            "sin_theta": ref_row["sin_theta"],
                            "cos_theta": ref_row["cos_theta"],
                            "confidence": ref_row["confidence"],
                            "is_recovered": bool(ref_row["is_recovered"]),
                            "raw_x_norm": ref_row["raw_x_norm"],
                            "raw_y_norm": ref_row["raw_y_norm"],
                            "raw_theta_deg": ref_row["raw_theta_deg"],
                        }
                    )

                global_tracklet_offset += int(v_stats["num_tracklets"])

            split_stats[split_name] = agg_stats

        meta_df = pd.DataFrame(metadata_rows)
        zf.writestr("metadata.csv", meta_df.to_csv(index=False).encode("utf-8"))

        summary = {
            "method": "kinematic_refined",
            "share_golden_background": bool(golden_bg_bgr is not None),
            "zip_path": str(zip_target),
            "extract_fps": fps,
            "model_input_size": [int(cfg["model_input"]["width"]), int(cfg["model_input"]["height"])],
            "total_kept_frames": int(len(meta_df)),
            "splits": split_stats,
        }
        zf.writestr("dataset_summary.json", json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8"))

    meta_df.to_csv(zip_target.parent / "metadata.csv", index=False)
    with (zip_target.parent / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M1 (Method B — Kinematic Refined): golden-bg + zero-phase SE(2) smoothed dataset packager."
    )
    parser.add_argument("--train", type=Path, nargs="*", default=None, help="Train .mp4 video path(s).")
    parser.add_argument("--val", type=Path, nargs="*", default=None, help="Val .mp4 video path(s).")
    parser.add_argument("--test-dm", type=Path, nargs="*", default=None, help="Test Deathmatch .mp4 video path(s).")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Auto-discover videos from raw directory.")
    parser.add_argument("--out-zip", type=Path, default=None, help="Output path for dataset_v1.zip.")
    parser.add_argument("--config", type=Path, default=None, help="Optional config JSON path.")
    parser.add_argument("--fps", type=float, default=None, help="Override extract_fps.")
    parser.add_argument(
        "--no-golden-bg",
        action="store_true",
        help="Disable cross-video golden background sharing from train split.",
    )
    parser.add_argument("--no-inspect", action="store_true", help="Skip post-build coverage plots.")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    cfg = load_config(args.config)
    data_root = resolve_data_root(cfg)

    if args.train or args.val or args.test_dm:
        split_map: dict[str, list[Path]] = {}
        if args.train:
            split_map["train"] = list(args.train)
        if args.val:
            split_map["val"] = list(args.val)
        if args.test_dm:
            split_map["test_dm"] = list(args.test_dm)
    else:
        raw_dir = args.raw_dir or (data_root / "raw")
        split_map = discover_raw_split_videos(raw_dir)

    out_zip = args.out_zip or (data_root / "datasets" / "dataset_v1.zip")
    summary = build_kinematic_refined_dataset(
        split_videos=split_map,
        out_zip_path=out_zip,
        config=cfg,
        extract_fps=args.fps,
        share_golden_background=not args.no_golden_bg,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not args.no_inspect and summary["total_kept_frames"] > 0:
        inspect_dir = data_root / "outputs" / "m1_inspect"
        inspect_packaged_dataset(out_zip, out_dir=inspect_dir, config_path=args.config)
        print(f"Coverage audit plots written to: {inspect_dir}")


if __name__ == "__main__":
    main()
