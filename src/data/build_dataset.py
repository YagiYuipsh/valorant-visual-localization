"""M1 Method C (Balanced Temporal): stationary dedup + 3D spatial-angular balancing + causal context packager."""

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
from src.data.balancing import (
    attach_causal_temporal_context,
    compute_spatial_angular_weights,
    segment_and_deduplicate_poses,
)
from src.data.hud_mask import prepare_pov_input
from src.data.inspect_dataset import compute_coverage_report, inspect_packaged_dataset
from src.data.split_guard import discover_raw_split_videos, validate_split_videos
from src.minimap.extractor import estimate_video_background, iter_video_trajectory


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


def build_balanced_temporal_dataset(
    split_videos: Mapping[str, Sequence[str | Path]],
    out_zip_path: str | Path,
    config: dict[str, Any] | None = None,
    extract_fps: float | None = None,
    jpeg_quality: int = 95,
    dedup_train: bool = True,
    grid_size: int = 10,
    angle_bins: int = 8,
    max_frames_per_video: int | None = None,
) -> dict[str, Any]:
    """Package gameplay splits with stationary deduplication, 3D inverse-density weights, and causal context.

    Method C (Balanced Temporal):
      1. Deduplicates redundant stationary wall-staring frames on ``train`` only (preserving ``val`` and
         ``test_dm`` unaltered for unbiased evaluation).
      2. Segments continuous motion ``tracklet_id``s (never crossing death/respawn cuts) and attaches
         zero-overhead causal context pointers ``[ctx_prev2_path, ctx_prev1_path, image_path]`` so the
         same ``dataset_v1.zip`` supports both single-frame and 3-frame temporal localization models.
      3. Computes joint 3D ``(x, y, theta)`` inverse-density ``sample_weight``s for PyTorch
         ``WeightedRandomSampler`` to mitigate main-corridor oversampling.
    """
    cfg = config if config is not None else load_config()
    validated_splits = validate_split_videos(split_videos)
    fps = float(extract_fps if extract_fps is not None else cfg["recording"]["extract_fps"])
    expected_aspect = tuple(cfg["recording"].get("supported_aspect_ratio", [16, 9]))

    zip_target = Path(out_zip_path)
    zip_target.parent.mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict[str, Any]] = []
    split_stats: dict[str, dict[str, int]] = {}
    global_tracklet_offset = 0

    with zipfile.ZipFile(zip_target, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for split_name, video_list in validated_splits.items():
            agg_stats = {
                "num_videos": len(video_list),
                "sampled_frames": 0,
                "kept_frames": 0,
                "dropped_low_confidence": 0,
                "dropped_speed_spike": 0,
                "dropped_stationary": 0,
                "num_tracklets": 0,
            }

            for video_path in video_list:
                v_stem = video_path.stem
                bg_bgr = estimate_video_background(video_path, config=cfg)
                zf.writestr(f"backgrounds/{split_name}_{v_stem}_bg.png", _encode_png_bytes(bg_bgr))

                raw_pose_rows: list[dict[str, Any]] = []
                for rec, pose in iter_video_trajectory(
                    video_path=video_path,
                    config=cfg,
                    background_bgr=bg_bgr,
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

                kept_rows, v_stats = segment_and_deduplicate_poses(
                    raw_pose_rows,
                    split_name=split_name,
                    extract_fps=fps,
                    dedup_train=dedup_train,
                )
                for k in (
                    "sampled_frames",
                    "kept_frames",
                    "dropped_low_confidence",
                    "dropped_speed_spike",
                    "dropped_stationary",
                    "num_tracklets",
                ):
                    agg_stats[k] += int(v_stats[k])

                ctx_rows = attach_causal_temporal_context(
                    kept_rows,
                    video_stem=v_stem,
                    split_name=split_name,
                    tracklet_offset=global_tracklet_offset,
                )
                global_tracklet_offset += int(v_stats["num_tracklets"])

                ctx_by_sample_idx = {int(r["sample_idx"]): r for r in ctx_rows}

                for rec in iter_sampled_frames(
                    video_path,
                    extract_fps=fps,
                    expected_aspect=(int(expected_aspect[0]), int(expected_aspect[1])),
                    max_frames=max_frames_per_video,
                ):
                    row_info = ctx_by_sample_idx.get(rec.sample_idx)
                    if row_info is None:
                        continue

                    pov_bgr = prepare_pov_input(rec.frame_bgr, cfg)
                    rel_img_path = str(row_info["image_path"])
                    zf.writestr(rel_img_path, _encode_jpeg_bytes(pov_bgr, quality=jpeg_quality))

                    metadata_rows.append(
                        {
                            "frame_id": row_info["frame_id"],
                            "image_path": rel_img_path,
                            "split": split_name,
                            "source_video": video_path.name,
                            "sample_idx": rec.sample_idx,
                            "raw_frame_idx": rec.raw_frame_idx,
                            "timestamp_sec": rec.timestamp_sec,
                            "tracklet_id": row_info["global_tracklet_id"],
                            "tracklet_step": row_info["tracklet_step"],
                            "ctx_prev1_path": row_info["ctx_prev1_path"],
                            "ctx_prev2_path": row_info["ctx_prev2_path"],
                            "ctx_dt1_sec": row_info["ctx_dt1_sec"],
                            "ctx_dt2_sec": row_info["ctx_dt2_sec"],
                            "x_norm": row_info["x_norm"],
                            "y_norm": row_info["y_norm"],
                            "theta_rad": row_info["theta_rad"],
                            "theta_deg": row_info["theta_deg"],
                            "sin_theta": row_info["sin_theta"],
                            "cos_theta": row_info["cos_theta"],
                            "confidence": row_info["confidence"],
                        }
                    )

            split_stats[split_name] = agg_stats

        meta_df = compute_spatial_angular_weights(
            pd.DataFrame(metadata_rows),
            grid_size=grid_size,
            angle_bins=angle_bins,
        )
        zf.writestr("metadata.csv", meta_df.to_csv(index=False).encode("utf-8"))

        cov_summary = compute_coverage_report(meta_df, grid_size=grid_size, angle_bins=12)
        summary = {
            "method": "balanced_temporal",
            "dedup_train": dedup_train,
            "balance_grid": [grid_size, grid_size, angle_bins],
            "zip_path": str(zip_target),
            "extract_fps": fps,
            "model_input_size": [int(cfg["model_input"]["width"]), int(cfg["model_input"]["height"])],
            "total_kept_frames": int(len(meta_df)),
            "splits": split_stats,
            "distribution_balance": cov_summary.get("splits", {}),
        }
        zf.writestr("dataset_summary.json", json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8"))

    meta_df.to_csv(zip_target.parent / "metadata.csv", index=False)
    with (zip_target.parent / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M1 (Method C — Balanced Temporal): stationary-dedup + 3D balanced + temporal-context packager."
    )
    parser.add_argument("--train", type=Path, nargs="*", default=None, help="Train .mp4 video path(s).")
    parser.add_argument("--val", type=Path, nargs="*", default=None, help="Val .mp4 video path(s).")
    parser.add_argument("--test-dm", type=Path, nargs="*", default=None, help="Test Deathmatch .mp4 video path(s).")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Auto-discover videos from raw directory.")
    parser.add_argument("--out-zip", type=Path, default=None, help="Output path for dataset_v1.zip.")
    parser.add_argument("--config", type=Path, default=None, help="Optional config JSON path.")
    parser.add_argument("--fps", type=float, default=None, help="Override extract_fps.")
    parser.add_argument("--no-dedup", action="store_true", help="Disable stationary train frame deduplication.")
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
    summary = build_balanced_temporal_dataset(
        split_videos=split_map,
        out_zip_path=out_zip,
        config=cfg,
        extract_fps=args.fps,
        dedup_train=not args.no_dedup,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not args.no_inspect and summary["total_kept_frames"] > 0:
        inspect_dir = data_root / "outputs" / "m1_inspect"
        inspect_packaged_dataset(out_zip, out_dir=inspect_dir, config_path=args.config)
        print(f"Coverage audit plots written to: {inspect_dir}")


if __name__ == "__main__":
    main()
