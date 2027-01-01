"""M1 Method A (Direct Stream): single-pass frame-wise extraction & in-memory dataset_v1.zip packager."""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import pandas as pd

from src.config import load_config, resolve_data_root
from src.data.hud_mask import prepare_pov_input
from src.data.inspect_dataset import inspect_packaged_dataset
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


def build_direct_stream_dataset(
    split_videos: Mapping[str, Sequence[str | Path]],
    out_zip_path: str | Path,
    config: dict[str, Any] | None = None,
    extract_fps: float | None = None,
    jpeg_quality: int = 95,
    max_speed_norm_per_sec: float = 0.55,
    max_frames_per_video: int | None = None,
) -> dict[str, Any]:
    """Package gameplay splits directly into ``dataset_v1.zip`` + ``metadata.csv`` in O(1) image memory.

    Method A (Direct Stream Baseline):
      - Strictly enforces video-level split isolation via canonical path & SHA-256 content fingerprint.
      - Estimates per-video static minimap background independently.
      - Streams frames one-by-one, rejecting ``is_valid=False`` frames and single-step velocity glitches,
        applies HUD blackout masks + 384x216 resizing, and writes compressed JPEG bytes directly to ZIP.
    """
    cfg = config if config is not None else load_config()
    validated_splits = validate_split_videos(split_videos)
    fps = float(extract_fps if extract_fps is not None else cfg["recording"]["extract_fps"])
    contiguous_dt_cap = 1.6 / max(fps, 1e-3)

    zip_target = Path(out_zip_path)
    zip_target.parent.mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict[str, Any]] = []
    split_stats: dict[str, dict[str, int]] = {}

    with zipfile.ZipFile(zip_target, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for split_name, video_list in validated_splits.items():
            sampled_total = 0
            kept_total = 0
            dropped_low_conf = 0
            dropped_speed_spike = 0

            for video_path in video_list:
                v_stem = video_path.stem
                bg_bgr = estimate_video_background(video_path, config=cfg)
                zf.writestr(f"backgrounds/{split_name}_{v_stem}_bg.png", _encode_png_bytes(bg_bgr))

                prev_raw_xy: tuple[float, float] | None = None
                prev_raw_ts: float | None = None

                for rec, pose in iter_video_trajectory(
                    video_path=video_path,
                    config=cfg,
                    background_bgr=bg_bgr,
                    extract_fps=fps,
                    max_frames=max_frames_per_video,
                ):
                    sampled_total += 1
                    if not pose.is_valid:
                        dropped_low_conf += 1
                        prev_raw_xy = None
                        prev_raw_ts = None
                        continue

                    is_spike = False
                    if prev_raw_xy is not None and prev_raw_ts is not None:
                        dt = rec.timestamp_sec - prev_raw_ts
                        if 0.0 < dt <= contiguous_dt_cap:
                            speed = math.hypot(pose.x_norm - prev_raw_xy[0], pose.y_norm - prev_raw_xy[1]) / dt
                            if speed > max_speed_norm_per_sec:
                                is_spike = True

                    # Always advance raw observation anchor so a genuine instant respawn only skips
                    # the 1 boundary jump frame instead of locking out subsequent frames at the new spawn.
                    prev_raw_xy = (pose.x_norm, pose.y_norm)
                    prev_raw_ts = rec.timestamp_sec

                    if is_spike:
                        dropped_speed_spike += 1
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
                            "x_norm": pose.x_norm,
                            "y_norm": pose.y_norm,
                            "theta_rad": pose.theta_rad,
                            "theta_deg": pose.theta_deg,
                            "sin_theta": pose.sin_theta,
                            "cos_theta": pose.cos_theta,
                            "confidence": pose.confidence,
                        }
                    )
                    kept_total += 1

            split_stats[split_name] = {
                "num_videos": len(video_list),
                "sampled_frames": sampled_total,
                "kept_frames": kept_total,
                "dropped_low_confidence": dropped_low_conf,
                "dropped_speed_spike": dropped_speed_spike,
            }

        meta_df = pd.DataFrame(metadata_rows)
        csv_bytes = meta_df.to_csv(index=False).encode("utf-8")
        zf.writestr("metadata.csv", csv_bytes)

        summary = {
            "method": "direct_stream",
            "zip_path": str(zip_target),
            "extract_fps": fps,
            "model_input_size": [int(cfg["model_input"]["width"]), int(cfg["model_input"]["height"])],
            "total_kept_frames": int(len(meta_df)),
            "splits": split_stats,
        }
        zf.writestr("dataset_summary.json", json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8"))

    # Save companion metadata.csv & summary JSON next to dataset_v1.zip for quick inspection on Drive
    meta_df.to_csv(zip_target.parent / "metadata.csv", index=False)
    with (zip_target.parent / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M1 (Method A — Direct Stream): package HUD-masked POV dataset_v1.zip + metadata.csv."
    )
    parser.add_argument("--train", type=Path, nargs="*", default=None, help="Train .mp4 video path(s).")
    parser.add_argument("--val", type=Path, nargs="*", default=None, help="Val .mp4 video path(s).")
    parser.add_argument("--test-dm", type=Path, nargs="*", default=None, help="Test Deathmatch .mp4 video path(s).")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Auto-discover videos from raw directory.")
    parser.add_argument("--out-zip", type=Path, default=None, help="Output path for dataset_v1.zip.")
    parser.add_argument("--config", type=Path, default=None, help="Optional config JSON path.")
    parser.add_argument("--fps", type=float, default=None, help="Override extract_fps.")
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
    summary = build_direct_stream_dataset(
        split_videos=split_map,
        out_zip_path=out_zip,
        config=cfg,
        extract_fps=args.fps,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not args.no_inspect and summary["total_kept_frames"] > 0:
        inspect_dir = data_root / "outputs" / "m1_inspect"
        inspect_packaged_dataset(out_zip, out_dir=inspect_dir, config_path=args.config)
        print(f"Coverage audit plots written to: {inspect_dir}")


if __name__ == "__main__":
    main()
