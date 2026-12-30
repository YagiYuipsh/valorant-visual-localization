"""Timestamp-accurate video frame sampling and standalone extraction CLI."""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import pandas as pd

from src.config import load_config, resolve_data_root
from src.data.hud_mask import prepare_pov_input


@dataclass
class FrameRecord:
    """Single sampled video frame with exact source metadata."""

    sample_idx: int
    raw_frame_idx: int
    timestamp_sec: float
    width: int
    height: int
    frame_bgr: np.ndarray


def check_aspect_ratio(
    width: int,
    height: int,
    expected: tuple[int, int] = (16, 9),
    tol: float = 0.03,
) -> bool:
    """Return True if width:height matches expected aspect ratio within tolerance."""
    if width <= 0 or height <= 0:
        return False
    actual = width / float(height)
    target = expected[0] / float(expected[1])
    return abs(actual - target) <= tol


def get_video_metadata(video_path: str | Path) -> dict[str, Any]:
    """Inspect basic container properties of a gameplay recording."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {path}")

    try:
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or np.isnan(fps):
            fps = 30.0
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        duration_sec = (frame_count / fps) if frame_count > 0 else 0.0
    finally:
        cap.release()

    return {
        "path": str(path),
        "width": width,
        "height": height,
        "native_fps": fps,
        "frame_count": frame_count,
        "duration_sec": duration_sec,
    }


def sample_uniform_frames(
    video_path: str | Path,
    num_samples: int = 80,
) -> list[np.ndarray]:
    """Uniformly sample up to ``num_samples`` BGR frames across the entire video."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    meta = get_video_metadata(video_path)
    total = meta["frame_count"]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    frames: list[np.ndarray] = []
    try:
        if total > 0:
            count = min(num_samples, total)
            target_indices = np.linspace(0, total - 1, num=count, dtype=int).tolist()
            current_idx = 0
            for target_idx in target_indices:
                jump = target_idx - current_idx
                if jump > 60:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_idx))
                    current_idx = target_idx
                elif jump > 0:
                    for _ in range(jump):
                        if not cap.grab():
                            break
                        current_idx += 1
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                current_idx += 1
                frames.append(frame)
        else:
            all_frames: list[np.ndarray] = []
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                all_frames.append(frame)
            if all_frames:
                idx = np.linspace(0, len(all_frames) - 1, num=min(num_samples, len(all_frames)), dtype=int)
                frames = [all_frames[i] for i in idx]
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"No readable frames decoded from video: {video_path}")
    return frames


def iter_sampled_frames(
    video_path: str | Path,
    extract_fps: float = 2.0,
    expected_aspect: tuple[int, int] = (16, 9),
    max_frames: int | None = None,
) -> Iterator[FrameRecord]:
    """Stream video frames at ``extract_fps`` using container timestamps."""
    if extract_fps <= 0.0:
        raise ValueError(f"extract_fps must be > 0, got {extract_fps}")

    meta = get_video_metadata(video_path)
    width, height = meta["width"], meta["height"]
    if not check_aspect_ratio(width, height, expected=expected_aspect):
        warnings.warn(
            f"Video resolution {width}x{height} deviates from expected "
            f"{expected_aspect[0]}:{expected_aspect[1]} aspect ratio. "
            "Verify HUD mask alignment before training.",
            RuntimeWarning,
            stacklevel=2,
        )

    native_fps = meta["native_fps"]
    interval_sec = 1.0 / extract_fps
    next_target_sec = 0.0
    raw_idx = 0
    sample_idx = 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    try:
        while True:
            if max_frames is not None and sample_idx >= max_frames:
                break
            if not cap.grab():
                break

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if raw_idx == 0:
                timestamp_sec = 0.0
            elif pos_msec > 0.0:
                timestamp_sec = pos_msec / 1000.0
            else:
                timestamp_sec = raw_idx / native_fps

            if timestamp_sec + 1e-6 >= next_target_sec:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                h, w = frame.shape[:2]
                yield FrameRecord(
                    sample_idx=sample_idx,
                    raw_frame_idx=raw_idx,
                    timestamp_sec=round(timestamp_sec, 4),
                    width=w,
                    height=h,
                    frame_bgr=frame,
                )
                sample_idx += 1
                while next_target_sec <= timestamp_sec + 1e-6:
                    next_target_sec += interval_sec

            raw_idx += 1
    finally:
        cap.release()


def extract_video_to_dir(
    video_path: str | Path,
    out_dir: str | Path,
    config: dict[str, Any] | None = None,
    extract_fps: float | None = None,
    apply_pov_mask_and_resize: bool = False,
    max_frames: int | None = None,
) -> pd.DataFrame:
    """Extract sampled frames to disk and save ``frames_index.csv``."""
    cfg = config if config is not None else load_config()
    fps = float(extract_fps if extract_fps is not None else cfg["recording"]["extract_fps"])
    expected_aspect = tuple(cfg["recording"].get("supported_aspect_ratio", [16, 9]))

    target_dir = Path(out_dir)
    frames_dir = target_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for rec in iter_sampled_frames(
        video_path,
        extract_fps=fps,
        expected_aspect=(int(expected_aspect[0]), int(expected_aspect[1])),
        max_frames=max_frames,
    ):
        img_out = prepare_pov_input(rec.frame_bgr, cfg) if apply_pov_mask_and_resize else rec.frame_bgr
        fname = f"frame_{rec.sample_idx:06d}.jpg"
        fpath = frames_dir / fname
        cv2.imwrite(str(fpath), img_out, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        rows.append(
            {
                "sample_idx": rec.sample_idx,
                "raw_frame_idx": rec.raw_frame_idx,
                "timestamp_sec": rec.timestamp_sec,
                "file_name": f"frames/{fname}",
                "width": int(img_out.shape[1]),
                "height": int(img_out.shape[0]),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(target_dir / "frames_index.csv", index=False)
    return df


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample timestamp-aligned frames from a VALORANT clip.")
    parser.add_argument("--video", type=Path, required=True, help="Path to input .mp4 video.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to map config JSON.")
    parser.add_argument("--fps", type=float, default=None, help="Override extract_fps from config.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output folder (defaults to <data_root>/outputs/extracted/<video_stem>).",
    )
    parser.add_argument(
        "--mask-pov",
        action="store_true",
        help="Apply HUD blackout masks and resize frames to 384x216 model input.",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on extracted frames.")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    cfg = load_config(args.config)
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = resolve_data_root(cfg) / "outputs" / "extracted" / args.video.stem

    df = extract_video_to_dir(
        video_path=args.video,
        out_dir=out_dir,
        config=cfg,
        extract_fps=args.fps,
        apply_pov_mask_and_resize=args.mask_pov,
        max_frames=args.max_frames,
    )
    print(f"Extracted {len(df)} frames -> {out_dir}")


if __name__ == "__main__":
    main()
