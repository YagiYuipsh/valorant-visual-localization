"""Strict video-level split validation and anti-leakage fingerprinting for M1 datasets."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

STANDARD_SPLITS: tuple[str, ...] = ("train", "val", "test_dm")


def compute_video_fingerprint(video_path: str | Path, chunk_bytes: int = 65536) -> str:
    """Compute a fast SHA-256 content fingerprint (size + head/mid/tail chunks) of a video file."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    size = path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(f"size:{size}:".encode("utf-8"))

    with path.open("rb") as f:
        head = f.read(chunk_bytes)
        hasher.update(head)
        if size > chunk_bytes * 2:
            f.seek(size // 2)
            hasher.update(f.read(chunk_bytes))
        if size > chunk_bytes:
            f.seek(max(0, size - chunk_bytes))
            hasher.update(f.read(chunk_bytes))

    return hasher.hexdigest()


def validate_split_videos(
    split_videos: Mapping[str, Sequence[str | Path]],
) -> dict[str, list[Path]]:
    """Validate split video lists and strictly block cross-split video data leakage.

    Raises:
        ValueError: If no videos are provided, if any split name is invalid, or if the
            same video (by canonical path or content fingerprint) appears in multiple splits.
        FileNotFoundError: If any specified video file does not exist.
    """
    if not split_videos:
        raise ValueError("split_videos mapping cannot be empty")

    validated: dict[str, list[Path]] = {}
    path_owner: dict[Path, str] = {}
    hash_owner: dict[str, tuple[str, Path]] = {}

    for split_name, raw_paths in split_videos.items():
        clean_split = split_name.strip()
        if not clean_split:
            raise ValueError("Split name cannot be empty")
        if not raw_paths:
            continue

        split_list: list[Path] = []
        seen_in_split: set[Path] = set()

        for raw_p in raw_paths:
            p = Path(raw_p)
            if not p.is_file():
                raise FileNotFoundError(f"Video for split '{clean_split}' not found: {p}")

            resolved = p.resolve()
            if resolved in path_owner and path_owner[resolved] != clean_split:
                raise ValueError(
                    f"Data leakage detected: video '{p}' is assigned to both "
                    f"'{path_owner[resolved]}' and '{clean_split}'."
                )
            if resolved in seen_in_split:
                raise ValueError(f"Duplicate video '{p}' listed twice in split '{clean_split}'.")

            fp = compute_video_fingerprint(resolved)
            if fp in hash_owner:
                prev_split, prev_path = hash_owner[fp]
                if prev_split != clean_split:
                    raise ValueError(
                        f"Data leakage detected by content fingerprint: '{p}' in split "
                        f"'{clean_split}' matches '{prev_path}' in split '{prev_split}'."
                    )
                raise ValueError(
                    f"Duplicate video content in split '{clean_split}': '{p}' matches '{prev_path}'."
                )

            path_owner[resolved] = clean_split
            hash_owner[fp] = (clean_split, p)
            seen_in_split.add(resolved)
            split_list.append(p)

        if split_list:
            validated[clean_split] = split_list

    if not validated:
        raise ValueError("No non-empty video splits found after validation")

    return validated


def discover_raw_split_videos(raw_dir: str | Path) -> dict[str, list[Path]]:
    """Auto-discover train/val/test_dm videos from a raw recordings directory."""
    root = Path(raw_dir)
    if not root.exists():
        raise FileNotFoundError(f"Raw recordings directory does not exist: {root}")

    candidates = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}
    )
    buckets: dict[str, list[Path]] = {"train": [], "val": [], "test_dm": []}

    for path in candidates:
        stem_low = path.stem.lower()
        if stem_low.startswith("train"):
            buckets["train"].append(path)
        elif stem_low.startswith("val"):
            buckets["val"].append(path)
        elif stem_low.startswith("test") or "deathmatch" in stem_low or stem_low.startswith("dm"):
            buckets["test_dm"].append(path)

    non_empty = {k: v for k, v in buckets.items() if v}
    if not non_empty:
        raise FileNotFoundError(
            f"No train*/val*/test* gameplay videos found in {root}. "
            "Pass explicit --train / --val / --test-dm paths."
        )
    return validate_split_videos(non_empty)
