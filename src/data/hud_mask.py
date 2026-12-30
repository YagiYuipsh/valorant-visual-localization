"""HUD blackout masking, 16:9 model-input resizing, and ROI calibration preview."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from src.config import load_config, norm_box_to_pixels


def apply_hud_masks(
    frame_bgr: np.ndarray,
    boxes_norm: Sequence[Sequence[float]],
    fill_value: int = 0,
    copy: bool = True,
) -> np.ndarray:
    """Zero out all configured HUD rectangles on a BGR frame to prevent shortcut learning."""
    if frame_bgr.ndim != 3:
        raise ValueError(f"Expected HxWxC BGR image, got shape {frame_bgr.shape}")
    out = frame_bgr.copy() if copy else frame_bgr
    height, width = out.shape[:2]
    for box in boxes_norm:
        x1, y1, x2, y2 = norm_box_to_pixels(box, width, height)
        out[y1:y2, x1:x2] = fill_value
    return out


def prepare_pov_input(
    frame_bgr: np.ndarray,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply HUD blackout masks and resize to configured 16:9 model input (384x216)."""
    cfg = config if config is not None else load_config()
    masked = apply_hud_masks(frame_bgr, cfg["hud_masks_norm"]["boxes"], fill_value=0, copy=True)

    target_w = int(cfg["model_input"]["width"])
    target_h = int(cfg["model_input"]["height"])
    src_h, src_w = masked.shape[:2]
    interp = cv2.INTER_AREA if (target_w <= src_w and target_h <= src_h) else cv2.INTER_LINEAR
    return cv2.resize(masked, (target_w, target_h), interpolation=interp)


def render_calibration_preview(
    frame_bgr: np.ndarray,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render translucent HUD-mask zones and minimap ROI border on a full frame for M0 audit."""
    cfg = config if config is not None else load_config()
    canvas = frame_bgr.copy()
    overlay = frame_bgr.copy()
    height, width = canvas.shape[:2]

    for idx, box in enumerate(cfg["hud_masks_norm"]["boxes"]):
        x1, y1, x2, y2 = norm_box_to_pixels(box, width, height)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 180), thickness=-1)

    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0.0, dst=canvas)

    for idx, box in enumerate(cfg["hud_masks_norm"]["boxes"]):
        x1, y1, x2, y2 = norm_box_to_pixels(box, width, height)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 60, 255), thickness=2)
        label_y = min(height - 10, y1 + 24)
        cv2.putText(
            canvas,
            f"HUD_MASK_{idx}",
            (x1 + 8, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (120, 120, 255),
            2,
            cv2.LINE_AA,
        )

    mx1, my1, mx2, my2 = norm_box_to_pixels(cfg["minimap_crop_norm"]["box"], width, height)
    cv2.rectangle(canvas, (mx1, my1), (mx2, my2), (0, 255, 180), thickness=3)
    cv2.putText(
        canvas,
        f"MINIMAP_ROI ({mx2 - mx1}x{my2 - my1})",
        (mx1 + 8, max(26, my2 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )
    return canvas
