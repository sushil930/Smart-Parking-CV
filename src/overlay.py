"""Live occupancy aggregation, green/red polygon overlay, and video rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from src.extract_patches import extract_all_slots

PredictFn = Callable[[List[np.ndarray]], Tuple[np.ndarray, np.ndarray, float]]


def draw_parking_overlay(
    frame_bgr: np.ndarray,
    slots: Sequence[Dict],
    preds: Sequence[int],
    probs: Sequence[float] | None = None,
    model_label: str = "MobileNetV2",
    alpha: float = 0.32,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Draw translucent green (Free) and red (Occupied) polygons plus live count banner."""
    overlay = frame_bgr.copy()
    output = frame_bgr.copy()

    free_count = 0
    occupied_count = 0

    for idx, (slot, pred) in enumerate(zip(slots, preds)):
        pts = np.array(slot["points"], dtype=np.int32)
        is_occupied = int(pred) == 1
        if is_occupied:
            occupied_count += 1
            color = (48, 59, 220)   # Crimson red (BGR)
        else:
            free_count += 1
            color = (105, 185, 16)  # Emerald green (BGR)

        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(output, [pts], isClosed=True, color=color, thickness=2)

        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        tag = slot["id"]
        if probs is not None:
            conf = probs[idx] if is_occupied else (1.0 - probs[idx])
            tag = f"{slot['id']} {int(conf * 100)}%"

        cv2.putText(
            output,
            tag,
            (cx - 20, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            tag,
            (cx - 20, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, alpha, output, 1.0 - alpha, 0, output)

    total = len(slots)
    banner_text = f"Free: {free_count} / {total}  |  Occupied: {occupied_count}  |  {model_label}"
    cv2.rectangle(output, (14, 14), (min(output.shape[1] - 14, 590), 54), (17, 24, 39), -1)
    cv2.putText(
        output,
        banner_text,
        (26, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    stats = {"free": free_count, "occupied": occupied_count, "total": total}
    return output, stats


def process_frame(
    frame_bgr: np.ndarray,
    slots: Sequence[Dict],
    predict_fn: PredictFn,
    patch_size: Tuple[int, int] = (128, 128),
    model_label: str = "MobileNetV2",
) -> Tuple[np.ndarray, Dict[str, int], float]:
    """Run full frame -> patch extraction -> prediction -> green/red overlay."""
    extracted = extract_all_slots(frame_bgr, slots, output_size=patch_size)
    patches = [p for _, p in extracted]
    preds, probs, ms_per_slot = predict_fn(patches)
    annotated, stats = draw_parking_overlay(frame_bgr, slots, preds, probs, model_label=model_label)
    return annotated, stats, ms_per_slot


def process_video(
    input_video_path: str | Path,
    output_video_path: str | Path,
    slots: Sequence[Dict],
    predict_fn: PredictFn,
    patch_size: Tuple[int, int] = (128, 128),
    model_label: str = "MobileNetV2",
    every_n_frames: int = 3,
) -> Path:
    """Annotate a parking lot video clip with live green/red slot availability overlays."""
    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = Path(output_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    last_preds = None
    last_probs = None
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % max(1, every_n_frames) == 0 or last_preds is None:
                extracted = extract_all_slots(frame, slots, output_size=patch_size)
                patches = [p for _, p in extracted]
                last_preds, last_probs, _ = predict_fn(patches)

            annotated, _ = draw_parking_overlay(frame, slots, last_preds, last_probs, model_label=model_label)
            writer.write(annotated)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    return out_path
