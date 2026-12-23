"""Perspective-rectified parking slot patch extraction and PKLot subset utilities."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd


def load_slots(slots_json_path: str | Path) -> Dict:
    """Load slot definitions from slots.json."""
    path = Path(slots_json_path)
    return json.loads(path.read_text(encoding="utf-8"))


def order_quad_points(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Order 4 polygon points consistently as (top-left, top-right, bottom-right, bottom-left)."""
    pts = np.array(points, dtype=np.float32)
    if pts.shape != (4, 2):
        # Fallback: compute minimum-area bounding box if polygon has != 4 vertices
        rect = cv2.minAreaRect(pts)
        pts = cv2.boxPoints(rect).astype(np.float32)

    ordered = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    ordered[0] = pts[np.argmin(s)]      # top-left
    ordered[2] = pts[np.argmax(s)]      # bottom-right
    ordered[1] = pts[np.argmin(diff)]   # top-right
    ordered[3] = pts[np.argmax(diff)]   # bottom-left
    return ordered


def extract_slot_patch(
    frame_bgr: np.ndarray,
    points: Sequence[Sequence[float]],
    output_size: Tuple[int, int] = (128, 128),
) -> np.ndarray:
    """Perspective-warp a single 4-point parking slot polygon into a clean BGR patch."""
    src = order_quad_points(points)
    w, h = output_size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    patch = cv2.warpPerspective(frame_bgr, matrix, (w, h), flags=cv2.INTER_LINEAR)
    return patch


def extract_all_slots(
    frame_bgr: np.ndarray,
    slots: Sequence[Dict],
    output_size: Tuple[int, int] = (128, 128),
) -> List[Tuple[str, np.ndarray]]:
    """Extract perspective-rectified patches for every slot in a camera frame."""
    results: List[Tuple[str, np.ndarray]] = []
    for slot in slots:
        patch = extract_slot_patch(frame_bgr, slot["points"], output_size=output_size)
        results.append((slot["id"], patch))
    return results


def build_pklot_segmented_manifest(
    pklot_root: str | Path,
    max_per_group: int = 800,
    seed: int = 42,
) -> pd.DataFrame:
    """Scan a PKLot-Segmented directory tree and create a weather- and lot-stratified DataFrame.

    Expected PKLot-Segmented structure (standard Kaggle mirror):
        <pklot_root>/<LotName>/<Weather>/<Date>/<Empty|Occupied>/*.jpg
    Supports case-insensitive Empty/Occupied and Sunny/Cloudy/Rainy folder names.
    """
    root = Path(pklot_root)
    rng = random.Random(seed)
    records: List[Dict] = []

    weather_aliases = {"sunny": "Sunny", "cloudy": "Cloudy", "rainy": "Rainy"}
    label_aliases = {"empty": 0, "free": 0, "occupied": 1}

    for img_path in root.rglob("*.jpg"):
        parts_lower = [p.lower() for p in img_path.parts]
        label = None
        for name, val in label_aliases.items():
            if name in parts_lower:
                label = val
                break
        if label is None:
            continue

        weather = "Unknown"
        for key, canonical in weather_aliases.items():
            if key in parts_lower:
                weather = canonical
                break

        lot = "Unknown"
        for candidate in ("PUCPR", "UFPR04", "UFPR05"):
            if candidate.lower() in parts_lower:
                lot = candidate
                break

        records.append(
            {
                "path": str(img_path),
                "lot": lot,
                "weather": weather,
                "label": label,
                "label_name": "Occupied" if label == 1 else "Free",
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Balanced subsampling per (lot, weather, label) group so Kaggle training stays fast
    sampled_groups = []
    for _, group in df.groupby(["lot", "weather", "label"]):
        idxs = list(group.index)
        rng.shuffle(idxs)
        sampled_groups.append(group.loc[idxs[:max_per_group]])

    return pd.concat(sampled_groups, ignore_index=True)
