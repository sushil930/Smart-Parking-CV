"""Evaluation metrics, submission table export, and failure-case visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    ms_per_slot: float | None = None,
) -> Dict[str, float | int]:
    """Compute standard binary classification metrics for parking occupancy (1=Occupied, 0=Free)."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    row: Dict[str, float | int] = {
        "Accuracy (%)": round(float(accuracy_score(y_t, y_p)) * 100.0, 2),
        "Precision (%)": round(float(precision_score(y_t, y_p, zero_division=0)) * 100.0, 2),
        "Recall (%)": round(float(recall_score(y_t, y_p, zero_division=0)) * 100.0, 2),
        "F1 (%)": round(float(f1_score(y_t, y_p, zero_division=0)) * 100.0, 2),
        "FP": int(fp),
        "FN": int(fn),
        "Samples": int(len(y_t)),
    }
    if ms_per_slot is not None:
        row["Latency (ms/slot)"] = round(float(ms_per_slot), 3)
    return row


def save_evaluation_table(df: pd.DataFrame, out_dir: str | Path, stem: str) -> Tuple[Path, Path]:
    """Export an evaluation DataFrame as both CSV and clean Markdown table."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{stem}.csv"
    md_path = out / f"{stem}.md"

    df.to_csv(csv_path, index=False)
    md_path.write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
    return csv_path, md_path


def save_failure_contact_sheet(
    image_paths_or_arrays: Sequence[str | Path | np.ndarray],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probs: Sequence[float],
    out_path: str | Path,
    title: str = "Failure Cases (False Positives & False Negatives)",
    max_items: int = 16,
) -> Path | None:
    """Save a visual grid of misclassified slot patches for qualitative failure analysis."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    p_arr = np.asarray(probs, dtype=float)

    wrong_indices = np.where(y_t != y_p)[0]
    if len(wrong_indices) == 0:
        return None

    conf_error = np.abs(p_arr[wrong_indices] - y_t[wrong_indices])
    top_wrong = wrong_indices[np.argsort(-conf_error)[:max_items]]

    cols = 4
    rows = int(np.ceil(len(top_wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.1))
    axes_flat = np.atleast_1d(axes).ravel()

    names = {0: "Free", 1: "Occ"}
    for ax, idx in zip(axes_flat, top_wrong):
        item = image_paths_or_arrays[idx]
        if isinstance(item, (str, Path)):
            img_bgr = cv2.imread(str(item))
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = cv2.cvtColor(item, cv2.COLOR_BGR2RGB)

        ax.imshow(img_rgb)
        err_type = "FP" if (y_t[idx] == 0 and y_p[idx] == 1) else "FN"
        ax.set_title(
            f"{err_type} | True:{names[y_t[idx]]} Pred:{names[y_p[idx]]}\np(Occ)={p_arr[idx]:.2f}",
            fontsize=9,
            color="#B91C1C" if err_type == "FP" else "#1E3A8A",
        )
        ax.axis("off")

    for ax in axes_flat[len(top_wrong) :]:
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
