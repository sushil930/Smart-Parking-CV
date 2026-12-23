"""Classical computer vision feature extraction + SVM baseline (Project 38)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Tuple

import cv2
import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def extract_classical_features(patch_bgr: np.ndarray, size: Tuple[int, int] = (64, 64)) -> np.ndarray:
    """Compute a 102-dim classical descriptor combining edge density and color histograms.

    Features:
      - Global + 2x2 quadrant Canny edge density (5 features)
      - Laplacian variance / texture sharpness (1 feature)
      - Normalized 16-bin HSV histograms (48 features)
      - Normalized 16-bin BGR histograms (48 features)
    """
    resized = cv2.resize(patch_bgr, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny edge density (global + 2x2 spatial grid)
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)
    edge_bin = (edges > 0).astype(np.float32)
    h, w = edge_bin.shape
    hh, hw = h // 2, w // 2
    edge_feats = np.array(
        [
            edge_bin.mean(),
            edge_bin[:hh, :hw].mean(),
            edge_bin[:hh, hw:].mean(),
            edge_bin[hh:, :hw].mean(),
            edge_bin[hh:, hw:].mean(),
        ],
        dtype=np.float32,
    )

    # Texture sharpness via Laplacian variance (scaled)
    lap_var = np.array([cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0], dtype=np.float32)

    # Normalized 16-bin HSV histograms
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hsv_hists = []
    for ch, max_val in ((0, 180), (1, 256), (2, 256)):
        hist = cv2.calcHist([hsv], [ch], None, [16], [0, max_val]).flatten()
        hist = hist / (hist.sum() + 1e-6)
        hsv_hists.append(hist.astype(np.float32))

    # Normalized 16-bin BGR histograms
    bgr_hists = []
    for ch in range(3):
        hist = cv2.calcHist([resized], [ch], None, [16], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-6)
        bgr_hists.append(hist.astype(np.float32))

    return np.concatenate([edge_feats, lap_var, *hsv_hists, *bgr_hists], axis=0)


def build_feature_matrix(
    patches_bgr: Iterable[np.ndarray],
    size: Tuple[int, int] = (64, 64),
) -> np.ndarray:
    """Extract feature vectors for an iterable of BGR slot patches."""
    feats = [extract_classical_features(p, size=size) for p in patches_bgr]
    return np.vstack(feats).astype(np.float32)


def train_svm_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    tune_hyperparams: bool = False,
    save_path: str | Path | None = None,
) -> Pipeline:
    """Train a StandardScaler + RBF SVM pipeline and optionally save with joblib."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)),
        ]
    )

    if tune_hyperparams:
        param_grid = {
            "svm__C": [1.0, 10.0, 50.0],
            "svm__gamma": ["scale", 0.01, 0.001],
        }
        search = GridSearchCV(pipe, param_grid, cv=3, scoring="f1", n_jobs=-1)
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
    else:
        pipe.fit(X_train, y_train)
        best_model = pipe

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, out)

    return best_model


def load_svm_model(model_path: str | Path) -> Pipeline:
    """Load a saved scikit-learn SVM pipeline."""
    return joblib.load(model_path)


def predict_svm_patches(
    model: Pipeline,
    patches_bgr: list[np.ndarray],
    size: Tuple[int, int] = (64, 64),
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Predict occupancy labels (0=Free, 1=Occupied), probabilities, and latency (ms/slot)."""
    if not patches_bgr:
        return np.array([], dtype=int), np.array([], dtype=float), 0.0

    t0 = time.perf_counter()
    X = build_feature_matrix(patches_bgr, size=size)
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(patches_bgr)
    return preds, probs, elapsed_ms
