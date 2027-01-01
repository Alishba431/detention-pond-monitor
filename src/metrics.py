"""Scoring shared by Phases 6–8: confusion matrix and per-class IoU / F1 over labeled pixels only.

Pixels labeled 255 (ignore, and everything outside the pond + 5 m area) are never scored.
"""
from __future__ import annotations

import numpy as np

NAMES = ["bare", "water", "veg"]
IGNORE = 255


def confusion(label: np.ndarray, pred: np.ndarray, n: int = 3) -> np.ndarray:
    """(n, n) counts, rows = true class, columns = predicted class."""
    m = label != IGNORE
    return np.bincount(n * label[m].astype(int) + pred[m].astype(int), minlength=n * n).reshape(n, n)


def scores(cm: np.ndarray) -> dict:
    """Per-class IoU and F1, their means, and overall pixel accuracy."""
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn)
    out = {f"iou_{k}": iou[i] for i, k in enumerate(NAMES)}
    out |= {f"f1_{k}": f1[i] for i, k in enumerate(NAMES)}
    out |= {"miou": np.nanmean(iou), "mf1": np.nanmean(f1), "acc": tp.sum() / cm.sum(), "pixels": int(cm.sum())}
    return {k: (round(float(v), 4) if isinstance(v, float) or isinstance(v, np.floating) else v) for k, v in out.items()}
