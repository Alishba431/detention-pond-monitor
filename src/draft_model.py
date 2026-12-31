"""Phase 4 helper: better labeling drafts from a quick Random Forest trained on the labels done so far.

    python -m src.draft_model        → data/drafts_model/{pond_id}_2022.tif for unlabeled TRAIN and VAL ponds

Test ponds are deliberately left on the baseline draft: if their drafts came from a model, labels
could drift toward that model's opinion and inflate its test score. Starting test labels from the
baseline can only make the ML models look worse, never better.

The labeler picks drafts in this order: saved label > model draft > baseline draft.
This is NOT the Phase 6 Random Forest: it only speeds up labeling.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier

from src.indices import ndvi, ndwi, read_clip, write_pred

logging.getLogger("rasterio._env").setLevel(logging.ERROR)

YEAR = 2022
RAW, LABELS, OUT = Path("data/raw"), Path("data/labels"), Path("data/drafts_model")
IGNORE = 255
MIN_LABELED = 5
PIXELS_PER_CLASS_PER_POND = 1500


def band_scale(ponds: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """2nd/98th percentile per band over all clips of the year, so features are comparable."""
    px = np.concatenate([read_clip(RAW / f"{p}_{YEAR}.tif")[0].reshape(4, -1) for p in ponds], axis=1)
    return np.percentile(px, 2, axis=1), np.percentile(px, 98, axis=1)


def features(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """(H*W, F): scaled bands, NDVI, NDWI, brightness, and 5×5 local mean/std of NIR and NDVI."""
    s = np.clip((a - lo[:, None, None]) / (hi - lo)[:, None, None], 0, 1)
    v, w = ndvi(a), ndwi(a)
    f = [s[0], s[1], s[2], s[3], v, w, s[:3].mean(0)]
    for x in (s[3], v):
        m = uniform_filter(x, 5)
        f += [m, np.sqrt(np.maximum(uniform_filter(x * x, 5) - m * m, 0))]
    return np.stack(f, -1).reshape(-1, len(f)).astype(np.float32)


def main():
    splits = pd.read_csv("data/splits.csv")
    lab = splits[splits.labeled]
    done = [p for p in lab.pond_id if (LABELS / f"{p}_{YEAR}.tif").exists()]
    if len(done) < MIN_LABELED:
        raise SystemExit(f"only {len(done)} ponds labeled; need at least {MIN_LABELED}")
    train_ids = [p for p in done if lab.set_index("pond_id").loc[p, "split"] == "train"]  # learn from train labels only
    targets = [p for p in lab[lab.split.isin(["train", "val"])].pond_id if p not in done]

    lo, hi = band_scale(list(splits.pond_id))
    rng = np.random.default_rng(0)
    X, y = [], []
    for p in train_ids:
        a, _ = read_clip(RAW / f"{p}_{YEAR}.tif")
        with rasterio.open(LABELS / f"{p}_{YEAR}.tif") as s:
            t = s.read(1).ravel()
        f = features(a, lo, hi)
        for c in (0, 1, 2):
            idx = np.flatnonzero(t == c)
            if idx.size:
                idx = rng.choice(idx, min(idx.size, PIXELS_PER_CLASS_PER_POND), replace=False)
                X.append(f[idx]); y.append(np.full(idx.size, c))
    X, y = np.concatenate(X), np.concatenate(y)
    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=0,
                                class_weight="balanced").fit(X, y)
    print(f"draft RF trained on {len(train_ids)} labeled train ponds, {len(y)} pixels "
          f"(bare/water/veg: {np.bincount(y, minlength=3).tolist()})")

    OUT.mkdir(parents=True, exist_ok=True)
    for p in targets:
        a, prof = read_clip(RAW / f"{p}_{YEAR}.tif")
        pred = rf.predict(features(a, lo, hi)).reshape(a.shape[1:]).astype(np.uint8)
        write_pred(pred, prof, OUT / f"{p}_{YEAR}.tif")
    (OUT / "info.json").write_text(json.dumps({"trained_on": train_ids, "drafted": targets}, indent=1))
    print(f"wrote {len(targets)} model drafts → {OUT} (test ponds keep baseline drafts)")


if __name__ == "__main__":
    main()
