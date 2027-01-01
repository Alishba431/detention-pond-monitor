"""Phase 6: per-pixel Random Forest.

    python -m src.rf_model            → tune on val, fit on train, save model + val/test predictions

Features per pixel (bands normalised with the train-pond stats of that year, data/patches/norm.json):
    R, G, B, N, NDVI, NDWI, brightness                       ("spectral", 7)
  + 5×5 local mean and std of N and NDVI                      ("texture", +4)

Training pixels: labeled pixels of the 24 TRAIN ponds only, at most PER_CLASS_PER_POND per class per pond
(so big ponds don't dominate), with class_weight="balanced_subsample" for the remaining imbalance.

Tuning: a small grid scored by mean IoU on the 6 VAL ponds. Test ponds are only predicted here, never
scored: scoring happens once, in Phase 8, for all methods together.

Writes
    models/rf.pkl                               (git-ignored)
    data/predictions/rf/{pond_id}_{year}.tif    val + test ponds, 2022 (uint8 0/1/2, same grid as the clip)
    results/rf_tuning.csv                       val scores for every setting tried
    results/rf_feature_importance.csv
"""
from __future__ import annotations

import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier

from src.indices import ndvi, ndwi, read_clip, write_pred
from src.make_patches import normalise
from src.metrics import IGNORE, confusion, scores

RAW = Path("data/raw")
LABELS = Path("data/labels")
PRED = Path("data/predictions/rf")
MODEL = Path("models/rf.pkl")
YEAR = 2022
PER_CLASS_PER_POND = 2000
SEED = 0
SPECTRAL = ["R", "G", "B", "N", "NDVI", "NDWI", "bright"]
TEXTURE = ["N_mean5", "N_std5", "NDVI_mean5", "NDVI_std5"]
GRID = {"texture": [False, True], "min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5]}


def features(pond: str, year: int, stats: dict, texture: bool = True) -> np.ndarray:
    """(H, W, F) feature stack for one clip."""
    raw, _ = read_clip(RAW / f"{pond}_{year}.tif")
    z = normalise(raw, year, stats)
    v, w = ndvi(raw), ndwi(raw)
    f = [z[0], z[1], z[2], z[3], v, w, z[:3].mean(0)]
    if texture:
        for x in (z[3], v):
            m = uniform_filter(x, 5)
            f += [m, np.sqrt(np.maximum(uniform_filter(x * x, 5) - m * m, 0))]
    return np.stack(f, -1).astype(np.float32)


def read_label(pond: str) -> np.ndarray:
    with rasterio.open(LABELS / f"{pond}_{YEAR}.tif") as s:
        return s.read(1)


def sample(ponds, stats, texture, rng):
    X, y = [], []
    for p in ponds:
        F, L = features(p, YEAR, stats, texture), read_label(p)
        for c in (0, 1, 2):
            idx = np.flatnonzero(L.ravel() == c)
            if idx.size:
                idx = rng.choice(idx, min(idx.size, PER_CLASS_PER_POND), replace=False)
                X.append(F.reshape(-1, F.shape[-1])[idx]); y.append(np.full(idx.size, c))
    return np.concatenate(X), np.concatenate(y)


def predict(rf, pond, year, stats, texture) -> np.ndarray:
    F = features(pond, year, stats, texture)
    return rf.predict(F.reshape(-1, F.shape[-1])).reshape(F.shape[:2]).astype(np.uint8)


def evaluate(rf, ponds, stats, texture) -> dict:
    cm = sum(confusion(read_label(p), predict(rf, p, YEAR, stats, texture)) for p in ponds)
    return scores(cm)


def main():
    splits = pd.read_csv("data/splits.csv")
    lab = splits[splits.labeled]
    train, val, test = (sorted(lab.pond_id[lab.split == s]) for s in ("train", "val", "test"))
    stats = json.loads(Path("data/patches/norm.json").read_text())["years"]

    # tune on val
    rows, data = [], {}
    for tex, leaf, mf in itertools.product(*GRID.values()):
        if tex not in data:
            data[tex] = sample(train, stats, tex, np.random.default_rng(SEED))
        X, y = data[tex]
        rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf, max_features=mf, n_jobs=-1,
                                    class_weight="balanced_subsample", random_state=SEED).fit(X, y)
        s = evaluate(rf, val, stats, tex)
        rows.append({"texture": tex, "min_samples_leaf": leaf, "max_features": mf} | s)
        print(f"texture={tex!s:5} leaf={leaf:2} max_features={mf!s:4} → val mIoU {s['miou']:.3f} "
              f"(bare {s['iou_bare']:.3f} water {s['iou_water']:.3f} veg {s['iou_veg']:.3f})")
    tune = pd.DataFrame(rows).sort_values("miou", ascending=False)
    Path("results").mkdir(exist_ok=True)
    tune.to_csv("results/rf_tuning.csv", index=False)
    best = tune.iloc[0]
    tex, leaf, mf = bool(best.texture), int(best.min_samples_leaf), best.max_features
    mf = mf if mf == "sqrt" else float(mf)

    # final model: same train pixels, more trees
    X, y = data[tex]
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=leaf, max_features=mf, n_jobs=-1,
                                class_weight="balanced_subsample", random_state=SEED).fit(X, y)
    val_s = evaluate(rf, val, stats, tex)
    names = SPECTRAL + (TEXTURE if tex else [])
    pd.DataFrame({"feature": names, "importance": rf.feature_importances_.round(4)}) \
        .sort_values("importance", ascending=False).to_csv("results/rf_feature_importance.csv", index=False)

    MODEL.parent.mkdir(exist_ok=True)
    with open(MODEL, "wb") as f:
        pickle.dump({"model": rf, "texture": tex, "features": names, "trained_on": train,
                     "params": {"min_samples_leaf": leaf, "max_features": mf, "n_estimators": 400},
                     "val_scores": val_s}, f)

    PRED.mkdir(parents=True, exist_ok=True)
    for p in val + test:
        _, prof = read_clip(RAW / f"{p}_{YEAR}.tif")
        write_pred(predict(rf, p, YEAR, stats, tex), prof, PRED / f"{p}_{YEAR}.tif")

    print(f"\nbest: texture={tex} min_samples_leaf={leaf} max_features={mf}; {len(y)} training pixels "
          f"(bare/water/veg {np.bincount(y).tolist()})")
    print("final model, val:", {k: val_s[k] for k in ("miou", "iou_bare", "iou_water", "iou_veg", "acc")})
    print(f"model → {MODEL}; predictions for {len(val)} val + {len(test)} test ponds → {PRED} (test not scored)")


if __name__ == "__main__":
    main()
