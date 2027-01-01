"""Phase 5: cut the labeled 2022 clips into 128×128 training tiles.

    python -m src.make_patches

Writes
    data/patches/{train,val,test}/{pond_id}_{y0}_{x0}.npz   image (4,128,128) uint8 raw R,G,B,N
                                                              label (128,128) uint8: 0 bare, 1 water, 2 veg, 255 ignore
    data/patches/index.csv      one row per tile: split, pond_id, file, y0, x0, labeled pixels, class counts
    data/patches/norm.json      per-year band mean/std, computed on TRAIN ponds only
    results/patch_class_balance.csv

Tiling
  * train: stride 64 (50% overlap) for more variety; val/test: stride 128 (the last tile is pushed back
    to the clip edge, so a little overlap there). Val/test tiles still cover every labeled pixel.
  * clips smaller than 128 px are padded to 128: the image by mirroring, the label with 255 (ignore),
    so padding is never trained on or scored.
  * tiles whose real (unpadded) area is < 5% labeled (mostly outside the pond + 5 m area) are dropped.

Normalisation
  Images are stored raw (uint8) and normalised when loaded: (x − mean[year]) / std[year], see `normalise`.
  Stats for every year use the train ponds only, so val/test never influence training, and other years
  (for change detection in Phase 9) are mapped onto the same scale from the same ponds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from src.config import PATCH_SIZE
from src.indices import read_clip

RAW = Path("data/raw")
LABELS = Path("data/labels")
OUT = Path("data/patches")
YEAR = 2022
YEARS = [2010, 2013, 2015, 2017, 2018, 2020, 2022]
STRIDE = {"train": PATCH_SIZE // 2, "val": PATCH_SIZE, "test": PATCH_SIZE}
MIN_LABELED = 0.05
IGNORE = 255


def starts(length: int, stride: int, size: int = PATCH_SIZE) -> list[int]:
    """Tile start positions covering [0, length); the last tile ends exactly at the edge."""
    if length <= size:
        return [0]
    s = list(range(0, length - size + 1, stride))
    if s[-1] != length - size:
        s.append(length - size)
    return s


def pad_to(a: np.ndarray, label: np.ndarray, size: int = PATCH_SIZE):
    """Pad (C,H,W) image by reflection and (H,W) label with IGNORE up to at least size×size."""
    h, w = label.shape
    ph, pw = max(0, size - h), max(0, size - w)
    if ph == 0 and pw == 0:
        return a, label
    mode = "reflect" if (ph < h and pw < w) else "symmetric"  # reflect needs pad < dimension
    a = np.pad(a, ((0, 0), (0, ph), (0, pw)), mode=mode)
    label = np.pad(label, ((0, ph), (0, pw)), constant_values=IGNORE)
    return a, label


def norm_stats(train_ids: list[str]) -> dict:
    """Per-year, per-band mean/std over all pixels of the train ponds' clips."""
    stats = {}
    for y in YEARS:
        px = [read_clip(RAW / f"{p}_{y}.tif")[0].reshape(4, -1) for p in train_ids if (RAW / f"{p}_{y}.tif").exists()]
        px = np.concatenate(px, axis=1)
        stats[str(y)] = {"mean": px.mean(1).round(3).tolist(), "std": px.std(1).round(3).tolist(), "n_ponds": len(train_ids)}
    return stats


def normalise(img: np.ndarray, year: int, stats: dict) -> np.ndarray:
    """uint8 (4,H,W) → float32 standardised with that year's train-pond stats."""
    s = stats[str(year)]
    m = np.asarray(s["mean"], np.float32)[:, None, None]
    d = np.asarray(s["std"], np.float32)[:, None, None]
    return (img.astype(np.float32) - m) / d


def main():
    splits = pd.read_csv("data/splits.csv")
    lab = splits[splits.labeled].set_index("pond_id")
    missing = [p for p in lab.index if not (LABELS / f"{p}_{YEAR}.tif").exists()]
    if missing:
        raise SystemExit(f"labels missing for {missing}")
    # no pond may be in more than one split (pond_id is the index, so this checks duplicates too)
    assert lab.index.is_unique and set(lab.split) == {"train", "val", "test"}

    for s in STRIDE:
        d = OUT / s
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.npz"):
            f.unlink()  # rebuild from scratch so stale tiles can't linger

    train_ids = sorted(lab.index[lab.split == "train"])
    stats = norm_stats(train_ids)
    (OUT / "norm.json").write_text(json.dumps({"bands": ["R", "G", "B", "N"], "computed_on": "train ponds only",
                                               "train_ponds": train_ids, "years": stats}, indent=1))

    rows = []
    for pid, r in lab.iterrows():
        a, _ = read_clip(RAW / f"{pid}_{YEAR}.tif")
        with rasterio.open(LABELS / f"{pid}_{YEAR}.tif") as src:
            label = src.read(1)
        h0, w0 = label.shape  # real clip size, before padding
        a, label = pad_to(a.astype(np.uint8), label)
        h, w = label.shape
        for y0 in starts(h, STRIDE[r.split]):
            for x0 in starts(w, STRIDE[r.split]):
                t = label[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE]
                n_lab = int((t != IGNORE).sum())
                real = (min(h0, y0 + PATCH_SIZE) - y0) * (min(w0, x0 + PATCH_SIZE) - x0)  # unpadded pixels
                if n_lab < MIN_LABELED * real:
                    continue
                f = OUT / r.split / f"{pid}_{y0}_{x0}.npz"
                np.savez_compressed(f, image=a[:, y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE], label=t)
                c = np.bincount(t[t != IGNORE], minlength=3)
                rows.append({"split": r.split, "pond_id": pid, "file": str(f), "y0": y0, "x0": x0,
                             "labeled_px": n_lab, "bare": int(c[0]), "water": int(c[1]), "veg": int(c[2])})

    idx = pd.DataFrame(rows)
    idx.to_csv(OUT / "index.csv", index=False)

    # checks: every labeled pond has tiles, and a pond's tiles sit in one split only
    per_pond = idx.groupby("pond_id").split.nunique()
    assert (per_pond == 1).all(), "a pond appears in more than one split"
    assert set(idx.pond_id) == set(lab.index), f"ponds without tiles: {set(lab.index) - set(idx.pond_id)}"

    # class balance: from the labels themselves (each pixel once), plus the tile count per split
    bal = []
    for s in ["train", "val", "test"]:
        c = np.zeros(3, int)
        for pid in lab.index[lab.split == s]:
            with rasterio.open(LABELS / f"{pid}_{YEAR}.tif") as src:
                t = src.read(1)
            c += np.bincount(t[t != IGNORE], minlength=3)
        sub = idx[idx.split == s]
        bal.append({"split": s, "ponds": int((lab.split == s).sum()), "tiles": len(sub),
                    "labeled_px": int(c.sum()), "bare_%": round(100 * c[0] / c.sum(), 1),
                    "water_%": round(100 * c[1] / c.sum(), 1), "veg_%": round(100 * c[2] / c.sum(), 1)})
    bal = pd.DataFrame(bal)
    Path("results").mkdir(exist_ok=True)
    bal.to_csv("results/patch_class_balance.csv", index=False)
    print(bal.to_string(index=False))
    print(f"\n{len(idx)} tiles → {OUT}/{{train,val,test}}; norm stats (train ponds only) → {OUT / 'norm.json'}")


if __name__ == "__main__":
    main()
