"""Phase 3: spectral-index threshold baseline for every pond × year.

    python -m src.baseline
    → results/baseline_params.json      per-year NIR scaling + vegetation thresholds
    → data/baseline/{pond_id}_{year}.tif predicted classes (0 bare, 1 water, 2 vegetation)
    → results/baseline_fractions.csv    water / vegetation / bare share inside each pond
    → results/figures/baseline_*.png    example figures

Why this rule and not plain NDVI/NDWI cut-offs: NAIP brightness is not calibrated between
years (in-pond NDWI median ranges from −0.07 in 2013 to +0.56 in 2020), so fixed cut-offs
create fake change. NDWI also marks roads and roofs as water. Normalised NIR darkness splits
water from everything else consistently in every year; raw NDVI (with a per-year Otsu cut-off)
then splits vegetation from bare ground.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.indices import classify, fractions, ndvi, nir_norm, otsu, read_clip, read_mask, write_pred

RAW, MASKS, OUT = Path("data/raw"), Path("data/masks"), Path("data/baseline")
PARAMS = Path("results/baseline_params.json")
FRACS = Path("results/baseline_fractions.csv")
FIGS = Path("results/figures")
T_NIR = 0.30  # normalised NIR below this = water; stable valley between dark and bright modes in all years
CMAP = ListedColormap(["#c8a165", "#1f5fd1", "#2ca02c"])  # bare, water, vegetation


def kept_ponds() -> list[str]:
    r = pd.read_csv("data/pond_review.csv")
    return sorted(r.loc[r.keep == "y", "pond_id"])


def years_available() -> list[int]:
    return sorted({int(p.stem.rsplit("_", 1)[1]) for p in RAW.glob("*_*.tif")})


def fit_params(ponds: list[str], years: list[int]) -> dict:
    """Per year: NIR 2nd/98th percentile over all clips, and Otsu NDVI cut-off among non-water pixels."""
    params = {"t_nir": T_NIR, "years": {}}
    for y in years:
        clips = [read_clip(RAW / f"{p}_{y}.tif")[0] for p in ponds]
        nir = np.concatenate([c[3].ravel() for c in clips])
        lo, hi = float(np.percentile(nir, 2)), float(np.percentile(nir, 98))
        v = np.concatenate([ndvi(c)[nir_norm(c, lo, hi) >= T_NIR] for c in clips])
        params["years"][str(y)] = {"nir_lo": lo, "nir_hi": hi, "t_veg": round(otsu(v), 3)}
        print(f"{y}: NIR {lo:.0f}–{hi:.0f}, t_veg {params['years'][str(y)]['t_veg']:+.3f}")
    return params


def predict_all(ponds, years, params) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in ponds:
        m = read_mask(MASKS / f"{p}_pondmask.tif")
        for y in years:
            a, prof = read_clip(RAW / f"{p}_{y}.tif")
            yp = params["years"][str(y)]
            pred = classify(a, yp["nir_lo"], yp["nir_hi"], params["t_nir"], yp["t_veg"])
            write_pred(pred, prof, OUT / f"{p}_{y}.tif")
            rows.append({"pond_id": p, "year": y, **fractions(pred, m)})
    df = pd.DataFrame(rows)
    df[["water_frac", "veg_frac", "bare_frac"]] = df[["water_frac", "veg_frac", "bare_frac"]].round(4)
    return df


def _stretch(a):
    lo, hi = np.percentile(a, (2, 98))
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def figure(ponds: list[str], years: list[int], out: Path, title: str = "") -> None:
    """Rows = ponds; for each year: true colour | baseline classes."""
    fig, axes = plt.subplots(len(ponds), 2 * len(years), figsize=(3.4 * len(years), 1.9 * len(ponds)), squeeze=False)
    for i, p in enumerate(ponds):
        m = read_mask(MASKS / f"{p}_pondmask.tif")
        for j, y in enumerate(years):
            a, _ = read_clip(RAW / f"{p}_{y}.tif")
            with __import__("rasterio").open(OUT / f"{p}_{y}.tif") as s:
                pred = s.read(1)
            ax1, ax2 = axes[i, 2 * j], axes[i, 2 * j + 1]
            ax1.imshow(np.dstack([_stretch(a[k]) for k in (0, 1, 2)]))
            ax1.contour(m, [0.5], colors="yellow", linewidths=0.8)
            ax2.imshow(pred, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
            ax2.contour(m, [0.5], colors="k", linewidths=0.8)
            if i == 0:
                ax1.set_title(f"{y} RGB", fontsize=9); ax2.set_title(f"{y} baseline", fontsize=9)
            if j == 0:
                ax1.set_ylabel(p, fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title + "   (tan = bare/other, blue = water, green = vegetation)", fontsize=10)
    plt.tight_layout()
    fig.savefig(out, dpi=60)
    plt.close(fig)


def main():
    ponds, years = kept_ponds(), years_available()
    params = fit_params(ponds, years)
    PARAMS.parent.mkdir(parents=True, exist_ok=True)
    PARAMS.write_text(json.dumps(params, indent=2))
    df = predict_all(ponds, years, params)
    df.to_csv(FRACS, index=False)
    print(f"{len(df)} predictions → {OUT}, fractions → {FRACS}")
    print(df.groupby("year")[["water_frac", "veg_frac", "bare_frac"]].mean().round(2).to_string())
    FIGS.mkdir(parents=True, exist_ok=True)
    sample = list(np.random.default_rng(0).choice(ponds, 10, replace=False))
    figure(sample, [2022], FIGS / "baseline_2022_sample.png", "Baseline, 2022, 10 random ponds")
    examples = ["w1098063499", "w432465114", "w1207808793", "w664851696", "w1135962539", "w831551089"]
    figure([p for p in examples if p in ponds], [2010, 2013, 2018, 2022], FIGS / "baseline_years_examples.png",
           "Baseline across years")
    return df


if __name__ == "__main__":
    main()
