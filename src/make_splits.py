"""Phase 4: choose which ponds to label, and fix the train/val/test split BY POND before labeling.

    python -m src.make_splits      → data/splits.csv  (refuses to overwrite: the split must never change)

Ponds are grouped by their 2022 baseline condition. Rarer conditions are over-sampled so the
models see enough vegetated, bare and mixed ponds, not mostly open water. Within each group,
ponds are spread across sizes. Each group is then split about 2/3 train, 1/6 val, 1/6 test.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

OUT = Path("data/splits.csv")
SEED = 42
N_LABEL = {"open_water": 24, "vegetated": 14, "mixed": 12, "bare": 10}  # 60 ponds
SPLIT_PATTERN = ["train", "train", "val", "train", "train", "test"]  # 4:1:1 cycle


def condition(r) -> str:
    if r.water_frac >= 0.6: return "open_water"
    if r.veg_frac >= 0.5: return "vegetated"
    if r.bare_frac >= 0.5: return "bare"
    return "mixed"


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. The split is fixed once made; delete it by hand only if you really mean to.")
    rng = np.random.default_rng(SEED)
    review = pd.read_csv("data/pond_review.csv")
    kept = set(review.loc[review.keep == "y", "pond_id"])
    f = pd.read_csv("results/baseline_fractions.csv").query("year == 2022").set_index("pond_id").loc[sorted(kept)]
    ponds = gpd.read_file("data/ponds.geojson").set_index("pond_id").loc[f.index]
    df = pd.DataFrame({
        "county": ponds.county, "area_m2": ponds.area_m2, "condition_2022": f.apply(condition, axis=1),
        "water_2022": f.water_frac, "veg_2022": f.veg_frac, "bare_2022": f.bare_frac,
    })
    df["labeled"] = False
    df["split"] = "unlabeled"

    for cond, n in N_LABEL.items():
        group = df[df.condition_2022 == cond].sort_values("area_m2")
        n = min(n, len(group))
        # evenly spaced over size, with a random offset → spread of sizes, reproducible
        pos = np.linspace(0, len(group) - 1, n) + rng.uniform(-0.4, 0.4, n)
        idx = np.unique(np.clip(np.round(pos), 0, len(group) - 1).astype(int))
        while len(idx) < n:  # fill any collisions
            idx = np.unique(np.append(idx, rng.choice(np.setdiff1d(np.arange(len(group)), idx))))
        chosen = group.index[idx].to_numpy().copy()
        rng.shuffle(chosen)
        df.loc[chosen, "labeled"] = True
        df.loc[chosen, "split"] = [SPLIT_PATTERN[i % len(SPLIT_PATTERN)] for i in range(len(chosen))]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).reset_index().rename(columns={"index": "pond_id"}).to_csv(OUT, index=False)
    lab = df[df.labeled]
    print(f"{len(lab)} ponds to label, {len(df) - len(lab)} unlabeled → {OUT}")
    print(pd.crosstab(lab.condition_2022, lab.split, margins=True).to_string())
    print(pd.crosstab(lab.county, lab.split, margins=True).to_string())


if __name__ == "__main__":
    main()
