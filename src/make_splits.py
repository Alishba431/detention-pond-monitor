"""Phase 4: choose which ponds to label, and fix the train/val/test split BY POND before labeling.

    python -m src.make_splits            → data/splits.csv  (refuses to overwrite: the split must never change)
    python -m src.make_splits --reduce   → shrink to 24/6/6 within the same splits (only before labeling)
    python -m src.make_splits --swap <pond_id> <reason>
                                         → replace one not-yet-labeled pond with a random pond of the same
                                           condition and split; logged in data/label_swaps.csv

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


REDUCED = {"train": 24, "val": 6, "test": 6}


def reduce(targets: dict = REDUCED):
    """Shrink the labeled set within each existing split, keeping every condition represented.

    Only allowed before any label exists (dropping a labeled pond would waste work and change
    the split after labels were seen). Dropped ponds become 'unlabeled'; no pond changes split.
    """
    labels = list(Path("data/labels").glob("*.tif"))
    if labels:
        raise SystemExit(f"{len(labels)} labels already exist; the labeled set can't be reduced now.")
    rng = np.random.default_rng(SEED + 1)
    df = pd.read_csv(OUT).set_index("pond_id")
    for split, n in targets.items():
        grp = df[df.split == split]
        counts = grp.condition_2022.value_counts()
        # proportional allocation, at least 1 per condition, largest remainder for the rest
        alloc = (counts / counts.sum() * n)
        k = np.maximum(1, np.floor(alloc)).astype(int)
        while k.sum() < n:
            k[(alloc - k).idxmax()] += 1
        while k.sum() > n:
            k[(k - alloc).idxmax()] -= 1
        for cond, kc in k.items():
            ids = grp[grp.condition_2022 == cond].index.to_numpy().copy()
            rng.shuffle(ids)
            drop = ids[kc:]
            df.loc[drop, ["labeled", "split"]] = [False, "unlabeled"]
    df.reset_index().to_csv(OUT, index=False)
    lab = df[df.labeled]
    print(f"reduced to {len(lab)} ponds to label")
    print(pd.crosstab(lab.condition_2022, lab.split, margins=True).to_string())


SWAP_LOG = Path("data/label_swaps.csv")


def swap(pond_id: str, reason: str):
    """Replace one labeled pond that can't be labeled (e.g. a defective 2022 image) with a random
    unlabeled pond of the same 2022 condition, in the same split.

    The replacement is drawn at random (seeded by the pond id, so it is reproducible) rather than
    picked by looking at images. Only allowed while the pond has no saved label. Every swap is
    appended to data/label_swaps.csv so the write-up can report it.
    """
    if Path(f"data/labels/{pond_id}_2022.tif").exists():
        raise SystemExit(f"{pond_id} already has a label; it can't be swapped out.")
    df = pd.read_csv(OUT).set_index("pond_id")
    if not df.loc[pond_id, "labeled"]:
        raise SystemExit(f"{pond_id} is not in the labeled set.")
    split, cond = df.loc[pond_id, ["split", "condition_2022"]]
    pool = df[(~df.labeled) & (df.condition_2022 == cond)].index.to_numpy()
    if SWAP_LOG.exists():  # never bring back a pond that was swapped out before
        pool = np.setdiff1d(pool, pd.read_csv(SWAP_LOG).removed.to_numpy())
    if len(pool) == 0:
        raise SystemExit(f"no unlabeled '{cond}' pond left to swap in.")
    rng = np.random.default_rng(SEED + 2 + int(pond_id.lstrip("wrn")) % 10_000)
    new = str(rng.choice(np.sort(pool)))
    df.loc[pond_id, ["labeled", "split"]] = [False, "unlabeled"]
    df.loc[new, ["labeled", "split"]] = [True, split]
    df.reset_index().to_csv(OUT, index=False)
    row = pd.DataFrame([{"removed": pond_id, "added": new, "split": split, "condition_2022": cond, "reason": reason}])
    row.to_csv(SWAP_LOG, mode="a", header=not SWAP_LOG.exists(), index=False)
    print(f"{pond_id} → {new} ({split}, {cond}); logged in {SWAP_LOG}")


if __name__ == "__main__":
    import sys
    if "--swap" in sys.argv:
        i = sys.argv.index("--swap")
        swap(sys.argv[i + 1], " ".join(sys.argv[i + 2:]) or "not labelable")
    elif "--reduce" in sys.argv:
        reduce()
    else:
        main()
