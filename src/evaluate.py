"""Phase 8: score the three methods on the held-out TEST ponds (2022 labels).

    python -m src.evaluate
    → results/metrics.csv              pooled scores per method (+ 95% bootstrap interval over ponds)
    → results/metrics_per_pond.csv     scores per method × test pond
    → results/confusion_test.csv       confusion matrices (rows true, columns predicted)
    → results/metrics.md               markdown tables for the README
    → results/figures/phase8_test_comparison.png

    python -m src.evaluate --blank
    → the same files with a _blank suffix, scored against data/labels_blank/: the 6 test ponds relabeled
      from an empty canvas (no baseline or model draft), to remove the draft anchoring found in Phase 8

Only labeled pixels are scored: the labels are 255 (ignore) outside the pond + 5 m area and where
the labeler could not decide, so "inside the pond buffer" is enforced by the labels themselves.
All three methods were fixed (parameters, hyper-parameters, checkpoints) before this script was run.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.indices import read_clip
from src.metrics import IGNORE, NAMES, confusion, scores

YEAR = 2022
METHODS = {"baseline": Path("data/baseline"), "rf": Path("data/predictions/rf"), "unet": Path("data/predictions/unet")}
LABEL_NAMES = {"baseline": "Threshold baseline", "rf": "Random Forest", "unet": "U-Net"}
N_BOOT, SEED = 2000, 0
CMAP = ListedColormap(["#c8a165", "#1f5fd1", "#2ca02c", "#ffffff"])  # bare, water, veg, ignore


def read1(path: Path) -> np.ndarray:
    with rasterio.open(path) as s:
        return s.read(1)


def boot(cms: list[np.ndarray], rng) -> tuple[float, float]:
    """95% interval of pooled mIoU when resampling test ponds with replacement."""
    cms = np.stack(cms)
    vals = [scores(cms[rng.integers(len(cms), size=len(cms))].sum(0))["miou"] for _ in range(N_BOOT)]
    return tuple(np.round(np.nanpercentile(vals, [2.5, 97.5]), 3))


def stretch(a):
    lo, hi = np.percentile(a, (2, 98))
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def figure(test, preds, labels, per_pond, out):
    cols = ["False colour (N-R-G)", "Label"] + [LABEL_NAMES[m] for m in METHODS]
    fig, axes = plt.subplots(len(test), len(cols), figsize=(2.3 * len(cols), 2.3 * len(test)))
    for r, p in enumerate(test):
        raw, _ = read_clip(Path("data/raw") / f"{p}_{YEAR}.tif")
        lab = labels[p]
        ign = lab == IGNORE
        panels = [np.dstack([stretch(raw[3]), stretch(raw[0]), stretch(raw[1])]), np.where(ign, 3, lab)]
        panels += [np.where(ign, 3, preds[m][p]) for m in METHODS]  # grey out what is not scored
        for c, img in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap=None if c == 0 else CMAP, vmin=0, vmax=3, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
            if c >= 2:
                m = list(METHODS)[c - 2]
                ax.set_xlabel(f"mIoU {per_pond[(m, p)]:.2f}", fontsize=8)
        axes[r, 0].set_ylabel(p, fontsize=8)
    fig.suptitle("Test ponds, 2022 (white = not scored). Brown bare · blue water · green vegetation", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main(blank: bool = False):
    sfx, lab_dir = ("_blank", "data/labels_blank") if blank else ("", "data/labels")
    splits = pd.read_csv("data/splits.csv")
    test = sorted(splits.pond_id[splits.labeled & (splits.split == "test")])
    labels = {p: read1(Path(lab_dir) / f"{p}_{YEAR}.tif") for p in test}
    preds = {m: {p: read1(d / f"{p}_{YEAR}.tif") for p in test} for m, d in METHODS.items()}

    rows, pond_rows, cm_rows, per_pond = [], [], [], {}
    for m in METHODS:
        cms = []
        for p in test:
            assert preds[m][p].shape == labels[p].shape, (m, p)
            cm = confusion(labels[p], preds[m][p]); cms.append(cm)
            s = scores(cm); per_pond[(m, p)] = s["miou"]
            pond_rows.append({"method": m, "pond_id": p, **s})
        cm = sum(cms)
        lo, hi = boot(cms, np.random.default_rng(SEED))
        rows.append({"method": m, **scores(cm), "miou_ci_lo": lo, "miou_ci_hi": hi})
        for i, t in enumerate(NAMES):
            cm_rows.append({"method": m, "true": t, **{f"pred_{k}": int(cm[i, j]) for j, k in enumerate(NAMES)}})

    res = pd.DataFrame(rows)
    res.to_csv(f"results/metrics{sfx}.csv", index=False)
    pd.DataFrame(pond_rows).to_csv(f"results/metrics_per_pond{sfx}.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(f"results/confusion_test{sfx}.csv", index=False)

    # markdown for the README
    md = ["| Method | mIoU (95% CI over ponds) | IoU bare | IoU water | IoU veg | mean F1 | Accuracy |",
          "|---|---|---|---|---|---|---|"]
    for r in res.itertuples():
        md.append(f"| {LABEL_NAMES[r.method]} | {r.miou:.3f} ({r.miou_ci_lo:.2f}–{r.miou_ci_hi:.2f}) | {r.iou_bare:.3f} "
                  f"| {r.iou_water:.3f} | {r.iou_veg:.3f} | {r.mf1:.3f} | {r.acc:.3f} |")
    pp = pd.DataFrame(pond_rows).pivot(index="pond_id", columns="method", values="miou")[list(METHODS)]
    md += ["", "Per test pond (mIoU over the classes present in the label or the prediction; a class absent from the label but predicted scores IoU 0, which is why w1089499582, with no water, scores low for every method):", "",
           "| Pond | " + " | ".join(LABEL_NAMES[m] for m in METHODS) + " |", "|---" * (len(METHODS) + 1) + "|"]
    md += [f"| {p} | " + " | ".join(f"{v:.3f}" for v in row) + " |" for p, row in pp.iterrows()]
    Path(f"results/metrics{sfx}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print()
    print(pd.DataFrame(cm_rows).to_string(index=False))

    figure(test, preds, labels, per_pond, f"results/figures/phase8_test_comparison{sfx}.png")


if __name__ == "__main__":
    import sys
    main(blank="--blank" in sys.argv)
