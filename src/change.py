"""Phase 9: change detection and condition scoring for every kept pond.

    python -m src.change
    → results/pond_fractions_all.csv   water/veg/bare share inside each pond polygon, per pond × year × method
    → results/pond_condition.csv       one row per pond: condition category + evidence
    → results/figures/before_after/    before/after figures for the largest changes
    → results/figures/phase9_check_*.png  grids for the visual check of flagged and "good" ponds

Rules (decided before looking at the results; see ROADMAP Phase 9 and the decisions log):
  * Main comparison: June series 2010 → 2013 → 2022, from the pond's first *built* June year to 2022.
    Secondary: September series 2015 → 2017 → 2018 → 2020, first built year → 2020.
    June and September years are never compared with each other.
  * A year counts as *not built yet* (construction) when the pond is > 50% bare that year but < 30% bare
    in 2022. Those years are skipped, so construction → pond is not counted as decline.
  * Change is in percentage points (pp) of the pond area:
      needs_maintenance: vegetation rose by > 20 pp, or water fell by > 20 pp
      watch:             the larger of those two changes is 10–20 pp
      other_change:      no decline, but vegetation fell or water rose by > 20 pp (mostly field or
                         construction site → pond, or a basin cleared/dredged)
      good:              otherwise
      too_new:           fewer than two built June years
    confidence is "high" when the RF, run on the same years, gives the same category, else "low".
    (other_change and confidence were added after the first visual check; see the decisions log.)
  * Season check: the two compared clips must be within 45 days of each other by day of year
    (each clip's mean acquisition date); otherwise season_flag is set.
  * Main method: threshold baseline (ties the RF on test, and its thresholds are refit for every year).
    The RF is run on every year as a cross-check; rf_agrees says whether it gives the same category.
"""
from __future__ import annotations

import pickle
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
import json

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.indices import fractions, read_clip, read_mask, write_pred
from src.rf_model import predict as rf_predict

RAW, MASKS = Path("data/raw"), Path("data/masks")
BASE, RF_OUT = Path("data/baseline"), Path("data/predictions/rf")
FIGS = Path("results/figures")
JUNE, SEPT = [2010, 2013, 2022], [2015, 2017, 2018, 2020]
T_MAINT, T_WATCH = 0.20, 0.10
BARE_BUILD, BARE_NOW = 0.50, 0.30
MAX_DOY_GAP = 45
CMAP = ListedColormap(["#c8a165", "#1f5fd1", "#2ca02c"])


def kept_ponds() -> list[str]:
    r = pd.read_csv("data/pond_review.csv")
    return sorted(r.loc[r.keep == "y", "pond_id"])


def read1(path: Path) -> np.ndarray:
    with rasterio.open(path) as s:
        return s.read(1)


def mean_doy(dates: str) -> float:
    d = [date.fromisoformat(x) for x in str(dates).split(";")]
    return float(np.mean([x.timetuple().tm_yday for x in d]))


def all_fractions(ponds, years) -> pd.DataFrame:
    rf = pickle.loads(Path("models/rf.pkl").read_bytes())
    stats = json.loads(Path("data/patches/norm.json").read_text())["years"]
    rows = []
    for i, p in enumerate(ponds):
        m = read_mask(MASKS / f"{p}_pondmask.tif")
        for y in years:
            rows.append({"pond_id": p, "year": y, "method": "baseline", **fractions(read1(BASE / f"{p}_{y}.tif"), m)})
            out = RF_OUT / f"{p}_{y}.tif"
            if out.exists():
                pred = read1(out)
            else:
                pred = rf_predict(rf["model"], p, y, stats, rf["texture"])
                write_pred(pred, read_clip(RAW / f"{p}_{y}.tif")[1], out)
            rows.append({"pond_id": p, "year": y, "method": "rf", **fractions(pred, m)})
        if (i + 1) % 20 == 0:
            print(f"  fractions: {i + 1}/{len(ponds)} ponds")
    return pd.DataFrame(rows)


def category(d_veg: float, d_water: float) -> str:
    worst = max(d_veg, -d_water)
    if worst > T_MAINT:
        return "needs_maintenance"
    if worst >= T_WATCH:
        return "watch"
    return "other_change" if max(-d_veg, d_water) > T_MAINT else "good"


def compare(f: pd.DataFrame, series: list[int], bare_now: float):
    """First built year → last year of the series. f: one pond, one method, indexed by year."""
    built = [y for y in series if not (f.loc[y, "bare_frac"] > BARE_BUILD and bare_now < BARE_NOW)]
    if len(built) < 2 or built[-1] != series[-1]:
        return None
    y0, y1 = built[0], series[-1]
    d_veg = f.loc[y1, "veg_frac"] - f.loc[y0, "veg_frac"]
    d_water = f.loc[y1, "water_frac"] - f.loc[y0, "water_frac"]
    return y0, y1, d_veg, d_water, [y for y in series if y not in built]


def score(fr: pd.DataFrame, doy: dict) -> pd.DataFrame:
    rows = []
    for p, g in fr.groupby("pond_id"):
        row = {"pond_id": p}
        for meth in ("baseline", "rf"):
            f = g[g.method == meth].set_index("year")
            bare_now = f.loc[2022, "bare_frac"]
            for name, series in (("june", JUNE), ("sept", SEPT)):
                c = compare(f, series, bare_now)
                key = f"{meth}_{name}"
                if c is None:
                    row[f"{key}_cat"] = "too_new"
                    continue
                y0, y1, dv, dw, skipped = c
                row |= {f"{key}_from": y0, f"{key}_to": y1, f"{key}_dveg": round(dv, 3),
                        f"{key}_dwater": round(dw, 3), f"{key}_cat": category(dv, dw)}
                if meth == "baseline":
                    row[f"{name}_not_built"] = ";".join(map(str, skipped))
                    row[f"{name}_doy_gap"] = round(abs(doy[(p, y1)] - doy[(p, y0)]), 1)
        row["condition"] = row["baseline_june_cat"]
        row["season_flag"] = bool(row.get("june_doy_gap", 0) > MAX_DOY_GAP)
        row["rf_agrees"] = row["rf_june_cat"] == row["condition"]
        row["confidence"] = "" if row["condition"] == "too_new" else "high" if row["rf_agrees"] else "low"
        row["sept_agrees"] = row["baseline_sept_cat"] == row["condition"]
        rows.append(row)
    return pd.DataFrame(rows)


def stretch(a):
    lo, hi = np.percentile(a, (2, 98))
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def fc(p, y):
    raw, _ = read_clip(RAW / f"{p}_{y}.tif")
    return np.dstack([stretch(raw[3]), stretch(raw[0]), stretch(raw[1])])


def outline(ax, p):
    ax.contour(read_mask(MASKS / f"{p}_pondmask.tif"), levels=[0.5], colors="yellow", linewidths=0.7)


def before_after(r, out: Path):
    y0, y1 = int(r.baseline_june_from), int(r.baseline_june_to)
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.2))
    for i, (y, kind) in enumerate([(y0, "img"), (y1, "img"), (y0, "pred"), (y1, "pred")]):
        a = ax[i]
        if kind == "img":
            a.imshow(fc(r.pond_id, y)); a.set_title(f"{y} false colour", fontsize=9)
        else:
            a.imshow(read1(BASE / f"{r.pond_id}_{y}.tif"), cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
            a.set_title(f"{y} classes", fontsize=9)
        outline(a, r.pond_id); a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{r.pond_id}: {r.condition}  (veg {r.baseline_june_dveg * 100:+.0f} pp, "
                 f"water {r.baseline_june_dwater * 100:+.0f} pp, {y0}→{y1})", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def check_grid(rows: pd.DataFrame, out: Path, title: str):
    fig, ax = plt.subplots(len(rows), 4, figsize=(9, 2.2 * len(rows)))
    for i, r in enumerate(rows.itertuples()):
        y0, y1 = int(r.baseline_june_from), int(r.baseline_june_to)
        for j, (y, kind) in enumerate([(y0, "img"), (y1, "img"), (y0, "pred"), (y1, "pred")]):
            a = ax[i, j]
            if kind == "img":
                a.imshow(fc(r.pond_id, y))
            else:
                a.imshow(read1(BASE / f"{r.pond_id}_{y}.tif"), cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
            outline(a, r.pond_id); a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title(f"{'before' if y == y0 else 'after'} {'image' if kind == 'img' else 'classes'}", fontsize=8)
        ax[i, 0].set_ylabel(f"{r.pond_id}\n{y0}→{y1}\nveg {r.baseline_june_dveg * 100:+.0f}\nwater {r.baseline_june_dwater * 100:+.0f}",
                            fontsize=7)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def main():
    ponds = kept_ponds()
    years = sorted(JUNE + SEPT)
    man = pd.read_csv("data/raw_manifest.csv")
    doy = {(r.pond_id, r.year): mean_doy(r.acq_dates) for r in man.itertuples()}

    fr = all_fractions(ponds, years)
    fr.to_csv("results/pond_fractions_all.csv", index=False)
    cond = score(fr, doy)
    cond.to_csv("results/pond_condition.csv", index=False)

    print(f"\n{len(cond)} ponds")
    print(pd.crosstab(cond.condition, cond.confidence).to_string())
    print(f"RF gives the same category: {cond.rf_agrees.mean():.0%}; September series agrees: {cond.sept_agrees.mean():.0%}; "
          f"season flags: {cond.season_flag.sum()}")

    scored = cond[cond.condition != "too_new"].copy()
    scored["worst"] = np.maximum(scored.baseline_june_dveg, -scored.baseline_june_dwater)
    ba = FIGS / "before_after"
    ba.mkdir(parents=True, exist_ok=True)
    for r in scored.sort_values("worst", ascending=False).head(8).itertuples():
        before_after(r, ba / f"{r.pond_id}.png")

    rng = np.random.default_rng(0)
    flagged = scored[scored.condition == "needs_maintenance"]
    good = scored[scored.condition == "good"]
    for name, d in (("flagged", flagged), ("good", good)):
        pick = d.iloc[np.sort(rng.choice(len(d), min(10, len(d)), replace=False))] if len(d) else d
        if len(pick):
            check_grid(pick, FIGS / f"phase9_check_{name}.png", f"Visual check: {name} ponds (random ≤ 10)")
    print(f"figures → {ba}/ and {FIGS}/phase9_check_*.png")


if __name__ == "__main__":
    main()
