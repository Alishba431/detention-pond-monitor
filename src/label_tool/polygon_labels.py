"""Blank-canvas polygon labels for the 6 test ponds (reads imagery only, never baseline/RF/U-Net outputs).

Used once, after Phase 8, to relabel the test ponds without any draft (see ROADMAP, Phase 8 follow-up).
Each pond's labels are a list of hand-traced polygons in data/labels_blank/specs/spec_<pid>.json,
traced over the gridded view below, so the labels can be re-made exactly.

  python -m src.label_tool.polygon_labels view <pid>   → /tmp/polygon_labels/<pid>_view.png (true + false colour, 10 px grid)
  python -m src.label_tool.polygon_labels draw <pid>   → /tmp/polygon_labels/<pid>_draw.png (label boundaries over false colour)
  python -m src.label_tool.polygon_labels save <pid>   → data/labels_blank/<pid>_2022.tif (+ label_log.csv)

spec: {"base": 2, "layers": [{"cls": 1, "poly": [[x, y], ...]}, {"cls": 0, "px": [[x, y], ...]}, ...]}
  base = class for every pixel of the labeling area first; layers are painted in order (later wins).
  x = column, y = row, in clip pixels.
"""
import json, sys, time
from pathlib import Path
import numpy as np, rasterio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[2]
from src.label_tool.server import region  # pond + 5 m area, same as the labeler

OUT = ROOT / "data" / "labels_blank"
SPECS = OUT / "specs"
S = Path("/tmp/polygon_labels")
S.mkdir(parents=True, exist_ok=True)


def load(pid):
    with rasterio.open(ROOT / f"data/raw/{pid}_2022.tif") as s:
        a = s.read().astype(np.float32); prof = s.profile
        reg = region(pid, s.transform, (s.height, s.width))
    with rasterio.open(ROOT / f"data/masks/{pid}_pondmask.tif") as s:
        m = s.read(1)
    return a, prof, reg, m


def st(x):
    lo, hi = np.percentile(x, (2, 98)); return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def grid(ax, h, w):
    for v in range(0, w + 1, 10):
        ax.axvline(v - 0.5, color="white", lw=0.3, alpha=0.6)
    for v in range(0, h + 1, 10):
        ax.axhline(v - 0.5, color="white", lw=0.3, alpha=0.6)
    ax.set_xticks(range(0, w, 10)); ax.set_yticks(range(0, h, 10)); ax.tick_params(labelsize=6)


def bbox(reg, pad=4):
    ys, xs = np.nonzero(reg)
    return max(ys.min() - pad, 0), ys.max() + pad + 1, max(xs.min() - pad, 0), xs.max() + pad + 1


def view(pid):
    a, _, reg, m = load(pid)
    y0, y1, x0, x1 = bbox(reg)
    h, w = a.shape[1:]
    fig, ax = plt.subplots(1, 2, figsize=(16, 8.5))
    for k, (img, t) in enumerate([(np.dstack([st(a[0]), st(a[1]), st(a[2])]), "true colour"),
                                  (np.dstack([st(a[3]), st(a[0]), st(a[1])]), "false colour (NIR-R-G)")]):
        ax[k].imshow(img, interpolation="nearest")
        ax[k].contour(reg, levels=[0.5], colors="magenta", linewidths=0.8)
        ax[k].contour(m, levels=[0.5], colors="yellow", linewidths=0.6, linestyles="--")
        grid(ax[k], h, w); ax[k].set_xlim(x0 - 0.5, x1 - 0.5); ax[k].set_ylim(y1 - 0.5, y0 - 0.5)
        ax[k].set_title(f"{pid} {t} (magenta = labeling area, yellow = pond)", fontsize=9)
    fig.tight_layout(); fig.savefig(S / f"{pid}_view.png", dpi=90); plt.close(fig)


def rasterise(pid):
    a, _, reg, m = load(pid)
    spec = json.loads((SPECS / f"spec_{pid}.json").read_text())
    h, w = reg.shape
    lab = np.where(reg == 1, spec["base"], 255).astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.c_[xx.ravel(), yy.ravel()]
    for L in spec["layers"]:
        if "poly" in L:
            inside = MPath(L["poly"]).contains_points(pts, radius=0.01).reshape(h, w)
        else:
            inside = np.zeros((h, w), bool)
            for x, y in L["px"]:
                inside[y, x] = True
        lab[inside & (reg == 1)] = L["cls"]
    return a, reg, m, lab


def draw(pid):
    a, reg, m, lab = rasterise(pid)
    y0, y1, x0, x1 = bbox(reg)
    h, w = reg.shape
    fc = np.dstack([st(a[3]), st(a[0]), st(a[1])])
    col = np.zeros((h, w, 4))
    for v, c in {0: (0.85, 0.65, 0.38), 1: (0.12, 0.44, 1), 2: (0.18, 0.8, 0.25), 255: (1, 0.17, 0.84)}.items():
        col[(lab == v) & (reg == 1)] = (*c, 1)
    fig, ax = plt.subplots(1, 2, figsize=(16, 8.5))
    ax[0].imshow(fc, interpolation="nearest")
    for v, c in ((1, "cyan"), (0, "orange"), (2, "lime"), (255, "magenta")):
        if ((lab == v) & (reg == 1)).any():
            ax[0].contour(((lab == v) & (reg == 1)).astype(float), levels=[0.5], colors=c, linewidths=1.0)
    ax[1].imshow(col, interpolation="nearest")
    for k in (0, 1):
        ax[k].contour(m, levels=[0.5], colors="yellow", linewidths=0.6, linestyles="--")
        grid(ax[k], h, w); ax[k].set_xlim(x0 - 0.5, x1 - 0.5); ax[k].set_ylim(y1 - 0.5, y0 - 0.5)
    n = {k: int(((lab == v) & (reg == 1)).sum()) for k, v in (("bare", 0), ("water", 1), ("veg", 2), ("ignore", 255))}
    ax[0].set_title(f"{pid} labels over false colour  {n}", fontsize=9); ax[1].set_title("labels", fontsize=9)
    fig.tight_layout(); fig.savefig(S / f"{pid}_draw.png", dpi=90); plt.close(fig)
    print(n)


def save(pid):
    a, reg, m, lab = rasterise(pid)
    _, prof, _, _ = load(pid)
    OUT.mkdir(parents=True, exist_ok=True)
    prof = prof | {"count": 1, "dtype": "uint8", "nodata": 255, "compress": "lzw", "photometric": "MINISBLACK"}
    with rasterio.open(OUT / f"{pid}_2022.tif", "w", **prof) as d:
        d.write(lab, 1)
    log = OUT / "label_log.csv"; new = not log.exists()
    c = [int(((lab == v) & (reg == 1)).sum()) for v in (0, 1, 2, 255)]
    with open(log, "a") as f:
        if new:
            f.write("pond_id,year,saved_at,start,bare,water,veg,ignore\n")
        f.write(f"{pid},2022,{time.strftime('%Y-%m-%d %H:%M:%S')},blank,{c[0]},{c[1]},{c[2]},{c[3]}\n")
    print("saved", c)


if __name__ == "__main__":
    {"view": view, "draw": draw, "save": save}[sys.argv[1]](sys.argv[2])
