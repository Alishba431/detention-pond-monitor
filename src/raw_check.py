"""Phase 2 checks: validate downloaded NAIP clips and rasterize each pond's outline onto its grid.

    python -m src.raw_check                       # uses data/raw, writes data/masks + data/raw_check.csv
    python -m src.raw_check --raw /path/to/raw    # e.g. a synced Google Drive folder

Checks per clip: 4 bands, uint8, EPSG:26916, 1 m pixels, not mostly empty, NIR not all zero,
and the same grid (shape + transform) for every year of a pond.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

from src.config import EXPORT_SCALE_M, UTM_CRS

# Earth Engine writes 4-band TIFFs tagged as RGB; GDAL warns that the 4th (NIR) band is
# "ExtraSamples" on every read. Harmless, so silence it.
logging.getLogger("rasterio._env").setLevel(logging.ERROR)

EMPTY_FRAC_MAX = 0.05  # more than 5% all-zero pixels → probably the edge of NAIP coverage


def check_clip(path: Path) -> dict:
    pond_id, year = path.stem.rsplit("_", 1)
    rec = {"pond_id": pond_id, "year": int(year), "file": path.name}
    with rasterio.open(path) as src:
        a = src.read()
        rec.update(
            bands=src.count, dtype=str(src.dtypes[0]), crs=str(src.crs),
            res=round(src.res[0], 3), height=src.height, width=src.width,
            transform=tuple(round(v, 3) for v in src.transform[:6]),
        )
    empty = (a == 0).all(axis=0).mean()
    rec["empty_frac"] = round(float(empty), 4)
    rec["nir_mean"] = round(float(a[3].mean()), 1) if a.shape[0] >= 4 else np.nan
    problems = []
    if rec["bands"] != 4: problems.append(f"{rec['bands']} bands")
    if rec["dtype"] != "uint8": problems.append(rec["dtype"])
    if rec["crs"] != UTM_CRS: problems.append(rec["crs"])
    if abs(rec["res"] - EXPORT_SCALE_M) > 1e-3: problems.append(f"res {rec['res']}")
    if empty > EMPTY_FRAC_MAX: problems.append(f"{empty:.0%} empty")
    if rec["bands"] >= 4 and rec["nir_mean"] == 0: problems.append("NIR all zero")
    rec["problems"] = "; ".join(problems)
    return rec


def write_mask(pond_geom, ref_clip: Path, out: Path) -> float:
    """1 inside the pond polygon, 0 outside, on the clip's pixel grid. Returns pond pixel count."""
    with rasterio.open(ref_clip) as src:
        mask = rasterize([(pond_geom, 1)], out_shape=(src.height, src.width),
                         transform=src.transform, fill=0, dtype="uint8", all_touched=False)
        profile = src.profile | {"count": 1, "dtype": "uint8", "nodata": None, "compress": "lzw"}
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(mask, 1)
    return int(mask.sum())


def main(raw="data/raw", masks="data/masks", ponds="data/ponds.geojson", report="data/raw_check.csv"):
    raw, masks = Path(raw), Path(masks)
    masks.mkdir(parents=True, exist_ok=True)
    clips = sorted(raw.glob("*_*.tif"))
    if not clips:
        print(f"no clips in {raw}")
        return None
    df = pd.DataFrame([check_clip(p) for p in clips])

    # Every year of one pond must share the same grid, or before/after comparisons are off by pixels.
    grid = df.groupby("pond_id")[["height", "width", "transform"]].nunique().max(axis=1)
    bad = set(grid[grid > 1].index)
    df.loc[df.pond_id.isin(bad), "problems"] = df.problems + "; grid differs between years"

    geoms = gpd.read_file(ponds).to_crs(UTM_CRS).set_index("pond_id").geometry
    px = {}
    for pid, g in df.groupby("pond_id"):
        if pid in geoms.index:
            px[pid] = write_mask(geoms[pid], raw / g.file.iloc[0], masks / f"{pid}_pondmask.tif")
    df["pond_pixels"] = df.pond_id.map(px)

    df.to_csv(report, index=False)
    print(f"{len(df)} clips, {df.pond_id.nunique()} ponds, years {sorted(df.year.unique())}")
    print(f"clips with problems: {(df.problems != '').sum()}")
    if (df.problems != "").any():
        print(df.loc[df.problems != "", ["file", "problems"]].to_string(index=False))
    print(f"masks → {masks}, report → {report}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--masks", default="data/masks")
    a = ap.parse_args()
    main(a.raw, a.masks)
