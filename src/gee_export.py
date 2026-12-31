"""Phase 2: download NAIP clips (R, G, B, NIR) around each pond from Earth Engine.

Instead of queuing hundreds of Export.toDrive tasks, each small clip is fetched directly
with getDownloadURL, which is synchronous, resumable (existing files are skipped) and works
in Colab or locally. Clips are tiny (median pond + buffer is roughly 100×100 px).

    import ee; ee.Initialize(project=GEE_PROJECT)
    from src import gee_export
    gee_export.band_report()                       # which years have NIR?
    gee_export.export_all(out_dir="data/raw", years=[2022, 2013, 2010])
"""
from __future__ import annotations

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd
import requests

from src.config import EXPORT_SCALE_M, NAIP_BANDS, NAIP_COLLECTION, POND_BUFFER_M, UTM_CRS

PONDS = Path("data/ponds.geojson")
REVIEW = Path("data/pond_review.csv")


# ---------------------------------------------------------------- ponds
def load_ponds(ponds_path=PONDS, review_path=REVIEW) -> gpd.GeoDataFrame:
    """All ponds except those marked keep=n in the review sheet, in UTM."""
    ponds = gpd.read_file(ponds_path).to_crs(UTM_CRS)
    if Path(review_path).exists():
        review = pd.read_csv(review_path, dtype=str).fillna("")
        dropped = set(review.loc[review.keep.str.strip().str.lower() == "n", "pond_id"])
        ponds = ponds[~ponds.pond_id.isin(dropped)]
        print(f"{len(dropped)} ponds dropped by review, {len(ponds)} to export")
    return ponds.reset_index(drop=True)


def export_box(geom) -> list[float]:
    """Buffered bounding box in UTM, snapped outward to whole metres so every year shares one grid."""
    minx, miny, maxx, maxy = geom.buffer(POND_BUFFER_M).bounds
    s = EXPORT_SCALE_M
    return [(minx // s) * s, (miny // s) * s, -(-maxx // s) * s, -(-maxy // s) * s]


# ---------------------------------------------------------------- NAIP
def naip_year(year: int, region: ee.Geometry) -> ee.ImageCollection:
    return (ee.ImageCollection(NAIP_COLLECTION)
            .filterBounds(region)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01"))


def band_report(ponds: gpd.GeoDataFrame | None = None) -> pd.DataFrame:
    """For each NAIP year over the study area: number of images, band sets, months."""
    ponds = load_ponds() if ponds is None else ponds
    b = ponds.to_crs("EPSG:4326").total_bounds
    region = ee.Geometry.Rectangle(list(b))
    col = ee.ImageCollection(NAIP_COLLECTION).filterBounds(region)
    info = col.map(lambda im: ee.Feature(None, {
        "year": ee.Date(im.get("system:time_start")).get("year"),
        "month": ee.Date(im.get("system:time_start")).get("month"),
        "bands": im.bandNames().join(","),
    })).getInfo()["features"]
    df = pd.DataFrame([f["properties"] for f in info])
    rep = df.groupby("year").agg(
        n_images=("bands", "size"),
        band_sets=("bands", lambda s: sorted(set(s))),
        months=("month", lambda s: sorted(set(s))),
    )
    rep["has_nir"] = rep.band_sets.apply(lambda sets: all("N" in x.split(",") for x in sets))
    return rep


def clip_image(year: int, box: list[float]) -> tuple[ee.Image, ee.Geometry]:
    region = ee.Geometry.Rectangle(box, proj=UTM_CRS, geodesic=False)
    img = naip_year(year, region).mosaic().select(NAIP_BANDS).toUint8()
    return img, region


def download_one(pond_id: str, year: int, box: list[float], out_dir: Path, retries: int = 3) -> dict:
    out = out_dir / f"{pond_id}_{year}.tif"
    rec = {"pond_id": pond_id, "year": year, "file": out.name}
    if out.exists():
        return {**rec, "status": "exists"}
    for attempt in range(retries):
        try:
            img, region = clip_image(year, box)
            col = naip_year(year, region)
            dates = col.aggregate_array("system:time_start").getInfo()
            if not dates:
                return {**rec, "status": "no_image"}
            url = img.getDownloadURL({
                "region": region, "crs": UTM_CRS, "scale": EXPORT_SCALE_M,
                "format": "GEO_TIFF", "filePerBand": False,
            })
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            data = r.content
            if data[:2] == b"PK":  # some API versions return a zip
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    data = z.read([n for n in z.namelist() if n.endswith(".tif")][0])
            out.write_bytes(data)
            acq = sorted({time.strftime("%Y-%m-%d", time.gmtime(t / 1000)) for t in dates})
            return {**rec, "status": "ok", "acq_dates": ";".join(acq)}
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:200]
            time.sleep(5 * (attempt + 1))
    return {**rec, "status": "error", "error": err}


def export_all(out_dir="data/raw", years=(2022,), workers: int = 8,
               ponds: gpd.GeoDataFrame | None = None, manifest="data/raw_manifest.csv") -> pd.DataFrame:
    """Download every pond × year. Safe to re-run: finished files are skipped."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ponds = load_ponds() if ponds is None else ponds
    jobs = [(p.pond_id, y, export_box(p.geometry)) for p in ponds.itertuples() for y in years]
    print(f"{len(jobs)} clips ({len(ponds)} ponds × {len(years)} years) → {out_dir}")

    results = []
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(download_one, pid, y, box, out_dir) for pid, y, box in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            results.append(f.result())
            if i % 25 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)}")

    df = pd.DataFrame(results).sort_values(["pond_id", "year"])
    manifest = Path(manifest)
    if manifest.exists():  # keep earlier rows (e.g. acquisition dates) for files skipped this run
        old = pd.read_csv(manifest)
        df = pd.concat([old, df]).sort_values("status", key=lambda s: s.eq("exists"))
        df = df.drop_duplicates(["pond_id", "year"], keep="first").sort_values(["pond_id", "year"])
    df.to_csv(manifest, index=False)
    print(df.status.value_counts().to_string())
    return df
