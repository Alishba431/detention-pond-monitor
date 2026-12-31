"""Phase 1: fetch stormwater detention/retention basin polygons from OpenStreetMap.

Usage (from the repo root):
    python -m src.osm_ponds            # writes data/ponds.geojson
"""
from __future__ import annotations

import time
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import pandas as pd

from src.config import COUNTIES, UTM_CRS

# OSM tags that mark stormwater basins.
TAGS = {
    "landuse": ["basin"],
    "basin": ["detention", "retention", "infiltration", "stormwater"],
    "water": ["basin"],
}

MIN_AREA_M2 = 200        # smaller than this is a few NAIP pixels: useless
MAX_AREA_M2 = 50_000     # 5 ha; larger ones are usually lakes or quarries
CONTAINED_FRAC = 0.8     # drop a polygon if this share of it lies inside another kept polygon

KEEP_COLS = ["landuse", "basin", "water", "natural", "name", "operator", "intermittent"]


def fetch(places: list[str] = COUNTIES, tags: dict = TAGS) -> gpd.GeoDataFrame:
    """Download basin features for each place and combine them."""
    frames = []
    for place in places:
        for attempt in range(4):
            try:
                gdf = ox.features_from_place(place, tags)
                break
            except Exception as e:  # Overpass is a shared public server and refuses when busy
                if attempt == 3:
                    raise
                wait = 30 * (attempt + 1)
                print(f"{place}: Overpass error ({type(e).__name__}), retrying in {wait}s")
                time.sleep(wait)
        gdf["county"] = place.split(",")[0]
        frames.append(gdf)
        print(f"{place}: {len(gdf)} features")
    gdf = pd.concat(frames)
    # A feature on a county border can come back twice.
    gdf = gdf[~gdf.index.duplicated(keep="first")]
    return gdf


def tag_class(row) -> str:
    """Which tag made this a candidate, most specific first."""
    if row.get("basin") in ("detention", "retention", "infiltration", "stormwater"):
        return f"basin={row['basin']}"
    if row.get("water") == "basin":
        return "water=basin"
    return "landuse=basin"


def clean(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Keep polygons, compute area, filter by size, drop nested duplicates, assign ids."""
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    n_poly = len(gdf)

    gdf = gdf.to_crs(UTM_CRS)
    gdf["geometry"] = gdf.geometry.make_valid()
    gdf["area_m2"] = gdf.geometry.area.round(1)

    gdf = gdf[(gdf.area_m2 >= MIN_AREA_M2) & (gdf.area_m2 <= MAX_AREA_M2)].copy()
    n_size = len(gdf)

    # e.g. a landuse=basin outline with a water=basin polygon inside it: keep the outer one.
    gdf = gdf.sort_values("area_m2", ascending=False)
    kept = []
    sindex_geoms = []
    for idx, geom in zip(gdf.index, gdf.geometry):
        inside = any(
            geom.intersection(k).area / geom.area >= CONTAINED_FRAC
            for k in sindex_geoms
            if k.intersects(geom)
        )
        if not inside:
            kept.append(idx)
            sindex_geoms.append(geom)
    gdf = gdf.loc[kept].copy()

    gdf["tag_class"] = gdf.apply(tag_class, axis=1)
    # Stable id from the OSM element: w123 = way, r456 = relation.
    gdf["pond_id"] = [f"{el[0]}{osm_id}" for el, osm_id in gdf.index]
    gdf["osm_url"] = [f"https://www.openstreetmap.org/{el}/{osm_id}" for el, osm_id in gdf.index]

    cols = ["pond_id", "county", "tag_class", "area_m2", "osm_url"]
    cols += [c for c in KEEP_COLS if c in gdf.columns]
    gdf = gdf.reset_index(drop=True)[cols + ["geometry"]].sort_values("pond_id")

    print(f"polygons: {n_poly} → size filter: {n_size} → after removing nested: {len(gdf)}")
    return gdf.reset_index(drop=True)


def main(out: Path = Path("data/ponds.geojson")) -> gpd.GeoDataFrame:
    ponds = clean(fetch())
    out.parent.mkdir(parents=True, exist_ok=True)
    ponds.to_crs("EPSG:4326").to_file(out, driver="GeoJSON")
    print(f"saved {len(ponds)} ponds → {out}")
    print(ponds.groupby(["county", "tag_class"]).size().to_string())
    return ponds


if __name__ == "__main__":
    main()
