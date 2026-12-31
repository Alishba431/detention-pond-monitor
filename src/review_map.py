"""Phase 1 spot-check: a satellite map of every candidate pond and a review sheet.

Usage (from the repo root):
    python -m src.review_map
    → results/ponds_review_map.html   open in a browser
    → data/pond_review.csv            fill in `keep` (y/n) and `note`

Rows already filled in pond_review.csv are kept when this is re-run.
"""
from __future__ import annotations

from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd

PONDS = Path("data/ponds.geojson")
REVIEW = Path("data/pond_review.csv")
MAP_OUT = Path("results/ponds_review_map.html")

COLOURS = {
    "basin=detention": "#ff7f0e",
    "basin=retention": "#1f77b4",
    "basin=infiltration": "#9467bd",
    "water=basin": "#17becf",
    "landuse=basin": "#bcbd22",
    "water=pond": "#e377c2",
}


def build_review_sheet(ponds: gpd.GeoDataFrame) -> pd.DataFrame:
    sheet = ponds[["pond_id", "county", "tag_class", "area_m2", "osm_url"]].copy()
    sheet["keep"] = ""
    sheet["note"] = ""
    if REVIEW.exists():
        old = pd.read_csv(REVIEW, dtype=str).fillna("")
        old = old.set_index("pond_id")[["keep", "note"]]
        sheet = sheet.set_index("pond_id")
        sheet.update(old)
        sheet = sheet.reset_index()
    return sheet


def build_map(ponds: gpd.GeoDataFrame, sheet: pd.DataFrame) -> folium.Map:
    ponds = ponds.to_crs("EPSG:4326").merge(sheet[["pond_id", "keep"]], on="pond_id")
    c = ponds.union_all().centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=10, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite", max_zoom=21,
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OSM").add_to(m)

    for tag, group in ponds.groupby("tag_class"):
        fg = folium.FeatureGroup(name=f"{tag} ({len(group)})")
        colour = COLOURS.get(tag, "#d62728")
        for _, r in group.iterrows():
            status = {"y": "✅ keep", "n": "❌ drop"}.get(str(r.keep).lower(), "not reviewed")
            popup = (
                f"<b>{r.pond_id}</b><br>{r.tag_class}<br>{r.area_m2:,.0f} m²<br>"
                f"{r.county}<br>{status}<br><a href='{r.osm_url}' target='_blank'>OSM</a>"
            )
            folium.GeoJson(
                r.geometry.__geo_interface__,
                style_function=lambda _, col=colour: {"color": col, "weight": 3, "fillOpacity": 0.1},
                tooltip=f"{r.pond_id} · {r.area_m2:,.0f} m²",
                popup=folium.Popup(popup, max_width=250),
            ).add_to(fg)
        fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def main():
    ponds = gpd.read_file(PONDS)
    sheet = build_review_sheet(ponds)
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(REVIEW, index=False)
    MAP_OUT.parent.mkdir(parents=True, exist_ok=True)
    build_map(ponds, sheet).save(MAP_OUT)
    done = (sheet.keep.str.lower().isin(["y", "n"])).sum()
    print(f"{len(sheet)} ponds, {done} reviewed → {REVIEW}, map → {MAP_OUT}")


if __name__ == "__main__":
    main()
