"""Phase 10: interactive condition map and a static overview figure.

    python -m src.pond_map
    → results/pond_map.html                        Folium map: ponds coloured by condition, popup with
                                                   fractions per year and a 2010 | 2022 thumbnail
    → results/figures/phase10_condition_overview.png  static version for the README
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.indices import read_clip, read_mask

RAW, MASKS = Path("data/raw"), Path("data/masks")
OUT = Path("results/pond_map.html")
FIG = Path("results/figures/phase10_condition_overview.png")
COLOURS = {"needs_maintenance": "#d62728", "watch": "#ff7f0e", "good": "#2ca02c",
           "other_change": "#1f77b4", "too_new": "#7f7f7f"}
LABELS = {"needs_maintenance": "Needs maintenance", "watch": "Watch", "good": "Good",
          "other_change": "Other change (e.g. built after 2010)", "too_new": "Too new to compare"}
YEARS = [2010, 2013, 2015, 2017, 2018, 2020, 2022]


def stretch(a):
    lo, hi = np.percentile(a, (2, 98))
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def thumbnail(pid: str, years=(2010, 2022)) -> str:
    fig, ax = plt.subplots(1, len(years), figsize=(2.2 * len(years), 2.2))
    m = read_mask(MASKS / f"{pid}_pondmask.tif")
    for a, y in zip(ax, years):
        raw, _ = read_clip(RAW / f"{pid}_{y}.tif")
        a.imshow(np.dstack([stretch(raw[3]), stretch(raw[0]), stretch(raw[1])]))
        a.contour(m, levels=[0.5], colors="yellow", linewidths=0.6)
        a.set_title(str(y), fontsize=8); a.axis("off")
    fig.tight_layout(pad=0.2)
    buf = io.BytesIO(); fig.savefig(buf, format="jpg", dpi=60, pil_kwargs={"quality": 70}); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def popup_html(r, fr: pd.DataFrame) -> str:
    f = fr[(fr.pond_id == r.pond_id) & (fr.method == "baseline")].set_index("year")
    rows = "".join(f"<tr><td>{y}</td><td>{f.loc[y, 'water_frac']:.0%}</td><td>{f.loc[y, 'veg_frac']:.0%}</td>"
                   f"<td>{f.loc[y, 'bare_frac']:.0%}</td></tr>" for y in YEARS)
    change = ""
    if r.condition != "too_new":
        change = (f"June {int(r.baseline_june_from)}→2022: vegetation {r.baseline_june_dveg * 100:+.0f} pp, "
                  f"water {r.baseline_june_dwater * 100:+.0f} pp<br>confidence: <b>{r.confidence}</b> "
                  f"(RF says {r.rf_june_cat.replace('_', ' ')})<br>")
    return (f"<div style='font-family:sans-serif;font-size:12px;width:300px'>"
            f"<b>{r.pond_id}</b> · {r.county}<br><b style='color:{COLOURS[r.condition]}'>{LABELS[r.condition]}</b><br>"
            f"{change}<img src='data:image/jpeg;base64,{thumbnail(r.pond_id)}' width='290'><br>"
            f"<table style='font-size:11px;width:100%'><tr><th>Year</th><th>Water</th><th>Veg</th><th>Bare</th></tr>{rows}</table>"
            f"<span style='font-size:10px;color:#666'>Shares inside the pond outline (threshold baseline). "
            f"June: 2010, 2013, 2022; Sept: 2015–2020. Never compare June with September.</span><br>"
            f"<a href='https://www.openstreetmap.org/way/{r.pond_id[1:]}' target='_blank'>OSM</a></div>")


def main():
    ponds = gpd.read_file("data/ponds.geojson")
    cond = pd.read_csv("results/pond_condition.csv")
    fr = pd.read_csv("results/pond_fractions_all.csv")
    g = ponds.merge(cond, on="pond_id").to_crs("EPSG:4326")
    assert len(g) == len(cond), "every scored pond needs a polygon"

    c = g.union_all().centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=10, tiles=None)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Satellite", max_zoom=21).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OSM", show=False).add_to(m)
    for cat in COLOURS:
        sub = g[g.condition == cat]
        fg = folium.FeatureGroup(name=f"{LABELS[cat]} ({len(sub)})")
        for r in sub.itertuples():
            col = COLOURS[cat]
            folium.GeoJson(r.geometry.__geo_interface__,
                           style_function=lambda _, col=col: {"color": col, "weight": 2, "fillOpacity": 0.35}).add_to(fg)
            pt = r.geometry.representative_point()
            folium.CircleMarker([pt.y, pt.x], radius=6 if r.confidence == "high" else 4, color=col, fill=True,
                                fill_opacity=0.9 if r.confidence == "high" else 0.4,
                                popup=folium.Popup(popup_html(r, fr), max_width=320),
                                tooltip=f"{r.pond_id}: {LABELS[cat]}").add_to(fg)
        fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    legend = "".join(f"<div><span style='color:{COLOURS[k]}'>●</span> {LABELS[k]}</div>" for k in COLOURS)
    m.get_root().html.add_child(folium.Element(
        f"<div style='position:fixed;bottom:20px;left:20px;z-index:999;background:white;padding:8px;"
        f"font:12px sans-serif;border-radius:4px'><b>Pond condition, 2010→2022</b>{legend}"
        f"<div style='color:#666'>big dot = high confidence (RF agrees)</div></div>"))
    m.save(str(OUT))
    print(f"map → {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")

    # static overview for the README
    pts = g.copy(); pts["geometry"] = g.geometry.representative_point()
    fig, ax = plt.subplots(figsize=(7, 7))
    for cat in ["good", "other_change", "too_new", "watch", "needs_maintenance"]:
        s = pts[pts.condition == cat]
        hi = s[s.confidence == "high"]
        ax.scatter(s.geometry.x, s.geometry.y, s=18, c=COLOURS[cat], alpha=0.45, label=f"{LABELS[cat]} ({len(s)})")
        ax.scatter(hi.geometry.x, hi.geometry.y, s=40, c=COLOURS[cat], edgecolors="black", linewidths=0.6)
    ax.set(xlabel="longitude", ylabel="latitude", title="Detention pond condition, Milwaukee region (2010→2022)")
    ax.set_aspect(1 / np.cos(np.radians(c.y)))
    ax.legend(fontsize=8, loc="lower left", title="outlined = high confidence", title_fontsize=8)
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(FIG, dpi=130)
    print(f"figure → {FIG}")


if __name__ == "__main__":
    main()
