"""Spectral indices and the Phase 3 threshold baseline.

Classes (see src/config.CLASSES): 0 = bare/other, 1 = water, 2 = vegetation.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import rasterio

logging.getLogger("rasterio._env").setLevel(logging.ERROR)

BARE, WATER, VEG = 0, 1, 2


def read_clip(path) -> tuple[np.ndarray, dict]:
    """Return (4, H, W) float32 array in band order R, G, B, N, plus the raster profile."""
    with rasterio.open(path) as src:
        return src.read().astype(np.float32), src.profile


def read_mask(path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype(bool)


def ndvi(a: np.ndarray) -> np.ndarray:
    """(NIR − R) / (NIR + R): high = green vegetation."""
    a = np.asarray(a, dtype=np.float32)  # uint8 input would wrap around in N − R
    r, n = a[0], a[3]
    return np.where(n + r > 0, (n - r) / (n + r + 1e-6), 0).astype(np.float32)


def ndwi(a: np.ndarray) -> np.ndarray:
    """McFeeters NDWI (G − NIR) / (G + NIR): high = open water."""
    a = np.asarray(a, dtype=np.float32)
    g, n = a[1], a[3]
    return np.where(g + n > 0, (g - n) / (g + n + 1e-6), 0).astype(np.float32)


def nir_norm(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """NIR scaled 0–1 using the year's 2nd/98th percentiles, so "dark" means the same in every year."""
    return np.clip((a[3] - lo) / (hi - lo), 0, 1)


def classify(a: np.ndarray, nir_lo: float, nir_hi: float, t_nir: float, t_veg: float) -> np.ndarray:
    """Phase 3 baseline rule (see ROADMAP decisions log for why):

    water      = normalised NIR < t_nir          (water absorbs NIR, so it is dark)
    vegetation = not water and raw NDVI > t_veg  (t_veg chosen per year by Otsu)
    bare/other = everything else
    """
    n = nir_norm(a, nir_lo, nir_hi)
    out = np.full(n.shape, BARE, dtype=np.uint8)
    out[(n >= t_nir) & (ndvi(a) > t_veg)] = VEG
    out[n < t_nir] = WATER
    return out


def fractions(pred: np.ndarray, pond_mask: np.ndarray) -> dict:
    """Share of each class inside the pond polygon."""
    inside = pred[pond_mask]
    n = max(inside.size, 1)
    return {
        "water_frac": float((inside == WATER).sum() / n),
        "veg_frac": float((inside == VEG).sum() / n),
        "bare_frac": float((inside == BARE).sum() / n),
        "pond_pixels": int(inside.size),
    }


def write_pred(pred: np.ndarray, profile: dict, out: Path) -> None:
    prof = profile | {"count": 1, "dtype": "uint8", "nodata": None, "compress": "lzw", "photometric": "MINISBLACK"}
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(pred, 1)


def otsu(values: np.ndarray, bins: int = 256, lo: float = -1, hi: float = 1) -> float:
    """Otsu's threshold: the cut that best separates the values into two groups."""
    hist, edges = np.histogram(values, bins=bins, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between)])
