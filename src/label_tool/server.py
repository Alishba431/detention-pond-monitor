"""Phase 4 labeler: a small local web app for correcting the baseline drafts.

    python -m src.label_tool.server          → open http://localhost:8765

Labels are saved as GeoTIFFs on the clip's grid: data/labels/{pond_id}_{year}.tif
values: 0 bare/other, 1 water, 2 vegetation, 255 ignore (unsure; skipped in training and scoring).
Time spent per pond is logged to data/labels/label_log.csv.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import rasterio
from PIL import Image

logging.getLogger("rasterio._env").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[2]
RAW, MASKS, DRAFTS, LABELS = (ROOT / "data" / d for d in ("raw", "masks", "baseline", "labels"))
SPLITS = ROOT / "data" / "splits.csv"
HTML = Path(__file__).with_name("index.html")
YEAR = 2022
PORT = 8765


def _stretch(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, (2, 98))
    return (np.clip((a - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)


def _png(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def label_path(pid: str, year: int = YEAR) -> Path:
    return LABELS / f"{pid}_{year}.tif"


def tasks() -> list[dict]:
    s = pd.read_csv(SPLITS)
    s = s[s.labeled].copy()
    order = {"train": 0, "val": 1, "test": 2}
    s["o"] = s.split.map(order)
    s = s.sort_values(["o", "pond_id"])
    return [{"pond_id": r.pond_id, "split": r.split, "condition": r.condition_2022,
             "area_m2": r.area_m2, "done": label_path(r.pond_id).exists()} for r in s.itertuples()]


def task(pid: str, draft: bool = False) -> dict:
    with rasterio.open(RAW / f"{pid}_{YEAR}.tif") as src:
        a = src.read().astype(np.float32)
    rgb = np.dstack([_stretch(a[i]) for i in (0, 1, 2)])
    nir = np.dstack([_stretch(a[i]) for i in (3, 0, 1)])
    with rasterio.open(MASKS / f"{pid}_pondmask.tif") as src:
        mask = src.read(1)
    lp = label_path(pid)
    src_path, source = (lp, "saved") if lp.exists() and not draft else (DRAFTS / f"{pid}_{YEAR}.tif", "draft")
    with rasterio.open(src_path) as src:
        lab = src.read(1)
    return {"pond_id": pid, "w": int(a.shape[2]), "h": int(a.shape[1]), "rgb": _png(rgb), "nir": _png(nir),
            "mask": mask.ravel().tolist(), "labels": lab.ravel().tolist(), "source": source}


def save(pid: str, labels: list[int], seconds: float) -> None:
    LABELS.mkdir(parents=True, exist_ok=True)
    with rasterio.open(RAW / f"{pid}_{YEAR}.tif") as src:
        prof = src.profile
        h, w = src.height, src.width
    arr = np.array(labels, dtype=np.uint8).reshape(h, w)
    if not set(np.unique(arr)) <= {0, 1, 2, 255}:
        raise ValueError("unexpected label values")
    prof = prof | {"count": 1, "dtype": "uint8", "nodata": 255, "compress": "lzw", "photometric": "MINISBLACK"}
    with rasterio.open(label_path(pid), "w", **prof) as dst:
        dst.write(arr, 1)
    log = LABELS / "label_log.csv"
    new = not log.exists()
    with open(log, "a") as f:
        if new:
            f.write("pond_id,year,saved_at,seconds,bare,water,veg,ignore\n")
        c = [int((arr == v).sum()) for v in (0, 1, 2, 255)]
        f.write(f"{pid},{YEAR},{time.strftime('%Y-%m-%d %H:%M:%S')},{seconds:.0f},{c[0]},{c[1]},{c[2]},{c[3]}\n")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode())

    def do_GET(self):
        try:
            url = urlparse(self.path)
            self.path, query = url.path, parse_qs(url.query)
            if self.path in ("/", "/index.html"):
                return self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/tasks":
                return self._json(tasks())
            if self.path.startswith("/api/task/"):
                pid = self.path.rsplit("/", 1)[1]
                if pid not in {t["pond_id"] for t in tasks()}:
                    return self._json({"error": "unknown pond"}, 404)
                return self._json(task(pid, draft="draft" in query))
            self._json({"error": "not found"}, 404)
        except Exception as e:
            self._json({"error": str(e)}, 500)

    def do_POST(self):
        try:
            if self.path.startswith("/api/save/"):
                pid = self.path.rsplit("/", 1)[1]
                if pid not in {t["pond_id"] for t in tasks()}:
                    return self._json({"error": "unknown pond"}, 404)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                save(pid, body["labels"], float(body.get("seconds", 0)))
                return self._json({"ok": True})
            self._json({"error": "not found"}, 404)
        except Exception as e:
            self._json({"error": str(e)}, 500)

    def log_message(self, *args):  # keep the terminal quiet
        pass


def main(port: int = PORT):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Labeler running: open http://localhost:{port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
