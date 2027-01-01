# Detention Pond Monitor

Automated condition assessment of stormwater detention ponds around Milwaukee, WI, from NAIP aerial imagery (1 m, R/G/B/NIR).

Every pixel inside a pond is classified as **open water**, **vegetation** or **bare ground/sediment**. Comparing NAIP years from 2010 to 2022 then flags ponds that are overgrowing, drying out or filling with sediment, which are the usual signs that a pond needs maintenance.

**[Interactive condition map](results/pond_map.html)** (download and open in a browser) · **[Write-up](docs/writeup.md)** · **[Roadmap and decisions log](ROADMAP.md)**

![Condition map](results/figures/phase10_map_screenshot.jpg)

## Results

### 1. Segmentation: three methods on 6 held-out test ponds (2022, original labels)

| Method | mIoU (95% CI over ponds) | IoU bare | IoU water | IoU veg |
|---|---|---|---|---|
| NDVI / NIR threshold baseline | 0.922 (0.83–0.99) | 0.902 | 0.939 | 0.927 |
| Random Forest (per-pixel spectral + texture features) | 0.861 (0.77–0.94) | 0.865 | 0.897 | 0.819 |
| U-Net (ResNet18 encoder, ImageNet weights) | 0.719 (0.59–0.84) | 0.604 | 0.874 | 0.680 |

**These scores cannot rank the methods.** Every label was corrected from an automatic draft, and each split agrees most with the method that drafted it: the Random Forest wins on validation (RF drafts), the baseline on test (baseline drafts). To check this, the 6 test ponds were relabeled from a blank canvas, by tracing polygons over the imagery with no draft shown:

| Method | mIoU vs blank-canvas labels | … with the rule "NDVI < 0 is not vegetation" applied |
|---|---|---|
| Threshold baseline | 0.661 | 0.805 |
| Random Forest | 0.672 | 0.748 |
| U-Net | 0.710 | 0.658 |

The two label versions agree on only 86% of pixels (mIoU 0.71), and the ranking flips depending on how the 1–3 px pond edges are labeled. With 6 test ponds, the differences between methods are inside the label noise. All labels (both versions) were made by an AI assistant (Claude), following [docs/labeling_rules.md](docs/labeling_rules.md), and **no person has checked them yet**.

More detail, per-pond scores and failure cases: [results/metrics.md](results/metrics.md) and [results/metrics_blank.md](results/metrics_blank.md).

![Test ponds: label vs three methods](results/figures/phase8_test_comparison.png)

### 2. Condition, 2010 → 2022 (109 ponds)

The comparison runs from each pond's first built June image (2010 or 2013) to June 2022. June and September images are never compared with each other.

| Condition | Rule | Ponds | High confidence¹ |
|---|---|---|---|
| Needs maintenance | vegetation +20 points or water −20 points | 13 | 5 |
| Watch | 10–20 point change | 9 | 1 |
| Other change | large change that is not decline (mostly ponds built after 2010) | 49 | 49 |
| Good | < 10 point change | 34 | 19 |
| Too new to compare | built after 2013 | 4 | – |

¹ The Random Forest, run on the same years, gives the same category.

Visual check ([results/phase9_visual_check.csv](results/phase9_visual_check.csv)): 4 of 5 high-confidence maintenance flags are real changes, and 8 of 10 randomly chosen "good" ponds are stable. Low-confidence flags are often caused by tree shadow, so treat them as "check by eye".

![Before/after example](results/figures/before_after/w561838028.png)

## Data

* **Pond locations:** OpenStreetMap (`basin=detention`, `basin=retention`, `water=basin`, …) in Milwaukee, Waukesha, Ozaukee, Washington and Racine counties. 110 candidates were reviewed by eye and 109 kept.
* **Imagery:** NAIP via Google Earth Engine, clipped to pond + 25 m on a UTM 16N (EPSG:26916) 1 m grid. Years with NIR: June 2010, 2013, 2022; July–September 2015, 2017, 2018, 2020.
* **Labels:** 36 ponds (24 train / 6 val / 6 test, split by pond), 2022 only, classes bare / water / vegetation / ignore.

## How to reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Earth Engine needs a Google Cloud project registered for Earth Engine; put its ID in `src/config.py`. Then run these steps from the repo root, in order:

| Phase | Command | Output |
|---|---|---|
| 1 Ponds | `python -m src.osm_ponds` then `python -m src.review_map` (fill in `keep` in `data/pond_review.csv`) | `data/ponds.geojson`, review map |
| 2 Imagery | `notebooks/02_gee_export.ipynb` (Colab) or `src.gee_export` locally; then `python -m src.raw_check` | `data/raw/`, `data/masks/`, manifests |
| 3 Baseline | `python -m src.baseline` | `data/baseline/`, `results/baseline_*` |
| 4 Splits + labels | `python -m src.make_splits`; `python -m src.label_tool.server` (labeling tool at http://localhost:8765); `python -m src.draft_model` for model drafts | `data/splits.csv`, `data/labels/` (in git) |
| 8b Blank relabel | `python -m src.label_tool.polygon_labels save <pond>` (rebuilds from `data/labels_blank/specs/`); `python -m src.evaluate --blank` | `data/labels_blank/`, `results/*_blank*` |
| 5 Patches | `python -m src.make_patches` | `data/patches/` |
| 6 Random Forest | `python -m src.rf_model` | `models/rf.pkl`, `results/rf_*` |
| 7 U-Net | `python -m src.unet` (CPU, ~40 min; uses a GPU if present) | `models/unet_best.pt`, `results/unet_*` |
| 8 Evaluation | `python -m src.evaluate` | `results/metrics*`, comparison figure |
| 9 Change | `python -m src.change` | `results/pond_condition.csv`, before/after figures |
| 10 Map | `python -m src.pond_map` | `results/pond_map.html` |

The labels in `data/labels/` and the splits are committed, so you can skip labeling and start at Phase 5 once the imagery is downloaded. Random seeds are fixed. The U-Net on a GPU may differ slightly from the CPU run.

## Limitations

* **AI-made labels.** No person has checked the labels yet. Labels edited from drafts favour the method that drafted them, and two labelings of the same test ponds agree on only 86% of pixels, mostly at pond edges. Ranking the methods needs human labels with a written, tested convention for edge pixels.
* **Small dataset.** 36 labeled ponds, 6 of them in the test set, so the confidence intervals are wide.
* **Shadows vs dark water.** Tree and building shadows are the main source of false flags.
* **Mixed pixels at 1 m.** Narrow vegetated banks are 1–3 pixels wide.
* **NAIP differences between years** (sensor, sun angle, season). Comparisons stay within one season, and the baseline is refit for each year.
* **New ponds.** Ponds built on farm fields are not detected as new; they show up as "good" or "other change".
* **OSM coverage.** Tags are incomplete, so some ponds are missing or mis-tagged.

## Repository layout
```
notebooks/   00–03: setup check, OSM ponds, Earth Engine export (Colab), baseline exploration
src/         every pipeline step (python -m src.<step>) and the labeling tool
data/        ponds.geojson, splits, labels (in git); imagery and predictions are git-ignored
docs/        labeling rules, write-up
results/     metrics, figures, condition table, map
```
