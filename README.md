# Detention Pond Monitor

Automated condition assessment of stormwater detention ponds in the Milwaukee, WI region, using NAIP aerial imagery and machine learning.

Every pixel in a pond is classified as **open water**, **vegetation** or **bare ground/sediment**. Comparing several NAIP years then flags ponds that are overgrowing or filling in.

> Work in progress. See [ROADMAP.md](ROADMAP.md) for the plan and current phase.

## Data
- **Pond locations:** OpenStreetMap (`basin=detention`, `landuse=basin`)
- **Imagery:** NAIP (about 1 m, R/G/B/NIR) via Google Earth Engine

## Methods (planned)
1. NDVI/NDWI threshold baseline
2. Random Forest on per-pixel features
3. U-Net (ResNet18 encoder)

Evaluated with per-class IoU/F1 on ponds held out from training.

## Repository layout
```
notebooks/   numbered notebooks, run in order
src/         shared code and config
data/        local data (large files are git-ignored)
docs/        labeling rules, write-up
results/     metrics, figures, map
```

## Setup
Notebooks are written for Google Colab. To run locally:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
You need a Google Earth Engine account and a Cloud project registered for Earth Engine. Set its ID in `src/config.py`.
