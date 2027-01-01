# Detention Pond Monitor

Automated condition assessment of stormwater detention ponds in the Milwaukee, WI region, using NAIP aerial imagery and machine learning.

Every pixel in a pond is classified as **open water**, **vegetation** or **bare ground/sediment**. Comparing several NAIP years then flags ponds that are overgrowing or filling in.

> Work in progress. See [ROADMAP.md](ROADMAP.md) for the plan and current phase.

## Data
- **Pond locations:** OpenStreetMap (`basin=detention`, `landuse=basin`)
- **Imagery:** NAIP (about 1 m, R/G/B/NIR) via Google Earth Engine

## Methods
1. NDVI/NDWI threshold baseline
2. Random Forest on per-pixel features
3. U-Net (ResNet18 encoder)

Evaluated with per-class IoU/F1 on ponds held out from training.

## Results (2022, 6 held-out test ponds)

| Method | mIoU (95% CI over ponds) | IoU bare | IoU water | IoU veg |
|---|---|---|---|---|
| Threshold baseline | 0.922 (0.83–0.99) | 0.902 | 0.939 | 0.927 |
| Random Forest | 0.861 (0.77–0.94) | 0.865 | 0.897 | 0.819 |
| U-Net | 0.719 (0.59–0.84) | 0.604 | 0.874 | 0.680 |

The U-Net is clearly worst: 36 labeled ponds are too few for it. The baseline and the Random Forest **cannot be separated** with these labels. Labels were corrected from automatic drafts, and each split agrees most with the method that drafted it (the RF wins on validation, the baseline on test). All labels were made by an AI assistant (Claude) and have not yet been checked by a person. Details and failure cases: [results/metrics.md](results/metrics.md).

![Test ponds: label vs three methods](results/figures/phase8_test_comparison.png)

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
