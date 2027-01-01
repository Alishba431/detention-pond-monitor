# Detention Pond Monitor: Work Plan

Automated condition assessment of stormwater detention ponds in Milwaukee, using NAIP aerial imagery and machine learning.

Work through the phases in order. Each phase has tasks, the files it produces, and a **Done when** check. Don't start a phase until the one before it passes that check.

**Classes:** `0 = bare/other`, `1 = water`, `2 = vegetation`

---

## Phase 0: Setup ✅ (done 2026-12-31)

- [x] Create a GitHub repo `detention-pond-monitor` and push this folder
- [x] Sign up for Google Earth Engine (noncommercial/research) and create a Cloud project (`deft-set-496720-n3`, Community tier)
- [x] Test Earth Engine in Colab: `ee.Authenticate()`, `ee.Initialize(project=...)`
- [x] Make a Google Drive folder `pond_project/` for exports
- [x] Create the folder structure (below) and a `requirements.txt`
- [ ] ~~Choose a labeling tool~~ → moved to Phase 4 (depends on how baseline drafts look)

**Packages:** `earthengine-api geemap geopandas rasterio numpy scikit-learn torch segmentation-models-pytorch albumentations folium osmnx matplotlib`

**Done when:** a Colab notebook prints a NAIP image's band names for Milwaukee.

---

## Phase 1: Get pond locations (OpenStreetMap) ✅ (done 2026-12-31)

- [x] Query OSM with tags `basin=detention|retention|infiltration|stormwater`, `water=basin`, `landuse=basin` (`src/osm_ponds.py`)
- [x] Only 85 found in Milwaukee/Waukesha/Ozaukee, so Washington and Racine were added → **110 ponds**
- [x] Keep polygons only, reproject to EPSG:26916, size filter 200–50,000 m², drop polygons nested inside another
- [x] Stable `pond_id` from the OSM element (e.g. `w1018576789`), saved to `data/ponds.geojson`
- [x] **Spot-check:** all 110 reviewed on the satellite map, all kept (`keep = y`)
- [x] Review sheet filled in; `gee_export.load_ponds()` skips any `keep = n`
- [x] ~~Add `water=pond` candidates~~: not needed, 110 kept

**Done when:** about 100 checked ponds have `keep = y`.

---

## Phase 2: Export imagery (Earth Engine → Drive) ✅ (done 2026-12-31)

Code: `src/gee_export.py`, `src/raw_check.py` · Notebook: `notebooks/02_gee_export.ipynb` (run in Colab)

- [x] List the NAIP years available for Wisconsin → see the NAIP years table in the Decisions log
- [x] Write the downloader: one clip per pond per year, pond + 25 m buffer, R/G/B/N, 1 m, EPSG:26916, box snapped to whole metres so all years share one grid
- [x] Make pond masks locally on each clip's grid (rather than exporting them from Earth Engine)
- [x] Write the clip checker: 4 bands, uint8, CRS, 1 m, < 5% empty, NIR not zero, same grid across years
- [x] Run notebook 02 in Colab: **770 clips** (110 ponds × 7 years), all `ok`, **0 problems**
- [x] Record which years have NIR: all 7 years from 2010 on (2010, 2013, 2015, 2017, 2018, 2020, 2022)
- [x] Preview checked (`results/figures/phase2_preview_2022.png`, `phase2_years_example.png`): outlines fit; grid stable across years. Dropped **w1424876711** (farm field in every NAIP year, pond built after 2022) → **109 ponds**
- [x] Copied to `data/` locally; `raw_check` re-run locally: 0 problems; local masks identical to Drive masks

**Files:** `raw/{pond_id}_{year}.tif`, `masks/{pond_id}_pondmask.tif`, `raw_manifest.csv`, `raw_check.csv`

**Done when:** every kept pond has a clip for every chosen year, and `raw_check.csv` shows no unexplained problems.

---

## Phase 3: Baseline (spectral index thresholds) ✅ (done 2026-12-31)

Code: `src/indices.py`, `src/baseline.py` · Notebook: `notebooks/03_baseline_indices.ipynb`

- [x] Compute NDVI and NDWI; histograms of in-pond and buffer pixels per year
- [x] **Found:** NAIP brightness isn't consistent between years (in-pond NDWI median −0.07 in 2013 vs +0.56 in 2020), so one fixed cut-off creates fake change
- [x] **Found:** NDWI marks roads and roofs as water (buffer NDWI peak around +0.25 in 2022)
- [x] Tried per-year Otsu on NDWI: failed in 2013 and 2018 (no clear water peak)
- [x] Final rule: water = normalised NIR < 0.30; vegetation = raw NDVI > per-year Otsu cut-off; else bare → `results/baseline_params.json`
- [x] Predictions for all 763 pond-years → `data/baseline/`; in-pond fractions → `results/baseline_fractions.csv`
- [x] Figures: `results/figures/baseline_2022_sample.png`, `baseline_years_examples.png`
- [x] Sanity check: 28 always-wet ponds read 80–87% water in every year, so the normalisation holds

**Known baseline weaknesses** (the ML models should fix these): dark asphalt and tree shadows count as water; algae-covered water at the edges is mixed up with vegetation; September years show slightly more "water" (longer shadows).

---

## Phase 4: Labeling (ground truth) 🔄 in progress

Code: `src/make_splits.py`, `src/label_tool/`, `src/draft_model.py` · Rules: `docs/labeling_rules.md`

**Smaller plan (2026-12-31):** 36 ponds, pond + 5 m only, model-made drafts after the first 10. About 1.5–2 h in total.

- [x] **Split by pond, before labeling** → `data/splits.csv`
- [x] Reduced from 60 to **36 ponds: 24 train / 6 val / 6 test** inside the same splits, every condition still in each split (`python -m src.make_splits --reduce`)
- [x] Local labeler (`python -m src.label_tool.server` → http://localhost:8765); labels only the **pond + 5 m**, the rest is saved as ignore
- [x] Model-assisted drafts (`python -m src.draft_model`): a quick RF learns from labeled train ponds and drafts the unlabeled **train/val** ponds; **test ponds keep baseline drafts**
- [x] Labeling rules → `docs/labeling_rules.md`
- [x] Label the first **10 train ponds** → checked; `src.draft_model` run (20 model drafts for train/val). Leave-one-pond-out: model drafts match the labels on 90.3% of pixels vs 88.8% for baseline drafts
- [x] Label the remaining 14 train ponds
- [x] Label the 6 val ponds
- [x] Label the 6 test ponds
- [x] ~~Consistency check: relabel 4 ponds~~ Done on the 6 test ponds instead (blank canvas, after Phase 8): 86% pixel agreement, mIoU 0.71. Still worth repeating by a person: relabel 4 ponds from the draft and measure agreement

**Files:** `data/labels/{pond_id}_2022.tif` (0 bare, 1 water, 2 veg, 255 ignore/outside), `data/labels/label_log.csv`, tracked in git

**Done when:** all 36 ponds are labeled and the consistency check is done.

---

## Phase 5: Make training patches ✅

- [x] Cut images and labels into 128×128 tiles (with some overlap for training)
- [x] Drop tiles that fall mostly outside the pond buffer
- [x] Normalize bands (compute per-band mean/std on **train ponds only**)
- [x] Check the class balance per split

**Result** (`python -m src.make_patches`, see `results/patch_class_balance.csv`):

| split | ponds | tiles | labeled px | bare | water | veg |
|---|---|---|---|---|---|---|
| train | 24 | 50 | 110,808 | 19.5% | 25.4% | 55.1% |
| val | 6 | 10 | 16,678 | 20.3% | 48.2% | 31.5% |
| test | 6 | 8 | 12,094 | 23.9% | 56.7% | 19.4% |

**Done when:** `data/patches/{train,val,test}/` exist and no pond appears in more than one split.

---

## Phase 6: Random Forest ✅

- [x] Per-pixel features: R, G, B, NIR, NDVI, NDWI, brightness, plus 5×5 mean/std texture of NIR and NDVI (`src/rf_model.py`)
- [x] Sample pixels in a balanced way from the train ponds (≤ 2000 per class per pond, `class_weight="balanced_subsample"`)
- [x] Train `RandomForestClassifier` and tune a little on val (12 settings → `results/rf_tuning.csv`)
- [x] Predict on the test ponds and save the masks (`data/predictions/rf/`, not yet scored)

**Done when:** test-set RF predictions are saved and the model is pickled.

**Result (val, 6 ponds, 16,678 labeled pixels):**

| Model | mIoU | IoU bare | IoU water | IoU veg | Accuracy |
|-------|------|----------|-----------|---------|----------|
| Threshold baseline | 0.931 | 0.900 | 0.969 | 0.924 | 0.969 |
| RF (texture, leaf 5, sqrt, 400 trees) | **0.964** | **0.963** | **0.971** | **0.958** | **0.982** |

Texture features help most (+0.04 mIoU); the top features are NDVI, NDWI and NIR. Per-pond scores are in `results/val_scores_phase6.csv`.

---

## Phase 7: U-Net ✅

- [x] `segmentation_models_pytorch.Unet(encoder="resnet18", encoder_weights="imagenet", in_channels=4, classes=3)` (`src/unet.py`)
- [x] Augment with flips, 90° rotations and light brightness changes
- [x] Loss: cross-entropy (CE + Dice tried in round 1: no gain)
- [x] ~~Train on Colab~~ Trained locally on CPU (50 tiles, ~5 s/epoch); best epoch chosen by val mIoU; checkpoint `models/unet_best.pt`
- [x] Predict on the test ponds at full-pond scale (whole clip in one pass, mirror-padded to a multiple of 32, so no stitching; not yet scored)

**Done when:** the best checkpoint is saved and test predictions exist at full-pond scale.

**Result (val, 6 ponds, whole-pond scoring as in Phase 6):**

| Model | mIoU | IoU bare | IoU water | IoU veg | Accuracy |
|-------|------|----------|-----------|---------|----------|
| Threshold baseline | 0.931 | 0.900 | 0.969 | 0.924 | 0.969 |
| Random Forest | **0.964** | **0.963** | **0.971** | **0.958** | **0.982** |
| U-Net (4 bands, lr 1e-3, epoch 38) | 0.727 | 0.565 | 0.887 | 0.731 | 0.865 |

12 runs in two rounds (`results/unet_runs*.csv`, curves in `results/figures/phase7_unet_curves.png`). Best val mIoU stayed between 0.63 and 0.73 whatever the loss, learning rate or extra NDVI/NDWI channels; the model underfits even its own training tiles (0.84 mIoU).

---

## Phase 8: Evaluation ✅

- [x] For each method (threshold, RF, U-Net): per-class IoU, per-class F1, mean IoU, confusion matrix (`src/evaluate.py`)
- [x] Evaluate **only on test ponds** and only inside the pond buffer (labels are *ignore* outside pond + 5 m)
- [x] Make a results table → `results/metrics.csv` and a markdown table for the README (`results/metrics.md`)
- [x] Make a figure comparing all 3 methods on the 6 test ponds → `results/figures/phase8_test_comparison.png`
- [x] Write down the failure cases and their likely causes (in `results/metrics.md`)

**Done when:** you have the three-way comparison table and it answers research question 2.

**Result (test, 6 ponds, 12,094 labeled pixels, first and only look at the test set):**

| Method | mIoU (95% CI over ponds) | IoU bare | IoU water | IoU veg | Accuracy |
|---|---|---|---|---|---|
| Threshold baseline | **0.922** (0.83–0.99) | **0.902** | **0.939** | **0.927** | **0.962** |
| Random Forest | 0.861 (0.77–0.94) | 0.865 | 0.897 | 0.819 | 0.932 |
| U-Net | 0.719 (0.59–0.84) | 0.604 | 0.874 | 0.680 | 0.866 |

**Answer to research question 2 (do learned models beat an index threshold?):** not with this data. The U-Net is clearly worse on both val and test. Baseline and RF swap places between val and test, and that swap follows where the labels' drafts came from (val labels agree 99.1% with the draft RF; test labels 96.2% with the baseline). Label-source bias is as large as the gap between the two methods, so they cannot be separated. Separating them needs test labels drawn from scratch (no draft), ideally by a person.


**Follow-up: blank-canvas relabel of the test ponds** (`data/labels_blank/`, `python -m src.evaluate --blank`, notes in `results/metrics_blank.md`):

| Method | mIoU vs blank labels | … with "NDVI < 0 is not vegetation" applied |
|---|---|---|
| Threshold baseline | 0.661 | 0.805 |
| Random Forest | 0.672 | 0.748 |
| U-Net | **0.710** | 0.658 |

The two label versions agree on 86% of pixels (mIoU 0.71). Method rankings flip with how 1–3 px pond edges are labeled. **Revised answer to RQ2: with these labels none of the three methods can be ranked**; the differences are inside the label noise. This also serves as the consistency check: same-labeler agreement ≈ 0.71 mIoU is an upper limit for meaningful scores.

---

## Phase 9: Change detection and condition scoring ✅

- [x] Run the chosen method on every pond for every year (`src/change.py`): **threshold baseline** as the main method, RF on every year as a cross-check
- [x] For each pond and year, compute `water_frac` and `veg_frac` **inside the pond polygon** → `results/pond_fractions_all.csv`
- [x] Check that the years compared were taken in the same season: June series (2010 → 2013 → 2022) is the main comparison, September series (2015 → 2020) the secondary; clip dates compared within 45 days (0 flags)
- [x] Rules (set before looking at results; `other_change` and `confidence` added after the first visual check):
  - **Needs maintenance:** veg_frac rose by > 20 points, or water_frac fell by > 20 points
  - **Watch:** change of 10–20 points
  - **Other change:** no decline, but vegetation fell or water rose by > 20 points (mostly ponds built on fields or construction sites after 2010)
  - **Good:** otherwise. **Too new:** fewer than two built June years
  - Years where the pond is > 50% bare but < 30% bare in 2022 count as *not built yet* and are skipped
  - **Confidence high** when the RF gives the same category
- [x] Check visually 10 flagged and 10 "good" ponds → `results/phase9_visual_check.csv`
- [x] Make before/after figures for the ponds with the largest changes → `results/figures/before_after/`

**Files:** `results/pond_condition.csv`, `results/figures/before_after/`

**Done when:** every pond has a condition category and the flags pass a visual check.

**Result (109 ponds):**

| Condition | High confidence | Low confidence | Total |
|---|---|---|---|
| Needs maintenance | 5 | 8 | 13 |
| Watch | 1 | 8 | 9 |
| Other change | 49 | 0 | 49 |
| Good | 19 | 15 | 34 |
| Too new | | | 4 |

**Visual check:** among the 11 flagged ponds looked at, 4 of 5 high-confidence flags are real (w1135962539, w561838028, w1411670331, w561605220), and 1 is a new pond whose banks grew in (w561834173). Low-confidence flags: 1 real, 1 plausible, 2 unclear (tree shadow), 2 false. 8 of 10 "good" ponds are stable; 2 were fields turned into ponds (no decline, but not caught as new). **Use the high-confidence flags; treat low-confidence ones as "check by eye".** The September series agrees with the June category for only 55% of ponds (different years, more shadow), so it is evidence, not a second vote.

---

## Phase 10: Map and write-up ✅

- [x] Folium map: ponds colored by condition, with a popup showing pond_id, fractions per year and a thumbnail → `results/pond_map.html` (`src/pond_map.py`)
- [x] README: overview, data sources, how to reproduce (step order), results table, map screenshot, limitations
- [x] 1–2 page write-up: question, data, methods, results, limitations, next steps → `docs/writeup.md`
- [x] Notebooks 00–03 have no saved errors; later phases are `python -m src.<step>` scripts. Package versions pinned in `requirements.txt` (Python 3.12.3)
- [x] Fill in the statement sentence with the real numbers (in `docs/writeup.md`: water IoU 0.82–0.94 for all methods, overall 0.66–0.92 mIoU depending on labels, 7 NAIP years 2010–2022, 5 high-confidence maintenance flags, 4 confirmed)

**Done when:** someone else could clone the repo, follow the README and get the same results.

**Still open (optional, improves the result):** human labels for the 6 test ponds (the blank-canvas relabel was done by Claude, see Phase 8 follow-up), and a human consistency check.

---

## Suggested folder structure

```
detention-pond-monitor/
├── ROADMAP.md
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_osm_ponds.ipynb
│   ├── 02_gee_export.ipynb
│   ├── 03_baseline_indices.ipynb
│   ├── 04_make_patches.ipynb
│   ├── 05_random_forest.ipynb
│   ├── 06_unet_train.ipynb
│   ├── 07_evaluate.ipynb
│   ├── 08_change_detection.ipynb
│   └── 09_map.ipynb
├── src/              # shared functions (indices, tiling, metrics)
├── data/             # git-ignored except ponds.geojson & splits.csv
├── docs/             # labeling rules, write-up
└── results/          # metrics, figures, map
```

---

## Limitations to record as you go

- Shadows vs. dark water confusion
- Mixed pixels at pond edges
- Differences between NAIP years (sensor, lighting, season)
- Small labeled dataset
- OSM tags are incomplete, so some ponds are missing or mis-tagged

## Decisions log

| Date | Decision | Why |
|------|----------|-----|
| 2026-12-31 | Earth Engine project `deft-set-496720-n3`, Community tier | Free, no billing account, and the quota is far above what this project needs |
| 2026-12-31 | Latest NAIP image has bands `['R','G','B','N']` | NIR is available, so NDVI/NDWI work |
| 2026-12-31 | Label and train on **2022** imagery | The most recent year, and it was taken in June, when plants are in full leaf |
| 2026-12-31 | Main change comparison uses **June** years: 2010 → 2013 → 2022 (2010 has NIR, confirmed) | Same season avoids false change; spans 12 years |
| 2026-12-31 | Secondary series uses **September** years: 2015 → 2017 → 2018 → 2020 (2017 added, since it was exported anyway) | Same season within itself; checks whether the June-series trends hold up |
| 2026-12-31 | Never compare a June year directly with a September year | Vegetation and water levels differ by season |
| 2026-12-31 | Study area = 5 counties (Milwaukee, Waukesha, Ozaukee, Washington, Racine) | The core 3 had only 85 tagged basins; the 2 neighbours add 25 with the same strict tags |
| 2026-12-31 | Don't use `water=pond` (yet) | More than 1,300 features in the core counties, mixing decorative, farm and natural ponds; too slow to check. Kept in reserve |
| 2026-12-31 | Download clips directly (`getDownloadURL`) rather than queuing Drive export tasks | Clips are tiny (median about 105×110 px, about 7.5 MB per year for all ponds); direct download is faster, resumable and needs no task monitoring |
| 2026-12-31 | Export **every** year with NIR from 2010 on, then choose comparison years | Costs little; the choice of years can change without re-exporting |
| 2026-12-31 | Drop w1424876711 | Mapped in OSM recently; NAIP shows a crop field in every year up to 2022. The OSM-vs-NAIP time gap means some recently mapped basins may not exist yet in NAIP, so watch for this in Phase 3 |
| 2026-12-31 | Note w432465114 as a change example | Open water 2010–2013, almost fully overgrown by 2022: a textbook "needs maintenance" case |
| 2026-12-31 | Baseline rule = NIR darkness for water + per-year Otsu on raw NDVI for vegetation | Fixed NDVI/NDWI cut-offs gave fake change between years; NDWI flagged roads; NDVI computed on normalised bands blew up for dark water |
| 2026-12-31 | 37 ponds have almost no water in 2010 but >30% in 2022 | Most were **built after 2010** (construction or fields in 2010 imagery). Phase 9 must detect each pond's first "existing" year and not count construction→pond as change |
| 2026-12-31 | Phase 9 must compare within one season only, and expect more shadow-water in September | Lower sun means longer shadows, which the baseline counts as water |
| 2026-12-31 | Label 60 ponds (2022), over-sampling vegetated/mixed/bare | Only 62 of 109 ponds are mostly open water; a plain random sample would give the models too few examples of the other classes |
| 2026-12-31 | Split 41/10/9 by pond, fixed before labeling | Testing on unseen ponds; fixing the split first stops test ponds from influencing label decisions |
| 2026-12-31 | Custom local labeler, not Label Studio/CVAT | Needs a true/false colour toggle and baseline drafts as a starting point; images are small with 3 classes. Label Studio needs RLE conversion for drafts and one image per task; CVAT needs Docker |
| 2026-12-31 | Label the whole clip (pond + buffer), with an "ignore" class | The models must learn that roads and shadows outside the pond aren't water; "ignore" keeps truly ambiguous pixels out of training and scoring |
| 2026-12-31 | Shrink labeling: 36 ponds (24/6/6), pond + 5 m only | Cuts labeling from about 4–5 h to about 1.5–2 h. The condition mix is kept; the smaller dataset goes in the limitations. Scores are computed on the pond + 5 m area, which is the area the condition fractions use |
| 2026-12-31 | Model-made drafts for train/val only; test ponds start from baseline drafts | Correcting a model's draft can pull labels toward that model. Keeping test on baseline drafts means any such bias favours the baseline, which is conservative for the claim "ML beats baseline" |
| 2026-12-31 | Export result: 770/770 clips ok, 0 check problems, all 7 years have NIR | From `raw_manifest.csv` / `raw_check.csv` on Drive (`pond_project/`) |
| 2026-12-31 | Pond size 200–50,000 m² (median about 1,800 m², roughly 42×42 m) | Smaller is too few pixels at 1 m; larger is usually a lake. The median pond plus a 25 m buffer fits one 128 px patch |
| 2027-01-01 | Swap labeling pond w1528490097 → w1312868137 (train, bare), via `make_splits --swap` | 2022 NAIP image of that clip is smeared over the field, and the outline is a thin drainage ditch rather than a basin. Replacement drawn at random from unlabeled ponds of the same condition (not picked by eye); logged in `data/label_swaps.csv`. The removed pond stays in the project for change detection |
| 2027-01-01 | Draft RF trained on the first 10 train labels; used for the remaining train/val drafts | Leave-one-pond-out agreement with the labels: 90.3% (model) vs 88.8% (baseline). Modest gain, and the baseline figure is flattered because several labels were accepted from baseline drafts unchanged. It is a labeling aid only, not the Phase 6 result |
| 2027-01-01 | All 36 ponds (24 train / 6 val / 6 test) labeled by Claude in the labeler, with the user watching the first few; the user has not yet reviewed them | Must be disclosed in the write-up as AI-made labels. Test-set scores will measure agreement with these labels. Draft model retrained on all 24 train labels before the val ponds. Candidates for the consistency check (hardest calls): w1135962539, w716994550, w507907481, w982018944 |
| 2027-01-01 | w1089499582 (test): 44% of the labeling area is *ignore* | A round concrete structure whose walls cast a black shadow ring; what is under the shadow can't be seen. Kept in the test set rather than swapped, so the test set is not made easier; ignored pixels are not scored |
| 2027-01-01 | Patches: 128×128, train stride 64 / val-test stride 128; small clips mirror-padded with *ignore* labels; tiles dropped if < 5% of their real area is labeled | Most clips are smaller than one tile. Mirror padding gives the U-Net plausible context without ever scoring it |
| 2027-01-01 | Normalisation stats per **year**, always from the 24 train ponds; images stored raw, normalised on load | No val/test leakage; the same train ponds put 2010–2020 imagery on the same scale for Phase 9 |
| 2027-01-01 | RF val mIoU 0.964 vs baseline 0.931 | Both are inflated: val labels were edited from RF drafts, so the RF partly scores against its own style, and the baseline was the labels' earlier starting point. The gain on bare (+0.06) and vegetation (+0.03) is the real signal. Test labels started from baseline drafts, so Phase 8 leans the other way (towards the baseline); a harder test for the RF |
| 2027-01-01 | U-Net trained locally on CPU instead of Colab; whole-pond inference instead of tile stitching | 50 tiles train in minutes on 8 CPU cores, so Colab/Drive adds nothing. Clips are ≤ 505 px, so the fully convolutional net can see the whole clip at once: same result as stitching, no seams |
| 2027-01-01 | U-Net val mIoU 0.727, far below RF (0.964) and baseline (0.931); stopped tuning after 2 rounds | Too little data for a CNN (24 ponds, 50 mostly overlapping tiles), and the labels were edited from pixel-level drafts, which favours per-pixel methods. Adding NDVI/NDWI channels, lower lr and Dice loss did not help. Kept as a finding rather than tuned further against val. More labeled ponds (or pretraining on baseline pseudo-labels from the 73 unlabeled ponds) is the obvious next step |
| 2027-01-01 | Test set scored once, after all models were fixed: baseline 0.922, RF 0.861, U-Net 0.719 mIoU | Reported as is. Because of draft anchoring (see Phase 8), the honest claim is "baseline ≈ RF > U-Net", not "baseline > RF". Recommended fix: relabel the 6 test ponds from a blank canvas and rescore (can be combined with the Phase 4 consistency check) |
| 2027-01-01 | Phase 9 uses the threshold baseline for all years, RF as a cross-check | Baseline ≈ RF on test; baseline thresholds are refit for every year, while the RF only saw 2022 imagery |
| 2027-01-01 | Added `other_change` and `confidence` after the first visual check | The first run called field→pond conversions "good" (hiding 49 large changes), and flags the RF disagreed with were mostly unclear or false. These were changes to how results are reported, not to the maintenance thresholds |
| 2027-01-01 | Test ponds relabeled from a blank canvas (by Claude, polygon tracing, imagery only), kept alongside the original labels | To remove draft anchoring. Result: 86% agreement with the original labels; rankings flip with edge conventions (blank labels did not apply the NDVI < 0 rule). Neither version replaces human labels; both are reported |
| 2027-01-01 | Train is veg-heavy (55%), val/test water-heavy (48–57%) | Small splits; two big vegetated train ponds hold ~42% of train pixels. Report per-class IoU, not just pixel accuracy, and consider class weights in Phase 6–7 |

### NAIP years available over Milwaukee (from `00_setup_check`)

| Year | Month | Season group |
|------|-------|--------------|
| 2005 | Jun | June (NIR unlikely) |
| 2008 | Jul | ~June (NIR unknown) |
| 2010 | Jun | June (NIR ✅) |
| 2013 | Jun | June (NIR ✅) |
| 2015 | Sep | September (NIR ✅) |
| 2017 | Sep | September (NIR ✅) |
| 2018 | Sep | September (NIR ✅) |
| 2020 | Sep | September (NIR ✅) |
| 2022 | Jun | June (NIR ✅) |
