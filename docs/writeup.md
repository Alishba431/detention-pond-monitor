# Monitoring stormwater detention ponds from aerial imagery

*Detention Pond Monitor: project write-up, January 2027*

## Question

Detention ponds hold back stormwater and let sediment settle. Over time they fill with sediment, get overgrown or dry out, and then they stop working. Inspections are manual and infrequent. This project asks:

1. Can free aerial imagery (NAIP, 1 m, with a near-infrared band) separate **open water**, **vegetation** and **bare ground/sediment** inside a pond?
2. Do learned models (Random Forest, U-Net) beat a simple spectral-index threshold at this task?
3. Can changes in those shares between years flag ponds that need maintenance?

## Data

* **Ponds:** 110 detention and retention basins mapped in OpenStreetMap across five counties around Milwaukee, WI. Each was checked against satellite imagery and 109 were kept (one was still a crop field in every NAIP year).
* **Imagery:** every NAIP year with a near-infrared band: June 2010, 2013 and 2022, and July–September 2015, 2017, 2018 and 2020. Each pond was clipped to its outline plus 25 m on a 1 m UTM grid through Google Earth Engine, 763 clips in all.
* **Labels:** 36 ponds were labeled for 2022 and split by pond into 24 train, 6 validation and 6 test ponds, stratified by their 2022 condition. Each pixel inside the pond plus 5 m was marked bare, water, vegetation or *ignore* (unreadable shadow). Labels were drawn in a custom web tool that starts from an automatic draft, following written rules (for example: NDVI below 0 is never vegetation; dark, smooth surfaces are water). **All 36 labels were made by an AI assistant (Claude)** with the author watching some of the sessions. No person has reviewed them yet.

## Methods

1. **Threshold baseline.** NIR is rescaled with per-year percentiles, and a pixel is water if its normalised NIR is below 0.30. Among the rest, NDVI splits vegetation from bare using a per-year Otsu cut-off. It needs no labels, and its cut-offs are refit for every year.
2. **Random Forest.** 400 trees on per-pixel features:
   * normalised R, G, B and NIR
   * NDVI, NDWI and brightness
   * 5×5 mean and standard deviation of NIR and NDVI

   Pixels are sampled with balanced classes. Settings were tuned on validation only.
3. **U-Net.** ResNet18 encoder with ImageNet weights and a 4-band input, trained on 128×128 tiles with flip, rotation and brightness augmentation. 12 runs over two rounds tried different losses, learning rates and extra index channels, and the best epoch was chosen on validation.

The scores are per-class IoU and F1 over labeled pixels, pooled over ponds, with a 95% bootstrap interval over ponds. The test ponds were scored once, after all three methods were fixed.

**Condition scoring.** Water, vegetation and bare shares inside the pond outline are compared between each pond's first built June year and June 2022. Years in which a pond was still a construction site are skipped. The rules:

* **Needs maintenance:** vegetation rose by more than 20 points, or water fell by more than 20 points.
* **Watch:** the change was 10–20 points.
* **Other change:** a change of more than 20 points that isn't decline.
* **Good:** anything else.

A flag has high confidence when the Random Forest, run on the same years, gives the same category.

## Results

**Segmentation (test, 6 ponds, 12,094 labeled pixels):**

| Method | mIoU (95% CI) | IoU bare | IoU water | IoU veg |
|---|---|---|---|---|
| Threshold baseline | 0.92 (0.83–0.99) | 0.90 | 0.94 | 0.93 |
| Random Forest | 0.86 (0.77–0.94) | 0.87 | 0.90 | 0.82 |
| U-Net | 0.72 (0.59–0.84) | 0.60 | 0.87 | 0.68 |

On validation the order of the first two was reversed: RF 0.96, baseline 0.93, U-Net 0.73. The reason is *draft anchoring*. Validation labels were corrected from Random Forest drafts and agree with them on 99.1% of pixels. Test labels were corrected from baseline drafts and agree with the baseline on 96.2%.

To remove that bias, the 6 test ponds were **relabeled from a blank canvas**, by tracing polygons over true and false colour with no draft shown. The two versions agree on only 86% of pixels (mIoU 0.71). Scored against the new labels, the order reverses: U-Net 0.71, RF 0.67, baseline 0.66. Applying one written rule to them ("NDVI below 0 is never vegetation", which changes 1,450 edge pixels) reverses it again: baseline 0.80, RF 0.75, U-Net 0.66. The U-Net matches smooth, traced edges. The baseline and RF match pixel-level edges.

**The honest answer to question 2 is that these labels cannot rank the three methods.** How the 1–3 pixel pond edges are labeled moves the scores by more than the gaps between methods, and all labels come from one AI labeler. What does hold: all methods get open water right (IoU 0.82–0.94 on every label set), and the errors concentrate on narrow banks and shadow.

**Condition (109 ponds, 2010/2013 → 2022):**
* 13 ponds need maintenance (5 with high confidence)
* 9 are to watch
* 34 are good
* 49 changed in ways that are not decline, mostly ponds built after 2010
* 4 are too new to compare

In a visual check, 4 of the 5 high-confidence flags are real:
* sediment exposed where there was open water
* a pond shrunk to a small pool
* vegetation closing in from the banks
* a pond that dried out

The fifth was a pond that was newly built in 2010, whose banks then grew in. Only 1–2 of 6 low-confidence flags were real, and most false flags come from tree shadow. 8 of 10 random "good" ponds were stable.

**Summary sentence:** *Across 109 detention ponds and 7 NAIP years (2010–2022), an index-threshold baseline, a Random Forest and a U-Net all mapped open water well (IoU 0.82–0.94). Their overall scores (0.66–0.92 mIoU) depended more on how pond edges were labeled than on the method. Change detection flagged 5 ponds as needing maintenance with high confidence, and 4 of them were confirmed by visual inspection.*

## Limitations

* **Labels.** They are AI-made and unreviewed. Labels edited from drafts are anchored to them, and a second, blank-canvas labeling of the test ponds agrees on only 86% of pixels. Scores measure agreement with these labels, not ground truth.
* **Sample size.** With 6 test ponds, the confidence intervals are about ±0.1 mIoU.
* **Shadow vs water.** Tree and building shadow looks like dark water in NAIP. It causes most errors and false flags.
* **1 m resolution.** Narrow vegetated banks are only 1–3 pixels wide, so many of their pixels are mixed.
* **Differences between years.** Sensor, sun angle and acquisition date vary even within a "season". The baseline is refit for each year, but the Random Forest only saw 2022.
* **New ponds.** Ponds built on farm fields are not detected as new, and OpenStreetMap misses some ponds.

## Next steps

1. **Human labels for the test set, with a written and tested rule for edge pixels**, plus a second human labeler to measure agreement. This is the single most useful fix: without it, the methods cannot be ranked.
2. More labeled ponds, and labels for other years, so the Random Forest and U-Net are trained across years. The U-Net could also be pretrained on baseline maps of the 73 unlabeled ponds.
3. A shadow class or a shadow mask (for example from sun angle and tree height), to cut false flags.
4. Checking flags against municipal inspection or maintenance records, if they can be obtained.
