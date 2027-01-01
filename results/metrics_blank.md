| Method | mIoU (95% CI over ponds) | IoU bare | IoU water | IoU veg | mean F1 | Accuracy |
|---|---|---|---|---|---|---|
| Threshold baseline | 0.661 (0.50–0.81) | 0.569 | 0.822 | 0.592 | 0.790 | 0.828 |
| Random Forest | 0.672 (0.52–0.80) | 0.583 | 0.825 | 0.608 | 0.799 | 0.831 |
| U-Net | 0.710 (0.56–0.83) | 0.565 | 0.854 | 0.712 | 0.825 | 0.858 |

Per test pond (mIoU over the classes present in the label or the prediction; a class absent from the label but predicted scores IoU 0, which is why w1089499582, with no water, scores low for every method):

| Pond | Threshold baseline | Random Forest | U-Net |
|---|---|---|---|
| w1089499582 | 0.681 | 0.594 | 0.454 |
| w1410712712 | 0.916 | 0.916 | 0.948 |
| w1560859115 | 0.909 | 0.906 | 0.920 |
| w734348322 | 0.460 | 0.480 | 0.533 |
| w932645503 | 0.421 | 0.472 | 0.582 |
| w982018944 | 0.624 | 0.600 | 0.514 |

**What these labels are.** The same 6 test ponds relabeled after Phase 8 from an empty canvas, by the same labeler (Claude), by tracing polygons over the imagery (`src/label_tool/polygon_labels.py`, polygons in `data/labels_blank/specs/`). No baseline, RF or U-Net output was shown while tracing. No NDVI was used: only true and false colour.

**Agreement with the original test labels:** 86.0% of pixels, mIoU 0.71. Most disagreements are on 1–3 px pond edges:
- 721 px are vegetation in the new labels but bare in the original: dark, wet or shaded bank pixels (median NDVI −0.08).
- 511 px are vegetation in the new labels but water in the original: the traced water outlines are about a pixel tight.
- w1089499582: the black ring the original left as *ignore* ("wall shadow") is labeled water here, because a shadow cannot go all the way round the structure.

**Sensitivity to one rule.** Applying the written rule "NDVI below 0 is never vegetation" to the new labels changes 1,450 px and gives baseline 0.805, RF 0.748, U-Net 0.658 mIoU. That reverses the ranking in the table above.

**Conclusion.** Two labelings of the same ponds disagree by about as much as the methods do (label agreement 0.71 mIoU), and the ranking of all three methods depends on how 1–3 px pond edges are labeled. With 6 test ponds and labels from one AI labeler, **none of the three methods can be ranked**. The U-Net agrees best with traced polygons (smooth edges, as its own output); the baseline and RF agree best with pixel-level labels edited from pixel-level drafts.
