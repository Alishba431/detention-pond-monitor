| Method | mIoU (95% CI over ponds) | IoU bare | IoU water | IoU veg | mean F1 | Accuracy |
|---|---|---|---|---|---|---|
| Threshold baseline | 0.922 (0.83–0.99) | 0.902 | 0.939 | 0.927 | 0.960 | 0.962 |
| Random Forest | 0.861 (0.77–0.94) | 0.865 | 0.897 | 0.819 | 0.925 | 0.932 |
| U-Net | 0.719 (0.59–0.84) | 0.604 | 0.874 | 0.680 | 0.832 | 0.866 |

Per test pond (mIoU over the classes present in the label or the prediction; a class absent from the label but predicted scores IoU 0, which is why w1089499582, with no water, scores low for every method):

| Pond | Threshold baseline | Random Forest | U-Net |
|---|---|---|---|
| w1089499582 | 0.571 | 0.561 | 0.490 |
| w1410712712 | 1.000 | 1.000 | 0.886 |
| w1560859115 | 1.000 | 0.983 | 0.909 |
| w734348322 | 1.000 | 0.894 | 0.629 |
| w932645503 | 0.884 | 0.782 | 0.512 |
| w982018944 | 0.799 | 0.726 | 0.602 |

**Label-source bias.** Labels were corrected from drafts, and each set stays closest to its own draft: val labels (from draft-RF drafts) agree with the draft model on 99.1% of pixels; test labels (from baseline drafts) agree with the baseline on 96.2%. The baseline-vs-RF ranking flips with the draft source (val: RF 0.964 > baseline 0.931; test: baseline 0.922 > RF 0.861), and the bootstrap intervals overlap. These labels cannot separate the baseline from the RF. The U-Net is last on both splits.

**Failure cases (test)**
- *Tree shadow on water edges* (w982018944, w932645503): dark, textured shade along the west banks is speckled bare/vegetation by all methods; the labeler read it as water or bank.
- *Narrow banks and boundaries*: the 1–3 px vegetation rim between water and pavement is where most RF errors sit (water→veg 316 px). The U-Net smooths boundaries into a thick vegetation band (w932645503, w734348322).
- *Bare vs water in murky or shaded water*: the U-Net's bare IoU is 0.60; it confuses bare with both water (355 px) and vegetation (503 px).
- *Concrete structure with shadow ring* (w1089499582): 44% of the area is ignore; a few stray water pixels make water IoU 0 for every method.
