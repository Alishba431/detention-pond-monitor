# Labeling rules

These rules keep the 36 labeled ponds consistent. Model quality is limited by label quality, so when in doubt, follow the rule rather than your instinct for that pond, and add any new rule here.

**Image:** NAIP 2022 (June), 1 m pixels. **Area:** only the **bright area**: the pond outline plus 5 m around it. Everything outside is darkened, can't be painted, and is saved as *ignore*.

## Classes

| Key | Class | Value | What it covers |
|---|---|---|---|
| 1 | **Water** | 1 | Open water: clear, dark, muddy or green-tinted water with no plants growing up through it |
| 2 | **Vegetation** | 2 | Anything green and growing: grass, cattails/reeds, shrubs, trees, plants growing out of the water, floating mats you can see plant structure in |
| 3 | **Bare / other** | 0 | Exposed sediment or mud, dry bare soil, gravel, sand, riprap, concrete, asphalt, roofs, cars |
| 4 | **Ignore** | 255 | Pixels you really can't decide on. Skipped in training and scoring. Use sparingly (< 5% of a clip) |

## How to decide (in this order)

1. **Look at false colour (press V).** Plants are **red/pink**, water is **black or very dark blue/teal**, bare ground and pavement are **cyan/grey/white**.
2. **Vegetation beats water** when plants clearly grow through or cover the water surface (red in false colour). That's the overgrowth this project measures.
3. **Algae / green-tinted water:** if it's **dark in false colour** (no red), it's **water**, even if it looks green in true colour. If it's **red/pink in false colour**, it's a dense floating plant mat (duckweed etc.), so it's **vegetation**.
4. **Shadows:**
   - Shadow falling **on water**: water.
   - Shadow falling **on grass or trees**: vegetation (look at what's around it).
   - Shadow on pavement, or you truly can't tell: bare/other, or ignore if it's inside the pond.
5. **Tree canopy hanging over the pond:** label what you **see from above**, which is vegetation. The camera can't see the water under it.
6. **Pond edges (mixed pixels):** label by what covers **more than half** of the pixel. Don't use ignore for ordinary edges; that's what the models have to learn.
7. **Wet mud vs. shallow water:** dark and smooth is water; lighter, textured or cracked is bare.
8. **Dry basin with grass:** vegetation. Dry basin with bare graded soil (new construction): bare.
9. **Sun glint (bright white spot on water):** water.
10. **Cars, paths, roads inside the bright area:** bare/other. Don't leave them as water.

## Workflow per pond (about 3–6 minutes)

1. The pond opens with a **draft** (the status bar says which: *baseline draft* or *model draft*). Don't relabel from scratch; correct it. After your first ~10 ponds, the drafts for train/val ponds come from a model trained on your labels and should need fewer fixes. Test ponds always start from the baseline draft (so the test isn't tilted toward the model).
2. Toggle **V** a few times to compare true and false colour.
3. Hold **H** to hide labels and see the image underneath.
4. Use **Fill (F)** for big wrong areas (e.g. a road labeled water: select class 3, fill on the road), then the **Brush (B)** for edges. `[` and `]` change the brush size.
5. Check the pond interior first, then the 5 m edge band.
6. **S** to save. Moving to the next pond (**N**) saves automatically.

## Order

Label the **train** ponds first, then **val**, then **test** (the list is already in that order). Don't adjust test labels later based on model results.

## Consistency check

After about 25 ponds, relabel **4 ponds a second time** (reset to draft first) without looking at your first version. The agreement between the two versions tells us how good the labels can possibly be, and gives an honest upper limit on model scores.
