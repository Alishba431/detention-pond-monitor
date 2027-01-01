"""Phase 7: U-Net (resnet18 encoder, ImageNet weights, 4-band input) on the Phase 5 patches.

    python -m src.unet
    → models/unet_best.pt                     best checkpoint (state dict + config + val scores)
    → results/unet_epochs.csv                 per-epoch train loss and val scores, every run
    → results/unet_runs.csv                   best val mIoU per run
    → results/figures/phase7_unet_curves.png  val mIoU per epoch
    → data/predictions/unet/{pond}_2022.tif   full-pond predictions for val and test ponds

Model selection uses val only: input (4 bands vs 4 bands + NDVI/NDWI) × learning rate × 2 seeds,
best epoch by val mIoU. Round 1 (4 bands, lr 1e-3, CE vs CE + Dice) reached only ~0.70 val mIoU and
underfit the train tiles; it is kept in results/unet_*_round1.csv.
Val mIoU is computed on whole ponds, exactly as in Phase 6, so the numbers are comparable.
The test set is predicted but NOT scored here (Phase 8).

Runs on CPU in minutes (50 train tiles); uses CUDA automatically if available (e.g. Colab).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.indices import ndvi, ndwi, read_clip, write_pred
from src.make_patches import normalise
from src.metrics import IGNORE, confusion, scores

YEAR = 2022
RAW, LABELS, PATCHES = Path("data/raw"), Path("data/labels"), Path("data/patches")
OUT = Path("data/predictions/unet")
CKPT = Path("models/unet_best.pt")
EPOCHS, BATCH = 60, 8
LOSS = "ce"  # round 1: CE + Dice gave no gain (0.699 vs 0.699 mean best val mIoU)
GRID = [{"indices": i, "lr": lr} for i in (False, True) for lr in (1e-3, 3e-4)]
SEEDS = [0, 1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build(indices: bool) -> torch.nn.Module:
    return smp.Unet(encoder_name="resnet18", encoder_weights="imagenet", in_channels=6 if indices else 4, classes=3)


def inputs(raw: np.ndarray, stats: dict, indices: bool) -> np.ndarray:
    """Normalised bands, plus NDVI and NDWI (×3, roughly unit scale) when indices=True."""
    z = normalise(raw, YEAR, stats)
    if indices:
        z = np.concatenate([z, 3 * ndvi(raw)[None], 3 * ndwi(raw)[None]]).astype(np.float32)
    return z


def load_tiles(split: str):
    idx = pd.read_csv(PATCHES / "index.csv")
    idx = idx[idx.split == split]
    X, Y = [], []
    for f in idx.file:
        d = np.load(f)
        X.append(d["image"]); Y.append(d["label"])
    return np.stack(X), np.stack(Y)


def augment(img: np.ndarray, lab: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Random flip + 90° rotation; light brightness/contrast change on the raw uint8 values."""
    k = rng.integers(4)
    img, lab = np.rot90(img, k, (1, 2)), np.rot90(lab, k, (0, 1))
    if rng.random() < 0.5:
        img, lab = img[:, :, ::-1], lab[:, ::-1]
    img = img.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-8, 8)
    return np.clip(img, 0, 255), np.ascontiguousarray(lab)


def batches(X, Y, stats, rng, indices):
    order = rng.permutation(len(X))
    for i in range(0, len(order), BATCH):
        xb, yb = zip(*(augment(X[j], Y[j], rng) for j in order[i:i + BATCH]))
        xb = np.stack([inputs(x, stats, indices) for x in xb])
        yield torch.from_numpy(xb).to(DEVICE), torch.from_numpy(np.stack(yb).astype(np.int64)).to(DEVICE)


@torch.no_grad()
def predict(model, pond: str, year: int, stats: dict, indices: bool) -> tuple[np.ndarray, dict]:
    """Whole clip in one pass: mirror-pad to a multiple of 32, predict, crop back."""
    raw, prof = read_clip(RAW / f"{pond}_{year}.tif")
    z = normalise(raw, year, stats)
    if indices:
        z = np.concatenate([z, 3 * ndvi(raw)[None], 3 * ndwi(raw)[None]]).astype(np.float32)
    z = torch.from_numpy(z)[None].to(DEVICE)
    h, w = z.shape[-2:]
    ph, pw = -h % 32, -w % 32
    mode = "reflect" if ph < h and pw < w else "replicate"
    z = F.pad(z, (0, pw, 0, ph), mode=mode)
    model.eval()
    return model(z).argmax(1)[0, :h, :w].cpu().numpy().astype(np.uint8), prof


def read_label(pond: str) -> np.ndarray:
    with rasterio.open(LABELS / f"{pond}_{YEAR}.tif") as s:
        return s.read(1)


def evaluate(model, ponds, stats, indices) -> dict:
    return scores(sum(confusion(read_label(p), predict(model, p, YEAR, stats, indices)[0]) for p in ponds))


def train_run(cfg, seed, data, val, stats):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ind = cfg["indices"]
    model = build(ind).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    dice = smp.losses.DiceLoss("multiclass", ignore_index=IGNORE)
    rows, best, best_state = [], -1.0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot, n = 0.0, 0
        for xb, yb in batches(*data, stats, rng, ind):
            out = model(xb)
            loss = F.cross_entropy(out, yb, ignore_index=IGNORE)
            if LOSS == "ce_dice":
                loss = loss + dice(out, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb); n += len(xb)
        sched.step()
        s = evaluate(model, val, stats, ind)
        rows.append({**cfg, "seed": seed, "epoch": ep, "train_loss": round(tot / n, 4),
                     **{k: s[k] for k in ("miou", "iou_bare", "iou_water", "iou_veg", "acc")}})
        if s["miou"] > best:
            best, best_state = s["miou"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0:
            print(f"  indices={ind!s:5} lr={cfg['lr']:g} seed {seed} epoch {ep:3d}: loss {tot / n:.3f}  val mIoU {s['miou']:.3f}  (best {best:.3f})")
    return rows, best, best_state


def main():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    splits = pd.read_csv("data/splits.csv")
    lab = splits[splits.labeled]
    val, test = (sorted(lab.pond_id[lab.split == s]) for s in ("val", "test"))
    stats = json.loads((PATCHES / "norm.json").read_text())["years"]
    data = load_tiles("train")
    print(f"device {DEVICE}; {len(data[0])} train tiles; val ponds {len(val)}")

    all_rows, runs, states = [], [], {}
    for cfg in GRID:
        for seed in SEEDS:
            rows, best, state = train_run(cfg, seed, data, val, stats)
            all_rows += rows
            ep = max(rows, key=lambda r: r["miou"])
            runs.append({**cfg, "seed": seed, "best_epoch": ep["epoch"], **{k: ep[k] for k in
                         ("miou", "iou_bare", "iou_water", "iou_veg", "acc")}})
            states[(cfg["indices"], cfg["lr"], seed)] = state
    epochs, runs = pd.DataFrame(all_rows), pd.DataFrame(runs)
    Path("results").mkdir(exist_ok=True)
    epochs.to_csv("results/unet_epochs.csv", index=False)
    runs.to_csv("results/unet_runs.csv", index=False)
    print(runs.to_string(index=False))

    # choose the setting by mean best val mIoU over seeds, then that setting's best seed
    ind_best, lr_best = runs.groupby(["indices", "lr"]).miou.mean().idxmax()
    pick = runs[(runs.indices == ind_best) & (runs.lr == lr_best)].sort_values("miou").iloc[-1]
    ind = bool(pick.indices)
    model = build(ind).to(DEVICE)
    model.load_state_dict(states[(ind, pick.lr, int(pick.seed))])
    s = evaluate(model, val, stats, ind)
    CKPT.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "encoder": "resnet18", "in_channels": 6 if ind else 4,
                "classes": 3, "indices": ind, "lr": float(pick.lr), "loss": LOSS, "seed": int(pick.seed), "epoch": int(pick.best_epoch),
                "trained_on": "train", "val_scores": s}, CKPT)
    print(f"\nchosen: indices={ind} lr={pick.lr:g} seed={int(pick.seed)} epoch={int(pick.best_epoch)}; val {s}")

    OUT.mkdir(parents=True, exist_ok=True)
    for p in val + test:
        pred, prof = predict(model, p, YEAR, stats, ind)
        write_pred(pred, prof, OUT / f"{p}_{YEAR}.tif")
    print(f"checkpoint → {CKPT}; predictions for {len(val)} val + {len(test)} test ponds → {OUT} (test not scored)")

    fig, ax = plt.subplots(figsize=(7, 4))
    for (i, lr, sd), g in epochs.groupby(["indices", "lr", "seed"]):
        ax.plot(g.epoch, g.miou, label=f"{'+NDVI/NDWI' if i else '4 bands'}, lr {lr:g}, seed {sd}", lw=1.1)
    ax.set(xlabel="epoch", ylabel="val mIoU (whole ponds)", title="U-Net validation mIoU", ylim=(0.5, 1))
    ax.legend(fontsize=7); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig("results/figures/phase7_unet_curves.png", dpi=130)


if __name__ == "__main__":
    main()
