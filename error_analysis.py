"""Per-image error analysis on val with leave-one-fold-out predictions.

For each fold k, predict its val images with the other K-1 checkpoints
(unbiased estimate of test-time behaviour). Compute per-image IoU at the
default threshold, sort, and dump:

  - per_image_iou.csv          all images, sorted ascending by IoU
  - per_image_iou.json         same as CSV, machine-readable
  - worst_N.png                4-panel visualisation of the worst N images
                               (rgb | gt | pred | error map)
  - best_N.png                 same for the best N (sanity check)
  - histogram.png              IoU distribution

Use the visualisations to look for *patterns* in the failure cases (small
mugs, occlusion, weird lighting, multiple mugs, ...). Patterns suggest
targeted augmentations or architecture changes.

Usage
-----
    python error_analysis.py --run_dir checkpoints/ensemble5_100ep
"""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless safe
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from eth_mugs_dataset import ETHMugsDataset
from train import build_model, k_fold_split, pick_device


@torch.no_grad()
def tta_probs(models, image, scales):
    _, _, h, w = image.shape
    prob_sum = torch.zeros_like(image[:, :1])
    n_views = 0
    for scale in scales:
        if scale == 1.0:
            view_base = image
        else:
            new_h = int(round(h * scale / 16) * 16)
            new_w = int(round(w * scale / 16) * 16)
            view_base = F.interpolate(image, size=(new_h, new_w), mode="bilinear", align_corners=False)
        for flip in (False, True):
            view = torch.flip(view_base, dims=[-1]) if flip else view_base
            for m in models:
                logits = m(view)
                probs = torch.sigmoid(logits)
                if flip:
                    probs = torch.flip(probs, dims=[-1])
                if scale != 1.0:
                    probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
                prob_sum = prob_sum + probs
                n_views += 1
    return prob_sum / n_views


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", default="checkpoints/ensemble5_100ep")
    p.add_argument("--weights", choices=["best.pth", "swa.pth"], default="best.pth")
    p.add_argument("--data_root", default="./datasets")
    p.add_argument("--k_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="deep")
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.128)
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.25, 0.875])
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--n_worst", type=int, default=16)
    p.add_argument("--n_best", type=int, default=4)
    p.add_argument("--upscale_factor", type=float, default=1.0,
                   help="Match the upscale_factor used at training.")
    p.add_argument("--out_dir", default=None, help="Defaults to <run_dir>/error_analysis/")
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(args.run_dir, "error_analysis")
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    device = pick_device()
    print(f"[INFO] Device: {device}")
    train_data_root = os.path.join(args.data_root, "train_data")

    results = []  # each: {image_id, fold, iou, gt, pred}
    for fold in range(args.k_folds):
        models = []
        for k in range(args.k_folds):
            if k == fold:
                continue
            ckpt = os.path.join(args.run_dir, f"fold_{k}", args.weights)
            m = build_model(args.model, args.base_channels, dropout=args.dropout).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device))
            m.eval()
            models.append(m)

        _, val_ids = k_fold_split(train_data_root, args.k_folds, fold, args.seed)
        val_set = ETHMugsDataset(train_data_root, mode="val", augment=False, ids=val_ids,
                                 upscale_factor=args.upscale_factor)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)

        print(f"[INFO] Fold {fold}: predicting {len(val_ids)} val imgs with {len(models)} models...")
        for i, (image, gt_mask) in enumerate(val_loader):
            image_id = val_ids[i]
            image_g = image.to(device, non_blocking=True)
            gt_g = gt_mask.to(device, non_blocking=True)
            prob = tta_probs(models, image_g, args.scales)
            prob_n = ETHMugsDataset.crop_to_native(prob, factor=args.upscale_factor)[0, 0].cpu().numpy()
            gt_n = ETHMugsDataset.crop_to_native(gt_g, factor=args.upscale_factor)[0, 0].cpu().bool().numpy()
            pred_n = prob_n > args.threshold

            inter = np.logical_and(pred_n, gt_n).sum()
            union = np.logical_or(pred_n, gt_n).sum()
            iou = float((inter + 1e-6) / (union + 1e-6))

            results.append({
                "image_id": image_id,
                "fold": fold,
                "iou": iou,
                "gt": gt_n,
                "pred": pred_n,
                "n_gt": int(gt_n.sum()),
                "n_pred": int(pred_n.sum()),
            })

        for m in models:
            del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results.sort(key=lambda r: r["iou"])

    # --- CSV / JSON --------------------------------------------------------
    csv_path = os.path.join(out_dir, "per_image_iou.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "fold", "iou", "n_gt_pixels", "n_pred_pixels"])
        for r in results:
            w.writerow([r["image_id"], r["fold"], f"{r['iou']:.4f}", r["n_gt"], r["n_pred"]])
    print(f"[INFO] Wrote {csv_path}")

    json_path = os.path.join(out_dir, "per_image_iou.json")
    with open(json_path, "w") as f:
        json.dump([{k: v for k, v in r.items() if k not in ("gt", "pred")} for r in results],
                  f, indent=2)

    # --- summary stats -----------------------------------------------------
    ious = np.array([r["iou"] for r in results])
    print(f"\n[INFO] Per-image IoU stats over {len(ious)} val images:")
    print(f"        mean:        {ious.mean():.4f}")
    print(f"        median:      {np.median(ious):.4f}")
    print(f"        25th pct:    {np.percentile(ious, 25):.4f}")
    print(f"        10th pct:    {np.percentile(ious, 10):.4f}")
    print(f"        worst:       {ious[0]:.4f}  ({results[0]['image_id']})")
    print(f"        n iou < 0.50: {int((ious < 0.5).sum())}")
    print(f"        n iou < 0.70: {int((ious < 0.7).sum())}")
    print(f"        n iou < 0.80: {int((ious < 0.8).sum())}")
    print(f"        n iou < 0.90: {int((ious < 0.9).sum())}")
    print(f"        n iou == 1.0: {int((ious > 0.999).sum())}")

    # --- histogram ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ious, bins=40, range=(0, 1), color="steelblue", edgecolor="black")
    ax.axvline(ious.mean(), color="red", linestyle="--", label=f"mean = {ious.mean():.3f}")
    ax.set_xlabel("Per-image IoU (val, OOF, threshold=0.5)")
    ax.set_ylabel("Number of images")
    ax.set_title(f"Distribution of per-image val IoU  (n={len(ious)})")
    ax.legend()
    fig.tight_layout()
    hist_path = os.path.join(out_dir, "histogram.png")
    fig.savefig(hist_path, dpi=100)
    plt.close(fig)
    print(f"[INFO] Wrote {hist_path}")

    # --- panel renderer ----------------------------------------------------
    def load_rgb(image_id):
        return np.asarray(Image.open(os.path.join(train_data_root, "rgb", f"{image_id}_rgb.jpg")).convert("RGB"))

    def make_panel(rows, fname):
        n = len(rows)
        fig, axes = plt.subplots(n, 4, figsize=(14, 3.2 * n))
        if n == 1:
            axes = axes[np.newaxis, :]
        for i, r in enumerate(rows):
            rgb = load_rgb(r["image_id"])
            axes[i, 0].imshow(rgb)
            axes[i, 0].set_title(f"{r['image_id']}  |  iou={r['iou']:.3f}  fold={r['fold']}")
            axes[i, 0].axis("off")

            axes[i, 1].imshow(r["gt"], cmap="gray", vmin=0, vmax=1)
            axes[i, 1].set_title(f"GT  ({r['n_gt']} px)")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(r["pred"], cmap="gray", vmin=0, vmax=1)
            axes[i, 2].set_title(f"Pred  ({r['n_pred']} px)")
            axes[i, 2].axis("off")

            err = np.zeros((*r["gt"].shape, 3), dtype=np.float32)
            tp = r["pred"] & r["gt"]
            fp = r["pred"] & ~r["gt"]
            fn = ~r["pred"] & r["gt"]
            err[tp] = [0.0, 0.7, 0.0]
            err[fp] = [1.0, 0.0, 0.0]
            err[fn] = [0.0, 0.0, 1.0]
            axes[i, 3].imshow(err)
            axes[i, 3].set_title("green=TP  red=FP  blue=FN")
            axes[i, 3].axis("off")
        fig.tight_layout()
        fig.savefig(fname, dpi=80, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Wrote {fname}")

    if args.n_worst > 0:
        worst_path = os.path.join(out_dir, f"worst_{args.n_worst}.png")
        make_panel(results[:args.n_worst], worst_path)
    if args.n_best > 0:
        best_path = os.path.join(out_dir, f"best_{args.n_best}.png")
        make_panel(results[-args.n_best:][::-1], best_path)


if __name__ == "__main__":
    main()
