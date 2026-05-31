"""Find the best probability threshold for the ensemble's averaged predictions.

Strategy
--------
For each fold k, predict that fold's val images using the *other* K-1
checkpoints (leave-one-fold-out). This simulates the test-time setting where
no model has seen the image during training, while still letting us evaluate
against ground truth. Concatenate the (probability, gt) pairs across all
folds and sweep thresholds to find the one that maximises mean per-image IoU
(the Kaggle metric).

Usage
-----
    python tune_threshold.py --run_dir checkpoints/ensemble5_100ep \\
        --scales 1.0 1.25 0.875

Then re-run predict_ensemble.py with --threshold <best> to produce a fresh
submission CSV.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from eth_mugs_dataset import ETHMugsDataset
from train import build_model, k_fold_split, pick_device


@torch.no_grad()
def tta_probs(models, image, device, scales):
    """Average sigmoid probs across (models, scales, flips) for one batch."""
    _, _, h, w = image.shape
    prob_sum = torch.zeros_like(image[:, :1])  # (B, 1, H, W)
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
            for model in models:
                logits = model(view)
                probs = torch.sigmoid(logits)
                if flip:
                    probs = torch.flip(probs, dims=[-1])
                if scale != 1.0:
                    probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
                prob_sum = prob_sum + probs
                n_views += 1
    return prob_sum / n_views


def collect_oof_pairs(args, device):
    """For each fold k, predict its val images with the other K-1 models.

    Returns a list of (prob_native_2d, gt_native_2d) torch CPU tensors at
    native resolution (252, 378), one per val image across all folds.
    """
    pairs = []
    train_data_root = os.path.join(args.data_root, "train_data")

    for fold in range(args.k_folds):
        models = []
        for k in range(args.k_folds):
            if k == fold:
                continue
            ckpt_path = os.path.join(args.run_dir, f"fold_{k}", args.weights)
            m = build_model(args.model, args.base_channels, dropout=args.dropout).to(device)
            m.load_state_dict(torch.load(ckpt_path, map_location=device))
            m.eval()
            models.append(m)

        _, val_ids = k_fold_split(train_data_root, args.k_folds, fold, args.seed)
        val_set = ETHMugsDataset(train_data_root, mode="val", augment=False, ids=val_ids,
                                 upscale_factor=args.upscale_factor)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                                num_workers=args.num_workers,
                                pin_memory=(device.type == "cuda"))

        print(f"[INFO] Fold {fold}: predicting {len(val_ids)} val imgs with {len(models)} models...")
        for image, gt_mask in val_loader:
            image = image.to(device, non_blocking=True)
            gt_mask = gt_mask.to(device, non_blocking=True)
            prob = tta_probs(models, image, device, args.scales)
            prob_native = ETHMugsDataset.crop_to_native(prob, factor=args.upscale_factor)[0, 0].cpu()
            gt_native = ETHMugsDataset.crop_to_native(gt_mask, factor=args.upscale_factor)[0, 0].bool().cpu()
            pairs.append((prob_native, gt_native))

        # Free GPU memory between folds.
        for m in models:
            del m
        torch.cuda.empty_cache()

    return pairs


def sweep(pairs, thresholds):
    """Mean per-image IoU at each threshold."""
    results = []
    for t in thresholds:
        ious = []
        for prob, gt in pairs:
            pred = prob > t
            inter = (pred & gt).sum().item()
            union = (pred | gt).sum().item()
            ious.append((inter + 1e-6) / (union + 1e-6))
        results.append((float(t), float(np.mean(ious))))
    return results


def main():
    parser = argparse.ArgumentParser(description="Threshold sweep for the K-fold ensemble.")
    parser.add_argument("--run_dir", default="checkpoints/ensemble5_100ep",
                        help="Directory containing fold_0/ ... fold_{K-1}/ subdirs.")
    parser.add_argument("--weights", choices=["best.pth", "swa.pth"], default="best.pth")
    parser.add_argument("--data_root", default="./datasets")
    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="deep")
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.128)
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.25, 0.875])
    parser.add_argument("--threshold_min", type=float, default=0.30)
    parser.add_argument("--threshold_max", type=float, default=0.70)
    parser.add_argument("--threshold_step", type=float, default=0.02)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--upscale_factor", type=float, default=1.0,
                        help="Match the upscale_factor used at training.")
    parser.add_argument("--out", default=None,
                        help="Optional path to write a JSON sweep summary.")
    args = parser.parse_args()

    device = pick_device()
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Weights: {args.weights}  |  scales: {args.scales}")

    pairs = collect_oof_pairs(args, device)
    print(f"[INFO] Collected {len(pairs)} (prob, gt) pairs across {args.k_folds} folds.")

    thresholds = np.arange(args.threshold_min,
                           args.threshold_max + args.threshold_step / 2,
                           args.threshold_step)
    results = sweep(pairs, thresholds)

    print()
    print(f"{'threshold':>10s}  {'mean IoU':>10s}")
    for t, m in results:
        marker = "  <-- best" if abs(t - max(results, key=lambda x: x[1])[0]) < 1e-9 else ""
        marker = "  (current)" if abs(t - 0.5) < 1e-9 else marker
        print(f"{t:>10.3f}  {m:>10.4f}{marker}")

    best_t, best_iou = max(results, key=lambda x: x[1])
    iou_at_05 = next((m for t, m in results if abs(t - 0.5) < 1e-9), None)

    print(f"\n[INFO] Best threshold: {best_t:.3f}  (mean IoU = {best_iou:.4f})")
    if iou_at_05 is not None:
        delta = best_iou - iou_at_05
        print(f"[INFO] At 0.500:        mean IoU = {iou_at_05:.4f}")
        print(f"[INFO] Improvement:     +{delta:.4f}")
        if delta < 0.001:
            print("[INFO] Negligible improvement -- 0.5 is essentially optimal.")
        else:
            print(f"[INFO] Re-run predict_ensemble.py with --threshold {best_t:.3f} to apply.")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({
                "best_threshold": best_t,
                "best_iou": best_iou,
                "iou_at_0_5": iou_at_05,
                "sweep": [{"threshold": t, "mean_iou": m} for t, m in results],
                "scales": list(args.scales),
                "weights": args.weights,
                "k_folds": args.k_folds,
                "n_pairs": len(pairs),
            }, f, indent=2)
        print(f"[INFO] Wrote {args.out}")


if __name__ == "__main__":
    main()
