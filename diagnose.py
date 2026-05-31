"""Diagnostic suite for the trained K-fold ensemble.

Runs three diagnostics off existing checkpoints + data, no training needed:

  1. Test-set confidence  -- pseudo-label feasibility check
  2. Val OOF connected-component error decomposition
                          -- whole-object FN/FP vs boundary errors
  3. Inter-model agreement on test pixels
                          -- variance left to ensemble away

Each output is decision-relevant; the printed summary at the end maps the
diagnostic findings to a recommended next experiment.

Usage
-----
    python diagnose.py --run_dir checkpoints/ensemble5_highres2x \\
        --upscale_factor 2.0 --scales 1.0 1.25 0.875
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader

from eth_mugs_dataset import ETHMugsDataset, NATIVE_H, NATIVE_W
from train import build_model, k_fold_split, pick_device


@torch.no_grad()
def tta_one_model(model, image, scales):
    """Multi-scale + flip TTA for a single model. Returns avg probs at input H, W."""
    _, _, h, w = image.shape
    prob_sum = torch.zeros_like(image[:, :1])
    n_views = 0
    for scale in scales:
        if scale == 1.0:
            view_base = image
        else:
            new_h = int(round(h * scale / 16) * 16)
            new_w = int(round(w * scale / 16) * 16)
            view_base = F.interpolate(image, size=(new_h, new_w),
                                      mode="bilinear", align_corners=False)
        for flip in (False, True):
            view = torch.flip(view_base, dims=[-1]) if flip else view_base
            logits = model(view)
            probs = torch.sigmoid(logits)
            if flip:
                probs = torch.flip(probs, dims=[-1])
            if scale != 1.0:
                probs = F.interpolate(probs, size=(h, w),
                                      mode="bilinear", align_corners=False)
            prob_sum = prob_sum + probs
            n_views += 1
    return prob_sum / n_views


def load_models(args, device, exclude_fold=None):
    models = []
    for fold in range(args.k_folds):
        if fold == exclude_fold:
            continue
        ckpt = os.path.join(args.run_dir, f"fold_{fold}", args.weights)
        m = build_model(args.model, args.base_channels, dropout=args.dropout).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()
        models.append(m)
    return models


def diag_test_confidence(args, device):
    """Diagnostic 1 + 3: test-set confidence + inter-model agreement."""
    print("\n" + "=" * 70)
    print(" Diagnostic 1+3: Test-set confidence and inter-model agreement")
    print("=" * 70)

    models = load_models(args, device)
    print(f"[INFO] Loaded {len(models)} models from {args.run_dir}")

    test_set = ETHMugsDataset(os.path.join(args.data_root, "test_data"), mode="test",
                              upscale_factor=args.upscale_factor)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)

    per_image = []
    agreement_counts = np.zeros(len(models) + 1, dtype=np.int64)  # 0..K positive votes
    total_pixels = 0

    for image, image_id in test_loader:
        image = image.to(device, non_blocking=True)

        # Per-model probs at native resolution
        per_model_probs_native = []
        for m in models:
            probs = tta_one_model(m, image, args.scales)
            probs = ETHMugsDataset.crop_to_native(probs, factor=args.upscale_factor)
            if args.upscale_factor != 1.0:
                probs = F.interpolate(probs, size=(NATIVE_H, NATIVE_W),
                                      mode="bilinear", align_corners=False)
            per_model_probs_native.append(probs[0, 0].cpu().numpy())

        avg = np.mean(per_model_probs_native, axis=0)

        # Inter-model agreement (count K-of-K positive votes per pixel)
        bin_stack = np.stack([(p > 0.5) for p in per_model_probs_native], axis=0)
        n_pos = bin_stack.sum(axis=0)
        for k in range(len(models) + 1):
            agreement_counts[k] += int((n_pos == k).sum())
        total_pixels += avg.size

        # Per-image confidence
        frac_high = float((avg > 0.95).mean())
        frac_low = float((avg < 0.05).mean())
        frac_uncertain = float(((avg >= 0.4) & (avg <= 0.6)).mean())
        per_image.append({
            "image_id": image_id[0],
            "frac_high_conf": frac_high,
            "frac_low_conf": frac_low,
            "frac_confident": frac_high + frac_low,
            "frac_uncertain": frac_uncertain,
            "mean_abs_dev": float(np.mean(np.abs(avg - 0.5))),
        })

    very_conf = sum(1 for p in per_image if p["frac_confident"] > 0.99)
    conf = sum(1 for p in per_image if p["frac_confident"] > 0.95)
    has_uncertain = sum(1 for p in per_image if p["frac_uncertain"] > 0.05)

    consensus_pct = (agreement_counts[0] + agreement_counts[-1]) / total_pixels * 100
    disagree_pct = 100.0 - consensus_pct

    print(f"\nTest images: {len(per_image)}")
    print(f"\nPseudo-label feasibility:")
    print(f"  >99% pixels confident:     {very_conf:3d}/{len(per_image)} ({100*very_conf/len(per_image):.0f}%)")
    print(f"  >95% pixels confident:     {conf:3d}/{len(per_image)} ({100*conf/len(per_image):.0f}%)")
    print(f"  >5% pixels in [0.4,0.6]:   {has_uncertain:3d}/{len(per_image)} ({100*has_uncertain/len(per_image):.0f}%)")

    per_image_sorted = sorted(per_image, key=lambda p: -p["frac_uncertain"])
    print(f"\nTop 10 most uncertain test images (where pseudo-labeling can't help):")
    for p in per_image_sorted[:10]:
        print(f"  {p['image_id']}: {p['frac_uncertain']*100:5.2f}% uncertain pixels")

    print(f"\nInter-model agreement on test pixels (K={len(models)} models):")
    for k, c in enumerate(agreement_counts):
        print(f"  {k}/{len(models)} predict positive: {c/total_pixels*100:6.3f}%")
    print(f"  Consensus (0 or {len(models)}): {consensus_pct:6.3f}%")
    print(f"  Any disagreement:        {disagree_pct:6.3f}%")

    return {
        "n_images": len(per_image),
        "very_confident_images": very_conf,
        "confident_images": conf,
        "uncertain_images": has_uncertain,
        "consensus_pct": float(consensus_pct),
        "disagreement_pct": float(disagree_pct),
        "agreement_counts": agreement_counts.tolist(),
        "total_pixels": int(total_pixels),
        "per_image": per_image,
    }


def categorize_components(pred, gt, iou_thresh=0.3):
    """Connected-component matching between pred and gt masks.

    Returns dict of pixel counts:
      tp, boundary_fp, boundary_fn, spurious_fp, missed_fn
    plus object counts.
    """
    pred_labels, n_pred = ndimage.label(pred)
    gt_labels, n_gt = ndimage.label(gt)

    pred_matched = np.zeros(n_pred + 1, dtype=bool)
    gt_matched = np.zeros(n_gt + 1, dtype=bool)

    # Greedy match by IoU. n is small (<50), brute force is fine.
    for pi in range(1, n_pred + 1):
        pmask = (pred_labels == pi)
        if not pmask.any():
            continue
        for gi in range(1, n_gt + 1):
            gmask = (gt_labels == gi)
            inter = np.logical_and(pmask, gmask).sum()
            if inter == 0:
                continue
            union = np.logical_or(pmask, gmask).sum()
            if inter / union > iou_thresh:
                pred_matched[pi] = True
                gt_matched[gi] = True

    spurious_pred = np.zeros_like(pred, dtype=bool)
    missed_gt = np.zeros_like(gt, dtype=bool)
    for pi in range(1, n_pred + 1):
        if not pred_matched[pi]:
            spurious_pred |= (pred_labels == pi)
    for gi in range(1, n_gt + 1):
        if not gt_matched[gi]:
            missed_gt |= (gt_labels == gi)

    matched_pred = pred & ~spurious_pred
    matched_gt = gt & ~missed_gt

    tp = int((pred & gt).sum())
    boundary_fp = int((matched_pred & ~gt).sum())
    boundary_fn = int((matched_gt & ~pred).sum())
    spurious_fp = int((spurious_pred & ~gt).sum())
    missed_fn = int((missed_gt & ~pred).sum())

    return {
        "tp": tp,
        "boundary_fp": boundary_fp,
        "boundary_fn": boundary_fn,
        "spurious_fp": spurious_fp,
        "missed_fn": missed_fn,
        "n_gt_objects": int(n_gt),
        "n_pred_objects": int(n_pred),
        "n_missed": int((~gt_matched[1:]).sum()),
        "n_spurious": int((~pred_matched[1:]).sum()),
    }


def diag_val_decomposition(args, device):
    """Diagnostic 2: connected-component error decomposition on val (OOF)."""
    print("\n" + "=" * 70)
    print(" Diagnostic 2: Val OOF error decomposition by component type")
    print("=" * 70)

    train_data_root = os.path.join(args.data_root, "train_data")
    totals = {
        "tp": 0, "boundary_fp": 0, "boundary_fn": 0,
        "spurious_fp": 0, "missed_fn": 0,
        "n_gt_objects": 0, "n_pred_objects": 0,
        "n_missed": 0, "n_spurious": 0,
    }
    per_image = []

    for fold in range(args.k_folds):
        models = load_models(args, device, exclude_fold=fold)
        _, val_ids = k_fold_split(train_data_root, args.k_folds, fold, args.seed)
        val_set = ETHMugsDataset(train_data_root, mode="val", augment=False, ids=val_ids,
                                 upscale_factor=args.upscale_factor)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)

        print(f"[INFO] Fold {fold}: processing {len(val_ids)} val imgs with {len(models)} other-fold models...")
        for i, (image, gt_mask) in enumerate(val_loader):
            image = image.to(device, non_blocking=True)
            gt_mask = gt_mask.to(device, non_blocking=True)

            probs = torch.stack([tta_one_model(m, image, args.scales) for m in models], dim=0).mean(dim=0)
            probs = ETHMugsDataset.crop_to_native(probs, factor=args.upscale_factor)
            gt = ETHMugsDataset.crop_to_native(gt_mask, factor=args.upscale_factor)

            pred_np = (probs > 0.5)[0, 0].cpu().numpy().astype(bool)
            gt_np = (gt > 0.5)[0, 0].cpu().numpy().astype(bool)

            stats = categorize_components(pred_np, gt_np)
            for k, v in stats.items():
                if k in totals:
                    totals[k] += v
            per_image.append({"image_id": val_ids[i], "fold": fold, **stats})

        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_err = totals["boundary_fp"] + totals["boundary_fn"] + totals["spurious_fp"] + totals["missed_fn"]

    print(f"\nObject-level totals across all val images:")
    print(f"  GT objects:                       {totals['n_gt_objects']}")
    print(f"  Predicted objects:                {totals['n_pred_objects']}")
    if totals["n_gt_objects"] > 0:
        print(f"  Missed GT objects (no match):     {totals['n_missed']}  "
              f"({100*totals['n_missed']/totals['n_gt_objects']:.1f}% of GT)")
    if totals["n_pred_objects"] > 0:
        print(f"  Spurious pred objects (no match): {totals['n_spurious']}  "
              f"({100*totals['n_spurious']/totals['n_pred_objects']:.1f}% of pred)")

    print(f"\nError pixel decomposition (total error pixels = {total_err}):")
    if total_err > 0:
        print(f"  Boundary FP (matched-obj pred too big):    {totals['boundary_fp']:>10}  "
              f"({100*totals['boundary_fp']/total_err:5.1f}%)")
        print(f"  Boundary FN (matched-obj pred too small):  {totals['boundary_fn']:>10}  "
              f"({100*totals['boundary_fn']/total_err:5.1f}%)")
        print(f"  Spurious FP (whole non-mug predicted):     {totals['spurious_fp']:>10}  "
              f"({100*totals['spurious_fp']/total_err:5.1f}%)")
        print(f"  Missed FN (whole mug missed):              {totals['missed_fn']:>10}  "
              f"({100*totals['missed_fn']/total_err:5.1f}%)")
        boundary_pct = (totals['boundary_fp'] + totals['boundary_fn']) / total_err * 100
        whole_obj_pct = (totals['spurious_fp'] + totals['missed_fn']) / total_err * 100
        print(f"\n  Boundary errors (any kind):     {boundary_pct:5.1f}% of total error")
        print(f"  Whole-object errors (any kind): {whole_obj_pct:5.1f}% of total error")

    return {**totals, "total_error_pixels": total_err, "per_image": per_image[:50]}


def print_recommendation(test_diag, val_diag):
    """Map the numbers to a recommended next experiment."""
    print("\n" + "=" * 70)
    print(" Recommended next move based on the diagnostics")
    print("=" * 70)

    if test_diag is not None:
        useful_imgs = test_diag["confident_images"]
        n_imgs = test_diag["n_images"]
        useful_frac = useful_imgs / n_imgs
        print(f"\nPseudo-label feasibility: {useful_imgs}/{n_imgs} images are >95% confident.")
        if useful_frac >= 0.85:
            print("  -> Pseudo-labeling has plenty of clean signal. EXPECTED USEFUL.")
        elif useful_frac >= 0.6:
            print("  -> Mixed signal. Pseudo-labeling possible but expect lower yield.")
        else:
            print("  -> Test set is largely uncertain. Pseudo-labeling likely won't help much.")

    if val_diag is not None and val_diag["total_error_pixels"] > 0:
        spurious_pct = val_diag["spurious_fp"] / val_diag["total_error_pixels"] * 100
        missed_pct = val_diag["missed_fn"] / val_diag["total_error_pixels"] * 100
        boundary_pct = (val_diag["boundary_fp"] + val_diag["boundary_fn"]) / val_diag["total_error_pixels"] * 100
        print(f"\nVal error breakdown: boundary {boundary_pct:.0f}% / spurious {spurious_pct:.0f}% / missed {missed_pct:.0f}%")
        if spurious_pct > 35:
            print("  -> Distractor confusion is the dominant failure mode.")
            print("  -> Best lever: pseudo-labeling (expose model to test-distribution distractors).")
        elif missed_pct > 35:
            print("  -> Missed-object failure is dominant.")
            print("  -> Best levers: copy-paste / scale-jitter augmentation, possibly higher resolution.")
        elif boundary_pct > 70:
            print("  -> Errors are mostly boundary fuzz around correct objects.")
            print("  -> Likely at the inherent floor; large further gains unlikely.")
        else:
            print("  -> Mixed failure modes; multiple levers in play.")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", default="checkpoints/ensemble5_highres2x")
    p.add_argument("--weights", choices=["best.pth", "swa.pth"], default="best.pth")
    p.add_argument("--data_root", default="./datasets")
    p.add_argument("--k_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="deep")
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.128)
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.25, 0.875])
    p.add_argument("--upscale_factor", type=float, default=2.0)
    p.add_argument("--out_dir", default=None,
                   help="Defaults to <run_dir>/diagnostics/")
    p.add_argument("--skip_test", action="store_true")
    p.add_argument("--skip_val", action="store_true")
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(args.run_dir, "diagnostics")
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    device = pick_device()
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Run dir: {args.run_dir}")
    print(f"[INFO] Weights: {args.weights} | upscale: {args.upscale_factor} | scales: {args.scales}")

    results = {}
    if not args.skip_test:
        results["test_confidence"] = diag_test_confidence(args, device)
    if not args.skip_val:
        results["val_decomposition"] = diag_val_decomposition(args, device)

    print_recommendation(results.get("test_confidence"), results.get("val_decomposition"))

    out_path = os.path.join(out_dir, "diagnostics.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[INFO] Wrote {out_path}")


if __name__ == "__main__":
    main()
