"""DenseCRF post-processing on the ensemble's probability maps.

DenseCRF (Krähenbühl & Koltun) refines pixel-wise predictions by combining
unary potentials from the model with pairwise potentials that encourage:

  1. spatial smoothness (nearby pixels share labels)
  2. appearance smoothness (pixels with similar RGB share labels)

For our task this should "snap" mask boundaries to natural image edges,
which is exactly the failure mode the diagnostics flagged (81% of error is
1-pixel boundary fuzz).

Usage
-----
    # Validate parameters on val OOF first (recommended):
    python postprocess_crf.py --run_dir checkpoints/ensemble5_highres2x \\
        --upscale_factor 2.0 --validate

    # Apply to test and write submission:
    python postprocess_crf.py --run_dir checkpoints/ensemble5_highres2x \\
        --upscale_factor 2.0 \\
        --out checkpoints/ensemble5_highres2x/submission_crf.csv

The defaults below are starting points from the original CRF paper (sxy=80,
srgb=13 for bilateral; sxy=3, compat=3 for Gaussian). Tune via CLI flags
if the validate IoU regresses.
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

import pydensecrf.densecrf as dcrf
from pydensecrf.utils import unary_from_softmax

from eth_mugs_dataset import ETHMugsDataset, NATIVE_H, NATIVE_W
from train import build_model, k_fold_split, pick_device
from utils import save_predictions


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
                probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
            prob_sum = prob_sum + probs
            n_views += 1
    return prob_sum / n_views


@torch.no_grad()
def ensemble_probs_native(models, image, args):
    """Run K-model TTA ensemble, return probs at native (252, 378) numpy array."""
    probs_stack = torch.stack([tta_one_model(m, image, args.scales) for m in models], dim=0)
    avg = probs_stack.mean(dim=0)
    avg = ETHMugsDataset.crop_to_native(avg, factor=args.upscale_factor)
    if args.upscale_factor != 1.0:
        avg = F.interpolate(avg, size=(NATIVE_H, NATIVE_W),
                            mode="bilinear", align_corners=False)
    return avg[0, 0].cpu().numpy()


def apply_crf(image_uint8, probs_fg, args):
    """Run DenseCRF on one image. Returns binary uint8 mask at (H, W) of probs."""
    h, w = probs_fg.shape

    # Build 2-class softmax: [P(bg), P(fg)]
    probs_2c = np.stack([1.0 - probs_fg, probs_fg], axis=0).astype(np.float32)
    # Avoid log(0) inside the unary energy.
    eps = 1e-7
    probs_2c = np.clip(probs_2c, eps, 1.0 - eps)

    d = dcrf.DenseCRF2D(w, h, 2)
    d.setUnaryEnergy(unary_from_softmax(probs_2c))

    # Smoothness kernel (Gaussian over coords): low-frequency blob preservation.
    d.addPairwiseGaussian(sxy=args.sxy_g, compat=args.compat_g)

    # Appearance kernel (Bilateral over coords + RGB): snaps to image edges.
    d.addPairwiseBilateral(sxy=args.sxy_b, srgb=args.srgb,
                           rgbim=np.ascontiguousarray(image_uint8),
                           compat=args.compat_b)

    Q = d.inference(args.n_iter)
    pred = np.argmax(Q, axis=0).reshape((h, w)).astype(np.uint8)
    return pred


def load_rgb_native(rgb_dir, image_id):
    """Load original RGB at native (252, 378), returns uint8 HxWx3 numpy array."""
    rgb = np.asarray(Image.open(os.path.join(rgb_dir, f"{image_id}_rgb.jpg")).convert("RGB"))
    return rgb


def load_models_excluding(args, device, exclude_fold):
    models = []
    for k in range(args.k_folds):
        if k == exclude_fold:
            continue
        ckpt = os.path.join(args.run_dir, f"fold_{k}", args.weights)
        m = build_model(args.model, args.base_channels, dropout=args.dropout).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()
        models.append(m)
    return models


def validate_crf(args, device):
    """Compare val OOF IoU before vs after CRF post-processing."""
    print("\n" + "=" * 70)
    print(" Validating CRF on val OOF predictions")
    print("=" * 70)

    train_data_root = os.path.join(args.data_root, "train_data")
    rgb_dir = os.path.join(train_data_root, "rgb")
    ious_pre, ious_post = [], []
    n = 0

    for fold in range(args.k_folds):
        models = load_models_excluding(args, device, exclude_fold=fold)
        _, val_ids = k_fold_split(train_data_root, args.k_folds, fold, args.seed)
        val_set = ETHMugsDataset(train_data_root, mode="val", augment=False, ids=val_ids,
                                 upscale_factor=args.upscale_factor)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)

        print(f"[INFO] Fold {fold}: processing {len(val_ids)} val imgs...")
        for i, (image_t, gt_mask) in enumerate(val_loader):
            image_t = image_t.to(device, non_blocking=True)
            gt_mask = gt_mask.to(device, non_blocking=True)

            probs_native = ensemble_probs_native(models, image_t, args)

            # GT at native: crop scaled-padded then downsample if needed.
            gt = ETHMugsDataset.crop_to_native(gt_mask, factor=args.upscale_factor)
            if args.upscale_factor != 1.0:
                gt = F.interpolate(gt.float(), size=(NATIVE_H, NATIVE_W), mode="nearest")
            gt_np = (gt > 0.5)[0, 0].cpu().numpy().astype(bool)

            # IoU before CRF
            pred_pre = probs_native > 0.5
            inter = np.logical_and(pred_pre, gt_np).sum()
            union = np.logical_or(pred_pre, gt_np).sum()
            ious_pre.append((inter + 1e-6) / (union + 1e-6))

            # IoU after CRF
            rgb = load_rgb_native(rgb_dir, val_ids[i])
            pred_post = apply_crf(rgb, probs_native, args).astype(bool)
            inter = np.logical_and(pred_post, gt_np).sum()
            union = np.logical_or(pred_post, gt_np).sum()
            ious_post.append((inter + 1e-6) / (union + 1e-6))
            n += 1

        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pre = float(np.mean(ious_pre))
    post = float(np.mean(ious_post))
    print(f"\n[INFO] Val OOF IoU before CRF: {pre:.4f}  ({n} images)")
    print(f"[INFO] Val OOF IoU after  CRF: {post:.4f}")
    print(f"[INFO] Δ = {post - pre:+.4f}")

    # Per-image change distribution
    deltas = np.array(ious_post) - np.array(ious_pre)
    n_better = int((deltas > 0).sum())
    n_worse = int((deltas < 0).sum())
    n_same = int((deltas == 0).sum())
    print(f"[INFO] Per-image: better={n_better}, worse={n_worse}, unchanged={n_same}")
    print(f"[INFO] Worst-case regression: {deltas.min():+.4f}  |  Best-case gain: {deltas.max():+.4f}")
    return pre, post


def predict_test(args, device):
    """Run ensemble + CRF on test set, write submission CSV."""
    print("\n" + "=" * 70)
    print(" Applying CRF to test set")
    print("=" * 70)

    models = []
    for k in range(args.k_folds):
        ckpt = os.path.join(args.run_dir, f"fold_{k}", args.weights)
        m = build_model(args.model, args.base_channels, dropout=args.dropout).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()
        models.append(m)
    print(f"[INFO] Loaded {len(models)} ensemble members")

    rgb_dir = os.path.join(args.data_root, "test_data/rgb")
    test_set = ETHMugsDataset(os.path.join(args.data_root, "test_data"), mode="test",
                              upscale_factor=args.upscale_factor)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)

    image_ids, masks = [], []
    for image_t, image_id in test_loader:
        image_t = image_t.to(device, non_blocking=True)
        probs_native = ensemble_probs_native(models, image_t, args)
        rgb = load_rgb_native(rgb_dir, image_id[0])
        mask = apply_crf(rgb, probs_native, args)
        image_ids.append(image_id[0])
        masks.append(mask)

    save_predictions(image_ids=image_ids, pred_masks=masks, save_path=args.out)
    print(f"[INFO] Wrote {args.out} ({len(image_ids)} predictions)")


def main():
    p = argparse.ArgumentParser(description="DenseCRF post-processing for the ensemble.",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # Data & model
    p.add_argument("--run_dir", default="checkpoints/ensemble5_highres2x")
    p.add_argument("--weights", choices=["best.pth", "swa.pth"], default="best.pth")
    p.add_argument("--data_root", default="./datasets")
    p.add_argument("--k_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="deep")
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.128)
    p.add_argument("--upscale_factor", type=float, default=2.0)
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.25, 0.875])
    # CRF parameters (defaults from the original DenseCRF paper)
    p.add_argument("--sxy_g", type=float, default=3.0,
                   help="Gaussian (smoothness) spatial std")
    p.add_argument("--compat_g", type=float, default=3.0,
                   help="Gaussian (smoothness) compatibility weight")
    p.add_argument("--sxy_b", type=float, default=80.0,
                   help="Bilateral (appearance) spatial std")
    p.add_argument("--srgb", type=float, default=13.0,
                   help="Bilateral (appearance) RGB std")
    p.add_argument("--compat_b", type=float, default=10.0,
                   help="Bilateral (appearance) compatibility weight")
    p.add_argument("--n_iter", type=int, default=5,
                   help="CRF mean-field iterations")
    # Modes
    p.add_argument("--validate", action="store_true",
                   help="Run val OOF + CRF and report IoU change. Recommended first.")
    p.add_argument("--no_test", action="store_true",
                   help="Skip the test submission step (for tuning runs).")
    p.add_argument("--out", default=None,
                   help="Submission CSV path. Defaults to <run_dir>/submission_crf.csv")
    args = p.parse_args()

    if args.out is None:
        args.out = os.path.join(args.run_dir, "submission_crf.csv")

    device = pick_device()
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Run dir: {args.run_dir}  weights: {args.weights}")
    print(f"[INFO] Upscale: {args.upscale_factor}  scales: {args.scales}")
    print(f"[INFO] CRF: gauss(sxy={args.sxy_g}, compat={args.compat_g}) | "
          f"bilat(sxy={args.sxy_b}, srgb={args.srgb}, compat={args.compat_b}) | "
          f"iters={args.n_iter}")

    if args.validate:
        validate_crf(args, device)

    if not args.no_test:
        predict_test(args, device)


if __name__ == "__main__":
    main()
