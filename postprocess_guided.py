"""Edge-aware mask refinement via the Guided Filter (He et al. 2010).

Drop-in replacement for the DenseCRF post-processing in
``postprocess_crf.py`` for environments where pydensecrf can't be built
(it doesn't compile cleanly on Python 3.13). Conceptually similar — both
refine mask boundaries using the RGB image as a guide so masks "snap" to
natural image edges — but the guided filter is a single linear pass with
two hyperparameters and zero external dependencies beyond numpy/scipy.

Usage
-----
    # Validate parameters on val OOF first (recommended):
    python postprocess_guided.py --run_dir checkpoints/ensemble5_highres2x \\
        --upscale_factor 2.0 --validate

    # Apply to test and write submission:
    python postprocess_guided.py --run_dir checkpoints/ensemble5_highres2x \\
        --upscale_factor 2.0 \\
        --out checkpoints/ensemble5_highres2x/submission_guided.csv
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import uniform_filter
from torch.utils.data import DataLoader

from eth_mugs_dataset import ETHMugsDataset, NATIVE_H, NATIVE_W
from train import build_model, k_fold_split, pick_device
from utils import save_predictions


def guided_filter_rgb(rgb_uint8, src, radius, eps):
    """Multi-channel guided filter (He et al. 2010).

    rgb_uint8 : (H, W, 3) uint8 — guide image
    src       : (H, W)    float32 — input probability map in [0, 1]
    radius    : int — half box-filter window size
    eps       : float — regularisation; smaller = sharper edge response

    Returns: (H, W) float32, edge-aligned with the RGB guide.
    """
    if rgb_uint8.dtype == np.uint8:
        I = rgb_uint8.astype(np.float32) / 255.0
    else:
        I = rgb_uint8.astype(np.float32)
    p = src.astype(np.float32)

    H, W, C = I.shape
    box = 2 * radius + 1

    def boxf(x):
        return uniform_filter(x, size=box, mode="reflect")

    # Per-channel means
    mean_I = np.stack([boxf(I[..., c]) for c in range(C)], axis=-1)            # (H, W, C)
    mean_p = boxf(p)                                                            # (H, W)
    mean_Ip = np.stack([boxf(I[..., c] * p) for c in range(C)], axis=-1)        # (H, W, C)

    # Covariance(I, p) per pixel, channel-wise
    cov_Ip = mean_Ip - mean_I * mean_p[..., None]                               # (H, W, C)

    # Covariance matrix of I per pixel (3x3)
    var_I = np.empty((H, W, C, C), dtype=np.float32)
    for i in range(C):
        for j in range(C):
            mean_IiIj = boxf(I[..., i] * I[..., j])
            var_I[..., i, j] = mean_IiIj - mean_I[..., i] * mean_I[..., j]
    # Add eps * I_3 to each pixel's covariance for invertibility
    var_I[..., 0, 0] += eps
    var_I[..., 1, 1] += eps
    var_I[..., 2, 2] += eps

    # Solve var_I @ a = cov_Ip pixel-wise. np.linalg.solve's batched gufunc
    # signature expects the RHS to have a trailing column axis; add+drop it.
    a = np.linalg.solve(var_I, cov_Ip[..., None])[..., 0]                       # (H, W, C)
    b = mean_p - (a * mean_I).sum(axis=-1)                                      # (H, W)

    mean_a = np.stack([boxf(a[..., c]) for c in range(C)], axis=-1)
    mean_b = boxf(b)

    q = (mean_a * I).sum(axis=-1) + mean_b
    return np.clip(q, 0.0, 1.0)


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
    return avg[0, 0].cpu().numpy().astype(np.float32)


def load_rgb_native(rgb_dir, image_id):
    return np.asarray(Image.open(os.path.join(rgb_dir, f"{image_id}_rgb.jpg")).convert("RGB"))


def load_models(args, device, exclude_fold=None):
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


def validate(args, device):
    print("\n" + "=" * 70)
    print(" Validating guided-filter refinement on val OOF predictions")
    print("=" * 70)

    train_data_root = os.path.join(args.data_root, "train_data")
    rgb_dir = os.path.join(train_data_root, "rgb")
    ious_pre, ious_post = [], []

    for fold in range(args.k_folds):
        models = load_models(args, device, exclude_fold=fold)
        _, val_ids = k_fold_split(train_data_root, args.k_folds, fold, args.seed)
        val_set = ETHMugsDataset(train_data_root, mode="val", augment=False, ids=val_ids,
                                 upscale_factor=args.upscale_factor)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)

        print(f"[INFO] Fold {fold}: processing {len(val_ids)} val imgs...")
        for i, (image_t, gt_mask) in enumerate(val_loader):
            image_t = image_t.to(device, non_blocking=True)
            gt_mask = gt_mask.to(device, non_blocking=True)

            probs_native = ensemble_probs_native(models, image_t, args)

            gt = ETHMugsDataset.crop_to_native(gt_mask, factor=args.upscale_factor)
            if args.upscale_factor != 1.0:
                gt = F.interpolate(gt.float(), size=(NATIVE_H, NATIVE_W), mode="nearest")
            gt_np = (gt > 0.5)[0, 0].cpu().numpy().astype(bool)

            pred_pre = probs_native > args.threshold
            inter = np.logical_and(pred_pre, gt_np).sum()
            union = np.logical_or(pred_pre, gt_np).sum()
            ious_pre.append((inter + 1e-6) / (union + 1e-6))

            rgb = load_rgb_native(rgb_dir, val_ids[i])
            refined = guided_filter_rgb(rgb, probs_native, args.radius, args.eps)
            pred_post = refined > args.threshold
            inter = np.logical_and(pred_post, gt_np).sum()
            union = np.logical_or(pred_post, gt_np).sum()
            ious_post.append((inter + 1e-6) / (union + 1e-6))

        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pre = float(np.mean(ious_pre))
    post = float(np.mean(ious_post))
    n = len(ious_pre)
    deltas = np.array(ious_post) - np.array(ious_pre)
    print(f"\n[INFO] Val OOF IoU before guided filter: {pre:.4f}  ({n} images)")
    print(f"[INFO] Val OOF IoU after  guided filter: {post:.4f}")
    print(f"[INFO] Δ = {post - pre:+.4f}")
    n_better = int((deltas > 0).sum())
    n_worse = int((deltas < 0).sum())
    n_same = int((deltas == 0).sum())
    print(f"[INFO] Per-image: better={n_better}  worse={n_worse}  unchanged={n_same}")
    print(f"[INFO] Worst regression: {deltas.min():+.4f}  |  Best gain: {deltas.max():+.4f}")
    return pre, post


def predict_test(args, device):
    print("\n" + "=" * 70)
    print(" Applying guided filter to test set")
    print("=" * 70)

    models = load_models(args, device)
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
        refined = guided_filter_rgb(rgb, probs_native, args.radius, args.eps)
        mask = (refined > args.threshold).astype(np.uint8)
        image_ids.append(image_id[0])
        masks.append(mask)

    save_predictions(image_ids=image_ids, pred_masks=masks, save_path=args.out)
    print(f"[INFO] Wrote {args.out} ({len(image_ids)} predictions)")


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
    p.add_argument("--upscale_factor", type=float, default=2.0)
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.25, 0.875])
    # Guided filter parameters
    p.add_argument("--radius", type=int, default=4,
                   help="Box-filter half-window radius. Smaller = more local edge response.")
    p.add_argument("--eps", type=float, default=1e-3,
                   help="Regularisation. Smaller = sharper edges; larger = smoother.")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Binarisation threshold applied to refined probabilities.")
    p.add_argument("--validate", action="store_true",
                   help="Run val OOF and report IoU before vs after.")
    p.add_argument("--no_test", action="store_true",
                   help="Skip test submission step (use during tuning).")
    p.add_argument("--out", default=None,
                   help="Submission CSV path. Defaults to <run_dir>/submission_guided.csv")
    args = p.parse_args()

    if args.out is None:
        args.out = os.path.join(args.run_dir, "submission_guided.csv")

    device = pick_device()
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Run dir: {args.run_dir}  weights: {args.weights}")
    print(f"[INFO] Upscale: {args.upscale_factor}  scales: {args.scales}")
    print(f"[INFO] Guided filter: radius={args.radius}  eps={args.eps}  threshold={args.threshold}")

    if args.validate:
        validate(args, device)
    if not args.no_test:
        predict_test(args, device)


if __name__ == "__main__":
    main()
