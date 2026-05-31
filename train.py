"""Train a model on the ETH-mugs dataset and write a Kaggle submission CSV."""

import argparse
import csv
import json
import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from eth_mugs_dataset import ETHMugsDataset
from utils import compute_iou, save_predictions


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_name, base_channels, dropout=0.2):
    if model_name == "deep":
        from unet import UNet
        return UNet(in_channels=3, n_classes=1, base_channels=base_channels, dropout=dropout)
    if model_name == "simplistic":
        from unet_simplistic import UNet as SimpleUNet
        # Note: bilinear=True is broken upstream (mismatched channels in Up).
        # Use ConvTranspose2d path instead — matches the default in unet_simplistic.py.
        return SimpleUNet(n_channels=3, n_classes=1, bilinear=False)
    raise ValueError(f"Unknown model: {model_name}")


class SoftDiceLoss(nn.Module):
    """1 - dice_coef on the foreground class. Operates on logits (applies sigmoid internally)."""

    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        # Flatten over batch + spatial dims separately so dice is per-batch-aggregated.
        probs = probs.view(probs.size(0), -1)
        target = target.view(target.size(0), -1)
        intersection = (probs * target).sum(dim=1)
        denom = probs.sum(dim=1) + target.sum(dim=1)
        dice = (2 * intersection + self.eps) / (denom + self.eps)
        return 1.0 - dice.mean()


class SoftTverskyLoss(nn.Module):
    """1 - Tversky on the foreground class. Generalises Dice with separate
    weights for FP (alpha) and FN (beta).

      tversky = TP / (TP + alpha*FP + beta*FN)

    alpha=beta=0.5 reproduces Dice. Setting beta > alpha penalises false
    negatives more — useful when the model under-predicts (e.g. our val
    error analysis showed predictions ~3-5% smaller than ground truth).
    """

    def __init__(self, alpha=0.3, beta=0.7, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        probs = probs.view(probs.size(0), -1)
        target = target.view(target.size(0), -1)
        tp = (probs * target).sum(dim=1)
        fp = (probs * (1 - target)).sum(dim=1)
        fn = ((1 - probs) * target).sum(dim=1)
        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return 1.0 - tversky.mean()


def split_train_val(data_root, val_frac, seed):
    rgb_dir = os.path.join(data_root, "rgb")
    all_ids = sorted(f.replace("_rgb.jpg", "") for f in os.listdir(rgb_dir) if f.endswith("_rgb.jpg"))
    rng = random.Random(seed)
    ids_shuffled = list(all_ids)
    rng.shuffle(ids_shuffled)
    n_val = max(1, int(round(len(ids_shuffled) * val_frac)))
    val_ids = sorted(ids_shuffled[:n_val])
    train_ids = sorted(ids_shuffled[n_val:])
    return train_ids, val_ids


def k_fold_split(data_root, k_folds, fold, seed):
    """Deterministic K-fold split: each image is in exactly one fold's val.

    Shuffle (seed) once, then slice the shuffled list into K contiguous buckets;
    bucket ``fold`` is val, the rest is train. Use the same seed across folds so
    they stay disjoint.
    """
    if not (0 <= fold < k_folds):
        raise ValueError(f"fold must be in [0, {k_folds}); got {fold}")
    rgb_dir = os.path.join(data_root, "rgb")
    all_ids = sorted(f.replace("_rgb.jpg", "") for f in os.listdir(rgb_dir) if f.endswith("_rgb.jpg"))
    rng = random.Random(seed)
    ids_shuffled = list(all_ids)
    rng.shuffle(ids_shuffled)
    n = len(ids_shuffled)
    fold_size = n // k_folds
    val_start = fold * fold_size
    val_end = val_start + fold_size if fold < k_folds - 1 else n
    val_ids = sorted(ids_shuffled[val_start:val_end])
    train_ids = sorted(ids_shuffled[:val_start] + ids_shuffled[val_end:])
    return train_ids, val_ids


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    factor = getattr(loader.dataset, "upscale_factor", 1.0)
    ious = []
    for image, gt_mask in loader:
        image = image.to(device)
        gt_mask = gt_mask.to(device)
        logits = model(image)
        probs = torch.sigmoid(logits)
        pred = (probs > 0.5).float()

        # Crop both to the unpadded region at the current scale before scoring.
        pred = ETHMugsDataset.crop_to_native(pred, factor=factor)
        gt_mask = ETHMugsDataset.crop_to_native(gt_mask, factor=factor)

        # compute_iou expects int numpy arrays.
        for b in range(pred.size(0)):
            p = pred[b, 0].cpu().numpy().astype(int)
            g = gt_mask[b, 0].cpu().numpy().astype(int)
            ious.append(float(compute_iou(p, g)))
    return float(np.mean(ious)) if ious else 0.0


@torch.no_grad()
def run_inference(model, loader, device, tta=True):
    """Run TTA (horizontal flip) inference. Returns image_ids + per-image uint8 0/1 masks
    at the native (252, 378) resolution regardless of training upscale."""
    from eth_mugs_dataset import NATIVE_H, NATIVE_W
    model.eval()
    factor = getattr(loader.dataset, "upscale_factor", 1.0)
    image_ids = []
    pred_masks = []
    for image, image_id in loader:
        image = image.to(device)
        probs = torch.sigmoid(model(image))
        if tta:
            flipped = torch.flip(image, dims=[-1])
            probs_flipped = torch.sigmoid(model(flipped))
            probs_flipped = torch.flip(probs_flipped, dims=[-1])
            probs = 0.5 * (probs + probs_flipped)
        # Crop to unpadded scaled region, then resize back to (252, 378) so the
        # submission RLE is at the native resolution Kaggle expects.
        probs = ETHMugsDataset.crop_to_native(probs, factor=factor)
        if factor != 1.0:
            probs = torch.nn.functional.interpolate(
                probs, size=(NATIVE_H, NATIVE_W), mode="bilinear", align_corners=False
            )
        pred = (probs > 0.5).float()

        for b in range(pred.size(0)):
            mask = pred[b, 0].cpu().numpy().astype(np.uint8)
            pred_masks.append(mask)
            image_ids.append(image_id[b])
    return image_ids, pred_masks


def train(args):
    set_seed(args.seed)
    device = pick_device()

    train_data_root = os.path.join(args.data_root, "train_data")
    test_data_root = os.path.join(args.data_root, "test_data")

    run_name = args.run_name or f"{args.model}_c{args.base_channels}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = os.path.join(args.ckpt_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    print(f"[INFO] Run name: {run_name}")
    print(f"[INFO] Run dir:  {run_dir}")
    print(f"[INFO] Device:   {device}")

    # Train/val split (deterministic given --seed). K-fold mode uses the same
    # shuffle seed across folds so the K val sets are disjoint and cover all data.
    if args.k_folds is not None and args.fold is not None:
        train_ids, val_ids = k_fold_split(train_data_root, args.k_folds, args.fold, args.seed)
        split_meta = {"k_folds": args.k_folds, "fold": args.fold, "seed": args.seed,
                      "train_ids": train_ids, "val_ids": val_ids}
        print(f"[INFO] K-fold split: fold {args.fold}/{args.k_folds}")
    else:
        train_ids, val_ids = split_train_val(train_data_root, args.val_frac, args.seed)
        split_meta = {"train_ids": train_ids, "val_ids": val_ids, "seed": args.seed}
    with open(os.path.join(run_dir, "split.json"), "w") as f:
        json.dump(split_meta, f, indent=2)
    print(f"[INFO] Train images: {len(train_ids)}  |  Val images: {len(val_ids)}")

    train_set = ETHMugsDataset(train_data_root, mode="train", augment=True,
                               ids=train_ids, aug_strength=args.aug_strength,
                               cutmix_p=args.cutmix_p,
                               upscale_factor=args.upscale_factor)
    val_set = ETHMugsDataset(train_data_root, mode="val", augment=False, ids=val_ids,
                             upscale_factor=args.upscale_factor)
    test_set = ETHMugsDataset(test_data_root, mode="test",
                              upscale_factor=args.upscale_factor)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)

    model = build_model(args.model, args.base_channels, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model: {args.model}  |  base_channels={args.base_channels}  |  "
          f"dropout={args.dropout}  |  params={n_params:,}")

    bce = nn.BCEWithLogitsLoss()
    if args.use_tversky:
        dice = SoftTverskyLoss(alpha=args.tversky_alpha, beta=args.tversky_beta)
        print(f"[INFO] Region loss: Tversky(alpha={args.tversky_alpha}, beta={args.tversky_beta})")
    else:
        dice = SoftDiceLoss()
        print("[INFO] Region loss: Dice")
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    # SWA: track an averaged copy of the model from epoch ``swa_start_epoch`` onward.
    # The averaged weights typically generalise better than the final regular weights.
    swa_model = None
    swa_start_epoch = None
    if args.swa:
        swa_model = torch.optim.swa_utils.AveragedModel(model)
        swa_start_epoch = max(1, int(round(args.epochs * args.swa_start_frac)))
        print(f"[INFO] SWA enabled: start at epoch {swa_start_epoch} (= {args.swa_start_frac:.0%} of {args.epochs})")

    # Checkpoint / log paths
    log_path = os.path.join(run_dir, "log.csv")
    best_ckpt = os.path.join(run_dir, "best.pth")
    last_ckpt = os.path.join(run_dir, "last_epoch.pth")
    swa_ckpt = os.path.join(run_dir, "swa.pth")

    # Resume support: if --resume and existing log/ckpt present, load weights
    start_epoch = 1
    best_val_iou = -1.0
    if getattr(args, "resume", False) and os.path.exists(log_path):
        try:
            with open(log_path, "r", newline="") as f:
                rows = list(csv.reader(f))
            if len(rows) > 1:
                last_row = rows[-1]
                try:
                    last_epoch = int(last_row[0])
                    start_epoch = last_epoch + 1
                except Exception:
                    start_epoch = 1

                # compute best val IoU from existing log (column index 3)
                vals = []
                for r in rows[1:]:
                    try:
                        vals.append(float(r[3]))
                    except Exception:
                        pass
                if vals:
                    best_val_iou = max(vals)
        except Exception as e:
            print(f"[WARN] Failed to read existing log.csv for resume: {e}")

        if os.path.exists(last_ckpt):
            try:
                model.load_state_dict(torch.load(last_ckpt, map_location=device))
                print(f"[INFO] Resumed model weights from {last_ckpt} (starting epoch {start_epoch})")
            except Exception as e:
                print(f"[WARN] Failed to load last checkpoint: {e}")

        # open log for appending
        if not os.path.exists(log_path):
            with open(log_path, "w", newline="") as f:
                csv.writer(f).writerow(["epoch", "train_loss", "train_iou", "val_iou", "lr"])
    else:
        # fresh run: write header
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_iou", "val_iou", "lr"])

    # Create scheduler with correct last_epoch so lr resumes correctly.
    # For a fresh run (start_epoch=1) PyTorch requires last_epoch=-1; when resuming we
    # also have to seed initial_lr on each param group so the scheduler can recompute.
    if args.scheduler == "cosine":
        if start_epoch > 1:
            for pg in optimizer.param_groups:
                pg.setdefault("initial_lr", pg["lr"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, last_epoch=start_epoch - 1)
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = None

    print("[INFO] Starting training...")
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_iou = 0.0
        n_batches = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for image, gt_mask in pbar:
            image = image.to(device)
            gt_mask = gt_mask.to(device)

            optimizer.zero_grad()
            logits = model(image)
            loss = bce(logits, gt_mask) + args.dice_weight * dice(logits, gt_mask)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                pred = (torch.sigmoid(logits) > 0.5).int()
                p_native = ETHMugsDataset.crop_to_native(pred, factor=args.upscale_factor)
                g_native = ETHMugsDataset.crop_to_native(gt_mask.int(), factor=args.upscale_factor)
                # batch-level IoU (numpy, per sample averaged)
                batch_iou = 0.0
                for b in range(p_native.size(0)):
                    batch_iou += float(compute_iou(p_native[b, 0].cpu().numpy(),
                                                   g_native[b, 0].cpu().numpy()))
                batch_iou /= p_native.size(0)
            running_loss += float(loss.item())
            running_iou += batch_iou
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", iou=f"{batch_iou:.3f}")

        if scheduler is not None:
            scheduler.step()
        if swa_model is not None and epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
        train_loss = running_loss / max(1, n_batches)
        train_iou = running_iou / max(1, n_batches)
        val_iou = validate(model, val_loader, device)
        cur_lr = optimizer.param_groups[0]["lr"]

        print(f"[epoch {epoch:3d}] train_loss={train_loss:.4f}  train_iou={train_iou:.4f}  "
              f"val_iou={val_iou:.4f}  lr={cur_lr:.2e}")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.6f}", f"{train_iou:.6f}",
                                    f"{val_iou:.6f}", f"{cur_lr:.6e}"])

        torch.save(model.state_dict(), last_ckpt)
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), best_ckpt)
            print(f"[INFO]  ↳ new best val IoU = {best_val_iou:.4f}, saved to {best_ckpt}")

    print(f"[INFO] Training finished. Best val IoU = {best_val_iou:.4f}")

    # Finalise SWA model (if used): re-estimate BN running stats on the train set,
    # save the averaged weights, and prefer it for the test-set submission since
    # SWA almost always beats the best regular checkpoint on val.
    swa_val_iou = None
    inference_ckpt = best_ckpt
    if swa_model is not None:
        print("[INFO] Updating BN statistics for SWA model...")
        torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
        swa_val_iou = validate(swa_model, val_loader, device)
        # Save the underlying module's state_dict so it loads via build_model() like
        # any regular checkpoint — no AveragedModel wrapper needed downstream.
        torch.save(swa_model.module.state_dict(), swa_ckpt)
        print(f"[INFO] SWA val IoU = {swa_val_iou:.4f}  (best regular = {best_val_iou:.4f})  | saved {swa_ckpt}")
        if swa_val_iou >= best_val_iou:
            print("[INFO] SWA wins — using SWA weights for test-set submission.")
            inference_ckpt = swa_ckpt
        else:
            print("[INFO] Regular best wins — using best.pth for submission.")

    print(f"[INFO] Loading {inference_ckpt} and running TTA inference on test set...")
    model.load_state_dict(torch.load(inference_ckpt, map_location=device))
    image_ids, pred_masks = run_inference(model, test_loader, device, tta=True)

    submission_path = os.path.join(run_dir, "submission.csv")
    save_predictions(image_ids=image_ids, pred_masks=pred_masks, save_path=submission_path)
    print(f"[INFO] Submission written to {submission_path} ({len(image_ids)} predictions).")

    # Also write a tiny summary
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump({
            "run_name": run_name,
            "model": args.model,
            "base_channels": args.base_channels,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "optimizer": args.optimizer,
            "dice_weight": args.dice_weight,
            "scheduler": args.scheduler,
            "seed": args.seed,
            "val_frac": args.val_frac,
            "n_train": len(train_ids),
            "n_val": len(val_ids),
            "n_params": n_params,
            "best_val_iou": best_val_iou,
            "swa": args.swa,
            "swa_start_frac": args.swa_start_frac if args.swa else None,
            "swa_val_iou": swa_val_iou,
            "aug_strength": args.aug_strength,
            "cutmix_p": train_set.aug["cutmix_p"],
            "upscale_factor": args.upscale_factor,
            "use_tversky": args.use_tversky,
            "tversky_alpha": args.tversky_alpha if args.use_tversky else None,
            "tversky_beta": args.tversky_beta if args.use_tversky else None,
        }, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SML Project 2 - ETH mugs segmentation")
    parser.add_argument("-d", "--data_root", default="./datasets",
                        help="Path to the datasets folder (containing train_data/ and test_data/).")
    parser.add_argument("--ckpt_dir", default="./checkpoints",
                        help="Path to save the model checkpoints to.")
    parser.add_argument("--model", choices=["deep", "simplistic"], default="deep",
                        help="Which architecture to train.")
    parser.add_argument("--base_channels", type=int, default=64,
                        help="Base channel count C for the deep U-Net.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="Dropout rate for the deep U-Net (ignored by simplistic).")
    parser.add_argument("--dice_weight", type=float, default=0.5,
                        help="Loss = BCE + dice_weight * SoftDice.")
    parser.add_argument("--scheduler", choices=["cosine", "none"], default="cosine")
    parser.add_argument("--swa", action="store_true",
                        help="Track Stochastic Weight Averaging from --swa_start_frac onwards.")
    parser.add_argument("--swa_start_frac", type=float, default=0.75,
                        help="Fraction of total epochs at which to begin SWA collection.")
    parser.add_argument("--aug_strength", choices=["default", "strong"], default="default",
                        help="Augmentation preset (see eth_mugs_dataset.AUG_PRESETS).")
    parser.add_argument("--cutmix_p", type=float, default=None,
                        help="Probability of applying CutMix per sample. Overrides preset (default 0.0).")
    parser.add_argument("--upscale_factor", type=float, default=1.0,
                        help="Upscale image+mask by this factor before padding/training. "
                             "Default 1.0 = native (252, 378). Try 2.0 for high-resolution training.")
    parser.add_argument("--use_tversky", action="store_true",
                        help="Use Tversky loss instead of Dice for the region term.")
    parser.add_argument("--tversky_alpha", type=float, default=0.3,
                        help="Tversky FP weight. Lower = more tolerant of false positives.")
    parser.add_argument("--tversky_beta", type=float, default=0.7,
                        help="Tversky FN weight. Higher = penalises missed pixels more (recall bias).")
    parser.add_argument("--k_folds", type=int, default=None,
                        help="If set together with --fold, use K-fold split instead of --val_frac.")
    parser.add_argument("--fold", type=int, default=None,
                        help="Which fold to use as val (0-indexed). Requires --k_folds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_frac", type=float, default=0.2)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from an existing run directory (loads last_epoch.pth and appends to log).")
    args = parser.parse_args()

    train(args)
