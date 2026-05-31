"""Optuna hyperparameter search for the ETH-mugs deep U-Net.

Searches over architecture (base_channels, dropout), optimizer / schedule
(lr, weight_decay, optimizer, batch_size, scheduler), and the loss mix
weight (dice_weight). Uses TPE sampling with median pruning so weak trials
are killed early. The study is persisted to SQLite so it can be paused and
resumed across sessions — re-run the same command to continue.

Pipeline optimisations vs a plain training loop: persistent dataloader
workers, prefetching, AMP (autocast + GradScaler), and a fully on-GPU
batched validation IoU. Per-epoch ``train/val/total`` seconds are printed
so the speedup is visible.

Example
-------
    python tune.py --n_trials 50 --epochs_per_trial 20

When the search finishes, the best config is printed and written to
``tune_results/best.json`` together with a ready-to-run train.py command.
"""

import argparse
import json
import os
import time
from pathlib import Path

import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from eth_mugs_dataset import ETHMugsDataset
from train import SoftDiceLoss, pick_device, set_seed, split_train_val


def build_model(base_channels, dropout):
    from unet import UNet
    return UNet(in_channels=3, n_classes=1, base_channels=base_channels, dropout=dropout)


def build_optimizer(name, params, lr, weight_decay):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")


@torch.no_grad()
def validate_fast(model, loader, device):
    """Per-sample IoU on the unpadded crop, fully batched on GPU.

    A single CPU sync at the end (vs one per sample in the original
    ``train.validate``) — the bs=1 val loop was a major bottleneck.
    """
    model.eval()
    factor = getattr(loader.dataset, "upscale_factor", 1.0)
    inters, unions = [], []
    for image, gt_mask in loader:
        image = image.to(device, non_blocking=True)
        gt_mask = gt_mask.to(device, non_blocking=True)
        logits = model(image)
        pred = (torch.sigmoid(logits) > 0.5)
        pred = ETHMugsDataset.crop_to_native(pred, factor=factor)
        gt = ETHMugsDataset.crop_to_native(gt_mask, factor=factor).bool()
        flat_pred = pred.flatten(1)
        flat_gt = gt.flatten(1)
        inters.append((flat_pred & flat_gt).sum(dim=1).float())
        unions.append((flat_pred | flat_gt).sum(dim=1).float())
    if not inters:
        return 0.0
    inter = torch.cat(inters)
    union = torch.cat(unions)
    eps = 1e-6
    ious = (inter + eps) / (union + eps)
    return float(ious.mean().item())


def make_objective(args):
    train_data_root = os.path.join(args.data_root, "train_data")
    train_ids, val_ids = split_train_val(train_data_root, args.val_frac, args.seed)
    print(f"[INFO] Fixed split: {len(train_ids)} train / {len(val_ids)} val")

    def objective(trial: optuna.Trial) -> float:
        base_channels = trial.suggest_categorical("base_channels", [16, 32, 48, 64])
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        lr = trial.suggest_float("lr", 1e-5, 5e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True)
        optimizer_name = trial.suggest_categorical("optimizer", ["adam", "adamw"])
        batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
        dice_weight = trial.suggest_float("dice_weight", 0.1, 2.0)
        scheduler_name = trial.suggest_categorical("scheduler", ["cosine", "none"])

        # Same seed every trial: removes data-order noise so trial-to-trial
        # differences reflect hyperparameter changes, not RNG drift.
        set_seed(args.seed)
        device = pick_device()
        use_amp = args.amp and device.type == "cuda"

        train_set = ETHMugsDataset(train_data_root, mode="train", augment=True, ids=train_ids)
        val_set = ETHMugsDataset(train_data_root, mode="val", augment=False, ids=val_ids)
        loader_kwargs = dict(
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0 and args.persistent_workers),
            prefetch_factor=(args.prefetch_factor if args.num_workers > 0 else None),
        )
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_set, batch_size=args.val_batch_size, shuffle=False, **loader_kwargs)

        model = build_model(base_channels, dropout).to(device)
        optimizer = build_optimizer(optimizer_name, model.parameters(), lr, weight_decay)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_per_trial)
                     if scheduler_name == "cosine" else None)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        bce = nn.BCEWithLogitsLoss()
        dice = SoftDiceLoss()

        best_val = -1.0
        try:
            for epoch in range(1, args.epochs_per_trial + 1):
                t_epoch = time.time()
                model.train()
                t_train = time.time()
                for image, gt_mask in train_loader:
                    image = image.to(device, non_blocking=True)
                    gt_mask = gt_mask.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        logits = model(image)
                        loss = bce(logits, gt_mask) + dice_weight * dice(logits, gt_mask)
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                train_time = time.time() - t_train

                t_val = time.time()
                val_iou = validate_fast(model, val_loader, device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                val_time = time.time() - t_val
                epoch_time = time.time() - t_epoch
                best_val = max(best_val, val_iou)
                print(f"  trial {trial.number:3d} epoch {epoch:2d}/{args.epochs_per_trial}  "
                      f"val_iou={val_iou:.4f}  best={best_val:.4f}  "
                      f"train={train_time:5.1f}s val={val_time:4.1f}s total={epoch_time:5.1f}s")

                trial.report(val_iou, step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise optuna.TrialPruned()

        return best_val

    return objective


def main():
    parser = argparse.ArgumentParser(description="Optuna HPO for ETH-mugs deep U-Net")
    parser.add_argument("--n_trials", type=int, default=50,
                        help="Total target trials. Existing trials in the resumed study count toward this.")
    parser.add_argument("--timeout", type=int, default=None, help="Wall-clock timeout (seconds).")
    parser.add_argument("--epochs_per_trial", type=int, default=20)
    parser.add_argument("--data_root", default="./datasets")
    parser.add_argument("--out_dir", default="./tune_results")
    parser.add_argument("--study_name", default="eth_mugs",
                        help="Optuna study name. Re-run with the same name to resume.")
    parser.add_argument("--storage", default=None,
                        help="Optuna storage URL. Defaults to sqlite:///<out_dir>/<study_name>.db.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_frac", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--val_batch_size", type=int, default=8,
                        help="Validation batch size. Larger = fewer CPU syncs.")
    parser.add_argument("--persistent_workers", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep dataloader workers alive across epochs (big win on Windows).")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="Use mixed precision (autocast + GradScaler) on CUDA.")
    parser.add_argument("--prune_warmup", type=int, default=5,
                        help="Epochs before MedianPruner can kill a trial.")
    parser.add_argument("--n_startup_trials", type=int, default=5,
                        help="Trials run to completion before pruning kicks in.")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.storage is None:
        args.storage = f"sqlite:///{os.path.join(args.out_dir, args.study_name)}.db"

    sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True)
    pruner = optuna.pruners.MedianPruner(
        n_warmup_steps=args.prune_warmup,
        n_startup_trials=args.n_startup_trials,
    )
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        sampler=sampler,
        pruner=pruner,
        direction="maximize",
        load_if_exists=True,
    )

    n_existing = len(study.trials)
    n_existing_complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if n_existing > 0:
        print(f"[INFO] Resuming study '{args.study_name}' from {args.storage}")
        print(f"[INFO] Prior trials: {n_existing} ({n_existing_complete} complete)")
        if n_existing_complete > 0:
            print(f"[INFO] Best so far: {study.best_value:.4f} at trial {study.best_trial.number}")
    else:
        print(f"[INFO] New study '{args.study_name}' at {args.storage}")

    remaining = max(0, args.n_trials - n_existing)
    device = pick_device()
    use_amp = args.amp and device.type == "cuda"
    print(f"[INFO] Running up to {remaining} more trials | epochs/trial={args.epochs_per_trial}")
    print(f"[DEBUG] device={device.type} amp={use_amp} workers={args.num_workers} "
          f"persistent_workers={args.num_workers > 0 and args.persistent_workers} "
          f"prefetch_factor={args.prefetch_factor if args.num_workers > 0 else 'n/a'} "
          f"val_bs={args.val_batch_size}")
    if remaining == 0:
        print("[INFO] Target already met — nothing to do. Increase --n_trials to keep searching.")
        return

    t0 = time.time()
    study.optimize(make_objective(args), n_trials=remaining, timeout=args.timeout,
                   gc_after_trial=True, show_progress_bar=False)
    elapsed = (time.time() - t0) / 60.0

    states = [t.state for t in study.trials]
    n_done = sum(s == optuna.trial.TrialState.COMPLETE for s in states)
    n_pruned = sum(s == optuna.trial.TrialState.PRUNED for s in states)
    n_failed = sum(s == optuna.trial.TrialState.FAIL for s in states)

    print(f"\n[INFO] Done in {elapsed:.1f} min  |  complete={n_done}  pruned={n_pruned}  failed={n_failed}")
    print(f"[INFO] Best val_iou: {study.best_value:.4f}")
    print(f"[INFO] Best params:")
    for k, v in study.best_params.items():
        print(f"        {k}: {v}")

    bp = study.best_params
    cmd = (
        f"python train.py --model deep "
        f"--base_channels {bp['base_channels']} "
        f"--dropout {bp['dropout']:.3f} "
        f"--optimizer {bp['optimizer']} "
        f"--lr {bp['lr']:.3e} "
        f"--weight_decay {bp['weight_decay']:.3e} "
        f"--dice_weight {bp['dice_weight']:.3f} "
        f"--scheduler {bp['scheduler']} "
        f"--batch_size {bp['batch_size']} "
        f"--epochs 60 --seed {args.seed} "
        f"--run_name tuned_c{bp['base_channels']}"
    )
    print("\n[INFO] Suggested final-training command:")
    print(f"        {cmd}")

    out = {
        "best_value": float(study.best_value),
        "best_params": bp,
        "n_trials": len(study.trials),
        "n_complete": n_done,
        "n_pruned": n_pruned,
        "n_failed": n_failed,
        "epochs_per_trial": args.epochs_per_trial,
        "elapsed_minutes": elapsed,
        "study_name": args.study_name,
        "storage": args.storage,
        "all_trials": [
            {
                "number": t.number,
                "state": t.state.name,
                "value": float(t.value) if t.value is not None else None,
                "params": t.params,
            }
            for t in study.trials
        ],
    }
    out_path = os.path.join(args.out_dir, "best.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[INFO] Wrote {out_path}")


if __name__ == "__main__":
    main()
