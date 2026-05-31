"""Run train.py for each of K folds and gather their best.pth checkpoints.

Each fold is trained as a separate ``python train.py --k_folds K --fold k ...``
subprocess. Results land in ``checkpoints/<base_run_name>/fold_k/`` and the
mean cross-fold val IoU is printed at the end.

Example
-------
    python kfold.py --k_folds 5 --base_channels 64 --lr 1.7e-4 \\
        --weight_decay 6.65e-5 --dropout 0.128 --dice_weight 0.178 \\
        --batch_size 8 --epochs 60 --swa --aug_strength strong \\
        --base_run_name ensemble5

The trained checkpoints can then be combined with ``predict_ensemble.py``.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run K-fold training for the ETH-mugs U-Net.")
    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument("--base_run_name", default="ensemble",
                        help="Each fold will go to <ckpt_dir>/<base_run_name>/fold_k/")
    parser.add_argument("--ckpt_dir", default="./checkpoints")
    parser.add_argument("--data_root", default="./datasets")
    parser.add_argument("--seed", type=int, default=42,
                        help="Shared shuffle seed for the K-fold split (must match across folds).")
    parser.add_argument("--python", default=sys.executable,
                        help="Python interpreter to invoke train.py with (default: current).")
    # Forwarded model / training hyperparameters — defaults match Optuna trial 17.
    parser.add_argument("--model", default="deep")
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.128)
    parser.add_argument("--lr", type=float, default=1.7e-4)
    parser.add_argument("--weight_decay", type=float, default=6.65e-5)
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    parser.add_argument("--dice_weight", type=float, default=0.178)
    parser.add_argument("--scheduler", choices=["cosine", "none"], default="cosine")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--swa", action="store_true")
    parser.add_argument("--swa_start_frac", type=float, default=0.75)
    parser.add_argument("--aug_strength", choices=["default", "strong"], default="strong")
    parser.add_argument("--cutmix_p", type=float, default=None,
                        help="Probability of CutMix per sample. Forwarded to train.py.")
    parser.add_argument("--upscale_factor", type=float, default=1.0,
                        help="Upscale factor for training. Forwarded to train.py.")
    parser.add_argument("--use_tversky", action="store_true",
                        help="Use Tversky region loss. Forwarded to train.py.")
    parser.add_argument("--tversky_alpha", type=float, default=0.3)
    parser.add_argument("--tversky_beta", type=float, default=0.7)
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip folds whose summary.json already records best_val_iou. "
                             "Use to resume after a partial K-fold run.")
    args = parser.parse_args()

    out_root = os.path.join(args.ckpt_dir, args.base_run_name)
    Path(out_root).mkdir(parents=True, exist_ok=True)

    fold_results = []
    t_total = time.time()
    for fold in range(args.k_folds):
        run_name = f"{args.base_run_name}/fold_{fold}"
        summary_path = os.path.join(args.ckpt_dir, run_name, "summary.json")

        # Skip already-finished folds when --skip_existing is set. We treat the
        # presence of best_val_iou in summary.json as the definitive "this fold
        # finished training" marker, since train.py writes summary.json last.
        if args.skip_existing and os.path.exists(summary_path):
            try:
                with open(summary_path) as f:
                    existing = json.load(f)
                if existing.get("best_val_iou") is not None:
                    print(f"\n========== Fold {fold + 1}/{args.k_folds} (skipped — already complete) ==========")
                    print(f"        summary: {summary_path}")
                    fold_results.append({
                        "fold": fold,
                        "best_val_iou": existing.get("best_val_iou"),
                        "swa_val_iou": existing.get("swa_val_iou"),
                        "elapsed_minutes": 0.0,
                        "skipped": True,
                    })
                    best = existing.get("swa_val_iou") or existing.get("best_val_iou")
                    print(f"[INFO] Fold {fold} pre-existing  |  best val IoU = {best:.4f}")
                    continue
            except Exception as e:
                print(f"[WARN] Could not read existing {summary_path}: {e} — re-running fold {fold}")

        cmd = [
            args.python, "train.py",
            "--data_root", args.data_root,
            "--ckpt_dir", args.ckpt_dir,
            "--model", args.model,
            "--base_channels", str(args.base_channels),
            "--dropout", str(args.dropout),
            "--lr", str(args.lr),
            "--weight_decay", str(args.weight_decay),
            "--optimizer", args.optimizer,
            "--dice_weight", str(args.dice_weight),
            "--scheduler", args.scheduler,
            "--batch_size", str(args.batch_size),
            "--epochs", str(args.epochs),
            "--seed", str(args.seed),
            "--k_folds", str(args.k_folds),
            "--fold", str(fold),
            "--aug_strength", args.aug_strength,
            "--swa_start_frac", str(args.swa_start_frac),
            "--run_name", run_name,
        ]
        if args.swa:
            cmd.append("--swa")
        if args.cutmix_p is not None:
            cmd.extend(["--cutmix_p", str(args.cutmix_p)])
        if args.upscale_factor != 1.0:
            cmd.extend(["--upscale_factor", str(args.upscale_factor)])
        if args.use_tversky:
            cmd.extend(["--use_tversky",
                        "--tversky_alpha", str(args.tversky_alpha),
                        "--tversky_beta", str(args.tversky_beta)])

        print(f"\n========== Fold {fold + 1}/{args.k_folds} ==========")
        print(" ".join(cmd))
        t0 = time.time()
        proc = subprocess.run(cmd)
        elapsed = (time.time() - t0) / 60.0
        if proc.returncode != 0:
            print(f"[ERROR] Fold {fold} failed with return code {proc.returncode}. Aborting.")
            sys.exit(proc.returncode)

        # Read the per-fold summary so we can report the cross-fold mean IoU.
        summary_path = os.path.join(args.ckpt_dir, run_name, "summary.json")
        try:
            with open(summary_path) as f:
                summary = json.load(f)
            fold_results.append({
                "fold": fold,
                "best_val_iou": summary.get("best_val_iou"),
                "swa_val_iou": summary.get("swa_val_iou"),
                "elapsed_minutes": elapsed,
            })
            best = summary.get("swa_val_iou") or summary.get("best_val_iou")
            print(f"[INFO] Fold {fold} done in {elapsed:.1f} min  |  best val IoU = {best:.4f}")
        except Exception as e:
            print(f"[WARN] Could not read {summary_path}: {e}")

    total_min = (time.time() - t_total) / 60.0
    print(f"\n========== K-fold finished in {total_min:.1f} min ==========")
    if fold_results:
        regular = [r["best_val_iou"] for r in fold_results if r["best_val_iou"] is not None]
        swa = [r["swa_val_iou"] for r in fold_results if r["swa_val_iou"] is not None]
        if regular:
            print(f"[INFO] Mean best (regular) val IoU across folds: {sum(regular)/len(regular):.4f}")
        if swa:
            print(f"[INFO] Mean SWA val IoU across folds:             {sum(swa)/len(swa):.4f}")

    out_summary = os.path.join(out_root, "kfold_summary.json")
    with open(out_summary, "w") as f:
        json.dump({"args": vars(args), "fold_results": fold_results}, f, indent=2)
    print(f"[INFO] Wrote {out_summary}")
    print(f"[INFO] Run predict_ensemble.py with --ckpts {out_root}/fold_*/best.pth (or swa.pth) to combine.")


if __name__ == "__main__":
    main()
