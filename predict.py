"""Standalone TTA inference script for the ETH-mugs project.

Loads a trained checkpoint and writes a Kaggle submission CSV. Useful when you
want to regenerate a submission without retraining.

Usage:
    python predict.py --ckpt checkpoints/<run>/best.pth --model deep --base_channels 64
"""

import argparse
import os

import torch
from torch.utils.data import DataLoader

from eth_mugs_dataset import ETHMugsDataset
from train import build_model, pick_device, run_inference
from utils import save_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to the .pth checkpoint to load.")
    parser.add_argument("-d", "--data_root", default="./datasets")
    parser.add_argument("--model", choices=["deep", "simplistic"], default="deep")
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--out", default="submission.csv")
    parser.add_argument("--no_tta", action="store_true",
                        help="Disable horizontal-flip test-time augmentation.")
    args = parser.parse_args()

    device = pick_device()
    print(f"[INFO] Device: {device}")

    test_set = ETHMugsDataset(os.path.join(args.data_root, "test_data"), mode="test")
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)

    model = build_model(args.model, args.base_channels).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"[INFO] Loaded {args.ckpt} into {args.model} (base_channels={args.base_channels}).")

    image_ids, pred_masks = run_inference(model, test_loader, device, tta=not args.no_tta)
    save_predictions(image_ids=image_ids, pred_masks=pred_masks, save_path=args.out)
    print(f"[INFO] Wrote {args.out} ({len(image_ids)} predictions).")


if __name__ == "__main__":
    main()
