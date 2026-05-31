"""Ensemble + multi-scale TTA inference for the ETH-mugs project.

Loads multiple checkpoints (typically the K outputs of kfold.py), and for
each test image averages sigmoid probabilities across:
  - all checkpoints
  - all requested scales (model is run at scale s, output is interpolated
    back to the padded 256x384 grid)
  - horizontal flip (always on)

Threshold is applied after averaging, then the mask is cropped back to
native (252, 378) and written to a Kaggle submission CSV.

Example
-------
    python predict_ensemble.py \\
        --ckpts checkpoints/ensemble/fold_0/swa.pth checkpoints/ensemble/fold_1/swa.pth \\
                checkpoints/ensemble/fold_2/swa.pth checkpoints/ensemble/fold_3/swa.pth \\
                checkpoints/ensemble/fold_4/swa.pth \\
        --base_channels 64 --scales 1.0 1.25 0.875 \\
        --out submission_ensemble.csv

Or, equivalently, glob the fold directory:
    python predict_ensemble.py --ckpts checkpoints/ensemble/fold_*/swa.pth ...
"""

import argparse
import glob
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from eth_mugs_dataset import ETHMugsDataset, NATIVE_H, NATIVE_W, PADDED_H, PADDED_W
from train import build_model, pick_device
from utils import save_predictions


@torch.no_grad()
def predict_ensemble(models, loader, device, scales, threshold=0.5):
    """For each test image, average sigmoid probs over (models x scales x flips).

    Output masks are always at native (252, 378) resolution. If the dataset was
    constructed with upscale_factor > 1, predictions are downsampled back to
    native before thresholding so the submission RLE stays compatible.
    """
    image_ids_out = []
    pred_masks_out = []
    factor = getattr(loader.dataset, "upscale_factor", 1.0)

    for image, image_id in loader:
        image = image.to(device, non_blocking=True)
        b, c, h, w = image.shape
        prob_sum = torch.zeros(b, 1, h, w, device=device)
        n_views = 0

        for scale in scales:
            if scale == 1.0:
                img_s = image
            else:
                new_h = int(round(h * scale / 16) * 16)  # keep divisible by 16
                new_w = int(round(w * scale / 16) * 16)
                img_s = F.interpolate(image, size=(new_h, new_w), mode="bilinear", align_corners=False)

            for flip in (False, True):
                view = torch.flip(img_s, dims=[-1]) if flip else img_s
                for model in models:
                    logits = model(view)
                    probs = torch.sigmoid(logits)
                    if flip:
                        probs = torch.flip(probs, dims=[-1])
                    if scale != 1.0:
                        probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
                    prob_sum = prob_sum + probs
                    n_views += 1

        avg = prob_sum / n_views
        # Crop padding off, then downsample back to native (252, 378).
        avg = ETHMugsDataset.crop_to_native(avg, factor=factor)
        if factor != 1.0:
            avg = F.interpolate(avg, size=(NATIVE_H, NATIVE_W),
                                mode="bilinear", align_corners=False)
        pred = (avg > threshold).float()

        for bi in range(pred.size(0)):
            mask = pred[bi, 0].cpu().numpy().astype("uint8")
            pred_masks_out.append(mask)
            image_ids_out.append(image_id[bi])

    return image_ids_out, pred_masks_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", required=True,
                        help="Checkpoint paths (or glob patterns). All must share the same architecture.")
    parser.add_argument("-d", "--data_root", default="./datasets")
    parser.add_argument("--model", choices=["deep", "simplistic"], default="deep")
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.128,
                        help="Should match the dropout used at training. Inference is in eval mode so this only affects shapes, not stochasticity.")
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.25, 0.875],
                        help="Multi-scale factors for TTA (1.0 = native).")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--upscale_factor", type=float, default=1.0,
                        help="Match the upscale_factor used at training. Default 1.0 = native.")
    parser.add_argument("--out", default="submission_ensemble.csv")
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    # Expand any glob patterns and de-dup while preserving order.
    expanded = []
    for p in args.ckpts:
        matches = sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p]
        if not matches:
            raise FileNotFoundError(f"No checkpoints matched pattern: {p}")
        expanded.extend(matches)
    expanded = list(dict.fromkeys(expanded))
    if not expanded:
        raise SystemExit("No checkpoints to ensemble.")

    device = pick_device()
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Ensembling {len(expanded)} checkpoint(s):")
    for p in expanded:
        print(f"        {p}")
    print(f"[INFO] Scales: {args.scales}  |  flips: hflip  |  threshold: {args.threshold}")
    print(f"[INFO] Total views per test image: {len(expanded) * len(args.scales) * 2}")

    test_set = ETHMugsDataset(os.path.join(args.data_root, "test_data"), mode="test",
                              upscale_factor=args.upscale_factor)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False,
                             num_workers=args.num_workers,
                             pin_memory=(device.type == "cuda"))

    models = []
    for ckpt in expanded:
        model = build_model(args.model, args.base_channels, dropout=args.dropout).to(device)
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state)
        model.eval()
        models.append(model)

    image_ids, pred_masks = predict_ensemble(
        models, test_loader, device, scales=args.scales, threshold=args.threshold
    )
    save_predictions(image_ids=image_ids, pred_masks=pred_masks, save_path=args.out)
    print(f"[INFO] Wrote {args.out} ({len(image_ids)} predictions).")


if __name__ == "__main__":
    main()
