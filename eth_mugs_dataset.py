"""ETH Mugs Dataset.

Dataset class for the ETH-mugs binary segmentation task. Loads RGB images and
their binarized GT masks, pads them from the native (252, 378) up to (256, 384)
so that they are divisible by 16 (required by a 4-level U-Net), normalizes the
image, and applies paired geometric augmentations on the train split.
"""

import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from utils import IMAGE_SIZE, load_mask


# Native image size is (H=252, W=378). Pad to (256, 384) — divisible by 16.
NATIVE_H, NATIVE_W = IMAGE_SIZE  # (252, 378)
PADDED_H, PADDED_W = 256, 384
PAD_BOTTOM = PADDED_H - NATIVE_H  # 4
PAD_RIGHT = PADDED_W - NATIVE_W   # 6
PAD_MULTIPLE = 16  # 4-level U-Net contract


def _round_up(n, m):
    return ((n + m - 1) // m) * m


# Augmentation presets. Pick one with ``aug_strength`` in the dataset
# constructor. ``default`` reproduces the pre-Optuna behaviour; ``strong``
# is the recipe recommended for late-stage IoU pushes on small datasets.
AUG_PRESETS = {
    "default": dict(
        rotate_deg=15.0,
        translate_frac=0.05,
        scale_range=(0.9, 1.1),
        brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05,
        gaussian_blur_p=0.0,
        gamma_p=0.0,
        cutmix_p=0.0,
    ),
    "strong": dict(
        rotate_deg=25.0,
        translate_frac=0.10,
        scale_range=(0.7, 1.3),
        brightness=0.4, contrast=0.4, saturation=0.4, hue=0.10,
        gaussian_blur_p=0.3,
        gamma_p=0.3,
        cutmix_p=0.0,
    ),
}


class ETHMugsDataset(Dataset):
    """Dataset for the ETH mugs binary segmentation task."""

    def __init__(self, root_dir, mode="train", augment=False, ids=None,
                 aug_strength="default", cutmix_p=None, upscale_factor=1.0):
        """
        Args:
            root_dir (str): path to a folder containing an ``rgb`` subfolder
                (and ``masks`` subfolder unless mode == "test").
            mode (str): "train", "val", or "test".
            augment (bool): if True (and mode != "test"), apply paired
                geometric augmentations and color jitter.
            ids (list[str] | None): if given, restrict to these 4-digit image
                IDs (used by ``train.py`` to enforce a fixed train/val split).
            aug_strength (str): one of ``AUG_PRESETS``. Controls augmentation
                aggressiveness when ``augment=True``.
            cutmix_p (float | None): if not None, override the preset's
                ``cutmix_p``. Probability of splicing in a random rectangle
                from a second train sample.
            upscale_factor (float): multiply the native (252, 378) resolution
                by this factor before padding. Augmentation runs at native
                resolution (cheap), upscaling happens once at the end.
                ``1.0`` reproduces the original behaviour exactly.
        """
        assert mode in ("train", "val", "test")
        if aug_strength not in AUG_PRESETS:
            raise ValueError(f"Unknown aug_strength={aug_strength!r}; choose from {list(AUG_PRESETS)}")
        if upscale_factor <= 0:
            raise ValueError(f"upscale_factor must be > 0; got {upscale_factor}")
        self.mode = mode
        self.augment = augment and mode == "train"
        self.root_dir = root_dir
        # Copy so per-instance overrides don't leak into the global preset dict.
        self.aug = dict(AUG_PRESETS[aug_strength])
        if cutmix_p is not None:
            self.aug["cutmix_p"] = float(cutmix_p)
        self.aug_strength = aug_strength

        # Effective output sizes after upscaling. Padding rounds up to a
        # multiple of PAD_MULTIPLE so the 4-level U-Net contract holds.
        self.upscale_factor = float(upscale_factor)
        self.unpadded_h = int(round(NATIVE_H * self.upscale_factor))
        self.unpadded_w = int(round(NATIVE_W * self.upscale_factor))
        self.padded_h = _round_up(self.unpadded_h, PAD_MULTIPLE)
        self.padded_w = _round_up(self.unpadded_w, PAD_MULTIPLE)

        self.rgb_dir = os.path.join(root_dir, "rgb")
        self.mask_dir = os.path.join(root_dir, "masks")

        all_files = sorted(f for f in os.listdir(self.rgb_dir) if f.endswith("_rgb.jpg"))
        if ids is not None:
            id_set = set(ids)
            all_files = [f for f in all_files if f.replace("_rgb.jpg", "") in id_set]

        self.image_paths = [os.path.join(self.rgb_dir, f) for f in all_files]
        self.image_ids = [f.replace("_rgb.jpg", "") for f in all_files]

        if mode != "test":
            self.mask_paths = [os.path.join(self.mask_dir, f"{i}_mask.png") for i in self.image_ids]
            for p in self.mask_paths:
                assert os.path.exists(p), f"Missing mask: {p}"

        self.normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

        scale_msg = f" upscale={self.upscale_factor}x -> {self.padded_h}x{self.padded_w}" if self.upscale_factor != 1 else ""
        print(f"[INFO] Dataset mode: {mode} (augment={self.augment}, aug_strength={aug_strength}{scale_msg})")
        print(f"[INFO] Number of images: {len(self.image_paths)}")

    def __len__(self):
        return len(self.image_paths)

    def _pad(self, t):
        # Pad the bottom and right with zeros up to (padded_h, padded_w).
        # TF.pad takes (left, top, right, bottom) for a PIL/tensor image.
        pad_right = self.padded_w - t.shape[-1]
        pad_bottom = self.padded_h - t.shape[-2]
        return TF.pad(t, [0, 0, pad_right, pad_bottom], fill=0)

    def _upscale_pair(self, image_t, mask_t=None):
        """Upscale (image, mask) to (unpadded_h, unpadded_w). No-op for factor=1."""
        if self.upscale_factor == 1:
            return image_t, mask_t
        image_t = F.interpolate(image_t.unsqueeze(0), size=(self.unpadded_h, self.unpadded_w),
                                mode="bilinear", align_corners=False)[0]
        if mask_t is not None:
            mask_t = F.interpolate(mask_t.unsqueeze(0), size=(self.unpadded_h, self.unpadded_w),
                                   mode="nearest")[0]
        return image_t, mask_t

    def _load_and_augment(self, idx):
        """Load image (+ mask) at native (252, 378) and apply per-sample augmentation.

        Returns (image_t, mask_t) for train/val, or (image_t, None) for test.
        Pad + normalize happen in ``__getitem__`` so CutMix can splice native-res
        tensors before the final pad/normalize step.
        """
        image = Image.open(self.image_paths[idx]).convert("RGB")
        image_t = TF.to_tensor(image)  # (3, 252, 378)

        if self.mode == "test":
            return image_t, None

        mask_np = load_mask(self.mask_paths[idx]).astype(np.float32)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0)  # (1, 252, 378)

        if self.augment:
            aug = self.aug
            # Paired horizontal flip
            if random.random() < 0.5:
                image_t = TF.hflip(image_t)
                mask_t = TF.hflip(mask_t)

            # Paired affine: rotation, translation, scale per preset.
            r = aug["rotate_deg"]
            tf = aug["translate_frac"]
            s_lo, s_hi = aug["scale_range"]
            angle = random.uniform(-r, r)
            tx = random.uniform(-tf, tf) * NATIVE_W
            ty = random.uniform(-tf, tf) * NATIVE_H
            scale = random.uniform(s_lo, s_hi)
            image_t = TF.affine(
                image_t, angle=angle, translate=[tx, ty], scale=scale, shear=[0.0, 0.0],
                interpolation=TF.InterpolationMode.BILINEAR, fill=0.0,
            )
            mask_t = TF.affine(
                mask_t, angle=angle, translate=[tx, ty], scale=scale, shear=[0.0, 0.0],
                interpolation=TF.InterpolationMode.NEAREST, fill=0.0,
            )

            # Color jitter (image only). ColorJitter expects a tensor in [0,1].
            jitter = transforms.ColorJitter(
                brightness=aug["brightness"], contrast=aug["contrast"],
                saturation=aug["saturation"], hue=aug["hue"],
            )
            image_t = jitter(image_t)

            # Optional photometric perturbations (image only).
            if aug["gamma_p"] > 0.0 and random.random() < aug["gamma_p"]:
                gamma = random.uniform(0.7, 1.4)
                image_t = TF.adjust_gamma(image_t, gamma)
            if aug["gaussian_blur_p"] > 0.0 and random.random() < aug["gaussian_blur_p"]:
                sigma = random.uniform(0.4, 1.5)
                image_t = TF.gaussian_blur(image_t, kernel_size=5, sigma=[sigma, sigma])

        return image_t, mask_t

    def __getitem__(self, idx):
        if self.mode == "test":
            image_t, _ = self._load_and_augment(idx)
            image_t, _ = self._upscale_pair(image_t)
            image_t = self._pad(image_t)
            image_t = self.normalize(image_t)
            return image_t, self.image_ids[idx]

        image_t, mask_t = self._load_and_augment(idx)

        # CutMix: with prob ``cutmix_p``, paste a random rectangle from another
        # sample (also fully augmented) into both image and mask. Splice at
        # native res so it composes cleanly before any upscaling.
        if self.augment and self.aug["cutmix_p"] > 0.0 and random.random() < self.aug["cutmix_p"]:
            n = len(self)
            idx2 = random.randrange(n)
            while idx2 == idx and n > 1:
                idx2 = random.randrange(n)
            image_t2, mask_t2 = self._load_and_augment(idx2)
            image_t, mask_t = self._cutmix(image_t, mask_t, image_t2, mask_t2)

        # Upscale once at the end (cheaper than augmenting at upscaled res),
        # then pad to a multiple of 16, then normalize.
        image_t, mask_t = self._upscale_pair(image_t, mask_t)
        image_t = self._pad(image_t)
        mask_t = self._pad(mask_t)
        image_t = self.normalize(image_t)

        # Make sure mask is strictly binary (NEAREST guarantees this, but be safe)
        mask_t = (mask_t > 0.5).float()

        return image_t, mask_t

    @staticmethod
    def _cutmix(img_a, mask_a, img_b, mask_b):
        """Paste a random rectangle from sample B into A, for both image and mask.

        Box size from lam ~ Uniform(0,1): box_h = H·sqrt(1-lam), box_w = W·sqrt(1-lam),
        center uniformly in the image (then clamped). Operates in-place on A's
        tensors, which are unique per __getitem__ call so this is safe.
        """
        _, h, w = img_a.shape
        lam = random.random()
        cut_h = int(round(h * (1.0 - lam) ** 0.5))
        cut_w = int(round(w * (1.0 - lam) ** 0.5))
        if cut_h == 0 or cut_w == 0:
            return img_a, mask_a
        cy = random.randrange(h)
        cx = random.randrange(w)
        y1 = max(0, cy - cut_h // 2)
        y2 = min(h, cy + cut_h // 2)
        x1 = max(0, cx - cut_w // 2)
        x2 = min(w, cx + cut_w // 2)
        img_a[:, y1:y2, x1:x2] = img_b[:, y1:y2, x1:x2]
        mask_a[:, y1:y2, x1:x2] = mask_b[:, y1:y2, x1:x2]
        return img_a, mask_a

    @staticmethod
    def crop_to_native(t, factor=1.0):
        """Crop a padded tensor back to the unpadded region.

        At ``factor=1`` this returns ``t[..., :NATIVE_H, :NATIVE_W]``. For
        upscaled training, pass the same factor used at dataset construction
        and the crop scales accordingly.
        """
        h = NATIVE_H if factor == 1 else int(round(NATIVE_H * factor))
        w = NATIVE_W if factor == 1 else int(round(NATIVE_W * factor))
        return t[..., :h, :w]
