"""Joint CholecSeg8k + m2caiSeg datasets & surgical uncertainty-aware augmentations.

Strict leak-free splits:
  - CholecSeg8k train: 14 videos (stride 5)
  - CholecSeg8k val:   3 held-out videos (video24, video43, video55, stride 10)
  - m2caiSeg train:    88%/12% deterministic split (seed=42) -> 215 internal train / 30 internal val
  - m2caiSeg test:     62 frames STRICTLY HELD OUT (never used in training, early stopping, or T*)
"""

from __future__ import annotations

import glob
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from framework.components.anatomy_segmentation.eval_cholecseg8k_accuracy import (
    WATERSHED_TO_CLASS_ID,
    load_class_map,
)
from framework.components.anatomy_segmentation.eval_m2caiseg_accuracy import (
    M2CAISEG_ID_TO_CHOLECSEG8K_ID,
    load_m2caiseg_mapped_mask,
)

CHOLECSEG8K_ROOT = "/additional_storage/storage2/gaurav/datasets/choleseg8k"
M2CAISEG_ROOT = "/additional_storage/storage2/gaurav/datasets/m2caiSeg"
CHOLEC_VAL_VIDEOS = frozenset({"video24", "video43", "video55"})
OVERLAP_CIDS = sorted(M2CAISEG_ID_TO_CHOLECSEG8K_ID.values())  # [1, 2, 3, 4, 5, 7, 9, 10]


def add_specular_glare(img_rgb: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Add 1-3 soft Gaussian-feathered specular glare highlights mimicking wet surgical tissue."""
    g = rng or np.random.default_rng()
    out = img_rgb.astype(np.float32)
    h, w = out.shape[:2]
    n_spots = int(g.integers(1, 4))
    overlay = np.zeros((h, w), dtype=np.float32)
    for _ in range(n_spots):
        cx = int(g.integers(int(0.1 * w), int(0.9 * w)))
        cy = int(g.integers(int(0.1 * h), int(0.9 * h)))
        ax = int(g.integers(max(8, int(0.04 * w)), max(16, int(0.18 * w))))
        ay = int(g.integers(max(6, int(0.04 * h)), max(14, int(0.14 * h))))
        angle = float(g.uniform(0, 180))
        strength = float(g.uniform(0.65, 1.0))
        cv2.ellipse(overlay, (cx, cy), (ax, ay), angle, 0, 360, strength, -1)
    k = max(15, int(min(h, w) * 0.11) | 1)
    overlay = cv2.GaussianBlur(overlay, (k, k), 0)
    overlay = np.clip(overlay, 0.0, 1.0)[..., None]
    out = out * (1.0 - overlay) + 255.0 * overlay
    return np.clip(out, 0, 255).astype(np.uint8)


def add_smoke_haze(
    img_rgb: np.ndarray,
    alpha: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Add atmospheric white/gray cautery smoke veil."""
    g = rng or np.random.default_rng()
    a = float(g.uniform(0.10, 0.35)) if alpha is None else float(alpha)
    veil_val = float(g.uniform(205.0, 240.0))
    out = img_rgb.astype(np.float32) * (1.0 - a) + veil_val * a
    return np.clip(out, 0, 255).astype(np.uint8)


def build_augmentations(img_size: int = 299, aug_level: str = "std") -> A.Compose:
    """Return Albumentations spatial + photometric transform pipeline."""
    ops = [
        A.RandomResizedCrop(img_size, img_size, scale=(0.75, 1.0), interpolation=cv2.INTER_LINEAR),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5, border_mode=cv2.BORDER_CONSTANT, value=(0, 0, 0), mask_value=0),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
        A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05, p=0.7),
    ]
    if aug_level == "unc":
        ops.extend([
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                A.MotionBlur(blur_limit=(3, 5), p=1.0),
            ], p=0.35),
            A.GaussNoise(var_limit=(10.0, 35.0), p=0.25),
            A.CoarseDropout(max_holes=3, max_height=48, max_width=48, min_holes=1, min_height=16, min_width=16, fill_value=0, mask_fill_value=0, p=0.25),
        ])
    return A.Compose(ops)


def build_ood_degraded_rgb(img_rgb: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic Glare + Smoke OOD stress perturbation for evaluation."""
    rng = np.random.default_rng(seed)
    out = add_specular_glare(img_rgb, rng=rng)
    out = add_smoke_haze(out, alpha=float(rng.uniform(0.20, 0.30)), rng=rng)
    return out


def class_map_to_sasvi_targets(
    class_map: np.ndarray,
    min_area_px: int = 20,
    ignore_zero: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert (H, W) uint8 class map (0..12) to Mask2Former SASVi target tensors.

    Matches `shift_ids_by_1=True`, `ignore_ids=[0]`, `num_labels=13` in `segmentation.py`:
      - valid_classes = [1, 2, ..., 12]
      - target label for class_id c in 1..12 is c (since 1..12 is shifted by +1 from 0..11)
    """
    h, w = class_map.shape[:2]
    masks = []
    labels = []
    start_cid = 1 if ignore_zero else 0
    for cid in range(start_cid, 13):
        m = (class_map == cid)
        if int(m.sum()) < min_area_px:
            continue
        masks.append(m.astype(np.float32))
        labels.append(cid)
    if not masks:
        # Rare edge case: empty background-only crop
        return torch.zeros((0, h, w), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
    return torch.from_numpy(np.stack(masks, axis=0)), torch.tensor(labels, dtype=torch.long)


def discover_cholecseg8k_splits(
    root: str = CHOLECSEG8K_ROOT,
    train_stride: int = 5,
    val_stride: int = 10,
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """Return (train_items, val_items) where each item is (img_path, mask_path, 'cholecseg8k')."""
    train_items, val_items = [], []
    vid_dirs = sorted([d for d in glob.glob(os.path.join(root, "video*")) if os.path.isdir(d)])
    for vd in vid_dirs:
        vname = os.path.basename(vd)
        ws_files = sorted(glob.glob(os.path.join(vd, "*", "*_endo_watershed_mask.png")))
        if vname in CHOLEC_VAL_VIDEOS:
            for ws in ws_files[:: max(1, val_stride)]:
                ip = ws.replace("_endo_watershed_mask.png", "_endo.png")
                if os.path.isfile(ip):
                    val_items.append((ip, ws, "cholecseg8k"))
        else:
            for ws in ws_files[:: max(1, train_stride)]:
                ip = ws.replace("_endo_watershed_mask.png", "_endo.png")
                if os.path.isfile(ip):
                    train_items.append((ip, ws, "cholecseg8k"))
    return train_items, val_items


def discover_m2caiseg_splits(
    root: str = M2CAISEG_ROOT,
    val_count: int = 30,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """Return (train_items, val_items, held_out_test_items) for m2caiSeg."""
    tr_dir = os.path.join(root, "train")
    tr_imgs = sorted(glob.glob(os.path.join(tr_dir, "images", "*.jpg"))) + sorted(glob.glob(os.path.join(tr_dir, "images", "*.png")))
    all_tr = []
    for ip in tr_imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(tr_dir, "masks", f"{stem}.png")
        if os.path.isfile(mp):
            all_tr.append((ip, mp, "m2caiseg"))

    rng = random.Random(seed)
    idx = list(range(len(all_tr)))
    rng.shuffle(idx)
    val_idx = set(idx[:val_count])
    train_items = [all_tr[i] for i in range(len(all_tr)) if i not in val_idx]
    val_items = [all_tr[i] for i in range(len(all_tr)) if i in val_idx]

    te_dir = os.path.join(root, "test")
    te_imgs = sorted(glob.glob(os.path.join(te_dir, "images", "*.jpg"))) + sorted(glob.glob(os.path.join(te_dir, "images", "*.png")))
    test_items = []
    for ip in te_imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(te_dir, "masks", f"{stem}.png")
        if os.path.isfile(mp):
            test_items.append((ip, mp, "m2caiseg"))
    return train_items, val_items, test_items


def load_pair(item: Tuple[str, str, str]) -> Tuple[np.ndarray, np.ndarray]:
    """Load (image_rgb uint8, class_map uint8 in 0..12) from either dataset."""
    ip, mp, src = item
    bgr = cv2.imread(ip, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {ip}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if src == "cholecseg8k":
        cmap = load_class_map(mp)
    else:
        cmap = load_m2caiseg_mapped_mask(mp)
    if cmap.shape[:2] != rgb.shape[:2]:
        cmap = cv2.resize(cmap, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    return rgb, cmap


class JointSurgicalDataset(Dataset):
    """Balanced 50/50 joint dataset pairing all m2caiSeg/train frames with sampled CholecSeg8k frames."""

    def __init__(
        self,
        cholec_items: Sequence[Tuple[str, str, str]],
        m2cai_items: Sequence[Tuple[str, str, str]],
        img_size: int = 299,
        aug_level: str = "std",
        seed: int = 42,
    ) -> None:
        self.cholec_items = list(cholec_items)
        self.m2cai_items = list(m2cai_items)
        self.img_size = int(img_size)
        self.aug_level = aug_level
        self.aug = build_augmentations(img_size=img_size, aug_level=aug_level)
        self._rng = random.Random(seed)
        self._epoch_items: List[Tuple[str, str, str]] = []
        self.resample_epoch()

    def resample_epoch(self) -> None:
        n = len(self.m2cai_items)
        if len(self.cholec_items) >= n:
            ch_sub = self._rng.sample(self.cholec_items, n)
        else:
            ch_sub = list(self.cholec_items)
        self._epoch_items = list(self.m2cai_items) + ch_sub
        self._rng.shuffle(self._epoch_items)

    def __len__(self) -> int:
        return len(self._epoch_items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rgb, cmap = load_pair(self._epoch_items[idx])
        aug_out = self.aug(image=rgb, mask=cmap)
        img = aug_out["image"]
        msk = aug_out["mask"]

        # Apply surgical specular glare & optional smoke haze
        if random.random() < 0.50:
            img = add_specular_glare(img)
        if self.aug_level == "unc" and random.random() < 0.35:
            img = add_smoke_haze(img)

        img_t = torch.from_numpy((img.astype(np.float32) / 255.0).transpose(2, 0, 1))
        mask_labels, class_labels = class_map_to_sasvi_targets(msk, min_area_px=20, ignore_zero=True)
        return img_t, mask_labels, class_labels


def joint_collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    mask_labels = [b[1] for b in batch]
    class_labels = [b[2] for b in batch]
    return imgs, mask_labels, class_labels
