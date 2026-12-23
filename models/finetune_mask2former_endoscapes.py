#!/usr/bin/env python3
"""Fine-tune Mask2Former (B3) on Endoscapes2023 + CholecSeg8k + m2caiSeg/train.

Upgrades `models/finetune_mask2former.py` (B2) with:
  - 14-class unified taxonomy (`1..12` CholecSeg8k + `13 = Cystic Artery`), warm-started from B2
  - Higher resolution `img_size=384` (FP32) for thin tubular Cystic Duct & Cystic Artery
  - Frame-level oversampling (Endoscapes2023 2x + CholecSeg8k rare Cystic Duct / Hepatic Vein 4x)
  - Class-weighted Dice + Focal semantic auxiliary loss (source-aware class masking)
  - Full previous training skills: `full_diff_lr`, `AdamW(wd=0.05)`, `CosineAnnealingLR`,
    `aug_level="unc"` (specular glare + smoke haze + blur/noise/CoarseDropout), early stopping.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from typing import Dict, List, Sequence, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import Mask2FormerForUniversalSegmentation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework.components.anatomy_segmentation.eval_cholecseg8k_accuracy import load_class_map
from framework.components.anatomy_segmentation.eval_m2caiseg_accuracy import load_m2caiseg_mapped_mask
from framework.components.anatomy_segmentation.segmentation import DEFAULT_M2F_CKPT
from models.datasets import (
    OVERLAP_CIDS,
    add_smoke_haze,
    add_specular_glare,
    build_augmentations,
    discover_cholecseg8k_splits,
    discover_m2caiseg_splits,
)

ENDOSCAPES_ROOT = "/additional_storage/storage2/gaurav/datasets/Endoscapes2023/endoscapes"
DEFAULT_B3_SAVE = "/home/gaurav/surgical_navigation_antigravity/models/checkpoints/mask2former_endoscapes_b3_best.pth"
DEFAULT_B3_LOG = "/additional_storage/storage2/gaurav/ijcai2027_results/mask2former_endoscapes_b3/train_log.json"

NUM_FG_CLASSES = 13  # classes 1..13 (ignore 0)
NUM_LABELS = 14      # 0..13 (class_predictor outputs 15 logits: 0..13 + empty=14)
EMPTY_LABEL = 14

# Endoscapes semseg PNG ids:
# 0=bg, 1=cystic_plate->2(Liver), 2=calot_triangle->0, 3=cystic_artery->13, 4=cystic_duct->8, 5=gallbladder->10, 6=tool->0, 255->0
ENDOSCAPES_TO_UNIFIED = {
    1: 2,   # cystic_plate -> Liver
    3: 13,  # cystic_artery -> Cystic Artery (NEW)
    4: 8,   # cystic_duct -> Cystic Duct
    5: 10,  # gallbladder -> Gallbladder
}

SOURCE_VALID_CIDS: Dict[str, List[int]] = {
    "endoscapes": [2, 8, 10, 13],
    "cholecseg8k": list(range(1, 13)),
    "m2caiseg": list(OVERLAP_CIDS),
}

CLASS_WEIGHTS: Dict[int, float] = {
    1: 1.0,
    2: 1.0,
    3: 2.5,   # GI Tract
    4: 1.0,
    5: 1.0,
    6: 1.0,
    7: 2.0,   # Blood
    8: 5.0,   # Cystic Duct
    9: 1.0,
    10: 1.0,
    11: 4.0,  # Hepatic Vein
    12: 1.0,
    13: 5.0,  # Cystic Artery
}


def discover_endoscapes_splits(
    root: str = ENDOSCAPES_ROOT,
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    splits: List[List[Tuple[str, str, str]]] = []
    for sp in ("train_seg", "val_seg", "test_seg"):
        ann = os.path.join(root, sp, "annotation_coco.json")
        with open(ann, "r", encoding="utf-8") as f:
            d = json.load(f)
        items: List[Tuple[str, str, str]] = []
        for im in d.get("images", []):
            fn = im["file_name"]
            stem = os.path.splitext(fn)[0]
            ip = os.path.join(root, sp, fn)
            mp = os.path.join(root, "semseg", f"{stem}.png")
            if os.path.isfile(ip) and os.path.isfile(mp):
                items.append((ip, mp, "endoscapes"))
        splits.append(items)
    return splits[0], splits[1], splits[2]


def load_endoscapes_mapped_mask(mask_path: str) -> np.ndarray:
    raw = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read Endoscapes mask: {mask_path}")
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    out = np.zeros_like(raw, dtype=np.uint8)
    for src_id, dst_id in ENDOSCAPES_TO_UNIFIED.items():
        out[raw == src_id] = dst_id
    return out


def load_unified_pair(item: Tuple[str, str, str]) -> Tuple[np.ndarray, np.ndarray]:
    ip, mp, src = item
    bgr = cv2.imread(ip, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {ip}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if src == "cholecseg8k":
        cmap = load_class_map(mp)
    elif src == "m2caiseg":
        cmap = load_m2caiseg_mapped_mask(mp)
    elif src == "endoscapes":
        cmap = load_endoscapes_mapped_mask(mp)
    else:
        raise ValueError(f"Unknown source: {src}")
    if cmap.shape[:2] != rgb.shape[:2]:
        cmap = cv2.resize(cmap, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    return rgb, cmap


def class_map_to_targets_14(
    class_map: np.ndarray,
    min_area_px: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    h, w = class_map.shape[:2]
    masks: List[np.ndarray] = []
    labels: List[int] = []
    for cid in range(1, NUM_FG_CLASSES + 1):
        m = class_map == cid
        if int(m.sum()) < min_area_px:
            continue
        masks.append(m.astype(np.float32))
        labels.append(cid)
    if not masks:
        return torch.zeros((0, h, w), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
    return torch.from_numpy(np.stack(masks, axis=0)), torch.tensor(labels, dtype=torch.long)


def tag_cholec_rare_frames(items: Sequence[Tuple[str, str, str]]) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """Split CholecSeg8k train items into rare (contains Cystic Duct 8 or Hepatic Vein 11) and general."""
    rare: List[Tuple[str, str, str]] = []
    general: List[Tuple[str, str, str]] = []
    for item in items:
        cmap = load_class_map(item[1])
        uniq = set(np.unique(cmap).tolist())
        if 8 in uniq or 11 in uniq:
            rare.append(item)
        else:
            general.append(item)
    return rare, general


class OversampledJointDataset(Dataset):
    """Epoch-resampled dataset with frame-level oversampling for rare ducts/arteries/veins."""

    def __init__(
        self,
        endo_train: Sequence[Tuple[str, str, str]],
        ch_rare: Sequence[Tuple[str, str, str]],
        ch_gen: Sequence[Tuple[str, str, str]],
        m2_train: Sequence[Tuple[str, str, str]],
        img_size: int = 384,
        aug_level: str = "unc",
        seed: int = 42,
    ) -> None:
        self.endo_train = list(endo_train)
        self.ch_rare = list(ch_rare)
        self.ch_gen = list(ch_gen)
        self.m2_train = list(m2_train)
        self.img_size = int(img_size)
        self.aug_level = aug_level
        self.aug = build_augmentations(img_size=img_size, aug_level=aug_level)
        self._rng = random.Random(seed)
        self._epoch_items: List[Tuple[str, str, str]] = []
        self.resample_epoch()

    def resample_epoch(self) -> None:
        endo_rep = 2 if len(self.endo_train) < 400 else 1
        ch_gen_sub = self._rng.sample(self.ch_gen, min(400, len(self.ch_gen)))
        items = (
            self.endo_train * endo_rep
            + self.ch_rare * 4
            + ch_gen_sub
            + self.m2_train
        )
        self._rng.shuffle(items)
        self._epoch_items = items

    def __len__(self) -> int:
        return len(self._epoch_items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        item = self._epoch_items[idx]
        src = item[2]
        rgb, cmap = load_unified_pair(item)
        aug_out = self.aug(image=rgb, mask=cmap)
        img = aug_out["image"]
        msk = aug_out["mask"]

        if random.random() < 0.50:
            img = add_specular_glare(img)
        if self.aug_level == "unc" and random.random() < 0.35:
            img = add_smoke_haze(img)

        img_t = torch.from_numpy((img.astype(np.float32) / 255.0).transpose(2, 0, 1))
        mask_labels, class_labels = class_map_to_targets_14(msk, min_area_px=16)
        msk_t = torch.from_numpy(msk.astype(np.int64))
        return img_t, mask_labels, class_labels, msk_t, src


def b3_collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    mask_labels = [b[1] for b in batch]
    class_labels = [b[2] for b in batch]
    dense_masks = torch.stack([b[3] for b in batch], dim=0)
    sources = [b[4] for b in batch]
    return imgs, mask_labels, class_labels, dense_masks, sources


def build_b3_model_from_b2(b2_ckpt: str, device: str = "cuda", seed: int = 42) -> Mask2FormerForUniversalSegmentation:
    """Build 14-class Mask2Former warm-started from 13-class B2 checkpoint."""
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-base-coco-instance",
        num_labels=NUM_LABELS,
        ignore_mismatched_sizes=True,
        num_queries=20,
    ).to(device)

    sd_b2 = torch.load(b2_ckpt, map_location="cpu", weights_only=True)
    if not any(".encoder.swin." in k for k in sd_b2.keys()):
        translated = {}
        for k, v in sd_b2.items():
            k = k.replace("model.pixel_level_module.encoder.embeddings", "model.pixel_level_module.encoder.swin.embeddings")
            k = k.replace("model.pixel_level_module.encoder.encoder.", "model.pixel_level_module.encoder.swin.encoder.")
            k = k.replace("model.pixel_level_module.encoder.layernorm", "model.pixel_level_module.encoder.swin.layernorm")
            k = k.replace("attention.self.query", "attention.q_proj").replace("attention.self.key", "attention.k_proj")
            k = k.replace("attention.self.value", "attention.v_proj").replace("attention.output.dense", "attention.o_proj")
            k = k.replace("intermediate.dense", "mlp.fc1").replace("output.dense", "mlp.fc2")
            translated[k] = v
        sd_b2 = translated

    rng = torch.Generator().manual_seed(seed)
    new_sd = {}
    for k, v in sd_b2.items():
        if k == "class_predictor.weight" and v.shape[0] == 14:
            exp = torch.zeros((15, v.shape[1]), dtype=v.dtype)
            exp[:13] = v[:13]
            exp[13] = v[8] + torch.randn(v.shape[1], generator=rng, dtype=v.dtype) * 1e-3  # Cystic Artery <- Cystic Duct
            exp[14] = v[13]  # empty
            new_sd[k] = exp
        elif k == "class_predictor.bias" and v.shape[0] == 14:
            exp = torch.zeros((15,), dtype=v.dtype)
            exp[:13] = v[:13]
            exp[13] = v[8]
            exp[14] = v[13]
            new_sd[k] = exp
        elif k == "criterion.empty_weight" and v.shape[0] == 14:
            exp = torch.ones((15,), dtype=v.dtype)
            exp[:13] = v[:13]
            exp[13] = 1.0
            exp[14] = v[13]
            new_sd[k] = exp
        else:
            new_sd[k] = v

    model.load_state_dict(new_sd, strict=False)
    return model


def compute_weighted_dice_focal_loss(
    class_logits: torch.Tensor,
    mask_logits: torch.Tensor,
    dense_masks: torch.Tensor,
    sources: Sequence[str],
    gamma: float = 2.0,
) -> torch.Tensor:
    """Class-weighted Dice + Focal semantic auxiliary loss, masked to each dataset's annotated classes."""
    b, _, h_tgt, w_tgt = dense_masks.shape[0], 0, dense_masks.shape[1], dense_masks.shape[2]
    cls_probs = torch.softmax(class_logits, dim=-1)[..., 1 : NUM_FG_CLASSES + 1]  # (B, Q, 13) -> classes 1..13
    msk_probs = torch.sigmoid(mask_logits)  # (B, Q, Hm, Wm)
    sem_low = torch.einsum("bqc,bqhw->bchw", cls_probs, msk_probs).clamp(1e-5, 1.0 - 1e-5)
    sem_up = F.interpolate(sem_low, size=(h_tgt, w_tgt), mode="bilinear", align_corners=False).clamp(1e-5, 1.0 - 1e-5)

    total_loss = class_logits.new_tensor(0.0)
    total_w = 0.0

    for i in range(b):
        src = sources[i]
        valid_cids = SOURCE_VALID_CIDS[src]
        gt_i = dense_masks[i]  # (H, W)
        for cid in valid_cids:
            c_idx = cid - 1
            pred_c = sem_up[i, c_idx]
            tgt_c = (gt_i == cid).float()
            w_c = CLASS_WEIGHTS[cid]

            # Soft Dice loss
            inter = (pred_c * tgt_c).sum()
            denom = pred_c.sum() + tgt_c.sum() + 1.0
            dice_loss = 1.0 - (2.0 * inter + 1.0) / denom

            # Binary Focal loss
            pt = torch.where(tgt_c > 0.5, pred_c, 1.0 - pred_c)
            bce = -(tgt_c * torch.log(pred_c) + (1.0 - tgt_c) * torch.log(1.0 - pred_c))
            focal_loss = (((1.0 - pt) ** gamma) * bce).mean()

            total_loss = total_loss + w_c * (dice_loss + focal_loss)
            total_w += w_c

    return total_loss / max(total_w, 1.0)


@torch.inference_mode()
def evaluate_macro_dice_14(
    model: Mask2FormerForUniversalSegmentation,
    items: Sequence[Tuple[str, str, str]],
    eval_cids: Sequence[int],
    input_size: int = 384,
    conf_threshold: float = 0.35,
    device: str = "cuda",
) -> Tuple[float, Dict[int, float]]:
    model.eval()
    tp = {c: 0 for c in eval_cids}
    fp = {c: 0 for c in eval_cids}
    fn = {c: 0 for c in eval_cids}
    present = {c: False for c in eval_cids}
    valid_classes = torch.tensor(list(range(1, NUM_FG_CLASSES + 1)), device=device)

    for item in items:
        rgb, gt = load_unified_pair(item)
        h_orig, w_orig = gt.shape[:2]
        resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        img_t = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).to(device)
        out = model(pixel_values=img_t)
        probs = torch.softmax(out.class_queries_logits[0], dim=-1)
        scores, labels = probs.max(dim=-1)
        keep = (labels != EMPTY_LABEL) & (scores > conf_threshold)

        pred_by_id: Dict[int, np.ndarray] = {}
        if keep.any():
            km = out.masks_queries_logits[0][keep]
            ks = scores[keep]
            kl = labels[keep] - 1
            vm = (kl >= 0) & (kl < len(valid_classes))
            if vm.any():
                km, ks, rem = km[vm], ks[vm], valid_classes[kl[vm]]
                up = F.interpolate(km.unsqueeze(1).float(), size=(h_orig, w_orig), mode="bilinear", align_corners=False).squeeze(1)
                bm = (up > 0.5).cpu().numpy().astype(bool)
                best_sc: Dict[int, float] = {}
                for m, cid_t, sc_t in zip(bm, rem, ks):
                    cid = int(cid_t.item())
                    sc = float(sc_t.item())
                    if cid not in tp or int(m.sum()) < 50:
                        continue
                    if cid not in best_sc or sc > best_sc[cid]:
                        best_sc[cid] = sc
                        pred_by_id[cid] = m

        for c in eval_cids:
            gm = gt == c
            gs = int(gm.sum())
            pm = pred_by_id.get(c)
            ps = int(pm.sum()) if pm is not None else 0
            if gs >= 50:
                present[c] = True
            if gs == 0 and ps == 0:
                continue
            if pm is not None:
                t = int(np.count_nonzero(gm & pm))
                tp[c] += t
                fp[c] += ps - t
                fn[c] += gs - t
            else:
                fn[c] += gs

    per_cls: Dict[int, float] = {}
    dices: List[float] = []
    for c in eval_cids:
        if present[c]:
            denom = 2 * tp[c] + fp[c] + fn[c]
            d = (2.0 * tp[c] / denom) if denom > 0 else 0.0
            per_cls[c] = round(d, 4)
            dices.append(d)
    return (float(np.mean(dices)) if dices else 0.0), per_cls


def configure_full_diff_lr(
    model: Mask2FormerForUniversalSegmentation,
    lr: float,
    encoder_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    enc_params, dec_params = [], []
    for name, param in model.named_parameters():
        param.requires_grad = True
        if "pixel_level_module.encoder" in name:
            enc_params.append(param)
        else:
            dec_params.append(param)
    print(
        f"[INFO] full_diff_lr: enc={sum(p.numel() for p in enc_params)/1e6:.2f}M @ {encoder_lr}, "
        f"dec={sum(p.numel() for p in dec_params)/1e6:.2f}M @ {lr}",
        flush=True,
    )
    return torch.optim.AdamW(
        [{"params": enc_params, "lr": encoder_lr}, {"params": dec_params, "lr": lr}],
        weight_decay=weight_decay,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Mask2Former B3 on Endoscapes2023 + CholecSeg8k + m2caiSeg.")
    parser.add_argument("--init-ckpt", default=DEFAULT_M2F_CKPT)
    parser.add_argument("--save-path", default=DEFAULT_B3_SAVE)
    parser.add_argument("--log-json", default=DEFAULT_B3_LOG)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--lambda-aux", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    endo_train, endo_val, _endo_test = discover_endoscapes_splits()
    ch_train, ch_val = discover_cholecseg8k_splits(train_stride=5, val_stride=10)
    m2_train, m2_val, _m2_test = discover_m2caiseg_splits(val_count=30, seed=42)
    ch_val_sub = ch_val[:: max(1, len(ch_val) // 60)][:60]
    ch_rare, ch_gen = tag_cholec_rare_frames(ch_train)

    print(
        f"[DATA] Endoscapes train={len(endo_train)} val={len(endo_val)} (test held out) | "
        f"CholecSeg8k rare(CD/HV)={len(ch_rare)} gen={len(ch_gen)} val={len(ch_val_sub)} | "
        f"m2caiSeg train={len(m2_train)} val={len(m2_val)}",
        flush=True,
    )

    train_ds = OversampledJointDataset(
        endo_train=endo_train,
        ch_rare=ch_rare,
        ch_gen=ch_gen,
        m2_train=m2_train,
        img_size=args.img_size,
        aug_level="unc",
        seed=args.seed,
    )
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=b3_collate_fn,
        drop_last=False,
    )

    model = build_b3_model_from_b2(args.init_ckpt, device=device, seed=args.seed)
    optimizer = configure_full_diff_lr(model, args.lr, args.encoder_lr, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.log_json)), exist_ok=True)

    best_score = -1.0
    best_epoch = -1
    no_improve = 0
    history = []
    t_start = time.perf_counter()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        train_ds.resample_epoch()
        model.train()
        loss_sum = 0.0
        aux_sum = 0.0
        steps = 0
        ep_t0 = time.perf_counter()

        for imgs, mask_labels, class_labels, dense_masks, sources in train_dl:
            keep_idx = [i for i, cl in enumerate(class_labels) if cl.numel() > 0]
            if not keep_idx:
                continue
            imgs = imgs[keep_idx].to(device)
            ml = [mask_labels[i].to(device) for i in keep_idx]
            cl = [class_labels[i].to(device) for i in keep_idx]
            dm = dense_masks[keep_idx].to(device)
            srcs = [sources[i] for i in keep_idx]

            optimizer.zero_grad(set_to_none=True)
            out = model(pixel_values=imgs, mask_labels=ml, class_labels=cl)
            aux_loss = compute_weighted_dice_focal_loss(
                out.class_queries_logits,
                out.masks_queries_logits,
                dm,
                srcs,
            )
            loss = out.loss + args.lambda_aux * aux_loss
            if not torch.isfinite(loss):
                print(f"[WARN] Non-finite loss at epoch {epoch} step {steps}; skipping.", flush=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            aux_sum += float(aux_loss.item())
            steps += 1

        scheduler.step()
        train_loss = loss_sum / max(steps, 1)
        train_aux = aux_sum / max(steps, 1)

        endo_dice, endo_per = evaluate_macro_dice_14(model, endo_val, [8, 10, 13], input_size=args.img_size, device=device)
        ch_dice, _ = evaluate_macro_dice_14(model, ch_val_sub, list(range(1, 13)), input_size=args.img_size, device=device)
        m2_dice, _ = evaluate_macro_dice_14(model, m2_val, OVERLAP_CIDS, input_size=args.img_size, device=device)
        score = 0.45 * endo_dice + 0.30 * ch_dice + 0.25 * m2_dice

        ep_s = time.perf_counter() - ep_t0
        peak_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device == "cuda" else 0.0

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_aux_loss": round(train_aux, 4),
            "endo_val_cd_ca_gb_dice": round(endo_dice, 4),
            "endo_val_per_class": endo_per,
            "cholec_val_macro_dice": round(ch_dice, 4),
            "m2cai_val_macro_dice": round(m2_dice, 4),
            "combined_score": round(score, 4),
            "epoch_s": round(ep_s, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }
        history.append(rec)
        print(
            f"[B3] ep {epoch:02d}/{args.epochs} | loss={train_loss:.4f} (aux={train_aux:.4f}) | "
            f"endo={endo_dice:.4f} (CD={endo_per.get(8, 0.0):.3f}, CA={endo_per.get(13, 0.0):.3f}, GB={endo_per.get(10, 0.0):.3f}) | "
            f"cholec={ch_dice:.4f} | m2cai={m2_dice:.4f} | score={score:.4f} | {ep_s:.1f}s | vram={peak_mb:.0f}MB",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), args.save_path)
            print(f"  -> New best B3 checkpoint saved: {args.save_path} (score={best_score:.4f})", flush=True)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  -> Early stopping at epoch {epoch} (best epoch={best_epoch}, score={best_score:.4f})", flush=True)
                break

        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    total_s = time.perf_counter() - t_start
    payload = {
        "run_name": "mask2former_endoscapes_b3",
        "img_size": args.img_size,
        "num_labels": NUM_LABELS,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_combined_score": round(best_score, 4),
        "total_time_s": round(total_s, 1),
        "save_path": args.save_path,
        "history": history,
    }
    with open(args.log_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[DONE] B3: best_epoch={best_epoch}, best_score={best_score:.4f}, total={total_s:.1f}s -> {args.log_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
