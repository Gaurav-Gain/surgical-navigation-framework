#!/usr/bin/env python3
"""Fine-tune Mask2Former on joint CholecSeg8k + m2caiSeg/train (m2caiSeg/test STRICTLY HELD OUT).

Reuses the MECLabTUDA/SASVi training convention (`num_labels=13`, `num_queries=20`,
`img_size=299`, `ignore_ids=[0]`, `shift_ids_by_1=True`, `AdamW`, `weight_decay=0.05`).
Supports:
  - `--strategy partial_freeze`: freezes Swin embeddings + layers 0-1 (prevents catastrophic forgetting)
  - `--strategy full_diff_lr`:   full fine-tuning with lower encoder LR (`encoder_lr`)
  - `--aug-level std`:           specular glare + brightness/contrast + color jitter
  - `--aug-level unc`:           std + smoke haze + blur + noise + CoarseDropout occlusion
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import Mask2FormerForUniversalSegmentation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework.components.anatomy_segmentation.segmentation import DEFAULT_M2F_CKPT
from models.datasets import (
    OVERLAP_CIDS,
    JointSurgicalDataset,
    discover_cholecseg8k_splits,
    discover_m2caiseg_splits,
    joint_collate_fn,
    load_pair,
)


def translate_and_load_m2f_state(model: Mask2FormerForUniversalSegmentation, ckpt_path: str) -> None:
    """Load either legacy SASVi-style state_dict or newly saved fine-tuned state_dict."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # Detect if it's already in transformers 5.x key format
    if any(".encoder.swin." in k for k in sd.keys()):
        model.load_state_dict(sd, strict=False)
        return
    translated = {}
    for k, v in sd.items():
        k = k.replace("model.pixel_level_module.encoder.embeddings", "model.pixel_level_module.encoder.swin.embeddings")
        k = k.replace("model.pixel_level_module.encoder.encoder.", "model.pixel_level_module.encoder.swin.encoder.")
        k = k.replace("model.pixel_level_module.encoder.layernorm", "model.pixel_level_module.encoder.swin.layernorm")
        k = k.replace("attention.self.query", "attention.q_proj").replace("attention.self.key", "attention.k_proj")
        k = k.replace("attention.self.value", "attention.v_proj").replace("attention.output.dense", "attention.o_proj")
        k = k.replace("intermediate.dense", "mlp.fc1").replace("output.dense", "mlp.fc2")
        translated[k] = v
    model.load_state_dict(translated, strict=False)


def build_model(init_ckpt: str, device: str = "cuda") -> Mask2FormerForUniversalSegmentation:
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-base-coco-instance",
        num_labels=13,
        ignore_mismatched_sizes=True,
        num_queries=20,
    ).to(device)
    translate_and_load_m2f_state(model, init_ckpt)
    return model


def configure_optimizer(
    model: Mask2FormerForUniversalSegmentation,
    strategy: str,
    lr: float,
    encoder_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    if strategy == "partial_freeze":
        for name, param in model.named_parameters():
            if (
                "encoder.swin.embeddings" in name
                or "encoder.swin.encoder.layers.0." in name
                or "encoder.swin.encoder.layers.1." in name
            ):
                param.requires_grad = False
            else:
                param.requires_grad = True
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"[INFO] partial_freeze: {sum(p.numel() for p in trainable)/1e6:.2f}M trainable params @ lr={lr}")
        return torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

    # full_diff_lr
    enc_params, dec_params = [], []
    for name, param in model.named_parameters():
        param.requires_grad = True
        if "pixel_level_module.encoder" in name:
            enc_params.append(param)
        else:
            dec_params.append(param)
    print(
        f"[INFO] full_diff_lr: enc={sum(p.numel() for p in enc_params)/1e6:.2f}M @ {encoder_lr}, "
        f"dec={sum(p.numel() for p in dec_params)/1e6:.2f}M @ {lr}"
    )
    return torch.optim.AdamW(
        [{"params": enc_params, "lr": encoder_lr}, {"params": dec_params, "lr": lr}],
        weight_decay=weight_decay,
    )


@torch.inference_mode()
def evaluate_items_macro_dice(
    model: Mask2FormerForUniversalSegmentation,
    items: Sequence[Tuple[str, str, str]],
    eval_cids: Sequence[int],
    input_size: int = 299,
    conf_threshold: float = 0.35,
    device: str = "cuda",
) -> float:
    """Compute micro-aggregated macro Dice across `eval_cids`."""
    model.eval()
    tp = {c: 0 for c in eval_cids}
    fp = {c: 0 for c in eval_cids}
    fn = {c: 0 for c in eval_cids}
    present = {c: False for c in eval_cids}
    valid_classes = torch.tensor(list(range(1, 13)), device=device)

    for item in items:
        rgb, gt = load_pair(item)
        h_orig, w_orig = gt.shape[:2]
        resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        img_t = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).to(device)
        out = model(pixel_values=img_t)
        probs = torch.softmax(out.class_queries_logits[0], dim=-1)
        scores, labels = probs.max(dim=-1)
        keep = (labels != 13) & (scores > conf_threshold)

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

    dices = []
    for c in eval_cids:
        if present[c]:
            denom = 2 * tp[c] + fp[c] + fn[c]
            dices.append((2.0 * tp[c] / denom) if denom > 0 else 0.0)
    return float(np.mean(dices)) if dices else 0.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Mask2Former on CholecSeg8k + m2caiSeg/train.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--strategy", default="partial_freeze", choices=["partial_freeze", "full_diff_lr"])
    parser.add_argument("--aug-level", default="std", choices=["std", "unc"])
    parser.add_argument("--init-ckpt", default=DEFAULT_M2F_CKPT)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", required=True)
    parser.add_argument("--log-json", required=True)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ch_train, ch_val = discover_cholecseg8k_splits(train_stride=5, val_stride=10)
    m2_train, m2_val, _m2_test = discover_m2caiseg_splits(val_count=30, seed=42)
    ch_val_sub = ch_val[:: max(1, len(ch_val) // 60)][:60]
    print(f"[DATA] CholecSeg8k train={len(ch_train)}, val={len(ch_val_sub)} (from {len(ch_val)}) | m2caiSeg train={len(m2_train)}, val={len(m2_val)} (test strictly held out)")

    train_ds = JointSurgicalDataset(ch_train, m2_train, img_size=299, aug_level=args.aug_level, seed=args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=joint_collate_fn, drop_last=False)

    model = build_model(args.init_ckpt, device=device)
    optimizer = configure_optimizer(model, args.strategy, args.lr, args.encoder_lr, args.weight_decay)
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
        steps = 0
        ep_t0 = time.perf_counter()

        for imgs, mask_labels, class_labels in train_dl:
            # Skip any sample with 0 foreground objects to prevent empty-target instability
            keep_idx = [i for i, cl in enumerate(class_labels) if cl.numel() > 0]
            if not keep_idx:
                continue
            imgs = imgs[keep_idx].to(device)
            ml = [mask_labels[i].to(device) for i in keep_idx]
            cl = [class_labels[i].to(device) for i in keep_idx]

            optimizer.zero_grad(set_to_none=True)
            out = model(pixel_values=imgs, mask_labels=ml, class_labels=cl)
            loss = out.loss
            if not torch.isfinite(loss):
                print(f"[WARN] Non-finite loss at epoch {epoch} step {steps}; skipping batch.")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            steps += 1

        scheduler.step()
        train_loss = loss_sum / max(steps, 1)

        m2_dice = evaluate_items_macro_dice(model, m2_val, OVERLAP_CIDS, device=device)
        ch_dice = evaluate_items_macro_dice(model, ch_val_sub, list(range(1, 13)), device=device)
        score = 0.6 * m2_dice + 0.4 * ch_dice
        ep_s = time.perf_counter() - ep_t0
        peak_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device == "cuda" else 0.0

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "m2cai_val_macro_dice": round(m2_dice, 4),
            "cholec_val_macro_dice": round(ch_dice, 4),
            "combined_score": round(score, 4),
            "epoch_s": round(ep_s, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }
        history.append(rec)
        print(
            f"[{args.run_name}] ep {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | "
            f"m2cai_val={m2_dice:.4f} | cholec_val={ch_dice:.4f} | score={score:.4f} | {ep_s:.1f}s | vram={peak_mb:.0f}MB",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), args.save_path)
            print(f"  -> New best checkpoint saved: {args.save_path} (score={best_score:.4f})", flush=True)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  -> Early stopping at epoch {epoch} (best epoch={best_epoch}, score={best_score:.4f})", flush=True)
                break

        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    total_s = time.perf_counter() - t_start
    log_payload = {
        "run_name": args.run_name,
        "strategy": args.strategy,
        "aug_level": args.aug_level,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_combined_score": round(best_score, 4),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "encoder_lr": args.encoder_lr,
        "seed": args.seed,
        "total_time_s": round(total_s, 1),
        "save_path": args.save_path,
        "history": history,
    }
    with open(args.log_json, "w", encoding="utf-8") as f:
        json.dump(log_payload, f, indent=2)
    print(f"[DONE] {args.run_name}: best_epoch={best_epoch}, best_score={best_score:.4f}, total={total_s:.1f}s -> {args.log_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
