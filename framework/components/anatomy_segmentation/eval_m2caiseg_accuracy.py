#!/usr/bin/env python3
"""Evaluate Mask2Former (`AnatomySegmenter`) zero-shot accuracy on m2caiSeg test split.

Uses PIL.Image.open() to read mode-'P' paletted PNG masks directly as integer
class IDs (0..18) matching `/additional_storage/storage2/gaurav/datasets/m2caiSeg/class_mapping.json`.
(Note: cv2.imread(..., IMREAD_UNCHANGED) expands paletted PNGs into RGB colors!)

Evaluates the 8 overlapping semantic classes between m2caiSeg and CholecSeg8k,
computes per-class Dice, IoU, Precision, Recall, mean present-frame Dice,
detection rate when present, macro Dice/IoU, latency (p50/FPS), and saves
6 side-by-side comparison PNGs (Raw | Ground Truth | Mask2Former Prediction)
using the unified CholecSeg8k BGR color palette.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.eval_cholecseg8k_accuracy import (
    CLASS_ID_TO_BGR,
    colorize_class_map,
    save_side_by_side,
)
from framework.components.anatomy_segmentation.segmentation import (
    CHOLECSEG8K_CLASSES,
    AnatomySegmenter,
    SegmentationSetting,
)

# Verified from /additional_storage/storage2/gaurav/datasets/m2caiSeg/class_mapping.json
M2CAISEG_ID_TO_CHOLECSEG8K_ID: Dict[int, int] = {
    13: 1,   # upperwall -> Abdominal Wall
    10: 2,   # liver -> Liver
    15: 3,   # intestine -> Gastrointestinal Tract
    12: 4,   # fat -> Fat
    1: 5,    # grasper -> Grasper
    17: 7,   # blood -> Blood
    3: 9,    # hook -> L-Hook
    11: 10,  # gall-bladder -> Gallbladder
}

M2CAISEG_ID_TO_NAME: Dict[int, str] = {
    13: "upperwall",
    10: "liver",
    15: "intestine",
    12: "fat",
    1: "grasper",
    17: "blood",
    3: "hook",
    11: "gall-bladder",
}


def load_m2caiseg_mapped_mask(mask_path: str) -> np.ndarray:
    """Load paletted mode-'P' m2caiSeg PNG via PIL and remap overlapping IDs to CholecSeg8k IDs."""
    raw = np.array(Image.open(mask_path), dtype=np.uint8)
    out = np.zeros_like(raw, dtype=np.uint8)
    for m_id, c_id in M2CAISEG_ID_TO_CHOLECSEG8K_ID.items():
        out[raw == m_id] = c_id
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Mask2Former zero-shot accuracy on m2caiSeg test split.")
    parser.add_argument("--dataset-dir", default="/additional_storage/storage2/gaurav/datasets/m2caiSeg")
    parser.add_argument("--split", default="test")
    parser.add_argument("--input-size", type=int, default=299)
    parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--conf-threshold", type=float, default=0.35)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-overlays", type=int, default=6)
    parser.add_argument(
        "--out-json",
        default=os.path.join(RESULTS_ROOT, "tables", "t04_mask2former_m2caiseg_test_accuracy.json"),
    )
    parser.add_argument(
        "--overlay-dir",
        default=os.path.join(RESULTS_ROOT, "qualitative", "mask2former_m2caiseg"),
    )
    args = parser.parse_args()

    img_dir = os.path.join(args.dataset_dir, args.split, "images")
    msk_dir = os.path.join(args.dataset_dir, args.split, "masks")
    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg"))) + sorted(glob.glob(os.path.join(img_dir, "*.png")))
    if not img_paths:
        raise FileNotFoundError(f"No images found under {img_dir}")

    print(f"[INFO] Evaluating {len(img_paths)} images from {args.split} split on {len(M2CAISEG_ID_TO_CHOLECSEG8K_ID)} overlapping classes.")

    n_ov = min(max(args.save_overlays, 0), len(img_paths))
    overlay_indices = set(np.linspace(0, len(img_paths) - 1, num=n_ov, dtype=int).tolist()) if n_ov > 0 else set()

    setting = SegmentationSetting(
        name=f"m2f_{args.precision}_{args.input_size}_t{int(round(args.conf_threshold * 100)):03d}",
        backend="mask2former",
        input_size=args.input_size,
        precision=args.precision,
        conf_threshold=args.conf_threshold,
    )
    segmenter = AnatomySegmenter(setting=setting, device=args.device)
    segmenter.load()

    # Warmup on first image
    first_raw = cv2.imread(img_paths[0], cv2.IMREAD_COLOR)
    if first_raw is not None:
        segmenter.segment(first_raw)

    overlap_cids = sorted(M2CAISEG_ID_TO_CHOLECSEG8K_ID.values())
    cid_to_mname = {c: M2CAISEG_ID_TO_NAME[m] for m, c in M2CAISEG_ID_TO_CHOLECSEG8K_ID.items()}
    stats: Dict[int, dict] = {
        cid: {"tp": 0, "fp": 0, "fn": 0, "gt_present": 0, "det_present": 0, "present_dices": []}
        for cid in overlap_cids
    }
    latencies_ms: List[float] = []
    saved_overlays: List[str] = []
    eval_count = 0

    for idx, img_path in enumerate(img_paths):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        msk_path = os.path.join(msk_dir, f"{stem}.png")
        if not os.path.isfile(msk_path):
            continue
        raw_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if raw_bgr is None:
            continue
        gt_map = load_m2caiseg_mapped_mask(msk_path)
        if gt_map.shape[:2] != raw_bgr.shape[:2]:
            gt_map = cv2.resize(gt_map, (raw_bgr.shape[1], raw_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

        t0 = time.perf_counter()
        preds = segmenter.segment(raw_bgr)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)
        eval_count += 1

        pred_by_id: Dict[int, np.ndarray] = {}
        pred_map = np.zeros_like(gt_map, dtype=np.uint8)
        for p in sorted(preds, key=lambda x: x.confidence):
            if p.class_id not in stats:
                continue  # ignore non-overlapping CholecSeg8k classes for fair visualization & scoring
            m = p.mask.astype(bool)
            pred_by_id[p.class_id] = m
            pred_map[m] = p.class_id

        frame_dices = []
        for cid in overlap_cids:
            gt_m = gt_map == cid
            gt_sum = int(gt_m.sum())
            pr_m = pred_by_id.get(cid)
            pr_sum = int(pr_m.sum()) if pr_m is not None else 0

            if gt_sum == 0 and pr_sum == 0:
                continue

            if pr_m is not None:
                tp = int(np.count_nonzero(gt_m & pr_m))
                fp = pr_sum - tp
                fn = gt_sum - tp
            else:
                tp = 0
                fp = 0
                fn = gt_sum

            st = stats[cid]
            st["tp"] += tp
            st["fp"] += fp
            st["fn"] += fn

            if gt_sum >= 50:
                st["gt_present"] += 1
                if pr_sum >= 50:
                    st["det_present"] += 1
                fd = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
                st["present_dices"].append(fd)
                frame_dices.append(fd)

        if idx in overlay_indices:
            mean_fd = float(np.mean(frame_dices)) if frame_dices else 0.0
            ov_path = os.path.join(args.overlay_dir, f"{len(saved_overlays)+1:02d}_m2caiseg_{args.split}_{stem}.png")
            save_side_by_side(raw_bgr, gt_map, pred_map, f"m2caiSeg/{stem} (mean Dice={mean_fd:.2f})", ov_path)
            saved_overlays.append(ov_path)

    per_class = {}
    dice_list, iou_list = [], []
    print(f"\n=== Mask2Former Zero-Shot Accuracy on m2caiSeg ({args.split} split, 8 overlapping classes) ===")
    print(f"{'ID':>2}  {'Class (m2caiSeg)':32s} {'Dice':>7} {'IoU':>7} {'Prec':>7} {'Rec':>7} {'PresDice':>9} {'DetRate':>8} {'GTFrames':>8}")
    print("-" * 100)
    for cid in overlap_cids:
        cname = CHOLECSEG8K_CLASSES[cid]
        mname = cid_to_mname[cid]
        label = f"{cname} ({mname})"
        st = stats[cid]
        tp, fp, fn = st["tp"], st["fp"], st["fn"]
        denom_d = 2 * tp + fp + fn
        denom_i = tp + fp + fn
        dice = (2.0 * tp / denom_d) if denom_d > 0 else 0.0
        iou = (tp / denom_i) if denom_i > 0 else 0.0
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        pres_dice = float(np.mean(st["present_dices"])) if st["present_dices"] else None
        det_rate = (st["det_present"] / st["gt_present"]) if st["gt_present"] > 0 else None

        if st["gt_present"] > 0:
            dice_list.append(dice)
            iou_list.append(iou)

        per_class[cname] = {
            "cholecseg8k_id": cid,
            "m2caiseg_name": mname,
            "dice": round(dice, 4),
            "iou": round(iou, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "mean_present_dice": round(pres_dice, 4) if pres_dice is not None else None,
            "detection_rate_when_present": round(det_rate, 4) if det_rate is not None else None,
            "gt_present_frames": st["gt_present"],
            "detected_when_present": st["det_present"],
            "tp_px": tp,
            "fp_px": fp,
            "fn_px": fn,
        }
        pd_str = f"{pres_dice:.4f}" if pres_dice is not None else "   n/a"
        dr_str = f"{det_rate*100:6.1f}%" if det_rate is not None else "     n/a"
        print(f"{cid:2d}  {label:32s} {dice:7.4f} {iou:7.4f} {prec:7.4f} {rec:7.4f} {pd_str:>9} {dr_str:>8} {st['gt_present']:8d}")

    macro_dice = float(np.mean(dice_list)) if dice_list else 0.0
    macro_iou = float(np.mean(iou_list)) if iou_list else 0.0
    p50_ms = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    print("-" * 100)
    print(f"MACRO (present classes={len(dice_list)}): Dice={macro_dice:.4f} | IoU={macro_iou:.4f} | n_frames={eval_count} | p50={p50_ms:.2f} ms | FPS={fps:.2f}")
    print(f"[INFO] Saved {len(saved_overlays)} side-by-side overlays -> {args.overlay_dir}")

    payload = {
        "dataset": "MedOtter/m2caiSeg",
        "dataset_dir": args.dataset_dir,
        "split": args.split,
        "mask_loading_note": "Loaded via PIL.Image.open() to preserve exact uint8 class IDs (0-18) in mode-'P' paletted PNGs.",
        "setting": setting.name,
        "input_size": args.input_size,
        "precision": args.precision,
        "conf_threshold": args.conf_threshold,
        "frames_evaluated": eval_count,
        "overlapping_classes_count": len(overlap_cids),
        "macro_dice": round(macro_dice, 4),
        "macro_iou": round(macro_iou, 4),
        "p50_latency_ms": round(p50_ms, 2),
        "mean_latency_ms": round(mean_ms, 2),
        "effective_fps": round(fps, 2),
        "per_class": per_class,
        "saved_overlays": saved_overlays,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[INFO] Saved JSON report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
