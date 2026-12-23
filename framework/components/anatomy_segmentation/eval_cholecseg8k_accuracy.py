#!/usr/bin/env python3
"""Evaluate Mask2Former (`AnatomySegmenter`) pixel-level accuracy on CholecSeg8k.

Uses the verified decimal watershed mask mapping from:
  /additional_storage/storage2/gaurav/datasets/choleseg8k/README.md

Computes per-class Dice, IoU, Precision, Recall, mean present-frame Dice,
detection rate when present, macro Dice/IoU, latency (p50/FPS), and saves
side-by-side visual comparisons (Raw | Ground Truth | Mask2Former Prediction).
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.segmentation import (
    CHOLECSEG8K_CLASSES,
    AnatomySegmenter,
    SegmentationSetting,
)

# Verified decimal watershed pixel values -> canonical CholecSeg8k class ID (0..12)
WATERSHED_TO_CLASS_ID: Dict[int, int] = {
    50: 0,   # Black Background
    255: 0,  # White border -> Background
    0: 0,    # Rare unlabeled border pixel -> Background
    11: 1,   # Abdominal Wall
    21: 2,   # Liver
    13: 3,   # Gastrointestinal Tract
    12: 4,   # Fat
    31: 5,   # Grasper
    23: 6,   # Connective Tissue
    24: 7,   # Blood
    25: 8,   # Cystic Duct
    32: 9,   # L-Hook Electrocautery
    22: 10,  # Gallbladder
    33: 11,  # Hepatic Vein
    5: 12,   # Liver Ligament
}

# Official CholecSeg8k color_mask palette in OpenCV BGR order
CLASS_ID_TO_BGR: Dict[int, tuple[int, int, int]] = {
    0: (127, 127, 127),
    1: (140, 140, 210),
    2: (114, 114, 255),
    3: (156, 70, 231),
    4: (75, 183, 186),
    5: (0, 255, 170),
    6: (0, 85, 255),
    7: (0, 0, 255),
    8: (0, 255, 255),
    9: (184, 255, 169),
    10: (165, 160, 255),
    11: (128, 50, 0),
    12: (0, 74, 111),
}


def load_class_map(watershed_path: str) -> np.ndarray:
    """Load *_endo_watershed_mask.png and return uint8 (H, W) array in 0..12."""
    ws = cv2.imread(watershed_path, cv2.IMREAD_UNCHANGED)
    if ws is None:
        raise FileNotFoundError(f"Could not read watershed mask: {watershed_path}")
    gray = ws[:, :, 0] if ws.ndim == 3 else ws
    out = np.zeros_like(gray, dtype=np.uint8)
    for w_val, cid in WATERSHED_TO_CLASS_ID.items():
        if cid != 0:
            out[gray == w_val] = cid
    return out


def colorize_class_map(class_map: np.ndarray) -> np.ndarray:
    """Render uint8 (H, W) class map into official CholecSeg8k BGR color image."""
    h, w = class_map.shape[:2]
    vis = np.full((h, w, 3), CLASS_ID_TO_BGR[0], dtype=np.uint8)
    for cid, bgr in CLASS_ID_TO_BGR.items():
        if cid == 0:
            continue
        vis[class_map == cid] = bgr
    return vis


def save_side_by_side(
    raw_bgr: np.ndarray,
    gt_map: np.ndarray,
    pred_map: np.ndarray,
    title_text: str,
    out_path: str,
) -> None:
    """Save Raw | Ground Truth | Prediction panel with labels."""
    h, w = raw_bgr.shape[:2]
    gt_vis = colorize_class_map(gt_map)
    pred_vis = colorize_class_map(pred_map)

    panel_h = h + 38
    canvas = np.full((panel_h, w * 3, 3), 24, dtype=np.uint8)
    canvas[38:, :w] = raw_bgr
    canvas[38:, w : 2 * w] = gt_vis
    canvas[38:, 2 * w :] = pred_vis

    cv2.putText(canvas, f"Raw: {title_text}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2)
    cv2.putText(canvas, "Ground Truth (CholecSeg8k)", (w + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2)
    cv2.putText(canvas, "Mask2Former Prediction", (2 * w + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, canvas)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Mask2Former accuracy on CholecSeg8k.")
    parser.add_argument("--dataset-dir", default="/additional_storage/storage2/gaurav/datasets/choleseg8k")
    parser.add_argument("--stride", type=int, default=20, help="Sample every Nth frame across all videos.")
    parser.add_argument("--input-size", type=int, default=299)
    parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--conf-threshold", type=float, default=0.35)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-overlays", type=int, default=6)
    parser.add_argument(
        "--out-json",
        default=os.path.join(RESULTS_ROOT, "tables", "t04_mask2former_cholecseg8k_accuracy.json"),
    )
    parser.add_argument(
        "--overlay-dir",
        default=os.path.join(RESULTS_ROOT, "qualitative", "mask2former_cholecseg8k"),
    )
    args = parser.parse_args()

    ws_files = sorted(glob.glob(os.path.join(args.dataset_dir, "*", "*", "*_endo_watershed_mask.png")))
    if not ws_files:
        raise FileNotFoundError(f"No *_endo_watershed_mask.png files found under {args.dataset_dir}")

    sampled = ws_files[:: max(1, args.stride)]
    print(f"[INFO] Found {len(ws_files)} total frames; evaluating {len(sampled)} frames (stride={args.stride}).")

    # Select evenly spaced overlay indices from distinct frames
    n_ov = min(max(args.save_overlays, 0), len(sampled))
    overlay_indices = set(np.linspace(0, len(sampled) - 1, num=n_ov, dtype=int).tolist()) if n_ov > 0 else set()

    setting = SegmentationSetting(
        name=f"m2f_{args.precision}_{args.input_size}_t{int(round(args.conf_threshold * 100)):03d}",
        backend="mask2former",
        input_size=args.input_size,
        precision=args.precision,
        conf_threshold=args.conf_threshold,
    )
    segmenter = AnatomySegmenter(setting=setting, device=args.device)
    segmenter.load()

    # Warmup on first frame
    first_raw = cv2.imread(sampled[0].replace("_endo_watershed_mask.png", "_endo.png"))
    if first_raw is not None:
        segmenter.segment(first_raw)

    stats: Dict[int, dict] = {
        cid: {"tp": 0, "fp": 0, "fn": 0, "gt_present": 0, "det_present": 0, "present_dices": []}
        for cid in range(1, 13)
    }
    latencies_ms: List[float] = []
    saved_overlays: List[str] = []
    eval_count = 0

    for idx, ws_path in enumerate(sampled):
        raw_path = ws_path.replace("_endo_watershed_mask.png", "_endo.png")
        raw_bgr = cv2.imread(raw_path, cv2.IMREAD_COLOR)
        if raw_bgr is None:
            continue
        gt_map = load_class_map(ws_path)

        t0 = time.perf_counter()
        preds = segmenter.segment(raw_bgr)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)
        eval_count += 1

        # Build pred_by_id & combined pred_map (highest confidence wins overlapping pixels)
        pred_by_id: Dict[int, np.ndarray] = {}
        pred_map = np.zeros_like(gt_map, dtype=np.uint8)
        for p in sorted(preds, key=lambda x: x.confidence):
            m = p.mask.astype(bool)
            pred_by_id[p.class_id] = m
            pred_map[m] = p.class_id

        frame_dices = []
        for cid in range(1, 13):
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
            rel_parts = ws_path.split(os.sep)
            clip_tag = rel_parts[-3] if len(rel_parts) >= 3 else "clip"
            frame_tag = os.path.basename(raw_path).replace("_endo.png", "")
            mean_fd = float(np.mean(frame_dices)) if frame_dices else 0.0
            ov_path = os.path.join(args.overlay_dir, f"{len(saved_overlays)+1:02d}_{clip_tag}_{frame_tag}.png")
            save_side_by_side(raw_bgr, gt_map, pred_map, f"{clip_tag}/{frame_tag} (mean Dice={mean_fd:.2f})", ov_path)
            saved_overlays.append(ov_path)

    per_class = {}
    dice_list, iou_list = [], []
    print("\n=== Mask2Former Accuracy on CholecSeg8k ===")
    print(f"{'ID':>2}  {'Class':24s} {'Dice':>7} {'IoU':>7} {'Prec':>7} {'Rec':>7} {'PresDice':>9} {'DetRate':>8} {'GTFrames':>8}")
    print("-" * 92)
    for cid in range(1, 13):
        cname = CHOLECSEG8K_CLASSES[cid]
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
            "class_id": cid,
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
        print(f"{cid:2d}  {cname:24s} {dice:7.4f} {iou:7.4f} {prec:7.4f} {rec:7.4f} {pd_str:>9} {dr_str:>8} {st['gt_present']:8d}")

    macro_dice = float(np.mean(dice_list)) if dice_list else 0.0
    macro_iou = float(np.mean(iou_list)) if iou_list else 0.0
    p50_ms = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    print("-" * 92)
    print(f"MACRO (present classes={len(dice_list)}): Dice={macro_dice:.4f} | IoU={macro_iou:.4f} | n_frames={eval_count} | p50={p50_ms:.2f} ms | FPS={fps:.2f}")
    print(f"[INFO] Saved {len(saved_overlays)} side-by-side overlays -> {args.overlay_dir}")

    payload = {
        "dataset": "CholecSeg8k",
        "dataset_dir": args.dataset_dir,
        "setting": setting.name,
        "input_size": args.input_size,
        "precision": args.precision,
        "conf_threshold": args.conf_threshold,
        "stride": args.stride,
        "frames_evaluated": eval_count,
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
