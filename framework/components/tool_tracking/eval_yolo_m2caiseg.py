#!/usr/bin/env python3
"""Evaluate V8YOLOToolTracker (`best.pt`) across all 245 frames of m2caiSeg/train.

Generates ground-truth instrument bounding boxes and distal tips directly from
the paletted mode-'P' PNG masks (loaded via PIL to preserve integer class IDs 0..18).
Saves:
  - All 245 tip-marked images -> /additional_storage/storage2/gaurav/ijcai2027_results/qualitative/yolo_m2caiseg_train_tips/
  - Full JSON report          -> /additional_storage/storage2/gaurav/ijcai2027_results/tables/t05_yolo_m2caiseg_train_eval.json
  - Detailed Markdown report  -> /additional_storage/storage2/gaurav/ijcai2027_results/tables/t05_yolo_m2caiseg_train_report.md
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.tool_tracking.tool_tracker import (
    DEFAULT_YOLO_WEIGHTS,
    V8YOLOToolTracker,
)
from tracking_math import get_tip_and_angle

# m2caiSeg instrument class IDs (from class_mapping.json) -> canonical names
M2CAISEG_TOOL_ID_TO_NAME: Dict[int, str] = {
    1: "Grasper",
    2: "Bipolar",
    3: "L-Hook",
    4: "Scissors",
    5: "Clipper",
    6: "Irrigator",
    7: "Specimen Bag",
}


def compute_iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return float(inter / union) if union > 0.0 else 0.0


def extract_gt_instruments(raw_mask: np.ndarray, min_area_px: int = 150) -> List[dict]:
    """Extract GT bboxes and distal tips from connected components of tool masks."""
    h, w = raw_mask.shape[:2]
    gt_items: List[dict] = []
    for cid, cname in M2CAISEG_TOOL_ID_TO_NAME.items():
        bin_m = (raw_mask == cid).astype(np.uint8)
        if int(bin_m.sum()) < min_area_px:
            continue
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            bbox = (float(x), float(y), float(x + bw), float(y + bh))
            comp_mask = (labels == lbl).astype(np.uint8)
            tip_res = get_tip_and_angle(comp_mask)
            if tip_res is not None:
                tip_xy = (float(tip_res[0]), float(tip_res[1]))
                tip_src = "get_tip_and_angle"
            else:
                tip_xy = V8YOLOToolTracker.bbox_to_tip(bbox, (w, h))
                tip_src = "bbox_to_tip_fallback"
            gt_items.append({
                "class_id": cid,
                "tool_class": cname,
                "bbox": bbox,
                "tip_xy": tip_xy,
                "area_px": area,
                "tip_source": tip_src,
            })
    return gt_items


def greedy_match(
    gts: List[dict],
    preds: List[dict],
    iou_thresh: float = 0.50,
    class_aware: bool = True,
) -> Tuple[List[Tuple[int, int, float, float]], List[int], List[int]]:
    """Greedy IoU matching returning (matches[(gi, pi, iou, tip_err)], unmatched_gts, unmatched_preds)."""
    pairs = []
    for gi, g in enumerate(gts):
        for pi, p in enumerate(preds):
            if class_aware and g["tool_class"] != p["tool_class"]:
                continue
            iou = compute_iou(g["bbox"], p["bbox"])
            if iou >= iou_thresh:
                err = float(np.hypot(g["tip_xy"][0] - p["tip_xy"][0], g["tip_xy"][1] - p["tip_xy"][1]))
                pairs.append((iou, gi, pi, err))
    pairs.sort(key=lambda x: x[0], reverse=True)
    used_g, used_p = set(), set()
    matches = []
    for iou, gi, pi, err in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi, iou, err))
    unmatched_g = [i for i in range(len(gts)) if i not in used_g]
    unmatched_p = [i for i in range(len(preds)) if i not in used_p]
    return matches, unmatched_g, unmatched_p


def draw_tip_overlay(
    frame_bgr: np.ndarray,
    gts: List[dict],
    preds: List[dict],
    matches: List[Tuple[int, int, float, float]],
    stem: str,
    split: str = "train",
    tip_mode: str = "centroid",
) -> np.ndarray:
    """Draw GT boxes/tips (green), YOLO boxes/class/centroid (orange+red crosshair), and match lines."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # Draw GT (green)
    for g in gts:
        x1, y1, x2, y2 = [int(round(v)) for v in g["bbox"]]
        tx, ty = int(round(g["tip_xy"][0])), int(round(g["tip_xy"][1]))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 1)
        cv2.circle(vis, (tx, ty), 5, (0, 255, 0), -1)
        cv2.circle(vis, (tx, ty), 6, (0, 60, 0), 1)
        cv2.putText(vis, f"GT:{g['tool_class']}", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)

    # Draw YOLO predictions (orange box, class label, marked centroid crosshair)
    for p in preds:
        x1, y1, x2, y2 = [int(round(v)) for v in p["bbox"]]
        tx, ty = int(round(p["tip_xy"][0])), int(round(p["tip_xy"][1]))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 140, 255), 2)
        # Crosshair + bright filled circle for marked centroid / tip
        cv2.drawMarker(vis, (tx, ty), (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)
        cv2.circle(vis, (tx, ty), 5, (0, 0, 255), -1)
        cv2.circle(vis, (tx, ty), 6, (255, 255, 255), 1)
        cv2.putText(
            vis,
            f"YOLO:{p['tool_class']} {p['confidence']:.2f}",
            (x1, min(h - 6, y2 + 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 180, 255),
            1,
            cv2.LINE_AA,
        )

    # Draw white connector lines for matched pairs
    errs = []
    for gi, pi, _iou, err in matches:
        gx, gy = int(round(gts[gi]["tip_xy"][0])), int(round(gts[gi]["tip_xy"][1]))
        px, py = int(round(preds[pi]["tip_xy"][0])), int(round(preds[pi]["tip_xy"][1]))
        cv2.line(vis, (gx, gy), (px, py), (255, 255, 255), 1, cv2.LINE_AA)
        mx, my = (gx + px) // 2, (gy + py) // 2
        cv2.putText(vis, f"{err:.0f}px", (mx + 4, my - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
        errs.append(err)

    mean_err_str = f"{float(np.mean(errs)):.1f}px" if errs else "n/a"
    banner = np.full((32, w, 3), 24, dtype=np.uint8)
    txt = f"m2caiSeg/{split} {stem} ({tip_mode}) | GT={len(gts)} YOLO={len(preds)} Match={len(matches)} | MeanTipErr={mean_err_str}"
    cv2.putText(banner, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([banner, vis])


def summarize_metrics(tp: int, fp: int, fn: int, ious: List[float], errs: List[float]) -> dict:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "gt_count": tp + fn,
        "pred_count": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_bbox_iou": round(float(np.mean(ious)), 4) if ious else None,
        "mean_tip_err_px": round(float(np.mean(errs)), 2) if errs else None,
        "median_tip_err_px": round(float(np.median(errs)), 2) if errs else None,
        "pck_25px": round(float(np.mean(np.array(errs) <= 25.0)), 4) if errs else None,
        "pck_50px": round(float(np.mean(np.array(errs) <= 50.0)), 4) if errs else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate V8YOLOToolTracker on m2caiSeg/train.")
    parser.add_argument("--dataset-dir", default="/additional_storage/storage2/gaurav/datasets/m2caiSeg")
    parser.add_argument("--split", default="train")
    parser.add_argument("--tip-mode", default="centroid", choices=["centroid", "corner"])
    parser.add_argument("--weights", default=DEFAULT_YOLO_WEIGHTS)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--iou-thresh", type=float, default=0.50)
    parser.add_argument("--min-area-px", type=int, default=150)
    parser.add_argument(
        "--out-dir-imgs",
        default=os.path.join(RESULTS_ROOT, "qualitative", "yolo_m2caiseg_train_tips"),
    )
    parser.add_argument(
        "--out-json",
        default=os.path.join(RESULTS_ROOT, "tables", "t05_yolo_m2caiseg_train_eval.json"),
    )
    parser.add_argument(
        "--out-md",
        default=os.path.join(RESULTS_ROOT, "tables", "t05_yolo_m2caiseg_train_report.md"),
    )
    args = parser.parse_args()

    img_dir = os.path.join(args.dataset_dir, args.split, "images")
    msk_dir = os.path.join(args.dataset_dir, args.split, "masks")
    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg"))) + sorted(glob.glob(os.path.join(img_dir, "*.png")))
    if not img_paths:
        raise FileNotFoundError(f"No images found under {img_dir}")

    os.makedirs(args.out_dir_imgs, exist_ok=True)
    tracker = V8YOLOToolTracker(weights_path=args.weights, conf_threshold=args.conf_threshold)
    if not tracker._use_real_yolo:
        raise RuntimeError(f"Failed to load YOLO weights from {args.weights}")

    yolo_names = {int(k): str(v) for k, v in tracker._yolo.names.items()}
    print(f"[INFO] Loaded YOLO weights: {args.weights} | classes={yolo_names}")
    print(f"[INFO] Evaluating {len(img_paths)} frames from {args.split} split...")

    # Warmup
    first_img = cv2.imread(img_paths[0], cv2.IMREAD_COLOR)
    if first_img is not None:
        tracker.predict_frame(first_img)

    per_class_stats: Dict[str, dict] = {
        cname: {"tp": 0, "fp": 0, "fn": 0, "ious": [], "errs": []}
        for cname in M2CAISEG_TOOL_ID_TO_NAME.values()
    }
    ca_tp = ca_fp = ca_fn = 0
    ca_ious: List[float] = []
    ca_errs: List[float] = []
    ag_tp = ag_fp = ag_fn = 0
    ag_ious: List[float] = []
    ag_errs: List[float] = []

    empty_frames = 0
    empty_frame_fps = 0
    latencies_ms: List[float] = []
    per_frame_records = []

    # Tip-in-box containment & area-ratio diagnostics
    box_inside_same_gt = 0
    box_inside_any_gt = 0
    gt_tip_strict_inside = 0
    gt_tip_within_10px = 0
    area_ratios: List[float] = []
    centroid_errs_cont: List[float] = []
    corner_errs_cont: List[float] = []
    total_gt_tools = 0
    total_pred_tools = 0
    gt_hit_same = 0
    gt_hit_any = 0

    for img_path in img_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        msk_path = os.path.join(msk_dir, f"{stem}.png")
        if not os.path.isfile(msk_path):
            continue
        frame_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            continue
        raw_mask = np.array(Image.open(msk_path), dtype=np.uint8)
        if raw_mask.shape[:2] != frame_bgr.shape[:2]:
            raw_mask = cv2.resize(raw_mask, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

        gts = extract_gt_instruments(raw_mask, min_area_px=args.min_area_px)

        # Clear Kalman track state between independent frames
        tracker._tracks.clear()
        t0 = time.perf_counter()
        track_states = tracker.predict_frame(frame_bgr)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        preds = []
        for ts in track_states:
            if ts.bbox is None:
                continue
            bx1, by1, bx2, by2 = ts.bbox
            centroid_xy = (0.5 * (bx1 + bx2), 0.5 * (by1 + by2))
            corner_xy = tuple(ts.tip_xy)
            tip_xy = centroid_xy if args.tip_mode == "centroid" else corner_xy
            preds.append({
                "tool_class": ts.tool_class,
                "bbox": (bx1, by1, bx2, by2),
                "tip_xy": tip_xy,
                "centroid_xy": centroid_xy,
                "corner_xy": corner_xy,
                "confidence": float(ts.confidence),
            })

        total_gt_tools += len(gts)
        total_pred_tools += len(preds)

        # Containment & GT-tip-inside-YOLO-box analysis
        hit_same_set = set()
        hit_any_set = set()
        for p in preds:
            px1, py1, px2, py2 = p["bbox"]
            p_area = max((px2 - px1) * (py2 - py1), 1.0)
            best_s_gi, best_s_ov = None, 0.0
            best_a_gi, best_a_ov = None, 0.0
            for gi, g in enumerate(gts):
                gx1, gy1, gx2, gy2 = g["bbox"]
                ix = max(0.0, min(px2, gx2) - max(px1, gx1))
                iy = max(0.0, min(py2, gy2) - max(py1, gy1))
                ov = (ix * iy) / p_area
                if ov > best_a_ov:
                    best_a_ov = ov
                    best_a_gi = gi
                if g["tool_class"] == p["tool_class"] and ov > best_s_ov:
                    best_s_ov = ov
                    best_s_gi = gi
            if best_a_ov >= 0.50:
                box_inside_any_gt += 1
                hit_any_set.add(best_a_gi)
            if best_s_ov >= 0.50 and best_s_gi is not None:
                box_inside_same_gt += 1
                hit_same_set.add(best_s_gi)
                g = gts[best_s_gi]
                gtx, gty = g["tip_xy"]
                if px1 <= gtx <= px2 and py1 <= gty <= py2:
                    gt_tip_strict_inside += 1
                if (px1 - 10.0) <= gtx <= (px2 + 10.0) and (py1 - 10.0) <= gty <= (py2 + 10.0):
                    gt_tip_within_10px += 1
                gx1, gy1, gx2, gy2 = g["bbox"]
                g_area = max((gx2 - gx1) * (gy2 - gy1), 1.0)
                area_ratios.append(p_area / g_area)
                centroid_errs_cont.append(float(np.hypot(gtx - p["centroid_xy"][0], gty - p["centroid_xy"][1])))
                corner_errs_cont.append(float(np.hypot(gtx - p["corner_xy"][0], gty - p["corner_xy"][1])))
        gt_hit_same += len(hit_same_set)
        gt_hit_any += len(hit_any_set)

        if not gts:
            empty_frames += 1
            empty_frame_fps += len(preds)

        # Class-aware matching (IoU >= thresh)
        matches_ca, un_g_ca, un_p_ca = greedy_match(gts, preds, iou_thresh=args.iou_thresh, class_aware=True)
        ca_tp += len(matches_ca)
        ca_fn += len(un_g_ca)
        ca_fp += len(un_p_ca)
        for gi, pi, iou, err in matches_ca:
            cname = gts[gi]["tool_class"]
            per_class_stats[cname]["tp"] += 1
            per_class_stats[cname]["ious"].append(iou)
            per_class_stats[cname]["errs"].append(err)
            ca_ious.append(iou)
            ca_errs.append(err)
        for gi in un_g_ca:
            per_class_stats[gts[gi]["tool_class"]]["fn"] += 1
        for pi in un_p_ca:
            cname = preds[pi]["tool_class"]
            if cname in per_class_stats:
                per_class_stats[cname]["fp"] += 1

        # Class-agnostic matching
        matches_ag, un_g_ag, un_p_ag = greedy_match(gts, preds, iou_thresh=args.iou_thresh, class_aware=False)
        ag_tp += len(matches_ag)
        ag_fn += len(un_g_ag)
        ag_fp += len(un_p_ag)
        for _, _, iou, err in matches_ag:
            ag_ious.append(iou)
            ag_errs.append(err)

        # Save tip-marked image for every frame (showing best.pt bbox, class name, and marked centroid)
        vis = draw_tip_overlay(frame_bgr, gts, preds, matches_ca, stem, split=args.split, tip_mode=args.tip_mode)
        cv2.imwrite(os.path.join(args.out_dir_imgs, f"{stem}_tips.png"), vis)

        per_frame_records.append({
            "frame_id": stem,
            "gt_count": len(gts),
            "pred_count": len(preds),
            "tp_class_aware": len(matches_ca),
            "tp_class_agnostic": len(matches_ag),
            "latency_ms": round(lat_ms, 2),
        })

    per_class_summary = {
        cname: summarize_metrics(st["tp"], st["fp"], st["fn"], st["ious"], st["errs"])
        for cname, st in per_class_stats.items()
    }
    overall_ca = summarize_metrics(ca_tp, ca_fp, ca_fn, ca_ious, ca_errs)
    overall_ag = summarize_metrics(ag_tp, ag_fp, ag_fn, ag_ious, ag_errs)
    p50_ms = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    containment = {
        "total_gt_tools": total_gt_tools,
        "total_yolo_preds": total_pred_tools,
        "yolo_box_inside_same_class_gt_pct": round(100.0 * box_inside_same_gt / max(total_pred_tools, 1), 2),
        "yolo_box_inside_any_class_gt_pct": round(100.0 * box_inside_any_gt / max(total_pred_tools, 1), 2),
        "gt_tools_hit_same_class_pct": round(100.0 * gt_hit_same / max(total_gt_tools, 1), 2),
        "gt_tools_hit_any_class_pct": round(100.0 * gt_hit_any / max(total_gt_tools, 1), 2),
        "matched_same_class_count": box_inside_same_gt,
        "gt_tip_strictly_inside_yolo_box": gt_tip_strict_inside,
        "gt_tip_strictly_inside_yolo_box_pct": round(100.0 * gt_tip_strict_inside / max(box_inside_same_gt, 1), 2),
        "gt_tip_within_10px_of_yolo_box": gt_tip_within_10px,
        "gt_tip_within_10px_of_yolo_box_pct": round(100.0 * gt_tip_within_10px / max(box_inside_same_gt, 1), 2),
        "median_box_area_ratio_yolo_over_gt": round(float(np.median(area_ratios)), 3) if area_ratios else None,
        "mean_box_area_ratio_yolo_over_gt": round(float(np.mean(area_ratios)), 3) if area_ratios else None,
        "centroid_tip_err_median_px": round(float(np.median(centroid_errs_cont)), 2) if centroid_errs_cont else None,
        "centroid_tip_err_mean_px": round(float(np.mean(centroid_errs_cont)), 2) if centroid_errs_cont else None,
        "centroid_pck_25px": round(float(np.mean(np.array(centroid_errs_cont) <= 25.0)), 4) if centroid_errs_cont else None,
        "centroid_pck_50px": round(float(np.mean(np.array(centroid_errs_cont) <= 50.0)), 4) if centroid_errs_cont else None,
        "corner_tip_err_median_px": round(float(np.median(corner_errs_cont)), 2) if corner_errs_cont else None,
        "corner_tip_err_mean_px": round(float(np.mean(corner_errs_cont)), 2) if corner_errs_cont else None,
        "corner_pck_25px": round(float(np.mean(np.array(corner_errs_cont) <= 25.0)), 4) if corner_errs_cont else None,
        "corner_pck_50px": round(float(np.mean(np.array(corner_errs_cont) <= 50.0)), 4) if corner_errs_cont else None,
    }

    payload = {
        "dataset": "MedOtter/m2caiSeg",
        "split": args.split,
        "tip_mode": args.tip_mode,
        "weights": args.weights,
        "yolo_model_names": yolo_names,
        "conf_threshold": args.conf_threshold,
        "iou_threshold": args.iou_thresh,
        "min_gt_area_px": args.min_area_px,
        "frames_evaluated": len(per_frame_records),
        "empty_gt_frames": empty_frames,
        "empty_frame_false_positives": empty_frame_fps,
        "latency": {
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(p50_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "effective_fps": round(fps, 2),
        },
        "tip_in_box_containment": containment,
        "overall_class_aware": overall_ca,
        "overall_class_agnostic": overall_ag,
        "per_class_class_aware": per_class_summary,
        "saved_images_dir": args.out_dir_imgs,
        "saved_images_count": len(per_frame_records),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Write detailed Markdown report
    lines = [
        f"# T05 YOLO Tool Detection & Tip Tracking Report (`m2caiSeg/{args.split}`, tip_mode=`{args.tip_mode}`)",
        "",
        f"- **Dataset:** `MedOtter/m2caiSeg` (`{args.split}` split, **{len(per_frame_records)} frames**)",
        f"- **YOLO Weights:** `{args.weights}` (`conf={args.conf_threshold}`, `IoU>={args.iou_thresh}`, `tip_mode={args.tip_mode}`)",
        f"- **YOLO Classes:** `{yolo_names}`",
        "- **GT Generation:** Connected components (`area >= 150 px`) extracted from mode-`'P'` `m2caiSeg` masks via `PIL.Image.open()`; GT distal tip via `tracking_math.get_tip_and_angle(comp_mask)` (with `bbox_to_tip` fallback).",
        f"- **Tip-Marked Images Saved:** `{len(per_frame_records)}` PNGs in `{args.out_dir_imgs}`",
        f"- **Inference Speed:** `p50 = {p50_ms:.2f} ms`, `p95 = {p95_ms:.2f} ms`, `mean = {mean_ms:.2f} ms` (**`{fps:.2f} FPS`**)",
        "",
        "## What `best.pt` Is Actually Doing (Tip-in-Box Containment Analysis)",
        "",
        f"- **YOLO box >=50% inside SAME-class GT instrument:** `{box_inside_same_gt}/{total_pred_tools}` (**`{containment['yolo_box_inside_same_class_gt_pct']}%`** precision) | GT hit: `{gt_hit_same}/{total_gt_tools}` (**`{containment['gt_tools_hit_same_class_pct']}%`** recall)",
        f"- **YOLO box >=50% inside ANY-class GT instrument:** `{box_inside_any_gt}/{total_pred_tools}` (**`{containment['yolo_box_inside_any_class_gt_pct']}%`** precision) | GT hit: `{gt_hit_any}/{total_gt_tools}` (**`{containment['gt_tools_hit_any_class_pct']}%`** recall)",
        f"- **GT distal tip STRICTLY INSIDE `best.pt`'s bounding box:** `{gt_tip_strict_inside}/{box_inside_same_gt}` (**`{containment['gt_tip_strictly_inside_yolo_box_pct']}%`**)",
        f"- **GT distal tip within 10 px of `best.pt`'s bounding box:** `{gt_tip_within_10px}/{box_inside_same_gt}` (**`{containment['gt_tip_within_10px_of_yolo_box_pct']}%`**)",
        f"- **Box Area Ratio (`YOLO / GT shaft box`):** median **`{containment['median_box_area_ratio_yolo_over_gt']}`** (mean `{containment['mean_box_area_ratio_yolo_over_gt']}`)",
        f"- **Centroid vs. Corner Tip Error (on `{box_inside_same_gt}` contained same-class tools):**",
        f"  - **Box Centroid:** median **`{containment['centroid_tip_err_median_px']} px`**, mean `{containment['centroid_tip_err_mean_px']} px`, PCK@25=`{containment['centroid_pck_25px']}`, PCK@50=`{containment['centroid_pck_50px']}`",
        f"  - **Corner (`bbox_to_tip`):** median **`{containment['corner_tip_err_median_px']} px`**, mean `{containment['corner_tip_err_mean_px']} px`, PCK@25=`{containment['corner_pck_25px']}`, PCK@50=`{containment['corner_pck_50px']}`",
        "",
        "## Overall Summary (`IoU >= 0.50`)",
        "",
        "| Mode | GT | Pred | TP | FP | FN | Precision | Recall | F1 | Mean IoU | Mean Tip Err | Median Tip Err | PCK@25px | PCK@50px |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, d in [("Class-Aware", overall_ca), ("Class-Agnostic", overall_ag)]:
        lines.append(
            f"| **{label}** | {d['gt_count']} | {d['pred_count']} | {d['tp']} | {d['fp']} | {d['fn']} | "
            f"{d['precision']:.4f} | {d['recall']:.4f} | **{d['f1']:.4f}** | "
            f"{d['mean_bbox_iou']} | {d['mean_tip_err_px']} px | {d['median_tip_err_px']} px | "
            f"{d['pck_25px']} | {d['pck_50px']} |"
        )
    lines += [
        "",
        f"- **Empty-GT Frames (`0` tools in classes `1..7`):** `{empty_frames}` frames, `{empty_frame_fps}` false-positive detections.",
        "",
        "## Per-Class Results (Class-Aware, `IoU >= 0.50`)",
        "",
        "| Class | GT | Pred | TP | FP | FN | Precision | Recall | F1 | Mean IoU | Mean Tip Err | Median Tip Err | PCK@25px | PCK@50px |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname, d in per_class_summary.items():
        lines.append(
            f"| `{cname}` | {d['gt_count']} | {d['pred_count']} | {d['tp']} | {d['fp']} | {d['fn']} | "
            f"{d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | "
            f"{d['mean_bbox_iou']} | {d['mean_tip_err_px']} | {d['median_tip_err_px']} | "
            f"{d['pck_25px']} | {d['pck_50px']} |"
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\n[INFO] Saved JSON -> {args.out_json}")
    print(f"[INFO] Saved MD   -> {args.out_md}")
    print(f"[INFO] Saved {len(per_frame_records)} tip-marked PNGs -> {args.out_dir_imgs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
