#!/usr/bin/env python3
"""Evaluate V8YOLOToolTracker (`best.pt`) on CholecTrack20 Testing split.

Reads per-video JSON annotations (`VIDxx.json`) and corresponding MP4 videos (`VIDxx.mp4`),
handles normalized [x, y, w, h] GT bboxes, computes:
  - Overall Class-Aware & Class-Agnostic detection metrics (IoU >= 0.50)
  - Per-class breakdown across all 7 tool classes
  - Per-video breakdown + ID switches
  - Challenge-stratified recall (smoke, blurred, bleeding, occluded, reflection, stainedlens)
  - Inference speed (p50, p95, mean, FPS) on RTX 5080
  - 16 visual overlays (2 per video) with GT (green) + YOLO box/class/centroid (orange+red)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.tool_tracking.eval_yolo_m2caiseg import (
    compute_iou,
    greedy_match,
    summarize_metrics,
)
from framework.components.tool_tracking.tool_tracker import (
    DEFAULT_YOLO_WEIGHTS,
    V8YOLOToolTracker,
)

CHOLECTRACK20_ID_TO_NAME: Dict[int, str] = {
    0: "Grasper",
    1: "Bipolar",
    2: "L-Hook",
    3: "Scissors",
    4: "Clipper",
    5: "Irrigator",
    6: "Specimen Bag",
}

CHALLENGE_KEYS = ("smoke", "blurred", "bleeding", "occluded", "reflection", "stainedlens", "crowded", "undercoverage")


def draw_ct20_overlay(
    frame_bgr: np.ndarray,
    gts: List[dict],
    preds: List[dict],
    matches: List[Tuple[int, int, float, float]],
    vid_name: str,
    frame_idx: int,
) -> np.ndarray:
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    for g in gts:
        x1, y1, x2, y2 = [int(round(v)) for v in g["bbox"]]
        cx, cy = int(round(g["tip_xy"][0])), int(round(g["tip_xy"][1]))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 210, 0), 2)
        cv2.circle(vis, (cx, cy), 4, (0, 255, 0), -1)
        cv2.putText(vis, f"GT:{g['tool_class']}#{g['track_id']}", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)

    for p in preds:
        x1, y1, x2, y2 = [int(round(v)) for v in p["bbox"]]
        cx, cy = int(round(p["tip_xy"][0])), int(round(p["tip_xy"][1]))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 140, 255), 2)
        cv2.drawMarker(vis, (cx, cy), (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)
        cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(vis, f"YOLO:{p['tool_class']} {p['confidence']:.2f}", (x1, min(h - 6, y2 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 180, 255), 1, cv2.LINE_AA)

    errs = []
    for gi, pi, _iou, err in matches:
        gx, gy = int(round(gts[gi]["tip_xy"][0])), int(round(gts[gi]["tip_xy"][1]))
        px, py = int(round(preds[pi]["tip_xy"][0])), int(round(preds[pi]["tip_xy"][1]))
        cv2.line(vis, (gx, gy), (px, py), (255, 255, 255), 1, cv2.LINE_AA)
        errs.append(err)

    mean_err_str = f"{float(np.mean(errs)):.1f}px" if errs else "n/a"
    banner = np.full((30, w, 3), 24, dtype=np.uint8)
    txt = f"CholecTrack20 {vid_name} f={frame_idx} | GT={len(gts)} YOLO={len(preds)} TP={len(matches)} | MeanCenterErr={mean_err_str}"
    cv2.putText(banner, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([banner, vis])


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate V8YOLOToolTracker on CholecTrack20 Testing split.")
    parser.add_argument("--dataset-dir", default="/additional_storage/storage2/gaurav/datasets/CholecTrack20/Testing")
    parser.add_argument("--weights", default=DEFAULT_YOLO_WEIGHTS)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--iou-thresh", type=float, default=0.50)
    parser.add_argument("--stride", type=int, default=10, help="Sample every Nth annotated frame per video.")
    parser.add_argument("--overlays-per-video", type=int, default=2)
    parser.add_argument(
        "--out-dir-imgs",
        default=os.path.join(RESULTS_ROOT, "qualitative", "yolo_cholectrack20_test_tips"),
    )
    parser.add_argument(
        "--out-json",
        default=os.path.join(RESULTS_ROOT, "tables", "t05_yolo_cholectrack20_test_eval.json"),
    )
    parser.add_argument(
        "--out-md",
        default=os.path.join(RESULTS_ROOT, "tables", "t05_yolo_cholectrack20_test_report.md"),
    )
    args = parser.parse_args()

    vid_dirs = sorted([d for d in glob.glob(os.path.join(args.dataset_dir, "VID*")) if os.path.isdir(d)])
    if not vid_dirs:
        raise FileNotFoundError(f"No VID* directories found under {args.dataset_dir}")

    # Filter to videos whose complete MP4 and JSON exist
    ready_vids = []
    for vd in vid_dirs:
        vname = os.path.basename(vd)
        jp = os.path.join(vd, f"{vname}.json")
        mp = os.path.join(vd, f"{vname}.mp4")
        if os.path.isfile(jp) and os.path.isfile(mp):
            ready_vids.append((vname, jp, mp))
        else:
            print(f"[WARN] Skipping incomplete video {vname} (json={os.path.isfile(jp)}, mp4={os.path.isfile(mp)})")
    if not ready_vids:
        raise RuntimeError("No complete VIDxx.{json,mp4} pairs found.")

    os.makedirs(args.out_dir_imgs, exist_ok=True)
    tracker = V8YOLOToolTracker(weights_path=args.weights, conf_threshold=args.conf_threshold, tip_mode="centroid")
    if not tracker._use_real_yolo:
        raise RuntimeError(f"Failed to load YOLO weights from {args.weights}")

    yolo_names = {int(k): str(v) for k, v in tracker._yolo.names.items()}
    print(f"[INFO] Loaded YOLO: {args.weights} | classes={yolo_names}")
    print(f"[INFO] Evaluating {len(ready_vids)} videos (stride={args.stride}, conf={args.conf_threshold}, iou>={args.iou_thresh}).")

    per_class_stats = {cn: {"tp": 0, "fp": 0, "fn": 0, "ious": [], "errs": []} for cn in CHOLECTRACK20_ID_TO_NAME.values()}
    challenge_stats = {ck: {"gt": 0, "tp": 0} for ck in CHALLENGE_KEYS}
    ca_tp = ca_fp = ca_fn = 0
    ca_ious: List[float] = []
    ca_errs: List[float] = []
    ag_tp = ag_fp = ag_fn = 0
    ag_ious: List[float] = []
    ag_errs: List[float] = []
    latencies_ms: List[float] = []
    per_video_summary = []
    total_frames = 0
    total_id_switches = 0
    saved_overlays = 0

    for vname, jp, mp in ready_vids:
        data = json.load(open(jp, "r", encoding="utf-8"))
        ann_map = data.get("annotations", {})
        frame_keys = sorted(ann_map.keys(), key=lambda x: int(x))
        sampled_keys = frame_keys[:: max(1, args.stride)]

        cap = cv2.VideoCapture(mp)
        if not cap.isOpened():
            print(f"[WARN] Cannot open video {mp}")
            continue
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Reset tracker per video for clean sequential ID tracking
        tracker._tracks.clear()
        tracker._next_id = 1
        last_pred_id_for_gt: Dict[int, int] = {}

        v_tp = v_fp = v_fn = 0
        v_ious: List[float] = []
        v_errs: List[float] = []
        v_id_sw = 0
        v_frames = 0
        ov_indices = set(np.linspace(0, len(sampled_keys) - 1, num=min(args.overlays_per_video, len(sampled_keys)), dtype=int).tolist()) if sampled_keys else set()

        for s_idx, fk in enumerate(sampled_keys):
            f_idx = int(fk)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue
            fh, fw = frame_bgr.shape[:2]

            # Build GT list from normalized [x, y, w, h]
            gts = []
            for obj in ann_map[fk]:
                if int(obj.get("visible", 1)) == 0:
                    continue
                bx, by, bw, bh = obj["tool_bbox"]
                x1, y1 = float(bx * fw), float(by * fh)
                x2, y2 = float((bx + bw) * fw), float((by + bh) * fh)
                cid = int(obj.get("instrument", 0))
                cname = CHOLECTRACK20_ID_TO_NAME.get(cid, "Grasper")
                tid = int(obj.get("intraoperative_track", -1))
                ch_flags = [ck for ck in CHALLENGE_KEYS if int(obj.get(ck, 0)) == 1]
                gts.append({
                    "class_id": cid,
                    "tool_class": cname,
                    "track_id": tid,
                    "bbox": (x1, y1, x2, y2),
                    "tip_xy": (0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                    "challenges": ch_flags,
                })

            t0 = time.perf_counter()
            track_states = tracker.predict_frame(frame_bgr)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(lat_ms)

            # Use only active detections (with bbox) for detection scoring
            preds = []
            for ts in track_states:
                if ts.bbox is None:
                    continue
                bx1, by1, bx2, by2 = ts.bbox
                preds.append({
                    "track_id": ts.track_id,
                    "tool_class": ts.tool_class,
                    "bbox": (bx1, by1, bx2, by2),
                    "tip_xy": (0.5 * (bx1 + bx2), 0.5 * (by1 + by2)),
                    "confidence": float(ts.confidence),
                })

            matches_ca, un_g_ca, un_p_ca = greedy_match(gts, preds, iou_thresh=args.iou_thresh, class_aware=True)
            ca_tp += len(matches_ca)
            ca_fn += len(un_g_ca)
            ca_fp += len(un_p_ca)
            v_tp += len(matches_ca)
            v_fn += len(un_g_ca)
            v_fp += len(un_p_ca)

            matched_g_set = {gi for gi, _, _, _ in matches_ca}
            for gi, g in enumerate(gts):
                for ck in g["challenges"]:
                    challenge_stats[ck]["gt"] += 1
                    if gi in matched_g_set:
                        challenge_stats[ck]["tp"] += 1

            for gi, pi, iou, err in matches_ca:
                cn = gts[gi]["tool_class"]
                per_class_stats[cn]["tp"] += 1
                per_class_stats[cn]["ious"].append(iou)
                per_class_stats[cn]["errs"].append(err)
                ca_ious.append(iou)
                ca_errs.append(err)
                v_ious.append(iou)
                v_errs.append(err)
                gt_tid = gts[gi]["track_id"]
                pr_tid = preds[pi]["track_id"]
                if gt_tid >= 0:
                    if gt_tid in last_pred_id_for_gt and last_pred_id_for_gt[gt_tid] != pr_tid:
                        v_id_sw += 1
                    last_pred_id_for_gt[gt_tid] = pr_tid

            for gi in un_g_ca:
                per_class_stats[gts[gi]["tool_class"]]["fn"] += 1
            for pi in un_p_ca:
                cn = preds[pi]["tool_class"]
                if cn in per_class_stats:
                    per_class_stats[cn]["fp"] += 1

            matches_ag, un_g_ag, un_p_ag = greedy_match(gts, preds, iou_thresh=args.iou_thresh, class_aware=False)
            ag_tp += len(matches_ag)
            ag_fn += len(un_g_ag)
            ag_fp += len(un_p_ag)
            for _, _, iou, err in matches_ag:
                ag_ious.append(iou)
                ag_errs.append(err)

            if s_idx in ov_indices:
                vis = draw_ct20_overlay(frame_bgr, gts, preds, matches_ca, vname, f_idx)
                cv2.imwrite(os.path.join(args.out_dir_imgs, f"{vname}_f{f_idx:06d}.png"), vis)
                saved_overlays += 1

            v_frames += 1
            total_frames += 1

        cap.release()
        total_id_switches += v_id_sw
        vm = summarize_metrics(v_tp, v_fp, v_fn, v_ious, v_errs)
        vm["video"] = vname
        vm["frames_evaluated"] = v_frames
        vm["id_switches"] = v_id_sw
        per_video_summary.append(vm)
        print(f"  [{vname}] frames={v_frames:3d} | F1={vm['f1']:.3f} P={vm['precision']:.3f} R={vm['recall']:.3f} | IoU={vm['mean_bbox_iou']} | CenterErr={vm['median_tip_err_px']}px | IDsw={v_id_sw}", flush=True)

    per_class_summary = {cn: summarize_metrics(st["tp"], st["fp"], st["fn"], st["ious"], st["errs"]) for cn, st in per_class_stats.items()}
    overall_ca = summarize_metrics(ca_tp, ca_fp, ca_fn, ca_ious, ca_errs)
    overall_ag = summarize_metrics(ag_tp, ag_fp, ag_fn, ag_ious, ag_errs)
    challenge_summary = {
        ck: {
            "gt_instances": st["gt"],
            "tp_detected": st["tp"],
            "recall": round(st["tp"] / st["gt"], 4) if st["gt"] > 0 else None,
        }
        for ck, st in challenge_stats.items()
    }
    p50_ms = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    payload = {
        "dataset": "CholecTrack20 (Testing split)",
        "dataset_dir": args.dataset_dir,
        "weights": args.weights,
        "yolo_model_names": yolo_names,
        "tip_mode": "centroid",
        "conf_threshold": args.conf_threshold,
        "iou_threshold": args.iou_thresh,
        "stride": args.stride,
        "videos_evaluated": len(per_video_summary),
        "frames_evaluated": total_frames,
        "total_id_switches": total_id_switches,
        "latency": {
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(p50_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "effective_fps": round(fps, 2),
        },
        "overall_class_aware": overall_ca,
        "overall_class_agnostic": overall_ag,
        "per_class_class_aware": per_class_summary,
        "per_video_summary": per_video_summary,
        "challenge_stratified_recall": challenge_summary,
        "saved_overlays_dir": args.out_dir_imgs,
        "saved_overlays_count": saved_overlays,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# T05 YOLO Tool Detection & Tracking Report (`CholecTrack20` Testing Split)",
        "",
        f"- **Dataset:** `CholecTrack20` Testing (`{len(per_video_summary)}` videos, **`{total_frames}` sampled frames**, `stride={args.stride}`)",
        f"- **YOLO Weights:** `{args.weights}` (`conf={args.conf_threshold}`, `IoU>={args.iou_thresh}`, `tip_mode=centroid`)",
        f"- **YOLO Classes:** `{yolo_names}`",
        f"- **Inference Speed (RTX 5080):** `p50 = {p50_ms:.2f} ms`, `p95 = {p95_ms:.2f} ms`, `mean = {mean_ms:.2f} ms` (**`{fps:.2f} FPS`**)",
        f"- **Total ID Switches (sampled sequential):** `{total_id_switches}`",
        f"- **Saved Overlays:** `{saved_overlays}` PNGs in `{args.out_dir_imgs}`",
        "",
        "## Overall Summary (`IoU >= 0.50`)",
        "",
        "| Mode | GT | Pred | TP | FP | FN | Precision | Recall | F1 | Mean IoU | Mean Center Err | Median Center Err | PCK@25px | PCK@50px |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lbl, d in [("Class-Aware", overall_ca), ("Class-Agnostic", overall_ag)]:
        lines.append(
            f"| **{lbl}** | {d['gt_count']} | {d['pred_count']} | {d['tp']} | {d['fp']} | {d['fn']} | "
            f"{d['precision']:.4f} | {d['recall']:.4f} | **{d['f1']:.4f}** | "
            f"{d['mean_bbox_iou']} | {d['mean_tip_err_px']} px | {d['median_tip_err_px']} px | "
            f"{d['pck_25px']} | {d['pck_50px']} |"
        )
    lines += [
        "",
        "## Per-Class Results (Class-Aware, `IoU >= 0.50`)",
        "",
        "| Class | GT | Pred | TP | FP | FN | Precision | Recall | F1 | Mean IoU | Mean Center Err | Median Center Err | PCK@25px | PCK@50px |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cn, d in per_class_summary.items():
        lines.append(
            f"| `{cn}` | {d['gt_count']} | {d['pred_count']} | {d['tp']} | {d['fp']} | {d['fn']} | "
            f"{d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | "
            f"{d['mean_bbox_iou']} | {d['mean_tip_err_px']} | {d['median_tip_err_px']} | "
            f"{d['pck_25px']} | {d['pck_50px']} |"
        )
    lines += [
        "",
        "## Per-Video Results (Class-Aware, `IoU >= 0.50`)",
        "",
        "| Video | Frames | GT | Pred | TP | FP | FN | Precision | Recall | F1 | Mean IoU | Median Center Err | ID Switches |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for vm in per_video_summary:
        lines.append(
            f"| `{vm['video']}` | {vm['frames_evaluated']} | {vm['gt_count']} | {vm['pred_count']} | {vm['tp']} | {vm['fp']} | {vm['fn']} | "
            f"{vm['precision']:.4f} | {vm['recall']:.4f} | {vm['f1']:.4f} | {vm['mean_bbox_iou']} | {vm['median_tip_err_px']} | {vm['id_switches']} |"
        )
    lines += [
        "",
        "## Challenge-Stratified Recall (Class-Aware, `IoU >= 0.50`)",
        "",
        "| Challenge Tag | GT Instances | Detected (TP) | Recall |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for ck, cs in challenge_summary.items():
        r_str = f"{cs['recall']*100:.1f}%" if cs["recall"] is not None else "n/a"
        lines.append(f"| `{ck}` | {cs['gt_instances']} | {cs['tp_detected']} | {r_str} |")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\n[INFO] Saved JSON -> {args.out_json}")
    print(f"[INFO] Saved MD   -> {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
