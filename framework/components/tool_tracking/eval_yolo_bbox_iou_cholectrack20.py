#!/usr/bin/env python3
"""Dedicated YOLOv8 Bounding-Box IoU & COCO-Style mAP Benchmark on CholecTrack20/Testing.

Evaluates raw bounding boxes from `/home/gaurav/Downloads/best.pt` (`conf=0.25`)
across all 8 unseen `CholecTrack20/Testing` videos (`stride=5`, ~3,060 frames):
  - Class-Aware & Class-Agnostic IoU threshold sweep (`0.50 .. 0.95` step `0.05`)
  - COCO-style 101-point interpolated AP (`mAP@0.50`, `mAP@0.75`, `mAP@0.50:0.95`)
  - Matched-box IoU distribution (`IoU > 0.0` & `IoU >= 0.50`: Mean, Median, p25, p75)
  - All-GT Mean IoU (counting missed GT boxes as `0.0`)
  - Per-class (7 classes) & per-video (8 videos) breakdowns + 3-panel plot.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.tool_tracking.eval_yolo_cholectrack20 import CHOLECTRACK20_ID_TO_NAME
from framework.components.tool_tracking.eval_yolo_m2caiseg import compute_iou
from framework.components.tool_tracking.tool_tracker import DEFAULT_YOLO_WEIGHTS

DATASET_ROOT = "/additional_storage/storage2/gaurav/datasets/CholecTrack20/Testing"
OUT_DIR = os.path.join(RESULTS_ROOT, "yolo_bbox_iou_cholectrack20")
IOU_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]
CLASSES = list(CHOLECTRACK20_ID_TO_NAME.values())


def _norm_tool_name(raw_name: str) -> str:
    k = raw_name.strip().lower()
    if k in ("hook", "l-hook", "l_hook", "l-hook electrocautery"):
        return "L-Hook"
    return raw_name


def _match_frame(
    gts: Sequence[dict],
    preds: Sequence[dict],
    iou_thresh: float,
    class_aware: bool,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    pairs = []
    for gi, g in enumerate(gts):
        for pi, p in enumerate(preds):
            if class_aware and g["tool_class"] != p["tool_class"]:
                continue
            iou = compute_iou(g["bbox"], p["bbox"])
            if iou >= iou_thresh:
                pairs.append((iou, gi, pi))
    pairs.sort(key=lambda x: -x[0])
    used_g, used_p, matches = set(), set(), []
    for iou, gi, pi in pairs:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            matches.append((gi, pi, float(iou)))
    un_g = [gi for gi in range(len(gts)) if gi not in used_g]
    un_p = [pi for pi in range(len(preds)) if pi not in used_p]
    return matches, un_g, un_p


def _coco_ap_from_frames(
    frames_data: Sequence[dict],
    iou_thresh: float,
    class_name: str | None,
) -> Tuple[float, float, float, float, int, int, int]:
    """Compute (AP_101, Prec, Rec, F1, TP, FP, FN) at iou_thresh for one class or class-agnostic."""
    recs_list = []
    total_gt = 0
    for fr in frames_data:
        gts = [g for g in fr["gts"] if class_name is None or g["tool_class"] == class_name]
        preds = [p for p in fr["preds"] if class_name is None or p["tool_class"] == class_name]
        total_gt += len(gts)
        preds_sorted = sorted(preds, key=lambda p: -p["confidence"])
        used_g = set()
        for p in preds_sorted:
            best_iou, best_gi = 0.0, -1
            for gi, g in enumerate(gts):
                if gi in used_g:
                    continue
                iou = compute_iou(g["bbox"], p["bbox"])
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_iou >= iou_thresh and best_gi >= 0:
                used_g.add(best_gi)
                recs_list.append((p["confidence"], 1))
            else:
                recs_list.append((p["confidence"], 0))

    if total_gt == 0 or not recs_list:
        return 0.0, 0.0, 0.0, 0.0, 0, len(recs_list), total_gt

    recs_list.sort(key=lambda x: -x[0])
    tp_cum = np.cumsum([x[1] for x in recs_list], dtype=np.float64)
    fp_cum = np.cumsum([1 - x[1] for x in recs_list], dtype=np.float64)
    tp_tot = int(tp_cum[-1])
    fp_tot = int(fp_cum[-1])
    fn_tot = total_gt - tp_tot

    prec_arr = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    rec_arr = tp_cum / float(total_gt)
    # Monotonic precision envelope + 101-point COCO interpolation
    mrec = np.concatenate(([0.0], rec_arr, [1.0]))
    mpre = np.concatenate(([0.0], prec_arr, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = float(np.mean([np.max(mpre[mrec >= r]) if np.any(mrec >= r) else 0.0 for r in np.linspace(0.0, 1.0, 101)]))

    prec = tp_tot / max(tp_tot + fp_tot, 1)
    rec = tp_tot / max(total_gt, 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(ap, 4), round(prec, 4), round(rec, 4), round(f1, 4), tp_tot, fp_tot, fn_tot


def _iou_dist_stats(ious: Sequence[float]) -> dict:
    if not ious:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0}
    a = np.asarray(ious, dtype=np.float64)
    return {
        "count": int(len(a)),
        "mean": round(float(np.mean(a)), 4),
        "median": round(float(np.median(a)), 4),
        "p25": round(float(np.percentile(a, 25)), 4),
        "p75": round(float(np.percentile(a, 75)), 4),
    }


def plot_results(
    ious_pos: Sequence[float],
    sweep_ca: List[dict],
    sweep_ag: List[dict],
    per_class: Dict[str, dict],
    out_path: str,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.0, 5.5), dpi=150)

    # Panel 1: IoU Histogram (all IoU > 0 matched boxes)
    a = np.asarray(ious_pos, dtype=np.float64)
    ax1.hist(a, bins=25, range=(0.0, 1.0), color="#1F77B4", alpha=0.85, edgecolor="white")
    ax1.axvline(0.50, color="#FF7F0E", linestyle="--", linewidth=1.4, label=f"IoU=0.50 ({100*np.mean(a>=0.5):.1f}%)")
    ax1.axvline(0.75, color="#2CA02C", linestyle="--", linewidth=1.4, label=f"IoU=0.75 ({100*np.mean(a>=0.75):.1f}%)")
    ax1.axvline(float(np.median(a)), color="black", linestyle="-", linewidth=1.4, label=f"Median={np.median(a):.3f}")
    ax1.set_xlabel("Bounding-Box IoU")
    ax1.set_ylabel("Matched Box Count")
    ax1.set_title("Matched BBox IoU Distribution (IoU > 0)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 2: Precision / Recall / F1 / mAP vs IoU Threshold
    ts = [r["iou_thresh"] for r in sweep_ca]
    ax2.plot(ts, [r["precision"] for r in sweep_ca], marker="o", label="Precision (CA)", color="#1F77B4")
    ax2.plot(ts, [r["recall"] for r in sweep_ca], marker="s", label="Recall (CA)", color="#FF7F0E")
    ax2.plot(ts, [r["f1"] for r in sweep_ca], marker="^", label="F1 (CA)", color="#2CA02C")
    ax2.plot(ts, [r["map"] for r in sweep_ca], marker="D", label="mAP (CA)", color="#D62728")
    ax2.plot(ts, [r["ap"] for r in sweep_ag], marker="x", linestyle="--", label="AP (Class-Agnostic)", color="#9467BD")
    ax2.set_xlabel("IoU Threshold")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.02)
    ax2.set_title("IoU Threshold Sweep (0.50 to 0.95)", fontweight="bold")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.8)

    # Panel 3: Per-Class Mean IoU@0.50 & AP@0.50 / AP@0.75
    x = np.arange(len(CLASSES))
    w = 0.26
    miou = [per_class[c]["iou_ge050"]["mean"] for c in CLASSES]
    ap50 = [per_class[c]["ap_50"] for c in CLASSES]
    ap75 = [per_class[c]["ap_75"] for c in CLASSES]
    ax3.bar(x - w, miou, width=w, label="Mean IoU (>=0.50)", color="#1F77B4")
    ax3.bar(x, ap50, width=w, label="AP@0.50", color="#2CA02C")
    ax3.bar(x + w, ap75, width=w, label="AP@0.75", color="#FF7F0E")
    ax3.set_xticks(x)
    ax3.set_xticklabels(CLASSES, rotation=24, ha="right", fontsize=8.5)
    ax3.set_ylabel("Score")
    ax3.set_ylim(0, 1.05)
    ax3.set_title("Per-Class BBox IoU & AP (CholecTrack20/Testing)", fontweight="bold")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8)

    fig.suptitle("YOLOv8 (best.pt) Bounding-Box IoU & mAP Evaluation on CholecTrack20/Testing", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    model = YOLO(DEFAULT_YOLO_WEIGHTS)
    yolo_names = getattr(model, "names", {})

    vid_dirs = sorted([d for d in glob.glob(os.path.join(DATASET_ROOT, "VID*")) if os.path.isdir(d)])
    frames_data: List[dict] = []
    per_video_raw: Dict[str, List[dict]] = {}
    lats_ms: List[float] = []

    for vdir in vid_dirs:
        vname = os.path.basename(vdir)
        jp = os.path.join(vdir, f"{vname}.json")
        mp = os.path.join(vdir, f"{vname}.mp4")
        if not (os.path.isfile(jp) and os.path.isfile(mp)):
            continue
        ann_map = json.load(open(jp, "r", encoding="utf-8")).get("annotations", {})
        sampled_keys = sorted(ann_map.keys(), key=lambda x: int(x))[::5]
        cap = cv2.VideoCapture(mp)
        v_list: List[dict] = []

        for fk in sampled_keys:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fk))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            fh, fw = bgr.shape[:2]
            gts = []
            for obj in ann_map[fk]:
                if int(obj.get("visible", 1)) == 0:
                    continue
                bx, by, bw, bh = obj["tool_bbox"]
                cid = int(obj.get("instrument", 0))
                gts.append({
                    "tool_class": CHOLECTRACK20_ID_TO_NAME.get(cid, "Grasper"),
                    "bbox": (float(bx * fw), float(by * fh), float((bx + bw) * fw), float((by + bh) * fh)),
                })

            tf0 = time.perf_counter()
            res = model.predict(bgr, conf=0.25, verbose=False)
            lats_ms.append((time.perf_counter() - tf0) * 1000.0)

            preds = []
            for r in res:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    xyxy = box.xyxy[0].cpu().numpy().tolist()
                    cid = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    rname = str(yolo_names.get(cid, "L-Hook")) if isinstance(yolo_names, dict) else "L-Hook"
                    preds.append({
                        "tool_class": _norm_tool_name(rname),
                        "bbox": tuple(float(v) for v in xyxy),
                        "confidence": conf,
                    })
            rec = {"gts": gts, "preds": preds}
            frames_data.append(rec)
            v_list.append(rec)
        cap.release()
        per_video_raw[vname] = v_list
        print(f"  {vname}: {len(v_list)} frames", flush=True)

    # IoU distribution (class-aware & class-agnostic)
    ious_ca_pos, ious_ca_allgt = [], []
    ious_ag_pos, ious_ag_allgt = [], []
    for fr in frames_data:
        m_ca, un_g_ca, _ = _match_frame(fr["gts"], fr["preds"], iou_thresh=1e-6, class_aware=True)
        ious_ca_pos.extend([iou for _, _, iou in m_ca])
        ious_ca_allgt.extend([iou for _, _, iou in m_ca] + [0.0] * len(un_g_ca))

        m_ag, un_g_ag, _ = _match_frame(fr["gts"], fr["preds"], iou_thresh=1e-6, class_aware=False)
        ious_ag_pos.extend([iou for _, _, iou in m_ag])
        ious_ag_allgt.extend([iou for _, _, iou in m_ag] + [0.0] * len(un_g_ag))

    # Threshold sweep + COCO mAP
    sweep_ca, sweep_ag = [], []
    for thr in IOU_THRESHOLDS:
        class_aps = []
        tp_sum = fp_sum = fn_sum = 0
        for cn in CLASSES:
            ap, _, _, _, tp, fp, fn = _coco_ap_from_frames(frames_data, thr, cn)
            class_aps.append(ap)
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn
        prec = tp_sum / max(tp_sum + fp_sum, 1)
        rec = tp_sum / max(tp_sum + fn_sum, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        sweep_ca.append({
            "iou_thresh": thr,
            "map": round(float(np.mean(class_aps)), 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp_sum,
            "fp": fp_sum,
            "fn": fn_sum,
        })
        ap_ag, p_ag, r_ag, f1_ag, tp_ag, fp_ag, fn_ag = _coco_ap_from_frames(frames_data, thr, None)
        sweep_ag.append({
            "iou_thresh": thr,
            "ap": ap_ag,
            "precision": p_ag,
            "recall": r_ag,
            "f1": f1_ag,
            "tp": tp_ag,
            "fp": fp_ag,
            "fn": fn_ag,
        })

    # Per-class metrics
    per_class: Dict[str, dict] = {}
    for cn in CLASSES:
        c_pos, c_50, c_all = [], [], []
        for fr in frames_data:
            cg = [g for g in fr["gts"] if g["tool_class"] == cn]
            cp = [p for p in fr["preds"] if p["tool_class"] == cn]
            m, un_g, _ = _match_frame(cg, cp, iou_thresh=1e-6, class_aware=False)
            c_pos.extend([iou for _, _, iou in m])
            c_50.extend([iou for _, _, iou in m if iou >= 0.50])
            c_all.extend([iou for _, _, iou in m] + [0.0] * len(un_g))
        ap50, p50, r50, f1_50, tp50, fp50, fn50 = _coco_ap_from_frames(frames_data, 0.50, cn)
        ap75, _, _, _, _, _, _ = _coco_ap_from_frames(frames_data, 0.75, cn)
        aps = [_coco_ap_from_frames(frames_data, t, cn)[0] for t in IOU_THRESHOLDS]
        per_class[cn] = {
            "gt_count": len(c_all),
            "ap_50": ap50,
            "ap_75": ap75,
            "ap_50_95": round(float(np.mean(aps)), 4),
            "prec_50": p50,
            "rec_50": r50,
            "f1_50": f1_50,
            "iou_ge050": _iou_dist_stats(c_50),
            "iou_pos": _iou_dist_stats(c_pos),
            "all_gt_mean_iou": round(float(np.mean(c_all)), 4) if c_all else 0.0,
        }

    # Per-video summary
    per_video: List[dict] = []
    for vname, vfrs in per_video_raw.items():
        vp50, vp75, v_all = [], [], []
        for fr in vfrs:
            m, un_g, _ = _match_frame(fr["gts"], fr["preds"], iou_thresh=1e-6, class_aware=True)
            vp50.extend([iou for _, _, iou in m if iou >= 0.50])
            vp75.extend([iou for _, _, iou in m if iou >= 0.75])
            v_all.extend([iou for _, _, iou in m] + [0.0] * len(un_g))
        per_video.append({
            "video": vname,
            "frames": len(vfrs),
            "gt_boxes": len(v_all),
            "mean_iou_ge050": round(float(np.mean(vp50)), 4) if vp50 else 0.0,
            "median_iou_ge050": round(float(np.median(vp50)), 4) if vp50 else 0.0,
            "all_gt_mean_iou": round(float(np.mean(v_all)), 4) if v_all else 0.0,
            "pct_ge_050": round(100.0 * len(vp50) / max(len(v_all), 1), 1),
            "pct_ge_075": round(100.0 * len(vp75) / max(len(v_all), 1), 1),
        })

    a_ca = np.asarray(ious_ca_pos, dtype=np.float64)
    a_ag = np.asarray(ious_ag_pos, dtype=np.float64)
    summary = {
        "frames_evaluated": len(frames_data),
        "gt_boxes": len(ious_ca_allgt),
        "inference_p50_ms": round(float(np.percentile(lats_ms, 50)), 2),
        "inference_fps": round(1000.0 / max(float(np.mean(lats_ms)), 1e-6), 1),
        "class_aware": {
            "mAP_50": sweep_ca[0]["map"],
            "mAP_75": sweep_ca[5]["map"],
            "mAP_50_95": round(float(np.mean([r["map"] for r in sweep_ca])), 4),
            "iou_ge050": _iou_dist_stats([x for x in ious_ca_pos if x >= 0.50]),
            "iou_pos": _iou_dist_stats(ious_ca_pos),
            "all_gt_mean_iou": round(float(np.mean(ious_ca_allgt)), 4),
            "gt_pct_ge_050": round(100.0 * float(np.sum(a_ca >= 0.50)) / max(len(ious_ca_allgt), 1), 1),
            "gt_pct_ge_075": round(100.0 * float(np.sum(a_ca >= 0.75)) / max(len(ious_ca_allgt), 1), 1),
            "gt_pct_ge_090": round(100.0 * float(np.sum(a_ca >= 0.90)) / max(len(ious_ca_allgt), 1), 1),
        },
        "class_agnostic": {
            "AP_50": sweep_ag[0]["ap"],
            "AP_75": sweep_ag[5]["ap"],
            "AP_50_95": round(float(np.mean([r["ap"] for r in sweep_ag])), 4),
            "iou_ge050": _iou_dist_stats([x for x in ious_ag_pos if x >= 0.50]),
            "iou_pos": _iou_dist_stats(ious_ag_pos),
            "all_gt_mean_iou": round(float(np.mean(ious_ag_allgt)), 4),
            "gt_pct_ge_050": round(100.0 * float(np.sum(a_ag >= 0.50)) / max(len(ious_ag_allgt), 1), 1),
            "gt_pct_ge_075": round(100.0 * float(np.sum(a_ag >= 0.75)) / max(len(ious_ag_allgt), 1), 1),
            "gt_pct_ge_090": round(100.0 * float(np.sum(a_ag >= 0.90)) / max(len(ious_ag_allgt), 1), 1),
        },
    }

    p_plot = os.path.join(OUT_DIR, "yolo_bbox_iou_cholectrack20_plot.png")
    plot_results(ious_ca_pos, sweep_ca, sweep_ag, per_class, p_plot)

    elapsed_s = round(time.time() - t0, 2)
    json_path = os.path.join(OUT_DIR, "yolo_bbox_iou_cholectrack20_report.json")
    md_path = os.path.join(OUT_DIR, "yolo_bbox_iou_cholectrack20_report.md")
    json.dump({"elapsed_s": elapsed_s, "summary": summary, "sweep_ca": sweep_ca, "sweep_ag": sweep_ag, "per_class": per_class, "per_video": per_video}, open(json_path, "w"), indent=2)

    ca, ag = summary["class_aware"], summary["class_agnostic"]
    md = [
        "# YOLOv8 (`best.pt`) Bounding-Box IoU & mAP Report (`CholecTrack20/Testing`)",
        "",
        f"- **Dataset:** `CholecTrack20/Testing` (`{len(per_video)}` videos, `{summary['frames_evaluated']}` frames @ `stride=5`, `{summary['gt_boxes']}` GT boxes)",
        f"- **Speed:** `{summary['inference_p50_ms']} ms` p50 (`{summary['inference_fps']} FPS` on RTX 5080) | **Elapsed:** `{elapsed_s} s`",
        "",
        "## Overall Bounding-Box IoU & mAP Summary",
        "",
        "| Mode | mAP@0.50 | mAP@0.75 | mAP@0.50:0.95 | Mean IoU (`>=0.50`) | Median IoU (`>=0.50`) | Mean IoU (`>0`) | All-GT Mean IoU | GT `IoU>=0.50` | GT `IoU>=0.75` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Class-Aware** | **{ca['mAP_50']}** | **{ca['mAP_75']}** | **{ca['mAP_50_95']}** | **{ca['iou_ge050']['mean']}** | {ca['iou_ge050']['median']} | {ca['iou_pos']['mean']} | {ca['all_gt_mean_iou']} | {ca['gt_pct_ge_050']}% | {ca['gt_pct_ge_075']}% |",
        f"| **Class-Agnostic** | **{ag['AP_50']}** | **{ag['AP_75']}** | **{ag['AP_50_95']}** | **{ag['iou_ge050']['mean']}** | {ag['iou_ge050']['median']} | {ag['iou_pos']['mean']} | {ag['all_gt_mean_iou']} | {ag['gt_pct_ge_050']}% | {ag['gt_pct_ge_075']}% |",
        "",
        "## Per-Class Bounding-Box IoU & AP (`Class-Aware`)",
        "",
        "| Class | GT Boxes | AP@0.50 | AP@0.75 | AP@0.50:0.95 | Mean IoU (`>=0.50`) | Median IoU (`>=0.50`) | All-GT Mean IoU | Prec / Rec / F1 `@0.50` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cn in CLASSES:
        pc = per_class[cn]
        md.append(
            f"| **{cn}** | {pc['gt_count']} | {pc['ap_50']} | {pc['ap_75']} | {pc['ap_50_95']} | "
            f"{pc['iou_ge050']['mean']} | {pc['iou_ge050']['median']} | {pc['all_gt_mean_iou']} | "
            f"{pc['prec_50']} / {pc['rec_50']} / {pc['f1_50']} |"
        )
    md.extend([
        "",
        "## Per-Video Bounding-Box IoU",
        "",
        "| Video | Frames | GT Boxes | Mean IoU (`>=0.50`) | Median IoU (`>=0.50`) | All-GT Mean IoU | GT `>=0.50` | GT `>=0.75` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pv in per_video:
        md.append(
            f"| {pv['video']} | {pv['frames']} | {pv['gt_boxes']} | {pv['mean_iou_ge050']} | {pv['median_iou_ge050']} | "
            f"{pv['all_gt_mean_iou']} | {pv['pct_ge_050']}% | {pv['pct_ge_075']}% |"
        )
    md.extend(["", "## Artifacts", f"- 3-Panel Plot: `{p_plot}`", f"- JSON: `{json_path}`"])
    open(md_path, "w").write("\n".join(md) + "\n")
    print(f"DONE in {elapsed_s}s | CA mAP@0.50={ca['mAP_50']} | mAP@0.50:0.95={ca['mAP_50_95']} | Mean IoU(>=0.50)={ca['iou_ge050']['mean']}")


if __name__ == "__main__":
    main()
