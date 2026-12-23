#!/usr/bin/env python3
"""Evaluate StickyOrganAnchorExtractor (T06) & Per-Organ 4-Way Ablation on m2caiSeg/test & CholecSeg8k.

Uses current B3 Mask2Former (`AnatomySegmenter(device="cuda")`, m2f_b3_fp32_384_t035):
  1. m2caiSeg/test (all 62 frames, 6 overlapping anatomy classes)
  2. CholecSeg8k (808 frames at stride=10 across all 17 videos, 10 anatomy classes)

Computes per-organ:
  - B3 localization accuracy (Pred vs GT): detection rate, centroid error (med/p90 px & norm),
    max5 error (med/p90 px & norm), per-anchor median px error.
  - 4-way ablation (on GT & B3 Predicted masks):
      A0_Naive_BorderDrop   : drops any anchor <= 4 px from frame edge
      A1_CentroidOnly_1pt   : 1 centroid anchor only (contour coverage & uncovered extrema > 20 px)
      A2_NoOversizedBG_5pt  : 5 anchors on all organs without oversized-BG border exclusion
      A3_Sticky_T06_Proposed: StickyOrganAnchorExtractor (2 px / 6 px hysteresis on oversized BG only)
  - Pure CPU latency (per-frame p50/p95/mean ms, per-organ p50 ms, effective FPS).

Outputs under `/additional_storage/storage2/gaurav/ijcai2027_results/organ_anchors_ablation/`:
  - t06_organ_anchors_dual_dataset_ablation.json
  - t06_organ_anchors_dual_dataset_ablation_report.md
  - t06_organ_anchors_per_organ_ablation.png
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.eval_cholecseg8k_accuracy import load_class_map
from framework.components.anatomy_segmentation.eval_m2caiseg_accuracy import load_m2caiseg_mapped_mask
from framework.components.anatomy_segmentation.segmentation import (
    CHOLECSEG8K_CLASSES,
    AnatomySegmenter,
)
from framework.components.organ_anchors.organ_anchors import (
    DEFAULT_ORGAN_ROLES,
    NEVER_DROP_ROLES,
    OrganAnchors,
    StickyOrganAnchorExtractor,
    extract_naive_border_dropping_anchors,
)

M2CAI_ANATOMY_CIDS = [1, 2, 3, 4, 7, 10]
CHOLEC_ANATOMY_CIDS = [1, 2, 3, 4, 6, 7, 8, 10, 11, 12]
ANCHOR_IDS = ("centroid", "top", "bottom", "left", "right")


def _contour_points(mask: np.ndarray, max_pts: int = 256) -> np.ndarray:
    """Extract boundary contour pixels (N, 2) as (x, y) float32."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float32)
    pts = np.vstack([c.reshape(-1, 2) for c in contours]).astype(np.float32)
    if len(pts) > max_pts:
        idx = np.linspace(0, len(pts) - 1, num=max_pts, dtype=int)
        pts = pts[idx]
    return pts


def _mean_contour_to_anchors_dist(contour_xy: np.ndarray, anchors: Sequence) -> float:
    if contour_xy.size == 0 or not anchors:
        return 0.0
    apts = np.array([[a.u_px, a.v_px] for a in anchors], dtype=np.float32)
    d2 = ((contour_xy[:, None, :] - apts[None, :, :]) ** 2).sum(axis=2)
    return float(np.sqrt(d2.min(axis=1)).mean())


def _init_organ_ablation_bucket(cid: int) -> dict:
    cname = CHOLECSEG8K_CLASSES[cid]
    role = DEFAULT_ORGAN_ROLES.get(cname, "Low_Risk")
    return {
        "class_id": cid,
        "organ_name": cname,
        "role": role,
        "is_protected": role in NEVER_DROP_ROLES,
        "instances": 0,
        "a0_naive_drops_total": 0,
        "a0_naive_instances_with_drop": 0,
        "a1_centroid_contour_dists_px": [],
        "a1_extrema_uncovered_gt20px": 0,
        "a1_extrema_total": 0,
        "a2_oversized_bg_border_pinned_extrema": 0,
        "a3_sticky_drops_total": 0,
        "a3_sticky_instances_with_drop": 0,
        "a3_oversized_bg_instances": 0,
        "a3_oversized_bg_extrema_excluded": 0,
        "a3_centroids_kept": 0,
        "a3_active_anchors_sum": 0,
        "a3_active_contour_dists_px": [],
    }


def _update_ablation_bucket(
    bucket: dict,
    cname: str,
    mask: np.ndarray,
    oa: OrganAnchors,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    h: int,
    w: int,
) -> None:
    bucket["instances"] += 1
    naive = extract_naive_border_dropping_anchors(cname, mask, fx=fx, fy=fy, cx=cx, cy=cy, drop_border_px=4.0)
    if naive is not None:
        n_drops = len(naive.anchors) - len(naive.active_anchors)
        bucket["a0_naive_drops_total"] += n_drops
        if n_drops > 0:
            bucket["a0_naive_instances_with_drop"] += 1

    # A1: Centroid-only vs extrema coverage
    cmap = {a.anchor_id: a for a in oa.anchors}
    cent = cmap["centroid"]
    extrema = [cmap[k] for k in ("top", "bottom", "left", "right")]
    for ex in extrema:
        bucket["a1_extrema_total"] += 1
        if float(np.hypot(ex.u_px - cent.u_px, ex.v_px - cent.v_px)) > 20.0:
            bucket["a1_extrema_uncovered_gt20px"] += 1

    contour_xy = _contour_points(mask)
    bucket["a1_centroid_contour_dists_px"].append(_mean_contour_to_anchors_dist(contour_xy, [cent]))
    bucket["a3_active_contour_dists_px"].append(_mean_contour_to_anchors_dist(contour_xy, oa.active_anchors))

    # A2: Oversized BG without border exclusion -> count extrema within <= 2 px of frame edge
    if oa.is_oversized_bg:
        bucket["a3_oversized_bg_instances"] += 1
        for ex in extrema:
            bdist = min(ex.u_px, (w - 1) - ex.u_px, ex.v_px, (h - 1) - ex.v_px)
            if bdist <= 2.0:
                bucket["a2_oversized_bg_border_pinned_extrema"] += 1

    # A3: Sticky T06
    s_drops = len(oa.anchors) - len(oa.active_anchors)
    bucket["a3_sticky_drops_total"] += s_drops
    if s_drops > 0:
        bucket["a3_sticky_instances_with_drop"] += 1
    if oa.is_oversized_bg:
        bucket["a3_oversized_bg_extrema_excluded"] += s_drops
    if not cent.border_excluded:
        bucket["a3_centroids_kept"] += 1
    bucket["a3_active_anchors_sum"] += len(oa.active_anchors)


def _finalize_ablation_bucket(b: dict) -> dict:
    n = max(b["instances"], 1)
    c1 = np.asarray(b["a1_centroid_contour_dists_px"], dtype=np.float64)
    c3 = np.asarray(b["a3_active_contour_dists_px"], dtype=np.float64)
    mean_c1 = float(c1.mean()) if c1.size else 0.0
    mean_c3 = float(c3.mean()) if c3.size else 0.0
    red_pct = 100.0 * (mean_c1 - mean_c3) / mean_c1 if mean_c1 > 1e-6 else 0.0
    return {
        "class_id": b["class_id"],
        "organ_name": b["organ_name"],
        "role": b["role"],
        "is_protected": b["is_protected"],
        "instances": b["instances"],
        "a0_naive_drops_total": b["a0_naive_drops_total"],
        "a0_naive_drop_inst_pct": round(100.0 * b["a0_naive_instances_with_drop"] / n, 1),
        "a1_centroid_contour_dist_px": round(mean_c1, 2),
        "a1_extrema_uncovered_gt20px_pct": round(
            100.0 * b["a1_extrema_uncovered_gt20px"] / max(b["a1_extrema_total"], 1), 1
        ),
        "a2_oversized_bg_border_pinned_extrema": b["a2_oversized_bg_border_pinned_extrema"],
        "a3_sticky_drops_total": b["a3_sticky_drops_total"],
        "a3_sticky_drop_inst_pct": round(100.0 * b["a3_sticky_instances_with_drop"] / n, 1),
        "a3_oversized_bg_instances": b["a3_oversized_bg_instances"],
        "a3_oversized_bg_pct": round(100.0 * b["a3_oversized_bg_instances"] / n, 1),
        "a3_oversized_bg_extrema_excluded": b["a3_oversized_bg_extrema_excluded"],
        "a3_centroid_retention_pct": round(100.0 * b["a3_centroids_kept"] / n, 1),
        "a3_mean_active_anchors": round(b["a3_active_anchors_sum"] / n, 2),
        "a3_sticky_contour_dist_px": round(mean_c3, 2),
        "a3_vs_a1_contour_err_reduction_pct": round(red_pct, 1),
    }


def evaluate_dataset(
    name: str,
    records: List[Tuple[str, np.ndarray, str]],  # (frame_id, gt_map_or_path_flag, img_path, mask_path, video_id)
    anatomy_cids: List[int],
    seg: AnatomySegmenter,
    is_m2cai: bool,
) -> dict:
    loc_stats: Dict[int, dict] = {
        cid: {
            "gt_present": 0,
            "pred_detected": 0,
            "cent_px": [],
            "cent_norm": [],
            "max5_px": [],
            "max5_norm": [],
            "per_anchor_px": {aid: [] for aid in ANCHOR_IDS},
        }
        for cid in anatomy_cids
    }
    gt_ablation = {cid: _init_organ_ablation_bucket(cid) for cid in anatomy_cids}
    pred_ablation = {cid: _init_organ_ablation_bucket(cid) for cid in anatomy_cids}
    frame_lat_ms: List[float] = []
    organ_lat_ms: List[float] = []

    ext_gt = StickyOrganAnchorExtractor()
    ext_pr = StickyOrganAnchorExtractor()
    prev_vid: Optional[str] = None
    frames_eval = 0

    for frame_id, img_path, mask_path, vid_id in records:
        if prev_vid is None or vid_id != prev_vid:
            ext_gt.reset()
            ext_pr.reset()
            prev_vid = vid_id

        raw_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if raw_bgr is None:
            continue
        h, w = raw_bgr.shape[:2]
        gt_map = load_m2caiseg_mapped_mask(mask_path) if is_m2cai else load_class_map(mask_path)
        if gt_map.shape[:2] != (h, w):
            gt_map = cv2.resize(gt_map, (w, h), interpolation=cv2.INTER_NEAREST)

        fx = 381.4 * (w / 640.0)
        fy = 381.4 * (h / 480.0)
        cx, cy = w * 0.5, h * 0.5
        for ex in (ext_gt, ext_pr):
            ex.fx, ex.fy, ex.cx, ex.cy = fx, fy, cx, cy

        frames_eval += 1
        gt_anchors: Dict[int, OrganAnchors] = {}
        for cid in anatomy_cids:
            m = (gt_map == cid).astype(np.uint8)
            if int(m.sum()) < 50:
                continue
            cname = CHOLECSEG8K_CLASSES[cid]
            oa = ext_gt.extract(cname, m)
            if oa is None:
                continue
            gt_anchors[cid] = oa
            _update_ablation_bucket(gt_ablation[cid], cname, m, oa, fx, fy, cx, cy, h, w)

        preds = seg.segment(raw_bgr)
        pr_masks = {
            p.class_id: p.mask.astype(np.uint8)
            for p in preds
            if p.class_id in anatomy_cids and int(p.mask.sum()) >= 50
        }

        pr_anchors: Dict[int, OrganAnchors] = {}
        t_f0 = time.perf_counter()
        for cid, m in pr_masks.items():
            cname = CHOLECSEG8K_CLASSES[cid]
            t_o0 = time.perf_counter()
            oa = ext_pr.extract(cname, m)
            organ_lat_ms.append((time.perf_counter() - t_o0) * 1000.0)
            if oa is None:
                continue
            pr_anchors[cid] = oa
            _update_ablation_bucket(pred_ablation[cid], cname, m, oa, fx, fy, cx, cy, h, w)
        frame_lat_ms.append((time.perf_counter() - t_f0) * 1000.0)

        for cid in anatomy_cids:
            if cid not in gt_anchors:
                continue
            st = loc_stats[cid]
            st["gt_present"] += 1
            if cid not in pr_anchors:
                continue
            st["pred_detected"] += 1
            gm = {a.anchor_id: a for a in gt_anchors[cid].anchors}
            pm = {a.anchor_id: a for a in pr_anchors[cid].anchors}
            gc, pc = gm["centroid"], pm["centroid"]
            st["cent_px"].append(float(np.hypot(gc.u_px - pc.u_px, gc.v_px - pc.v_px)))
            st["cent_norm"].append(float(max(abs(gc.x_norm - pc.x_norm), abs(gc.y_norm - pc.y_norm))))
            px_errs = []
            nm_errs = []
            for aid in ANCHOR_IDS:
                if aid in gm and aid in pm:
                    dpx = float(np.hypot(gm[aid].u_px - pm[aid].u_px, gm[aid].v_px - pm[aid].v_px))
                    dnm = float(max(abs(gm[aid].x_norm - pm[aid].x_norm), abs(gm[aid].y_norm - pm[aid].y_norm)))
                    st["per_anchor_px"][aid].append(dpx)
                    px_errs.append(dpx)
                    nm_errs.append(dnm)
            st["max5_px"].append(max(px_errs))
            st["max5_norm"].append(max(nm_errs))

    per_organ_loc = {}
    for cid in anatomy_cids:
        cname = CHOLECSEG8K_CLASSES[cid]
        st = loc_stats[cid]
        cp = np.asarray(st["cent_px"], dtype=np.float64)
        cn = np.asarray(st["cent_norm"], dtype=np.float64)
        mp5 = np.asarray(st["max5_px"], dtype=np.float64)
        mn5 = np.asarray(st["max5_norm"], dtype=np.float64)
        per_organ_loc[cname] = {
            "class_id": cid,
            "role": DEFAULT_ORGAN_ROLES.get(cname, "Low_Risk"),
            "gt_present_frames": st["gt_present"],
            "pred_detected_frames": st["pred_detected"],
            "detection_rate_pct": round(100.0 * st["pred_detected"] / max(st["gt_present"], 1), 1),
            "centroid_err_med_px": round(float(np.median(cp)), 2) if cp.size else None,
            "centroid_err_p90_px": round(float(np.percentile(cp, 90)), 2) if cp.size else None,
            "centroid_err_med_norm": round(float(np.median(cn)), 4) if cn.size else None,
            "max5_err_med_px": round(float(np.median(mp5)), 2) if mp5.size else None,
            "max5_err_p90_px": round(float(np.percentile(mp5, 90)), 2) if mp5.size else None,
            "max5_err_med_norm": round(float(np.median(mn5)), 4) if mn5.size else None,
            "per_anchor_med_px": {
                aid: (round(float(np.median(st["per_anchor_px"][aid])), 2) if st["per_anchor_px"][aid] else None)
                for aid in ANCHOR_IDS
            },
        }

    gt_ab_final = {CHOLECSEG8K_CLASSES[cid]: _finalize_ablation_bucket(gt_ablation[cid]) for cid in anatomy_cids}
    pr_ab_final = {CHOLECSEG8K_CLASSES[cid]: _finalize_ablation_bucket(pred_ablation[cid]) for cid in anatomy_cids}

    # Aggregate protected vs oversized BG summary
    def _agg_ab(ab_dict: dict) -> dict:
        prot = [v for v in ab_dict.values() if v["is_protected"]]
        all_v = list(ab_dict.values())
        return {
            "protected_instances": sum(v["instances"] for v in prot),
            "protected_a0_naive_drops": sum(v["a0_naive_drops_total"] for v in prot),
            "protected_a3_sticky_drops": sum(v["a3_sticky_drops_total"] for v in prot),
            "oversized_bg_instances": sum(v["a3_oversized_bg_instances"] for v in all_v),
            "oversized_bg_a2_border_pinned_extrema": sum(v["a2_oversized_bg_border_pinned_extrema"] for v in all_v),
            "oversized_bg_a3_extrema_excluded": sum(v["a3_oversized_bg_extrema_excluded"] for v in all_v),
            "mean_a1_centroid_contour_dist_px": round(
                float(np.mean([v["a1_centroid_contour_dist_px"] for v in all_v if v["instances"] > 0])), 2
            ),
            "mean_a3_sticky_contour_dist_px": round(
                float(np.mean([v["a3_sticky_contour_dist_px"] for v in all_v if v["instances"] > 0])), 2
            ),
        }

    p50_f = float(np.percentile(frame_lat_ms, 50)) if frame_lat_ms else 0.0
    p95_f = float(np.percentile(frame_lat_ms, 95)) if frame_lat_ms else 0.0
    mean_f = float(np.mean(frame_lat_ms)) if frame_lat_ms else 0.0
    p50_o = float(np.percentile(organ_lat_ms, 50)) if organ_lat_ms else 0.0
    fps = 1000.0 / mean_f if mean_f > 0 else 0.0

    return {
        "dataset": name,
        "frames_evaluated": frames_eval,
        "performance_cpu": {
            "per_frame_p50_ms": round(p50_f, 3),
            "per_frame_p95_ms": round(p95_f, 3),
            "per_frame_mean_ms": round(mean_f, 3),
            "per_organ_p50_ms": round(p50_o, 3),
            "effective_fps": round(fps, 1),
        },
        "per_organ_localization": per_organ_loc,
        "per_organ_ablation_gt": gt_ab_final,
        "per_organ_ablation_pred": pr_ab_final,
        "summary_ablation_gt": _agg_ab(gt_ab_final),
        "summary_ablation_pred": _agg_ab(pr_ab_final),
    }


def _plot_summary(m2_res: dict, ch_res: dict, out_png: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    plt.rcParams.update({"font.size": 9})

    # Panel 1: m2caiSeg per-organ localization (centroid vs max5)
    ax = axes[0, 0]
    m2_orgs = [k for k, v in m2_res["per_organ_localization"].items() if v["centroid_err_med_px"] is not None]
    x = np.arange(len(m2_orgs))
    c_err = [m2_res["per_organ_localization"][k]["centroid_err_med_px"] for k in m2_orgs]
    m_err = [m2_res["per_organ_localization"][k]["max5_err_med_px"] for k in m2_orgs]
    ax.bar(x - 0.18, c_err, 0.36, label="Centroid Med (px)", color="#2b7bba")
    ax.bar(x + 0.18, m_err, 0.36, label="Worst-of-5 Med (px)", color="#e67e22")
    ax.set_xticks(x)
    ax.set_xticklabels([o.replace("Gastrointestinal Tract", "GI Tract").replace("Abdominal Wall", "Abd Wall") for o in m2_orgs], rotation=22, ha="right")
    ax.set_ylabel("Localization Error (px)")
    ax.set_title("m2caiSeg/test (62 frames): B3 Anchor Error")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: CholecSeg8k per-organ localization (centroid vs max5)
    ax = axes[0, 1]
    ch_orgs = [k for k, v in ch_res["per_organ_localization"].items() if v["centroid_err_med_px"] is not None]
    x = np.arange(len(ch_orgs))
    c_err = [ch_res["per_organ_localization"][k]["centroid_err_med_px"] for k in ch_orgs]
    m_err = [ch_res["per_organ_localization"][k]["max5_err_med_px"] for k in ch_orgs]
    ax.bar(x - 0.18, c_err, 0.36, label="Centroid Med (px)", color="#2b7bba")
    ax.bar(x + 0.18, m_err, 0.36, label="Worst-of-5 Med (px)", color="#e67e22")
    ax.set_xticks(x)
    ax.set_xticklabels([
        o.replace("Gastrointestinal Tract", "GI Tract")
        .replace("Abdominal Wall", "Abd Wall")
        .replace("Connective Tissue", "Conn Tiss")
        .replace("Liver Ligament", "Liv Lig")
        for o in ch_orgs
    ], rotation=28, ha="right")
    ax.set_ylabel("Localization Error (px)")
    ax.set_title(f"CholecSeg8k ({ch_res['frames_evaluated']} frames): B3 Anchor Error")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: CholecSeg8k GT Per-Organ Naive Border-Drops vs Sticky Drops
    ax = axes[1, 0]
    ab_ch = ch_res["per_organ_ablation_gt"]
    orgs = [k for k, v in ab_ch.items() if v["instances"] > 0]
    x = np.arange(len(orgs))
    naive_d = [ab_ch[k]["a0_naive_drops_total"] for k in orgs]
    sticky_d = [ab_ch[k]["a3_sticky_drops_total"] for k in orgs]
    ax.bar(x - 0.18, naive_d, 0.36, label="A0 Naive BorderDrop (<=4px)", color="#c0392b")
    ax.bar(x + 0.18, sticky_d, 0.36, label="A3 Sticky T06 (Oversized BG only)", color="#27ae60")
    ax.set_xticks(x)
    ax.set_xticklabels([
        ("*" if ab_ch[k]["is_protected"] else "") + k.replace("Gastrointestinal Tract", "GI Tract")
        .replace("Abdominal Wall", "Abd Wall")
        .replace("Connective Tissue", "Conn Tiss")
        .replace("Liver Ligament", "Liv Lig")
        for k in orgs
    ], rotation=28, ha="right")
    ax.set_ylabel("Dropped Anchors Count")
    ax.set_title("CholecSeg8k GT: Anchor Drops (* = Protected Role, Sticky=0)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Panel 4: CholecSeg8k GT Per-Organ Contour Coverage: Centroid-Only (1pt) vs Sticky 5-pt
    ax = axes[1, 1]
    c1_d = [ab_ch[k]["a1_centroid_contour_dist_px"] for k in orgs]
    c3_d = [ab_ch[k]["a3_sticky_contour_dist_px"] for k in orgs]
    ax.bar(x - 0.18, c1_d, 0.36, label="A1 Centroid-Only (1-pt)", color="#8e44ad")
    ax.bar(x + 0.18, c3_d, 0.36, label="A3 Sticky 5-Anchor (Proposed)", color="#16a085")
    ax.set_xticks(x)
    ax.set_xticklabels([
        k.replace("Gastrointestinal Tract", "GI Tract")
        .replace("Abdominal Wall", "Abd Wall")
        .replace("Connective Tissue", "Conn Tiss")
        .replace("Liver Ligament", "Liv Lig")
        for k in orgs
    ], rotation=28, ha="right")
    ax.set_ylabel("Mean Contour-to-Anchor Dist (px)")
    ax.set_title("CholecSeg8k GT: Boundary Coverage Error (1-pt vs 5-pt)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def _format_markdown(m2_res: dict, ch_res: dict, plot_path: str) -> str:
    lines: List[str] = [
        "# T06 Organ Anchors (`StickyOrganAnchorExtractor`) — Dual-Dataset & Per-Organ Ablation Report",
        "",
        "- **Segmenter:** `Mask2Former B3` (`m2f_b3_fp32_384_t035`, `mask2former_endoscapes_b3_best.pth`)",
        f"- **Datasets:** `{m2_res['dataset']}` (`{m2_res['frames_evaluated']}` frames) & `{ch_res['dataset']}` (`{ch_res['frames_evaluated']}` frames)",
        f"- **Summary Plot:** `{plot_path}`",
        "",
        "## 1. Pure CPU Anchor Extraction Latency",
        "| Dataset | Frames | Per-Frame p50 (ms) | Per-Frame p95 (ms) | Per-Organ p50 (ms) | Effective FPS |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for res in (m2_res, ch_res):
        p = res["performance_cpu"]
        lines.append(
            f"| {res['dataset']} | {res['frames_evaluated']} | {p['per_frame_p50_ms']:.3f} | "
            f"{p['per_frame_p95_ms']:.3f} | {p['per_organ_p50_ms']:.3f} | {p['effective_fps']:.1f} |"
        )

    for res in (m2_res, ch_res):
        lines += [
            "",
            f"## 2. {res['dataset']} — Per-Organ B3 Localization Accuracy (Pred vs GT)",
            "| Organ | Role | GT Frames | Det Rate (%) | Centroid Med (px) | Centroid p90 (px) | Max-5 Med (px) | Max-5 p90 (px) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for org, v in res["per_organ_localization"].items():
            cmed = f"{v['centroid_err_med_px']:.2f}" if v["centroid_err_med_px"] is not None else "N/A"
            cp90 = f"{v['centroid_err_p90_px']:.2f}" if v["centroid_err_p90_px"] is not None else "N/A"
            mmed = f"{v['max5_err_med_px']:.2f}" if v["max5_err_med_px"] is not None else "N/A"
            mp90 = f"{v['max5_err_p90_px']:.2f}" if v["max5_err_p90_px"] is not None else "N/A"
            lines.append(
                f"| {org} | {v['role']} | {v['gt_present_frames']} | {v['detection_rate_pct']:.1f} | "
                f"{cmed} | {cp90} | {mmed} | {mp90} |"
            )

        lines += [
            "",
            f"### {res['dataset']} — Per-Organ 4-Way Ablation (GT Masks)",
            "| Organ | Prot | Inst | A0 Naive Drops | A1 1-pt Dist (px) | A3 5-pt Dist (px) | Err Red (%) | A2 Border-Pinned | A3 Sticky Drops | Mean Active |",
            "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for org, v in res["per_organ_ablation_gt"].items():
            prot = "YES" if v["is_protected"] else "no"
            lines.append(
                f"| {org} | {prot} | {v['instances']} | {v['a0_naive_drops_total']} ({v['a0_naive_drop_inst_pct']}%) | "
                f"{v['a1_centroid_contour_dist_px']:.2f} | {v['a3_sticky_contour_dist_px']:.2f} | "
                f"{v['a3_vs_a1_contour_err_reduction_pct']:.1f}% | {v['a2_oversized_bg_border_pinned_extrema']} | "
                f"{v['a3_sticky_drops_total']} | {v['a3_mean_active_anchors']:.2f} |"
            )
        sg = res["summary_ablation_gt"]
        sp = res["summary_ablation_pred"]
        lines += [
            "",
            f"- **GT Safety Summary:** Protected instances=`{sg['protected_instances']}`, "
            f"`A0_Naive` drops=`{sg['protected_a0_naive_drops']}`, **`A3_Sticky` protected drops=`{sg['protected_a3_sticky_drops']}`**; "
            f"Oversized-BG instances=`{sg['oversized_bg_instances']}`, `A2` border-pinned=`{sg['oversized_bg_a2_border_pinned_extrema']}`, "
            f"`A3` excluded=`{sg['oversized_bg_a3_extrema_excluded']}`; mean contour dist `{sg['mean_a1_centroid_contour_dist_px']} -> {sg['mean_a3_sticky_contour_dist_px']} px`.",
            f"- **B3 Pred Safety Summary:** Protected instances=`{sp['protected_instances']}`, "
            f"`A0_Naive` drops=`{sp['protected_a0_naive_drops']}`, **`A3_Sticky` protected drops=`{sp['protected_a3_sticky_drops']}`**; "
            f"mean contour dist `{sp['mean_a1_centroid_contour_dist_px']} -> {sp['mean_a3_sticky_contour_dist_px']} px`.",
        ]

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate T06 Organ Anchors & Per-Organ Ablation on m2caiSeg & CholecSeg8k.")
    parser.add_argument("--m2cai-dir", default="/additional_storage/storage2/gaurav/datasets/m2caiSeg")
    parser.add_argument("--cholec-dir", default="/additional_storage/storage2/gaurav/datasets/choleseg8k")
    parser.add_argument("--cholec-stride", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", default=os.path.join(RESULTS_ROOT, "organ_anchors_ablation"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "t06_organ_anchors_dual_dataset_ablation.json")
    out_md = os.path.join(args.out_dir, "t06_organ_anchors_dual_dataset_ablation_report.md")
    out_png = os.path.join(args.out_dir, "t06_organ_anchors_per_organ_ablation.png")

    # Build m2caiSeg/test records
    m2_imgs = sorted(glob.glob(os.path.join(args.m2cai_dir, "test", "images", "*.jpg"))) + sorted(
        glob.glob(os.path.join(args.m2cai_dir, "test", "images", "*.png"))
    )
    m2_records = []
    for ip in m2_imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(args.m2cai_dir, "test", "masks", f"{stem}.png")
        if os.path.isfile(mp):
            m2_records.append((stem, ip, mp, "m2cai_test"))

    # Build CholecSeg8k records (maintain video order, stride=N)
    ws_files = sorted(glob.glob(os.path.join(args.cholec_dir, "*", "*", "*_endo_watershed_mask.png")))[:: max(1, args.cholec_stride)]
    ch_records = []
    for wp in ws_files:
        ip = wp.replace("_endo_watershed_mask.png", "_endo.png")
        if os.path.isfile(ip):
            parts = wp.split(os.sep)
            vid_id = parts[-3] if len(parts) >= 3 else "vid"
            ch_records.append((os.path.basename(ip), ip, wp, vid_id))

    if not m2_records or not ch_records:
        raise RuntimeError(f"Missing records: m2cai={len(m2_records)}, cholec={len(ch_records)}")

    t0 = time.perf_counter()
    seg = AnatomySegmenter(device=args.device)
    seg.load()
    fr0 = cv2.imread(m2_records[0][1], cv2.IMREAD_COLOR)
    if fr0 is not None:
        seg.segment(fr0)

    m2_res = evaluate_dataset("m2caiSeg/test", m2_records, M2CAI_ANATOMY_CIDS, seg, is_m2cai=True)
    ch_res = evaluate_dataset("CholecSeg8k", ch_records, CHOLEC_ANATOMY_CIDS, seg, is_m2cai=False)

    _plot_summary(m2_res, ch_res, out_png)
    md_text = _format_markdown(m2_res, ch_res, out_png)

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "segmenter": "m2f_b3_fp32_384_t035",
        "m2caiseg_test": m2_res,
        "choleseg8k": ch_res,
        "plot_path": out_png,
        "report_md": out_md,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(f"[OK] Done in {payload['elapsed_s']}s")
    print(f"[OK] JSON: {out_json}")
    print(f"[OK] MD:   {out_md}")
    print(f"[OK] PNG:  {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
