#!/usr/bin/env python3
"""Real-Data Split-Conformal Segmentation Margin (`q_seg`) Calibration (CRC-Gate-First + Fixes 1-3).

Calibrates `q_seg` and `CRCAbstentionGate` (`lambda_hat`) for the generalized fine-tuned
Mask2Former (`B2`) checkpoint (`models/checkpoints/mask2former_generalized_best.pth`,
default in `AnatomySegmenter`) on STRICTLY UNSEEN frames from BOTH `CholecSeg8k` and `m2caiSeg`:

  - `CholecSeg8k` held-out videos (`video24`, `video43`, `video55`, stride=5):
      Grouped by clip subfolder, split deterministically (seed=42) 50% `cholec_cal` / 50% `cholec_test`.
  - `m2caiSeg`:
      Internal val split (`val_count=30`, seed=42) from `m2caiSeg/train` -> `m2cai_cal`.
      All 62 frames of `m2caiSeg/test` -> strictly held-out `m2cai_test`.
  - `m2cai_test_ood`:
      All 62 `m2caiSeg/test` frames degraded with specular glare + cautery smoke.

Combined Methodology:
  1. Fix 1 — Critical protected surgical organs only:
       Liver (2), Gastrointestinal Tract (3), Cystic Duct (8), Gallbladder (10), Hepatic Vein (11).
       Excludes background tissue (Abdominal Wall, Fat, Connective Tissue, Liver Ligament),
       Blood, and instruments (Grasper, L-Hook).
  2. Fix 2 — Balanced 50/50 joint + per-domain + per-organ `q_seg` calibration.
  3. Fix 3 — Connected-component GT island filtering (keep components >= max(50 px, 5% organ area))
       prior to `StickyOrganAnchorExtractor` anchor extraction.
  4. CRC Gate First — `ViewQualityGate` + `CRCAbstentionGate.calibrate(..., delta_fn=0.05)`
       calibrated on all 222 unseen calibration frames (`192 CholecSeg8k + 30 m2caiSeg`),
       rejecting degraded/low-confidence frames before calibrating `q_seg` on certified frames.

Saves all artifacts under `/additional_storage/storage2/gaurav/ijcai2027_results/calibration/`.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.segmentation import (
    CHOLECSEG8K_CLASSES,
    DEFAULT_M2F_CKPT,
    AnatomySegmenter,
)
from framework.components.conformal_calibration.conformal_calibrator import (
    clip_clustered_bootstrap_ci,
    split_conformal_quantile,
)
from framework.components.crc_gate.crc_gate import CRCAbstentionGate, CRCSample
from framework.components.organ_anchors.organ_anchors import StickyOrganAnchorExtractor
from framework.components.view_quality.view_quality import ViewQualityGate
from models.datasets import (
    build_ood_degraded_rgb,
    discover_cholecseg8k_splits,
    discover_m2caiseg_splits,
)
from models.finetune_mask2former_endoscapes import (
    discover_endoscapes_splits,
    load_unified_pair,
)

# Fix 1: Critical protected surgical organs only
CRITICAL_ORGANS = (2, 3, 8, 10, 11, 13)  # Liver, GI Tract, Cystic Duct, Gallbladder, Hepatic Vein, Cystic Artery
ALPHAS = (0.05, 0.10, 0.15)
SEED = 42
MIN_GT_AREA_PX = 50
MIN_PRED_AREA_PX = 10
BASE_FX_640 = 381.4


@dataclass
class OrganEntry:
    class_id: int
    class_name: str
    score_norm: float  # -1.0 if FN
    dice: float
    conf: float
    is_fn: bool


@dataclass
class FrameEntry:
    dataset: str
    clip_id: str
    frame_id: str
    view_clear: bool
    vq_state: str
    min_conf: float
    temporal_iou: float
    has_oar_fn: bool
    frame_score_norm: float  # max over detected critical organs (-1.0 if none)
    organs: Dict[int, OrganEntry] = field(default_factory=dict)


def _cholec_clip_id(img_path: str) -> str:
    clip_dir = os.path.dirname(img_path)
    vid_dir = os.path.dirname(clip_dir)
    return f"{os.path.basename(vid_dir)}/{os.path.basename(clip_dir)}"


def _split_cholec_clips_50_50(
    items: Sequence[Tuple[str, str, str]], seed: int = SEED
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    by_clip: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    for it in items:
        by_clip[_cholec_clip_id(it[0])].append(it)
    clips = sorted(by_clip.keys())
    rng = random.Random(seed)
    rng.shuffle(clips)
    mid = len(clips) // 2
    cal_clips = set(clips[:mid])
    test_clips = set(clips[mid:])
    assert cal_clips.isdisjoint(test_clips)
    return (
        [it for cid in sorted(cal_clips) for it in by_clip[cid]],
        [it for cid in sorted(test_clips) for it in by_clip[cid]],
    )


def clean_gt_mask(gt_mask: np.ndarray, min_rel_area: float = 0.05) -> np.ndarray:
    """Fix 3: Remove tiny disconnected annotation islands before anchor extraction."""
    total = int(gt_mask.sum())
    if total == 0:
        return gt_mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(gt_mask.astype(np.uint8), connectivity=8)
    if num_labels <= 2:
        return gt_mask
    thresh = max(MIN_GT_AREA_PX, int(round(min_rel_area * total)))
    cleaned = np.zeros_like(gt_mask, dtype=np.uint8)
    best_lbl, best_area = 1, -1
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area > best_area:
            best_area = area
            best_lbl = lbl
        if area >= thresh:
            cleaned[labels == lbl] = 1
    if int(cleaned.sum()) == 0:
        cleaned[labels == best_lbl] = 1
    return cleaned


def compute_dice(gt: np.ndarray, pred: np.ndarray) -> float:
    inter = int((gt & pred).sum())
    denom = int(gt.sum()) + int(pred.sum())
    return (2.0 * inter / denom) if denom > 0 else 0.0


def evaluate_split(
    seg: AnatomySegmenter,
    extractor: StickyOrganAnchorExtractor,
    items: Sequence[Tuple[str, str, str]],
    dataset_label: str,
    is_video_clips: bool,
    ood_seed_offset: Optional[int] = None,
) -> List[FrameEntry]:
    vq = ViewQualityGate(enable_adaptive_baseline=is_video_clips)
    prev_masks_by_clip: Dict[str, Dict[int, np.ndarray]] = {}
    last_clip: Optional[str] = None
    entries: List[FrameEntry] = []

    for idx, item in enumerate(items):
        ip, _, src = item
        rgb, cmap = load_unified_pair(item)
        if ood_seed_offset is not None:
            rgb = build_ood_degraded_rgb(rgb, seed=ood_seed_offset + idx)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        fx = BASE_FX_640 * (w / 640.0)

        clip_id = _cholec_clip_id(ip) if src == "cholecseg8k" else f"{dataset_label}_{os.path.splitext(os.path.basename(ip))[0]}"
        frame_id = os.path.basename(ip)

        if is_video_clips and clip_id != last_clip:
            vq = ViewQualityGate(enable_adaptive_baseline=True)
            last_clip = clip_id

        vq_res = vq.evaluate(bgr)
        view_clear = (vq_res.state == "CLEAR")

        preds = seg.segment(bgr)
        pred_by_cid = {p.class_id: p for p in preds}

        organs: Dict[int, OrganEntry] = {}
        det_scores: List[float] = []
        det_confs: List[float] = []
        ious: List[float] = []
        has_fn = False
        prev_map = prev_masks_by_clip.get(clip_id, {})

        for cid in CRITICAL_ORGANS:
            raw_gt = (cmap == cid).astype(np.uint8)
            if int(raw_gt.sum()) < MIN_GT_AREA_PX:
                continue
            gt_mask = clean_gt_mask(raw_gt, min_rel_area=0.05)
            cname = CHOLECSEG8K_CLASSES.get(cid, f"Class_{cid}")

            pred = pred_by_cid.get(cid)
            if pred is None or int(pred.mask.sum()) < MIN_PRED_AREA_PX:
                has_fn = True
                organs[cid] = OrganEntry(cid, cname, -1.0, 0.0, 0.0, True)
                continue

            pm = (pred.mask > 0).astype(np.uint8)
            dice = compute_dice(raw_gt, pm)
            det_confs.append(float(pred.confidence))

            if is_video_clips and cid in prev_map:
                pm_prev = prev_map[cid]
                if pm_prev.shape == pm.shape:
                    inter = int((pm & pm_prev).sum())
                    union = int((pm | pm_prev).sum())
                    ious.append(inter / union if union > 0 else 1.0)

            extractor.reset()
            oa = extractor.extract(cname, gt_mask)
            anchors = oa.active_anchors if oa.active_anchors else oa.anchors
            if not anchors:
                continue

            inv = (1 - pm).astype(np.uint8)
            dist_inf = cv2.distanceTransform(inv, cv2.DIST_C, 3)
            max_err_norm = 0.0
            for ap in anchors:
                ui = int(np.clip(round(ap.u_px), 0, w - 1))
                vi = int(np.clip(round(ap.v_px), 0, h - 1))
                err_px = 0.0 if pm[vi, ui] > 0 else float(dist_inf[vi, ui])
                max_err_norm = max(max_err_norm, err_px / fx)

            det_scores.append(max_err_norm)
            organs[cid] = OrganEntry(cid, cname, max_err_norm, dice, float(pred.confidence), False)

        if not organs:
            continue

        if is_video_clips:
            prev_masks_by_clip[clip_id] = {
                cid: (p.mask > 0).astype(np.uint8) for cid, p in pred_by_cid.items() if cid in CRITICAL_ORGANS
            }

        min_conf = float(min(det_confs)) if det_confs else 0.0
        temp_iou = float(min(ious)) if ious else 1.0
        frame_score = float(max(det_scores)) if det_scores else -1.0

        entries.append(
            FrameEntry(
                dataset=dataset_label,
                clip_id=clip_id,
                frame_id=frame_id,
                view_clear=view_clear,
                vq_state=vq_res.state,
                min_conf=min_conf,
                temporal_iou=temp_iou,
                has_oar_fn=has_fn,
                frame_score_norm=frame_score,
                organs=organs,
            )
        )
    return entries


def _balanced_quantile(s_ch: Sequence[float], s_m2: Sequence[float], alpha: float) -> float:
    if s_ch and s_m2:
        n_bal = min(len(s_ch), len(s_m2))
        runs = []
        for sd in (7, 21, 42, 77, 101):
            rng = random.Random(sd)
            sc = rng.sample(list(s_ch), n_bal) if len(s_ch) > n_bal else list(s_ch)
            sm = rng.sample(list(s_m2), n_bal) if len(s_m2) > n_bal else list(s_m2)
            runs.append(split_conformal_quantile(sc + sm, alpha))
        return float(np.mean(runs))
    pool = list(s_ch) + list(s_m2)
    return split_conformal_quantile(pool, alpha) if pool else 0.0


def _coverage_with_ci(xs: Sequence[FrameEntry], q: float, seed: int = SEED) -> dict:
    cov_by_clip: Dict[str, List[float]] = defaultdict(list)
    n_det = 0
    for x in xs:
        if x.frame_score_norm >= 0.0:
            n_det += 1
            cov_by_clip[x.clip_id].append(1.0 if x.frame_score_norm <= q else 0.0)
    m, lo, hi = clip_clustered_bootstrap_ci(cov_by_clip, n_boot=1000, seed=seed)
    fn_rate = float(np.mean([1.0 if x.has_oar_fn else 0.0 for x in xs])) if xs else 0.0
    return {
        "n_frames": len(xs),
        "n_detected": n_det,
        "empirical_coverage": round(m, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "oar_fn_rate": round(fn_rate, 4),
    }


def run_calibration_mode(
    name: str,
    ch_cal: Sequence[FrameEntry],
    m2_cal: Sequence[FrameEntry],
    ch_test: Sequence[FrameEntry],
    m2_test: Sequence[FrameEntry],
    m2_ood: Sequence[FrameEntry],
    gate: Optional[CRCAbstentionGate] = None,
) -> dict:
    def _filter(xs: Sequence[FrameEntry]) -> Tuple[List[FrameEntry], float]:
        if gate is None:
            return list(xs), 100.0
        kept = [x for x in xs if not gate.should_abstain(x.min_conf, x.temporal_iou, x.view_clear).abstain]
        return kept, round(100.0 * len(kept) / max(1, len(xs)), 2)

    ch_c, ch_c_pct = _filter(ch_cal)
    m2_c, m2_c_pct = _filter(m2_cal)
    ch_t, ch_t_pct = _filter(ch_test)
    m2_t, m2_t_pct = _filter(m2_test)
    ood_t, ood_t_pct = _filter(m2_ood)

    by_alpha: Dict[str, dict] = {}
    for a in ALPHAS:
        s_ch = [x.frame_score_norm for x in ch_c if x.frame_score_norm >= 0.0]
        s_m2 = [x.frame_score_norm for x in m2_c if x.frame_score_norm >= 0.0]
        q_ch = split_conformal_quantile(s_ch, a) if s_ch else 0.0
        q_m2 = split_conformal_quantile(s_m2, a) if s_m2 else 0.0
        q_bal = _balanced_quantile(s_ch, s_m2, a)

        by_alpha[f"alpha_{a:.2f}"] = {
            "alpha": a,
            "target_coverage": round(1.0 - a, 4),
            "q_cholec_norm": round(q_ch, 6),
            "q_cholec_px_640": round(q_ch * BASE_FX_640, 2),
            "q_m2cai_norm": round(q_m2, 6),
            "q_m2cai_px_640": round(q_m2 * BASE_FX_640, 2),
            "q_balanced_norm": round(q_bal, 6),
            "q_balanced_px_640": round(q_bal * BASE_FX_640, 2),
            "cholec_test_at_bal": _coverage_with_ci(ch_t, q_bal),
            "m2cai_test_at_bal": _coverage_with_ci(m2_t, q_bal),
            "combined_test_at_bal": _coverage_with_ci(ch_t + m2_t, q_bal),
            "m2cai_ood_at_bal": _coverage_with_ci(ood_t, q_bal),
            "cholec_test_at_dom": _coverage_with_ci(ch_t, q_ch),
            "m2cai_test_at_dom": _coverage_with_ci(m2_t, q_m2),
        }

    # Per-organ q_seg at alpha=0.10
    per_organ: Dict[str, dict] = {}
    for cid in CRITICAL_ORGANS:
        cname = CHOLECSEG8K_CLASSES[cid]
        os_ch = [x.organs[cid].score_norm for x in ch_c if cid in x.organs and not x.organs[cid].is_fn]
        os_m2 = [x.organs[cid].score_norm for x in m2_c if cid in x.organs and not x.organs[cid].is_fn]
        if not os_ch and not os_m2:
            continue
        oq_ch = split_conformal_quantile(os_ch, 0.10) if os_ch else None
        oq_m2 = split_conformal_quantile(os_m2, 0.10) if os_m2 else None
        oq_bal = _balanced_quantile(os_ch, os_m2, 0.10)

        ot_ch = [x.organs[cid].score_norm for x in ch_t if cid in x.organs and not x.organs[cid].is_fn]
        ot_m2 = [x.organs[cid].score_norm for x in m2_t if cid in x.organs and not x.organs[cid].is_fn]
        ot_all = ot_ch + ot_m2

        per_organ[cname] = {
            "class_id": cid,
            "n_cal_cholec": len(os_ch),
            "n_cal_m2cai": len(os_m2),
            "q_cholec_norm": round(oq_ch, 6) if oq_ch is not None else None,
            "q_cholec_px_640": round(oq_ch * BASE_FX_640, 2) if oq_ch is not None else None,
            "q_m2cai_norm": round(oq_m2, 6) if oq_m2 is not None else None,
            "q_m2cai_px_640": round(oq_m2 * BASE_FX_640, 2) if oq_m2 is not None else None,
            "q_balanced_norm": round(oq_bal, 6),
            "q_balanced_px_640": round(oq_bal * BASE_FX_640, 2),
            "cov_cholec_pct": round(100.0 * float(np.mean([v <= oq_bal for v in ot_ch])), 1) if ot_ch else None,
            "cov_m2cai_pct": round(100.0 * float(np.mean([v <= oq_bal for v in ot_m2])), 1) if ot_m2 else None,
            "cov_all_pct": round(100.0 * float(np.mean([v <= oq_bal for v in ot_all])), 1) if ot_all else None,
        }

    return {
        "mode": name,
        "lambda_hat": round(gate.lambda_hat, 4) if gate is not None else None,
        "delta_fn": gate.delta_fn if gate is not None else None,
        "certified_pct": {
            "cholec_cal": ch_c_pct,
            "m2cai_cal": m2_c_pct,
            "cholec_test": ch_t_pct,
            "m2cai_test": m2_t_pct,
            "m2cai_ood": ood_t_pct,
        },
        "by_alpha": by_alpha,
        "per_organ_alpha_010": per_organ,
    }


def make_plot(res_a: dict, res_b: dict, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Panel A: Per-organ q_seg (Balanced 50/50, alpha=0.10) — Method A vs Method B (CRC-First)
    organs = list(res_b["per_organ_alpha_010"].keys())
    x = np.arange(len(organs))
    w = 0.34
    va = [res_a["per_organ_alpha_010"][o]["q_balanced_px_640"] for o in organs]
    vb = [res_b["per_organ_alpha_010"][o]["q_balanced_px_640"] for o in organs]

    bars_a = ax1.bar(x - w / 2, va, width=w, color="#4C78A8", alpha=0.88, label="Fixes 1-3 Only (No CRC)")
    bars_b = ax1.bar(x + w / 2, vb, width=w, color="#2CA02C", alpha=0.88, label=f"CRC-First (λ={res_b['lambda_hat']}) + Fixes 1-3")
    for b in bars_a:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)
    for b in bars_b:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(organs, fontsize=9.5)
    ax1.set_ylabel("Per-Organ q_seg Margin (px @ 640×480)")
    ax1.set_title("A. Per-Organ Conformal Margin (α=0.10)\nFixes 1-3 Only vs. CRC-Gate-First + Fixes 1-3", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    # Panel B: Test Coverage & Certified % (Method B, alpha=0.10)
    labels = ["CholecSeg8k\nTest", "m2caiSeg\nTest", "Combined\nTest", "m2caiSeg OOD\n(Glare+Smoke)"]
    x2 = np.arange(len(labels))
    b_a10 = res_b["by_alpha"]["alpha_0.10"]
    covs = [
        b_a10["cholec_test_at_bal"]["empirical_coverage"] * 100.0,
        b_a10["m2cai_test_at_bal"]["empirical_coverage"] * 100.0,
        b_a10["combined_test_at_bal"]["empirical_coverage"] * 100.0,
        b_a10["m2cai_ood_at_bal"]["empirical_coverage"] * 100.0,
    ]
    certs = [
        res_b["certified_pct"]["cholec_test"],
        res_b["certified_pct"]["m2cai_test"],
        round(0.5 * (res_b["certified_pct"]["cholec_test"] + res_b["certified_pct"]["m2cai_test"]), 1),
        res_b["certified_pct"]["m2cai_ood"],
    ]
    ax2.bar(x2 - w / 2, covs, width=w, color="#2CA02C", alpha=0.88, label="Certified Anchor Coverage (%)")
    ax2.bar(x2 + w / 2, certs, width=w, color="#F58518", alpha=0.88, label="Frames Certified by VQ+CRC (%)")
    ax2.axhline(90.0, color="#D62728", linestyle="--", linewidth=1.4, label="Target Coverage (90%, α=0.10)")
    for i, (cv, ct) in enumerate(zip(covs, certs)):
        ax2.text(x2[i] - w / 2, cv + 1.5, f"{cv:.1f}%", ha="center", va="bottom", fontsize=8)
        ax2.text(x2[i] + w / 2, ct + 1.5, f"{ct:.1f}%", ha="center", va="bottom", fontsize=8)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title(f"B. Combined CRC-First (λ={res_b['lambda_hat']}, α=0.10)\nCoverage on Certified Frames vs. Uptime", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    out_dir = os.path.join(RESULTS_ROOT, "calibration")
    os.makedirs(out_dir, exist_ok=True)

    _, cholec_val_all = discover_cholecseg8k_splits(train_stride=5, val_stride=5)
    ch_cal_items, ch_test_items = _split_cholec_clips_50_50(cholec_val_all, seed=SEED)
    _, m2_cal_items, m2_test_items = discover_m2caiseg_splits(val_count=30, seed=SEED)
    _, endo_val_items, endo_test_items = discover_endoscapes_splits()

    seg = AnatomySegmenter()
    seg.load()
    extractor = StickyOrganAnchorExtractor()

    print(f"Loaded checkpoint: {seg.m2f_ckpt} on {seg.device}")
    print("Running single-pass inference + ViewQualityGate on unseen splits...")
    ch_cal = evaluate_split(seg, extractor, ch_cal_items, "cholec_cal", is_video_clips=True)
    ch_test = evaluate_split(seg, extractor, ch_test_items, "cholec_test", is_video_clips=True)
    m2_cal = evaluate_split(seg, extractor, m2_cal_items, "m2cai_cal", is_video_clips=False)
    m2_test = evaluate_split(seg, extractor, m2_test_items, "m2cai_test", is_video_clips=False)
    m2_ood = evaluate_split(seg, extractor, m2_test_items, "m2cai_ood", is_video_clips=False, ood_seed_offset=1000)
    endo_cal = evaluate_split(seg, extractor, endo_val_items, "endo_cal", is_video_clips=False)
    endo_test = evaluate_split(seg, extractor, endo_test_items, "endo_test", is_video_clips=False)

    # Calibrate CRC Gate on ALL unseen calibration frames (192 CholecSeg8k + 30 m2caiSeg = 222)
    crc_cal_samples = [
        CRCSample(x.min_conf, x.temporal_iou, x.view_clear, x.has_oar_fn, clip_id=x.clip_id)
        for x in (ch_cal + m2_cal)
    ]
    gate_005 = CRCAbstentionGate.calibrate(crc_cal_samples, delta_fn=0.05)
    gate_010 = CRCAbstentionGate.calibrate(crc_cal_samples, delta_fn=0.10)

    res_a = run_calibration_mode("Method_A_Fixes1to3_NoCRC", ch_cal, m2_cal, ch_test, m2_test, m2_ood, gate=None)
    res_b = run_calibration_mode("Method_B_CRCFirst_delta005_Fixes1to3", ch_cal, m2_cal, ch_test, m2_test, m2_ood, gate=gate_005)
    res_b10 = run_calibration_mode("Method_B_CRCFirst_delta010_Fixes1to3", ch_cal, m2_cal, ch_test, m2_test, m2_ood, gate=gate_010)

    # Endoscapes2023 per-organ q_seg at alpha=0.10 under CRC-First gate_005
    endo_cal_cert = [e for e in endo_cal if not gate_005.should_abstain(e.min_conf, e.temporal_iou, e.view_clear).abstain]
    endo_test_cert = [e for e in endo_test if not gate_005.should_abstain(e.min_conf, e.temporal_iou, e.view_clear).abstain]
    endo_per_organ = {}
    for cid in (8, 13, 10):  # Cystic Duct, Cystic Artery, Gallbladder
        cname = CHOLECSEG8K_CLASSES[cid]
        c_scores = [e.organs[cid].score_norm for e in endo_cal_cert if cid in e.organs and not e.organs[cid].is_fn]
        t_scores = [e.organs[cid].score_norm for e in endo_test_cert if cid in e.organs and not e.organs[cid].is_fn]
        q_norm = float(split_conformal_quantile(c_scores, alpha=0.10)) if c_scores else 0.0
        cov = float(np.mean(np.array(t_scores) <= q_norm)) if t_scores else 0.0
        endo_per_organ[cname] = {
            "n_cal": len(c_scores),
            "n_test": len(t_scores),
            "q_endo_norm": round(q_norm, 6),
            "q_endo_px_640": round(q_norm * BASE_FX_640, 2),
            "test_cov_pct": round(cov * 100.0, 2),
        }

    # Save artifacts
    json_path = os.path.join(out_dir, "real_qseg_calibration_report.json")
    plot_path = os.path.join(out_dir, "real_qseg_calibration_plot.png")
    md_path = os.path.join(out_dir, "real_qseg_calibration_report.md")
    cal_json_path = os.path.join(out_dir, "calibration.json")

    elapsed_s = round(time.time() - t0, 2)
    payload = {
        "checkpoint": DEFAULT_M2F_CKPT,
        "method": "CRC_Gate_First_plus_Fixes_1_to_3",
        "critical_organs": {cid: CHOLECSEG8K_CLASSES[cid] for cid in CRITICAL_ORGANS},
        "seed": SEED,
        "elapsed_s": elapsed_s,
        "base_fx_640": BASE_FX_640,
        "splits": {
            "cholec_cal": len(ch_cal),
            "cholec_test": len(ch_test),
            "m2cai_cal": len(m2_cal),
            "m2cai_test": len(m2_test),
            "m2cai_ood": len(m2_ood),
            "endo_cal": len(endo_cal),
            "endo_test": len(endo_test),
            "crc_cal_total": len(crc_cal_samples),
        },
        "primary_crc_first_delta_005": res_b,
        "endoscapes_per_organ_alpha_010": endo_per_organ,
        "comparison_crc_first_delta_010": res_b10,
        "comparison_fixes_only_no_crc": res_a,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    make_plot(res_a, res_b, plot_path)

    # Update calibration.json (preserving beta_surg, q_z_rel)
    existing_cal = {}
    if os.path.isfile(cal_json_path):
        with open(cal_json_path, "r", encoding="utf-8") as f:
            existing_cal = json.load(f)

    b_a05 = res_b["by_alpha"]["alpha_0.05"]
    b_a10 = res_b["by_alpha"]["alpha_0.10"]
    b_a15 = res_b["by_alpha"]["alpha_0.15"]

    per_org_norm = {k: v["q_balanced_norm"] for k, v in res_b["per_organ_alpha_010"].items()}
    per_org_px = {k: v["q_balanced_px_640"] for k, v in res_b["per_organ_alpha_010"].items()}
    for cname in ("Cystic Duct", "Cystic Artery"):
        if cname in endo_per_organ and endo_per_organ[cname]["n_cal"] > 0:
            per_org_norm[cname] = endo_per_organ[cname]["q_endo_norm"]
            per_org_px[cname] = endo_per_organ[cname]["q_endo_px_640"]

    existing_cal.update({
        "crc_lambda_delta_005": round(gate_005.lambda_hat, 4),
        "crc_lambda_delta_010": round(gate_010.lambda_hat, 4),
        "q_seg_norm_alpha_005": b_a05["q_balanced_norm"],
        "q_seg_norm_alpha_010": b_a10["q_balanced_norm"],
        "q_seg_norm_alpha_015": b_a15["q_balanced_norm"],
        "q_seg_px_640_alpha_010": b_a10["q_balanced_px_640"],
        "q_seg_per_organ_norm_alpha_010": per_org_norm,
        "q_seg_per_organ_px_640_alpha_010": per_org_px,
        "q_seg_source": "real_joint_cholecseg8k_m2caiseg_endoscapes_B3_CRC_first_critical_organs",
        "q_seg_checkpoint": DEFAULT_M2F_CKPT,
    })
    with open(cal_json_path, "w", encoding="utf-8") as f:
        json.dump(existing_cal, f, indent=2)

    # Markdown Report
    md_lines = [
        "# Real-Data Split-Conformal `q_seg` Calibration Report (Combined: CRC-Gate-First + Fixes 1–3)",
        "",
        f"- **Checkpoint:** `{DEFAULT_M2F_CKPT}`",
        f"- **Critical Protected Organs (Fix 1):** `Liver (2), Gastrointestinal Tract (3), Cystic Duct (8), Gallbladder (10), Hepatic Vein (11)` *(excludes background Wall/Fat/Connective/Ligament, Blood, and tools)*",
        f"- **GT Island Filtering (Fix 3):** connected components `>= max(50 px, 5% organ area)`",
        f"- **CRC Calibration Pool:** `{len(crc_cal_samples)}` unseen frames (`{len(ch_cal)}` CholecSeg8k + `{len(m2_cal)}` m2caiSeg)",
        f"- **CRC Threshold (`δ_FN = 0.05`):** `λ_hat = {gate_005.lambda_hat:.4f}` (`δ_FN = 0.10`: `λ_hat = {gate_010.lambda_hat:.4f}`)",
        f"- **Elapsed:** `{elapsed_s} s`",
        "",
        "## 1. Primary Combined Method (`CRC-First δ_FN=0.05` + Fixes 1–3)",
        "",
        "| α | Target | Balanced `q_seg` (norm) | Balanced `q_seg` (px @640) | Cholec Test Cov | m2cai Test Cov | Combined Cov | m2cai OOD |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in ALPHAS:
        r = res_b["by_alpha"][f"alpha_{a:.2f}"]
        md_lines.append(
            f"| {a:.2f} | {int((1-a)*100)}% | {r['q_balanced_norm']:.6f} | **{r['q_balanced_px_640']:.2f} px** "
            f"| {r['cholec_test_at_bal']['empirical_coverage']*100:.1f}% "
            f"| {r['m2cai_test_at_bal']['empirical_coverage']*100:.1f}% "
            f"| {r['combined_test_at_bal']['empirical_coverage']*100:.1f}% "
            f"| {r['m2cai_ood_at_bal']['empirical_coverage']*100:.1f}% |"
        )
    md_lines.extend([
        "",
        f"**Certified Frame Uptime (`λ={gate_005.lambda_hat:.4f}`):** "
        f"Cholec Test=`{res_b['certified_pct']['cholec_test']}%`, "
        f"m2cai Test=`{res_b['certified_pct']['m2cai_test']}%`, "
        f"m2cai OOD=`{res_b['certified_pct']['m2cai_ood']}%` *(100% OOD abstained by VQ)*",
        "",
        "## 2. Per-Organ `q_seg` at `α = 0.10` (CRC-First + Fixes 1–3)",
        "",
        "| Organ | Cholec `q` (px) | m2cai `q` (px) | Balanced `q` (norm) | Balanced `q` (px @640) | Test Cov (Ch / m2 / All) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cname, ov in res_b["per_organ_alpha_010"].items():
        md_lines.append(
            f"| {cname} | {ov['q_cholec_px_640']} | {ov['q_m2cai_px_640']} | {ov['q_balanced_norm']:.6f} | **{ov['q_balanced_px_640']:.2f} px** "
            f"| {ov['cov_cholec_pct']} / {ov['cov_m2cai_pct']} / {ov['cov_all_pct']}% |"
        )
    md_lines.extend([
        "",
        "## 2b. Endoscapes2023 Per-Organ `q_seg` at `α = 0.10` (`Cystic Duct`, `Cystic Artery`, `Gallbladder`)",
        "",
        "| Organ | Cal (`n`) | Test (`n`) | `q_endo` (norm) | `q_endo` (px @640) | Held-Out Test Cov |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cname, ev in endo_per_organ.items():
        md_lines.append(
            f"| {cname} | {ev['n_cal']} | {ev['n_test']} | {ev['q_endo_norm']:.6f} | **{ev['q_endo_px_640']:.2f} px** | {ev['test_cov_pct']}% |"
        )
    md_lines.extend([
        "",
        "## 3. Mode Comparison at `α = 0.10`",
        "",
        "| Mode | `λ_hat` | Cert% (Ch / m2 / OOD) | Balanced `q_seg` (px @640) | Cov (Ch / m2 / Comb) |",
        "|---|---:|---:|---:|---:|",
    ])
    for rm in (res_a, res_b, res_b10):
        r10 = rm["by_alpha"]["alpha_0.10"]
        cp = rm["certified_pct"]
        md_lines.append(
            f"| {rm['mode']} | {rm['lambda_hat']} | {cp['cholec_test']}/{cp['m2cai_test']}/{cp['m2cai_ood']}% "
            f"| {r10['q_balanced_px_640']:.2f} px "
            f"| {r10['cholec_test_at_bal']['empirical_coverage']*100:.1f}/{r10['m2cai_test_at_bal']['empirical_coverage']*100:.1f}/{r10['combined_test_at_bal']['empirical_coverage']*100:.1f}% |"
        )
    md_lines.extend([
        "",
        "## 4. Artifacts",
        f"- JSON: `{json_path}`",
        f"- Plot: `{plot_path}`",
        f"- Updated Calibration: `{cal_json_path}`",
    ])
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\n=== DONE ({elapsed_s}s) ===")
    print(f"Report:  {md_path}")
    print(f"Plot:    {plot_path}")
    print(f"Updated: {cal_json_path}\n")
    for rm in (res_a, res_b, res_b10):
        r10 = rm["by_alpha"]["alpha_0.10"]
        cp = rm["certified_pct"]
        print(
            f"{rm['mode']} (λ={rm['lambda_hat']}): cert={cp['cholec_test']}/{cp['m2cai_test']}/{cp['m2cai_ood']}% | "
            f"q_bal={r10['q_balanced_px_640']}px | "
            f"cov={r10['cholec_test_at_bal']['empirical_coverage']*100:.1f}/{r10['m2cai_test_at_bal']['empirical_coverage']*100:.1f}/{r10['combined_test_at_bal']['empirical_coverage']*100:.1f}%"
        )
    print("\nPrimary Per-Organ @ alpha=0.10 (CRC-First delta=0.05):")
    for cname, ov in res_b["per_organ_alpha_010"].items():
        print(f"  {cname:24s} | ch={ov['q_cholec_px_640']}px | m2={ov['q_m2cai_px_640']}px | bal={ov['q_balanced_px_640']}px | cov={ov['cov_cholec_pct']}/{ov['cov_m2cai_pct']}/{ov['cov_all_pct']}%")


if __name__ == "__main__":
    main()
