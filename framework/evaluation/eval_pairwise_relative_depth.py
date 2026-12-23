#!/usr/bin/env python3
"""Standalone Experiment: Pairwise Relative-Depth Calibration vs. Independent q_Z.

Tests:
  1. SCARED-C (25 keyframes, 5 subjects, 5-fold LOSO):
     Calibrates within-frame pairwise relative-depth bounds (`q_s`, `q_dZ_rel`, `q_pair_abs`)
     at alpha=0.10 and compares 3D pairwise Delta_d_conf (mm) and empirical coverage against
     independent global q_Z = 0.61528.
  2. CholecT50 Part B (900 real PNGs, B3 + C2_F1_F2_F3a):
     Re-tests High-Risk Recall, Benign Target FAR, Benign Low-Risk FAR, Youden's J, and
     per-organ recall under Independent q_Z vs. Pairwise Decomposed vs. Pairwise Direct.
  3. ImitateCholec Zero-Origin 3D Tool Tracking (16 demos, 3,455 frames):
     Re-tests distal + EMA_0.25 3D RMSE (mm) and compares 3D trajectory uncertainty tube
     radius (mm) & empirical coverage under Independent q_Z vs. Pairwise Relative-Depth.

Outputs saved under `/additional_storage/storage2/gaurav/ijcai2027_results/pairwise_relative_depth/`:
  - `pairwise_relative_depth_report.md`
  - `pairwise_relative_depth_report.json`
  - `pairwise_relative_depth_comparison.png`
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.segmentation import AnatomySegmenter
from framework.components.clinical_kg.clinical_kg_v2 import ClinicalRulebaseV2, OrganSceneObs
from framework.components.conformal_calibration.calibrate_real_depth_scared_c import (
    Z_MAX_M,
    Z_MIN_M,
    discover_scared_c_keyframes,
    infer_dares,
    load_dares,
    load_gt_depth_m,
)
from framework.components.conformal_calibration.conformal_calibrator import split_conformal_quantile
from framework.components.depth_maintenance.depth_maintenance import DepthMaintenance
from framework.components.organ_anchors.organ_anchors import StickyOrganAnchorExtractor
from framework.components.tool_tracking.tool_tracker import V8YOLOToolTracker
from framework.evaluation.eval_cholect50_real import (
    CAL_JSON_PATH,
    DATASET_ROOT as CT50_ROOT,
    _nearest_mask_pixel,
    select_and_download_900,
)
from framework.evaluation.eval_imitatecholec_full_ablation import (
    EMA3DFilter,
    evaluate_combo,
    extract_full_length_streams,
    select_longest_demo_per_subtask,
)

OUT_DIR = os.path.join(RESULTS_ROOT, "pairwise_relative_depth")
PAIRS_PER_KEYFRAME = 400
ALPHA = 0.10


def _scared_c_pairwise_loso(dares_model, device: str) -> dict:
    items = discover_scared_c_keyframes()
    rng = np.random.default_rng(2027)

    # Group keyframes by subject
    by_sub: Dict[str, List[dict]] = {}
    for it in items:
        bgr = cv2.imread(it.img_path)
        gt_m = load_gt_depth_m(it.tiff_path)
        if bgr is None or gt_m is None:
            continue
        raw_m = infer_dares(dares_model, bgr, device=device)
        h, w = gt_m.shape[:2]
        if raw_m.shape[:2] != (h, w):
            raw_m = cv2.resize(raw_m, (w, h), interpolation=cv2.INTER_LINEAR)
        valid = (gt_m > Z_MIN_M) & (gt_m < Z_MAX_M) & np.isfinite(raw_m) & (raw_m > 1e-6)
        ys, xs = np.where(valid)
        if len(ys) < PAIRS_PER_KEYFRAME * 2:
            continue

        # Scale intrinsics to image width (SCARED-C is 1280x1024; 381.4 * w/640 or 1035.3)
        fx = 1035.3 * (w / 1280.0)
        fy = 1035.3 * (h / 1024.0)
        cx, cy = w * 0.5, h * 0.5

        idx1 = rng.integers(0, len(ys), size=PAIRS_PER_KEYFRAME)
        idx2 = rng.integers(0, len(ys), size=PAIRS_PER_KEYFRAME)
        u1, v1 = xs[idx1].astype(np.float64), ys[idx1].astype(np.float64)
        u2, v2 = xs[idx2].astype(np.float64), ys[idx2].astype(np.float64)
        xn1, yn1 = (u1 - cx) / fx, (v1 - cy) / fy
        xn2, yn2 = (u2 - cx) / fx, (v2 - cy) / fy

        z1_gt = gt_m[ys[idx1], xs[idx1]].astype(np.float64)
        z2_gt = gt_m[ys[idx2], xs[idx2]].astype(np.float64)
        z1_raw = raw_m[ys[idx1], xs[idx1]].astype(np.float64)
        z2_raw = raw_m[ys[idx2], xs[idx2]].astype(np.float64)

        # Frame-level pixel sample for beta_surg & per-frame scale s_i
        pix_idx = rng.choice(len(ys), size=min(2000, len(ys)), replace=False)
        gt_pix = gt_m[ys[pix_idx], xs[pix_idx]].astype(np.float64)
        raw_pix = raw_m[ys[pix_idx], xs[pix_idx]].astype(np.float64)

        by_sub.setdefault(it.subject_id, []).append({
            "keyframe_id": it.keyframe_id,
            "gt_pix": gt_pix,
            "raw_pix": raw_pix,
            "xn1": xn1, "yn1": yn1, "xn2": xn2, "yn2": yn2,
            "z1_gt": z1_gt, "z2_gt": z2_gt,
            "z1_raw": z1_raw, "z2_raw": z2_raw,
        })

    sub_ids = sorted(by_sub.keys())
    folds = []
    indep_q_z_fixed = 0.61528

    for test_sid in sub_ids:
        train_kfs = [kf for sid in sub_ids if sid != test_sid for kf in by_sub[sid]]
        test_kfs = by_sub[test_sid]

        # Fit beta_surg strictly on training subjects
        ratios = np.concatenate([kf["gt_pix"] / kf["raw_pix"] for kf in train_kfs])
        beta = float(np.median(ratios))

        # Training per-frame shared scale s_i = median(Z_gt / (beta * Z_raw))
        train_s_errs = []
        train_rel_dz_errs = []
        train_pair_abs_errs = []
        for kf in train_kfs:
            s_i = float(np.median(kf["gt_pix"] / (beta * kf["raw_pix"])))
            train_s_errs.append(abs(s_i - 1.0))

            z1_p, z2_p = beta * kf["z1_raw"], beta * kf["z2_raw"]
            dz_gt = kf["z1_gt"] - kf["z2_gt"]
            dz_pred_scaled = s_i * (z1_p - z2_p)
            train_rel_dz_errs.append(np.abs(dz_gt - dz_pred_scaled))

            p1_gt = np.stack([kf["xn1"] * kf["z1_gt"], kf["yn1"] * kf["z1_gt"], kf["z1_gt"]], axis=1)
            p2_gt = np.stack([kf["xn2"] * kf["z2_gt"], kf["yn2"] * kf["z2_gt"], kf["z2_gt"]], axis=1)
            p1_p = np.stack([kf["xn1"] * z1_p, kf["yn1"] * z1_p, z1_p], axis=1)
            p2_p = np.stack([kf["xn2"] * z2_p, kf["yn2"] * z2_p, z2_p], axis=1)
            d_gt = np.linalg.norm(p1_gt - p2_gt, axis=1)
            d_p = np.linalg.norm(p1_p - p2_p, axis=1)
            train_pair_abs_errs.append(np.maximum(0.0, d_p - d_gt))

        q_s = split_conformal_quantile(np.array(train_s_errs, dtype=np.float64), ALPHA / 2.0)
        q_dz_rel = split_conformal_quantile(np.concatenate(train_rel_dz_errs), ALPHA / 2.0)
        q_pair_abs = split_conformal_quantile(np.concatenate(train_pair_abs_errs), ALPHA)

        # Evaluate on held-out test subject
        d_indep_list, cov_indep_list = [], []
        d_decomp_list, cov_decomp_list = [], []
        d_direct_list, cov_direct_list = [], []

        for kf in test_kfs:
            z1_p, z2_p = beta * kf["z1_raw"], beta * kf["z2_raw"]
            p1_gt = np.stack([kf["xn1"] * kf["z1_gt"], kf["yn1"] * kf["z1_gt"], kf["z1_gt"]], axis=1)
            p2_gt = np.stack([kf["xn2"] * kf["z2_gt"], kf["yn2"] * kf["z2_gt"], kf["z2_gt"]], axis=1)
            p1_p = np.stack([kf["xn1"] * z1_p, kf["yn1"] * z1_p, z1_p], axis=1)
            p2_p = np.stack([kf["xn2"] * z2_p, kf["yn2"] * z2_p, z2_p], axis=1)
            d_gt = np.linalg.norm(p1_gt - p2_gt, axis=1)
            d_p = np.linalg.norm(p1_p - p2_p, axis=1)

            # 1. Independent q_Z depth uncertainty term
            dd_indep = indep_q_z_fixed * (
                z1_p * np.sqrt(kf["xn1"] ** 2 + kf["yn1"] ** 2 + 1.0)
                + z2_p * np.sqrt(kf["xn2"] ** 2 + kf["yn2"] ** 2 + 1.0)
            )
            d_indep_list.append(dd_indep)
            cov_indep_list.append(d_gt >= (d_p - dd_indep))

            # 2. Pairwise Decomposed: q_s * d_hat + q_dz_rel
            dd_decomp = q_s * d_p + q_dz_rel
            d_decomp_list.append(dd_decomp)
            cov_decomp_list.append(d_gt >= (d_p - dd_decomp))

            # 3. Pairwise Direct: q_pair_abs
            dd_direct = np.full_like(d_p, q_pair_abs)
            d_direct_list.append(dd_direct)
            cov_direct_list.append(d_gt >= (d_p - dd_direct))

        di = np.concatenate(d_indep_list) * 1000.0
        dd = np.concatenate(d_decomp_list) * 1000.0
        dr = np.concatenate(d_direct_list) * 1000.0
        folds.append({
            "test_subject": test_sid,
            "beta_surg": round(beta, 5),
            "q_s": round(q_s, 4),
            "q_dz_rel_mm": round(q_dz_rel * 1000.0, 2),
            "q_pair_abs_mm": round(q_pair_abs * 1000.0, 2),
            "indep_mean_dd_mm": round(float(np.mean(di)), 2),
            "indep_cov_pct": round(float(np.mean(np.concatenate(cov_indep_list))) * 100.0, 2),
            "decomp_mean_dd_mm": round(float(np.mean(dd)), 2),
            "decomp_cov_pct": round(float(np.mean(np.concatenate(cov_decomp_list))) * 100.0, 2),
            "direct_mean_dd_mm": round(float(np.mean(dr)), 2),
            "direct_cov_pct": round(float(np.mean(np.concatenate(cov_direct_list))) * 100.0, 2),
        })

    agg = {
        "n_subjects": len(folds),
        "pairs_per_kf": PAIRS_PER_KEYFRAME,
        "mean_q_s": round(float(np.mean([f["q_s"] for f in folds])), 4),
        "mean_q_dz_rel_mm": round(float(np.mean([f["q_dz_rel_mm"] for f in folds])), 2),
        "mean_q_pair_abs_mm": round(float(np.mean([f["q_pair_abs_mm"] for f in folds])), 2),
        "indep_mean_dd_mm": round(float(np.mean([f["indep_mean_dd_mm"] for f in folds])), 2),
        "indep_cov_pct": round(float(np.mean([f["indep_cov_pct"] for f in folds])), 2),
        "decomp_mean_dd_mm": round(float(np.mean([f["decomp_mean_dd_mm"] for f in folds])), 2),
        "decomp_cov_pct": round(float(np.mean([f["decomp_cov_pct"] for f in folds])), 2),
        "direct_mean_dd_mm": round(float(np.mean([f["direct_mean_dd_mm"] for f in folds])), 2),
        "direct_cov_pct": round(float(np.mean([f["direct_cov_pct"] for f in folds])), 2),
    }
    return {"aggregate": agg, "folds": folds}


def _cholect50_part_b_pairwise(dares_model, device: str, q_s: float, q_dz_rel_m: float, q_pair_abs_m: float) -> dict:
    with open(CAL_JSON_PATH, "r", encoding="utf-8") as f:
        cal = json.load(f)
    q_seg = float(cal["q_seg_norm_alpha_010"])
    beta_surg = float(cal["depth_calibration_models"]["dares"]["beta_surg"])
    q_z_cal = float(cal["depth_calibration_models"]["dares"]["q_z_rel_alpha_010"])

    with open(os.path.join(CT50_ROOT, "samples.json"), "r", encoding="utf-8") as f:
        raw_s = json.load(f)
    samples = raw_s.get("samples", raw_s) if isinstance(raw_s, dict) else raw_s
    items = select_and_download_900(samples)

    seg = AnatomySegmenter(device=device)
    seg.load()
    dmaint = DepthMaintenance(beta_surg=beta_surg, q_z=q_z_cal)
    yolo = V8YOLOToolTracker()
    anchor_ext = StickyOrganAnchorExtractor()

    configs = {
        "Indep_qZ_0615": ("indep", q_z_cal),
        "Pairwise_Decomp": ("decomp", 0.0),
        "Pairwise_Direct": ("direct", 0.0),
        "Nominal_qZ_015": ("indep", 0.15),
    }
    strata = ("high_risk_hazard", "benign_target_landmark", "benign_low_risk")
    tot = {s: 0 for s in strata}
    hits = {c: {s: 0 for s in strata} for c in configs}
    dd_vals: Dict[str, List[float]] = {c: [] for c in configs}
    per_org: Dict[str, Dict[str, List[int]]] = {c: {} for c in configs}
    oar_filter_targets = {"Gastrointestinal Tract", "Hepatic Vein"}
    tier_rank = {"NONE": 0, "ADVISORY": 1, "CRITICAL": 2}
    sqrt2 = math.sqrt(2.0)

    kg_objs = {c: ClinicalRulebaseV2(mode="v8_R1_R6") for c in configs}

    for it in items:
        bgr = cv2.imread(it["local_path"])
        if bgr is None:
            continue
        bgr = cv2.resize(bgr, (640, 480))
        st = it["stratum"]
        tot[st] += 1

        preds = seg.segment(bgr)
        dm = infer_dares(dares_model, bgr, device=device)
        yolo._tracks.clear()
        ts_list = yolo.predict_frame(bgr)
        if ts_list:
            ts_sorted = sorted(ts_list, key=lambda t: t.confidence, reverse=True)
            tools_info = [
                (
                    t.tool_class,
                    float(t.tip_xy[0]),
                    float(t.tip_xy[1]),
                    dmaint.query_anchor_depth(dm, "Tool", "active", float(t.tip_xy[0]), float(t.tip_xy[1])).z_m,
                )
                for t in ts_sorted
            ]
        else:
            t_cls = it["gt_insts"][0] if it["gt_insts"] else "L-Hook"
            tools_info = [(t_cls, 320.0, 240.0, dmaint.query_anchor_depth(dm, "Tool", "active", 320.0, 240.0).z_m)]

        filtered_preds = []
        for pred in preds:
            area_frac = float(pred.area_px) / float(640 * 480)
            if pred.class_name in oar_filter_targets and (area_frac < 0.005 or float(pred.confidence) < 0.50):
                continue
            oa = anchor_ext.extract(pred.class_name, pred.mask)
            if oa is None or not oa.anchors:
                continue
            filtered_preds.append((pred, area_frac))

        for cname, (ctype, qz_val) in configs.items():
            best_rank = 0
            kg_obj = kg_objs[cname]
            for tool_cls, u, v, tool_z in tools_info:
                tx_n, ty_n = (u - 320.0) / 381.4, (v - 240.0) / 381.4
                organ_obs: List[OrganSceneObs] = []
                for pred, area_frac in filtered_preds:
                    nu, nv = _nearest_mask_pixel(pred.mask, u, v)
                    nz = dmaint.query_anchor_depth(dm, pred.class_name, "nearest_px", nu, nv).z_m
                    nx_n, ny_n = (nu - 320.0) / 381.4, (nv - 240.0) / 381.4
                    dist_3d = float(np.linalg.norm([nx_n * nz - tx_n * tool_z, ny_n * nz - ty_n * tool_z, nz - tool_z]))

                    if ctype == "indep":
                        eff_dist = dist_3d
                        eff_qz = qz_val
                        dd_tot = (
                            sqrt2 * q_seg * (nz * (1.0 + qz_val) + tool_z * (1.0 + qz_val))
                            + qz_val * (nz * math.sqrt(nx_n ** 2 + ny_n ** 2 + 1.0) + tool_z * math.sqrt(tx_n ** 2 + ty_n ** 2 + 1.0))
                        )
                    else:
                        dd_lat = sqrt2 * q_seg * (nz + tool_z)
                        dd_depth = (q_s * dist_3d + q_dz_rel_m) if ctype == "decomp" else q_pair_abs_m
                        dd_tot = dd_lat + dd_depth
                        eff_dist = max(0.0, dist_3d - dd_depth)
                        eff_qz = 0.0

                    dd_vals[cname].append(dd_tot * 100.0)
                    organ_obs.append(
                        OrganSceneObs(
                            name=pred.class_name,
                            x_norm=(nx_n, ny_n),
                            z_m=nz,
                            dist_3d_m=eff_dist,
                            area_frac=area_frac,
                        )
                    )
                res = kg_obj.evaluate(
                    tool_class=tool_cls,
                    organs=organ_obs,
                    tool_x_norm=(tx_n, ty_n),
                    tool_z_m=tool_z,
                    q_seg=q_seg,
                    q_z=eff_qz,
                    bypass_persistence=True,
                )
                best_rank = max(best_rank, tier_rank.get(res.oar_alert_tier, 0))

            fired = 1 if best_rank > 0 else 0
            hits[cname][st] += fired
            if st == "high_risk_hazard":
                for targ in set(it["gt_raw_targs"]):
                    per_org[cname].setdefault(targ, []).append(fired)

    summary = {}
    for cname in configs:
        hr_rec = round(100.0 * hits[cname]["high_risk_hazard"] / max(tot["high_risk_hazard"], 1), 2)
        bt_far = round(100.0 * hits[cname]["benign_target_landmark"] / max(tot["benign_target_landmark"], 1), 2)
        bl_far = round(100.0 * hits[cname]["benign_low_risk"] / max(tot["benign_low_risk"], 1), 2)
        mean_far = round(0.5 * (bt_far + bl_far), 2)
        summary[cname] = {
            "high_risk_recall_pct": hr_rec,
            "benign_target_far_pct": bt_far,
            "benign_low_risk_far_pct": bl_far,
            "mean_far_pct": mean_far,
            "youden_j": round(hr_rec - mean_far, 2),
            "mean_delta_d_conf_cm": round(float(np.mean(dd_vals[cname])), 2) if dd_vals[cname] else 0.0,
            "per_organ_recall_pct": {
                k: round(100.0 * float(np.mean(v)), 2) for k, v in sorted(per_org[cname].items())
            },
        }
    return summary


def _imitatecholec_zero_origin_pairwise(dares_model, device: str, q_s: float, q_dz_rel_m: float) -> dict:
    with open(CAL_JSON_PATH, "r", encoding="utf-8") as f:
        cal = json.load(f)
    beta_surg = float(cal["depth_calibration_models"]["dares"]["beta_surg"])
    q_z_cal = float(cal["depth_calibration_models"]["dares"]["q_z_rel_alpha_010"])

    demos = select_longest_demo_per_subtask()
    yolo = V8YOLOToolTracker()
    streams, skipped = extract_full_length_streams(demos, yolo._yolo, dares_model, beta_surg, q_z_cal, device)
    distal_streams = streams["distal"]

    overall, _, demo_curves, _ = evaluate_combo("distal", "EMA_0.25", lambda: EMA3DFilter(alpha=0.25), distal_streams)

    r_indep_mm = []
    r_pair_mm = []
    cov_indep = []
    cov_pair = []

    for st in distal_streams:
        demo_key = st["demo"]
        if demo_key not in demo_curves:
            continue
        dG = demo_curves[demo_key]["dG"]  # mm
        dP = demo_curves[demo_key]["dP"]  # mm
        err = np.linalg.norm(dG - dP, axis=1)

        # Raw Z estimates (m) for independent q_Z tube vs pairwise relative-depth tube
        flt = EMA3DFilter(alpha=0.25)
        p_m = []
        prev_t = None
        for t_s, _, meas_3d in st["seq"]:
            dt = (t_s - prev_t) if prev_t is not None else 0.04
            prev_t = t_s
            est = flt.step(meas_3d, dt=dt)
            if est is not None:
                p_m.append(est)
        P_m = np.asarray(p_m)
        n = min(len(err), len(P_m))
        z_t = np.maximum(P_m[:n, 2], 0.01)
        z_0 = max(float(P_m[0, 2]), 0.01)
        ri = q_z_cal * (z_t + z_0) * 1000.0
        rp = q_s * np.linalg.norm(dP[:n], axis=1) + q_dz_rel_m * 1000.0
        r_indep_mm.append(ri)
        r_pair_mm.append(rp)
        cov_indep.append(err[:n] <= ri)
        cov_pair.append(err[:n] <= rp)

    return {
        "n_demos": overall["n_demos"],
        "skipped": len(skipped),
        "zero_origin_rmse_mm": round(overall["zero_origin_rmse_mm"], 2),
        "step_median_err_mm": round(overall["step_median_err_mm"], 2),
        "mean_path_ratio": round(overall["mean_path_ratio"], 2),
        "indep_tube_mean_radius_mm": round(float(np.mean(np.concatenate(r_indep_mm))), 2),
        "indep_tube_coverage_pct": round(float(np.mean(np.concatenate(cov_indep))) * 100.0, 2),
        "pairwise_tube_mean_radius_mm": round(float(np.mean(np.concatenate(r_pair_mm))), 2),
        "pairwise_tube_coverage_pct": round(float(np.mean(np.concatenate(cov_pair))) * 100.0, 2),
    }


def _make_plot(scared: dict, ct50: dict, imit: dict, out_png: str) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=200)

    # Panel 1: SCARED-C Pairwise Delta_d_conf & Coverage
    agg = scared["aggregate"]
    m1 = ["Indep.\n(q_Z=0.615)", "Pairwise\nDecomp.", "Pairwise\nDirect"]
    dd1 = [agg["indep_mean_dd_mm"], agg["decomp_mean_dd_mm"], agg["direct_mean_dd_mm"]]
    cov1 = [agg["indep_cov_pct"], agg["decomp_cov_pct"], agg["direct_cov_pct"]]
    x1 = np.arange(len(m1))
    b1 = ax1.bar(x1, dd1, 0.50, color=["#7f8c8d", "#1f77b4", "#2ca02c"], edgecolor="#1b2631")
    for b, c in zip(b1, cov1):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f} mm\n({c:.1f}% cov)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(m1, fontsize=8.5)
    ax1.set_ylim(0, max(dd1) * 1.25)
    ax1.set_ylabel("Mean Depth Bound $\\Delta d_{\\mathrm{depth}}$ (mm) $\\downarrow$")
    ax1.set_title("SCARED-C LOSO Pairwise Bound", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    # Panel 2: CholecT50 Part B Recall vs Mean FAR & Youden's J
    cfgs = ["Indep_qZ_0615", "Pairwise_Decomp", "Pairwise_Direct", "Nominal_qZ_015"]
    clabels = ["Indep.\n(0.615)", "Pairwise\nDecomp.", "Pairwise\nDirect", "Nominal\n(0.15)"]
    recs = [ct50[c]["high_risk_recall_pct"] for c in cfgs]
    fars = [ct50[c]["mean_far_pct"] for c in cfgs]
    js = [ct50[c]["youden_j"] for c in cfgs]
    x2 = np.arange(len(cfgs))
    w = 0.35
    br = ax2.bar(x2 - w / 2, recs, w, label="High-Risk Recall %", color="#1f77b4")
    bf = ax2.bar(x2 + w / 2, fars, w, label="Mean Benign FAR %", color="#ff7f0e")
    for i, (r, f_v, jv) in enumerate(zip(recs, fars, js)):
        ax2.text(x2[i], max(r, f_v) + 2.0, f"J={jv:+.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1b5e20")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(clabels, fontsize=8.2)
    ax2.set_ylim(0, 88)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("CholecT50 Part B (900 Real Frames)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.0)

    # Panel 3: ImitateCholec 3D Zero-Origin Tube Radius & Coverage
    m3 = ["Indep. q_Z=0.615", "Pairwise Rel-Depth"]
    rad3 = [imit["indep_tube_mean_radius_mm"], imit["pairwise_tube_mean_radius_mm"]]
    cov3 = [imit["indep_tube_coverage_pct"], imit["pairwise_tube_coverage_pct"]]
    x3 = np.arange(len(m3))
    b3 = ax3.bar(x3, rad3, 0.45, color=["#7f8c8d", "#2ca02c"], edgecolor="#1b2631")
    for b, c in zip(b3, cov3):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.1f} mm\n({c:.1f}% cov)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax3.axhline(imit["zero_origin_rmse_mm"], linestyle="--", color="#d62728", linewidth=1.4, label=f"Point RMSE = {imit['zero_origin_rmse_mm']:.2f} mm")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(m3, fontsize=8.8)
    ax3.set_ylim(0, max(rad3) * 1.25)
    ax3.set_ylabel("Mean 3D Uncertainty Radius (mm) $\\downarrow$")
    ax3.set_title("ImitateCholec 3D Zero-Origin Tube", fontweight="bold")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda"
    dares = load_dares(device=device)

    print("[1/3] Running SCARED-C 5-fold LOSO Pairwise Relative-Depth Calibration...", flush=True)
    scared = _scared_c_pairwise_loso(dares, device)
    agg = scared["aggregate"]
    print(f"  SCARED-C LOSO -> q_s={agg['mean_q_s']}, q_dZ_rel={agg['mean_q_dz_rel_mm']}mm, q_pair_abs={agg['mean_q_pair_abs_mm']}mm", flush=True)

    print("[2/3] Running CholecT50 Part B (900 real PNGs, B3 + C2)...", flush=True)
    ct50 = _cholect50_part_b_pairwise(
        dares, device, agg["mean_q_s"], agg["mean_q_dz_rel_mm"] / 1000.0, agg["mean_q_pair_abs_m"] if "mean_q_pair_abs_m" in agg else agg["mean_q_pair_abs_mm"] / 1000.0
    )
    print(f"  CholecT50 Part B -> {json.dumps(ct50, indent=2)}", flush=True)

    print("[3/3] Running ImitateCholec Zero-Origin 3D Tool Tracking (16 demos, 3,455 frames)...", flush=True)
    imit = _imitatecholec_zero_origin_pairwise(dares, device, agg["mean_q_s"], agg["mean_q_dz_rel_mm"] / 1000.0)
    print(f"  ImitateCholec -> {json.dumps(imit, indent=2)}", flush=True)

    plot_path = os.path.join(OUT_DIR, "pairwise_relative_depth_comparison.png")
    _make_plot(scared, ct50, imit, plot_path)

    elapsed_s = round(time.time() - t0, 2)
    payload = {"elapsed_s": elapsed_s, "scared_c_loso": scared, "cholect50_part_b": ct50, "imitatecholec_zero_origin": imit, "plot_path": plot_path}
    json_path = os.path.join(OUT_DIR, "pairwise_relative_depth_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    md = [
        "# Pairwise Relative-Depth Calibration Evaluation Report",
        f"**Elapsed:** `{elapsed_s} s` | **Target Alpha:** `0.10` (`90%` coverage) | **Core Files Modified:** None (Standalone Test)",
        "",
        "## 1. SCARED-C 5-Fold LOSO Pairwise Relative-Depth Calibration (`25` Keyframes, `5` Subjects)",
        "| Method | Depth Bound Formula | Mean $\\Delta d_{\\mathrm{depth}}$ (mm) $\\downarrow$ | Held-Out 3D Coverage (%) |",
        "|---|---|---:|---:|",
        f"| Independent `q_Z = 0.61528` | `q_Z * (Z1*norm1 + Z2*norm2)` | **{agg['indep_mean_dd_mm']} mm** | {agg['indep_cov_pct']}% |",
        f"| **Pairwise Decomposed (`q_s={agg['mean_q_s']}`, `q_dZ_rel={agg['mean_q_dz_rel_mm']} mm`)** | `q_s * d_hat + q_dZ_rel` | **{agg['decomp_mean_dd_mm']} mm** | **{agg['decomp_cov_pct']}%** |",
        f"| Pairwise Direct (`q_pair_abs={agg['mean_q_pair_abs_mm']} mm`) | `q_pair_abs` | **{agg['direct_mean_dd_mm']} mm** | {agg['direct_cov_pct']}% |",
        "",
        "## 2. CholecT50 Part B Re-Evaluation (`900` Real PNGs, `B3 + C2_F1_F2_F3a`)",
        "| Config | Mean $\\Delta d_{\\mathrm{conf}}$ (cm) | High-Risk Recall $\\uparrow$ | Benign Target FAR $\\downarrow$ | Benign Low-Risk FAR $\\downarrow$ | Mean FAR $\\downarrow$ | Youden's $J$ $\\uparrow$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, r in ct50.items():
        md.append(f"| `{cname}` | {r['mean_delta_d_conf_cm']} cm | **{r['high_risk_recall_pct']}%** | {r['benign_target_far_pct']}% | {r['benign_low_risk_far_pct']}% | {r['mean_far_pct']}% | **{r['youden_j']:+.2f}** |")
    md.extend([
        "",
        "## 3. ImitateCholec Zero-Origin 3D Tool Tracking (`16` Demos, `3,455` Frames, `distal + EMA_0.25`)",
        f"- **Point-Estimate 3D RMSE:** **`{imit['zero_origin_rmse_mm']} mm`** (`Step Med = {imit['step_median_err_mm']} mm`, `Path Ratio = {imit['mean_path_ratio']}x`)",
        "| 3D Uncertainty Tube Method | Mean 3D Tube Radius (mm) $\\downarrow$ | Empirical 3D Trajectory Coverage (%) |",
        "|---|---:|---:|",
        f"| Independent `q_Z = 0.61528` | {imit['indep_tube_mean_radius_mm']} mm | {imit['indep_tube_coverage_pct']}% |",
        f"| **Pairwise Relative-Depth (`q_s={agg['mean_q_s']}`, `q_dZ_rel={agg['mean_q_dz_rel_mm']} mm`)** | **{imit['pairwise_tube_mean_radius_mm']} mm** | **{imit['pairwise_tube_coverage_pct']}%** |",
    ])
    md_path = os.path.join(OUT_DIR, "pairwise_relative_depth_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"DONE in {elapsed_s}s -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
