#!/usr/bin/env python3
"""Active Cholecystectomy Camera Compliance Evaluation on CholecTrack20/Testing.

Mines real human laparoscope movements (`Static, Up, Down, Left, Right, Zoom-in,
Zoom-out`) across all 8 unseen `CholecTrack20/Testing` videos (`VID01..VID111`)
using tool-masked background RANSAC similarity optical flow (`t -> t + 12` frames),
and evaluates 3 causal framework configurations at frame `t`:
  1. `Full_NeuroSym_Nominal` (balanced `q_seg = 0.183006`, `q_z = 0.61528`, all OARs)
  2. `Full_NeuroSym_Reframe` (calibrated per-organ/clip `q_seg`, `R4` lock)
  3. `Tool_IBVS_DARES_Shield` (`protected_anchors=[]`, pure tool-centering direction)

Saves detailed Markdown + JSON reports and 3 plots under
`/additional_storage/storage2/gaurav/ijcai2027_results/cholectrack20_camera_compliance/`.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.segmentation import AnatomySegmenter
from framework.components.clinical_kg.clinical_kg_v2 import (
    ClinicalRulebaseV2,
    OrganSceneObs,
)
from framework.components.conformal_calibration.calibrate_real_depth_scared_c import (
    infer_dares,
    load_dares,
)
from framework.components.depth_maintenance.depth_maintenance import DepthMaintenance
from framework.components.organ_anchors.organ_anchors import StickyOrganAnchorExtractor
from framework.components.safety_shield.safety_shield import (
    ConformalSafetyShield,
    ProtectedAnchor3D,
)
from framework.components.tool_tracking.tool_tracker import V8YOLOToolTracker
from framework.components.view_quality.view_quality import ViewQualityGate
from framework.evaluation.eval_autolaparo_task2 import (
    CLASS_NAMES,
    CX_EVAL,
    CY_EVAL,
    EVAL_H,
    EVAL_W,
    FX_EVAL,
    FY_EVAL,
    SHIELD_ACTIONS,
    compute_metrics,
    map_vel_to_autolaparo,
)

DATASET_ROOT = "/additional_storage/storage2/gaurav/datasets/CholecTrack20/Testing"
CAL_JSON_PATH = os.path.join(RESULTS_ROOT, "calibration", "calibration.json")
OUT_DIR = os.path.join(RESULTS_ROOT, "cholectrack20_camera_compliance")

MODES: List[str] = ["Full_NeuroSym_Nominal", "Full_NeuroSym_Reframe", "Tool_IBVS_DARES_Shield"]


def mine_gt_camera_motion(
    bgr0: np.ndarray,
    bgr1: np.ndarray,
    yolo_model,
) -> Optional[Tuple[int, float, float, float, int]]:
    """Mine human laparoscope motion (0..6, cam_dx, cam_dy, cam_dz, inliers) via tool-masked RANSAC."""
    g0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2GRAY)

    # Mask out circular black border + dilated YOLO tool bboxes on both frames
    bg_mask = (g0 >= 15).astype(np.uint8) * 255
    for frame in (bgr0, bgr1):
        res = yolo_model.predict(frame, conf=0.25, verbose=False)
        for r in res:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].cpu().numpy().tolist()]
                x1 = max(0, x1 - 25)
                y1 = max(0, y1 - 25)
                x2 = min(EVAL_W - 1, x2 + 25)
                y2 = min(EVAL_H - 1, y2 + 25)
                bg_mask[y1:y2 + 1, x1:x2 + 1] = 0

    pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=250, qualityLevel=0.01, minDistance=8, mask=bg_mask)
    if pts0 is None or len(pts0) < 30:
        return None

    pts1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None, winSize=(21, 21), maxLevel=3)
    if pts1 is None or st is None:
        return None
    good = st.reshape(-1) == 1
    p0 = pts0[good].reshape(-1, 2)
    p1 = pts1[good].reshape(-1, 2)
    if len(p0) < 30:
        return None

    M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inl is None:
        return None
    n_inl = int(np.sum(inl))
    if n_inl < 25 or (n_inl / float(len(p0))) < 0.50:
        return None

    scale = float(np.hypot(M[0, 0], M[1, 0]))
    tx = float(M[0, 2])
    ty = float(M[1, 2])

    cam_dx = -tx
    cam_dy = -ty
    cam_dz = scale - 1.0
    zoom_equiv_px = abs(cam_dz) * 240.0

    if max(abs(cam_dx), abs(cam_dy), zoom_equiv_px) < 6.0:
        lbl = 0  # Static
    elif zoom_equiv_px >= max(abs(cam_dx), abs(cam_dy)):
        lbl = 5 if cam_dz > 0 else 6  # Zoom-in / Zoom-out
    elif abs(cam_dx) >= abs(cam_dy):
        lbl = 4 if cam_dx > 0 else 3  # Right / Left
    else:
        lbl = 2 if cam_dy > 0 else 1  # Down / Up

    return lbl, cam_dx, cam_dy, cam_dz, n_inl


def compute_extended_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    gt_dxy: Sequence[Tuple[float, float]],
    pred_vxy: Sequence[Tuple[float, float]],
) -> dict:
    base = compute_metrics(y_true, y_pred)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)

    # 6-class safe-action accuracy (excluding GT Zoom-in=5, which safety shield never commands)
    safe_mask = yt != 5
    acc_6_safe = float(np.mean(yt[safe_mask] == yp[safe_mask])) if np.any(safe_mask) else 0.0

    # Continuous pan/tilt directional agreement on active GT pan/tilt transitions (1..4)
    pan_idx = [i for i, y in enumerate(yt) if y in (1, 2, 3, 4)]
    x_agree, y_agree, cos_pos = [], [], []
    for i in pan_idx:
        gx, gy = gt_dxy[i]
        px, py = pred_vxy[i]
        if abs(px) > 1e-6 and abs(gx) >= 3.0:
            x_agree.append(1.0 if np.sign(gx) == np.sign(px) else 0.0)
        if abs(py) > 1e-6 and abs(gy) >= 3.0:
            y_agree.append(1.0 if np.sign(gy) == np.sign(py) else 0.0)
        gn = float(np.hypot(gx, gy))
        pn = float(np.hypot(px, py))
        if gn > 1e-6 and pn > 1e-6:
            cos_pos.append(1.0 if ((gx * px + gy * py) / (gn * pn)) > 0.0 else 0.0)

    base.update(
        {
            "acc_6class_safe_pct": round(100.0 * acc_6_safe, 2),
            "n_safe_samples": int(np.sum(safe_mask)),
            "x_dir_agree_pct": round(100.0 * float(np.mean(x_agree)), 1) if x_agree else 0.0,
            "y_dir_agree_pct": round(100.0 * float(np.mean(y_agree)), 1) if y_agree else 0.0,
            "pan_2d_cos_gt0_pct": round(100.0 * float(np.mean(cos_pos)), 1) if cos_pos else 0.0,
            "n_pan_active": len(pan_idx),
        }
    )
    return base


def plot_confusion_matrices(metrics_by_mode: Dict[str, dict], out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.0), dpi=150)
    for ax, mode in zip(axes, MODES):
        cm = np.array(metrics_by_mode[mode]["confusion_matrix"])
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm.astype(float) / row_sums
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=8.0)
        ax.set_yticklabels(CLASS_NAMES, fontsize=8.0)
        ax.set_xlabel("Predicted Motion", fontweight="bold")
        ax.set_title(mode, fontweight="bold", fontsize=10.0)
        for i in range(7):
            for j in range(7):
                val = cm_norm[i, j]
                col = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({val*100:.0f}%)", ha="center", va="center", color=col, fontsize=6.8)
    axes[0].set_ylabel("Mined GT Human Camera Motion", fontweight="bold")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02, label="Row-Normalized Recall")
    fig.suptitle("CholecTrack20/Testing (8 Cholecystectomy Videos): Camera Motion Confusion Matrices", fontweight="bold", fontsize=12)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_individual_movements(metrics_by_mode: Dict[str, dict], out_path: str) -> None:
    colors = {
        "Full_NeuroSym_Nominal": "#1F77B4",
        "Full_NeuroSym_Reframe": "#2CA02C",
        "Tool_IBVS_DARES_Shield": "#FF7F0E",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=150, gridspec_kw={"width_ratios": [1.35, 1.15]})

    x1 = np.arange(len(CLASS_NAMES))
    w = 0.26
    for j, mode in enumerate(MODES):
        vals = [metrics_by_mode[mode]["per_class"][c]["recall_pct"] for c in CLASS_NAMES]
        bars = ax1.bar(x1 + (j - 1) * w, vals, width=w, label=mode, color=colors[mode])
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=6.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
    ax1.set_ylabel("Per-Movement Recall (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Individual Camera Movement Recall (%)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=7.8)

    agg_keys = [
        ("acc_7class_pct", "7-Class\nAcc"),
        ("acc_6class_safe_pct", "6-Class\nSafe"),
        ("acc_3class_coarse_pct", "3-Class\nCoarse"),
        ("acc_2class_move_static_pct", "2-Class\nMove/Static"),
        ("x_dir_agree_pct", "Pan X\nSign"),
        ("y_dir_agree_pct", "Tilt Y\nSign"),
        ("pan_2d_cos_gt0_pct", "Pan 2D\nCos>0"),
    ]
    x2 = np.arange(len(agg_keys))
    for j, mode in enumerate(MODES):
        vals = [metrics_by_mode[mode][k] for k, _ in agg_keys]
        bars = ax2.bar(x2 + (j - 1) * w, vals, width=w, label=mode, color=colors[mode])
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in agg_keys], fontsize=8.0)
    ax2.set_ylabel("Compliance (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("Overall & Pan/Tilt Directional Compliance", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.8)

    fig.suptitle("CholecTrack20 Active Cholecystectomy Camera Compliance Across All 7 Movements", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shield_actions(ac_nom: Dict[int, Counter], ac_ref: Dict[int, Counter], out_path: str) -> None:
    colors = {
        "Hold": "#7F7F7F",
        "CenterTool": "#1F77B4",
        "MultiOrganReframe": "#2CA02C",
        "PullBack": "#FF7F0E",
        "SafeRetreat": "#D62728",
    }
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=150, sharey=True)
    for ax, ac_map, title in [
        (axes[0], ac_nom, "Full_NeuroSym_Nominal (q_seg=0.183)"),
        (axes[1], ac_ref, "Full_NeuroSym_Reframe (q_seg=per-organ/clip + R4)"),
    ]:
        x = np.arange(7)
        bottom = np.zeros(7)
        for act in SHIELD_ACTIONS:
            vals = np.array([100.0 * ac_map[c][act] / max(sum(ac_map[c].values()), 1) for c in range(7)])
            ax.bar(x, vals, bottom=bottom, label=act, color=colors[act], alpha=0.9)
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, rotation=22, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 102)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Shield Action Share (%)")
    fig.suptitle("CholecTrack20 Shield Action Distribution by Mined GT Camera Movement", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(CAL_JSON_PATH, "r", encoding="utf-8") as f:
        cal = json.load(f)
    q_seg_bal = float(cal["q_seg_norm_alpha_010"])
    q_seg_clip = float(cal["q_seg_norm_clip"])
    q_seg_per_organ = cal.get("q_seg_per_organ_norm_alpha_010", {})
    beta_surg = float(cal["depth_calibration_models"]["dares"]["beta_surg"])
    q_z = float(cal["depth_calibration_models"]["dares"]["q_z_rel_alpha_010"])

    vq_gate = ViewQualityGate()
    seg = AnatomySegmenter(device=device)
    seg.load()
    dares = load_dares(device=device)
    dmaint = DepthMaintenance(beta_surg=beta_surg, q_z=q_z)
    yolo = V8YOLOToolTracker()  # default: tip_mode="distal", filter_mode="ema", ema_alpha=0.25
    kg = ClinicalRulebaseV2()
    shield = ConformalSafetyShield(fx=FX_EVAL, fy=FY_EVAL, width=EVAL_W, height=EVAL_H)

    videos = sorted(glob.glob(os.path.join(DATASET_ROOT, "*", "*.mp4")))
    print(f"Found {len(videos)} CholecTrack20/Testing videos. Mining transitions & evaluating on {device}...")

    y_true: List[int] = []
    gt_dxy: List[Tuple[float, float]] = []
    y_pred: Dict[str, List[int]] = {m: [] for m in MODES}
    pred_vxy: Dict[str, List[Tuple[float, float]]] = {m: [] for m in MODES}
    action_counts: Dict[str, Dict[int, Counter]] = {m: {c: Counter() for c in range(7)} for m in MODES}
    per_video: List[dict] = []

    lats_ms: List[float] = []
    total_candidates = 0
    tool_det_count = 0
    abstain_count = 0

    for vpath in videos:
        vname = os.path.basename(os.path.dirname(vpath))
        cap = cv2.VideoCapture(vpath)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_ts = np.linspace(0, max(0, n_frames - 14), 120, dtype=int)

        yolo._tracks.clear()
        yolo._next_id = 1
        anchor_tracker = StickyOrganAnchorExtractor()

        v_yt, v_yp_nom, v_yp_ref, v_yp_no = [], [], [], []
        for t_idx in sample_ts:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_idx))
            ok0, f0 = cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_idx + 12))
            ok1, f1 = cap.read()
            if not ok0 or not ok1 or f0 is None or f1 is None:
                continue
            bgr0 = cv2.resize(f0, (EVAL_W, EVAL_H))
            bgr1 = cv2.resize(f1, (EVAL_W, EVAL_H))
            total_candidates += 1

            mined = mine_gt_camera_motion(bgr0, bgr1, yolo._yolo)
            if mined is None:
                continue
            gt_lbl, cdx, cdy, _cdz, _inl = mined

            tf0 = time.perf_counter()
            vq = vq_gate.evaluate(bgr0)
            abstained = not vq.is_clear
            if abstained:
                abstain_count += 1

            preds = seg.segment(bgr0)
            dm = infer_dares(dares, bgr0, device=device)
            ts_list = yolo.predict_frame(bgr0)
            if ts_list:
                tool_det_count += 1
                chosen = max(ts_list, key=lambda t: t.confidence)
                u, v = chosen.tip_xy
                tool_cls = chosen.tool_class
                occluded = False
            else:
                u, v = CX_EVAL, CY_EVAL
                tool_cls = "L-Hook"
                occluded = True

            tool_z = dmaint.query_anchor_depth(dm, "Tool", "active", u, v).z_m
            tx_norm = (u - CX_EVAL) / FX_EVAL
            ty_norm = (v - CY_EVAL) / FY_EVAL

            organ_obs: List[OrganSceneObs] = []
            protected_3d: List[ProtectedAnchor3D] = []
            for pred in preds:
                oa = anchor_tracker.extract(pred.class_name, pred.mask)
                if oa is None or not oa.anchors:
                    continue
                c_pt = oa.anchors[0]
                cz = dmaint.query_anchor_depth(dm, pred.class_name, c_pt.anchor_id, c_pt.u_px, c_pt.v_px).z_m
                cx_n, cy_n = (c_pt.u_px - CX_EVAL) / FX_EVAL, (c_pt.v_px - CY_EVAL) / FY_EVAL
                dist_3d = float(np.linalg.norm([cx_n * cz - tx_norm * tool_z, cy_n * cz - ty_norm * tool_z, cz - tool_z]))
                organ_obs.append(
                    OrganSceneObs(
                        name=pred.class_name,
                        x_norm=(cx_n, cy_n),
                        z_m=cz,
                        dist_3d_m=dist_3d,
                        area_frac=float(pred.area_px) / float(EVAL_W * EVAL_H),
                    )
                )
                if pred.class_name in ("Liver", "Gallbladder", "GI Tract", "Gastrointestinal Tract", "Cystic Duct", "Cystic Artery"):
                    for pt in oa.anchors:
                        if pt.border_excluded:
                            continue
                        az = dmaint.query_anchor_depth(dm, pred.class_name, pt.anchor_id, pt.u_px, pt.v_px).z_m
                        protected_3d.append(
                            ProtectedAnchor3D(
                                organ_name=pred.class_name,
                                anchor_id=pt.anchor_id,
                                x_norm=(pt.u_px - CX_EVAL) / FX_EVAL,
                                y_norm=(pt.v_px - CY_EVAL) / FY_EVAL,
                                z_m=az,
                                weight=1.0,
                            )
                        )

            kg_res = kg.evaluate(
                tool_class=tool_cls,
                organs=organ_obs,
                tool_x_norm=(tx_norm, ty_norm),
                tool_z_m=tool_z,
                q_seg=q_seg_bal,
                q_z=q_z,
                bypass_persistence=True,
            )

            dec_nom = shield.select_action(
                tool_x_norm=(tx_norm, ty_norm),
                tool_z_m=tool_z,
                protected_anchors=protected_3d,
                q_seg=q_seg_bal,
                eps_dyn=0.005,
                q_z=q_z,
                abstained=abstained,
                occluded=occluded,
                oar_alert_tier=kg_res.oar_alert_tier,
                min_oar_dist_m=kg_res.min_conformal_dist_m,
                border_frac_override=kg_res.safe_border_frac,
                fine_dissection_lock=("R4" in kg_res.active_rule_ids),
            )
            q_seg_ref = float(min(q_seg_per_organ.get("Liver", q_seg_clip), q_seg_clip))
            dec_ref = shield.select_action(
                tool_x_norm=(tx_norm, ty_norm),
                tool_z_m=tool_z,
                protected_anchors=protected_3d,
                q_seg=q_seg_ref,
                eps_dyn=0.005,
                q_z=q_z,
                abstained=abstained,
                occluded=occluded,
                oar_alert_tier=kg_res.oar_alert_tier,
                min_oar_dist_m=kg_res.min_conformal_dist_m,
                border_frac_override=kg_res.safe_border_frac,
                fine_dissection_lock=True if "R4" in kg_res.active_rule_ids else False,
            )
            dec_no = shield.select_action(
                tool_x_norm=(tx_norm, ty_norm),
                tool_z_m=tool_z,
                protected_anchors=[],
                q_seg=q_seg_bal,
                eps_dyn=0.005,
                q_z=q_z,
                abstained=abstained,
                occluded=occluded,
            )
            lats_ms.append((time.perf_counter() - tf0) * 1000.0)

            y_true.append(gt_lbl)
            gt_dxy.append((cdx, cdy))
            v_yt.append(gt_lbl)

            for mname, dec, vlist in [
                ("Full_NeuroSym_Nominal", dec_nom, v_yp_nom),
                ("Full_NeuroSym_Reframe", dec_ref, v_yp_ref),
                ("Tool_IBVS_DARES_Shield", dec_no, v_yp_no),
            ]:
                vx, vy, vz = dec.cmd_vx_vy_vz
                plbl = map_vel_to_autolaparo(vx, vy, vz, dec.action, deadband_xy=0.004, deadband_z=0.010)
                y_pred[mname].append(plbl)
                pred_vxy[mname].append((vx, vy))
                action_counts[mname][gt_lbl][dec.action] += 1
                vlist.append(plbl)

        cap.release()
        per_video.append(
            {
                "video": vname,
                "valid_transitions": len(v_yt),
                "nominal_7class_pct": round(100.0 * float(np.mean(np.array(v_yt) == np.array(v_yp_nom))), 1) if v_yt else 0.0,
                "reframe_7class_pct": round(100.0 * float(np.mean(np.array(v_yt) == np.array(v_yp_ref))), 1) if v_yt else 0.0,
                "ibvs_7class_pct": round(100.0 * float(np.mean(np.array(v_yt) == np.array(v_yp_no))), 1) if v_yt else 0.0,
            }
        )
        print(f"  {vname}: valid={len(v_yt)}/120 | Nom={per_video[-1]['nominal_7class_pct']}% | Ref={per_video[-1]['reframe_7class_pct']}% | IBVS={per_video[-1]['ibvs_7class_pct']}%", flush=True)

    metrics_by_mode = {
        m: compute_extended_metrics(y_true, y_pred[m], gt_dxy, pred_vxy[m])
        for m in MODES
    }

    p_cm = os.path.join(OUT_DIR, "cholectrack20_confusion_matrices.png")
    p_ind = os.path.join(OUT_DIR, "cholectrack20_individual_movements.png")
    p_act = os.path.join(OUT_DIR, "cholectrack20_shield_actions_by_movement.png")
    plot_confusion_matrices(metrics_by_mode, p_cm)
    plot_individual_movements(metrics_by_mode, p_ind)
    plot_shield_actions(action_counts["Full_NeuroSym_Nominal"], action_counts["Full_NeuroSym_Reframe"], p_act)

    elapsed_s = round(time.time() - t0, 2)
    runtime_info = {
        "n_videos": len(videos),
        "candidate_transitions": total_candidates,
        "valid_ransac_transitions": len(y_true),
        "tool_detection_rate_pct": round(100.0 * tool_det_count / max(len(y_true), 1), 1),
        "vq_abstention_rate_pct": round(100.0 * abstain_count / max(len(y_true), 1), 1),
        "mean_frame_latency_ms": round(float(np.mean(lats_ms)), 2) if lats_ms else 0.0,
        "p95_frame_latency_ms": round(float(np.percentile(lats_ms, 95)), 2) if lats_ms else 0.0,
        "elapsed_s": elapsed_s,
    }

    json_path = os.path.join(OUT_DIR, "cholectrack20_camera_compliance_report.json")
    md_path = os.path.join(OUT_DIR, "cholectrack20_camera_compliance_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "runtime": runtime_info,
                "metrics": metrics_by_mode,
                "per_video": per_video,
                "shield_actions": {m: {CLASS_NAMES[c]: dict(action_counts[m][c]) for c in range(7)} for m in MODES},
            },
            f,
            indent=2,
        )

    md = [
        "# CholecTrack20 Active Cholecystectomy Camera Compliance Report",
        "",
        f"- **Dataset:** `CholecTrack20/Testing` (`{runtime_info['n_videos']}` videos, `{runtime_info['valid_ransac_transitions']}` valid RANSAC-mined transitions out of `{runtime_info['candidate_transitions']}` @ `640x360`, `Δt = 12` frames)",
        f"- **Default Stack:** `B2 Mask2Former` + `DARES (beta_surg={beta_surg:.4f}, q_z={q_z:.4f})` + `YOLO (distal + EMA 0.25)` + `ClinicalKG V2` + `ConformalSafetyShield`",
        f"- **Runtime:** `{runtime_info['mean_frame_latency_ms']} ms/frame` mean (`p95 = {runtime_info['p95_frame_latency_ms']} ms`, `{elapsed_s} s` total) | Tool Det: `{runtime_info['tool_detection_rate_pct']}%` | VQ Abstain: `{runtime_info['vq_abstention_rate_pct']}%`",
        "",
        "## Overall & Directional Compliance Summary",
        "",
        "| Metric | Full_NeuroSym_Nominal | Full_NeuroSym_Reframe | Tool_IBVS_DARES_Shield |",
        "|---|---:|---:|---:|",
        f"| **7-Class Accuracy** | **{metrics_by_mode['Full_NeuroSym_Nominal']['acc_7class_pct']}%** | **{metrics_by_mode['Full_NeuroSym_Reframe']['acc_7class_pct']}%** | **{metrics_by_mode['Tool_IBVS_DARES_Shield']['acc_7class_pct']}%** |",
        f"| **6-Class Safe-Action Accuracy** (excl. Zoom-in) | {metrics_by_mode['Full_NeuroSym_Nominal']['acc_6class_safe_pct']}% | {metrics_by_mode['Full_NeuroSym_Reframe']['acc_6class_safe_pct']}% | {metrics_by_mode['Tool_IBVS_DARES_Shield']['acc_6class_safe_pct']}% |",
        f"| **7-Class Macro-F1** | {metrics_by_mode['Full_NeuroSym_Nominal']['macro_f1_pct']}% | {metrics_by_mode['Full_NeuroSym_Reframe']['macro_f1_pct']}% | {metrics_by_mode['Tool_IBVS_DARES_Shield']['macro_f1_pct']}% |",
        f"| **3-Class Coarse (`Static / Pan-Tilt / Zoom`)** | {metrics_by_mode['Full_NeuroSym_Nominal']['acc_3class_coarse_pct']}% | {metrics_by_mode['Full_NeuroSym_Reframe']['acc_3class_coarse_pct']}% | {metrics_by_mode['Tool_IBVS_DARES_Shield']['acc_3class_coarse_pct']}% |",
        f"| **2-Class (`Move vs. Static`)** | {metrics_by_mode['Full_NeuroSym_Nominal']['acc_2class_move_static_pct']}% | {metrics_by_mode['Full_NeuroSym_Reframe']['acc_2class_move_static_pct']}% | {metrics_by_mode['Tool_IBVS_DARES_Shield']['acc_2class_move_static_pct']}% |",
        f"| **Pan `X` Sign Agreement** | {metrics_by_mode['Full_NeuroSym_Nominal']['x_dir_agree_pct']}% | {metrics_by_mode['Full_NeuroSym_Reframe']['x_dir_agree_pct']}% | {metrics_by_mode['Tool_IBVS_DARES_Shield']['x_dir_agree_pct']}% |",
        f"| **Tilt `Y` Sign Agreement** | {metrics_by_mode['Full_NeuroSym_Nominal']['y_dir_agree_pct']}% | {metrics_by_mode['Full_NeuroSym_Reframe']['y_dir_agree_pct']}% | {metrics_by_mode['Tool_IBVS_DARES_Shield']['y_dir_agree_pct']}% |",
        f"| **2D Pan/Tilt Vector Cosine > 0%** | {metrics_by_mode['Full_NeuroSym_Nominal']['pan_2d_cos_gt0_pct']}% | {metrics_by_mode['Full_NeuroSym_Reframe']['pan_2d_cos_gt0_pct']}% | {metrics_by_mode['Tool_IBVS_DARES_Shield']['pan_2d_cos_gt0_pct']}% |",
        "",
        "## Individual Movement Compliance (All 7 Movements)",
        "",
        "| GT Movement | Count | Nominal Prec / Rec / F1 (%) | Reframe Prec / Rec / F1 (%) | Tool-IBVS Prec / Rec / F1 (%) |",
        "|---|---:|---|---|---|",
    ]
    for cname in CLASS_NAMES:
        p1 = metrics_by_mode["Full_NeuroSym_Nominal"]["per_class"][cname]
        p2 = metrics_by_mode["Full_NeuroSym_Reframe"]["per_class"][cname]
        p3 = metrics_by_mode["Tool_IBVS_DARES_Shield"]["per_class"][cname]
        md.append(
            f"| **{cname}** | {p1['support']} | {p1['precision_pct']} / {p1['recall_pct']} / {p1['f1_pct']} | "
            f"{p2['precision_pct']} / {p2['recall_pct']} / {p2['f1_pct']} | "
            f"{p3['precision_pct']} / {p3['recall_pct']} / {p3['f1_pct']} |"
        )

    md.extend([
        "",
        "## Per-Video Breakdown",
        "",
        "| Video | Valid Transitions | Nominal 7-Class (%) | Reframe 7-Class (%) | Tool-IBVS 7-Class (%) |",
        "|---|---:|---:|---:|---:|",
    ])
    for pv in per_video:
        md.append(
            f"| {pv['video']} | {pv['valid_transitions']} | {pv['nominal_7class_pct']}% | {pv['reframe_7class_pct']}% | {pv['ibvs_7class_pct']}% |"
        )

    md.extend([
        "",
        "## Artifacts",
        f"- Confusion Matrices: `{p_cm}`",
        f"- Individual Movement & Aggregate Chart: `{p_ind}`",
        f"- Shield Action Breakdown: `{p_act}`",
        f"- JSON: `{json_path}`",
    ])
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(
        f"DONE in {elapsed_s}s | Valid={len(y_true)}/{total_candidates} | "
        f"Nom={metrics_by_mode['Full_NeuroSym_Nominal']['acc_7class_pct']}% | "
        f"Ref={metrics_by_mode['Full_NeuroSym_Reframe']['acc_7class_pct']}% | "
        f"IBVS={metrics_by_mode['Tool_IBVS_DARES_Shield']['acc_7class_pct']}%"
    )


if __name__ == "__main__":
    main()
