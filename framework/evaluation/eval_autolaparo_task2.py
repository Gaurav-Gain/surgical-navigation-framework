#!/usr/bin/env python3
"""AutoLaparo Task 2 (300 Hysterectomy Clips) Camera Motion Compliance Evaluation.

Evaluates our calibrated surgical navigation stack on all 300 clips (1,500 sampled
frames, 5 evenly spaced frames per 10s clip) from AutoLaparo Task 2:
  - Mode 1 (`Full_NeuroSym_Pipeline`): ViewQualityGate + B2 Mask2Former + OrganAnchors
    + ClinicalKG + DARES + YOLO (distal + EMA 0.25) + ConformalSafetyShield.
  - Mode 2 (`Tool_IBVS_DARES_Shield_NoOAR`): Same stack with `protected_anchors=[]`
    to isolate cholecystectomy -> hysterectomy organ domain shift.

Outputs under `/additional_storage/storage2/gaurav/ijcai2027_results/autolaparo_task2/`:
  - `autolaparo_task2_compliance_report.md`
  - `autolaparo_task2_compliance_report.json`
  - `autolaparo_task2_confusion_matrices.png`
  - `autolaparo_task2_per_class_compliance.png`
  - `autolaparo_task2_shield_action_breakdown.png`
"""

from __future__ import annotations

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

DATASET_ROOT = "/additional_storage/storage2/gaurav/datasets/AutoLaparo_Task2"
CAL_JSON_PATH = os.path.join(RESULTS_ROOT, "calibration", "calibration.json")
OUT_DIR = os.path.join(RESULTS_ROOT, "autolaparo_task2")

CLASS_NAMES: List[str] = ["Static", "Up", "Down", "Left", "Right", "Zoom-in", "Zoom-out"]
SHIELD_ACTIONS: List[str] = ["Hold", "CenterTool", "MultiOrganReframe", "PullBack", "SafeRetreat"]

# 16:9 evaluation resolution (matches 1920x1080 laparoscope aspect ratio)
EVAL_W, EVAL_H = 640, 360
FX_EVAL, FY_EVAL = 445.74, 444.92
CX_EVAL, CY_EVAL = 320.0, 180.0


def load_annotations() -> List[Tuple[str, int, int]]:
    rows: List[Tuple[str, int, int]] = []
    ann_path = os.path.join(DATASET_ROOT, "laparoscope_motion_label.txt")
    with open(ann_path, "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                rows.append((parts[0], int(parts[1]), int(parts[2])))
    return rows


def sample_clip_frames(clip_path: str, n_samples: int = 5) -> List[np.ndarray]:
    cap = cv2.VideoCapture(clip_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = np.linspace(0, max(0, total - 1), n_samples, dtype=int)
    frames: List[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            frames.append(cv2.resize(bgr, (EVAL_W, EVAL_H)))
    cap.release()
    return frames


def map_vel_to_autolaparo(
    vx: float,
    vy: float,
    vz: float,
    dominant_action: str,
    deadband_xy: float = 0.005,
    deadband_z: float = 0.010,
) -> int:
    """Map shield velocity (vx, vy, vz) in OpenCV camera frame to AutoLaparo class 0..6."""
    if dominant_action in ("PullBack", "SafeRetreat") or vz <= -deadband_z:
        return 6  # Zoom-out
    if vz >= deadband_z:
        return 5  # Zoom-in
    if dominant_action == "Hold" or (abs(vx) < deadband_xy and abs(vy) < deadband_xy):
        return 0  # Static
    if abs(vx) >= abs(vy):
        return 4 if vx > 0 else 3  # Right (+X) / Left (-X)
    return 2 if vy > 0 else 1  # Down (+Y) / Up (-Y)


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    cm = np.zeros((7, 7), dtype=int)
    for t, p in zip(yt, yp):
        cm[t, p] += 1

    acc7 = float(np.mean(yt == yp)) if len(yt) else 0.0
    per_class = {}
    f1s = []
    for c, cname in enumerate(CLASS_NAMES):
        tp = int(cm[c, c])
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[cname] = {
            "support": int(np.sum(cm[c, :])),
            "tp": tp,
            "precision_pct": round(100.0 * prec, 1),
            "recall_pct": round(100.0 * rec, 1),
            "f1_pct": round(100.0 * f1, 1),
        }

    # 3-class coarse: 0=Static, 1=Pan/Tilt (1..4), 2=Zoom (5..6)
    def _c3(lbl: int) -> int:
        if lbl == 0:
            return 0
        return 1 if lbl in (1, 2, 3, 4) else 2

    yt3 = np.array([_c3(int(x)) for x in yt])
    yp3 = np.array([_c3(int(x)) for x in yp])
    acc3 = float(np.mean(yt3 == yp3)) if len(yt) else 0.0

    # 2-class Move vs Static: 0=Static, 1=Move (1..6)
    yt2 = (yt > 0).astype(int)
    yp2 = (yp > 0).astype(int)
    acc2 = float(np.mean(yt2 == yp2)) if len(yt) else 0.0

    return {
        "n_clips": int(len(yt)),
        "acc_7class_pct": round(100.0 * acc7, 2),
        "macro_f1_pct": round(100.0 * float(np.mean(f1s)), 2),
        "acc_3class_coarse_pct": round(100.0 * acc3, 2),
        "acc_2class_move_static_pct": round(100.0 * acc2, 2),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrices(cm_full: np.ndarray, cm_no_oar: np.ndarray, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=150)
    for ax, cm, title in [
        (axes[0], cm_full, "Full Neuro-Symbolic Pipeline\n(B2 Mask2Former + OARs + DARES + Shield)"),
        (axes[1], cm_no_oar, "Tool-Driven IBVS + DARES + Shield\n(No Cholecystectomy OAR Inflation)"),
    ]:
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm.astype(float) / row_sums
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticklabels(CLASS_NAMES, fontsize=8.5)
        ax.set_xlabel("Predicted Camera Motion", fontweight="bold")
        ax.set_ylabel("Ground-Truth Laparoscope Motion", fontweight="bold")
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        for i in range(7):
            for j in range(7):
                val = cm_norm[i, j]
                cnt = cm[i, j]
                col = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{cnt}\n({val*100:.0f}%)", ha="center", va="center", color=col, fontsize=7.2)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.03, label="Row-Normalized Recall")
    fig.suptitle("AutoLaparo Task 2 (300 Hysterectomy Clips): Camera Motion Confusion Matrices", fontweight="bold", fontsize=12)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_compliance(m_full: dict, m_no_oar: dict, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=150, gridspec_kw={"width_ratios": [1.5, 1.0]})
    x = np.arange(len(CLASS_NAMES))
    w = 0.36
    r_full = [m_full["per_class"][c]["recall_pct"] for c in CLASS_NAMES]
    r_noor = [m_no_oar["per_class"][c]["recall_pct"] for c in CLASS_NAMES]
    b1 = ax1.bar(x - w / 2, r_full, width=w, label="Full Neuro-Symbolic", color="#1F77B4")
    b2 = ax1.bar(x + w / 2, r_noor, width=w, label="Tool-IBVS + Shield (No OAR)", color="#2CA02C")
    for bars in (b1, b2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
    ax1.set_ylabel("Per-Class Recall (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Per-Class Camera Motion Recall (%)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    agg_labels = ["7-Class\nAccuracy", "7-Class\nMacro-F1", "3-Class\n(Static/Pan/Zoom)", "2-Class\n(Move/Static)"]
    v_full = [m_full["acc_7class_pct"], m_full["macro_f1_pct"], m_full["acc_3class_coarse_pct"], m_full["acc_2class_move_static_pct"]]
    v_noor = [m_no_oar["acc_7class_pct"], m_no_oar["macro_f1_pct"], m_no_oar["acc_3class_coarse_pct"], m_no_oar["acc_2class_move_static_pct"]]
    x2 = np.arange(len(agg_labels))
    b3 = ax2.bar(x2 - w / 2, v_full, width=w, label="Full Neuro-Symbolic", color="#1F77B4")
    b4 = ax2.bar(x2 + w / 2, v_noor, width=w, label="Tool-IBVS + Shield (No OAR)", color="#2CA02C")
    for bars in (b3, b4):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(agg_labels, fontsize=8.5)
    ax2.set_ylabel("Compliance (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("Overall & Coarse Compliance Summary", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()

    fig.suptitle("AutoLaparo Task 2 Compliance: Full Neuro-Symbolic vs. Tool-Driven Shield", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shield_action_breakdown(action_counts_full: Dict[int, Counter], action_counts_no_oar: Dict[int, Counter], out_path: str) -> None:
    colors = {
        "Hold": "#7F7F7F",
        "CenterTool": "#1F77B4",
        "MultiOrganReframe": "#2CA02C",
        "PullBack": "#FF7F0E",
        "SafeRetreat": "#D62728",
    }
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=150, sharey=True)
    for ax, ac_map, title in [
        (axes[0], action_counts_full, "Full Neuro-Symbolic Pipeline"),
        (axes[1], action_counts_no_oar, "Tool-Driven IBVS + Shield (No OAR)"),
    ]:
        x = np.arange(7)
        bottom = np.zeros(7)
        for act in SHIELD_ACTIONS:
            vals = []
            for c in range(7):
                tot = max(sum(ac_map[c].values()), 1)
                vals.append(100.0 * ac_map[c][act] / tot)
            vals_arr = np.array(vals)
            ax.bar(x, vals_arr, bottom=bottom, label=act, color=colors[act], alpha=0.9)
            bottom += vals_arr
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, rotation=22, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 102)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Shield Action Share (%)")
    fig.suptitle("Framework Shield Action Distribution Across AutoLaparo GT Motion Classes", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(CAL_JSON_PATH, "r", encoding="utf-8") as f:
        cal = json.load(f)
    q_seg = float(cal["q_seg_norm_alpha_010"])
    beta_surg = float(cal["depth_calibration_models"]["dares"]["beta_surg"])
    q_z = float(cal["depth_calibration_models"]["dares"]["q_z_rel_alpha_010"])

    vq_gate = ViewQualityGate()
    seg = AnatomySegmenter(device=device)
    seg.load()
    dares = load_dares(device=device)
    dmaint = DepthMaintenance(beta_surg=beta_surg, q_z=q_z)
    yolo = V8YOLOToolTracker()  # Uses default tip_mode="distal", filter_mode="ema", ema_alpha=0.25
    kg = ClinicalRulebaseV2()
    shield = ConformalSafetyShield(fx=FX_EVAL, fy=FY_EVAL, width=EVAL_W, height=EVAL_H)

    annotations = load_annotations()
    print(f"Loaded {len(annotations)} AutoLaparo Task 2 clips. Evaluating 5 frames/clip on {device}...")

    y_true: List[int] = []
    y_pred_full: List[int] = []
    y_pred_no_oar: List[int] = []
    vel_full_all: List[Tuple[float, float, float, str]] = []
    vel_noor_all: List[Tuple[float, float, float, str]] = []
    action_counts_full: Dict[int, Counter] = {c: Counter() for c in range(7)}
    action_counts_noor: Dict[int, Counter] = {c: Counter() for c in range(7)}

    lats_ms: List[float] = []
    total_frames = 0
    tool_det_frames = 0
    abstained_frames = 0
    oar_frames = 0

    for idx, (cid, gt_lbl, _phase) in enumerate(annotations, 1):
        clip_path = os.path.join(DATASET_ROOT, "clips", f"{cid}.mp4")
        frames = sample_clip_frames(clip_path, n_samples=5)
        if not frames:
            continue

        # Reset per-clip temporal trackers
        yolo._tracks.clear()
        yolo._next_id = 1
        anchor_tracker = StickyOrganAnchorExtractor()

        clip_v_full, clip_a_full = [], []
        clip_v_noor, clip_a_noor = [], []

        for bgr in frames:
            tf0 = time.perf_counter()
            total_frames += 1

            vq = vq_gate.evaluate(bgr)
            abstained = not vq.is_clear
            if abstained:
                abstained_frames += 1

            preds = seg.segment(bgr)
            dm = infer_dares(dares, bgr, device=device)
            ts_list = yolo.predict_frame(bgr)

            if ts_list:
                tool_det_frames += 1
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
                # Use centroid anchor for KG distance & all non-dropped anchors for shield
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
            if protected_3d:
                oar_frames += 1

            kg_res = kg.evaluate(
                tool_class=tool_cls,
                organs=organ_obs,
                tool_x_norm=(tx_norm, ty_norm),
                tool_z_m=tool_z,
                q_seg=q_seg,
                q_z=q_z,
                bypass_persistence=True,
            )

            dec_full = shield.select_action(
                tool_x_norm=(tx_norm, ty_norm),
                tool_z_m=tool_z,
                protected_anchors=protected_3d,
                q_seg=q_seg,
                eps_dyn=0.005,
                q_z=q_z,
                abstained=abstained,
                occluded=occluded,
                oar_alert_tier=kg_res.oar_alert_tier,
                min_oar_dist_m=kg_res.min_conformal_dist_m,
                border_frac_override=kg_res.safe_border_frac,
                fine_dissection_lock=("R4" in kg_res.active_rule_ids),
            )

            dec_noor = shield.select_action(
                tool_x_norm=(tx_norm, ty_norm),
                tool_z_m=tool_z,
                protected_anchors=[],
                q_seg=q_seg,
                eps_dyn=0.005,
                q_z=q_z,
                abstained=abstained,
                occluded=occluded,
            )

            lats_ms.append((time.perf_counter() - tf0) * 1000.0)
            clip_v_full.append(dec_full.cmd_vx_vy_vz)
            clip_a_full.append(dec_full.action)
            clip_v_noor.append(dec_noor.cmd_vx_vy_vz)
            clip_a_noor.append(dec_noor.action)
            action_counts_full[gt_lbl][dec_full.action] += 1
            action_counts_noor[gt_lbl][dec_noor.action] += 1

        mv_full = np.mean(clip_v_full, axis=0)
        dom_full = Counter(clip_a_full).most_common(1)[0][0]
        mv_noor = np.mean(clip_v_noor, axis=0)
        dom_noor = Counter(clip_a_noor).most_common(1)[0][0]

        y_true.append(gt_lbl)
        y_pred_full.append(map_vel_to_autolaparo(mv_full[0], mv_full[1], mv_full[2], dom_full))
        y_pred_no_oar.append(map_vel_to_autolaparo(mv_noor[0], mv_noor[1], mv_noor[2], dom_noor))
        vel_full_all.append((float(mv_full[0]), float(mv_full[1]), float(mv_full[2]), dom_full))
        vel_noor_all.append((float(mv_noor[0]), float(mv_noor[1]), float(mv_noor[2]), dom_noor))

        if idx % 50 == 0 or idx == len(annotations):
            print(f"  Processed [{idx:03d}/{len(annotations)}] clips...", flush=True)

    m_full = compute_metrics(y_true, y_pred_full)
    m_noor = compute_metrics(y_true, y_pred_no_oar)

    deadband_sens = []
    for db in (0.002, 0.005, 0.010, 0.015):
        pf = [map_vel_to_autolaparo(v[0], v[1], v[2], v[3], deadband_xy=db) for v in vel_full_all]
        pn = [map_vel_to_autolaparo(v[0], v[1], v[2], v[3], deadband_xy=db) for v in vel_noor_all]
        mf, mn = compute_metrics(y_true, pf), compute_metrics(y_true, pn)
        deadband_sens.append({
            "deadband_xy_m_s": db,
            "full_7class_pct": mf["acc_7class_pct"],
            "full_2class_pct": mf["acc_2class_move_static_pct"],
            "no_oar_7class_pct": mn["acc_7class_pct"],
            "no_oar_2class_pct": mn["acc_2class_move_static_pct"],
        })

    p_cm = os.path.join(OUT_DIR, "autolaparo_task2_confusion_matrices.png")
    p_pc = os.path.join(OUT_DIR, "autolaparo_task2_per_class_compliance.png")
    p_ac = os.path.join(OUT_DIR, "autolaparo_task2_shield_action_breakdown.png")
    plot_confusion_matrices(np.array(m_full["confusion_matrix"]), np.array(m_noor["confusion_matrix"]), p_cm)
    plot_per_class_compliance(m_full, m_noor, p_pc)
    plot_shield_action_breakdown(action_counts_full, action_counts_noor, p_ac)

    elapsed_s = round(time.time() - t0, 2)
    stats_runtime = {
        "total_clips": len(y_true),
        "total_frames": total_frames,
        "tool_detection_rate_pct": round(100.0 * tool_det_frames / max(total_frames, 1), 1),
        "vq_abstention_rate_pct": round(100.0 * abstained_frames / max(total_frames, 1), 1),
        "oar_triggered_frames_pct": round(100.0 * oar_frames / max(total_frames, 1), 1),
        "mean_frame_latency_ms": round(float(np.mean(lats_ms)), 2),
        "p95_frame_latency_ms": round(float(np.percentile(lats_ms, 95)), 2),
        "elapsed_s": elapsed_s,
    }

    json_path = os.path.join(OUT_DIR, "autolaparo_task2_compliance_report.json")
    md_path = os.path.join(OUT_DIR, "autolaparo_task2_compliance_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "runtime": stats_runtime,
                "full_neurosym": m_full,
                "tool_ibvs_no_oar": m_noor,
                "deadband_sensitivity": deadband_sens,
                "shield_actions_full": {CLASS_NAMES[c]: dict(action_counts_full[c]) for c in range(7)},
                "shield_actions_no_oar": {CLASS_NAMES[c]: dict(action_counts_noor[c]) for c in range(7)},
            },
            f,
            indent=2,
        )

    md = [
        "# AutoLaparo Task 2 Camera Motion Compliance Report",
        "",
        f"- **Dataset:** `AutoLaparo_Task2` (`{stats_runtime['total_clips']}` clips, `{stats_runtime['total_frames']}` sampled frames @ `{EVAL_W}x{EVAL_H}`, laparoscopic hysterectomy)",
        f"- **Tracker Default:** `V8YOLOToolTracker(tip_mode='distal', filter_mode='ema', ema_alpha=0.25)` + `DARES (beta_surg={beta_surg:.4f}, q_z={q_z:.4f})` + `B2 Mask2Former`",
        f"- **Runtime:** `{stats_runtime['mean_frame_latency_ms']} ms/frame` mean (`p95 = {stats_runtime['p95_frame_latency_ms']} ms`, `{elapsed_s} s` total) | Tool Det: `{stats_runtime['tool_detection_rate_pct']}%` | VQ Abstain: `{stats_runtime['vq_abstention_rate_pct']}%` | Cholec OAR Frames: `{stats_runtime['oar_triggered_frames_pct']}%`",
        "",
        "## Overall Camera Compliance Summary",
        "",
        "| Metric | Full Neuro-Symbolic Pipeline | Tool-IBVS + DARES + Shield (No Cholec OAR) |",
        "|---|---:|---:|",
        f"| **7-Class Motion Accuracy** | **{m_full['acc_7class_pct']}%** | **{m_noor['acc_7class_pct']}%** |",
        f"| **7-Class Macro-F1** | {m_full['macro_f1_pct']}% | {m_noor['macro_f1_pct']}% |",
        f"| **3-Class Coarse (`Static / Pan-Tilt / Zoom`)** | **{m_full['acc_3class_coarse_pct']}%** | **{m_noor['acc_3class_coarse_pct']}%** |",
        f"| **2-Class (`Move vs. Static`)** | **{m_full['acc_2class_move_static_pct']}%** | **{m_noor['acc_2class_move_static_pct']}%** |",
        "",
        "## Per-Class Compliance Breakdown",
        "",
        "| GT Motion Class | Clips | Full NeuroSym Prec / Rec / F1 (%) | No-OAR Tool-IBVS Prec / Rec / F1 (%) |",
        "|---|---:|---|---|",
    ]
    for cname in CLASS_NAMES:
        pf = m_full["per_class"][cname]
        pn = m_noor["per_class"][cname]
        md.append(
            f"| **{cname}** | {pf['support']} | {pf['precision_pct']} / {pf['recall_pct']} / {pf['f1_pct']} | "
            f"{pn['precision_pct']} / {pn['recall_pct']} / {pn['f1_pct']} |"
        )

    md.extend([
        "",
        "## Deadband Sensitivity (`deadband_xy` in m/s)",
        "",
        "| `deadband_xy` (m/s) | Full 7-Class (%) | Full Move/Static (%) | No-OAR 7-Class (%) | No-OAR Move/Static (%) |",
        "|---:|---:|---:|---:|---:|",
    ])
    for d in deadband_sens:
        md.append(
            f"| {d['deadband_xy_m_s']} | {d['full_7class_pct']}% | {d['full_2class_pct']}% | "
            f"{d['no_oar_7class_pct']}% | {d['no_oar_2class_pct']}% |"
        )

    md.extend([
        "",
        "## Artifacts",
        f"- Confusion Matrices: `{p_cm}`",
        f"- Per-Class & Overall Compliance: `{p_pc}`",
        f"- Shield Action Breakdown: `{p_ac}`",
        f"- JSON: `{json_path}`",
    ])
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"DONE in {elapsed_s}s | Full 7-class={m_full['acc_7class_pct']}% (3-class={m_full['acc_3class_coarse_pct']}%) | No-OAR 7-class={m_noor['acc_7class_pct']}% (3-class={m_noor['acc_3class_coarse_pct']}%)")


if __name__ == "__main__":
    main()
