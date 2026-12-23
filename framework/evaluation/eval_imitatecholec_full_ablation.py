#!/usr/bin/env python3
"""Full-Length Stride-1 Zero-Origin 3D Tool Tracking Ablation on ImitateCholec.

Evaluates the longest full-length demo from every subtask in `tissue_1` (5 subtasks)
and `tissue_12` (12 subtasks) at `stride=1` (every frame, no subsampling, no early stop)
across all 21 combinations:
  - 3 Tip Modes: `centroid`, `distal`, `distal_locked`
  - 7 Filters:   `Raw_NoFilter`, `EMA_0.25`, `EMA_0.40`, `EMA_0.60`,
                 `Kalman_3D_Smooth`, `Kalman_3D_Balanced`, `Kalman_3D_Responsive`

Saves detailed Markdown + JSON reports and 4 publication-ready plots under
`/additional_storage/storage2/gaurav/ijcai2027_results/imitatecholec/`.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
from framework.components.conformal_calibration.calibrate_real_depth_scared_c import (
    infer_dares,
    load_dares,
)
from framework.components.depth_maintenance.depth_maintenance import DepthMaintenance
from framework.components.tool_tracking.tool_tracker import V8YOLOToolTracker
from framework.evaluation.eval_imitatecholec_relative_motion import (
    CAL_JSON_PATH,
    CX,
    CY,
    FX,
    FY,
    IMITATE_ROOT,
    OUT_DIR,
    EMA3DFilter,
    Kalman3DCVFilter,
    _safe_pearson,
    _so3_align_zero_origin,
)

TIP_MODES: Tuple[str, ...] = ("centroid", "distal", "distal_locked")

FILTER_SPECS: List[Tuple[str, Callable[[], Optional[object]]]] = [
    ("Raw_NoFilter", lambda: None),
    ("EMA_0.25", lambda: EMA3DFilter(alpha=0.25)),
    ("EMA_0.40", lambda: EMA3DFilter(alpha=0.40)),
    ("EMA_0.60", lambda: EMA3DFilter(alpha=0.60)),
    ("Kalman_3D_Smooth", lambda: Kalman3DCVFilter(q_proc=1e-4, r_meas=2e-3)),
    ("Kalman_3D_Balanced", lambda: Kalman3DCVFilter(q_proc=5e-4, r_meas=1e-3)),
    ("Kalman_3D_Responsive", lambda: Kalman3DCVFilter(q_proc=2e-3, r_meas=5e-4)),
]


def select_longest_demo_per_subtask() -> List[dict]:
    """Select the longest demo (by left-camera JPG count) from every subtask."""
    selected: List[dict] = []
    for tissue in ("tissue_1", "tissue_12"):
        tdir = os.path.join(IMITATE_ROOT, tissue)
        tasks = sorted(
            [d for d in os.listdir(tdir) if os.path.isdir(os.path.join(tdir, d))],
            key=lambda p: int(p.split("_")[0]) if p.split("_")[0].isdigit() else 999,
        )
        for tk in tasks:
            sub_demos = [
                d for d in glob.glob(os.path.join(tdir, tk, "*"))
                if os.path.isdir(d) and os.path.isfile(os.path.join(d, "kinematics.csv"))
            ]
            if not sub_demos:
                continue
            best_dir = max(
                sub_demos,
                key=lambda d: len(glob.glob(os.path.join(d, "da_vinci_stereo_left", "*.jpg"))),
            )
            n_jpg = len(glob.glob(os.path.join(best_dir, "da_vinci_stereo_left", "*.jpg")))
            selected.append({"tissue": tissue, "subtask": tk, "demo_dir": best_dir, "n_jpg": n_jpg})
    return selected


def _bbox_corners(bbox: Tuple[float, float, float, float]) -> List[Tuple[float, float]]:
    x1, y1, x2, y2 = bbox
    return [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]


def _distal_corner_idx(bbox: Tuple[float, float, float, float], w: int, h: int) -> int:
    corners = _bbox_corners(bbox)
    return int(max(range(4), key=lambda idx: min(corners[idx][0], w - corners[idx][0], corners[idx][1], h - corners[idx][1])))


def _tip_uv_from_bbox(
    bbox: Tuple[float, float, float, float],
    w: int,
    h: int,
    mode: str,
    locked_idx: int,
) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    if mode == "centroid":
        u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    elif mode == "distal":
        corners = _bbox_corners(bbox)
        u, v = corners[_distal_corner_idx(bbox, w, h)]
    elif mode == "distal_locked":
        corners = _bbox_corners(bbox)
        u, v = corners[locked_idx]
    else:
        raise ValueError(f"Unknown tip_mode: {mode}")
    return float(np.clip(u, 0.0, w - 1.0)), float(np.clip(v, 0.0, h - 1.0))


def extract_full_length_streams(
    demo_infos: Sequence[dict],
    yolo_model,
    dares,
    beta_surg: float,
    q_z: float,
    device: str,
) -> Tuple[Dict[str, List[dict]], List[dict]]:
    """Single-pass stride=1 extraction producing raw 3D streams for all 3 tip modes."""
    streams_by_mode: Dict[str, List[dict]] = {m: [] for m in TIP_MODES}
    skipped_demos: List[dict] = []
    dmaint = DepthMaintenance(beta_surg=beta_surg, q_z=q_z)

    for i, info in enumerate(demo_infos, 1):
        demo_dir = info["demo_dir"]
        demo_rel = os.path.relpath(demo_dir, IMITATE_ROOT)
        with open(os.path.join(demo_dir, "kinematics.csv"), "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        imgs = sorted(glob.glob(os.path.join(demo_dir, "da_vinci_stereo_left", "*.jpg")))
        n_steps = min(len(rows), len(imgs))
        if n_steps < 20:
            skipped_demos.append({"demo": demo_rel, "reason": f"too_short ({n_steps})"})
            continue

        p1_all = np.array(
            [[float(r["psm1_pose.position.x"]), float(r["psm1_pose.position.y"]), float(r["psm1_pose.position.z"])] for r in rows[:n_steps]],
            dtype=np.float64,
        )
        p2_all = np.array(
            [[float(r["psm2_pose.position.x"]), float(r["psm2_pose.position.y"]), float(r["psm2_pose.position.z"])] for r in rows[:n_steps]],
            dtype=np.float64,
        )
        t1 = float(np.sum(np.linalg.norm(np.diff(p1_all, axis=0), axis=1)))
        t2 = float(np.sum(np.linalg.norm(np.diff(p2_all, axis=0), axis=1)))
        use_psm1 = t1 >= t2
        gt_all = p1_all if use_psm1 else p2_all

        prev_centroid: Optional[Tuple[float, float]] = None
        locked_corner_idx: Optional[int] = None
        missed = 0
        valid_dets = 0
        seqs: Dict[str, List[Tuple[float, np.ndarray, Optional[np.ndarray]]]] = {m: [] for m in TIP_MODES}
        started = False

        for idx in range(n_steps):
            bgr = cv2.imread(imgs[idx])
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            t_s = float(rows[idx]["timestamp"]) / 1e9

            res = yolo_model.predict(bgr, conf=0.25, verbose=False)
            bboxes: List[Tuple[float, float, float, float]] = []
            for r in res:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    xyxy = box.xyxy[0].cpu().numpy().tolist()
                    bboxes.append((float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])))

            chosen_bbox: Optional[Tuple[float, float, float, float]] = None
            if bboxes:
                if prev_centroid is None or missed > 5:
                    # Pick rightmost bbox for PSM1, leftmost for PSM2
                    chosen_bbox = max(bboxes, key=lambda b: 0.5 * (b[0] + b[2])) if use_psm1 else min(bboxes, key=lambda b: 0.5 * (b[0] + b[2]))
                else:
                    dists = [
                        float(np.hypot(0.5 * (b[0] + b[2]) - prev_centroid[0], 0.5 * (b[1] + b[3]) - prev_centroid[1]))
                        for b in bboxes
                    ]
                    mi = int(np.argmin(dists))
                    if dists[mi] <= 140.0:
                        chosen_bbox = bboxes[mi]

            if chosen_bbox is not None:
                started = True
                valid_dets += 1
                missed = 0
                prev_centroid = (0.5 * (chosen_bbox[0] + chosen_bbox[2]), 0.5 * (chosen_bbox[1] + chosen_bbox[3]))
                if locked_corner_idx is None:
                    locked_corner_idx = _distal_corner_idx(chosen_bbox, w, h)

                dm = infer_dares(dares, bgr, device=device)
                for m in TIP_MODES:
                    u, v = _tip_uv_from_bbox(chosen_bbox, w, h, m, locked_corner_idx)
                    zm = dmaint.query_anchor_depth(dm, "Tool", "active", u, v).z_m
                    meas_3d = np.array([((u - CX) / FX) * zm, ((v - CY) / FY) * zm, zm], dtype=np.float64)
                    seqs[m].append((t_s, gt_all[idx], meas_3d))
            else:
                missed += 1
                if started:
                    for m in TIP_MODES:
                        seqs[m].append((t_s, gt_all[idx], None))

        det_rate_pct = round(100.0 * valid_dets / max(n_steps, 1), 1)
        print(
            f"  [{i:02d}/{len(demo_infos)}] {demo_rel} | frames={n_steps} | valid={valid_dets} ({det_rate_pct}%) | arm={'PSM1' if use_psm1 else 'PSM2'}",
            flush=True,
        )
        if valid_dets < 20:
            skipped_demos.append({"demo": demo_rel, "reason": f"low_detections ({valid_dets}/{n_steps})"})
            continue

        for m in TIP_MODES:
            streams_by_mode[m].append(
                {
                    "demo": demo_rel,
                    "tissue": info["tissue"],
                    "subtask": info["subtask"],
                    "arm": "PSM1" if use_psm1 else "PSM2",
                    "total_demo_frames": n_steps,
                    "tracked_frames": len(seqs[m]),
                    "valid_detections": valid_dets,
                    "det_rate_pct": det_rate_pct,
                    "seq": seqs[m],
                }
            )

    return streams_by_mode, skipped_demos


def evaluate_combo(
    tip_mode: str,
    filter_name: str,
    filter_factory: Callable[[], Optional[object]],
    streams: Sequence[dict],
) -> Tuple[dict, dict, Dict[str, dict], List[dict]]:
    """Evaluate one (tip_mode, filter_name) pair across overall, tissue_1, and tissue_12."""
    all_dg, all_dp, all_sg, all_sp = [], [], [], []
    t_buckets: Dict[str, dict] = {
        "tissue_1": {"dg": [], "dp": [], "sg": [], "sp": [], "pr": [], "n_demos": 0},
        "tissue_12": {"dg": [], "dp": [], "sg": [], "sp": [], "pr": [], "n_demos": 0},
    }
    path_ratios, lats_us = [], []
    demo_curves: Dict[str, dict] = {}
    per_demo_rows: List[dict] = []

    for st in streams:
        flt = filter_factory()
        g_list, p_list, t_list = [], [], []
        prev_t = None
        for t_s, gt_3d, meas_3d in st["seq"]:
            dt = (t_s - prev_t) if prev_t is not None else 0.04
            prev_t = t_s
            tf0 = time.perf_counter()
            if flt is None:
                est = meas_3d if meas_3d is not None else (p_list[-1] if p_list else None)
            else:
                est = flt.step(meas_3d, dt=dt)
            lats_us.append((time.perf_counter() - tf0) * 1e6)
            if est is not None:
                g_list.append(gt_3d)
                p_list.append(est)
                t_list.append(t_s)

        if len(g_list) < 20:
            continue
        G = np.asarray(g_list)
        P = np.asarray(p_list)
        T = np.asarray(t_list) - t_list[0]
        dG = (G - G[0]) * 1000.0
        dP = _so3_align_zero_origin((P - P[0]) * 1000.0, dG)
        sG = np.diff(dG, axis=0)
        sP = np.diff(dP, axis=0)

        all_dg.append(dG)
        all_dp.append(dP)
        all_sg.append(sG)
        all_sp.append(sP)
        pg = float(np.sum(np.linalg.norm(sG, axis=1)))
        pp = float(np.sum(np.linalg.norm(sP, axis=1)))
        pr = pp / max(pg, 1e-6)
        path_ratios.append(pr)

        tk = st["tissue"]
        t_buckets[tk]["dg"].append(dG)
        t_buckets[tk]["dp"].append(dP)
        t_buckets[tk]["sg"].append(sG)
        t_buckets[tk]["sp"].append(sP)
        t_buckets[tk]["pr"].append(pr)
        t_buckets[tk]["n_demos"] += 1

        d_rmse = float(np.sqrt(np.mean(np.sum((dG - dP) ** 2, axis=1))))
        d_step_med = float(np.median(np.linalg.norm(sG - sP, axis=1)))
        d_corr = [round(_safe_pearson(dG[:, k], dP[:, k]), 3) for k in range(3)]

        demo_curves[st["demo"]] = {
            "tissue": st["tissue"],
            "subtask": st["subtask"],
            "arm": st["arm"],
            "t": T,
            "dG": dG,
            "dP": dP,
            "gt_path": pg,
            "det_rate_pct": st["det_rate_pct"],
            "tracked_frames": len(dG),
        }
        per_demo_rows.append(
            {
                "demo": st["demo"],
                "tissue": st["tissue"],
                "arm": st["arm"],
                "total_frames": st["total_demo_frames"],
                "tracked_frames": int(len(dG)),
                "det_rate_pct": st["det_rate_pct"],
                "gt_path_mm": round(pg, 1),
                "pred_path_mm": round(pp, 1),
                "path_ratio": round(pr, 2),
                "zero_origin_rmse_mm": round(d_rmse, 2),
                "step_median_err_mm": round(d_step_med, 2),
                "corr_xyz": d_corr,
            }
        )

    def _agg(dg_l, dp_l, sg_l, sp_l, pr_l, n_d) -> dict:
        if not dg_l:
            return {"n_demos": 0, "n_frames": 0}
        DG, DP = np.vstack(dg_l), np.vstack(dp_l)
        SG, SP = np.vstack(sg_l), np.vstack(sp_l)
        rmse = float(np.sqrt(np.mean(np.sum((DG - DP) ** 2, axis=1))))
        mae_xyz = [round(float(v), 2) for v in np.mean(np.abs(DG - DP), axis=0)]
        corr_xyz = [round(_safe_pearson(DG[:, k], DP[:, k]), 3) for k in range(3)]
        step_errs = np.linalg.norm(SG - SP, axis=1)
        ng, np_ = np.linalg.norm(SG, axis=1), np.linalg.norm(SP, axis=1)
        act3d = (ng >= 0.5) & (np_ >= 1e-4)
        cos_vals = np.sum(SG[act3d] * SP[act3d], axis=1) / (ng[act3d] * np_[act3d]) if np.any(act3d) else np.array([0.0])
        return {
            "n_demos": int(n_d),
            "n_frames": int(len(DG)),
            "zero_origin_rmse_mm": round(rmse, 2),
            "mae_xyz_mm": mae_xyz,
            "pearson_r_xyz": corr_xyz,
            "mean_pearson_r": round(float(np.mean(corr_xyz)), 3),
            "step_median_err_mm": round(float(np.median(step_errs)), 2),
            "step_mean_err_mm": round(float(np.mean(step_errs)), 2),
            "mean_path_ratio": round(float(np.mean(pr_l)), 2),
            "cos_gt_0_pct": round(100.0 * float(np.mean(cos_vals > 0)), 1),
            "mean_3d_cos": round(float(np.mean(cos_vals)), 3),
        }

    overall = _agg(all_dg, all_dp, all_sg, all_sp, path_ratios, len(demo_curves))
    overall.update(
        {
            "tip_mode": tip_mode,
            "filter": filter_name,
            "filter_p50_us": round(float(np.percentile(lats_us, 50)), 2) if lats_us else 0.0,
        }
    )
    by_tissue = {
        tk: _agg(b["dg"], b["dp"], b["sg"], b["sp"], b["pr"], b["n_demos"])
        for tk, b in t_buckets.items()
    }
    return overall, by_tissue, demo_curves, per_demo_rows


def plot_summary_21(results: List[dict], out_path: str) -> None:
    filter_names = [f[0] for f in FILTER_SPECS]
    colors = {"centroid": "#1F77B4", "distal": "#FF7F0E", "distal_locked": "#2CA02C"}
    x = np.arange(len(filter_names))
    w = 0.25

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), dpi=150)
    panels = [
        ("zero_origin_rmse_mm", "Zero-Origin 3D RMSE (mm, lower is better)", None),
        ("step_median_err_mm", "Step-by-Step Median Error (mm, lower is better)", None),
        ("mean_path_ratio", "Path Length Ratio (Pred / GT, closer to 1.0x is better)", 1.0),
        ("mean_pearson_r", "Mean Axis Correlation r (higher is better)", None),
    ]
    for ax, (key, title, ref) in zip(axes.flat, panels):
        for j, mode in enumerate(TIP_MODES):
            vals = [
                next(r[key] for r in results if r["tip_mode"] == mode and r["filter"] == fn)
                for fn in filter_names
            ]
            bars = ax.bar(x + (j - 1) * w, vals, width=w, label=mode, color=colors[mode], alpha=0.9)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height(), f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
        if ref is not None:
            ax.axhline(ref, color="black", linestyle="--", linewidth=1.2, label="Ideal 1.0x")
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xticks(x)
        ax.set_xticklabels(filter_names, rotation=22, ha="right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        "ImitateCholec Full-Length Stride-1 Zero-Origin 3D Tracking Ablation (3 Tip Modes x 7 Filters = 21 Combos)",
        fontweight="bold",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _pick_rep_demo(curves_map: Dict[Tuple[str, str], Dict[str, dict]], tissue: str, best_key: Tuple[str, str]) -> str:
    cdict = curves_map[best_key]
    cand = [k for k, v in cdict.items() if v["tissue"] == tissue and v["tracked_frames"] >= 100]
    if not cand:
        cand = [k for k, v in cdict.items() if v["tissue"] == tissue]
    return max(cand, key=lambda k: cdict[k]["gt_path"] * (cdict[k]["det_rate_pct"] / 100.0))


def plot_tissue_ablation(
    demo_key: str,
    tissue_label: str,
    curves_map: Dict[Tuple[str, str], Dict[str, dict]],
    best_ema_name: str,
    best_kal_name: str,
    out_path: str,
) -> None:
    lines = [
        (("centroid", "Raw_NoFilter"), "Raw (centroid)", "#D62728", ":", 1.3),
        (("centroid", best_ema_name), f"{best_ema_name} (centroid)", "#9467BD", "-.", 1.6),
        (("centroid", best_kal_name), f"{best_kal_name} (centroid)", "#1F77B4", "--", 1.9),
        (("distal", best_kal_name), f"{best_kal_name} (distal)", "#FF7F0E", "--", 1.8),
        (("distal_locked", best_kal_name), f"{best_kal_name} (distal_locked)", "#2CA02C", "-", 2.1),
    ]
    ref_c = curves_map[("centroid", best_kal_name)][demo_key]
    gd, td = ref_c["dG"], ref_c["t"]

    fig = plt.figure(figsize=(15.5, 7.2), dpi=150)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.1, 1.2], wspace=0.26, hspace=0.35)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax3d.plot(gd[:, 0], gd[:, 1], gd[:, 2], color="black", linewidth=2.6, label=f"GT {ref_c['arm']}")
    for key, lbl, col, ls, lw in lines:
        c = curves_map[key][demo_key]
        ax3d.plot(c["dP"][:, 0], c["dP"][:, 1], c["dP"][:, 2], color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax3d.scatter([0], [0], [0], color="green", s=70, label="Origin (0,0,0)")
    ax3d.set_xlabel("ΔX (mm)")
    ax3d.set_ylabel("ΔY (mm)")
    ax3d.set_zlabel("ΔZ (mm)")
    ax3d.set_title(f"{tissue_label} Full-Length 3D Zero-Origin Ablation\n{demo_key} ({ref_c['tracked_frames']} frames)", fontweight="bold", fontsize=10)
    ax3d.legend(fontsize=7.5, loc="best")

    for k, albl in enumerate(["ΔX (mm)", "ΔY (mm)", "ΔZ (mm)"]):
        axt = fig.add_subplot(gs[k, 1])
        axt.plot(td, gd[:, k], color="black", linewidth=2.4, label=f"GT {ref_c['arm']}")
        for key, lbl, col, ls, lw in lines:
            c = curves_map[key][demo_key]
            axt.plot(c["t"], c["dP"][:, k], color=col, linestyle=ls, linewidth=lw, label=lbl)
        axt.set_ylabel(albl, fontsize=9)
        if k == 0:
            axt.set_title("Per-Axis Zero-Origin Displacement vs. Time", fontweight="bold", fontsize=10.5)
            axt.legend(fontsize=7.0, ncol=2)
        if k == 2:
            axt.set_xlabel("Time (s)")
        axt.grid(alpha=0.3)

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_gt_vs_best_grid(
    t1_demo: str,
    t12_demo: str,
    best_key: Tuple[str, str],
    curves_map: Dict[Tuple[str, str], Dict[str, dict]],
    out_path: str,
) -> None:
    fig = plt.figure(figsize=(13.5, 11.0), dpi=150)
    rows = [("tissue_1", t1_demo), ("tissue_12", t12_demo)]
    for r_idx, (t_lbl, dkey) in enumerate(rows):
        c = curves_map[best_key][dkey]
        gd, pd = c["dG"], c["dP"]
        for c_idx, (pts, col, title) in enumerate([
            (gd, "#1F77B4", f"{t_lbl} Ground Truth ({c['arm']}, {c['tracked_frames']} frames)\n{dkey}"),
            (pd, "#2CA02C", f"{t_lbl} Best Ablation: {best_key[1]} ({best_key[0]})\n{dkey}"),
        ]):
            ax = fig.add_subplot(2, 2, r_idx * 2 + c_idx + 1, projection="3d")
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=col, linewidth=2.2)
            ax.scatter([0], [0], [0], color="green", s=70, label="Start (0,0,0)")
            ax.scatter([pts[-1, 0]], [pts[-1, 1]], [pts[-1, 2]], color="black", s=65, label="End")
            ax.set_xlabel("ΔX (mm)")
            ax.set_ylabel("ΔY (mm)")
            ax.set_zlabel("ΔZ (mm)")
            ax.set_title(title, fontweight="bold", fontsize=9.5)
            ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(CAL_JSON_PATH, "r", encoding="utf-8") as f:
        cal = json.load(f)
    beta_surg = float(cal["depth_calibration_models"]["dares"]["beta_surg"])
    q_z = float(cal["depth_calibration_models"]["dares"]["q_z_rel_alpha_010"])

    dares = load_dares(device=device)
    yolo_tracker = V8YOLOToolTracker(tip_mode="centroid")
    if yolo_tracker._yolo is None:
        raise RuntimeError("YOLO best.pt failed to load")

    demo_infos = select_longest_demo_per_subtask()
    total_raw_frames = sum(d["n_jpg"] for d in demo_infos)
    print(f"Selected {len(demo_infos)} full-length demos ({total_raw_frames} total frames) across tissue_1 & tissue_12.")

    streams_by_mode, skipped_demos = extract_full_length_streams(
        demo_infos, yolo_tracker._yolo, dares, beta_surg, q_z, device
    )

    results: List[dict] = []
    by_tissue_map: Dict[Tuple[str, str], dict] = {}
    curves_map: Dict[Tuple[str, str], Dict[str, dict]] = {}
    per_demo_map: Dict[Tuple[str, str], List[dict]] = {}

    for mode in TIP_MODES:
        for fname, factory in FILTER_SPECS:
            overall, by_tissue, curves, per_demo = evaluate_combo(mode, fname, factory, streams_by_mode[mode])
            results.append(overall)
            by_tissue_map[(mode, fname)] = by_tissue
            curves_map[(mode, fname)] = curves
            per_demo_map[(mode, fname)] = per_demo
            print(
                f"  {mode:13s} | {fname:20s} | RMSE={overall['zero_origin_rmse_mm']:5.2f}mm | "
                f"step={overall['step_median_err_mm']:4.2f}mm | ratio={overall['mean_path_ratio']:4.2f}x | "
                f"r={overall['mean_pearson_r']:5.3f}",
                flush=True,
            )

    best_overall = min(results, key=lambda r: r["zero_origin_rmse_mm"])
    best_key = (best_overall["tip_mode"], best_overall["filter"])
    best_ema = min([r for r in results if r["tip_mode"] == "centroid" and r["filter"].startswith("EMA_")], key=lambda r: r["zero_origin_rmse_mm"])["filter"]
    best_kal = min([r for r in results if r["tip_mode"] == "centroid" and r["filter"].startswith("Kalman_")], key=lambda r: r["zero_origin_rmse_mm"])["filter"]

    t1_rep = _pick_rep_demo(curves_map, "tissue_1", best_key)
    t12_rep = _pick_rep_demo(curves_map, "tissue_12", best_key)

    p_summary = os.path.join(OUT_DIR, "imitatecholec_full_ablation_summary.png")
    p_t1 = os.path.join(OUT_DIR, "imitatecholec_full_ablation_tissue1_trajectories.png")
    p_t12 = os.path.join(OUT_DIR, "imitatecholec_full_ablation_tissue12_trajectories.png")
    p_grid = os.path.join(OUT_DIR, "imitatecholec_full_ablation_gt_vs_best_grid.png")

    plot_summary_21(results, p_summary)
    plot_tissue_ablation(t1_rep, "tissue_1", curves_map, best_ema, best_kal, p_t1)
    plot_tissue_ablation(t12_rep, "tissue_12", curves_map, best_ema, best_kal, p_t12)
    plot_gt_vs_best_grid(t1_rep, t12_rep, best_key, curves_map, p_grid)

    elapsed_s = round(time.time() - t0, 2)
    json_path = os.path.join(OUT_DIR, "imitatecholec_full_length_ablation_report.json")
    md_path = os.path.join(OUT_DIR, "imitatecholec_full_length_ablation_report.md")

    payload = {
        "elapsed_s": elapsed_s,
        "selected_demos": len(demo_infos),
        "total_raw_frames": total_raw_frames,
        "evaluated_demos": best_overall["n_demos"],
        "evaluated_frames": best_overall["n_frames"],
        "skipped_demos": skipped_demos,
        "best_overall": best_overall,
        "representative_demos": {"tissue_1": t1_rep, "tissue_12": t12_rep},
        "ablation_21": results,
        "ablation_by_tissue": {f"{m}__{fn}": bt for (m, fn), bt in by_tissue_map.items()},
        "best_per_demo": per_demo_map[best_key],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    md = [
        "# ImitateCholec Full-Length Stride-1 Zero-Origin 3D Tool Tracking Ablation",
        "",
        f"- **Selected:** `{len(demo_infos)}` longest demos across every subtask (`{total_raw_frames}` raw frames, `stride=1`)",
        f"- **Evaluated:** `{best_overall['n_demos']}` demos (`{best_overall['n_frames']}` tracked frames) | **Skipped:** `{len(skipped_demos)}` | **Elapsed:** `{elapsed_s} s`",
        f"- **Best Combination:** **`{best_overall['tip_mode']} + {best_overall['filter']}`** — RMSE **`{best_overall['zero_origin_rmse_mm']} mm`**, Step Median **`{best_overall['step_median_err_mm']} mm`**, Path Ratio **`{best_overall['mean_path_ratio']}x`**, Mean `r` **`{best_overall['mean_pearson_r']}`**",
        "",
        "## 21-Combination Ablation (`3 Tip Modes x 7 Filters`)",
        "",
        "| Tip Mode | Filter | Demos | Frames | Zero-Origin RMSE (mm) | MAE ΔX/ΔY/ΔZ (mm) | Step Med (mm) | Path Ratio | `r` (ΔX, ΔY, ΔZ) | Mean `r` | 3D Cos>0% | p50 (µs) |",
        "|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|",
    ]
    for r in sorted(results, key=lambda x: x["zero_origin_rmse_mm"]):
        md.append(
            f"| {r['tip_mode']} | {r['filter']} | {r['n_demos']} | {r['n_frames']} | **{r['zero_origin_rmse_mm']}** | "
            f"{r['mae_xyz_mm'][0]}/{r['mae_xyz_mm'][1]}/{r['mae_xyz_mm'][2]} | {r['step_median_err_mm']} | {r['mean_path_ratio']}x | "
            f"{r['pearson_r_xyz']} | {r['mean_pearson_r']} | {r['cos_gt_0_pct']}% | {r['filter_p50_us']} |"
        )

    md.extend([
        "",
        "## Per-Tissue Breakdown (Best Filter per Tip Mode)",
        "",
        "| Tip Mode | Best Filter | `tissue_1` RMSE / StepMed / Ratio / Mean `r` | `tissue_12` RMSE / StepMed / Ratio / Mean `r` |",
        "|---|---|---|---|",
    ])
    for mode in TIP_MODES:
        b = min([r for r in results if r["tip_mode"] == mode], key=lambda x: x["zero_origin_rmse_mm"])
        bt = by_tissue_map[(mode, b["filter"])]
        t1s, t12s = bt["tissue_1"], bt["tissue_12"]
        md.append(
            f"| {mode} | {b['filter']} | {t1s['zero_origin_rmse_mm']}mm / {t1s['step_median_err_mm']}mm / {t1s['mean_path_ratio']}x / {t1s['mean_pearson_r']} | "
            f"{t12s['zero_origin_rmse_mm']}mm / {t12s['step_median_err_mm']}mm / {t12s['mean_path_ratio']}x / {t12s['mean_pearson_r']} |"
        )

    md.extend([
        "",
        f"## Per-Demo Breakdown (`{best_overall['tip_mode']} + {best_overall['filter']}`)",
        "",
        "| Demo | Tissue | Arm | Total | Tracked | Det% | GT Path (mm) | Pred Path (mm) | Ratio | RMSE (mm) | Step Med (mm) | `r` (ΔX, ΔY, ΔZ) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for d in per_demo_map[best_key]:
        md.append(
            f"| {d['demo']} | {d['tissue']} | {d['arm']} | {d['total_frames']} | {d['tracked_frames']} | {d['det_rate_pct']}% | "
            f"{d['gt_path_mm']} | {d['pred_path_mm']} | {d['path_ratio']}x | {d['zero_origin_rmse_mm']} | {d['step_median_err_mm']} | {d['corr_xyz']} |"
        )

    if skipped_demos:
        md.extend(["", "## Skipped Demos", ""])
        for sk in skipped_demos:
            md.append(f"- `{sk['demo']}`: {sk['reason']}")

    md.extend([
        "",
        "## Artifacts",
        f"- Summary 21-Combo Bar Plot: `{p_summary}`",
        f"- `tissue_1` Trajectory Ablation: `{p_t1}`",
        f"- `tissue_12` Trajectory Ablation: `{p_t12}`",
        f"- GT vs Best 3D Grid: `{p_grid}`",
        f"- JSON: `{json_path}`",
    ])
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"DONE in {elapsed_s}s | Best: {best_overall['tip_mode']} + {best_overall['filter']} -> {best_overall['zero_origin_rmse_mm']} mm")
    print(f"Report: {md_path}")


if __name__ == "__main__":
    main()
