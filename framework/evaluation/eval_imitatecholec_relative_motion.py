#!/usr/bin/env python3
"""ImitateCholec Zero-Origin Relative 3D Motion: Raw vs. 3D EMA vs. 3D Kalman Ablation.

Evaluates 7 filtering configurations on the exact same continuous 3D tool tip stream
(`YOLO best.pt + DARES`, `fx=897.79, fy=923.18, beta_surg=0.2427`, `scale=1.0`):
  1. Raw (No Filter)
  2. EMA_3D (alpha = 0.25, 0.40, 0.60)
  3. Kalman_3D_CV (6-state [x, y, z, vx, vy, vz] constant-velocity: smooth, balanced, responsive)

Both GT and Predicted trajectories are anchored at `(0, 0, 0)` at `t = 0` (`scale = 1.0`).
Saves ablation plot, Markdown report, and JSON under `/additional_storage/storage2/gaurav/ijcai2027_results/imitatecholec/`.
"""

from __future__ import annotations

import csv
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

IMITATE_ROOT = "/additional_storage/storage2/gaurav/datasets/ImitateCholec"
CAL_JSON_PATH = os.path.join(RESULTS_ROOT, "calibration", "calibration.json")
OUT_DIR = os.path.join(RESULTS_ROOT, "imitatecholec")

FX, FY, CX, CY = 897.79, 923.18, 480.0, 270.0


class EMA3DFilter:
    """3D Exponential Moving Average filter with missed-frame coasting."""

    def __init__(self, alpha: float = 0.40) -> None:
        self.alpha = float(alpha)
        self.state: Optional[np.ndarray] = None

    def step(self, meas: Optional[np.ndarray], dt: float = 0.04) -> Optional[np.ndarray]:
        if meas is not None:
            if self.state is None:
                self.state = meas.copy()
            else:
                self.state = self.alpha * meas + (1.0 - self.alpha) * self.state
        return self.state.copy() if self.state is not None else None


class Kalman3DCVFilter:
    """6-state 3D Constant-Velocity Kalman Filter [x, y, z, vx, vy, vz] with real dt."""

    def __init__(self, q_proc: float = 5e-4, r_meas: float = 1e-3) -> None:
        self.q_proc = float(q_proc)
        self.r_meas = float(r_meas)
        self.x: Optional[np.ndarray] = None  # (6,)
        self.P: Optional[np.ndarray] = None  # (6, 6)
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.R = np.eye(3) * self.r_meas

    def step(self, meas: Optional[np.ndarray], dt: float = 0.04) -> Optional[np.ndarray]:
        dt = float(np.clip(dt, 1e-3, 0.5))
        if self.x is None:
            if meas is None:
                return None
            self.x = np.array([meas[0], meas[1], meas[2], 0.0, 0.0, 0.0], dtype=np.float64)
            self.P = np.eye(6, dtype=np.float64) * 1e-2
            return self.x[:3].copy()

        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        # Process noise
        q = self.q_proc
        Q = np.diag([q * dt, q * dt, q * dt, q * 10.0 * dt, q * 10.0 * dt, q * 10.0 * dt])

        # Predict
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

        # Update if measurement present
        if meas is not None:
            y = meas - self.H @ self.x
            S = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(6) - K @ self.H) @ self.P

        return self.x[:3].copy()


def _select_test_demos(max_per_tissue: int = 6) -> List[str]:
    selected: List[str] = []
    for tissue in ("tissue_1", "tissue_12"):
        tdir = os.path.join(IMITATE_ROOT, tissue)
        tasks = sorted(
            [d for d in os.listdir(tdir) if os.path.isdir(os.path.join(tdir, d))],
            key=lambda p: int(p.split("_")[0]) if p.split("_")[0].isdigit() else 999,
        )
        step = max(1, len(tasks) // max_per_tissue)
        for tk in tasks[::step][:max_per_tissue]:
            demos = sorted(glob.glob(os.path.join(tdir, tk, "*", "kinematics.csv")), key=lambda p: os.path.getsize(p))
            if demos:
                selected.append(os.path.dirname(demos[-1]))
    return selected


def _so3_align_zero_origin(dp_src: np.ndarray, dp_dst: np.ndarray) -> np.ndarray:
    cov = dp_dst.T @ dp_src
    U, _, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return (R @ dp_src.T).T


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def extract_raw_streams(demos: Sequence[str], yolo: V8YOLOToolTracker, dares, beta_surg: float, q_z: float, device: str) -> List[dict]:
    """Single-pass GPU extraction with up to 3-frame dropout coasting."""
    streams = []
    for demo_dir in demos:
        demo_rel = os.path.relpath(demo_dir, IMITATE_ROOT)
        rows = list(csv.DictReader(open(os.path.join(demo_dir, "kinematics.csv"), "r", encoding="utf-8")))
        imgs = sorted(glob.glob(os.path.join(demo_dir, "da_vinci_stereo_left", "*.jpg")))
        n_steps = min(len(rows), len(imgs))
        if n_steps < 12:
            continue

        p1_all = np.array([[float(r["psm1_pose.position.x"]), float(r["psm1_pose.position.y"]), float(r["psm1_pose.position.z"])] for r in rows[:n_steps]])
        p2_all = np.array([[float(r["psm2_pose.position.x"]), float(r["psm2_pose.position.y"]), float(r["psm2_pose.position.z"])] for r in rows[:n_steps]])
        t1 = float(np.sum(np.linalg.norm(np.diff(p1_all, axis=0), axis=1)))
        t2 = float(np.sum(np.linalg.norm(np.diff(p2_all, axis=0), axis=1)))
        use_psm1 = t1 >= t2
        gt_all = p1_all if use_psm1 else p2_all

        dmaint = DepthMaintenance(beta_surg=beta_surg, q_z=q_z)
        prev_uv: Optional[Tuple[float, float]] = None
        missed = 0
        seq = []  # list of (t_s, gt_3d_m, raw_pred_3d_m_or_None)

        for idx in range(0, n_steps, 3):
            bgr = cv2.imread(imgs[idx])
            if bgr is None:
                continue
            t_s = float(rows[idx]["timestamp"]) / 1e9
            ts_list = yolo.predict_frame(bgr)
            meas_3d = None
            if ts_list:
                if prev_uv is None:
                    ts_sorted = sorted(ts_list, key=lambda t: t.tip_xy[0])
                    chosen = ts_sorted[-1] if use_psm1 else ts_sorted[0]
                    ok = True
                else:
                    dists = [float(np.hypot(t.tip_xy[0] - prev_uv[0], t.tip_xy[1] - prev_uv[1])) for t in ts_list]
                    mi = int(np.argmin(dists))
                    ok = dists[mi] <= 120.0
                    chosen = ts_list[mi]
                if ok:
                    u, v = chosen.tip_xy
                    prev_uv = (u, v)
                    missed = 0
                    dm = infer_dares(dares, bgr, device=device)
                    zm = dmaint.query_anchor_depth(dm, "Tool", "active", u, v).z_m
                    meas_3d = np.array([((u - CX) / FX) * zm, ((v - CY) / FY) * zm, zm], dtype=np.float64)
                else:
                    missed += 1
            else:
                missed += 1

            if prev_uv is not None and missed <= 3:
                seq.append((t_s, gt_all[idx], meas_3d))
            elif missed > 3 and len(seq) >= 8:
                break

        if sum(1 for _, _, m in seq if m is not None) >= 8:
            streams.append({"demo": demo_rel, "arm": "PSM1" if use_psm1 else "PSM2", "seq": seq})
    return streams


def evaluate_filter(name: str, filter_factory, streams: Sequence[dict]) -> Tuple[dict, dict]:
    all_dg, all_dp_rot, all_sg, all_sp = [], [], [], []
    path_ratios, lats_us = [], []
    demo_curves = {}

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

        if len(g_list) < 8:
            continue
        G = np.asarray(g_list)
        P = np.asarray(p_list)
        T = np.asarray(t_list) - t_list[0]
        dG = (G - G[0]) * 1000.0
        dP = _so3_align_zero_origin((P - P[0]) * 1000.0, dG)
        sG = np.diff(dG, axis=0)
        sP = np.diff(dP, axis=0)

        all_dg.append(dG)
        all_dp_rot.append(dP)
        all_sg.append(sG)
        all_sp.append(sP)
        pg = float(np.sum(np.linalg.norm(sG, axis=1)))
        pp = float(np.sum(np.linalg.norm(sP, axis=1)))
        path_ratios.append(pp / max(pg, 1e-6))
        demo_curves[st["demo"]] = {"arm": st["arm"], "t": T, "dG": dG, "dP": dP, "gt_path": pg}

    DG, DP = np.vstack(all_dg), np.vstack(all_dp_rot)
    SG, SP = np.vstack(all_sg), np.vstack(all_sp)

    rmse = float(np.sqrt(np.mean(np.sum((DG - DP) ** 2, axis=1))))
    mae_xyz = [round(float(v), 2) for v in np.mean(np.abs(DG - DP), axis=0)]
    corr_xyz = [round(_safe_pearson(DG[:, k], DP[:, k]), 3) for k in range(3)]
    step_errs = np.linalg.norm(SG - SP, axis=1)

    dir_agree = {}
    for k, aname in enumerate(["X_LeftRight", "Y_UpDown", "Z_InOut"]):
        act = np.abs(SG[:, k]) >= 1.5
        dir_agree[aname] = round(100.0 * float(np.mean(np.sign(SG[act, k]) == np.sign(SP[act, k]))), 1) if np.any(act) else 0.0

    ng, np_ = np.linalg.norm(SG, axis=1), np.linalg.norm(SP, axis=1)
    act3d = (ng >= 2.0) & (np_ >= 1e-4)
    cos_vals = np.sum(SG[act3d] * SP[act3d], axis=1) / (ng[act3d] * np_[act3d]) if np.any(act3d) else np.array([0.0])

    summary = {
        "method": name,
        "n_demos": len(demo_curves),
        "n_frames": int(len(DG)),
        "zero_origin_rmse_mm": round(rmse, 2),
        "mae_xyz_mm": mae_xyz,
        "pearson_r_xyz": corr_xyz,
        "step_median_err_mm": round(float(np.median(step_errs)), 2),
        "step_mean_err_mm": round(float(np.mean(step_errs)), 2),
        "mean_path_ratio": round(float(np.mean(path_ratios)), 2),
        "dir_agree_pct": dir_agree,
        "cos_gt_0_pct": round(100.0 * float(np.mean(cos_vals > 0)), 1),
        "mean_3d_cos": round(float(np.mean(cos_vals)), 3),
        "filter_p50_us": round(float(np.percentile(lats_us, 50)), 2),
    }
    return summary, demo_curves


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cal = json.load(open(CAL_JSON_PATH, "r", encoding="utf-8"))
    beta_surg = float(cal["depth_calibration_models"]["dares"]["beta_surg"])
    q_z = float(cal["depth_calibration_models"]["dares"]["q_z_rel_alpha_010"])

    dares = load_dares(device=device)
    yolo = V8YOLOToolTracker(tip_mode="centroid")
    demos = _select_test_demos(max_per_tissue=6)

    print("Extracting continuous 3D streams (with 3-frame dropout coasting)...")
    streams = extract_raw_streams(demos, yolo, dares, beta_surg, q_z, device)
    print(f"Extracted {len(streams)} continuous demos.")

    configs = [
        ("Raw_NoFilter", lambda: None),
        ("EMA_3D_a0.25", lambda: EMA3DFilter(alpha=0.25)),
        ("EMA_3D_a0.40", lambda: EMA3DFilter(alpha=0.40)),
        ("EMA_3D_a0.60", lambda: EMA3DFilter(alpha=0.60)),
        ("Kalman_3D_Smooth", lambda: Kalman3DCVFilter(q_proc=1e-4, r_meas=2e-3)),
        ("Kalman_3D_Balanced", lambda: Kalman3DCVFilter(q_proc=5e-4, r_meas=1e-3)),
        ("Kalman_3D_Responsive", lambda: Kalman3DCVFilter(q_proc=2e-3, r_meas=5e-4)),
    ]

    results, curves_by_name = [], {}
    for cname, factory in configs:
        res, curves = evaluate_filter(cname, factory, streams)
        results.append(res)
        curves_by_name[cname] = curves
        print(
            f"  {cname:22s} | RMSE={res['zero_origin_rmse_mm']:5.2f}mm | step_med={res['step_median_err_mm']:4.2f}mm | "
            f"path_ratio={res['mean_path_ratio']:4.2f}x | cos>0={res['cos_gt_0_pct']:5.1f}% | r_Z={res['pearson_r_xyz'][2]:.3f}"
        )

    best_ema = min([r for r in results if r["method"].startswith("EMA")], key=lambda r: r["zero_origin_rmse_mm"])
    best_kal = min([r for r in results if r["method"].startswith("Kalman")], key=lambda r: r["zero_origin_rmse_mm"])
    winner = min(results, key=lambda r: (r["zero_origin_rmse_mm"], abs(r["mean_path_ratio"] - 1.0)))

    # Pick longest-travel demo for visual comparison
    rep_demo = max(curves_by_name["Raw_NoFilter"].keys(), key=lambda k: curves_by_name["Raw_NoFilter"][k]["gt_path"])
    c_raw = curves_by_name["Raw_NoFilter"][rep_demo]
    c_ema = curves_by_name[best_ema["method"]][rep_demo]
    c_kal = curves_by_name[best_kal["method"]][rep_demo]

    # --- 2x2 Ablation Plot ---
    plot_path = os.path.join(OUT_DIR, "imitatecholec_relative_3d_motion.png")
    fig = plt.figure(figsize=(14.5, 9.5), dpi=150)

    # Panel A: 3D Trajectory Overlay (GT vs Raw vs Best EMA vs Best Kalman)
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.plot(c_raw["dG"][:, 0], c_raw["dG"][:, 1], c_raw["dG"][:, 2], color="black", linewidth=2.4, label=f"GT {c_raw['arm']}")
    ax1.plot(c_raw["dP"][:, 0], c_raw["dP"][:, 1], c_raw["dP"][:, 2], color="#7F7F7F", alpha=0.55, linewidth=1.2, label="Raw (No Filter)")
    ax1.plot(c_ema["dP"][:, 0], c_ema["dP"][:, 1], c_ema["dP"][:, 2], color="#1F77B4", linestyle="--", linewidth=1.9, label=best_ema["method"])
    ax1.plot(c_kal["dP"][:, 0], c_kal["dP"][:, 1], c_kal["dP"][:, 2], color="#2CA02C", linewidth=2.0, label=best_kal["method"])
    ax1.set_xlabel("ΔX (mm)"); ax1.set_ylabel("ΔY (mm)"); ax1.set_zlabel("ΔZ (mm)")
    ax1.set_title(f"A. Zero-Origin 3D Trajectory ({rep_demo})", fontweight="bold", fontsize=10)
    ax1.legend(fontsize=7.5)

    # Panel B: ΔX & ΔZ time-series smoothing
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(c_raw["t"], c_raw["dG"][:, 0], color="black", linewidth=2.2, label="GT ΔX")
    ax2.plot(c_raw["t"], c_raw["dP"][:, 0], color="#7F7F7F", alpha=0.5, linewidth=1.1, label="Raw ΔX")
    ax2.plot(c_kal["t"], c_kal["dP"][:, 0], color="#2CA02C", linewidth=2.0, label=f"{best_kal['method']} ΔX")
    ax2.plot(c_ema["t"], c_ema["dP"][:, 0], color="#1F77B4", linestyle="--", linewidth=1.8, label=f"{best_ema['method']} ΔX")
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("ΔX from Start (mm)")
    ax2.set_title("B. Jitter Suppression Over Time (ΔX, mm)", fontweight="bold", fontsize=10)
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    # Panel C: Zero-Origin RMSE & Step Median Error across all 7 configs
    ax3 = fig.add_subplot(2, 2, 3)
    names = [r["method"] for r in results]
    x = np.arange(len(names))
    w = 0.36
    rmses = [r["zero_origin_rmse_mm"] for r in results]
    steps = [r["step_median_err_mm"] for r in results]
    ax3.bar(x - w / 2, rmses, width=w, color="#4C78A8", label="Zero-Origin 3D RMSE (mm)")
    ax3.bar(x + w / 2, steps, width=w, color="#2CA02C", label="Median Step Err (mm)")
    for i in range(len(x)):
        ax3.text(x[i] - w / 2, rmses[i] + 0.25, f"{rmses[i]:.1f}", ha="center", fontsize=7.5)
        ax3.text(x[i] + w / 2, steps[i] + 0.25, f"{steps[i]:.2f}", ha="center", fontsize=7.5)
    ax3.set_xticks(x); ax3.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
    ax3.set_ylabel("Millimeters (mm)")
    ax3.set_title("C. Error Reduction: Raw vs. 3D EMA vs. 3D Kalman", fontweight="bold", fontsize=10)
    ax3.legend(fontsize=8); ax3.grid(axis="y", alpha=0.3)

    # Panel D: Path-Length Ratio (Ideal = 1.0x) & 3D Cos > 0 (%)
    ax4 = fig.add_subplot(2, 2, 4)
    pratios = [r["mean_path_ratio"] for r in results]
    ax4.bar(x, pratios, width=0.52, color=["#7F7F7F" if i == 0 else ("#1F77B4" if "EMA" in n else "#2CA02C") for i, n in enumerate(names)])
    ax4.axhline(1.0, color="red", linestyle="--", linewidth=1.5, label="Ideal Path Ratio = 1.0×")
    for i, pr in enumerate(pratios):
        ax4.text(x[i], pr + 0.08, f"{pr:.2f}×", ha="center", fontsize=8, fontweight="bold")
    ax4.set_xticks(x); ax4.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
    ax4.set_ylabel("Path Length Ratio (Pred / GT)")
    ax4.set_title("D. Path-Length Inflation Eliminated (Closer to 1.0× is Better)", fontweight="bold", fontsize=10)
    ax4.legend(fontsize=8); ax4.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    elapsed_s = round(time.time() - t0, 2)
    json_path = os.path.join(OUT_DIR, "imitatecholec_relative_motion_report.json")
    md_path = os.path.join(OUT_DIR, "imitatecholec_relative_motion_report.md")

    payload = {
        "elapsed_s": elapsed_s,
        "n_demos": len(streams),
        "winner": winner["method"],
        "best_ema": best_ema["method"],
        "best_kalman": best_kal["method"],
        "ablation": results,
    }
    json.dump(payload, open(json_path, "w", encoding="utf-8"), indent=2)

    md = [
        "# ImitateCholec Zero-Origin Relative 3D Motion: Raw vs. 3D EMA vs. 3D Kalman Ablation",
        "",
        f"- **Evaluated:** `{len(streams)}` continuous demos (`{results[0]['n_frames']}` frames, `scale=1.0` zero-origin) | **Elapsed:** `{elapsed_s} s`",
        f"- **Overall Winner:** **`{winner['method']}`** (Zero-Origin RMSE = **`{winner['zero_origin_rmse_mm']} mm`**, Step Median = **`{winner['step_median_err_mm']} mm`**, Path Ratio = **`{winner['mean_path_ratio']}×`**, `3D Cos>0 = {winner['cos_gt_0_pct']}%`)",
        "",
        "## Ablation Table (All 7 Configurations)",
        "",
        "| Method | Zero-Origin RMSE ↓ | MAE (ΔX / ΔY / ΔZ) mm | Step Med Err ↓ | Path Ratio (1.0× ideal) | `r` (ΔX, ΔY, ΔZ) | Dir Agree (X / Y / Z) | `Cos>0` % | Filter p50 |",
        "|---|---:|---|---:|---:|---|---|---:|---:|",
    ]
    for r in results:
        d = r["dir_agree_pct"]
        md.append(
            f"| {r['method']} | **{r['zero_origin_rmse_mm']} mm** | {r['mae_xyz_mm'][0]}/{r['mae_xyz_mm'][1]}/{r['mae_xyz_mm'][2]} | "
            f"{r['step_median_err_mm']} mm | **{r['mean_path_ratio']}×** | {r['pearson_r_xyz']} | "
            f"{d['X_LeftRight']}/{d['Y_UpDown']}/{d['Z_InOut']}% | {r['cos_gt_0_pct']}% | {r['filter_p50_us']} µs |"
        )
    md.extend([
        "",
        "## Artifacts",
        f"- Plot: `{plot_path}`",
        f"- JSON: `{json_path}`",
    ])
    open(md_path, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"\n=== WINNER: {winner['method']} ({elapsed_s}s) ===")
    print(f"Report: {md_path}\nPlot:   {plot_path}")


if __name__ == "__main__":
    main()
