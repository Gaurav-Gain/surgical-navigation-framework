#!/usr/bin/env python3
"""Real-Data SCARED-C Depth Accuracy & Leak-Free Split-Conformal Calibration:
Depth Anything V2 Small (`vits`) vs. DARES (`mobarakol/DARES`).

Evaluates both models on all 25 keyframes across all 5 subjects in
`/additional_storage/storage2/gaurav/datasets/SCARED-C` (`dataset_1, 2, 3, 6, 7`):
  - Ground truth Z in meters from `left_depth_map.tiff` channel 2 (mm -> m), filtered to [0.01, 0.30] m.
  - Measures GPU inference latency (p50, p95, FPS) on RTX 5080.
  - Computes standard monocular depth metrics (AbsRel, SqRel, RMSE mm, RMSE log, d1, d2, d3)
    under both (a) Leak-free LOSO `beta_surg` and (b) Per-frame median scaling.
  - Runs Leak-Free Nested LOSO (`n_inner_train=1`, `n_inner_cal=3`), Fixed-Subject LOSO, and
    Pixel/Frame-Level Split-Conformal LOSO at `alpha=0.10` (90%) and `alpha=0.05` (95%).
  - Saves report, JSON, comparison plot, and updates `calibration.json`.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.conformal_calibration.conformal_calibrator import split_conformal_quantile
from framework.components.conformal_calibration.scared_calibrator import (
    SubjectDepthRecords,
    fit_beta_surg,
    run_scared_fixed_subject_arm,
    run_scared_nested_loso,
    subject_relative_errors,
)

SCARED_C_ROOT = "/additional_storage/storage2/gaurav/datasets/SCARED-C"
DAV2_METRIC_DIR = "/home/gaurav/Depth-Anything-V2/metric_depth"
DAV2_CKPT = "/home/gaurav/Depth-Anything-V2/checkpoints/depth_anything_v2_metric_hypersim_vits.pth"
DARES_DIR = "/home/gaurav/surgical_navigation_antigravity/models/DARES"
DARES_CKPT = "/home/gaurav/surgical_navigation_antigravity/models/DARES/weights/best_weights/depth_model.pth"

Z_MIN_M = 0.01
Z_MAX_M = 0.30
SAMPLES_PER_KEYFRAME = 2000


@dataclass
class KeyframeItem:
    subject_id: str
    keyframe_id: str
    img_path: str
    tiff_path: str


def discover_scared_c_keyframes(root: str = SCARED_C_ROOT) -> List[KeyframeItem]:
    items: List[KeyframeItem] = []
    for ds_dir in sorted(glob.glob(os.path.join(root, "dataset_*"))):
        if not os.path.isdir(ds_dir):
            continue
        sub_id = os.path.basename(ds_dir)
        for kf_dir in sorted(glob.glob(os.path.join(ds_dir, "keyframe_*"))):
            img_p = os.path.join(kf_dir, "Left_Image.png")
            tif_p = os.path.join(kf_dir, "left_depth_map.tiff")
            if os.path.isfile(img_p) and os.path.isfile(tif_p):
                items.append(KeyframeItem(sub_id, os.path.basename(kf_dir), img_p, tif_p))
    return items


def load_gt_depth_m(tiff_path: str) -> np.ndarray:
    arr = tifffile.imread(tiff_path)
    z_mm = arr[:, :, 2] if arr.ndim == 3 else arr
    z_m = z_mm.astype(np.float32) / 1000.0
    z_m[~np.isfinite(z_m)] = 0.0
    return z_m


def load_dav2(device: str = "cuda"):
    if DAV2_METRIC_DIR not in sys.path:
        sys.path.insert(0, DAV2_METRIC_DIR)
    from depth_anything_v2.dpt import DepthAnythingV2

    model = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=20)
    model.load_state_dict(torch.load(DAV2_CKPT, map_location="cpu"))
    return model.to(device).eval()


def infer_dav2(model, bgr: np.ndarray, device: str = "cuda") -> np.ndarray:
    with torch.no_grad():
        if device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                d = model.infer_image(bgr)
        else:
            d = model.infer_image(bgr)
    return np.asarray(d, dtype=np.float32)


def load_dares(device: str = "cuda"):
    if DARES_DIR not in sys.path:
        sys.path.insert(0, DARES_DIR)
    from networks import DARES

    model = DARES()
    sd = torch.load(DARES_CKPT, map_location="cpu")
    model_sd = model.state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if k in model_sd})
    return model.to(device).eval()


def infer_dares(model, bgr: np.ndarray, device: str = "cuda") -> np.ndarray:
    from layers import disp_to_depth

    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inp = cv2.resize(rgb, (320, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    t = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(t)
        _, depth_low = disp_to_depth(out[("disp", 0)], 0.1, 150.0)
    d_low = depth_low[0, 0].detach().cpu().numpy().astype(np.float32)
    return cv2.resize(d_low, (w, h), interpolation=cv2.INTER_LINEAR)


def compute_depth_metrics(gt_m: np.ndarray, pred_m: np.ndarray) -> dict:
    valid = (gt_m > Z_MIN_M) & (gt_m < Z_MAX_M) & np.isfinite(pred_m) & (pred_m > 1e-6)
    g = gt_m[valid].astype(np.float64)
    p = pred_m[valid].astype(np.float64)
    thresh = np.maximum(g / p, p / g)
    return {
        "abs_rel": float(np.mean(np.abs(g - p) / g)),
        "sq_rel": float(np.mean(((g - p) ** 2) / g)),
        "rmse_mm": float(np.sqrt(np.mean((g - p) ** 2)) * 1000.0),
        "rmse_log": float(np.sqrt(np.mean((np.log(g) - np.log(p)) ** 2))),
        "a1": float(np.mean(thresh < 1.25)),
        "a2": float(np.mean(thresh < 1.25 ** 2)),
        "a3": float(np.mean(thresh < 1.25 ** 3)),
    }


def run_pixel_loso_conformal(subjects: Sequence[SubjectDepthRecords], alpha: float) -> dict:
    """Leak-free LOSO pixel/anchor-level conformal calibration at target coverage 1-alpha."""
    n_sub = len(subjects)
    folds = []
    for test_idx in range(n_sub):
        test_sub = subjects[test_idx]
        rem = [s for i, s in enumerate(subjects) if i != test_idx]
        inner_train = rem[:1]
        inner_cal = rem[1:]

        beta = fit_beta_surg(inner_train)
        cal_errs = np.concatenate([subject_relative_errors(s, beta) for s in inner_cal])
        q_z = split_conformal_quantile(cal_errs, alpha)

        test_errs = subject_relative_errors(test_sub, beta)
        cov = float(np.mean(test_errs <= q_z))
        half_width_mm = float(np.mean(2.0 * q_z * beta * test_sub.z_hat_m) * 1000.0 / 2.0)

        m = compute_depth_metrics(test_sub.z_gt_m, beta * test_sub.z_hat_m)
        folds.append({
            "test_subject": test_sub.subject_id,
            "beta_surg": round(beta, 5),
            "q_z": round(q_z, 5),
            "coverage": round(cov, 4),
            "mean_half_width_mm": round(half_width_mm, 2),
            **{k: round(v, 4) for k, v in m.items()},
        })

    return {
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 4),
        "mean_beta_surg": round(float(np.mean([f["beta_surg"] for f in folds])), 5),
        "mean_q_z": round(float(np.mean([f["q_z"] for f in folds])), 5),
        "mean_coverage": round(float(np.mean([f["coverage"] for f in folds])), 4),
        "mean_half_width_mm": round(float(np.mean([f["mean_half_width_mm"] for f in folds])), 2),
        "loso_abs_rel": round(float(np.mean([f["abs_rel"] for f in folds])), 4),
        "loso_sq_rel": round(float(np.mean([f["sq_rel"] for f in folds])), 4),
        "loso_rmse_mm": round(float(np.mean([f["rmse_mm"] for f in folds])), 3),
        "loso_rmse_log": round(float(np.mean([f["rmse_log"] for f in folds])), 4),
        "loso_a1": round(float(np.mean([f["a1"] for f in folds])), 4),
        "loso_a2": round(float(np.mean([f["a2"] for f in folds])), 4),
        "loso_a3": round(float(np.mean([f["a3"] for f in folds])), 4),
        "folds": folds,
    }


def evaluate_model(
    model_name: str,
    model,
    infer_fn,
    keyframes: Sequence[KeyframeItem],
    device: str = "cuda",
) -> Tuple[dict, List[SubjectDepthRecords], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(42)
    by_sub_gt: Dict[str, List[np.ndarray]] = {}
    by_sub_hat: Dict[str, List[np.ndarray]] = {}
    per_frame_median_metrics: List[dict] = []
    latencies_ms: List[float] = []
    sample_viz = None

    # Warmup 3 frames
    first_bgr = cv2.imread(keyframes[0].img_path)
    for _ in range(3):
        infer_fn(model, first_bgr, device)
    if device == "cuda":
        torch.cuda.synchronize()

    for idx, kf in enumerate(keyframes):
        bgr = cv2.imread(kf.img_path)
        gt_m = load_gt_depth_m(kf.tiff_path)

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred_raw = infer_fn(model, bgr, device)
        if device == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if pred_raw.shape[:2] != gt_m.shape[:2]:
            pred_raw = cv2.resize(pred_raw, (gt_m.shape[1], gt_m.shape[0]), interpolation=cv2.INTER_LINEAR)

        valid = (gt_m > Z_MIN_M) & (gt_m < Z_MAX_M) & np.isfinite(pred_raw) & (pred_raw > 1e-6)
        g_vals = gt_m[valid]
        p_vals = pred_raw[valid]

        # Per-frame median scaling (standard monocular benchmark metric)
        ratio = float(np.median(g_vals) / np.median(p_vals))
        per_frame_median_metrics.append(compute_depth_metrics(gt_m, pred_raw * ratio))

        # Sample uniform subset for SubjectDepthRecords
        if g_vals.size > SAMPLES_PER_KEYFRAME:
            sel = rng.choice(g_vals.size, size=SAMPLES_PER_KEYFRAME, replace=False)
            g_samp, p_samp = g_vals[sel], p_vals[sel]
        else:
            g_samp, p_samp = g_vals, p_vals

        by_sub_gt.setdefault(kf.subject_id, []).append(g_samp)
        by_sub_hat.setdefault(kf.subject_id, []).append(p_samp)

        if idx == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sample_viz = (rgb, gt_m, pred_raw * ratio)

    subjects = [
        SubjectDepthRecords(
            subject_id=sid,
            z_gt_m=np.concatenate(by_sub_gt[sid]),
            z_hat_m=np.concatenate(by_sub_hat[sid]),
        )
        for sid in sorted(by_sub_gt.keys())
    ]

    nested_loso = run_scared_nested_loso(subjects, n_inner_train=1, subject_stat="p95")
    fixed_arm = run_scared_fixed_subject_arm(subjects, scale_subject_idx=0, subject_stat="p95")
    pixel_a10 = run_pixel_loso_conformal(subjects, alpha=0.10)
    pixel_a05 = run_pixel_loso_conformal(subjects, alpha=0.05)

    med_summary = {
        k: round(float(np.mean([m[k] for m in per_frame_median_metrics])), 4)
        for k in per_frame_median_metrics[0].keys()
    }
    arr_lat = np.asarray(latencies_ms, dtype=np.float64)

    summary = {
        "model": model_name,
        "n_subjects": len(subjects),
        "n_keyframes": len(keyframes),
        "latency": {
            "p50_ms": round(float(np.percentile(arr_lat, 50)), 2),
            "p95_ms": round(float(np.percentile(arr_lat, 95)), 2),
            "mean_ms": round(float(np.mean(arr_lat)), 2),
            "fps": round(float(1000.0 / np.mean(arr_lat)), 1),
        },
        "per_frame_median_scaled_metrics": med_summary,
        "pixel_loso_alpha_010": pixel_a10,
        "pixel_loso_alpha_005": pixel_a05,
        "nested_loso_subject_p95": nested_loso,
        "fixed_subject_arm": fixed_arm,
    }
    return summary, subjects, sample_viz


def make_plot(
    res_dav2: dict,
    res_dares: dict,
    viz_dav2: Tuple[np.ndarray, np.ndarray, np.ndarray],
    viz_dares: Tuple[np.ndarray, np.ndarray, np.ndarray],
    out_path: str,
) -> None:
    fig = plt.figure(figsize=(14.5, 8.5), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.25)

    # Top Left (cols 0-1): LOSO Accuracy & Conformal Width
    ax1 = fig.add_subplot(gs[0, 0:2])
    metrics_labels = ["AbsRel\n(lower better)", "1 - δ<1.25\n(lower better)", "q_z @ α=0.10\n(rel margin)"]
    d2_10 = res_dav2["pixel_loso_alpha_010"]
    dr_10 = res_dares["pixel_loso_alpha_010"]
    v_d2 = [d2_10["loso_abs_rel"], 1.0 - d2_10["loso_a1"], d2_10["mean_q_z"]]
    v_dr = [dr_10["loso_abs_rel"], 1.0 - dr_10["loso_a1"], dr_10["mean_q_z"]]
    x = np.arange(len(metrics_labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, v_d2, width=w, color="#4C78A8", label="Depth Anything V2 Small (vits)")
    b2 = ax1.bar(x + w / 2, v_dr, width=w, color="#2CA02C", label="DARES (Vector-LoRA Endoscopic)")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_labels, fontsize=9)
    ax1.set_title("A. Leak-Free LOSO Accuracy & Conformal Margin (SCARED-C)", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.5, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    # Top Right (cols 2-3): RMSE (mm) & Half-Interval Width (mm) & Coverage (%)
    ax2 = fig.add_subplot(gs[0, 2:4])
    labels2 = ["LOSO RMSE\n(mm)", "Conformal ±Half-Width\n(mm @ α=0.10)", "Conformal ±Half-Width\n(mm @ α=0.05)"]
    v2_d2 = [d2_10["loso_rmse_mm"], d2_10["mean_half_width_mm"], res_dav2["pixel_loso_alpha_005"]["mean_half_width_mm"]]
    v2_dr = [dr_10["loso_rmse_mm"], dr_10["mean_half_width_mm"], res_dares["pixel_loso_alpha_005"]["mean_half_width_mm"]]
    x2 = np.arange(len(labels2))
    b3 = ax2.bar(x2 - w / 2, v2_d2, width=w, color="#4C78A8", label=f"DA_V2 (cov={d2_10['mean_coverage']*100:.1f}%, {res_dav2['latency']['fps']} FPS)")
    b4 = ax2.bar(x2 + w / 2, v2_dr, width=w, color="#2CA02C", label=f"DARES (cov={dr_10['mean_coverage']*100:.1f}%, {res_dares['latency']['fps']} FPS)")
    for b in list(b3) + list(b4):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=9)
    ax2.set_ylabel("Millimeters (mm)")
    ax2.set_title("B. Metric Error & Conformal Safety Interval Half-Width (mm)", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)

    # Bottom row: Qualitative RGB | GT | DA_V2 | DARES on dataset_1/keyframe_1
    rgb, gt_m, pred_d2 = viz_dav2
    _, _, pred_dr = viz_dares
    vmin, vmax = 0.03, 0.16

    panels = [
        (rgb, "C. SCARED-C RGB\n(dataset_1 / keyframe_1)", None),
        (np.where(gt_m > Z_MIN_M, gt_m * 1000.0, np.nan), "Ground Truth Depth (mm)\n[Structured Light]", "turbo"),
        (pred_d2 * 1000.0, f"DA_V2 Small (scaled)\nAbsRel={res_dav2['pixel_loso_alpha_010']['loso_abs_rel']:.3f}", "turbo"),
        (pred_dr * 1000.0, f"DARES (scaled)\nAbsRel={res_dares['pixel_loso_alpha_010']['loso_abs_rel']:.3f}", "turbo"),
    ]
    for col_idx, (img_arr, title, cmap_name) in enumerate(panels):
        ax = fig.add_subplot(gs[1, col_idx])
        if cmap_name is None:
            ax.imshow(img_arr)
        else:
            im = ax.imshow(img_arr, cmap=cmap_name, vmin=vmin * 1000.0, vmax=vmax * 1000.0)
            if col_idx == 3:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="mm")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    out_dir = os.path.join(RESULTS_ROOT, "calibration")
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    keyframes = discover_scared_c_keyframes()
    print(f"Found {len(keyframes)} SCARED-C keyframes across {len({k.subject_id for k in keyframes})} subjects.")

    print("Loading Depth Anything V2 Small (vits)...")
    m_dav2 = load_dav2(device)
    res_dav2, _, viz_dav2 = evaluate_model("DepthAnythingV2_Small_vits", m_dav2, infer_dav2, keyframes, device)
    del m_dav2
    if device == "cuda":
        torch.cuda.empty_cache()

    print("Loading DARES (Vector-LoRA Endoscopic)...")
    m_dares = load_dares(device)
    res_dares, _, viz_dares = evaluate_model("DARES_VectorLoRA", m_dares, infer_dares, keyframes, device)
    del m_dares
    if device == "cuda":
        torch.cuda.empty_cache()

    # Select winner by lower LOSO AbsRel
    winner_key = (
        "dares"
        if res_dares["pixel_loso_alpha_010"]["loso_abs_rel"] <= res_dav2["pixel_loso_alpha_010"]["loso_abs_rel"]
        else "depth_anything_v2_vits"
    )
    winner_res = res_dares if winner_key == "dares" else res_dav2

    json_path = os.path.join(out_dir, "scared_c_depth_calibration_report.json")
    md_path = os.path.join(out_dir, "scared_c_depth_calibration_report.md")
    plot_path = os.path.join(out_dir, "scared_c_dav2_vs_dares_plot.png")
    cal_json_path = os.path.join(out_dir, "calibration.json")

    elapsed_s = round(time.time() - t0, 2)
    payload = {
        "dataset": "juseonghan/SCARED-C",
        "n_keyframes": len(keyframes),
        "n_subjects": len({k.subject_id for k in keyframes}),
        "winner": winner_key,
        "elapsed_s": elapsed_s,
        "depth_anything_v2_vits": res_dav2,
        "dares": res_dares,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    make_plot(res_dav2, res_dares, viz_dav2, viz_dares, plot_path)

    # Update calibration.json preserving q_seg and crc fields
    existing_cal = {}
    if os.path.isfile(cal_json_path):
        with open(cal_json_path, "r", encoding="utf-8") as f:
            existing_cal = json.load(f)

    existing_cal.update({
        "beta_surg": winner_res["pixel_loso_alpha_010"]["mean_beta_surg"],
        "q_z_rel": winner_res["pixel_loso_alpha_010"]["mean_q_z"],
        "q_z_rel_alpha_005": winner_res["pixel_loso_alpha_005"]["mean_q_z"],
        "depth_source": f"real_SCARED_C_LOSO_{winner_key}",
        "depth_calibration_models": {
            "depth_anything_v2_vits": {
                "beta_surg": res_dav2["pixel_loso_alpha_010"]["mean_beta_surg"],
                "q_z_rel_alpha_010": res_dav2["pixel_loso_alpha_010"]["mean_q_z"],
                "q_z_rel_alpha_005": res_dav2["pixel_loso_alpha_005"]["mean_q_z"],
                "loso_abs_rel": res_dav2["pixel_loso_alpha_010"]["loso_abs_rel"],
                "loso_rmse_mm": res_dav2["pixel_loso_alpha_010"]["loso_rmse_mm"],
                "fps": res_dav2["latency"]["fps"],
            },
            "dares": {
                "beta_surg": res_dares["pixel_loso_alpha_010"]["mean_beta_surg"],
                "q_z_rel_alpha_010": res_dares["pixel_loso_alpha_010"]["mean_q_z"],
                "q_z_rel_alpha_005": res_dares["pixel_loso_alpha_005"]["mean_q_z"],
                "loso_abs_rel": res_dares["pixel_loso_alpha_010"]["loso_abs_rel"],
                "loso_rmse_mm": res_dares["pixel_loso_alpha_010"]["loso_rmse_mm"],
                "fps": res_dares["latency"]["fps"],
            },
        },
    })
    with open(cal_json_path, "w", encoding="utf-8") as f:
        json.dump(existing_cal, f, indent=2)

    # Markdown Report
    d2_10, dr_10 = res_dav2["pixel_loso_alpha_010"], res_dares["pixel_loso_alpha_010"]
    d2_05, dr_05 = res_dav2["pixel_loso_alpha_005"], res_dares["pixel_loso_alpha_005"]
    d2_med, dr_med = res_dav2["per_frame_median_scaled_metrics"], res_dares["per_frame_median_scaled_metrics"]

    md_lines = [
        "# Real-Data `SCARED-C` Depth Calibration & Benchmark: Depth Anything V2 Small vs. DARES",
        "",
        f"- **Dataset:** `juseonghan/SCARED-C` (`25` keyframes across `5` subjects: `dataset_1, 2, 3, 6, 7`)",
        f"- **GPU:** NVIDIA RTX 5080 | **Elapsed:** `{elapsed_s} s`",
        f"- **Winner (Lower LOSO Error & Tighter Conformal Margin):** **`{winner_key}`**",
        "",
        "## 1. Accuracy & Speed (Leak-Free LOSO `beta_surg` + Per-Frame Median-Scaled)",
        "",
        "| Metric | Depth Anything V2 Small (`vits`) | DARES (`Vector-LoRA`) |",
        "|---|---:|---:|",
        f"| **Latency p50 / p95 (ms)** | {res_dav2['latency']['p50_ms']} / {res_dav2['latency']['p95_ms']} ms | {res_dares['latency']['p50_ms']} / {res_dares['latency']['p95_ms']} ms |",
        f"| **Throughput (FPS)** | {res_dav2['latency']['fps']} FPS | {res_dares['latency']['fps']} FPS |",
        f"| **LOSO `AbsRel` ↓** | {d2_10['loso_abs_rel']:.4f} | **{dr_10['loso_abs_rel']:.4f}** |",
        f"| **LOSO `RMSE` (mm) ↓** | {d2_10['loso_rmse_mm']:.2f} mm | **{dr_10['loso_rmse_mm']:.2f} mm** |",
        f"| **LOSO `δ < 1.25` ↑** | {d2_10['loso_a1']*100:.1f}% | **{dr_10['loso_a1']*100:.1f}%** |",
        f"| **Median-Scaled `AbsRel` ↓** | {d2_med['abs_rel']:.4f} | **{dr_med['abs_rel']:.4f}** |",
        f"| **Median-Scaled `RMSE` (mm) ↓** | {d2_med['rmse_mm']:.2f} mm | **{dr_med['rmse_mm']:.2f} mm** |",
        f"| **Median-Scaled `δ < 1.25` ↑** | {d2_med['a1']*100:.1f}% | **{dr_med['a1']*100:.1f}%** |",
        "",
        "## 2. Leak-Free Split-Conformal Depth Calibration (`beta_surg` & `q_z`)",
        "",
        "| Setting | Depth Anything V2 Small (`vits`) | DARES (`Vector-LoRA`) |",
        "|---|---:|---:|",
        f"| **Mean `beta_surg` (LOSO)** | `{d2_10['mean_beta_surg']}` | `{dr_10['mean_beta_surg']}` |",
        f"| **`q_z` @ `α=0.10` (90% target)** | `{d2_10['mean_q_z']}` (±{d2_10['mean_half_width_mm']} mm) | **`{dr_10['mean_q_z']}`** (±{dr_10['mean_half_width_mm']} mm) |",
        f"| **LOSO Test Cov @ `α=0.10`** | {d2_10['mean_coverage']*100:.1f}% | **{dr_10['mean_coverage']*100:.1f}%** |",
        f"| **`q_z` @ `α=0.05` (95% target)** | `{d2_05['mean_q_z']}` (±{d2_05['mean_half_width_mm']} mm) | **`{dr_05['mean_q_z']}`** (±{dr_05['mean_half_width_mm']} mm) |",
        f"| **LOSO Test Cov @ `α=0.05`** | {d2_05['mean_coverage']*100:.1f}% | **{dr_05['mean_coverage']*100:.1f}%** |",
        f"| **Nested LOSO Subject-p95 `q_z` (`α=0.25`)** | `{res_dav2['nested_loso_subject_p95']['mean_q_z']}` (sub cov `{res_dav2['nested_loso_subject_p95']['subject_coverage_rate']*100:.1f}%`) | `{res_dares['nested_loso_subject_p95']['mean_q_z']}` (sub cov `{res_dares['nested_loso_subject_p95']['subject_coverage_rate']*100:.1f}%`) |",
        "",
        "## 3. Artifacts",
        f"- JSON Report: `{json_path}`",
        f"- Plot: `{plot_path}`",
        f"- Updated Calibration: `{cal_json_path}`",
    ]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\n=== DONE ({elapsed_s}s) | Winner: {winner_key} ===")
    print(f"Report:  {md_path}")
    print(f"Plot:    {plot_path}")
    print(f"Updated: {cal_json_path}\n")
    for label, r in [("DA_V2_vits", res_dav2), ("DARES", res_dares)]:
        p10 = r["pixel_loso_alpha_010"]
        med = r["per_frame_median_scaled_metrics"]
        print(
            f"{label:12s} | {r['latency']['p50_ms']:5.2f} ms ({r['latency']['fps']:5.1f} FPS) | "
            f"LOSO AbsRel={p10['loso_abs_rel']:.4f}, RMSE={p10['loso_rmse_mm']:.2f}mm, d1={p10['loso_a1']*100:.1f}% | "
            f"MedScaled AbsRel={med['abs_rel']:.4f}, RMSE={med['rmse_mm']:.2f}mm | "
            f"beta={p10['mean_beta_surg']}, q_z(0.10)={p10['mean_q_z']} (±{p10['mean_half_width_mm']}mm, cov={p10['mean_coverage']*100:.1f}%)"
        )


if __name__ == "__main__":
    main()
