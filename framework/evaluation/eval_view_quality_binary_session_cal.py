#!/usr/bin/env python3
"""Standalone Evaluation: Per-Video Clear-Baseline Calibration for Binary CLEAR vs NOT_CLEAR on CholecTrack20/Testing.

Reserves the first K=10 chronologically earliest GT CLEAR frames per video strictly for
per-session clear-baseline calibration, then evaluates held-out balanced 300 CLEAR /
300 SMOKE / 300 STAINEDLENS frames across:
  - M0_Static_Current       : ViewQualityGate(enable_adaptive_baseline=False)
  - M1_Existing_Adaptive    : ViewQualityGate(enable_adaptive_baseline=True) warmed on 10 clear frames
  - M2_SessionCal_Ratio     : Relative degradation rules (Balanced & HighRecall)
  - M3_SessionCal_ZScore    : One-sided robust MAD Z-score S_deg (tau=2.5, 3.0, 3.5) + AUROC

Saves under `/additional_storage/storage2/gaurav/ijcai2027_results/view_quality_binary_session_cal/`:
  - vq_binary_session_cal_report.json
  - vq_binary_session_cal_report.md
  - vq_binary_session_cal_comparison.png
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.view_quality.view_quality import ViewQualityGate

DATASET_DIR = "/additional_storage/storage2/gaurav/datasets/CholecTrack20/Testing"
OUT_DIR = os.path.join(RESULTS_ROOT, "view_quality_binary_session_cal")
GT_NAMES = ("CLEAR", "SMOKE", "STAINEDLENS")


def _extract_features(frame_bgr: np.ndarray, vq_static: ViewQualityGate, vq_adapt: ViewQualityGate) -> dict:
    t0 = time.perf_counter()
    h, w = frame_bgr.shape[:2]
    step_y = max(1, h // 120)
    step_x = max(1, w // 160)
    small = frame_bgr[::step_y, ::step_x] if (step_y > 1 or step_x > 1) else cv2.resize(frame_bgr, (160, 120))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    ch, cw = min(4, gray.shape[0]), min(4, gray.shape[1])
    black_corners = sum(
        1
        for corner in (gray[:ch, :cw], gray[:ch, -cw:], gray[-ch:, :cw], gray[-ch:, -cw:])
        if corner.size > 0 and float(corner.mean()) < 12.0
    )
    lit_mask = gray > 12
    lit_frac = float(np.mean(lit_mask))
    has_black_border = (black_corners >= 2) and (lit_frac >= 0.25)

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    focus_score = float(lap.var())
    th, tw = lap.shape[0] // 4, lap.shape[1] // 4
    tile_vars: List[float] = []
    if th > 0 and tw > 0:
        for ri in range(4):
            r0, r1 = ri * th, (ri + 1) * th
            for ci in range(4):
                c0, c1 = ci * tw, (ci + 1) * tw
                gt = gray[r0:r1, c0:c1]
                if float(np.mean(gt > 15)) < 0.25:
                    continue
                tile_vars.append(float(lap[r0:r1, c0:c1].var()))
    tile_focus_p25 = float(np.percentile(tile_vars, 25)) if tile_vars else focus_score
    tile_focus_med = float(np.median(tile_vars)) if tile_vars else focus_score

    if has_black_border:
        p5, p95 = np.percentile(gray[lit_mask], [5.0, 95.0])
    else:
        p5, p95 = np.percentile(gray, [5.0, 95.0])
    contrast_score = float((p95 - p5) / 255.0)

    col = small[::2, ::2]
    gcol = gray[::2, ::2]
    b, g, r = col[:, :, 0], col[:, :, 1], col[:, :, 2]
    valid = gcol > 15
    if int(np.count_nonzero(valid)) < 25:
        valid = np.ones_like(gcol, dtype=bool)
    cmin = np.minimum(np.minimum(b, g), r)[valid]
    cmax = np.maximum(np.maximum(b, g), r)[valid].astype(np.float32)
    dark_channel = float(cmin.mean()) / 255.0
    sat_score = float(((cmax - cmin.astype(np.float32)) / np.maximum(cmax, 1.0)).mean())
    haze_score = dark_channel * (1.0 - sat_score)

    r_f, g_f, b_f = r.astype(np.float32), g.astype(np.float32), b.astype(np.float32)
    specular = gcol > 245
    blood_wash = (r_f > 130.0) & (r_f > 1.75 * np.maximum(g_f, 1.0)) & (r_f > 1.75 * np.maximum(b_f, 1.0))
    if has_black_border:
        fov_col = gcol > 12
        contam_score = float(np.mean((specular | blood_wash)[fov_col])) if np.any(fov_col) else 1.0
    else:
        dark = gcol < 12
        contam_score = float(np.mean(specular | dark | blood_wash))
    feat_ms = (time.perf_counter() - t0) * 1000.0

    r_stat = vq_static.evaluate(frame_bgr)
    r_adp = vq_adapt.evaluate(frame_bgr)
    return {
        "focus_score": focus_score,
        "contrast_score": contrast_score,
        "dark_channel": dark_channel,
        "saturation_score": sat_score,
        "haze_score": haze_score,
        "contamination_score": contam_score,
        "tile_focus_p25": tile_focus_p25,
        "tile_focus_med": tile_focus_med,
        "m0_is_clear": bool(r_stat.is_clear),
        "m1_is_clear": bool(r_adp.is_clear),
        "feat_ms": feat_ms,
        "m0_ms": float(r_stat.latency_ms),
    }


def _compute_auroc(y_true_pos: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true_pos == 1]
    neg = scores[y_true_pos == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact pairwise AUC via broadcasting
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def _eval_binary_metrics(gt_labels: np.ndarray, pred_not_clear: np.ndarray) -> dict:
    # gt_labels: 0=CLEAR, 1=SMOKE, 2=STAINEDLENS
    clear_mask = gt_labels == 0
    smoke_mask = gt_labels == 1
    stain_mask = gt_labels == 2

    clear_rec = float(np.mean(~pred_not_clear[clear_mask])) if np.any(clear_mask) else 0.0
    smoke_rec = float(np.mean(pred_not_clear[smoke_mask])) if np.any(smoke_mask) else 0.0
    stain_rec = float(np.mean(pred_not_clear[stain_mask])) if np.any(stain_mask) else 0.0

    def _task_metrics(mask: np.ndarray) -> dict:
        y = (gt_labels[mask] > 0)
        p = pred_not_clear[mask]
        tp = int(np.sum(y & p))
        fp = int(np.sum((~y) & p))
        tn = int(np.sum((~y) & (~p)))
        fn = int(np.sum(y & (~p)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
        acc = (tp + tn) / max(len(y), 1)
        return {
            "acc_pct": round(acc * 100.0, 2),
            "precision_pct": round(prec * 100.0, 2),
            "recall_pct": round(rec * 100.0, 2),
            "f1": round(f1, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        }

    return {
        "clear_recall_pct": round(clear_rec * 100.0, 2),
        "smoke_recall_pct": round(smoke_rec * 100.0, 2),
        "stainedlens_recall_pct": round(stain_rec * 100.0, 2),
        "task_a_clear_vs_smoke": _task_metrics(clear_mask | smoke_mask),
        "task_b_clear_vs_all_not_clear": _task_metrics(np.ones_like(gt_labels, dtype=bool)),
    }


def _plot_comparison(results: Dict[str, dict], out_png: str) -> None:
    methods = list(results.keys())
    x = np.arange(len(methods))
    clear_r = [results[m]["clear_recall_pct"] for m in methods]
    smoke_r = [results[m]["smoke_recall_pct"] for m in methods]
    stain_r = [results[m]["stainedlens_recall_pct"] for m in methods]
    f1_a = [results[m]["task_a_clear_vs_smoke"]["f1"] * 100.0 for m in methods]
    f1_b = [results[m]["task_b_clear_vs_all_not_clear"]["f1"] * 100.0 for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
    plt.rcParams.update({"font.size": 9})

    ax = axes[0]
    w = 0.26
    ax.bar(x - w, clear_r, w, label="CLEAR Recall (Specificity)", color="#27ae60")
    ax.bar(x, smoke_r, w, label="SMOKE Recall", color="#e67e22")
    ax.bar(x + w, stain_r, w, label="STAINEDLENS Recall", color="#c0392b")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=24, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Recall (%)")
    ax.set_title("Per-Tag Recall: Static vs. Session Clear-Calibrated")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    w2 = 0.34
    ax.bar(x - w2 / 2, f1_a, w2, label="Task A F1×100 (CLEAR vs SMOKE)", color="#2980b9")
    ax.bar(x + w2 / 2, f1_b, w2, label="Task B F1×100 (CLEAR vs All NOT_CLEAR)", color="#8e44ad")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=24, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Binary F1 (%)")
    ax.set_title("Binary NOT_CLEAR Detection F1 Across Methods")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Test per-video clear-baseline binary CLEAR vs NOT_CLEAR on CholecTrack20.")
    parser.add_argument("--dataset-dir", default=DATASET_DIR)
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--cal-frames-per-video", type=int, default=10)
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()

    t_start = time.perf_counter()
    cal_by_video: Dict[str, Tuple[str, List[int]]] = {}
    heldout_pools: Dict[int, List[Tuple[str, str, int]]] = {0: [], 1: [], 2: []}

    for jp in sorted(glob.glob(os.path.join(args.dataset_dir, "VID*", "VID*.json"))):
        vd = os.path.dirname(jp)
        vname = os.path.basename(vd)
        mp = os.path.join(vd, f"{vname}.mp4")
        if not os.path.isfile(mp):
            continue
        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)

        vid_clear: List[int] = []
        vid_smoke: List[int] = []
        vid_stain: List[int] = []
        for fk in sorted(data["annotations"].keys(), key=lambda x: int(x)):
            objs = data["annotations"][fk]
            if not objs:
                continue
            sm = any(int(o.get("smoke", 0)) == 1 for o in objs)
            st = any(int(o.get("stainedlens", 0)) == 1 for o in objs)
            bl = any(int(o.get("blurred", 0)) == 1 for o in objs)
            fi = int(fk)
            if sm and st:
                continue
            elif sm:
                vid_smoke.append(fi)
            elif st:
                vid_stain.append(fi)
            elif not bl:
                vid_clear.append(fi)

        k_cal = min(args.cal_frames_per_video, max(3, len(vid_clear) // 4)) if vid_clear else 0
        cal_by_video[vname] = (mp, vid_clear[:k_cal])
        for fi in vid_clear[k_cal:]:
            heldout_pools[0].append((vname, mp, fi))
        for fi in vid_smoke:
            heldout_pools[1].append((vname, mp, fi))
        for fi in vid_stain:
            heldout_pools[2].append((vname, mp, fi))

    print(
        f"[INFO] Held-out pools (after reserving first {args.cal_frames_per_video} CLEAR/vid): "
        f"CLEAR={len(heldout_pools[0])}, SMOKE={len(heldout_pools[1])}, STAINEDLENS={len(heldout_pools[2])}"
    )

    # Sample evenly across held-out pools
    eval_by_video: Dict[str, List[Tuple[int, int]]] = defaultdict(list)  # vname -> [(frame_idx, gt_cls)]
    for cls_idx in (0, 1, 2):
        pool = heldout_pools[cls_idx]
        idxs = np.linspace(0, len(pool) - 1, num=min(args.per_class, len(pool)), dtype=int)
        for i in idxs:
            vname, _, fi = pool[int(i)]
            eval_by_video[vname].append((fi, cls_idx))

    # Extract calibration & held-out features per video
    cal_baselines: Dict[str, dict] = {}
    eval_records: List[dict] = []
    feat_lat_ms: List[float] = []
    m0_lat_ms: List[float] = []

    for vname in sorted(cal_by_video.keys()):
        mp, cal_fidxs = cal_by_video[vname]
        ev_items = sorted(eval_by_video.get(vname, []), key=lambda x: x[0])
        if not cal_fidxs and not ev_items:
            continue
        cap = cv2.VideoCapture(mp)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {mp}")

        vq_static = ViewQualityGate(contam_persist_frames=1, enable_adaptive_baseline=False)
        vq_adapt = ViewQualityGate(contam_persist_frames=1, enable_adaptive_baseline=True, baseline_warmup_frames=max(3, len(cal_fidxs)))

        cal_feats = []
        for fi in cal_fidxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            cal_feats.append(_extract_features(bgr, vq_static, vq_adapt))

        # Build robust per-video baseline from the K clear frames
        def _med_mad(arr: List[float], min_scale: float) -> Tuple[float, float]:
            a = np.asarray(arr, dtype=np.float64)
            med = float(np.median(a))
            mad = float(np.median(np.abs(a - med))) * 1.4826
            return med, max(mad, min_scale)

        f_med, f_mad = _med_mad([float(np.log(max(x["focus_score"], 1.0))) for x in cal_feats], 0.15)
        c_med, c_mad = _med_mad([x["contrast_score"] for x in cal_feats], 0.04)
        h_med, h_mad = _med_mad([x["haze_score"] for x in cal_feats], 0.02)
        s_med, s_mad = _med_mad([x["saturation_score"] for x in cal_feats], 0.04)
        tf_med, tf_mad = _med_mad([float(np.log(max(x["tile_focus_p25"], 1.0))) for x in cal_feats], 0.18)

        cal_baselines[vname] = {
            "n_cal": len(cal_feats),
            "focus_med": float(np.median([x["focus_score"] for x in cal_feats])),
            "contrast_med": c_med,
            "haze_med": h_med,
            "sat_med": s_med,
            "tile_focus_p25_med": float(np.median([x["tile_focus_p25"] for x in cal_feats])),
            "log_focus": (f_med, f_mad),
            "contrast": (c_med, c_mad),
            "haze": (h_med, h_mad),
            "sat": (s_med, s_mad),
            "log_tile_p25": (tf_med, tf_mad),
        }

        for fi, gt_cls in ev_items:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            feat = _extract_features(bgr, vq_static, vq_adapt)
            feat["vname"] = vname
            feat["gt_cls"] = gt_cls
            eval_records.append(feat)
            feat_lat_ms.append(feat["feat_ms"])
            m0_lat_ms.append(feat["m0_ms"])
        cap.release()

    gt_labels = np.array([r["gt_cls"] for r in eval_records], dtype=int)

    # Compute predictions for all methods
    pred_m0 = np.array([not r["m0_is_clear"] for r in eval_records], dtype=bool)
    pred_m1 = np.array([not r["m1_is_clear"] for r in eval_records], dtype=bool)

    pred_m2_bal = []
    pred_m2_high = []
    s_deg_scores = []

    for r in eval_records:
        b = cal_baselines[r["vname"]]
        hard = (r["focus_score"] < 5.0) or (r["contamination_score"] >= 0.42)

        # M2_Balanced: relative drops from session clear baseline
        bal_bad = hard or (
            (r["focus_score"] < 0.55 * b["focus_med"])
            or (r["contrast_score"] < 0.72 * b["contrast_med"])
            or (r["haze_score"] > max(b["haze_med"] + 0.05, b["haze_med"] * 1.45))
            or (r["saturation_score"] < 0.75 * b["sat_med"])
            or (r["tile_focus_p25"] < 0.45 * b["tile_focus_p25_med"])
        )
        pred_m2_bal.append(bool(bal_bad))

        # M2_HighRecall: tighter sensitivity to mild haze / local smudge
        high_bad = hard or (
            (r["focus_score"] < 0.68 * b["focus_med"])
            or (r["contrast_score"] < 0.82 * b["contrast_med"])
            or (r["haze_score"] > max(b["haze_med"] + 0.03, b["haze_med"] * 1.28))
            or (r["saturation_score"] < 0.84 * b["sat_med"])
            or (r["tile_focus_p25"] < 0.58 * b["tile_focus_p25_med"])
        )
        pred_m2_high.append(bool(high_bad))

        # M3_ZScore: one-sided standardized degradation score S_deg
        lf = float(np.log(max(r["focus_score"], 1.0)))
        ltf = float(np.log(max(r["tile_focus_p25"], 1.0)))
        z_focus = max(0.0, (b["log_focus"][0] - lf) / b["log_focus"][1])
        z_cont = max(0.0, (b["contrast"][0] - r["contrast_score"]) / b["contrast"][1])
        z_haze = max(0.0, (r["haze_score"] - b["haze"][0]) / b["haze"][1])
        z_sat = max(0.0, (b["sat"][0] - r["saturation_score"]) / b["sat"][1])
        z_tile = max(0.0, (b["log_tile_p25"][0] - ltf) / b["log_tile_p25"][1])
        s_deg = float(np.sqrt(z_focus**2 + z_cont**2 + z_haze**2 + z_sat**2 + z_tile**2))
        if hard:
            s_deg = max(s_deg, 10.0)
        s_deg_scores.append(s_deg)

    s_deg_arr = np.asarray(s_deg_scores, dtype=np.float64)
    results = {
        "M0_Static_Current": _eval_binary_metrics(gt_labels, pred_m0),
        "M1_Existing_Adaptive": _eval_binary_metrics(gt_labels, pred_m1),
        "M2_SessionCal_Bal": _eval_binary_metrics(gt_labels, np.array(pred_m2_bal, dtype=bool)),
        "M2_SessionCal_HighRec": _eval_binary_metrics(gt_labels, np.array(pred_m2_high, dtype=bool)),
        "M3_ZScore_tau2.5": _eval_binary_metrics(gt_labels, s_deg_arr >= 2.5),
        "M3_ZScore_tau3.0": _eval_binary_metrics(gt_labels, s_deg_arr >= 3.0),
        "M3_ZScore_tau3.5": _eval_binary_metrics(gt_labels, s_deg_arr >= 3.5),
    }

    # AUROC for S_deg on Task A (CLEAR vs SMOKE) and Task B (CLEAR vs All NOT_CLEAR)
    mask_a = (gt_labels == 0) | (gt_labels == 1)
    auroc_a = _compute_auroc((gt_labels[mask_a] == 1).astype(int), s_deg_arr[mask_a])
    auroc_b = _compute_auroc((gt_labels > 0).astype(int), s_deg_arr)
    mask_st = (gt_labels == 0) | (gt_labels == 2)
    auroc_stain = _compute_auroc((gt_labels[mask_st] == 2).astype(int), s_deg_arr[mask_st])

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "vq_binary_session_cal_report.json")
    out_md = os.path.join(args.out_dir, "vq_binary_session_cal_report.md")
    out_png = os.path.join(args.out_dir, "vq_binary_session_cal_comparison.png")

    _plot_comparison(results, out_png)

    lines = [
        "# ViewQualityGate: Binary `CLEAR` vs `NOT_CLEAR` via Per-Video Clear-Baseline Calibration (`CholecTrack20/Testing`)",
        "",
        f"- **Calibration:** First `{args.cal_frames_per_video}` GT `CLEAR` frames per video (`{len(cal_baselines)}` videos)",
        f"- **Held-Out Evaluation:** `{int(np.sum(gt_labels==0))}` CLEAR / `{int(np.sum(gt_labels==1))}` SMOKE / `{int(np.sum(gt_labels==2))}` STAINEDLENS = **`{len(gt_labels)}` frames**",
        f"- **Pure CPU Latency:** Feature extractor `p50 = {np.percentile(feat_lat_ms, 50):.3f} ms`, `p95 = {np.percentile(feat_lat_ms, 95):.3f} ms` (Static VQ `p50 = {np.percentile(m0_lat_ms, 50):.3f} ms`)",
        f"- **`M3` Degradation Score AUROC:** Task A (`CLEAR vs SMOKE`) = **`{auroc_a:.4f}`**, Task B (`CLEAR vs All NOT_CLEAR`) = **`{auroc_b:.4f}`**, `CLEAR vs STAINEDLENS` = **`{auroc_stain:.4f}`**",
        f"- **Plot:** `{out_png}`",
        "",
        "| Method | CLEAR Recall (%) | SMOKE Recall (%) | STAINEDLENS Recall (%) | Task A Acc (%) (`CLR vs SMK`) | Task A F1 | Task B Acc (%) (`CLR vs ALL`) | Task B F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, r in results.items():
        ta = r["task_a_clear_vs_smoke"]
        tb = r["task_b_clear_vs_all_not_clear"]
        lines.append(
            f"| {mname} | {r['clear_recall_pct']:.2f} | {r['smoke_recall_pct']:.2f} | "
            f"{r['stainedlens_recall_pct']:.2f} | {ta['acc_pct']:.2f} | {ta['f1']:.4f} | "
            f"{tb['acc_pct']:.2f} | {tb['f1']:.4f} |"
        )
    md_text = "\n".join(lines) + "\n"

    payload = {
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "n_videos": len(cal_baselines),
        "cal_frames_per_video": args.cal_frames_per_video,
        "counts": {
            "CLEAR": int(np.sum(gt_labels == 0)),
            "SMOKE": int(np.sum(gt_labels == 1)),
            "STAINEDLENS": int(np.sum(gt_labels == 2)),
        },
        "latency_ms": {
            "feat_p50": round(float(np.percentile(feat_lat_ms, 50)), 4),
            "feat_p95": round(float(np.percentile(feat_lat_ms, 95)), 4),
            "m0_p50": round(float(np.percentile(m0_lat_ms, 50)), 4),
        },
        "auroc": {
            "task_a_clear_vs_smoke": round(auroc_a, 4),
            "task_b_clear_vs_all_not_clear": round(auroc_b, 4),
            "clear_vs_stainedlens": round(auroc_stain, 4),
        },
        "methods": results,
        "plot_path": out_png,
        "report_md": out_md,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(f"[OK] Done in {payload['elapsed_s']}s")
    print(f"[OK] MD:  {out_md}")
    print(f"[OK] PNG: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
