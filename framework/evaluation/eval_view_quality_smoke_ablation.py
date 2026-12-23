#!/usr/bin/env python3
"""Leak-free Ablation on CholecTrack20 (Training -> Validation -> Testing) for ViewQuality Smoke Detection.

Compares:
  - M0_Static_Current       : ViewQualityGate(enable_adaptive_baseline=False)
  - M1_Existing_Adaptive    : ViewQualityGate(enable_adaptive_baseline=True)
  - Opt1_LocalPlume_Rules   : M1 + 4x4 tile local-plume haze & adaptive contrast rules
  - Opt2_LogReg_Global      : L2 Logistic Regression on 12 Global+EMA features
  - Opt1+Opt2_LogReg_Full   : L2 Logistic Regression on all 19 (Global+EMA + Local-Plume) features

Strict split separation:
  - Training   : fit standardization + L2 logistic regression weights
  - Validation : select High-Spec (CLEAR recall >= 85%) & Balanced-F1 thresholds
  - Testing    : held-out evaluation (first 10 CLEAR frames/video used for warmup only)

Saves under `/additional_storage/storage2/gaurav/ijcai2027_results/view_quality_smoke_ablation/`:
  - vq_smoke_ablation_report.json
  - vq_smoke_ablation_report.md
  - vq_smoke_ablation_comparison.png
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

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

CH20_ROOT = "/additional_storage/storage2/gaurav/datasets/CholecTrack20"
OUT_DIR = os.path.join(RESULTS_ROOT, "view_quality_smoke_ablation")

GLOBAL_FEAT_NAMES = [
    "log_focus",
    "contrast_score",
    "dark_channel",
    "saturation_score",
    "haze_score",
    "contamination_score",
    "blurred_tile_frac",
    "lit_frac",
    "d_log_focus",
    "d_haze",
    "r_haze",
    "r_sat",
]
PLUME_FEAT_NAMES = [
    "tile_haze_p75",
    "tile_haze_max",
    "tile_haze_spread",
    "log_tile_focus_p25",
    "tile_sat_p25",
    "d_contrast",
    "d_tile_haze_p75",
]
ALL_FEAT_NAMES = GLOBAL_FEAT_NAMES + PLUME_FEAT_NAMES


def _extract_raw_cues(frame_bgr: np.ndarray) -> Tuple[dict, float]:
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
    cmin_all = np.minimum(np.minimum(b, g), r)
    cmax_all = np.maximum(np.maximum(b, g), r).astype(np.float32)
    cmin = cmin_all[valid]
    cmax = cmax_all[valid]
    dark_channel = float(cmin.mean()) / 255.0
    sat_score = float(((cmax - cmin.astype(np.float32)) / np.maximum(cmax, 1.0)).mean())
    haze_score = dark_channel * (1.0 - sat_score)

    # 4x4 tile-wise focus & local-plume haze / saturation
    th, tw = lap.shape[0] // 4, lap.shape[1] // 4
    blurred_tile_frac = 0.0
    tile_hazes: List[float] = []
    tile_sats: List[float] = []
    tile_focuses: List[float] = []
    if th > 0 and tw > 0:
        blurred_tiles = 0
        valid_tiles = 0
        for ri in range(4):
            r0, r1 = ri * th, (ri + 1) * th
            sr0, sr1 = r0 // 2, max(r0 // 2 + 1, r1 // 2)
            for ci in range(4):
                c0, c1 = ci * tw, (ci + 1) * tw
                sc0, sc1 = c0 // 2, max(c0 // 2 + 1, c1 // 2)
                gt = gray[r0:r1, c0:c1]
                if float(np.mean(gt > 15)) < 0.25:
                    continue
                valid_tiles += 1
                tv = float(lap[r0:r1, c0:c1].var())
                tile_focuses.append(tv)
                if tv < 15.0:
                    blurred_tiles += 1
                tcmin = cmin_all[sr0:sr1, sc0:sc1]
                tcmax = cmax_all[sr0:sr1, sc0:sc1]
                tdc = float(tcmin.mean()) / 255.0
                tsat = float(((tcmax - tcmin.astype(np.float32)) / np.maximum(tcmax, 1.0)).mean())
                tile_hazes.append(tdc * (1.0 - tsat))
                tile_sats.append(tsat)
        if valid_tiles > 0:
            blurred_tile_frac = blurred_tiles / float(valid_tiles)

    if tile_hazes:
        tile_haze_p75 = float(np.percentile(tile_hazes, 75))
        tile_haze_p25 = float(np.percentile(tile_hazes, 25))
        tile_haze_max = float(np.max(tile_hazes))
        tile_haze_spread = tile_haze_p75 - tile_haze_p25
        tile_focus_p25 = float(np.percentile(tile_focuses, 25))
        tile_sat_p25 = float(np.percentile(tile_sats, 25))
    else:
        tile_haze_p75 = haze_score
        tile_haze_max = haze_score
        tile_haze_spread = 0.0
        tile_focus_p25 = focus_score
        tile_sat_p25 = sat_score

    r_f, g_f, b_f = r.astype(np.float32), g.astype(np.float32), b.astype(np.float32)
    specular = gcol > 245
    blood_wash = (r_f > 130.0) & (r_f > 1.75 * np.maximum(g_f, 1.0)) & (r_f > 1.75 * np.maximum(b_f, 1.0))
    if has_black_border:
        fov_col = gcol > 12
        contam_score = float(np.mean((specular | blood_wash)[fov_col])) if np.any(fov_col) else 1.0
    else:
        dark = gcol < 12
        contam_score = float(np.mean(specular | dark | blood_wash))

    lat_ms = (time.perf_counter() - t0) * 1000.0
    cues = {
        "focus_score": focus_score,
        "log_focus": float(np.log(max(focus_score, 1.0))),
        "contrast_score": contrast_score,
        "dark_channel": dark_channel,
        "saturation_score": sat_score,
        "haze_score": haze_score,
        "contamination_score": contam_score,
        "blurred_tile_frac": blurred_tile_frac,
        "lit_frac": lit_frac,
        "tile_haze_p75": tile_haze_p75,
        "tile_haze_max": tile_haze_max,
        "tile_haze_spread": tile_haze_spread,
        "log_tile_focus_p25": float(np.log(max(tile_focus_p25, 1.0))),
        "tile_sat_p25": tile_sat_p25,
    }
    return cues, lat_ms


def _collect_split(
    split_name: str,
    max_per_class: int,
    include_stain: bool,
    cal_frames_per_video: int = 10,
) -> Tuple[List[dict], List[float], List[float]]:
    split_dir = os.path.join(CH20_ROOT, split_name)
    cal_by_vid: Dict[str, Tuple[str, List[int]]] = {}
    pools: Dict[int, List[Tuple[str, str, int]]] = {0: [], 1: [], 2: []}

    for jp in sorted(glob.glob(os.path.join(split_dir, "VID*", "VID*.json"))):
        vd = os.path.dirname(jp)
        vname = os.path.basename(vd)
        mp = os.path.join(vd, f"{vname}.mp4")
        frames_dir = os.path.join(vd, "Frames")
        has_mp4 = os.path.isfile(mp)
        has_frames_dir = os.path.isdir(frames_dir)
        if not has_mp4 and not has_frames_dir:
            continue
        source_path = mp if has_mp4 else frames_dir
        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)
        vc, vs, vst = [], [], []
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
                vs.append(fi)
            elif st:
                vst.append(fi)
            elif not bl:
                vc.append(fi)
        kcal = min(cal_frames_per_video, max(3, len(vc) // 4)) if vc else 0
        cal_by_vid[vname] = (source_path, vc[:kcal])
        for fi in vc[kcal:]:
            pools[0].append((vname, source_path, fi))
        for fi in vs:
            pools[1].append((vname, source_path, fi))
        if include_stain:
            for fi in vst:
                pools[2].append((vname, source_path, fi))

    classes_to_sample = (0, 1, 2) if include_stain else (0, 1)
    by_vid: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for c in classes_to_sample:
        pool = pools[c]
        if not pool:
            continue
        n_samp = min(max_per_class, len(pool))
        idxs = np.linspace(0, len(pool) - 1, num=n_samp, dtype=int)
        for i in idxs:
            vn, _, fi = pool[int(i)]
            by_vid[vn].append((fi, c))

    records: List[dict] = []
    cue_lats: List[float] = []
    m0_lats: List[float] = []
    alpha = 0.05

    for vname in sorted(cal_by_vid.keys()):
        src_path, cal_fidxs = cal_by_vid[vname]
        ev_items = sorted(by_vid.get(vname, []), key=lambda x: x[0])
        if not ev_items:
            continue
        is_dir = os.path.isdir(src_path)
        cap = None if is_dir else cv2.VideoCapture(src_path)
        if cap is not None and not cap.isOpened():
            raise RuntimeError(f"Cannot open {src_path}")

        def _read_frame(fi_idx: int) -> Optional[np.ndarray]:
            if is_dir:
                fp = os.path.join(src_path, f"{fi_idx:06d}.png")
                return cv2.imread(fp, cv2.IMREAD_COLOR) if os.path.isfile(fp) else None
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi_idx)
            ok_r, img_r = cap.read()
            return img_r if (ok_r and img_r is not None) else None

        vq_static = ViewQualityGate(contam_persist_frames=1, enable_adaptive_baseline=False)
        vq_adapt = ViewQualityGate(contam_persist_frames=1, enable_adaptive_baseline=True, baseline_warmup_frames=max(3, len(cal_fidxs)))

        base = None
        for fi in cal_fidxs:
            bgr = _read_frame(fi)
            if bgr is None:
                continue
            vq_adapt.evaluate(bgr)
            cues, _ = _extract_raw_cues(bgr)
            if base is None:
                base = {
                    "log_focus": cues["log_focus"],
                    "contrast": cues["contrast_score"],
                    "haze": cues["haze_score"],
                    "sat": cues["saturation_score"],
                    "tile_haze_p75": cues["tile_haze_p75"],
                    "tile_sat_p25": cues["tile_sat_p25"],
                }
            else:
                base["log_focus"] = (1 - alpha) * base["log_focus"] + alpha * cues["log_focus"]
                base["contrast"] = (1 - alpha) * base["contrast"] + alpha * cues["contrast_score"]
                base["haze"] = (1 - alpha) * base["haze"] + alpha * cues["haze_score"]
                base["sat"] = (1 - alpha) * base["sat"] + alpha * cues["saturation_score"]
                base["tile_haze_p75"] = (1 - alpha) * base["tile_haze_p75"] + alpha * cues["tile_haze_p75"]
                base["tile_sat_p25"] = (1 - alpha) * base["tile_sat_p25"] + alpha * cues["tile_sat_p25"]

        for fi, gt_cls in ev_items:
            bgr = _read_frame(fi)
            if bgr is None:
                continue
            r0 = vq_static.evaluate(bgr)
            r1 = vq_adapt.evaluate(bgr)
            cues, lat = _extract_raw_cues(bgr)
            cue_lats.append(lat)
            m0_lats.append(float(r0.latency_ms))

            if base is None:
                base = {
                    "log_focus": cues["log_focus"],
                    "contrast": cues["contrast_score"],
                    "haze": cues["haze_score"],
                    "sat": cues["saturation_score"],
                    "tile_haze_p75": cues["tile_haze_p75"],
                    "tile_sat_p25": cues["tile_sat_p25"],
                }

            cues["d_log_focus"] = base["log_focus"] - cues["log_focus"]
            cues["d_haze"] = cues["haze_score"] - base["haze"]
            cues["r_haze"] = cues["haze_score"] / max(base["haze"], 0.01)
            cues["r_sat"] = cues["saturation_score"] / max(base["sat"], 0.01)
            cues["d_contrast"] = base["contrast"] - cues["contrast_score"]
            cues["d_tile_haze_p75"] = cues["tile_haze_p75"] - base["tile_haze_p75"]

            # Option 1 local-plume rules (M1 OR local plume cues)
            local_plume_smoke = (
                (
                    cues["tile_haze_p75"] >= max(base["tile_haze_p75"] + 0.07, base["tile_haze_p75"] * 1.55)
                    and cues["tile_sat_p25"] <= base["tile_sat_p25"] * 0.82
                )
                or (cues["d_contrast"] >= 0.12 and cues["d_tile_haze_p75"] >= 0.04)
                or (cues["tile_haze_p75"] >= 0.28 and cues["contrast_score"] < 0.78)
            )
            opt1_not_clear = (not r1.is_clear) or local_plume_smoke

            # Update online baseline ONLY when predicted clear (no label leakage)
            if not opt1_not_clear:
                base["log_focus"] = (1 - alpha) * base["log_focus"] + alpha * cues["log_focus"]
                base["contrast"] = (1 - alpha) * base["contrast"] + alpha * cues["contrast_score"]
                base["haze"] = (1 - alpha) * base["haze"] + alpha * cues["haze_score"]
                base["sat"] = (1 - alpha) * base["sat"] + alpha * cues["saturation_score"]
                base["tile_haze_p75"] = (1 - alpha) * base["tile_haze_p75"] + alpha * cues["tile_haze_p75"]
                base["tile_sat_p25"] = (1 - alpha) * base["tile_sat_p25"] + alpha * cues["tile_sat_p25"]

            cues["vname"] = vname
            cues["gt_cls"] = gt_cls
            cues["m0_not_clear"] = not r0.is_clear
            cues["m1_not_clear"] = not r1.is_clear
            cues["opt1_not_clear"] = bool(opt1_not_clear)
            records.append(cues)
        if cap is not None:
            cap.release()

    return records, cue_lats, m0_lats


def _fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 800, lr: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mu) / sd
    w = np.zeros(Xs.shape[1], dtype=np.float64)
    b = 0.0
    n = float(len(y))
    for _ in range(steps):
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        gw = (Xs.T @ err) / n + (l2 / n) * w
        gb = float(err.mean())
        w -= lr * gw
        b -= lr * gb
    return mu, sd, w, b


def _predict_proba(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    Xs = (X - mu) / sd
    z = np.clip(Xs @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _pick_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> Tuple[float, float]:
    # 1. High-Spec: smallest prob threshold achieving CLEAR recall >= 85% (or max recall if unattainable)
    # 2. Balanced-F1: prob threshold maximizing F1 on Validation
    ths = np.linspace(0.20, 0.85, 131)
    best_f1, th_f1 = -1.0, 0.5
    best_spec_rec, th_spec = -1.0, 0.5
    clear_m = y_val == 0
    smoke_m = y_val == 1
    for th in ths:
        pred = p_val >= th
        crec = float(np.mean(~pred[clear_m]))
        srec = float(np.mean(pred[smoke_m]))
        tp = int(np.sum((y_val == 1) & pred))
        fp = int(np.sum((y_val == 0) & pred))
        fn = int(np.sum((y_val == 1) & (~pred)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        if f1 > best_f1:
            best_f1, th_f1 = f1, float(th)
        if crec >= 0.85 and srec > best_spec_rec:
            best_spec_rec, th_spec = srec, float(th)
    if best_spec_rec < 0:
        th_spec = 0.65
    return th_spec, th_f1


def _auroc(y_pos: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_pos == 1]
    neg = scores[y_pos == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def _eval_preds(gt_labels: np.ndarray, pred_not_clear: np.ndarray) -> dict:
    cm = gt_labels == 0
    sm = gt_labels == 1
    stm = gt_labels == 2

    def _m(mask: np.ndarray) -> dict:
        y = gt_labels[mask] > 0
        p = pred_not_clear[mask]
        tp = int(np.sum(y & p))
        fp = int(np.sum((~y) & p))
        tn = int(np.sum((~y) & (~p)))
        fn = int(np.sum(y & (~p)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        return {
            "acc_pct": round(100.0 * (tp + tn) / max(len(y), 1), 2),
            "precision_pct": round(100.0 * prec, 2),
            "recall_pct": round(100.0 * rec, 2),
            "f1": round(f1, 4),
        }

    return {
        "clear_recall_pct": round(float(np.mean(~pred_not_clear[cm])) * 100.0, 2),
        "smoke_recall_pct": round(float(np.mean(pred_not_clear[sm])) * 100.0, 2),
        "stainedlens_recall_pct": round(float(np.mean(pred_not_clear[stm])) * 100.0, 2),
        "task_a_clear_vs_smoke": _m(cm | sm),
        "task_b_clear_vs_all": _m(np.ones_like(gt_labels, dtype=bool)),
    }


def _plot_ablation(methods: Dict[str, dict], out_png: str) -> None:
    names = list(methods.keys())
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    plt.rcParams.update({"font.size": 9})

    ax = axes[0]
    w = 0.26
    ax.bar(x - w, [methods[k]["clear_recall_pct"] for k in names], w, label="CLEAR Recall", color="#27ae60")
    ax.bar(x, [methods[k]["smoke_recall_pct"] for k in names], w, label="SMOKE Recall", color="#e67e22")
    ax.bar(x + w, [methods[k]["stainedlens_recall_pct"] for k in names], w, label="STAINEDLENS Recall", color="#c0392b")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Recall (%)")
    ax.set_title("CholecTrack20/Testing: Option 1, Option 2 & Combined")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    w2 = 0.34
    ax.bar(x - w2 / 2, [methods[k]["task_a_clear_vs_smoke"]["f1"] * 100.0 for k in names], w2, label="CLEAR vs SMOKE F1 (%)", color="#2980b9")
    ax.bar(x + w2 / 2, [methods[k]["task_b_clear_vs_all"]["f1"] * 100.0 for k in names], w2, label="CLEAR vs All NOT_CLEAR F1 (%)", color="#8e44ad")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Binary F1 (%)")
    ax.set_title("Binary F1 Comparison (Leak-Free Held-Out Testing)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    print("[1/3] Collecting Training split...")
    tr_rec, _, _ = _collect_split("Training", max_per_class=600, include_stain=False)
    print(f"      Training samples: {len(tr_rec)}")

    print("[2/3] Collecting Validation split...")
    va_rec, _, _ = _collect_split("Validation", max_per_class=200, include_stain=False)
    print(f"      Validation samples: {len(va_rec)}")

    print("[3/3] Collecting Testing split...")
    te_rec, cue_lats, m0_lats = _collect_split("Testing", max_per_class=300, include_stain=True)
    print(f"      Testing samples: {len(te_rec)}")

    def _mat(recs: List[dict], cols: List[str]) -> np.ndarray:
        return np.array([[r[c] for c in cols] for r in recs], dtype=np.float64)

    y_tr = np.array([r["gt_cls"] for r in tr_rec], dtype=np.float64)
    y_va = np.array([r["gt_cls"] for r in va_rec], dtype=int)
    y_te = np.array([r["gt_cls"] for r in te_rec], dtype=int)

    # Option 2: Global+EMA LogReg
    X_tr_g, X_va_g, X_te_g = _mat(tr_rec, GLOBAL_FEAT_NAMES), _mat(va_rec, GLOBAL_FEAT_NAMES), _mat(te_rec, GLOBAL_FEAT_NAMES)
    mu_g, sd_g, w_g, b_g = _fit_logreg(X_tr_g, y_tr)
    p_va_g = _predict_proba(X_va_g, mu_g, sd_g, w_g, b_g)
    p_te_g = _predict_proba(X_te_g, mu_g, sd_g, w_g, b_g)
    th_g_spec, th_g_f1 = _pick_thresholds(y_va, p_va_g)

    # Option 1 + Option 2: Full (Global+EMA + Local-Plume) LogReg
    X_tr_f, X_va_f, X_te_f = _mat(tr_rec, ALL_FEAT_NAMES), _mat(va_rec, ALL_FEAT_NAMES), _mat(te_rec, ALL_FEAT_NAMES)
    mu_f, sd_f, w_f, b_f = _fit_logreg(X_tr_f, y_tr)
    p_va_f = _predict_proba(X_va_f, mu_f, sd_f, w_f, b_f)
    p_te_f = _predict_proba(X_te_f, mu_f, sd_f, w_f, b_f)
    th_f_spec, th_f_f1 = _pick_thresholds(y_va, p_va_f)

    # AUROCs on Testing
    m_cs = (y_te == 0) | (y_te == 1)
    auroc_g_smoke = _auroc((y_te[m_cs] == 1).astype(int), p_te_g[m_cs])
    auroc_g_all = _auroc((y_te > 0).astype(int), p_te_g)
    auroc_f_smoke = _auroc((y_te[m_cs] == 1).astype(int), p_te_f[m_cs])
    auroc_f_all = _auroc((y_te > 0).astype(int), p_te_f)

    methods = {
        "M0_Static_Current": _eval_preds(y_te, np.array([r["m0_not_clear"] for r in te_rec], dtype=bool)),
        "M1_Existing_Adaptive": _eval_preds(y_te, np.array([r["m1_not_clear"] for r in te_rec], dtype=bool)),
        "Opt1_LocalPlume_Rules": _eval_preds(y_te, np.array([r["opt1_not_clear"] for r in te_rec], dtype=bool)),
        "Opt2_LogReg_Spec": _eval_preds(y_te, p_te_g >= th_g_spec),
        "Opt2_LogReg_BalF1": _eval_preds(y_te, p_te_g >= th_g_f1),
        "Opt1+2_Full_Spec": _eval_preds(y_te, p_te_f >= th_f_spec),
        "Opt1+2_Full_BalF1": _eval_preds(y_te, p_te_f >= th_f_f1),
    }

    top_weights = sorted(
        [(fn, round(float(wt), 4)) for fn, wt in zip(ALL_FEAT_NAMES, w_f)],
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_json = os.path.join(OUT_DIR, "vq_smoke_ablation_report.json")
    out_md = os.path.join(OUT_DIR, "vq_smoke_ablation_report.md")
    out_png = os.path.join(OUT_DIR, "vq_smoke_ablation_comparison.png")

    _plot_ablation(methods, out_png)

    lines = [
        "# ViewQuality Smoke Detection Ablation (`Option 1`, `Option 2`, `Option 1 + Option 2`)",
        "",
        f"- **Leak-Free Split:** `Training` ({len(tr_rec)} frames) → `Validation` ({len(va_rec)} frames) → `Testing` ({len(te_rec)} frames: 300 CLEAR / 300 SMOKE / 300 STAINEDLENS)",
        f"- **CPU Latency:** Static VQ `p50 = {np.percentile(m0_lats, 50):.3f} ms`, Full+Plume extractor `p50 = {np.percentile(cue_lats, 50):.3f} ms` (`p95 = {np.percentile(cue_lats, 95):.3f} ms`)",
        f"- **Testing AUROC:** `Opt2 (Global+EMA)` Smoke=`{auroc_g_smoke:.4f}` / All=`{auroc_g_all:.4f}` · **`Opt1+Opt2 (Full)` Smoke=`{auroc_f_smoke:.4f}` / All=`{auroc_f_all:.4f}`**",
        f"- **Validation Thresholds:** `Opt2` Spec=`{th_g_spec:.3f}` / BalF1=`{th_g_f1:.3f}` · `Opt1+2` Spec=`{th_f_spec:.3f}` / BalF1=`{th_f_f1:.3f}`",
        f"- **Plot:** `{out_png}`",
        "",
        "| Method | CLEAR Recall (%) | SMOKE Recall (%) | STAINEDLENS Recall (%) | `CLR vs SMK` Acc (%) | `CLR vs SMK` F1 | `CLR vs ALL` Acc (%) | `CLR vs ALL` F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, res in methods.items():
        ta = res["task_a_clear_vs_smoke"]
        tb = res["task_b_clear_vs_all"]
        lines.append(
            f"| {mname} | {res['clear_recall_pct']:.2f} | {res['smoke_recall_pct']:.2f} | "
            f"{res['stainedlens_recall_pct']:.2f} | {ta['acc_pct']:.2f} | {ta['f1']:.4f} | "
            f"{tb['acc_pct']:.2f} | {tb['f1']:.4f} |"
        )
    lines += [
        "",
        "## Top Standardized Feature Weights (`Opt1+Opt2_LogReg_Full`)",
        "| Feature | Weight |",
        "|---|---:|",
    ] + [f"| `{k}` | {v:+.4f} |" for k, v in top_weights[:10]]

    md_text = "\n".join(lines) + "\n"
    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "splits": {"training": len(tr_rec), "validation": len(va_rec), "testing": len(te_rec)},
        "latency_ms": {
            "m0_p50": round(float(np.percentile(m0_lats, 50)), 4),
            "full_plume_p50": round(float(np.percentile(cue_lats, 50)), 4),
            "full_plume_p95": round(float(np.percentile(cue_lats, 95)), 4),
        },
        "auroc": {
            "opt2_clear_vs_smoke": round(auroc_g_smoke, 4),
            "opt2_clear_vs_all": round(auroc_g_all, 4),
            "opt1_2_clear_vs_smoke": round(auroc_f_smoke, 4),
            "opt1_2_clear_vs_all": round(auroc_f_all, 4),
        },
        "thresholds": {
            "opt2_spec": round(th_g_spec, 4),
            "opt2_f1": round(th_g_f1, 4),
            "opt1_2_spec": round(th_f_spec, 4),
            "opt1_2_f1": round(th_f_f1, 4),
        },
        "top_weights_full": top_weights,
        "methods": methods,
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
