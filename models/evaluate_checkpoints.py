#!/usr/bin/env python3
"""Compare Mask2Former checkpoints across accuracy, OOD robustness, and calibration (ECE / NLL / T*).

Evaluates Baseline + fine-tuning branches on:
  1. Strictly held-out `m2caiSeg/test` (62 frames, 8 overlapping classes)
  2. Held-out `CholecSeg8k/val` (3 unseen videos: video24, video43, video55; 12 classes)
  3. OOD Glare+Smoke stress set (deterministic glare+smoke on m2caiSeg/test, seed=123)
  4. Query-level ECE (10-bin) & NLL before and after post-hoc Temperature Scaling (T* fit on internal m2caiSeg/val)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.eval_cholecseg8k_accuracy import (
    CLASS_ID_TO_BGR,
    colorize_class_map,
)
from framework.components.anatomy_segmentation.segmentation import CHOLECSEG8K_CLASSES
from models.datasets import (
    OVERLAP_CIDS,
    build_ood_degraded_rgb,
    discover_cholecseg8k_splits,
    discover_m2caiseg_splits,
    load_pair,
)
from models.finetune_mask2former import build_model


def compute_ece_nll(confs: np.ndarray, corrects: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    if confs.size == 0:
        return 0.0, 0.0
    eps = 1e-6
    c = np.clip(confs, eps, 1.0 - eps)
    y = corrects.astype(np.float64)
    nll = float(-np.mean(y * np.log(c) + (1.0 - y) * np.log(1.0 - c)))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (confs >= lo) & (confs < hi if i < n_bins - 1 else confs <= hi)
        if not np.any(m):
            continue
        ece += (float(np.sum(m)) / float(confs.size)) * abs(float(np.mean(y[m])) - float(np.mean(c[m])))
    return float(ece), nll


@torch.inference_mode()
def evaluate_split(
    model,
    items: Sequence[Tuple[str, str, str]],
    eval_cids: Sequence[int],
    input_size: int = 299,
    conf_threshold: float = 0.35,
    ood_degrade: bool = False,
    device: str = "cuda",
    return_logits_stats: bool = False,
    store_pred_maps_for: Optional[set] = None,
) -> dict:
    model.eval()
    valid_classes = torch.tensor(list(range(1, 13)), device=device)
    tp = {c: 0 for c in eval_cids}
    fp = {c: 0 for c in eval_cids}
    fn = {c: 0 for c in eval_cids}
    present = {c: False for c in eval_cids}
    lat_ms: List[float] = []
    q_logits_list: List[np.ndarray] = []
    q_correct_list: List[int] = []
    pred_maps: Dict[int, np.ndarray] = {}

    for idx, item in enumerate(items):
        rgb, gt = load_pair(item)
        if ood_degrade:
            rgb = build_ood_degraded_rgb(rgb, seed=123 + idx)
        h_orig, w_orig = gt.shape[:2]
        resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        img_t = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).to(device)

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(pixel_values=img_t)
        if device == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        logits = out.class_queries_logits[0]  # (Q, 14)
        probs = torch.softmax(logits, dim=-1)
        scores, labels = probs.max(dim=-1)
        keep = (labels != 13) & (scores > conf_threshold)

        pred_by_id: Dict[int, np.ndarray] = {}
        pmap = np.zeros((h_orig, w_orig), dtype=np.uint8)
        if keep.any():
            km = out.masks_queries_logits[0][keep]
            ks = scores[keep]
            kl = labels[keep] - 1
            klog = logits[keep]
            vm = (kl >= 0) & (kl < len(valid_classes))
            if vm.any():
                km, ks, rem, klog = km[vm], ks[vm], valid_classes[kl[vm]], klog[vm]
                up = F.interpolate(km.unsqueeze(1).float(), size=(h_orig, w_orig), mode="bilinear", align_corners=False).squeeze(1)
                bm = (up > 0.5).cpu().numpy().astype(bool)
                # Calibration stats: query correctness = predicted class present with >= 0.25 IoU
                if return_logits_stats:
                    klog_np = klog.cpu().numpy()
                    for m, cid_t, lg in zip(bm, rem, klog_np):
                        cid = int(cid_t.item())
                        if cid not in tp or int(m.sum()) < 50:
                            continue
                        gm = gt == cid
                        inter = int(np.count_nonzero(gm & m))
                        union = int(np.count_nonzero(gm | m))
                        is_ok = 1 if (union > 0 and (inter / union) >= 0.25) else 0
                        q_logits_list.append(lg)
                        q_correct_list.append(is_ok)

                # Highest confidence wins overlapping pixels
                order = torch.argsort(ks).tolist()
                best_sc: Dict[int, float] = {}
                for qi in order:
                    cid = int(rem[qi].item())
                    sc = float(ks[qi].item())
                    m = bm[qi]
                    if cid not in tp or int(m.sum()) < 50:
                        continue
                    pmap[m] = cid
                    if cid not in best_sc or sc > best_sc[cid]:
                        best_sc[cid] = sc
                        pred_by_id[cid] = m

        if store_pred_maps_for is not None and idx in store_pred_maps_for:
            pred_maps[idx] = pmap

        for c in eval_cids:
            gm = gt == c
            gs = int(gm.sum())
            pm = pred_by_id.get(c)
            ps = int(pm.sum()) if pm is not None else 0
            if gs >= 50:
                present[c] = True
            if gs == 0 and ps == 0:
                continue
            if pm is not None:
                t = int(np.count_nonzero(gm & pm))
                tp[c] += t
                fp[c] += ps - t
                fn[c] += gs - t
            else:
                fn[c] += gs

    per_class = {}
    dices, ious = [], []
    for c in eval_cids:
        if not present[c]:
            continue
        dd = 2 * tp[c] + fp[c] + fn[c]
        di = tp[c] + fp[c] + fn[c]
        d = (2.0 * tp[c] / dd) if dd > 0 else 0.0
        io = (tp[c] / di) if di > 0 else 0.0
        dices.append(d)
        ious.append(io)
        per_class[CHOLECSEG8K_CLASSES[c]] = {"dice": round(d, 4), "iou": round(io, 4)}

    res = {
        "n_frames": len(items),
        "macro_dice": round(float(np.mean(dices)) if dices else 0.0, 4),
        "macro_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "p50_ms": round(float(np.percentile(lat_ms, 50)) if lat_ms else 0.0, 2),
        "fps": round(1000.0 / max(float(np.mean(lat_ms)), 1e-6), 2) if lat_ms else 0.0,
        "per_class": per_class,
        "_pred_maps": pred_maps,
    }
    if return_logits_stats and q_logits_list:
        res["_q_logits"] = np.stack(q_logits_list, axis=0)
        res["_q_correct"] = np.asarray(q_correct_list, dtype=np.int32)
    return res


def fit_temperature(q_logits: np.ndarray, q_correct: np.ndarray) -> float:
    """Fit scalar temperature T* > 0 minimizing binary NLL of max-softmax confidence on val split."""
    if q_logits.size == 0:
        return 1.0

    def obj(temp: float) -> float:
        scaled = q_logits / max(temp, 0.1)
        scaled -= scaled.max(axis=1, keepdims=True)
        e = np.exp(scaled)
        confs = (e / e.sum(axis=1, keepdims=True)).max(axis=1)
        _, nll = compute_ece_nll(confs, q_correct)
        return nll

    opt = minimize_scalar(obj, bounds=(0.3, 6.0), method="bounded")
    return float(opt.x)


def apply_temperature_metrics(q_logits: np.ndarray, q_correct: np.ndarray, temp: float) -> Tuple[float, float]:
    scaled = q_logits / max(temp, 0.1)
    scaled -= scaled.max(axis=1, keepdims=True)
    e = np.exp(scaled)
    confs = (e / e.sum(axis=1, keepdims=True)).max(axis=1)
    return compute_ece_nll(confs, q_correct)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-ckpt", default="/home/gaurav/automatic_detection_module/mask2former_cholec_dice.pth")
    parser.add_argument("--b1-ckpt", default="/home/gaurav/surgical_navigation_antigravity/models/checkpoints/m2f_b1_partial_std.pth")
    parser.add_argument("--b2-ckpt", default="/home/gaurav/surgical_navigation_antigravity/models/checkpoints/m2f_b2_partial_unc.pth")
    parser.add_argument("--b3-ckpt", default="/home/gaurav/surgical_navigation_antigravity/models/checkpoints/m2f_b3_full_unc.pth")
    parser.add_argument("--best-out", default="/home/gaurav/surgical_navigation_antigravity/models/checkpoints/mask2former_generalized_best.pth")
    parser.add_argument("--out-json", default=os.path.join(RESULTS_ROOT, "tables", "t04_mask2former_finetune_comparison.json"))
    parser.add_argument("--plot-dir", default=os.path.join(RESULTS_ROOT, "plots"))
    parser.add_argument("--overlay-dir", default=os.path.join(RESULTS_ROOT, "qualitative", "mask2former_finetune_comparison"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, ch_val = discover_cholecseg8k_splits(train_stride=5, val_stride=10)
    _, m2_val, m2_test = discover_m2caiseg_splits(val_count=30, seed=42)
    ch_val_sub = ch_val[:: max(1, len(ch_val) // 90)][:90]
    ov_indices = set(np.linspace(0, len(m2_test) - 1, num=6, dtype=int).tolist())

    candidates = [
        ("Baseline (Pretrained)", args.baseline_ckpt),
        ("B1 (Partial+StdAug)", args.b1_ckpt),
        ("B2 (Partial+UncAug)", args.b2_ckpt),
        ("B3 (FullDiffLR+UncAug)", args.b3_ckpt),
    ]

    summary = {}
    pred_maps_all: Dict[str, Dict[int, np.ndarray]] = {}
    for name, ckpt in candidates:
        if not os.path.isfile(ckpt):
            print(f"[WARN] Skipping missing checkpoint: {name} ({ckpt})")
            continue
        print(f"\n[EVAL] {name} <- {ckpt}", flush=True)
        model = build_model(ckpt, device=device)

        r_m2_test = evaluate_split(model, m2_test, OVERLAP_CIDS, device=device, return_logits_stats=True, store_pred_maps_for=ov_indices)
        r_m2_val = evaluate_split(model, m2_val, OVERLAP_CIDS, device=device, return_logits_stats=True)
        r_ch_val = evaluate_split(model, ch_val_sub, list(range(1, 13)), device=device)
        r_ood = evaluate_split(model, m2_test, OVERLAP_CIDS, ood_degrade=True, device=device)

        pred_maps_all[name] = r_m2_test.pop("_pred_maps")
        r_m2_val.pop("_pred_maps", None)
        r_ch_val.pop("_pred_maps", None)
        r_ood.pop("_pred_maps", None)

        # Calibration (ECE / NLL) + post-hoc Temperature Scaling (T* fit on m2_val, tested on m2_test!)
        t_logits = r_m2_test.pop("_q_logits", np.zeros((0, 14)))
        t_corr = r_m2_test.pop("_q_correct", np.zeros((0,), dtype=np.int32))
        v_logits = r_m2_val.pop("_q_logits", np.zeros((0, 14)))
        v_corr = r_m2_val.pop("_q_correct", np.zeros((0,), dtype=np.int32))

        raw_ece, raw_nll = apply_temperature_metrics(t_logits, t_corr, 1.0) if t_logits.size else (0.0, 0.0)
        t_star = fit_temperature(v_logits, v_corr)
        cal_ece, cal_nll = apply_temperature_metrics(t_logits, t_corr, t_star) if t_logits.size else (0.0, 0.0)

        # Combined generalization score: held-out m2caiSeg + OOD Glare/Smoke + CholecSeg8k retention
        gen_score = 0.45 * r_m2_test["macro_dice"] + 0.30 * r_ood["macro_dice"] + 0.25 * r_ch_val["macro_dice"]

        summary[name] = {
            "ckpt_path": ckpt,
            "m2caiseg_test": r_m2_test,
            "cholecseg8k_val": r_ch_val,
            "ood_glare_smoke_test": r_ood,
            "calibration": {
                "raw_ece": round(raw_ece, 4),
                "raw_nll": round(raw_nll, 4),
                "temp_star_from_val": round(t_star, 3),
                "calibrated_ece": round(cal_ece, 4),
                "calibrated_nll": round(cal_nll, 4),
            },
            "generalization_score": round(gen_score, 4),
        }
        print(
            f"  m2caiSeg/test Dice={r_m2_test['macro_dice']:.4f} | CholecVal Dice={r_ch_val['macro_dice']:.4f} | "
            f"OOD Glare+Smoke={r_ood['macro_dice']:.4f} | ECE={raw_ece:.3f}->{cal_ece:.3f} (T*={t_star:.2f}) | "
            f"GenScore={gen_score:.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Select winning fine-tuned model
    ft_names = [k for k in summary if k != "Baseline (Pretrained)"]
    winner_name = max(ft_names, key=lambda k: summary[k]["generalization_score"]) if ft_names else "Baseline (Pretrained)"
    winner_ckpt = summary[winner_name]["ckpt_path"]
    os.makedirs(os.path.dirname(os.path.abspath(args.best_out)), exist_ok=True)
    shutil.copy2(winner_ckpt, args.best_out)
    print(f"\n[WINNER] {winner_name} -> copied to {args.best_out}")

    # Plot 1: Branch comparison grouped bars
    os.makedirs(args.plot_dir, exist_ok=True)
    labels = list(summary.keys())
    m2_vals = [summary[k]["m2caiseg_test"]["macro_dice"] for k in labels]
    ch_vals = [summary[k]["cholecseg8k_val"]["macro_dice"] for k in labels]
    ood_vals = [summary[k]["ood_glare_smoke_test"]["macro_dice"] for k in labels]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar(x - w, m2_vals, w, label="m2caiSeg/test (Held-Out)", color="#1f77b4")
    b2 = ax.bar(x, ood_vals, w, label="OOD Glare+Smoke", color="#ff7f0e")
    b3 = ax.bar(x + w, ch_vals, w, label="CholecSeg8k/val (3 Unseen Videos)", color="#2ca02c")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro Dice", fontsize=11, fontweight="bold")
    ax.set_title("Mask2Former Fine-Tuning Experiment Tree Comparison", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p1 = os.path.join(args.plot_dir, "t04_finetune_branch_comparison.png")
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # Plot 2: Per-class Dice (Baseline vs Winner on m2caiSeg/test)
    base_pc = summary["Baseline (Pretrained)"]["m2caiseg_test"]["per_class"]
    win_pc = summary[winner_name]["m2caiseg_test"]["per_class"]
    c_names = list(base_pc.keys())
    bv = [base_pc[c]["dice"] for c in c_names]
    wv = [win_pc.get(c, {"dice": 0.0})["dice"] for c in c_names]
    xc = np.arange(len(c_names))
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    ax.bar(xc - 0.18, bv, 0.36, label="Baseline (Pretrained)", color="#8c8c8c")
    ax.bar(xc + 0.18, wv, 0.36, label=f"Winner: {winner_name}", color="#2ca02c")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_names, rotation=22, ha="right", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Dice on m2caiSeg/test", fontsize=11, fontweight="bold")
    ax.set_title("Per-Class Dice on Held-Out m2caiSeg/test: Baseline vs. Winner", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p2 = os.path.join(args.plot_dir, "t04_finetune_per_class_dice.png")
    fig.savefig(p2, dpi=180)
    plt.close(fig)

    # Save 6 side-by-side 4-panel overlays (Raw | GT | Baseline | Winner)
    os.makedirs(args.overlay_dir, exist_ok=True)
    saved_ov = []
    for k, idx in enumerate(sorted(ov_indices)):
        rgb, gt = load_pair(m2_test[idx])
        raw_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, ww = raw_bgr.shape[:2]
        gt_vis = colorize_class_map(gt)
        b_vis = colorize_class_map(pred_maps_all["Baseline (Pretrained)"][idx])
        w_vis = colorize_class_map(pred_maps_all[winner_name][idx])
        canvas = np.full((h + 34, ww * 4, 3), 24, dtype=np.uint8)
        canvas[34:, 0:ww] = raw_bgr
        canvas[34:, ww : 2 * ww] = gt_vis
        canvas[34:, 2 * ww : 3 * ww] = b_vis
        canvas[34:, 3 * ww : 4 * ww] = w_vis
        stem = os.path.splitext(os.path.basename(m2_test[idx][0]))[0]
        cv2.putText(canvas, f"Raw: m2caiSeg/{stem}", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)
        cv2.putText(canvas, "Ground Truth", (ww + 8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)
        cv2.putText(canvas, "Baseline", (2 * ww + 8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)
        cv2.putText(canvas, f"Winner ({winner_name.split()[0]})", (3 * ww + 8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 1)
        op = os.path.join(args.overlay_dir, f"{k+1:02d}_m2caiseg_test_{stem}.png")
        cv2.imwrite(op, canvas)
        saved_ov.append(op)

    out_payload = {
        "winner": winner_name,
        "winner_best_ckpt": args.best_out,
        "branches": summary,
        "plots": [p1, p2],
        "overlays": saved_ov,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"[DONE] Saved comparison JSON -> {args.out_json}")
    print(f"[DONE] Saved plots -> {p1}, {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
