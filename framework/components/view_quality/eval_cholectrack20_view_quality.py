#!/usr/bin/env python3
"""Benchmark ViewQualityGate on balanced CLEAR / SMOKE / STAINEDLENS frames from CholecTrack20/Testing.

Mapping:
  - GT `CLEAR`       (smoke=0, stainedlens=0, blurred=0) -> expected Pred `CLEAR`
  - GT `SMOKE`       (smoke=1, stainedlens=0)            -> expected Pred `SMOKE`
  - GT `STAINEDLENS` (stainedlens=1, smoke=0)            -> expected Pred `CONTAMINATED`

Saves:
  - JSON report           -> /additional_storage/storage2/gaurav/ijcai2027_results/tables/t08_view_quality_cholectrack20_eval.json
  - Markdown report       -> /additional_storage/storage2/gaurav/ijcai2027_results/tables/t08_view_quality_cholectrack20_report.md
  - Confusion Matrix PNG  -> /additional_storage/storage2/gaurav/ijcai2027_results/plots/t08_view_quality_cholectrack20_cm.png
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.view_quality.view_quality import ViewQualityGate

CLASSES = ["CLEAR", "SMOKE", "CONTAMINATED"]
GT_LABEL_NAMES = ["CLEAR", "SMOKE", "STAINEDLENS"]


def plot_confusion_matrix(cm: np.ndarray, out_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Rate", fontsize=10)

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(GT_LABEL_NAMES)))
    ax.set_xticklabels(CLASSES, fontsize=10, fontweight="bold")
    ax.set_yticklabels(GT_LABEL_NAMES, fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted State (ViewQualityGate)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Ground Truth Tag (CholecTrack20)", fontsize=11, fontweight="bold")
    ax.set_title("ViewQualityGate 3x3 Confusion Matrix\nCholecTrack20 Testing (Balanced)", fontsize=12, fontweight="bold", pad=12)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cnt = int(cm[i, j])
            pct = 100.0 * cm_norm[i, j]
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark ViewQualityGate on CholecTrack20 Testing.")
    parser.add_argument("--dataset-dir", default="/additional_storage/storage2/gaurav/datasets/CholecTrack20/Testing")
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument(
        "--out-json",
        default=os.path.join(RESULTS_ROOT, "tables", "t08_view_quality_cholectrack20_eval.json"),
    )
    parser.add_argument(
        "--out-md",
        default=os.path.join(RESULTS_ROOT, "tables", "t08_view_quality_cholectrack20_report.md"),
    )
    parser.add_argument(
        "--out-cm-png",
        default=os.path.join(RESULTS_ROOT, "plots", "t08_view_quality_cholectrack20_cm.png"),
    )
    args = parser.parse_args()

    # 1. Partition frames into mutually exclusive pools
    pools: Dict[int, List[Tuple[str, str, int]]] = {0: [], 1: [], 2: []}
    for jp in sorted(glob.glob(os.path.join(args.dataset_dir, "VID*", "VID*.json"))):
        vd = os.path.dirname(jp)
        vname = os.path.basename(vd)
        mp = os.path.join(vd, f"{vname}.mp4")
        if not os.path.isfile(mp):
            continue
        data = json.load(open(jp, "r", encoding="utf-8"))
        for fk in sorted(data["annotations"].keys(), key=lambda x: int(x)):
            objs = data["annotations"][fk]
            if not objs:
                continue
            sm = any(int(o.get("smoke", 0)) == 1 for o in objs)
            st = any(int(o.get("stainedlens", 0)) == 1 for o in objs)
            bl = any(int(o.get("blurred", 0)) == 1 for o in objs)
            if sm and st:
                continue
            elif sm:
                pools[1].append((vname, mp, int(fk)))
            elif st:
                pools[2].append((vname, mp, int(fk)))
            elif not bl:
                pools[0].append((vname, mp, int(fk)))

    print(f"[INFO] Available pools: CLEAR={len(pools[0])}, SMOKE={len(pools[1])}, STAINEDLENS={len(pools[2])}")

    # 2. Sample evenly per class
    selected_by_video: Dict[str, List[Tuple[str, int, int]]] = defaultdict(list)
    for cls_idx in (0, 1, 2):
        pool = pools[cls_idx]
        if len(pool) < args.per_class:
            raise RuntimeError(f"Class {GT_LABEL_NAMES[cls_idx]} only has {len(pool)} frames (< {args.per_class})")
        idxs = np.linspace(0, len(pool) - 1, num=args.per_class, dtype=int)
        for i in idxs:
            vname, mp, f_idx = pool[int(i)]
            selected_by_video[mp].append((vname, f_idx, cls_idx))

    # 3. Evaluate video by video (single open per MP4)
    vq = ViewQualityGate(contam_persist_frames=1, enable_adaptive_baseline=False)
    cm = np.zeros((3, 3), dtype=int)
    latencies_ms: List[float] = []
    feat_names = ["focus_score", "contrast_score", "dark_channel", "saturation_score", "haze_score", "contamination_score", "blurred_tile_frac"]
    feats_by_gt: Dict[int, Dict[str, List[float]]] = {c: {fn: [] for fn in feat_names} for c in (0, 1, 2)}
    vid_counts: Dict[int, Dict[str, int]] = {c: defaultdict(int) for c in (0, 1, 2)}
    decoded_per_cls = {0: 0, 1: 0, 2: 0}

    for mp in sorted(selected_by_video.keys()):
        items = sorted(selected_by_video[mp], key=lambda x: x[1])
        cap = cv2.VideoCapture(mp)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {mp}")
        for vname, f_idx, gt_idx in items:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue
            r = vq.evaluate(frame_bgr)
            pred_idx = CLASSES.index(r.state)
            cm[gt_idx, pred_idx] += 1
            decoded_per_cls[gt_idx] += 1
            vid_counts[gt_idx][vname] += 1
            latencies_ms.append(r.latency_ms)
            for fn in feat_names:
                feats_by_gt[gt_idx][fn].append(float(getattr(r, fn)))
        cap.release()

    for c in (0, 1, 2):
        if decoded_per_cls[c] < args.per_class:
            print(f"[WARN] Decoded {decoded_per_cls[c]}/{args.per_class} for {GT_LABEL_NAMES[c]}")

    # 4. Metrics
    total = int(cm.sum())
    acc_3cls = float(np.trace(cm) / max(total, 1))
    per_class = {}
    f1s = []
    for i in range(3):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[GT_LABEL_NAMES[i]] = {
            "expected_pred": CLASSES[i],
            "support": int(cm[i, :].sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "videos": dict(sorted(vid_counts[i].items())),
        }
    macro_f1 = float(np.mean(f1s))

    # Binary Clear vs Degraded (SMOKE or STAINEDLENS)
    bin_tp = int(cm[1:, 1:].sum())  # GT degraded & Pred degraded
    bin_fn = int(cm[1:, 0].sum())   # GT degraded & Pred CLEAR
    bin_fp = int(cm[0, 1:].sum())   # GT CLEAR & Pred degraded
    bin_tn = int(cm[0, 0])          # GT CLEAR & Pred CLEAR
    bin_prec = bin_tp / max(bin_tp + bin_fp, 1)
    bin_rec = bin_tp / max(bin_tp + bin_fn, 1)
    bin_f1 = (2 * bin_prec * bin_rec / max(bin_prec + bin_rec, 1e-9))
    bin_acc = (bin_tp + bin_tn) / max(total, 1)

    feat_summary = {}
    for c in (0, 1, 2):
        feat_summary[GT_LABEL_NAMES[c]] = {
            fn: {
                "mean": round(float(np.mean(feats_by_gt[c][fn])), 4),
                "median": round(float(np.median(feats_by_gt[c][fn])), 4),
            }
            for fn in feat_names
        }

    p50_ms = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    # Save CM PNG
    plot_confusion_matrix(cm, args.out_cm_png)

    payload = {
        "dataset": "CholecTrack20 (Testing split, balanced 3-class)",
        "dataset_dir": args.dataset_dir,
        "per_class_requested": args.per_class,
        "total_frames_evaluated": total,
        "latency_ms": {"p50": round(p50_ms, 4), "p95": round(p95_ms, 4)},
        "overall_3class_accuracy": round(acc_3cls, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix_rows_gt_cols_pred": {
            "gt_order": GT_LABEL_NAMES,
            "pred_order": CLASSES,
            "matrix": cm.tolist(),
        },
        "per_class_metrics": per_class,
        "binary_degraded_vs_clear": {
            "tp": bin_tp,
            "fp": bin_fp,
            "tn": bin_tn,
            "fn": bin_fn,
            "accuracy": round(bin_acc, 4),
            "precision": round(bin_prec, 4),
            "recall": round(bin_rec, 4),
            "f1": round(bin_f1, 4),
        },
        "feature_summary_by_gt_class": feat_summary,
        "confusion_matrix_png": args.out_cm_png,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# T08 `ViewQualityGate` Benchmark Report (`CholecTrack20` Testing, Balanced)",
        "",
        f"- **Dataset:** `CholecTrack20/Testing` (balanced: **`{decoded_per_cls[0]}` CLEAR / `{decoded_per_cls[1]}` SMOKE / `{decoded_per_cls[2]}` STAINEDLENS** = **`{total}` frames**)",
        f"- **Latency (CPU):** `p50 = {p50_ms:.4f} ms`, `p95 = {p95_ms:.4f} ms`",
        f"- **Overall 3-Class Accuracy:** **`{acc_3cls*100:.2f}%`** | **Macro F1:** **`{macro_f1:.4f}`**",
        f"- **Binary Degraded vs. Clear:** Accuracy **`{bin_acc*100:.2f}%`**, Precision `{bin_prec:.4f}`, Recall `{bin_rec:.4f}`, **F1 `{bin_f1:.4f}`**",
        f"- **Confusion Matrix Heatmap:** `{args.out_cm_png}`",
        "",
        "## 3×3 Confusion Matrix (Rows = GT, Columns = Predicted)",
        "",
        "| GT \\ Pred | `CLEAR` | `SMOKE` | `CONTAMINATED` | Total | Recall |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for i in range(3):
        rs = int(cm[i, :].sum())
        rec = cm[i, i] / max(rs, 1) * 100.0
        lines.append(f"| **`{GT_LABEL_NAMES[i]}`** | {cm[i,0]} | {cm[i,1]} | {cm[i,2]} | {rs} | `{rec:.1f}%` |")

    lines += [
        "",
        "## Per-Class Metrics",
        "",
        "| GT Class | Expected Pred | Support | TP | FP | FN | Precision | Recall | F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gn in GT_LABEL_NAMES:
        d = per_class[gn]
        lines.append(f"| `{gn}` | `{d['expected_pred']}` | {d['support']} | {d['tp']} | {d['fp']} | {d['fn']} | {d['precision']:.4f} | {d['recall']:.4f} | **{d['f1']:.4f}** |")

    lines += [
        "",
        "## Feature Averages by GT Class (Diagnostic)",
        "",
        "| GT Class | Focus (`med`) | Contrast (`med`) | DarkChannel (`med`) | Saturation (`med`) | Haze (`med`) | Contam (`med`) | BlurTiles (`mean`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gn in GT_LABEL_NAMES:
        fs = feat_summary[gn]
        lines.append(
            f"| `{gn}` | {fs['focus_score']['median']:.1f} | {fs['contrast_score']['median']:.3f} | "
            f"{fs['dark_channel']['median']:.3f} | {fs['saturation_score']['median']:.3f} | "
            f"{fs['haze_score']['median']:.3f} | {fs['contamination_score']['median']:.3f} | "
            f"{fs['blurred_tile_frac']['mean']:.3f} |"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\n[INFO] Saved JSON   -> {args.out_json}")
    print(f"[INFO] Saved MD     -> {args.out_md}")
    print(f"[INFO] Saved CM PNG -> {args.out_cm_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
