#!/usr/bin/env python3
"""Evaluate ViewQualityGate (Option 1) + CRCAbstentionGate against CholecTrack20/Testing GT.

Buckets (mutually exclusive):
  - CLEAR          : smoke=0, stainedlens=0, blurred=0
  - SMOKE          : smoke=1 only
  - STAINEDLENS    : stainedlens=1 only
  - BLURRED        : blurred=1 only
  - MULTI_DEGRADED : >= 2 degradation flags active

Uses real Mask2Former B3 predictions for `min_conf` and `temporal_iou`, and evaluates:
  1. Calibrated Production CRC Gate (`crc_lambda = 0.0` from calibration.json)
  2. Pipeline Default CRC Gate (`crc_lambda = 0.35`, tau_conf=0.35, tau_iou=0.175)

Saves under `/additional_storage/storage2/gaurav/ijcai2027_results/vq_crc_cholectrack20/`:
  - vq_crc_cholectrack20_report.json
  - vq_crc_cholectrack20_report.md
  - vq_crc_cholectrack20_plot.png
"""

from __future__ import annotations

import argparse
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
from framework.components.anatomy_segmentation.segmentation import AnatomySegmenter
from framework.components.crc_gate.crc_gate import CRCAbstentionGate
from framework.components.view_quality.view_quality import ViewQualityGate

DATASET_DIR = "/additional_storage/storage2/gaurav/datasets/CholecTrack20/Testing"
CAL_JSON = os.path.join(RESULTS_ROOT, "calibration", "calibration.json")
OUT_DIR = os.path.join(RESULTS_ROOT, "vq_crc_cholectrack20")
CATEGORIES = ("CLEAR", "SMOKE", "STAINEDLENS", "BLURRED", "MULTI_DEGRADED")


def _categorize_frame(objs: List[dict]) -> str:
    sm = any(int(o.get("smoke", 0)) == 1 for o in objs)
    st = any(int(o.get("stainedlens", 0)) == 1 for o in objs)
    bl = any(int(o.get("blurred", 0)) == 1 for o in objs)
    n_flags = int(sm) + int(st) + int(bl)
    if n_flags == 0:
        return "CLEAR"
    if n_flags >= 2:
        return "MULTI_DEGRADED"
    if sm:
        return "SMOKE"
    if st:
        return "STAINEDLENS"
    return "BLURRED"


def _compute_metrics(records: List[dict], key: str) -> dict:
    per_cat = {}
    for cat in CATEGORIES:
        sub = [r for r in records if r["gt_cat"] == cat]
        n = len(sub)
        if n == 0:
            continue
        abstained = sum(1 for r in sub if r[key]["abstain"])
        certified = n - abstained
        vq_bad = sum(1 for r in sub if not r["vq_is_clear"])
        crc_only = sum(1 for r in sub if r["vq_is_clear"] and r[key]["abstain"])
        per_cat[cat] = {
            "count": n,
            "certified": certified,
            "abstained": abstained,
            "certified_pct": round(100.0 * certified / n, 2),
            "abstained_pct": round(100.0 * abstained / n, 2),
            "vq_not_clear_pct": round(100.0 * vq_bad / n, 2),
            "crc_conf_iou_only_pct": round(100.0 * crc_only / n, 2),
        }

    def _bin_summary(neg_cats: Tuple[str, ...], pos_cats: Tuple[str, ...]) -> dict:
        sub = [r for r in records if r["gt_cat"] in neg_cats or r["gt_cat"] in pos_cats]
        tp = sum(1 for r in sub if r["gt_cat"] in pos_cats and r[key]["abstain"])
        fn = sum(1 for r in sub if r["gt_cat"] in pos_cats and not r[key]["abstain"])
        fp = sum(1 for r in sub if r["gt_cat"] in neg_cats and r[key]["abstain"])
        tn = sum(1 for r in sub if r["gt_cat"] in neg_cats and not r[key]["abstain"])
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
        acc = (tp + tn) / max(len(sub), 1)
        return {
            "clear_certified_pct": round(100.0 * tn / max(tn + fp, 1), 2),
            "degraded_abstained_pct": round(100.0 * rec, 2),
            "accuracy_pct": round(100.0 * acc, 2),
            "precision_pct": round(100.0 * prec, 2),
            "f1": round(f1, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        }

    return {
        "per_category": per_cat,
        "binary_clear_vs_all_degraded": _bin_summary(("CLEAR",), ("SMOKE", "STAINEDLENS", "BLURRED", "MULTI_DEGRADED")),
        "binary_clear_vs_smoke_blur_multi": _bin_summary(("CLEAR",), ("SMOKE", "BLURRED", "MULTI_DEGRADED")),
    }


def _plot_results(summary_cal: dict, summary_def: dict, out_png: str) -> None:
    cats = [c for c in CATEGORIES if c in summary_cal["per_category"]]
    x = np.arange(len(cats))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    plt.rcParams.update({"font.size": 9})

    for ax, summ, title in [
        (axes[0], summary_cal, "VQ (Option 1) + Calibrated CRC (lambda=0.0)"),
        (axes[1], summary_def, "VQ (Option 1) + Pipeline Default CRC (lambda=0.35)"),
    ]:
        pc = summ["per_category"]
        cert = [pc[c]["certified_pct"] for c in cats]
        abst = [pc[c]["abstained_pct"] for c in cats]
        w = 0.35
        ax.bar(x - w / 2, cert, w, label="CERTIFIED (%)", color="#27ae60")
        ax.bar(x + w / 2, abst, w, label="ABSTAINED (%)", color="#c0392b")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n(n={pc[c]['count']})" for c in cats], rotation=18, ha="right")
        ax.set_ylim(0, 108)
        ax.set_ylabel("Rate (%)")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate VQ (Option 1) + CRC Gate on CholecTrack20/Testing GT.")
    parser.add_argument("--dataset-dir", default=DATASET_DIR)
    parser.add_argument("--per-cat-max", type=int, default=300)
    parser.add_argument("--cal-frames-per-video", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()

    t0 = time.perf_counter()
    with open(CAL_JSON, "r", encoding="utf-8") as f:
        cal = json.load(f)
    cal_lambda = float(cal.get("crc_lambda_delta_005", 0.0))

    cal_by_vid: Dict[str, Tuple[str, List[int]]] = {}
    pools: Dict[str, List[Tuple[str, str, int]]] = {c: [] for c in CATEGORIES}

    for jp in sorted(glob.glob(os.path.join(args.dataset_dir, "VID*", "VID*.json"))):
        vd = os.path.dirname(jp)
        vname = os.path.basename(vd)
        mp = os.path.join(vd, f"{vname}.mp4")
        if not os.path.isfile(mp):
            continue
        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)

        vid_clear: List[int] = []
        vid_other: Dict[str, List[int]] = {c: [] for c in CATEGORIES if c != "CLEAR"}
        for fk in sorted(data["annotations"].keys(), key=lambda x: int(x)):
            objs = data["annotations"][fk]
            if not objs:
                continue
            cat = _categorize_frame(objs)
            fi = int(fk)
            if cat == "CLEAR":
                vid_clear.append(fi)
            else:
                vid_other[cat].append(fi)

        kcal = min(args.cal_frames_per_video, max(3, len(vid_clear) // 4)) if vid_clear else 0
        cal_by_vid[vname] = (mp, vid_clear[:kcal])
        for fi in vid_clear[kcal:]:
            pools["CLEAR"].append((vname, mp, fi))
        for c, f_list in vid_other.items():
            for fi in f_list:
                pools[c].append((vname, mp, fi))

    print("[INFO] Available held-out pools:", {c: len(pools[c]) for c in CATEGORIES})

    eval_by_vid: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for cat in CATEGORIES:
        pool = pools[cat]
        if not pool:
            continue
        n_s = min(args.per_cat_max, len(pool))
        idxs = np.linspace(0, len(pool) - 1, num=n_s, dtype=int)
        for i in idxs:
            vn, _, fi = pool[int(i)]
            eval_by_vid[vn].append((fi, cat))

    seg = AnatomySegmenter(device=args.device)
    seg.load()

    gate_cal = CRCAbstentionGate(lambda_hat=cal_lambda)
    gate_def = CRCAbstentionGate(lambda_hat=0.35)
    vq = ViewQualityGate(contam_persist_frames=1, enable_adaptive_baseline=True, enable_local_plume_smoke=True)

    records: List[dict] = []
    warmed_up = False

    for vname in sorted(cal_by_vid.keys()):
        mp, cal_fidxs = cal_by_vid[vname]
        ev_items = sorted(eval_by_vid.get(vname, []), key=lambda x: x[0])
        if not ev_items:
            continue
        cap = cv2.VideoCapture(mp)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {mp}")

        vq.reset()
        for fi in cal_fidxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            if not warmed_up:
                seg.segment(bgr)
                warmed_up = True
            vq.evaluate(bgr)

        prev_union: Optional[np.ndarray] = None
        for fi, gt_cat in ev_items:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            vqr = vq.evaluate(bgr)
            preds = seg.segment(bgr)
            min_conf = min((float(p.confidence) for p in preds), default=0.90)

            h, w = bgr.shape[:2]
            cur_union = np.zeros((h, w), dtype=bool)
            for p in preds:
                if p.class_id not in (5, 9):  # anatomy masks
                    cur_union |= (p.mask > 0)
            if prev_union is not None and (np.any(cur_union) or np.any(prev_union)):
                inter = int(np.count_nonzero(cur_union & prev_union))
                uni = int(np.count_nonzero(cur_union | prev_union))
                t_iou = inter / max(uni, 1)
            else:
                t_iou = 0.85
            prev_union = cur_union

            d_cal = gate_cal.should_abstain(min_conf, temporal_iou=t_iou, view_clear=vqr.is_clear)
            d_def = gate_def.should_abstain(min_conf, temporal_iou=t_iou, view_clear=vqr.is_clear)

            records.append({
                "vname": vname,
                "frame_idx": fi,
                "gt_cat": gt_cat,
                "vq_state": vqr.state,
                "vq_is_clear": bool(vqr.is_clear),
                "min_conf": round(min_conf, 4),
                "temporal_iou": round(t_iou, 4),
                "cal": {"abstain": bool(d_cal.abstain), "status": d_cal.status_tag, "reason": d_cal.reason},
                "def": {"abstain": bool(d_def.abstain), "status": d_def.status_tag, "reason": d_def.reason},
            })
        cap.release()

    sum_cal = _compute_metrics(records, "cal")
    sum_def = _compute_metrics(records, "def")

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "vq_crc_cholectrack20_report.json")
    out_md = os.path.join(args.out_dir, "vq_crc_cholectrack20_report.md")
    out_png = os.path.join(args.out_dir, "vq_crc_cholectrack20_plot.png")
    _plot_results(sum_cal, sum_def, out_png)

    lines = [
        "# ViewQuality (Option 1) + CRC Gate Evaluation on `CholecTrack20/Testing` GT",
        "",
        f"- **Frames Evaluated:** `{len(records)}` held-out frames across `{len(cal_by_vid)}` videos (first `{args.cal_frames_per_video}` `CLEAR` frames/video used for VQ warmup)",
        f"- **Segmenter:** `Mask2Former B3` (`min_conf` + real `temporal_iou`)",
        f"- **Plot:** `{out_png}`",
        "",
    ]
    for title, summ in [
        (f"1. Calibrated Production CRC (`crc_lambda = {cal_lambda}`)", sum_cal),
        ("2. Pipeline Default CRC (`crc_lambda = 0.35`, `tau_conf = 0.35`, `tau_iou = 0.175`)", sum_def),
    ]:
        b_all = summ["binary_clear_vs_all_degraded"]
        b_sbm = summ["binary_clear_vs_smoke_blur_multi"]
        lines += [
            f"## {title}",
            f"- **`CLEAR` vs `ALL_DEGRADED`:** `CLEAR` Certified = **`{b_all['clear_certified_pct']:.2f}%`**, Degraded Abstained = **`{b_all['degraded_abstained_pct']:.2f}%`**, Acc = `{b_all['accuracy_pct']:.2f}%`, F1 = `{b_all['f1']:.4f}`",
            f"- **`CLEAR` vs `SMOKE+BLURRED+MULTI` (excl. `STAINEDLENS`):** Degraded Abstained = **`{b_sbm['degraded_abstained_pct']:.2f}%`**, Acc = `{b_sbm['accuracy_pct']:.2f}%`, F1 = `{b_sbm['f1']:.4f}`",
            "",
            "| GT Category | Frames | `CERTIFIED` (%) | `ABSTAINED` (%) | Caught by VQ (`!is_clear`, %) | Extra Caught by CRC (`conf/IoU`, %) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for cat in CATEGORIES:
            if cat not in summ["per_category"]:
                continue
            v = summ["per_category"][cat]
            lines.append(
                f"| `{cat}` | {v['count']} | **{v['certified_pct']:.2f}%** ({v['certified']}) | "
                f"**{v['abstained_pct']:.2f}%** ({v['abstained']}) | {v['vq_not_clear_pct']:.2f}% | {v['crc_conf_iou_only_pct']:.2f}% |"
            )
        lines.append("")

    md_text = "\n".join(lines)
    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_frames": len(records),
        "cal_lambda": cal_lambda,
        "calibrated_crc": sum_cal,
        "default_crc_035": sum_def,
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
