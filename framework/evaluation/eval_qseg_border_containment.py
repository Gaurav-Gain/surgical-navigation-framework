#!/usr/bin/env python3
"""Evaluate True Organ Border Containment under q_seg Padding on CholecSeg8k & m2caiSeg/test.

Checks whether the human Ground-Truth (GT) organ border lies inside the conformal
q_seg-padded predicted organ box/anchors produced by Mask2Former B3:
  - No Padding (q = 0.0)
  - Per-Organ q_seg (from calibration.json `q_seg_per_organ_norm_alpha_010`, fallback to global)
  - Global q_seg (0.292679 from calibration.json `q_seg_norm_alpha_010`)

Metrics per organ & aggregate (all organs + protected/critical organs):
  - Full True-Border Containment (%): 100% of GT contour lies inside padded predicted box
  - Mean GT Border Pixel Coverage (%): % of GT contour pixels inside padded predicted box
  - 5-Anchor Conformal Coverage (%): max_{5 anchors} max(|dx_norm|, |dy_norm|) <= q
  - Mean Max Overflow Outside Padded Box (px)

Outputs under `/additional_storage/storage2/gaurav/ijcai2027_results/organ_anchors_ablation/`:
  - qseg_true_border_containment.json
  - qseg_true_border_containment_report.md
  - qseg_true_border_containment.png
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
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
from framework.components.anatomy_segmentation.eval_cholecseg8k_accuracy import load_class_map
from framework.components.anatomy_segmentation.eval_m2caiseg_accuracy import load_m2caiseg_mapped_mask
from framework.components.anatomy_segmentation.segmentation import (
    CHOLECSEG8K_CLASSES,
    AnatomySegmenter,
)
from framework.components.organ_anchors.organ_anchors import (
    DEFAULT_ORGAN_ROLES,
    NEVER_DROP_ROLES,
    StickyOrganAnchorExtractor,
)

DEFAULT_CAL_JSON = os.path.join(RESULTS_ROOT, "calibration", "calibration.json")
M2CAI_ANATOMY_CIDS = [1, 2, 3, 4, 7, 10]
CHOLEC_ANATOMY_CIDS = [1, 2, 3, 4, 6, 7, 8, 10, 11, 12]
MODES = ("none", "per_organ", "global")


def _bbox_and_contour(mask: np.ndarray) -> Tuple[float, float, float, float, np.ndarray]:
    ys, xs = np.where(mask > 0)
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cpts = np.vstack([c.reshape(-1, 2) for c in contours]).astype(np.float32)
    else:
        cpts = np.stack([xs, ys], axis=1).astype(np.float32)
    return xmin, xmax, ymin, ymax, cpts


def _init_bucket(cid: int, q_per_organ: float, q_global: float) -> dict:
    cname = CHOLECSEG8K_CLASSES[cid]
    role = DEFAULT_ORGAN_ROLES.get(cname, "Low_Risk")
    return {
        "class_id": cid,
        "organ_name": cname,
        "role": role,
        "is_protected": role in NEVER_DROP_ROLES,
        "q_per_organ_norm": round(q_per_organ, 6),
        "q_global_norm": round(q_global, 6),
        "gt_present_frames": 0,
        "paired_detected_frames": 0,
        "modes": {
            m: {
                "full_border_inside_hits": 0,
                "border_px_cov_pcts": [],
                "anchors_5_inside_hits": 0,
                "overflow_px_list": [],
            }
            for m in MODES
        },
    }


def _finalize_bucket(b: dict) -> dict:
    n = b["paired_detected_frames"]
    modes_out = {}
    for m in MODES:
        md = b["modes"][m]
        covs = np.asarray(md["border_px_cov_pcts"], dtype=np.float64)
        ovfs = np.asarray(md["overflow_px_list"], dtype=np.float64)
        modes_out[m] = {
            "full_border_inside_pct": round(100.0 * md["full_border_inside_hits"] / max(n, 1), 1) if n else None,
            "mean_border_px_cov_pct": round(float(covs.mean()), 2) if covs.size else None,
            "anchors_5_inside_pct": round(100.0 * md["anchors_5_inside_hits"] / max(n, 1), 1) if n else None,
            "mean_overflow_px": round(float(ovfs.mean()), 2) if ovfs.size else None,
            "p90_overflow_px": round(float(np.percentile(ovfs, 90)), 2) if ovfs.size else None,
        }
    return {
        "class_id": b["class_id"],
        "organ_name": b["organ_name"],
        "role": b["role"],
        "is_protected": b["is_protected"],
        "q_per_organ_norm": b["q_per_organ_norm"],
        "q_global_norm": b["q_global_norm"],
        "gt_present_frames": b["gt_present_frames"],
        "paired_detected_frames": n,
        "detection_rate_pct": round(100.0 * n / max(b["gt_present_frames"], 1), 1),
        "modes": modes_out,
    }


def evaluate_dataset(
    name: str,
    records: List[Tuple[str, str, str, str]],
    anatomy_cids: List[int],
    seg: AnatomySegmenter,
    q_global: float,
    q_per_organ_map: Dict[str, float],
    is_m2cai: bool,
) -> dict:
    buckets = {
        cid: _init_bucket(cid, float(q_per_organ_map.get(CHOLECSEG8K_CLASSES[cid], q_global)), q_global)
        for cid in anatomy_cids
    }
    ext_gt = StickyOrganAnchorExtractor()
    ext_pr = StickyOrganAnchorExtractor()
    prev_vid = None
    frames_eval = 0

    for _, img_path, mask_path, vid_id in records:
        if prev_vid is None or vid_id != prev_vid:
            ext_gt.reset()
            ext_pr.reset()
            prev_vid = vid_id

        raw_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if raw_bgr is None:
            continue
        h, w = raw_bgr.shape[:2]
        gt_map = load_m2caiseg_mapped_mask(mask_path) if is_m2cai else load_class_map(mask_path)
        if gt_map.shape[:2] != (h, w):
            gt_map = cv2.resize(gt_map, (w, h), interpolation=cv2.INTER_NEAREST)

        fx = 381.4 * (w / 640.0)
        fy = 381.4 * (h / 480.0)
        cx, cy = w * 0.5, h * 0.5
        for ex in (ext_gt, ext_pr):
            ex.fx, ex.fy, ex.cx, ex.cy = fx, fy, cx, cy

        frames_eval += 1
        preds = seg.segment(raw_bgr)
        pr_masks = {
            p.class_id: p.mask.astype(np.uint8)
            for p in preds
            if p.class_id in anatomy_cids and int(p.mask.sum()) >= 50
        }

        for cid in anatomy_cids:
            gt_m = (gt_map == cid).astype(np.uint8)
            if int(gt_m.sum()) < 50:
                continue
            cname = CHOLECSEG8K_CLASSES[cid]
            b = buckets[cid]
            b["gt_present_frames"] += 1

            pr_m = pr_masks.get(cid)
            if pr_m is None:
                continue

            oa_gt = ext_gt.extract(cname, gt_m)
            oa_pr = ext_pr.extract(cname, pr_m)
            if oa_gt is None or oa_pr is None:
                continue

            b["paired_detected_frames"] += 1
            gt_xmin, gt_xmax, gt_ymin, gt_ymax, gt_cpts = _bbox_and_contour(gt_m)
            pr_xmin, pr_xmax, pr_ymin, pr_ymax, _ = _bbox_and_contour(pr_m)

            gm = {a.anchor_id: a for a in oa_gt.anchors}
            pm = {a.anchor_id: a for a in oa_pr.anchors}
            max_anc_norm_err = max(
                max(abs(gm[k].x_norm - pm[k].x_norm), abs(gm[k].y_norm - pm[k].y_norm))
                for k in gm if k in pm
            )

            q_by_mode = {
                "none": 0.0,
                "per_organ": float(q_per_organ_map.get(cname, q_global)),
                "global": float(q_global),
            }
            cx_pts = gt_cpts[:, 0]
            cy_pts = gt_cpts[:, 1]

            for m_name, q_val in q_by_mode.items():
                pad_x = q_val * fx
                pad_y = q_val * fy
                bx0, bx1 = pr_xmin - pad_x, pr_xmax + pad_x
                by0, by1 = pr_ymin - pad_y, pr_ymax + pad_y

                full_inside = (gt_xmin >= bx0) and (gt_xmax <= bx1) and (gt_ymin >= by0) and (gt_ymax <= by1)
                overflow = max(0.0, bx0 - gt_xmin, gt_xmax - bx1, by0 - gt_ymin, gt_ymax - by1)
                in_mask = (cx_pts >= bx0) & (cx_pts <= bx1) & (cy_pts >= by0) & (cy_pts <= by1)
                px_cov = float(np.mean(in_mask)) * 100.0
                anc_inside = max_anc_norm_err <= q_val

                md = b["modes"][m_name]
                if full_inside:
                    md["full_border_inside_hits"] += 1
                md["border_px_cov_pcts"].append(px_cov)
                md["overflow_px_list"].append(overflow)
                if anc_inside:
                    md["anchors_5_inside_hits"] += 1

    per_organ_out = {CHOLECSEG8K_CLASSES[cid]: _finalize_bucket(buckets[cid]) for cid in anatomy_cids}

    def _agg(filter_protected: bool) -> dict:
        sel = [buckets[cid] for cid in anatomy_cids if (not filter_protected or buckets[cid]["is_protected"])]
        tot_paired = sum(b["paired_detected_frames"] for b in sel)
        out = {"paired_instances": tot_paired}
        for m in MODES:
            hits_full = sum(b["modes"][m]["full_border_inside_hits"] for b in sel)
            hits_anc = sum(b["modes"][m]["anchors_5_inside_hits"] for b in sel)
            all_covs = [x for b in sel for x in b["modes"][m]["border_px_cov_pcts"]]
            all_ovfs = [x for b in sel for x in b["modes"][m]["overflow_px_list"]]
            out[m] = {
                "full_border_inside_pct": round(100.0 * hits_full / max(tot_paired, 1), 2),
                "mean_border_px_cov_pct": round(float(np.mean(all_covs)), 2) if all_covs else 0.0,
                "anchors_5_inside_pct": round(100.0 * hits_anc / max(tot_paired, 1), 2),
                "mean_overflow_px": round(float(np.mean(all_ovfs)), 2) if all_ovfs else 0.0,
            }
        return out

    return {
        "dataset": name,
        "frames_evaluated": frames_eval,
        "per_organ": per_organ_out,
        "aggregate_all_organs": _agg(False),
        "aggregate_protected_organs": _agg(True),
    }


def _plot_containment(ch_res: dict, m2_res: dict, out_png: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    plt.rcParams.update({"font.size": 9})

    for ax, res, title in [
        (axes[0], ch_res, f"CholecSeg8k ({ch_res['frames_evaluated']} frames): True Border Inside Padded Box"),
        (axes[1], m2_res, f"m2caiSeg/test ({m2_res['frames_evaluated']} frames): True Border Inside Padded Box"),
    ]:
        orgs = [k for k, v in res["per_organ"].items() if v["paired_detected_frames"] > 0]
        x = np.arange(len(orgs))
        y_none = [res["per_organ"][k]["modes"]["none"]["full_border_inside_pct"] for k in orgs]
        y_po = [res["per_organ"][k]["modes"]["per_organ"]["full_border_inside_pct"] for k in orgs]
        y_gl = [res["per_organ"][k]["modes"]["global"]["full_border_inside_pct"] for k in orgs]

        w = 0.25
        ax.bar(x - w, y_none, w, label="No Padding (q=0)", color="#c0392b")
        ax.bar(x, y_po, w, label="Per-Organ q_seg", color="#2980b9")
        ax.bar(x + w, y_gl, w, label="Global q_seg (0.293)", color="#27ae60")
        ax.axhline(90.0, color="#2c3e50", linestyle="--", linewidth=1.2, label="90% Conformal Target")
        ax.set_xticks(x)
        ax.set_xticklabels([
            ("*" if res["per_organ"][k]["is_protected"] else "")
            + k.replace("Gastrointestinal Tract", "GI Tract")
            .replace("Abdominal Wall", "Abd Wall")
            .replace("Connective Tissue", "Conn Tiss")
            .replace("Liver Ligament", "Liv Lig")
            for k in orgs
        ], rotation=25, ha="right")
        ax.set_ylim(0, 108)
        ax.set_ylabel("Full True-Border Containment (%)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def _format_md(ch_res: dict, m2_res: dict, plot_path: str) -> str:
    lines = [
        "# True Organ Border Containment Under `q_seg` Conformal Padding",
        "",
        "- **Segmenter:** `Mask2Former B3` (`m2f_b3_fp32_384_t035`)",
        "- **Conformal Target:** `90.0%` (`alpha = 0.10`)",
        f"- **Plot:** `{plot_path}`",
        "",
        "## Aggregate Summary (Paired Detected Organ Instances)",
        "| Dataset | Subset | Instances | No Pad Full-Border (%) | Per-Organ `q_seg` Full-Border (%) | Global `q_seg` Full-Border (%) | Per-Organ Border Px Cov (%) | Global Border Px Cov (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for res in (ch_res, m2_res):
        for label, key in [("All Organs", "aggregate_all_organs"), ("Protected Only", "aggregate_protected_organs")]:
            a = res[key]
            lines.append(
                f"| {res['dataset']} | {label} | {a['paired_instances']} | "
                f"{a['none']['full_border_inside_pct']:.1f} | {a['per_organ']['full_border_inside_pct']:.1f} | "
                f"{a['global']['full_border_inside_pct']:.1f} | {a['per_organ']['mean_border_px_cov_pct']:.2f} | "
                f"{a['global']['mean_border_px_cov_pct']:.2f} |"
            )

    for res in (ch_res, m2_res):
        lines += [
            "",
            f"## {res['dataset']} (`{res['frames_evaluated']}` frames) — Per-Organ True-Border Containment",
            "| Organ | Prot | Paired Inst | `q_seg` (Per-Org / Global) | No Pad Full (%) | Per-Org Full (%) | Global Full (%) | Per-Org Px Cov (%) | Global Px Cov (%) | Per-Org 5-Anc (%) | Global 5-Anc (%) |",
            "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for org, v in res["per_organ"].items():
            if v["paired_detected_frames"] == 0:
                continue
            prot = "YES" if v["is_protected"] else "no"
            m0, m1, m2 = v["modes"]["none"], v["modes"]["per_organ"], v["modes"]["global"]
            lines.append(
                f"| {org} | {prot} | {v['paired_detected_frames']} | {v['q_per_organ_norm']:.3f} / {v['q_global_norm']:.3f} | "
                f"{m0['full_border_inside_pct']:.1f} | {m1['full_border_inside_pct']:.1f} | {m2['full_border_inside_pct']:.1f} | "
                f"{m1['mean_border_px_cov_pct']:.2f} | {m2['mean_border_px_cov_pct']:.2f} | "
                f"{m1['anchors_5_inside_pct']:.1f} | {m2['anchors_5_inside_pct']:.1f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate true GT border containment inside q_seg-padded predictions.")
    parser.add_argument("--cal-json", default=DEFAULT_CAL_JSON)
    parser.add_argument("--m2cai-dir", default="/additional_storage/storage2/gaurav/datasets/m2caiSeg")
    parser.add_argument("--cholec-dir", default="/additional_storage/storage2/gaurav/datasets/choleseg8k")
    parser.add_argument("--cholec-stride", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", default=os.path.join(RESULTS_ROOT, "organ_anchors_ablation"))
    args = parser.parse_args()

    with open(args.cal_json, "r", encoding="utf-8") as f:
        cal = json.load(f)
    q_global = float(cal["q_seg_norm_alpha_010"])
    q_per_organ_map = {str(k): float(v) for k, v in cal.get("q_seg_per_organ_norm_alpha_010", {}).items()}

    m2_imgs = sorted(glob.glob(os.path.join(args.m2cai_dir, "test", "images", "*.jpg"))) + sorted(
        glob.glob(os.path.join(args.m2cai_dir, "test", "images", "*.png"))
    )
    m2_records = []
    for ip in m2_imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(args.m2cai_dir, "test", "masks", f"{stem}.png")
        if os.path.isfile(mp):
            m2_records.append((stem, ip, mp, "m2cai_test"))

    ws_files = sorted(glob.glob(os.path.join(args.cholec_dir, "*", "*", "*_endo_watershed_mask.png")))[:: max(1, args.cholec_stride)]
    ch_records = []
    for wp in ws_files:
        ip = wp.replace("_endo_watershed_mask.png", "_endo.png")
        if os.path.isfile(ip):
            parts = wp.split(os.sep)
            ch_records.append((os.path.basename(ip), ip, wp, parts[-3] if len(parts) >= 3 else "vid"))

    t0 = time.perf_counter()
    seg = AnatomySegmenter(device=args.device)
    seg.load()
    fr0 = cv2.imread(m2_records[0][1], cv2.IMREAD_COLOR)
    if fr0 is not None:
        seg.segment(fr0)

    ch_res = evaluate_dataset("CholecSeg8k", ch_records, CHOLEC_ANATOMY_CIDS, seg, q_global, q_per_organ_map, is_m2cai=False)
    m2_res = evaluate_dataset("m2caiSeg/test", m2_records, M2CAI_ANATOMY_CIDS, seg, q_global, q_per_organ_map, is_m2cai=True)

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "qseg_true_border_containment.json")
    out_md = os.path.join(args.out_dir, "qseg_true_border_containment_report.md")
    out_png = os.path.join(args.out_dir, "qseg_true_border_containment.png")

    _plot_containment(ch_res, m2_res, out_png)
    md_text = _format_md(ch_res, m2_res, out_png)

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "q_seg_global_norm": q_global,
        "q_seg_per_organ_norm": q_per_organ_map,
        "choleseg8k": ch_res,
        "m2caiseg_test": m2_res,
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
