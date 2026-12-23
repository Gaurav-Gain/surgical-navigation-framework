#!/usr/bin/env python3
"""Joint 4-Dataset Leak-Free CRC Lambda Calibration & Evaluation.

Calibrates `CRCAbstentionGate` (`lambda_hat`) using `calibrate_clip_grouped` across:
  - Pool A (Seg Only): `CholecSeg8k` (ch_cal) + `m2caiSeg` (m2_cal) + `Endoscapes2023` (endo_cal)
  - Pool B (Joint 4-Dataset): Pool A + `CholecTrack20` (Training + Validation CLEAR vs SMOKE/BLURRED/MULTI)

Evaluates all calibrated lambdas (plus reference 0.0 and 0.35) on strictly held-out test sets:
  - `ch_test`, `m2_test`, `endo_test` (OAR FN leakage % & Certified %)
  - `CholecTrack20/Testing` (`CLEAR` Certified %, `SMOKE`/`BLURRED`/`MULTI`/`STAINEDLENS` Abstained %)

Saves under `/additional_storage/storage2/gaurav/ijcai2027_results/calibration/joint_crc_lambda/`:
  - joint_crc_lambda_report.json
  - joint_crc_lambda_report.md
  - joint_crc_lambda_curve.png
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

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
from framework.components.conformal_calibration.calibrate_real_qseg import (
    SEED,
    _split_cholec_clips_50_50,
    evaluate_split,
)
from framework.components.crc_gate.crc_gate import CRCAbstentionGate, CRCSample
from framework.components.organ_anchors.organ_anchors import StickyOrganAnchorExtractor
from framework.components.view_quality.view_quality import ViewQualityGate
from framework.evaluation.eval_vq_crc_cholectrack20 import _categorize_frame
from models.datasets import discover_cholecseg8k_splits, discover_m2caiseg_splits
from models.finetune_mask2former_endoscapes import discover_endoscapes_splits

CH20_ROOT = "/additional_storage/storage2/gaurav/datasets/CholecTrack20"
OUT_DIR = os.path.join(RESULTS_ROOT, "calibration", "joint_crc_lambda")


def _collect_ct20_split(
    split_names: Sequence[str],
    seg: AnatomySegmenter,
    max_per_cat: Dict[str, int],
    cal_frames_per_video: int = 10,
) -> Tuple[List[CRCSample], List[Tuple[CRCSample, str]]]:
    """Collect CholecTrack20 frames with 10-frame VQ warmup + real Mask2Former conf/t_iou."""
    cal_by_vid: Dict[str, Tuple[str, List[int]]] = {}
    pools: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)

    for sname in split_names:
        sdir = os.path.join(CH20_ROOT, sname)
        for jp in sorted(glob.glob(os.path.join(sdir, "VID*", "VID*.json"))):
            vd = os.path.dirname(jp)
            vname = os.path.basename(vd)
            mp = os.path.join(vd, f"{vname}.mp4")
            fdir = os.path.join(vd, "Frames")
            if os.path.isfile(mp):
                src = mp
            elif os.path.isdir(fdir):
                src = fdir
            else:
                continue

            with open(jp, "r", encoding="utf-8") as f:
                data = json.load(f)
            vc: List[int] = []
            vother: Dict[str, List[int]] = defaultdict(list)
            for fk in sorted(data["annotations"].keys(), key=lambda x: int(x)):
                objs = data["annotations"][fk]
                if not objs:
                    continue
                cat = _categorize_frame(objs)
                fi = int(fk)
                if cat == "CLEAR":
                    vc.append(fi)
                else:
                    vother[cat].append(fi)

            kcal = min(cal_frames_per_video, max(3, len(vc) // 4)) if vc else 0
            cal_by_vid[vname] = (src, vc[:kcal])
            for fi in vc[kcal:]:
                pools["CLEAR"].append((vname, src, fi))
            for c, flist in vother.items():
                for fi in flist:
                    pools[c].append((vname, src, fi))

    eval_by_vid: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for cat, cap_n in max_per_cat.items():
        pool = pools.get(cat, [])
        if not pool or cap_n <= 0:
            continue
        idxs = np.linspace(0, len(pool) - 1, num=min(cap_n, len(pool)), dtype=int)
        for i in idxs:
            vn, _, fi = pool[int(i)]
            eval_by_vid[vn].append((fi, cat))

    vq = ViewQualityGate(contam_persist_frames=1, enable_adaptive_baseline=True, enable_local_plume_smoke=True)
    samples_only: List[CRCSample] = []
    samples_with_cat: List[Tuple[CRCSample, str]] = []

    for vname in sorted(cal_by_vid.keys()):
        src, cal_fidxs = cal_by_vid[vname]
        ev_items = sorted(eval_by_vid.get(vname, []), key=lambda x: x[0])
        if not ev_items:
            continue
        is_dir = os.path.isdir(src)
        cap = None if is_dir else cv2.VideoCapture(src)
        if cap is not None and not cap.isOpened():
            raise RuntimeError(f"Cannot open {src}")

        def _read(fi_idx: int) -> Optional[np.ndarray]:
            if is_dir:
                fp = os.path.join(src, f"{fi_idx:06d}.png")
                return cv2.imread(fp, cv2.IMREAD_COLOR) if os.path.isfile(fp) else None
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi_idx)
            ok, img = cap.read()
            return img if (ok and img is not None) else None

        vq.reset()
        for fi in cal_fidxs:
            bgr = _read(fi)
            if bgr is not None:
                vq.evaluate(bgr)

        prev_union: Optional[np.ndarray] = None
        for fi, gt_cat in ev_items:
            bgr = _read(fi)
            if bgr is None:
                continue
            vqr = vq.evaluate(bgr)
            preds = seg.segment(bgr)
            min_conf = min((float(p.confidence) for p in preds), default=0.90)
            h, w = bgr.shape[:2]
            cur_union = np.zeros((h, w), dtype=bool)
            for p in preds:
                if p.class_id not in (5, 9):
                    cur_union |= (p.mask > 0)
            if prev_union is not None and (np.any(cur_union) or np.any(prev_union)):
                inter = int(np.count_nonzero(cur_union & prev_union))
                uni = int(np.count_nonzero(cur_union | prev_union))
                t_iou = inter / max(uni, 1)
            else:
                t_iou = 0.85
            prev_union = cur_union

            # Risk = un-abstained degraded frame (SMOKE / BLURRED / MULTI_DEGRADED / STAINEDLENS)
            has_risk = (gt_cat != "CLEAR")
            smp = CRCSample(min_conf, t_iou, vqr.is_clear, has_risk, clip_id=f"ct20_{vname}")
            samples_only.append(smp)
            samples_with_cat.append((smp, gt_cat))
        if cap is not None:
            cap.release()

    return samples_only, samples_with_cat


def _eval_seg_samples(gate: CRCAbstentionGate, samples: Sequence[CRCSample]) -> dict:
    n = max(len(samples), 1)
    cert = 0
    fn_leak = 0
    for s in samples:
        d = gate.should_abstain(s.confidence, s.temporal_iou, s.view_clear)
        if not d.abstain:
            cert += 1
            if s.has_oar_fn:
                fn_leak += 1
    return {
        "n": len(samples),
        "certified_pct": round(100.0 * cert / n, 2),
        "fn_leakage_pct": round(100.0 * fn_leak / n, 2),
    }


def _eval_ct20_samples(gate: CRCAbstentionGate, items: Sequence[Tuple[CRCSample, str]]) -> dict:
    by_cat: Dict[str, List[bool]] = defaultdict(list)
    for s, cat in items:
        d = gate.should_abstain(s.confidence, s.temporal_iou, s.view_clear)
        by_cat[cat].append(bool(d.abstain))
    clear_cert = round(100.0 * float(np.mean([not a for a in by_cat["CLEAR"]])), 2) if by_cat["CLEAR"] else 0.0
    smoke_abst = round(100.0 * float(np.mean(by_cat["SMOKE"])), 2) if by_cat["SMOKE"] else 0.0
    stain_abst = round(100.0 * float(np.mean(by_cat["STAINEDLENS"])), 2) if by_cat["STAINEDLENS"] else 0.0
    blur_abst = round(100.0 * float(np.mean(by_cat["BLURRED"])), 2) if by_cat["BLURRED"] else 0.0
    multi_abst = round(100.0 * float(np.mean(by_cat["MULTI_DEGRADED"])), 2) if by_cat["MULTI_DEGRADED"] else 0.0
    sbm = by_cat["SMOKE"] + by_cat["BLURRED"] + by_cat["MULTI_DEGRADED"]
    sbm_abst = round(100.0 * float(np.mean(sbm)), 2) if sbm else 0.0
    return {
        "clear_certified_pct": clear_cert,
        "smoke_abstained_pct": smoke_abst,
        "stainedlens_abstained_pct": stain_abst,
        "blurred_abstained_pct": blur_abst,
        "multi_abstained_pct": multi_abst,
        "smoke_blur_multi_abstained_pct": sbm_abst,
    }


def _plot_curve(sweep_rows: List[dict], out_png: str) -> None:
    lams = [r["lambda"] for r in sweep_rows]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    plt.rcParams.update({"font.size": 9})

    ax = axes[0]
    ax.plot(lams, [r["seg_test_fn_leakage_pct"] for r in sweep_rows], label="Seg Test (Cholec+m2cai+Endo) Risk Leakage (%)", color="#c0392b", lw=2)
    ax.plot(lams, [r["seg_test_certified_pct"] for r in sweep_rows], label="Seg Test Certified (%)", color="#27ae60", lw=2)
    ax.axvline(0.35, color="#7f8c8d", ls="--", lw=1.2, label="Default lambda=0.35")
    ax.set_xlabel("CRC Threshold lambda (tau_conf = lambda, tau_iou = 0.5*lambda)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Held-Out Seg Test (CholecSeg8k + m2caiSeg + Endoscapes)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(lams, [r["ct20_clear_certified_pct"] for r in sweep_rows], label="CholecTrack20 CLEAR Certified (%)", color="#27ae60", lw=2)
    ax.plot(lams, [r["ct20_smoke_abstained_pct"] for r in sweep_rows], label="CholecTrack20 SMOKE Abstained (%)", color="#e67e22", lw=2)
    ax.plot(lams, [r["ct20_sbm_abstained_pct"] for r in sweep_rows], label="CholecTrack20 SMOKE+BLUR+MULTI Abstained (%)", color="#2980b9", lw=2)
    ax.axvline(0.35, color="#7f8c8d", ls="--", lw=1.2, label="Default lambda=0.35")
    ax.set_xlabel("CRC Threshold lambda")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Held-Out CholecTrack20/Testing (CLEAR vs Degraded)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Joint 4-dataset CRC lambda calibration & evaluation.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    t0 = time.perf_counter()
    _, cholec_val_all = discover_cholecseg8k_splits(train_stride=5, val_stride=5)
    ch_cal_items, ch_test_items = _split_cholec_clips_50_50(cholec_val_all, seed=SEED)
    _, m2_cal_items, m2_test_items = discover_m2caiseg_splits(val_count=30, seed=SEED)
    _, endo_val_items, endo_test_items = discover_endoscapes_splits()

    seg = AnatomySegmenter(device=args.device)
    seg.load()
    extractor = StickyOrganAnchorExtractor()

    print("[1/3] Evaluating Seg calibration & test splits...")
    ch_cal = evaluate_split(seg, extractor, ch_cal_items, "cholec_cal", is_video_clips=True)
    ch_test = evaluate_split(seg, extractor, ch_test_items, "cholec_test", is_video_clips=True)
    m2_cal = evaluate_split(seg, extractor, m2_cal_items, "m2cai_cal", is_video_clips=False)
    m2_test = evaluate_split(seg, extractor, m2_test_items, "m2cai_test", is_video_clips=False)
    endo_cal = evaluate_split(seg, extractor, endo_val_items, "endo_cal", is_video_clips=False)
    endo_test = evaluate_split(seg, extractor, endo_test_items, "endo_test", is_video_clips=False)

    def _to_crc(xs, prefix: str) -> List[CRCSample]:
        return [CRCSample(x.min_conf, x.temporal_iou, x.view_clear, x.has_oar_fn, clip_id=f"{prefix}_{x.clip_id}") for x in xs]

    seg_cal_crc = _to_crc(ch_cal, "ch") + _to_crc(m2_cal, "m2") + _to_crc(endo_cal, "en")
    ch_test_crc = _to_crc(ch_test, "ch")
    m2_test_crc = _to_crc(m2_test, "m2")
    en_test_crc = _to_crc(endo_test, "en")
    seg_test_crc = ch_test_crc + m2_test_crc + en_test_crc

    print("[2/3] Collecting CholecTrack20 Train+Val (calibration) & Testing (held-out)...")
    ct20_cal_crc, _ = _collect_ct20_split(
        ("Training", "Validation"),
        seg,
        max_per_cat={"CLEAR": 200, "SMOKE": 120, "BLURRED": 40, "MULTI_DEGRADED": 40},
    )
    _, ct20_test_items = _collect_ct20_split(
        ("Testing",),
        seg,
        max_per_cat={"CLEAR": 300, "SMOKE": 300, "STAINEDLENS": 300, "BLURRED": 95, "MULTI_DEGRADED": 250},
    )

    joint_cal_crc = seg_cal_crc + ct20_cal_crc

    print("[3/3] Calibrating CRC lambda across risk targets...")
    cal_configs = []
    for delta in (0.02, 0.05, 0.10, 0.15):
        g = CRCAbstentionGate.calibrate_clip_grouped(seg_cal_crc, delta_fn=delta)
        cal_configs.append((f"PoolA_SegOnly_delta{delta:.2f}", g.lambda_hat, delta))
    for delta in (0.05, 0.10, 0.15, 0.20):
        g = CRCAbstentionGate.calibrate_clip_grouped(joint_cal_crc, delta_fn=delta)
        cal_configs.append((f"PoolB_Joint4DS_delta{delta:.2f}", g.lambda_hat, delta))
    cal_configs.append(("Ref_Lambda_0.00", 0.0, None))
    cal_configs.append(("Ref_Default_0.35", 0.35, None))

    eval_rows = []
    for label, lam, delta in cal_configs:
        g = CRCAbstentionGate(lambda_hat=lam)
        eval_rows.append({
            "label": label,
            "lambda_hat": round(lam, 4),
            "target_delta": delta,
            "seg_test_all": _eval_seg_samples(g, seg_test_crc),
            "ch_test": _eval_seg_samples(g, ch_test_crc),
            "m2_test": _eval_seg_samples(g, m2_test_crc),
            "endo_test": _eval_seg_samples(g, en_test_crc),
            "ct20_test": _eval_ct20_samples(g, ct20_test_items),
        })

    sweep_rows = []
    for lam in np.linspace(0.0, 0.90, 19):
        g = CRCAbstentionGate(lambda_hat=float(lam))
        st = _eval_seg_samples(g, seg_test_crc)
        ct = _eval_ct20_samples(g, ct20_test_items)
        sweep_rows.append({
            "lambda": round(float(lam), 2),
            "seg_test_certified_pct": st["certified_pct"],
            "seg_test_fn_leakage_pct": st["fn_leakage_pct"],
            "ct20_clear_certified_pct": ct["clear_certified_pct"],
            "ct20_smoke_abstained_pct": ct["smoke_abstained_pct"],
            "ct20_sbm_abstained_pct": ct["smoke_blur_multi_abstained_pct"],
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    out_json = os.path.join(OUT_DIR, "joint_crc_lambda_report.json")
    out_md = os.path.join(OUT_DIR, "joint_crc_lambda_report.md")
    out_png = os.path.join(OUT_DIR, "joint_crc_lambda_curve.png")
    _plot_curve(sweep_rows, out_png)

    lines = [
        "# Joint 4-Dataset Leak-Free CRC `lambda_hat` Calibration Report",
        "",
        f"- **Pool A (`SegOnly`):** `CholecSeg8k` ({len(ch_cal)}) + `m2caiSeg` ({len(m2_cal)}) + `Endoscapes2023` ({len(endo_cal)}) = **`{len(seg_cal_crc)}` frames**",
        f"- **Pool B (`Joint4DS`):** Pool A + `CholecTrack20/Train+Val` ({len(ct20_cal_crc)}) = **`{len(joint_cal_crc)}` frames**",
        f"- **Held-Out Test Sets:** `CholecSeg8k` ({len(ch_test)}) + `m2caiSeg` ({len(m2_test)}) + `Endoscapes2023` ({len(endo_test)}) + `CholecTrack20/Testing` ({len(ct20_test_items)})",
        f"- **Plot:** `{out_png}`",
        "",
        "| Setting | Calibrated `lambda_hat` | Seg Test Cert (%) | Seg Test FN Leak (%) | `Endo` FN Leak (%) | `CT20` CLEAR Cert (%) | `CT20` SMOKE Abst (%) | `CT20` SBM Abst (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in eval_rows:
        st = r["seg_test_all"]
        en = r["endo_test"]
        ct = r["ct20_test"]
        lines.append(
            f"| `{r['label']}` | **{r['lambda_hat']:.4f}** | {st['certified_pct']:.2f}% | {st['fn_leakage_pct']:.2f}% | "
            f"{en['fn_leakage_pct']:.2f}% | {ct['clear_certified_pct']:.2f}% | {ct['smoke_abstained_pct']:.2f}% | {ct['smoke_blur_multi_abstained_pct']:.2f}% |"
        )

    md_text = "\n".join(lines) + "\n"
    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pool_sizes": {"seg_cal": len(seg_cal_crc), "ct20_cal": len(ct20_cal_crc), "joint_cal": len(joint_cal_crc)},
        "eval_rows": eval_rows,
        "sweep_rows": sweep_rows,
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
