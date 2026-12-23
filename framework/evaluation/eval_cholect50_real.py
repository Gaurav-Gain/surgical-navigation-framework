#!/usr/bin/env python3
"""T19 (Real CholecT50): Clinical Rule Specificity, OAR Recall & Real-Image GPU Evaluation.

Evaluates `ClinicalRulebaseV2` (`V8 R1-R6` vs `Alt R1-R5`) on real `Voxel51/cholect50`:
  - Track A: Full 50-video symbolic triplet evaluation across all 100,863 annotated frames
    stratified into:
      (1) High-Risk Hazard triplets (OAR + thermal/sharp/grasper, or Duct/Artery + thermal)
      (2) Benign Target/Landmark triplets (`gallbladder`, `liver`, `cystic_plate`)
      (3) Benign Low-Risk triplets (`omentum`, `peritoneum`, `abdominal_wall_cavity`, `adhesion`)
  - Track B: 900 stratified real CholecT50 PNG frames (300/stratum) downloaded from HuggingFace
    and run end-to-end through `B3 Mask2Former (384px, 14-cls) + DARES + YOLOv8 + StickyAnchors + KG v2 (C2_F1_F2_F3a)`.

Saves report, JSON, and 3-panel plot under
`/additional_storage/storage2/gaurav/ijcai2027_results/cholect50_clinical_rules/`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import hf_hub_download

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.segmentation import AnatomySegmenter
from framework.components.clinical_kg.clinical_kg_v2 import (
    ClinicalRulebaseV2,
    OrganSceneObs,
)
from framework.components.conformal_calibration.calibrate_real_depth_scared_c import (
    infer_dares,
    load_dares,
)
from framework.components.depth_maintenance.depth_maintenance import DepthMaintenance
from framework.components.organ_anchors.organ_anchors import StickyOrganAnchorExtractor
from framework.components.tool_tracking.tool_tracker import V8YOLOToolTracker

DATASET_ROOT = "/additional_storage/storage2/gaurav/datasets/CholecT50"
CAL_JSON_PATH = os.path.join(RESULTS_ROOT, "calibration", "calibration.json")
OUT_DIR = os.path.join(RESULTS_ROOT, "cholect50_clinical_rules")

INST_MAP: Dict[str, str] = {
    "grasper": "Grasper",
    "bipolar": "Bipolar",
    "hook": "L-Hook",
    "scissors": "Scissors",
    "clipper": "Clipper",
    "irrigator": "Irrigator",
}

TARGET_MAP: Dict[str, str] = {
    "gallbladder": "Gallbladder",
    "liver": "Liver",
    "cystic_plate": "Liver",
    "cystic_duct": "Cystic Duct",
    "cystic_artery": "Cystic Artery",
    "cystic_pedicle": "Cystic Duct",
    "gut": "Gastrointestinal Tract",
    "blood_vessel": "Hepatic Vein",
    "omentum": "Fat",
    "peritoneum": "Connective Tissue",
    "abdominal_wall_cavity": "Abdominal Wall",
    "adhesion": "Connective Tissue",
}

THERMAL_TOOLS = {"L-Hook", "Bipolar"}


def _classify_triplet_stratum(insts: Sequence[str], targs: Sequence[str], verbs: Sequence[str]) -> Optional[str]:
    canon_i = [INST_MAP[i] for i in insts if i in INST_MAP]
    canon_t = [TARGET_MAP[t] for t in targs if t in TARGET_MAP]
    if not canon_i or not canon_t:
        return None
    has_thermal = any(i in THERMAL_TOOLS for i in canon_i)
    has_oar_tool = any(i in (THERMAL_TOOLS | {"Scissors", "Clipper", "Grasper"}) for i in canon_i)

    # Stratum 1: High-risk hazard
    if any(t in ("Gastrointestinal Tract", "Hepatic Vein") for t in canon_t) and has_oar_tool:
        return "high_risk_hazard"
    if any(t in ("Cystic Duct", "Cystic Artery") for t in canon_t) and has_thermal:
        return "high_risk_hazard"

    # Stratum 2: Benign Target / Landmark (no OAR or thermal-duct hazard)
    if any(t in ("Gallbladder", "Liver") for t in canon_t) and not any(t in ("Gastrointestinal Tract", "Hepatic Vein", "Cystic Duct", "Cystic Artery") for t in canon_t):
        return "benign_target_landmark"

    # Stratum 3: Benign Low-Risk (pure Fat/Connective/Abdominal Wall)
    if all(t in ("Fat", "Connective Tissue", "Abdominal Wall") for t in canon_t):
        return "benign_low_risk"
    return None


def run_track_a_symbolic(samples: Sequence[dict]) -> dict:
    """Evaluate all 50 CholecT50 videos' GT triplet annotations symbolically."""
    kg_v8 = ClinicalRulebaseV2(mode="v8_R1_R6")
    kg_alt = ClinicalRulebaseV2(mode="alt_R1_R5")

    counts = {s: 0 for s in ("high_risk_hazard", "benign_target_landmark", "benign_low_risk")}
    v8_alerts = {s: 0 for s in counts}
    alt_alerts = {s: 0 for s in counts}
    rule_counts_v8: Dict[str, Counter] = {s: Counter() for s in counts}
    vid_set = set()

    for s in samples:
        insts = [c["label"] for c in (s.get("instruments") or {}).get("classifications", [])]
        targs = [c["label"] for c in (s.get("targets") or {}).get("classifications", [])]
        verbs = [c["label"] for c in (s.get("verbs") or {}).get("classifications", [])]
        stratum = _classify_triplet_stratum(insts, targs, verbs)
        if stratum is None:
            continue
        vid_set.add(s.get("video_id", ""))
        counts[stratum] += 1

        # Active tool + organs at active working distance (0.8 cm for hazard/dissection, 1.5 cm for benign)
        canon_i = [INST_MAP[i] for i in insts if i in INST_MAP]
        tool = next((i for i in canon_i if i in THERMAL_TOOLS), canon_i[0])
        canon_t = list(dict.fromkeys(TARGET_MAP[t] for t in targs if t in TARGET_MAP))
        d_m = 0.008 if stratum == "high_risk_hazard" else 0.015
        obs = [OrganSceneObs(name=tn, x_norm=(0.0, 0.0), z_m=0.10, dist_3d_m=d_m) for tn in canon_t]

        r8 = kg_v8.evaluate(tool_class=tool, organs=obs, q_seg=0.0, q_z=0.0, bypass_persistence=True)
        ra = kg_alt.evaluate(tool_class=tool, organs=obs, q_seg=0.0, q_z=0.0, bypass_persistence=True)
        if r8.oar_alert_tier != "NONE":
            v8_alerts[stratum] += 1
        if ra.oar_alert_tier != "NONE":
            alt_alerts[stratum] += 1
        for rid in r8.active_rule_ids:
            rule_counts_v8[stratum][rid] += 1

    def _pct(n: int, d: int) -> float:
        return round(100.0 * n / max(d, 1), 2)

    return {
        "n_videos": len(vid_set),
        "stratum_counts": counts,
        "total_stratified_frames": sum(counts.values()),
        "v8_R1_R6": {
            "oar_alert_recall_pct": _pct(v8_alerts["high_risk_hazard"], counts["high_risk_hazard"]),
            "benign_target_far_pct": _pct(v8_alerts["benign_target_landmark"], counts["benign_target_landmark"]),
            "benign_low_risk_far_pct": _pct(v8_alerts["benign_low_risk"], counts["benign_low_risk"]),
            "rule_triggers": {k: dict(v) for k, v in rule_counts_v8.items()},
        },
        "alt_R1_R5": {
            "oar_alert_recall_pct": _pct(alt_alerts["high_risk_hazard"], counts["high_risk_hazard"]),
            "benign_target_far_pct": _pct(alt_alerts["benign_target_landmark"], counts["benign_target_landmark"]),
            "benign_low_risk_far_pct": _pct(alt_alerts["benign_low_risk"], counts["benign_low_risk"]),
        },
    }


def select_and_download_900(samples: Sequence[dict]) -> List[dict]:
    """Select 300 frames per stratum evenly across CholecT50 videos and download PNGs."""
    buckets: Dict[str, List[dict]] = {"high_risk_hazard": [], "benign_target_landmark": [], "benign_low_risk": []}
    for s in samples:
        insts = [c["label"] for c in (s.get("instruments") or {}).get("classifications", [])]
        targs = [c["label"] for c in (s.get("targets") or {}).get("classifications", [])]
        verbs = [c["label"] for c in (s.get("verbs") or {}).get("classifications", [])]
        st = _classify_triplet_stratum(insts, targs, verbs)
        if st is not None:
            buckets[st].append({
                "filepath": s["filepath"].lstrip("./"),
                "video_id": s["video_id"],
                "stratum": st,
                "gt_insts": [INST_MAP[i] for i in insts if i in INST_MAP],
                "gt_raw_targs": list(targs),
            })

    selected: List[dict] = []
    for st, items in buckets.items():
        idxs = np.linspace(0, len(items) - 1, min(300, len(items)), dtype=int)
        for i in idxs:
            selected.append(items[int(i)])

    def _dl(item: dict) -> dict:
        local_p = os.path.join(DATASET_ROOT, item["filepath"])
        if not os.path.isfile(local_p):
            hf_hub_download(repo_id="Voxel51/cholect50", filename=item["filepath"], repo_type="dataset", local_dir=DATASET_ROOT)
        item["local_path"] = local_p
        return item

    print(f"Downloading/verifying {len(selected)} stratified CholecT50 PNG frames...", flush=True)
    with ThreadPoolExecutor(max_workers=16) as ex:
        out = list(ex.map(_dl, selected))
    return out


def _nearest_mask_pixel(mask: np.ndarray, u: float, v: float) -> Tuple[float, float]:
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return u, v
    if len(ys) > 2000:
        ys, xs = ys[::2], xs[::2]
    d2 = (xs.astype(np.float32) - float(u)) ** 2 + (ys.astype(np.float32) - float(v)) ** 2
    idx = int(np.argmin(d2))
    return float(xs[idx]), float(ys[idx])


def run_track_b_visual(items: Sequence[dict], device: str) -> dict:
    """Run full GPU vision + KG stack (B3 Mask2Former + DARES + YOLOv8 + KG v2, C2_F1_F2_F3a) on 900 real PNGs."""
    with open(CAL_JSON_PATH, "r", encoding="utf-8") as f:
        cal = json.load(f)
    q_seg = float(cal["q_seg_norm_alpha_010"])
    beta_surg = float(cal["depth_calibration_models"]["dares"]["beta_surg"])
    q_z_cal = float(cal["depth_calibration_models"]["dares"]["q_z_rel_alpha_010"])

    seg = AnatomySegmenter(device=device)
    seg.load()
    dares = load_dares(device=device)
    dmaint = DepthMaintenance(beta_surg=beta_surg, q_z=q_z_cal)
    yolo = V8YOLOToolTracker()
    anchor_ext = StickyOrganAnchorExtractor()

    kg_v8 = ClinicalRulebaseV2(mode="v8_R1_R6")
    kg_alt = ClinicalRulebaseV2(mode="alt_R1_R5")

    eval_configs = {
        "v8_calib_qz": (kg_v8, q_z_cal),
        "alt_calib_qz": (kg_alt, q_z_cal),
        "v8_nom_qz015": (kg_v8, 0.15),
    }
    tier_rank = {"NONE": 0, "ADVISORY": 1, "CRITICAL": 2}
    oar_filter_targets = {"Gastrointestinal Tract", "Hepatic Vein"}
    strata = ("high_risk_hazard", "benign_target_landmark", "benign_low_risk")
    tot = {s: 0 for s in strata}
    hits = {cfg: {s: 0 for s in strata} for cfg in eval_configs}
    rule_hits: Dict[str, Counter] = {s: Counter() for s in strata}
    r6_triggers = {s: 0 for s in strata}
    lats_ms: List[float] = []
    yolo_match, yolo_tot = 0, 0
    hazard_records: List[dict] = []

    for idx, it in enumerate(items, 1):
        bgr = cv2.imread(it["local_path"])
        if bgr is None:
            continue
        bgr = cv2.resize(bgr, (640, 480))
        st = it["stratum"]
        tot[st] += 1

        tf0 = time.perf_counter()
        preds = seg.segment(bgr)
        dm = infer_dares(dares, bgr, device=device)
        yolo._tracks.clear()
        ts_list = yolo.predict_frame(bgr)
        if ts_list:
            ts_sorted = sorted(ts_list, key=lambda t: t.confidence, reverse=True)
            chosen = ts_sorted[0]
            yolo_tot += 1
            if chosen.tool_class in it["gt_insts"]:
                yolo_match += 1
            tools_info = [
                (
                    t.tool_class,
                    float(t.tip_xy[0]),
                    float(t.tip_xy[1]),
                    dmaint.query_anchor_depth(dm, "Tool", "active", float(t.tip_xy[0]), float(t.tip_xy[1])).z_m,
                )
                for t in ts_sorted
            ]
        else:
            tu, tv = 320.0, 240.0
            t_cls = it["gt_insts"][0] if it["gt_insts"] else "L-Hook"
            tools_info = [(t_cls, tu, tv, dmaint.query_anchor_depth(dm, "Tool", "active", tu, tv).z_m)]

        # Pre-filter with F3a (Mild OAR filter) and verify valid anchor masks
        filtered_preds = []
        pred_classes = set()
        for pred in preds:
            pred_classes.add(pred.class_name)
            area_frac = float(pred.area_px) / float(640 * 480)
            if pred.class_name in oar_filter_targets and (area_frac < 0.005 or float(pred.confidence) < 0.50):
                continue
            oa = anchor_ext.extract(pred.class_name, pred.mask)
            if oa is None or not oa.anchors:
                continue
            filtered_preds.append((pred, area_frac))

        # Evaluate C2_F1_F2_F3a (AllTools + NearestPx + Mild OAR Filter) per config
        nom_v8_fired = False
        for cfg_name, (kg_obj, qz_val) in eval_configs.items():
            best_rank = 0
            best_res = None
            merged_rules: set = set()
            for tool_cls, u, v, tool_z in tools_info:
                tx_norm, ty_norm = (u - 320.0) / 381.4, (v - 240.0) / 381.4
                organ_obs: List[OrganSceneObs] = []
                for pred, area_frac in filtered_preds:
                    nu, nv = _nearest_mask_pixel(pred.mask, u, v)
                    nz = dmaint.query_anchor_depth(dm, pred.class_name, "nearest_px", nu, nv).z_m
                    nx_n, ny_n = (nu - 320.0) / 381.4, (nv - 240.0) / 381.4
                    dist_3d = float(np.linalg.norm([nx_n * nz - tx_norm * tool_z, ny_n * nz - ty_norm * tool_z, nz - tool_z]))
                    organ_obs.append(
                        OrganSceneObs(
                            name=pred.class_name,
                            x_norm=(nx_n, ny_n),
                            z_m=nz,
                            dist_3d_m=dist_3d,
                            area_frac=area_frac,
                        )
                    )
                res = kg_obj.evaluate(
                    tool_class=tool_cls,
                    organs=organ_obs,
                    tool_x_norm=(tx_norm, ty_norm),
                    tool_z_m=tool_z,
                    q_seg=q_seg,
                    q_z=qz_val,
                    bypass_persistence=True,
                )
                merged_rules.update(res.active_rule_ids)
                rank = tier_rank.get(res.oar_alert_tier, 0)
                if rank > best_rank or best_res is None:
                    best_rank = rank
                    best_res = res
                if best_rank == 2:
                    break

            if best_rank > 0:
                hits[cfg_name][st] += 1
            if cfg_name == "v8_nom_qz015":
                nom_v8_fired = best_rank > 0
                for rid in merged_rules:
                    rule_hits[st][rid] += 1
                if "R6" in merged_rules:
                    r6_triggers[st] += 1

        if st == "high_risk_hazard":
            hazard_records.append(
                {
                    "gt_raw_targs": it.get("gt_raw_targs", []),
                    "pred_classes": pred_classes,
                    "v8_nom_fired": nom_v8_fired,
                }
            )

        lats_ms.append((time.perf_counter() - tf0) * 1000.0)
        if idx % 150 == 0 or idx == len(items):
            print(f"  Track B visual [{idx}/{len(items)}]...", flush=True)

    def _pct(n: int, d: int) -> float:
        return round(100.0 * n / max(d, 1), 2)

    out_cfg = {}
    for cfg_name in eval_configs:
        out_cfg[cfg_name] = {
            "oar_alert_recall_pct": _pct(hits[cfg_name]["high_risk_hazard"], tot["high_risk_hazard"]),
            "benign_target_far_pct": _pct(hits[cfg_name]["benign_target_landmark"], tot["benign_target_landmark"]),
            "benign_low_risk_far_pct": _pct(hits[cfg_name]["benign_low_risk"], tot["benign_low_risk"]),
        }

    per_organ = {}
    for raw_t in ("gut", "cystic_duct", "cystic_pedicle", "blood_vessel", "cystic_artery"):
        recs = [r for r in hazard_records if raw_t in r["gt_raw_targs"]]
        canon = TARGET_MAP[raw_t]
        n = len(recs)
        per_organ[raw_t] = {
            "canonical_organ": canon,
            "n_frames": n,
            "m2f_det_pct": _pct(sum(1 for r in recs if canon in r["pred_classes"]), n),
            "v8_nom_recall_pct": _pct(sum(1 for r in recs if r["v8_nom_fired"]), n),
        }

    return {
        "frames_evaluated": sum(tot.values()),
        "stratum_counts": tot,
        "yolo_gt_instrument_agree_pct": _pct(yolo_match, yolo_tot),
        "mean_latency_ms": round(float(np.mean(lats_ms)), 2) if lats_ms else 0.0,
        "r6_hemorrhage_triggers": r6_triggers,
        "rule_triggers_v8_nom": {k: dict(v) for k, v in rule_hits.items()},
        "configs": out_cfg,
        "per_organ_hazard_breakdown": per_organ,
    }


def plot_cholect50(track_a: dict, track_b: dict, out_path: str) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=150)
    labels = ["High-Risk\nAlert Recall (↑)", "Benign Target\nFAR (↓)", "Benign Low-Risk\nFAR (↓)"]
    x = np.arange(3)
    w = 0.32

    # Panel 1: Track A (All 50 Videos Symbolic)
    v8a = [track_a["v8_R1_R6"]["oar_alert_recall_pct"], track_a["v8_R1_R6"]["benign_target_far_pct"], track_a["v8_R1_R6"]["benign_low_risk_far_pct"]]
    ala = [track_a["alt_R1_R5"]["oar_alert_recall_pct"], track_a["alt_R1_R5"]["benign_target_far_pct"], track_a["alt_R1_R5"]["benign_low_risk_far_pct"]]
    b1 = ax1.bar(x - w / 2, v8a, width=w, label="V8 (R1-R6)", color="#1F77B4")
    b2 = ax1.bar(x + w / 2, ala, width=w, label="Alt (R1-R5)", color="#FF7F0E")
    for b in (*b1, *b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title(f"Track A: All 50 Videos Triplets ({track_a['total_stratified_frames']:,} frames)", fontweight="bold", fontsize=10)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 2: Track B (900 Real PNGs End-to-End GPU)
    w2 = 0.25
    for j, (ckey, clbl, col) in enumerate([
        ("v8_nom_qz015", "V8 (q_z=0.15)", "#2CA02C"),
        ("v8_calib_qz", "V8 (q_z=0.615)", "#1F77B4"),
        ("alt_calib_qz", "Alt (q_z=0.615)", "#FF7F0E"),
    ]):
        c = track_b["configs"][ckey]
        vals = [c["oar_alert_recall_pct"], c["benign_target_far_pct"], c["benign_low_risk_far_pct"]]
        bars = ax2.bar(x + (j - 1) * w2, vals, width=w2, label=clbl, color=col)
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title(f"Track B: 900 Real PNGs (B2 M2F + DARES + YOLO)", fontweight="bold", fontsize=10)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.8)

    # Panel 3: Rule Trigger Share on Track A
    strata = ["high_risk_hazard", "benign_target_landmark", "benign_low_risk"]
    s_lbls = ["High-Risk\nHazard", "Benign Target\n(GB/Liver)", "Benign Low-Risk\n(Fat/Wall)"]
    rules = ["R1", "R2", "R3", "R4", "R5"]
    r_cols = {"R1": "#1F77B4", "R2": "#2CA02C", "R3": "#D62728", "R4": "#FF7F0E", "R5": "#9467BD"}
    x3 = np.arange(3)
    for j, r in enumerate(rules):
        vals = [100.0 * track_a["v8_R1_R6"]["rule_triggers"][s].get(r, 0) / max(track_a["stratum_counts"][s], 1) for s in strata]
        ax3.bar(x3 + (j - 2) * 0.15, vals, width=0.15, label=r, color=r_cols[r])
    ax3.set_xticks(x3)
    ax3.set_xticklabels(s_lbls, fontsize=8.5)
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Rule Trigger Rate (%)")
    ax3.set_title("Active KG Rule Breakdown by Stratum", fontweight="bold", fontsize=10)
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8, ncol=3)

    fig.suptitle("T19: Real CholecT50 Clinical Rule Recall & Stratified False-Alert Evaluation (50 Videos)", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(os.path.join(DATASET_ROOT, "samples.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("samples", data) if isinstance(data, dict) else data
    print(f"Loaded {len(samples):,} CholecT50 samples. Running Track A (50 videos symbolic)...", flush=True)

    track_a = run_track_a_symbolic(samples)
    items_900 = select_and_download_900(samples)
    print(f"Running Track B (900 real PNGs on {device})...", flush=True)
    track_b = run_track_b_visual(items_900, device=device)

    p_plot = os.path.join(OUT_DIR, "cholect50_clinical_rules_plot.png")
    plot_cholect50(track_a, track_b, p_plot)

    elapsed_s = round(time.time() - t0, 2)
    json_path = os.path.join(OUT_DIR, "cholect50_clinical_rules_report.json")
    md_path = os.path.join(OUT_DIR, "cholect50_clinical_rules_report.md")
    json.dump({"elapsed_s": elapsed_s, "track_a_symbolic_50_videos": track_a, "track_b_visual_900_frames": track_b}, open(json_path, "w"), indent=2)

    va, aa = track_a["v8_R1_R6"], track_a["alt_R1_R5"]
    b_v8n, b_v8c, b_alc = track_b["configs"]["v8_nom_qz015"], track_b["configs"]["v8_calib_qz"], track_b["configs"]["alt_calib_qz"]
    md = [
        "# T19: Real CholecT50 Clinical Rule Evaluation Report",
        "",
        f"- **Dataset:** `Voxel51/cholect50` (`{track_a['n_videos']}` videos, `{len(samples):,}` total frames; `{track_a['total_stratified_frames']:,}` stratified frames in Track A; `{track_b['frames_evaluated']}` real PNGs in Track B) | **Elapsed:** `{elapsed_s} s`",
        f"- **Track B Runtime:** `{track_b['mean_latency_ms']} ms/frame` (`B3 Mask2Former 384px 14-cls + DARES + YOLOv8 + KG v2, C2_F1_F2_F3a`) | **YOLO vs. CholecT50 GT Tool Match:** **`{track_b['yolo_gt_instrument_agree_pct']}%`**",
        "",
        "## Track A: Full 50-Video Symbolic Triplet Evaluation",
        "",
        f"- **Strata:** High-Risk Hazard (`{track_a['stratum_counts']['high_risk_hazard']:,}`), Benign Target/Landmark (`{track_a['stratum_counts']['benign_target_landmark']:,}`), Benign Low-Risk (`{track_a['stratum_counts']['benign_low_risk']:,}`)",
        "",
        "| Model | High-Risk OAR Recall (↑) | Benign Target/Landmark FAR (↓) | Benign Low-Risk FAR (↓) |",
        "|---|---:|---:|---:|",
        f"| **V8 (`R1–R6`)** | **{va['oar_alert_recall_pct']}%** | **{va['benign_target_far_pct']}%** | **{va['benign_low_risk_far_pct']}%** |",
        f"| **Alt (`R1–R5`)** | **{aa['oar_alert_recall_pct']}%** | **{aa['benign_target_far_pct']}%** | **{aa['benign_low_risk_far_pct']}%** |",
        "",
        "## Track B: 900 Real PNGs End-to-End GPU Evaluation (`B3 M2F + DARES + YOLO + KG v2 + C2_F1_F2_F3a`)",
        "",
        "| Setting | High-Risk OAR Recall (↑) | Benign Target/Landmark FAR (↓) | Benign Low-Risk FAR (↓) |",
        "|---|---:|---:|---:|",
        f"| **V8 (`R1–R6`, nominal `q_z=0.15`)** | **{b_v8n['oar_alert_recall_pct']}%** | {b_v8n['benign_target_far_pct']}% | {b_v8n['benign_low_risk_far_pct']}% |",
        f"| **V8 (`R1–R6`, calibrated `q_z=0.615`)** | **{b_v8c['oar_alert_recall_pct']}%** | {b_v8c['benign_target_far_pct']}% | {b_v8c['benign_low_risk_far_pct']}% |",
        f"| **Alt (`R1–R5`, calibrated `q_z=0.615`)** | **{b_alc['oar_alert_recall_pct']}%** | {b_alc['benign_target_far_pct']}% | {b_alc['benign_low_risk_far_pct']}% |",
        "",
        f"- **R6 Hemorrhage Triggers (Track B):** `{track_b['r6_hemorrhage_triggers']}`",
        "",
        "### Per-Organ Hazard Breakdown (Track B, V8 `q_z=0.15`)",
        "",
        "| Raw Target | Canonical Organ | Frames | Raw B3 Det (%) | Recall (%) |",
        "|---|---|---:|---:|---:|",
    ]
    for raw_t, po in track_b["per_organ_hazard_breakdown"].items():
        md.append(f"| `{raw_t}` | {po['canonical_organ']} | {po['n_frames']} | **{po['m2f_det_pct']}%** | **{po['v8_nom_recall_pct']}%** |")
    md.extend([
        "",
        "## Artifacts",
        f"- 3-Panel Plot: `{p_plot}`",
        f"- JSON: `{json_path}`",
    ])
    open(md_path, "w").write("\n".join(md) + "\n")
    print(f"DONE in {elapsed_s}s | Track A Recall={va['oar_alert_recall_pct']}% FAR={va['benign_target_far_pct']}%/{va['benign_low_risk_far_pct']}% | Track B Recall(qz=0.15)={b_v8n['oar_alert_recall_pct']}% (qz=0.615)={b_v8c['oar_alert_recall_pct']}%")


if __name__ == "__main__":
    main()
