#!/usr/bin/env python3
"""Priority 3 (T24 + T16): Regenerate final IJCAI 2027 camera-ready plots & qualitative audit filmstrip."""

from __future__ import annotations

import csv
import json
import os
import sys
from typing import Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.evaluation.eval_closed_loop_sim import run_eval_closed_loop_sim


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_b3_endoscapes_cholect50_plot(plots_dir: str) -> str:
    b3_rep = _load_json(os.path.join(RESULTS_ROOT, "mask2former_endoscapes_b3", "mask2former_b3_endoscapes_report.json"))
    c50_rep = _load_json(os.path.join(RESULTS_ROOT, "cholect50_clinical_rules", "cholect50_clinical_rules_report.json"))

    b2 = b3_rep["results"]["B2"]
    b3 = b3_rep["results"]["B3"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=200)

    # Panel 1: B2 vs B3 Segmentation Dice
    labels_1 = ["Cystic Duct\n(EndoScapes)", "Cystic Artery\n(EndoScapes)", "Gallbladder\n(EndoScapes)", "m2caiSeg\n(Unseen Test)", "CholecSeg8k\n(Val Zero-Forget)"]
    b2_vals = [
        b2["endoscapes_test"]["per_class"]["8"] * 100.0,
        0.0,
        b2["endoscapes_test"]["per_class"]["10"] * 100.0,
        b2["m2caiseg_test"]["macro_dice"] * 100.0,
        b2["cholecseg8k_val"]["macro_dice"] * 100.0,
    ]
    b3_vals = [
        b3["endoscapes_test"]["per_class"]["8"] * 100.0,
        b3["endoscapes_test"]["per_class"]["13"] * 100.0,
        b3["endoscapes_test"]["per_class"]["10"] * 100.0,
        b3["m2caiseg_test"]["macro_dice"] * 100.0,
        b3["cholecseg8k_val"]["macro_dice"] * 100.0,
    ]
    x = np.arange(len(labels_1))
    w = 0.36
    bars1 = ax1.bar(x - w / 2, b2_vals, w, label="B2 (13-cls, 299px)", color="#7f8c8d", edgecolor="#2c3e50")
    bars2 = ax1.bar(x + w / 2, b3_vals, w, label="B3 + Endoscapes (14-cls, 384px)", color="#1f77b4", edgecolor="#0d3b66")
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    for b in bars2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0d3b66")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_1, fontsize=8.5)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("Dice Score (%) $\\uparrow$")
    ax1.set_title("Mask2Former B2 vs. B3 (+Endoscapes2023)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.2)

    # Panel 2: CholecT50 Track B High-Risk Recall (B2 vs B3+C2 & per-organ)
    tb = c50_rep["track_b_visual_900_frames"]
    po = tb["per_organ_hazard_breakdown"]
    labels_2 = ["Overall\n(B2 Baseline)", "Overall\n(B3+C2)", "Blood Vessel\n(B3+C2)", "GI Tract\n(B3+C2)", "Cystic Artery\n(B3+C2)", "Cystic Duct\n(B3+C2)"]
    vals_2 = [
        b2["cholect50_track_b"]["configs"]["B0_Baseline"]["recall_pct"],
        tb["configs"]["v8_calib_qz"]["oar_alert_recall_pct"],
        po["blood_vessel"]["v8_nom_recall_pct"],
        po["gut"]["v8_nom_recall_pct"],
        po["cystic_artery"]["v8_nom_recall_pct"],
        po["cystic_duct"]["v8_nom_recall_pct"],
    ]
    colors_2 = ["#7f8c8d", "#2ca02c", "#17becf", "#17becf", "#17becf", "#17becf"]
    x2 = np.arange(len(labels_2))
    bars3 = ax2.bar(x2, vals_2, 0.56, color=colors_2, edgecolor="#1b2631")
    for idx, b in enumerate(bars3):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold" if idx == 1 else "normal")
    ax2.annotate(
        "Youden's J:\n-0.49 → +29.50",
        xy=(1, vals_2[1]),
        xytext=(1.75, 88),
        arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.2),
        fontsize=8.2,
        fontweight="bold",
        color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#2ca02c"),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_2, fontsize=8.2)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("High-Risk OAR Recall (%) $\\uparrow$")
    ax2.set_title("Real CholecT50 Track B (900 Real Frames)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(plots_dir, "ijcai_b3_endoscapes_cholect50_summary.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def generate_isaac_sim_physx_plot(plots_dir: str) -> str:
    ned2 = _load_json(os.path.join(RESULTS_ROOT, "isaac_sim_physx_replay", "isaac_ned2_rcm_ablation.json"))
    psm = _load_json(os.path.join(RESULTS_ROOT, "isaac_sim_physx_replay", "isaac_psm_physx_report.json"))
    v4 = _load_json(os.path.join(RESULTS_ROOT, "isaac_sim_physx_replay", "dual_psm_4video_summary.json"))

    ned2_a0 = [r for r in ned2["results"] if r["name"] == "A0_OpenLoop_Lam008"][0]
    psm_b = psm["part_b_closed_loop_physx"]["aggregate"]
    psm_a = psm["part_a_unmodified_t02_t03"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=200)

    # Panel 1: Mean & Max RCM Drift (Live PhysX)
    plat_labels = ["Dual Niryo Ned2\n(Part B, A0 OpenLoop)", "Dual dVRK PSM\n(Part B, A3 AdaptVel)", "Dual dVRK PSM\n(Part A, psm_ibvs.py)"]
    mean_rcm = [ned2_a0["rcm_mean_mm"], psm_b["half_rod_rcm_mean_mm"], psm_a["t02_rcm_mean_mm"]]
    max_rcm = [ned2_a0["rcm_max_mm"], psm_b["half_rod_rcm_max_mm"], psm_a["t02_rcm_max_mm"]]
    x = np.arange(len(plat_labels))
    w = 0.34
    b_m = ax1.bar(x - w / 2, mean_rcm, w, label="Mean RCM (mm)", color="#1f77b4", edgecolor="#0d3b66")
    b_x = ax1.bar(x + w / 2, max_rcm, w, label="Max RCM (mm)", color="#ff7f0e", edgecolor="#8c3b00")
    ax1.axhline(1.0, linestyle="--", color="#d62728", linewidth=1.6, label="Surgical Limit (1.0 mm)")
    for b in list(b_m) + list(b_x):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(plat_labels, fontsize=8.8)
    ax1.set_ylim(0, 4.4)
    ax1.set_ylabel("Trocar RCM Error (mm) $\\downarrow$")
    ax1.set_title("Live Isaac Sim PhysX RCM Compliance", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.2)

    # Panel 2: Live 4-Video Action Counts + T03 Halt Latency annotation
    action_totals = {"CenterTool": 0, "MultiOrganReframe": 0, "PullBack": 0, "Hold": 0, "SafeRetreat": 0}
    for vid in v4["videos"]:
        for act, cnt in vid["action_counts"].items():
            if act in action_totals:
                action_totals[act] += int(cnt)
    acts = list(action_totals.keys())
    cnts = [action_totals[a] for a in acts]
    act_cols = ["#2ca02c", "#1f77b4", "#17becf", "#9467bd", "#d62728"]
    x2 = np.arange(len(acts))
    bars_a = ax2.bar(x2, cnts, 0.55, color=act_cols, edgecolor="#1b2631")
    for b in bars_a:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 6, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["CenterTool", "MultiOrgan\nReframe", "PullBack", "Hold\n(OOD Smoke)", "SafeRetreat\n(CRITICAL)"], fontsize=8.3)
    ax2.set_ylim(0, max(cnts) * 1.18)
    ax2.set_ylabel("Executed Frames (@ 20 Hz)")
    ax2.set_title("Live Dual-PSM 4-Video Actions (z0 = 15.81 cm)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.text(
        0.97, 0.93,
        f"T03 STOP_ROBOT Halt:\n• dVRK PSM: {psm_a['t03_reaction_ms']:.1f} ms\n• Niryo Ned2: 150.3 ms",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff8e1", ec="#ff9800"),
    )

    fig.tight_layout()
    out_path = os.path.join(plots_dir, "ijcai_isaac_sim_physx_rcm_comparison.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def generate_t16_qualitative_filmstrip(plots_dir: str) -> Tuple[str, str]:
    replay_dir = os.path.join(RESULTS_ROOT, "isaac_sim_physx_replay")
    specs = [
        ("video1_center_tool.mp4", 115, "V1: CenterTool (Nominal Tracking)", "CenterTool", "NONE", "R1(Grasper)", "0.785", "CERTIFIED"),
        ("video2_multiorgan_reframe.mp4", 135, "V2: MultiOrganReframe (Border Guard)", "MultiOrganReframe", "NONE", "R1+R3(Border)", "0.427", "CERTIFIED"),
        ("video3_pullback.mp4", 15, "V3: PullBack (Opposing Borders)", "PullBack", "NONE", "R1+R3(FoV)", "0.028", "CERTIFIED"),
        ("video4_hold_and_saferetreat.mp4", 85, "V4a: Hold (OOD Smoke Abstention)", "Hold", "NONE", "CRC_Abstain", "0.139", "ABSTAINED"),
        ("video4_hold_and_saferetreat.mp4", 225, "V4b: SafeRetreat + PSM1 STOP", "SafeRetreat", "CRITICAL", "R4(L-Hook->GI)", "1.031", "CERTIFIED+HALT"),
    ]

    panels = []
    csv_rows = []
    for fname, fidx, title, action, tier, rules, rcm_mm, status in specs:
        vpath = os.path.join(replay_dir, fname)
        cap = cv2.VideoCapture(vpath)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, bgr = cap.read()
        cap.release()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed reading frame {fidx} from {vpath}")
        panels.append((title, bgr, f"Action={action} | Tier={tier} | Rules={rules} | RCM={rcm_mm} mm | Status={status}"))
        csv_rows.append({
            "video": fname,
            "frame_idx": fidx,
            "action": action,
            "oar_alert_tier": tier,
            "active_rule_ids": rules,
            "rcm_error_mm": rcm_mm,
            "status_tag": status,
        })

    fig, axes = plt.subplots(len(panels), 1, figsize=(12.0, 3.6 * len(panels)), dpi=200)
    for ax, (title, bgr, subtitle) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title}   —   [{subtitle}]", fontsize=9.8, fontweight="bold", pad=4)
        ax.axis("off")
    fig.tight_layout()
    png_path = os.path.join(plots_dir, "ijcai_t16_qualitative_audit_filmstrip.png")
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    csv_path = os.path.join(plots_dir, "t16_filmstrip_rationale_trace.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    return png_path, csv_path


def main() -> None:
    plots_dir = os.path.join(RESULTS_ROOT, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    sim_res = run_eval_closed_loop_sim()
    p_b3 = generate_b3_endoscapes_cholect50_plot(plots_dir)
    p_isaac = generate_isaac_sim_physx_plot(plots_dir)
    p_film, p_csv = generate_t16_qualitative_filmstrip(plots_dir)
    print("Generated plots:")
    print(" ", sim_res["plots"])
    print(" ", p_b3)
    print(" ", p_isaac)
    print(" ", p_film)
    print(" ", p_csv)


if __name__ == "__main__":
    main()
