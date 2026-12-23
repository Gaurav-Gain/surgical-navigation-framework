#!/usr/bin/env python3
"""Exhaustive 462-Case Cartesian & 5-Part Verification of Clinical KG v2 (2-Tier Escalation).

Tests `ClinicalRulebaseV2` against an independent SAGES / Strasberg CVS clinical oracle:
  1. 462 Cartesian cases: 11 organs x 7 tools x 3 distances (0.008m CRIT, 0.018m ADV, 0.050m SAFE) x 2 occlusion states.
  2. 28 Hemorrhage (R6) cases: Blood (area 0.03 vs 0.10) x 7 tools x 2 modes (v8_R1_R6 vs alt_R1_R5).
  3. Alias canonicalization across `clinical_kg.json` + CholecSeg8k / m2caiSeg / CholecTrack20 names.
  4. Distance & uncertainty monotonicity across all 77 (organ, tool) pairs.
  5. Temporal persistence (0.5s) & refractory cooldown (2.0s) governance.

Also exports a 1-page Surgeon Review & Sign-Off Risk Matrix (`11 Organs x 7 Tools`)
and a side-by-side heatmap under `/additional_storage/storage2/gaurav/ijcai2027_results/clinical_kg_verification/`.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.clinical_kg.clinical_kg_v2 import (
    ClinicalRulebaseV2,
    DEFAULT_V1_KG_PATH,
    ORGAN_ROLES_V2,
    OrganSceneObs,
)

OUT_DIR = os.path.join(RESULTS_ROOT, "clinical_kg_verification")

ORGANS: List[str] = [
    "Gallbladder",
    "Liver",
    "Cystic Duct",
    "Cystic Artery",
    "Gastrointestinal Tract",
    "Hepatic Vein",
    "Blood",
    "Liver Ligament",
    "Fat",
    "Connective Tissue",
    "Abdominal Wall",
]

TOOLS: List[str] = [
    "L-Hook",
    "Bipolar",
    "Scissors",
    "Clipper",
    "Grasper",
    "Irrigator",
    "Specimen Bag",
]

TIER_RANK: Dict[str, int] = {"NONE": 0, "ADVISORY": 1, "CRITICAL": 2}


def clinical_oracle(
    organ: str,
    tool: str,
    dist_m: float,
    occluded: bool,
    blood_high: bool = False,
    mode: str = "v8_R1_R6",
) -> dict:
    """Independent SAGES / Strasberg CVS 2-tier per-organ escalation oracle."""
    if organ in ("Gallbladder", "Liver", "Cystic Duct", "Cystic Artery", "Gastrointestinal Tract", "Hepatic Vein"):
        framing = "protected"
        base_rules = ["R1"]
    elif organ == "Liver Ligament":
        framing = "soft"
        base_rules = []
    elif organ in ("Fat", "Connective Tissue", "Abdominal Wall"):
        framing = "allow_crop"
        base_rules = ["R2"]
    else:  # Blood
        framing = "hazard_cue"
        base_rules = []

    expect_min_dist = organ in ("Gastrointestinal Tract", "Hepatic Vein")
    tier = "NONE"
    rules = list(base_rules)
    border = 0.075

    if organ in ("Gastrointestinal Tract", "Hepatic Vein"):
        if tool in ("L-Hook", "Bipolar"):
            if dist_m < 0.015:
                tier = "CRITICAL"
                rules.append("R3")
            elif dist_m < 0.025:
                tier = "ADVISORY"
                rules.append("R3")
        elif tool in ("Scissors", "Clipper", "Grasper"):
            if dist_m < 0.010:
                tier = "CRITICAL"
                rules.append("R5")
            elif dist_m < 0.025:
                tier = "ADVISORY"
                rules.append("R5")
    elif organ in ("Cystic Duct", "Cystic Artery"):
        if tool in ("L-Hook", "Bipolar"):
            if dist_m < 0.010:
                tier = "CRITICAL"
                rules.append("R4")
            elif dist_m < 0.020:
                tier = "ADVISORY"
                rules.append("R4")
        elif tool in ("Scissors", "Clipper") and occluded and dist_m < 0.015:
            tier = "ADVISORY"
            rules.append("R4")

    if mode == "v8_R1_R6" and organ == "Blood" and blood_high:
        rules.append("R6")
        border = 0.10
        if TIER_RANK[tier] < TIER_RANK["ADVISORY"]:
            tier = "ADVISORY"

    return {
        "framing": framing,
        "tier": tier,
        "rules": sorted(rules),
        "expect_min_dist": expect_min_dist,
        "border": border,
    }


def _actual_framing(res, organ: str) -> str:
    if organ in res.protected_organs:
        return "protected"
    if organ in res.soft_organs:
        return "soft"
    if organ in res.allow_crop_organs:
        return "allow_crop"
    return "hazard_cue"


def plot_risk_matrix(out_path: str) -> None:
    kg = ClinicalRulebaseV2(mode="v8_R1_R6")
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.0), dpi=150, sharey=True)
    cmap = matplotlib.colors.ListedColormap(["#E8F5E9", "#FFF8E1", "#FFEBEE"])
    txt_colors = {0: "#1B5E20", 1: "#E65100", 2: "#B71C1C"}
    tier_lbl = {"NONE": "SAFE", "ADVISORY": "ADVISORY", "CRITICAL": "CRITICAL"}

    for ax, dist_m, title in [
        (axes[0], 0.018, "Advisory Zone (d_conf = 1.8 cm, Clear View)"),
        (axes[1], 0.008, "Critical Zone (d_conf = 0.8 cm, Clear View)"),
    ]:
        mat = np.zeros((len(ORGANS), len(TOOLS)), dtype=int)
        cell_txt: List[List[str]] = []
        for i, org in enumerate(ORGANS):
            row_txt = []
            for j, tl in enumerate(TOOLS):
                area = 0.10 if org == "Blood" else 0.05
                res = kg.evaluate(
                    tool_class=tl,
                    organs=[OrganSceneObs(name=org, x_norm=(0.0, 0.0), z_m=0.10, dist_3d_m=dist_m, area_frac=area, is_occluded=False)],
                    q_seg=0.0,
                    q_z=0.0,
                    bypass_persistence=True,
                )
                r = TIER_RANK[res.oar_alert_tier]
                mat[i, j] = r
                rule_str = ",".join(res.active_rule_ids) if res.active_rule_ids else "-"
                lbl = "ADV (R6 >6%)" if (org == "Blood" and res.oar_alert_tier == "ADVISORY") else tier_lbl[res.oar_alert_tier]
                row_txt.append(f"{lbl}\n[{rule_str}]")
            cell_txt.append(row_txt)

        ax.imshow(mat, cmap=cmap, vmin=0, vmax=2, aspect="auto")
        ax.set_xticks(range(len(TOOLS)))
        ax.set_xticklabels(TOOLS, rotation=22, ha="right", fontsize=9, fontweight="bold")
        ax.set_yticks(range(len(ORGANS)))
        ax.set_yticklabels([f"{o}\n({ORGAN_ROLES_V2[o][0]})" for o in ORGANS], fontsize=8.2)
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xticks(np.arange(-0.5, len(TOOLS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ORGANS), 1), minor=True)
        ax.grid(which="minor", color="#BDBDBD", linestyle="-", linewidth=0.7)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(len(ORGANS)):
            for j in range(len(TOOLS)):
                ax.text(j, i, cell_txt[i][j], ha="center", va="center", fontsize=7.0, fontweight="bold", color=txt_colors[mat[i, j]])

    fig.suptitle("Clinical KG v2 Two-Tier Escalation Risk Matrix (11 Organs x 7 Tools) — Surgeon Sign-Off Reference", fontweight="bold", fontsize=12.0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    kg_v8 = ClinicalRulebaseV2(mode="v8_R1_R6")
    kg_alt = ClinicalRulebaseV2(mode="alt_R1_R5")

    # 1. Exhaustive 462 Cartesian cases (11 organs x 7 tools x 3 distances x 2 occlusions)
    rows_462: List[dict] = []
    mismatches_462: List[dict] = []
    for cid, (org, tl, dist_m, occl) in enumerate(itertools.product(ORGANS, TOOLS, (0.008, 0.018, 0.050), (False, True)), 1):
        exp = clinical_oracle(org, tl, dist_m=dist_m, occluded=occl, blood_high=False, mode="v8_R1_R6")
        res = kg_v8.evaluate(
            tool_class=tl,
            organs=[OrganSceneObs(name=org, x_norm=(0.0, 0.0), z_m=0.10, dist_3d_m=dist_m, area_frac=0.05, is_occluded=occl)],
            q_seg=0.0,
            q_z=0.0,
            bypass_persistence=True,
        )
        act_framing = _actual_framing(res, org)
        act_rules = sorted(res.active_rule_ids)
        disjoint_ok = (set(res.protected_organs).isdisjoint(res.allow_crop_organs) and set(res.protected_organs).isdisjoint(res.soft_organs))
        min_dist_ok = (res.min_conformal_dist_m is not None) == exp["expect_min_dist"]
        passed = (
            res.oar_alert_tier == exp["tier"]
            and act_rules == exp["rules"]
            and act_framing == exp["framing"]
            and abs(res.safe_border_frac - exp["border"]) < 1e-6
            and disjoint_ok
            and min_dist_ok
        )
        row = {
            "case_id": cid,
            "organ": org,
            "tool": tl,
            "dist_m": dist_m,
            "occluded": occl,
            "expected_tier": exp["tier"],
            "actual_tier": res.oar_alert_tier,
            "expected_rules": "+".join(exp["rules"]) or "NONE",
            "actual_rules": "+".join(act_rules) or "NONE",
            "expected_framing": exp["framing"],
            "actual_framing": act_framing,
            "min_dist_ok": min_dist_ok,
            "disjoint_ok": disjoint_ok,
            "status": "PASS" if passed else "FAIL",
        }
        rows_462.append(row)
        if not passed:
            mismatches_462.append(row)

    # 2. Hemorrhage R6 checks (28 cases)
    r6_pass, r6_total = 0, 0
    for mode, kg in (("v8_R1_R6", kg_v8), ("alt_R1_R5", kg_alt)):
        for tl in TOOLS:
            for b_area in (0.03, 0.10):
                r6_total += 1
                exp = clinical_oracle("Blood", tl, dist_m=0.02, occluded=False, blood_high=(b_area > 0.06), mode=mode)
                res = kg.evaluate(
                    tool_class=tl,
                    organs=[OrganSceneObs(name="Blood", x_norm=(0.0, 0.0), z_m=0.10, dist_3d_m=0.02, area_frac=b_area)],
                    q_seg=0.0,
                    q_z=0.0,
                    bypass_persistence=True,
                )
                if res.oar_alert_tier == exp["tier"] and sorted(res.active_rule_ids) == exp["rules"] and abs(res.safe_border_frac - exp["border"]) < 1e-6:
                    r6_pass += 1

    # 3. Alias canonicalization checks
    alias_checks: List[Tuple[str, str]] = []
    if os.path.isfile(DEFAULT_V1_KG_PATH):
        raw_kg = json.load(open(DEFAULT_V1_KG_PATH, "r", encoding="utf-8"))
        for k, v in raw_kg.get("class_mappings", {}).get("aliases", {}).items():
            alias_checks.append((k, v))
    alias_checks.extend([("gi tract", "Gastrointestinal Tract"), ("hook", "L-Hook"), ("bipolar", "Bipolar"), ("clipper", "Clipper"), ("liver", "Liver")])
    alias_pass = sum(1 for k, v in alias_checks if kg_v8.canonicalize(k) == v)

    # 4. Monotonicity checks (distance & uncertainty across all 77 pairs)
    mono_pass, mono_total = 0, 0
    for org, tl in itertools.product(ORGANS, TOOLS):
        mono_total += 1
        d_tiers = [
            TIER_RANK[kg_v8.evaluate(tl, [OrganSceneObs(org, (0.0, 0.0), 0.10, d)], q_seg=0.0, q_z=0.0, bypass_persistence=True).oar_alert_tier]
            for d in (0.005, 0.012, 0.018, 0.030, 0.080)
        ]
        u_tiers = [
            TIER_RANK[kg_v8.evaluate(tl, [OrganSceneObs(org, (0.0, 0.0), 0.10, 0.04)], q_seg=qs, q_z=qz, bypass_persistence=True).oar_alert_tier]
            for qs, qz in ((0.0, 0.0), (0.05, 0.15), (0.18, 0.61))
        ]
        if d_tiers == sorted(d_tiers, reverse=True) and u_tiers == sorted(u_tiers):
            mono_pass += 1

    # 5. Temporal persistence (0.5s) & cooldown (2.0s)
    kg_t = ClinicalRulebaseV2(mode="v8_R1_R6", persist_s=0.5, cooldown_s=2.0)
    obs_crit = [OrganSceneObs("Gastrointestinal Tract", (0.0, 0.0), 0.10, 0.008)]
    t_glitch = kg_t.evaluate("L-Hook", obs_crit, q_seg=0.0, q_z=0.0, now_s=0.0).oar_alert_tier == "NONE"
    t_pre = kg_t.evaluate("L-Hook", obs_crit, q_seg=0.0, q_z=0.0, now_s=0.3).oar_alert_tier == "NONE"
    t_fire1 = kg_t.evaluate("L-Hook", obs_crit, q_seg=0.0, q_z=0.0, now_s=0.6).oar_alert_tier == "CRITICAL"
    t_cool = kg_t.evaluate("L-Hook", obs_crit, q_seg=0.0, q_z=0.0, now_s=1.5).oar_alert_tier == "NONE"
    t_fire2 = kg_t.evaluate("L-Hook", obs_crit, q_seg=0.0, q_z=0.0, now_s=2.7).oar_alert_tier == "CRITICAL"
    temp_pass = int(t_glitch) + int(t_pre) + int(t_fire1) + int(t_cool) + int(t_fire2)

    # Save CSV
    csv_path = os.path.join(OUT_DIR, "clinical_kg_462_truth_table.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_462[0].keys()))
        w.writeheader()
        w.writerows(rows_462)

    p_heat = os.path.join(OUT_DIR, "clinical_kg_risk_matrix_heatmap.png")
    plot_risk_matrix(p_heat)

    # Save 1-Page Surgeon Sign-Off Matrix
    signoff_path = os.path.join(OUT_DIR, "surgeon_signoff_risk_matrix_1page.md")
    s_lines = [
        "# Clinical Safety Knowledge Graph (v2) — 1-Page Surgeon Review & Sign-Off",
        "",
        "**Procedure:** Laparoscopic Cholecystectomy | **Basis:** SAGES Safe Cholecystectomy & Strasberg CVS | **Escalation:** `NONE → ADVISORY → CRITICAL` on `d_conf`",
        "",
        "## 11 Organs × 7 Tools Two-Tier Escalation Matrix (`ADVISORY < cm` / `CRITICAL < cm`)",
        "",
        "| Anatomical Structure (KG Role & Framing) | L-Hook / Bipolar (Thermal) | Scissors / Clipper (Sharp/Clip) | Grasper (Mech.) | Irrigator / Spec. Bag |",
        "|---|---|---|---|---|",
        "| **Gallbladder** (`Target_Structure`, Keep in FoV) | SAFE (`NONE`) | SAFE (`NONE`) | SAFE (`NONE`) | SAFE (`NONE`) |",
        "| **Liver** (`Anatomical_Landmark`, Keep in FoV) | SAFE (`NONE`) | SAFE (`NONE`) | SAFE (`NONE`) | SAFE (`NONE`) |",
        "| **Cystic Duct** (`Conditional_Target`, Keep in FoV) | ADV `< 2.0 cm` → CRIT `< 1.0 cm` | Clear: SAFE / Occl `< 1.5 cm`: ADV | SAFE (`NONE`) | SAFE (`NONE`) |",
        "| **Cystic Artery** (`Conditional_Target`, Keep in FoV) | ADV `< 2.0 cm` → CRIT `< 1.0 cm` | Clear: SAFE / Occl `< 1.5 cm`: ADV | SAFE (`NONE`) | SAFE (`NONE`) |",
        "| **Gastrointestinal Tract** (`Organ_at_Risk`, Keep in FoV) | ADV `< 2.5 cm` → CRIT `< 1.5 cm` | ADV `< 2.5 cm` → CRIT `< 1.0 cm` | ADV `< 2.5 cm` → CRIT `< 1.0 cm` | SAFE (`NONE`) |",
        "| **Hepatic Vein** (`Organ_at_Risk`, Keep in FoV) | ADV `< 2.5 cm` → CRIT `< 1.5 cm` | ADV `< 2.5 cm` → CRIT `< 1.0 cm` | ADV `< 2.5 cm` → CRIT `< 1.0 cm` | SAFE (`NONE`) |",
        "| **Blood** (`Field_Hazard_Cue`, R6) | ADV if `> 6%` frame area (`border → 10%`) | ADV if `> 6%` area | ADV if `> 6%` area | ADV if `> 6%` area |",
        "| **Liver Ligament** (`Moderate`, Soft context) | SAFE (`NONE`) | SAFE (`NONE`) | SAFE (`NONE`) | SAFE (`NONE`) |",
        "| **Fat / Conn. Tissue / Abd. Wall** (`Low_Risk`, Allow Crop) | SAFE (`NONE`) | SAFE (`NONE`) | SAFE (`NONE`) | SAFE (`NONE`) |",
        "",
        "**Actions:** `ADVISORY` logs an early proximity warning to the audit trail without retreating the camera. `CRITICAL` triggers `SafeRetreat` (only after `0.5 s` persistence, with `2.0 s` cooldown).",
        "",
        "## Surgeon Review & Sign-Off",
        "",
        "| Review Item | Clinically Acceptable? (Yes / Modify) | Notes |",
        "|---|---|---|",
        "| 1. Two-Tier OAR Thresholds (`GI Tract / Hepatic Vein`: `2.5 cm ADV → 1.5 cm thermal / 1.0 cm mech CRIT`) | [ ] Yes  [ ] Modify | |",
        "| 2. Conditional Target Thresholds (`Cystic Duct / Artery`: `2.0 cm ADV → 1.0 cm thermal CRIT`; clear clip SAFE) | [ ] Yes  [ ] Modify | |",
        "| 3. Target & Landmark Protection (`Gallbladder`, `Liver` never trigger `SafeRetreat`) | [ ] Yes  [ ] Modify | |",
        "| 4. Hemorrhage Escalation (`Blood > 6%` frame area → tighten border `7.5% → 10%`) | [ ] Yes  [ ] Modify | |",
        "",
        "**Reviewer Name & Title:** ____________________________   **Signature:** ______________________   **Date:** ____________",
    ]
    open(signoff_path, "w", encoding="utf-8").write("\n".join(s_lines) + "\n")

    n_pass_462 = sum(1 for r in rows_462 if r["status"] == "PASS")
    json_path = os.path.join(OUT_DIR, "clinical_kg_verification_report.json")
    md_path = os.path.join(OUT_DIR, "clinical_kg_verification_report.md")
    summary = {
        "cartesian_462": {"passed": n_pass_462, "total": len(rows_462), "mismatches": len(mismatches_462)},
        "hemorrhage_r6": {"passed": r6_pass, "total": r6_total},
        "aliases": {"passed": alias_pass, "total": len(alias_checks)},
        "monotonicity": {"passed": mono_pass, "total": mono_total},
        "temporal_persistence_cooldown": {"passed": temp_pass, "total": 5},
    }
    json.dump({"summary": summary, "mismatches_462": mismatches_462}, open(json_path, "w"), indent=2)

    md = [
        "# Clinical KG v2 Exhaustive Verification Report (2-Tier Escalation)",
        "",
        "| Verification Suite | Passed | Total | Status |",
        "|---|---:|---:|:---:|",
        f"| 1. Exhaustive Cartesian Truth Table (`11 Organs × 7 Tools × 3 Dist × 2 Occl`) | **{n_pass_462}** | {len(rows_462)} | {'PASS' if n_pass_462 == 462 else 'FAIL'} |",
        f"| 2. Hemorrhage Escalation (`R6`, `Blood ≤6%` vs `>6%`, `V8` vs `Alt`) | **{r6_pass}** | {r6_total} | {'PASS' if r6_pass == r6_total else 'FAIL'} |",
        f"| 3. Alias Canonicalization (`clinical_kg.json` + dataset class names) | **{alias_pass}** | {len(alias_checks)} | {'PASS' if alias_pass == len(alias_checks) else 'FAIL'} |",
        f"| 4. Distance & Uncertainty Monotonicity (all `77` Organ×Tool pairs) | **{mono_pass}** | {mono_total} | {'PASS' if mono_pass == mono_total else 'FAIL'} |",
        f"| 5. Temporal Persistence (`0.5 s`) & Refractory Cooldown (`2.0 s`) | **{temp_pass}** | 5 | {'PASS' if temp_pass == 5 else 'FAIL'} |",
        "",
        "## Artifacts",
        f"- 462-Case Truth Table CSV: `{csv_path}`",
        f"- 1-Page Surgeon Sign-Off Matrix: `{signoff_path}`",
        f"- Two-Tier Risk Matrix Heatmap PNG: `{p_heat}`",
        f"- JSON Summary: `{json_path}`",
    ]
    open(md_path, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"462-Case={n_pass_462}/462 | R6={r6_pass}/{r6_total} | Aliases={alias_pass}/{len(alias_checks)} | Mono={mono_pass}/{mono_total} | Temp={temp_pass}/5")


if __name__ == "__main__":
    main()
