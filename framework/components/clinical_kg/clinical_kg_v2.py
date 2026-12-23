"""T13: Symbolic Clinical Safety Rulebase v2 (BOTH V8 R1-R6 AND Alternate R1-R5 + Ablation).

Upgrades `IJCAI 2027/neurosym/clinical_kg.py` (v1) with:
  - 7-role anatomical taxonomy (`Target_Structure`, `Anatomical_Landmark`,
    `Conditional_Target`, `Organ_at_Risk`, `Field_Hazard_Cue`, `Moderate`, `Low_Risk`)
  - Exact conformal 3D Euclidean uncertainty radius Delta_d_conf:
      Delta_d_conf = sum_{k in {j, tool}} [ sqrt(2)*q_seg*Z_k*(1+q_Z)
                                          + q_Z*Z_k*sqrt(||x_tilde_k||^2 + 1) ]
  - Relational Horn-clause rules R1-R5 (Alternate) and R1-R6 (V8, adding R6 Hemorrhage_Escalation)
  - Alert fatigue governance: 0.5 s persistence before firing + 2.0 s per-organ
    refractory cooldown + ADVISORY vs CRITICAL tiering.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_V1_KG_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "IJCAI 2027", "neurosym", "clinical_kg.json")
)

ORGAN_ROLES_V2: Dict[str, Tuple[str, float]] = {
    "Gallbladder": ("Target_Structure", 1.0),
    "Liver": ("Anatomical_Landmark", 0.9),
    "Cystic Duct": ("Conditional_Target", 1.0),
    "Cystic Artery": ("Conditional_Target", 1.0),
    "Gastrointestinal Tract": ("Organ_at_Risk", 0.95),
    "Hepatic Vein": ("Organ_at_Risk", 0.95),
    "Blood": ("Field_Hazard_Cue", 0.4),
    "Liver Ligament": ("Moderate", 0.5),
    "Fat": ("Low_Risk", 0.0),
    "Connective Tissue": ("Low_Risk", 0.0),
    "Abdominal Wall": ("Low_Risk", 0.0),
}

THERMAL_TOOLS = frozenset({"L-Hook", "Bipolar"})
SHARP_CLIP_TOOLS = frozenset({"Scissors", "Clipper"})
MECHANICAL_TOOLS = frozenset({"Grasper", "Irrigator", "Specimen Bag"})

PROTECTED_ROLES = frozenset({
    "Target_Structure",
    "Anatomical_Landmark",
    "Conditional_Target",
    "Organ_at_Risk",
})


def compute_delta_d_conf(
    x_norm_organ: Tuple[float, float],
    z_organ_m: float,
    x_norm_tool: Tuple[float, float],
    z_tool_m: float,
    q_seg: float,
    q_z: float,
) -> float:
    """Exact worst-case 3D Euclidean uncertainty radius Delta_d_conf (meters)."""
    sqrt2 = math.sqrt(2.0)
    total = 0.0
    for (xn, yn), zk in [(x_norm_organ, z_organ_m), (x_norm_tool, z_tool_m)]:
        zk = max(float(zk), 0.0)
        lat = sqrt2 * float(q_seg) * zk * (1.0 + float(q_z))
        rad = float(q_z) * zk * math.sqrt(float(xn) ** 2 + float(yn) ** 2 + 1.0)
        total += lat + rad
    return float(total)


def compute_delta_d_conf_pairwise(
    z_organ_m: float,
    z_tool_m: float,
    dist_3d_m: float,
    q_seg: float,
    q_s: float = 0.5245,
    q_dz_rel_m: float = 0.01902,
) -> float:
    """Pairwise relative-depth 3D conformal uncertainty radius Delta_d_conf (meters)."""
    sqrt2 = math.sqrt(2.0)
    lat = sqrt2 * float(q_seg) * (max(float(z_organ_m), 0.0) + max(float(z_tool_m), 0.0))
    depth = float(q_s) * max(float(dist_3d_m), 0.0) + float(q_dz_rel_m)
    return float(lat + depth)


@dataclass
class OrganSceneObs:
    name: str
    x_norm: Tuple[float, float]
    z_m: float
    dist_3d_m: float
    area_frac: float = 0.05  # fraction of frame area (used for Blood R6)
    is_occluded: bool = False


@dataclass
class RuleEvalResult:
    mode: str  # "v8_R1_R6" | "alt_R1_R5"
    tool_class: str
    active_rule_ids: List[str]
    protected_organs: List[str]
    soft_organs: List[str]
    allow_crop_organs: List[str]
    oar_alert_tier: str  # "NONE" | "ADVISORY" | "CRITICAL"
    alert_organs: List[str]
    safe_border_frac: float
    min_conformal_dist_m: Optional[float]
    delta_d_conf_m: float
    latency_ms: float
    rationale: str


class ClinicalRulebaseV2:
    """Deterministic sub-millisecond Horn-clause clinical rulebase (V8 R1-R6 & Alt R1-R5)."""

    def __init__(
        self,
        mode: str = "v8_R1_R6",  # "v8_R1_R6" or "alt_R1_R5"
        r_hazard_m: float = 0.025,
        oar_advisory_m: float = 0.025,
        oar_thermal_crit_m: float = 0.015,
        oar_mech_crit_m: float = 0.010,
        cond_advisory_m: float = 0.020,
        cond_thermal_crit_m: float = 0.010,
        cond_occl_advisory_m: float = 0.015,
        blood_area_thresh: float = 0.06,
        persist_s: float = 0.5,
        cooldown_s: float = 2.0,
        base_border_frac: float = 0.075,
        tight_border_frac: float = 0.10,
        kg_json_path: Optional[str] = DEFAULT_V1_KG_PATH,
    ) -> None:
        if mode not in ("v8_R1_R6", "alt_R1_R5"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.r_hazard_m = float(r_hazard_m)
        self.oar_advisory_m = float(oar_advisory_m)
        self.oar_thermal_crit_m = float(oar_thermal_crit_m)
        self.oar_mech_crit_m = float(oar_mech_crit_m)
        self.cond_advisory_m = float(cond_advisory_m)
        self.cond_thermal_crit_m = float(cond_thermal_crit_m)
        self.cond_occl_advisory_m = float(cond_occl_advisory_m)
        self.blood_area_thresh = float(blood_area_thresh)
        self.persist_s = float(persist_s)
        self.cooldown_s = float(cooldown_s)
        self.base_border_frac = float(base_border_frac)
        self.tight_border_frac = float(tight_border_frac)

        self.aliases: Dict[str, str] = {}
        if kg_json_path and os.path.isfile(kg_json_path):
            with open(kg_json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.aliases = {k.lower(): v for k, v in raw.get("class_mappings", {}).get("aliases", {}).items()}

        # Alert fatigue state per organ
        self._hazard_start_ts: Dict[str, float] = {}
        self._last_fired_ts: Dict[str, float] = {}

    def canonicalize(self, name: str) -> str:
        key = str(name).strip().lower()
        if key in self.aliases:
            return self.aliases[key]
        for canon in ORGAN_ROLES_V2:
            if canon.lower() == key:
                return canon
        for canon in THERMAL_TOOLS | SHARP_CLIP_TOOLS | MECHANICAL_TOOLS:
            if canon.lower() == key:
                return canon
        return str(name)

    def _apply_persistence_and_cooldown(
        self,
        organ: str,
        raw_tier: str,
        now_s: float,
    ) -> str:
        if raw_tier == "NONE":
            self._hazard_start_ts.pop(organ, None)
            return "NONE"
        start = self._hazard_start_ts.get(organ)
        if start is None:
            self._hazard_start_ts[organ] = now_s
            return "NONE" if self.persist_s > 0.0 else raw_tier
        if (now_s - start) < self.persist_s:
            return "NONE"
        last_fire = self._last_fired_ts.get(organ, -1e9)
        if (now_s - last_fire) < self.cooldown_s:
            return "NONE"
        self._last_fired_ts[organ] = now_s
        return raw_tier

    def evaluate(
        self,
        tool_class: str,
        organs: Sequence[OrganSceneObs],
        tool_x_norm: Tuple[float, float] = (0.0, 0.0),
        tool_z_m: float = 0.12,
        q_seg: float = 0.02,
        q_z: float = 0.15,
        now_s: Optional[float] = None,
        bypass_persistence: bool = False,
        use_pairwise_depth: bool = False,
        q_s: Optional[float] = None,
        q_dz_rel_m: Optional[float] = None,
    ) -> RuleEvalResult:
        t0 = time.perf_counter()
        ts = time.monotonic() if now_s is None else float(now_s)
        tool = self.canonicalize(tool_class)

        active_rules: List[str] = []
        protected: List[str] = []
        soft: List[str] = []
        allow_crop: List[str] = []
        alert_organs: List[str] = []
        safe_border = self.base_border_frac
        best_tier = "NONE"
        min_conf_dist: Optional[float] = None
        max_delta_d = 0.0

        tier_rank = {"NONE": 0, "ADVISORY": 1, "CRITICAL": 2}

        for obs in organs:
            oname = self.canonicalize(obs.name)
            role, _weight = ORGAN_ROLES_V2.get(oname, ("Low_Risk", 0.0))

            # R1: Protect_Critical_Context
            if role in PROTECTED_ROLES:
                protected.append(oname)
                if "R1" not in active_rules:
                    active_rules.append("R1")
            elif role == "Moderate":
                soft.append(oname)
            elif role == "Low_Risk":
                allow_crop.append(oname)
                if "R2" not in active_rules:
                    active_rules.append("R2")

            if use_pairwise_depth or (q_s is not None and q_dz_rel_m is not None):
                delta_d = compute_delta_d_conf_pairwise(
                    obs.z_m,
                    tool_z_m,
                    obs.dist_3d_m,
                    q_seg,
                    q_s=0.5245 if q_s is None else q_s,
                    q_dz_rel_m=0.01902 if q_dz_rel_m is None else q_dz_rel_m,
                )
            else:
                delta_d = compute_delta_d_conf(obs.x_norm, obs.z_m, tool_x_norm, tool_z_m, q_seg, q_z)
            max_delta_d = max(max_delta_d, delta_d)
            d_conf = max(0.0, float(obs.dist_3d_m) - delta_d)
            if role == "Organ_at_Risk":
                min_conf_dist = d_conf if min_conf_dist is None else min(min_conf_dist, d_conf)

            raw_tier = "NONE"
            # R3: Thermal_OAR_Hazard (2-zone progressive escalation: ADVISORY 2.5cm -> CRITICAL 1.5cm)
            if tool in THERMAL_TOOLS and role == "Organ_at_Risk":
                if d_conf < self.oar_thermal_crit_m:
                    if "R3" not in active_rules:
                        active_rules.append("R3")
                    raw_tier = "CRITICAL"
                elif d_conf < self.oar_advisory_m:
                    if "R3" not in active_rules:
                        active_rules.append("R3")
                    raw_tier = "ADVISORY"
            # R4: Conditional_Duct_Guard (Thermal: ADV 2.0cm -> CRIT 1.0cm; Occluded Sharp/Clip: ADV 1.5cm)
            elif oname in ("Cystic Duct", "Cystic Artery"):
                if tool in THERMAL_TOOLS:
                    if d_conf < self.cond_thermal_crit_m:
                        if "R4" not in active_rules:
                            active_rules.append("R4")
                        raw_tier = "CRITICAL"
                    elif d_conf < self.cond_advisory_m:
                        if "R4" not in active_rules:
                            active_rules.append("R4")
                        raw_tier = "ADVISORY"
                elif tool in SHARP_CLIP_TOOLS and obs.is_occluded and d_conf < self.cond_occl_advisory_m:
                    if "R4" not in active_rules:
                        active_rules.append("R4")
                    raw_tier = "ADVISORY"
            # R5: Sharp_Grasp_OAR_Proximity (2-zone escalation: ADVISORY 2.5cm -> CRITICAL 1.0cm)
            elif tool in (SHARP_CLIP_TOOLS | {"Grasper"}) and role == "Organ_at_Risk":
                if d_conf < self.oar_mech_crit_m:
                    if "R5" not in active_rules:
                        active_rules.append("R5")
                    raw_tier = "CRITICAL"
                elif d_conf < self.oar_advisory_m:
                    if "R5" not in active_rules:
                        active_rules.append("R5")
                    raw_tier = "ADVISORY"

            # R6 (V8 only): Hemorrhage_Escalation
            if self.mode == "v8_R1_R6" and role == "Field_Hazard_Cue" and obs.area_frac > self.blood_area_thresh:
                if "R6" not in active_rules:
                    active_rules.append("R6")
                safe_border = self.tight_border_frac
                if tier_rank[raw_tier] < tier_rank["ADVISORY"]:
                    raw_tier = "ADVISORY"

            eff_tier = raw_tier if bypass_persistence else self._apply_persistence_and_cooldown(oname, raw_tier, ts)
            if eff_tier != "NONE":
                alert_organs.append(oname)
                if tier_rank[eff_tier] > tier_rank[best_tier]:
                    best_tier = eff_tier

        lat_ms = (time.perf_counter() - t0) * 1000.0
        rationale = (
            f"[{self.mode}] tool={tool} rules={active_rules} "
            f"protected={protected} alert={best_tier}({alert_organs}) "
            f"border={safe_border:.3f}"
        )
        return RuleEvalResult(
            mode=self.mode,
            tool_class=tool,
            active_rule_ids=active_rules,
            protected_organs=protected,
            soft_organs=soft,
            allow_crop_organs=allow_crop,
            oar_alert_tier=best_tier,
            alert_organs=alert_organs,
            safe_border_frac=safe_border,
            min_conformal_dist_m=round(min_conf_dist, 5) if min_conf_dist is not None else None,
            delta_d_conf_m=round(max_delta_d, 5),
            latency_ms=round(lat_ms, 5),
            rationale=rationale,
        )

    def reset(self) -> None:
        self._hazard_start_ts.clear()
        self._last_fired_ts.clear()


def run_kg_v8_vs_alt_ablation(scenarios: Sequence[dict]) -> Dict[str, dict]:
    """Compare V8 (R1-R6) vs Alternate (R1-R5) on clinical scenarios (including hemorrhage & OAR)."""
    out = {}
    for mode in ("alt_R1_R5", "v8_R1_R6"):
        kg = ClinicalRulebaseV2(mode=mode)
        tp, fp, tn, fn = 0, 0, 0, 0
        lats = []
        r6_triggers = 0
        for sc in scenarios:
            res = kg.evaluate(
                tool_class=sc["tool"],
                organs=sc["organs"],
                q_seg=sc.get("q_seg", 0.02),
                q_z=sc.get("q_z", 0.15),
                bypass_persistence=True,
            )
            lats.append(res.latency_ms)
            if "R6" in res.active_rule_ids:
                r6_triggers += 1
            pred_alert = res.oar_alert_tier != "NONE"
            gt_alert = bool(sc["expected_alert"])
            if gt_alert and pred_alert:
                tp += 1
            elif (not gt_alert) and pred_alert:
                fp += 1
            elif (not gt_alert) and (not pred_alert):
                tn += 1
            else:
                fn += 1
        recall = tp / max(tp + fn, 1)
        far = fp / max(fp + tn, 1)
        out[mode] = {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "oar_alert_recall": round(recall, 4),
            "false_alert_rate": round(far, 4),
            "r6_hemorrhage_triggers": r6_triggers,
            "mean_latency_ms": round(float(sum(lats) / max(len(lats), 1)), 5),
        }
    return out
