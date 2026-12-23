"""T14 (Alternate): Conformal IBVS-RCM Safety Filter (`safety_shield.py`).

NOTE: T14-v8 (5-step Euler 3D interval arithmetic rollout) is explicitly PARKED
per project directive. This module implements the Lean Hybrid / Alternate
Conformal Safety Filter:
  - Inflates protected organ anchors by `(q_seg + eps_dyn(dt_sys), q_Z)`
  - Evaluates 5 discrete camera actions lexicographically:
      1. `CenterTool`         (nominal IBVS tool centering)
      2. `MultiOrganReframe`  (weighted centering across tool + protected organs)
      3. `PullBack`           (retreat along camera -Z axis to widen FoV)
      4. `Hold`               (zero velocity when no motion is certified)
      5. `SafeRetreat`        (emergency retreat on critical OAR proximity / collision)
  - Includes a dedicated ablation runner comparing settings against reaction time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ProtectedAnchor3D:
    organ_name: str
    anchor_id: str
    x_norm: float
    y_norm: float
    z_m: float
    weight: float = 1.0


@dataclass
class ShieldDecision:
    action: str  # "CenterTool" | "MultiOrganReframe" | "PullBack" | "Hold" | "SafeRetreat"
    status_tag: str  # "CERTIFIED" | "DEGRADED_BEST_EFFORT" | "ABSTAINED" | "DEGRADED_OCCLUDED"
    cmd_vx_vy_vz: Tuple[float, float, float]  # camera linear velocity (m/s) in camera frame
    min_margin_norm: float
    min_margin_px: float
    filter_latency_ms: float
    reason: str


class ConformalSafetyShield:
    """Short-horizon conformal box inflation + 5-action lexicographic IBVS-RCM safety filter."""

    def __init__(
        self,
        fx: float = 381.4,
        fy: float = 381.4,
        width: int = 640,
        height: int = 480,
        safe_border_frac: float = 0.075,
        horizon_s: float = 0.25,
        ibvs_gain: float = 0.65,
        max_vel_m_s: float = 0.04,
        pullback_vel_m_s: float = 0.03,
        retreat_vel_m_s: float = 0.04,
        critical_dist_m: float = 0.015,
        non_worsening_tol: float = 0.02,
        reframe_exit_hysteresis_px: float = 18.0,
    ) -> None:
        self.fx = float(fx)
        self.fy = float(fy)
        self.width = int(width)
        self.height = int(height)
        self.safe_border_frac = float(safe_border_frac)
        self.horizon_s = float(horizon_s)
        self.ibvs_gain = float(ibvs_gain)
        self.max_vel_m_s = float(max_vel_m_s)
        self.pullback_vel_m_s = float(pullback_vel_m_s)
        self.retreat_vel_m_s = float(retreat_vel_m_s)
        self.critical_dist_m = float(critical_dist_m)
        self.non_worsening_tol = float(non_worsening_tol)
        self.reframe_exit_hysteresis_px = float(reframe_exit_hysteresis_px)
        self._last_action: str = "CenterTool"

    def _safe_bounds_norm(self, border_frac: Optional[float] = None) -> Tuple[float, float]:
        bf = self.safe_border_frac if border_frac is None else float(border_frac)
        half_x = (0.5 - bf) * (self.width / self.fx)
        half_y = (0.5 - bf) * (self.height / self.fy)
        return float(half_x), float(half_y)

    def _predict_min_margin(
        self,
        anchors: Sequence[ProtectedAnchor3D],
        vel_xyz: Tuple[float, float, float],
        q_seg: float,
        eps_dyn: float,
        q_z: float,
        border_frac: Optional[float] = None,
        per_organ_q_seg: Optional[Dict[str, float]] = None,
    ) -> float:
        """Short-horizon conformal worst-case margin in focal-normalized units (>0 means safe)."""
        if not anchors:
            return 1.0
        hx, hy = self._safe_bounds_norm(border_frac)
        vx, vy, vz = vel_xyz
        dt = self.horizon_s

        min_m = float("inf")
        for a in anchors:
            q_a = float(per_organ_q_seg.get(a.organ_name, q_seg)) if per_organ_q_seg else float(q_seg)
            inflate = q_a + float(eps_dyn)
            # Conservative depth interval [z_min, z_max]
            z_min = max(0.02, a.z_m * (1.0 - q_z))
            z_max = max(z_min, a.z_m * (1.0 + q_z))
            # Camera moving by (vx, vy, vz): point velocity in cam frame is (-vx + x*vz)/Z
            # Evaluate both depth extremes for worst-case displacement
            dx_opts = [(-vx + a.x_norm * vz) * dt / z_min, (-vx + a.x_norm * vz) * dt / z_max]
            dy_opts = [(-vy + a.y_norm * vz) * dt / z_min, (-vy + a.y_norm * vz) * dt / z_max]

            x_lo = min(a.x_norm + dx for dx in dx_opts) - inflate
            x_hi = max(a.x_norm + dx for dx in dx_opts) + inflate
            y_lo = min(a.y_norm + dy for dy in dy_opts) - inflate
            y_hi = max(a.y_norm + dy for dy in dy_opts) + inflate

            mx = min(hx - x_hi, x_lo + hx)
            my = min(hy - y_hi, y_lo + hy)
            min_m = min(min_m, mx, my)
        return float(min_m)

    def _clip_vel(self, vx: float, vy: float, vz: float) -> Tuple[float, float, float]:
        norm = float(np.linalg.norm([vx, vy, vz]))
        if norm > self.max_vel_m_s and norm > 1e-9:
            s = self.max_vel_m_s / norm
            return float(vx * s), float(vy * s), float(vz * s)
        return float(vx), float(vy), float(vz)

    def select_action(
        self,
        tool_x_norm: Tuple[float, float],
        tool_z_m: float,
        protected_anchors: Sequence[ProtectedAnchor3D],
        q_seg: float,
        eps_dyn: float,
        q_z: float,
        abstained: bool = False,
        occluded: bool = False,
        oar_alert_tier: str = "NONE",
        min_oar_dist_m: Optional[float] = None,
        border_frac_override: Optional[float] = None,
        fine_dissection_lock: bool = False,
        per_organ_q_seg: Optional[Dict[str, float]] = None,
    ) -> ShieldDecision:
        t0 = time.perf_counter()

        def _finish(dec: ShieldDecision) -> ShieldDecision:
            self._last_action = dec.action
            return dec

        # 0. Critical OAR proximity or collision -> SafeRetreat (never suppressed by lock)
        if (min_oar_dist_m is not None and min_oar_dist_m < self.critical_dist_m) or oar_alert_tier == "CRITICAL":
            vel = (0.0, 0.0, -self.retreat_vel_m_s)
            m = self._predict_min_margin(protected_anchors, vel, q_seg, eps_dyn, q_z, border_frac_override, per_organ_q_seg)
            lat = (time.perf_counter() - t0) * 1000.0
            return _finish(ShieldDecision(
                action="SafeRetreat",
                status_tag="CERTIFIED" if m >= 0.0 else "DEGRADED_BEST_EFFORT",
                cmd_vx_vy_vz=vel,
                min_margin_norm=round(m, 6),
                min_margin_px=round(m * self.fx, 2),
                filter_latency_ms=round(lat, 5),
                reason="CRITICAL_OAR_PROXIMITY",
            ))

        # 1. View-quality / CRC abstention -> Hold
        if abstained:
            vel = (0.0, 0.0, 0.0)
            m = self._predict_min_margin(protected_anchors, vel, q_seg, eps_dyn, q_z, border_frac_override, per_organ_q_seg)
            lat = (time.perf_counter() - t0) * 1000.0
            return _finish(ShieldDecision(
                action="Hold",
                status_tag="ABSTAINED",
                cmd_vx_vy_vz=vel,
                min_margin_norm=round(m, 6),
                min_margin_px=round(m * self.fx, 2),
                filter_latency_ms=round(lat, 5),
                reason="ABSTAINED_HOLD",
            ))

        # Build 4 candidate velocities in lexicographic clinical preference order
        tx, ty = tool_x_norm
        tz = max(float(tool_z_m), 0.04)
        v_center = self._clip_vel(self.ibvs_gain * tx * tz, self.ibvs_gain * ty * tz, 0.0)

        if protected_anchors:
            wx = sum(a.weight * a.x_norm for a in protected_anchors) + tx
            wy = sum(a.weight * a.y_norm for a in protected_anchors) + ty
            wtot = sum(a.weight for a in protected_anchors) + 1.0
            v_reframe = self._clip_vel(self.ibvs_gain * (wx / wtot) * tz, self.ibvs_gain * (wy / wtot) * tz, 0.0)
        else:
            v_reframe = v_center

        v_pullback = (0.0, 0.0, -self.pullback_vel_m_s)
        v_hold = (0.0, 0.0, 0.0)

        candidates = [
            ("CenterTool", v_center),
            ("MultiOrganReframe", v_reframe),
        ]
        if not fine_dissection_lock:
            candidates.append(("PullBack", v_pullback))
        candidates.append(("Hold", v_hold))

        in_reframe_mode = self._last_action in ("MultiOrganReframe", "PullBack")
        hyst_norm = self.reframe_exit_hysteresis_px / max(self.fx, 1.0)

        m_hold = self._predict_min_margin(protected_anchors, v_hold, q_seg, eps_dyn, q_z, border_frac_override, per_organ_q_seg)
        best_action = "Hold"
        best_vel = v_hold
        best_margin = -1e9

        for name, vel in candidates:
            m = self._predict_min_margin(protected_anchors, vel, q_seg, eps_dyn, q_z, border_frac_override, per_organ_q_seg)
            if m > best_margin:
                best_margin = m
                best_action = name
                best_vel = vel
            cert_thresh = hyst_norm if (name == "CenterTool" and in_reframe_mode) else 0.0
            if m >= cert_thresh:
                lat = (time.perf_counter() - t0) * 1000.0
                return _finish(ShieldDecision(
                    action=name,
                    status_tag="DEGRADED_OCCLUDED" if occluded else "CERTIFIED",
                    cmd_vx_vy_vz=vel,
                    min_margin_norm=round(m, 6),
                    min_margin_px=round(m * self.fx, 2),
                    filter_latency_ms=round(lat, 5),
                    reason=f"CERTIFIED_{name}",
                ))
            # Non-worsening rule for oversized organs already touching border at Hold (m_hold < 0)
            nw_thresh = (m_hold + hyst_norm) if (name == "CenterTool" and in_reframe_mode) else (m_hold - self.non_worsening_tol)
            if name in ("CenterTool", "MultiOrganReframe") and m_hold < 0.0 and m >= nw_thresh:
                lat = (time.perf_counter() - t0) * 1000.0
                return _finish(ShieldDecision(
                    action=name,
                    status_tag="DEGRADED_OCCLUDED" if occluded else "CERTIFIED",
                    cmd_vx_vy_vz=vel,
                    min_margin_norm=round(m, 6),
                    min_margin_px=round(m * self.fx, 2),
                    filter_latency_ms=round(lat, 5),
                    reason=f"CERTIFIED_NON_WORSENING_{name}",
                ))

        # Deadlock-free minimum-violation fallback
        lat = (time.perf_counter() - t0) * 1000.0
        return _finish(ShieldDecision(
            action=best_action,
            status_tag="DEGRADED_OCCLUDED" if occluded else "DEGRADED_BEST_EFFORT",
            cmd_vx_vy_vz=best_vel,
            min_margin_norm=round(best_margin, 6),
            min_margin_px=round(best_margin * self.fx, 2),
            filter_latency_ms=round(lat, 5),
            reason=f"FALLBACK_MIN_VIOLATION_{best_action}",
        ))


def run_safety_shield_ablation_vs_reaction_time(
    dt_sys_ms_list: Sequence[float] = (15.0, 35.0, 65.0, 100.0, 160.0),
    q_seg_list: Sequence[float] = (0.0, 0.025, 0.05),
    v_norm_95: float = 0.14,
) -> List[dict]:
    """T14 Ablation: compare safety shield settings & reaction time (dt_sys + filter_ms)."""
    shield = ConformalSafetyShield()
    rng = np.random.default_rng(7)
    # 100 randomized near-border multi-organ scenes
    scenes = []
    for _ in range(100):
        tx = float(rng.uniform(-0.55, 0.55))
        ty = float(rng.uniform(-0.40, 0.40))
        anchors = [
            ProtectedAnchor3D("Gallbladder", "left", float(rng.uniform(-0.68, -0.30)), float(rng.uniform(-0.35, 0.35)), 0.12),
            ProtectedAnchor3D("GI Tract", "right", float(rng.uniform(0.30, 0.68)), float(rng.uniform(-0.35, 0.35)), 0.11),
        ]
        scenes.append(((tx, ty), anchors))

    rows = []
    for dt_ms in dt_sys_ms_list:
        eps_dyn = v_norm_95 * (dt_ms / 1000.0) + 0.002
        for q_seg in q_seg_list:
            certified = 0
            pullbacks = 0
            violations_true = 0
            filter_lats = []
            for (tx, ty), anchors in scenes:
                dec = shield.select_action(
                    tool_x_norm=(tx, ty),
                    tool_z_m=0.12,
                    protected_anchors=anchors,
                    q_seg=q_seg,
                    eps_dyn=eps_dyn,
                    q_z=0.15,
                )
                filter_lats.append(dec.filter_latency_ms)
                if dec.status_tag == "CERTIFIED":
                    certified += 1
                if dec.action in ("PullBack", "SafeRetreat"):
                    pullbacks += 1
                # Check true safety under non-negative worst-case segmentation error + latency drift
                true_seg_err = abs(float(rng.normal(0.0, 0.018)))
                true_drift = true_seg_err + v_norm_95 * (dt_ms / 1000.0) * 0.85
                true_m = shield._predict_min_margin(anchors, dec.cmd_vx_vy_vz, 0.0, true_drift, 0.08)
                if true_m < 0.0:
                    violations_true += 1
            mean_f_ms = float(np.mean(filter_lats))
            total_rt_ms = dt_ms + mean_f_ms
            rows.append({
                "dt_sys_ms": dt_ms,
                "q_seg": q_seg,
                "eps_dyn_norm": round(eps_dyn, 5),
                "filter_latency_ms": round(mean_f_ms, 4),
                "total_reaction_time_ms": round(total_rt_ms, 3),
                "certified_pct": round(100.0 * certified / len(scenes), 1),
                "pullback_pct": round(100.0 * pullbacks / len(scenes), 1),
                "true_violation_pct": round(100.0 * violations_true / len(scenes), 1),
            })
    return rows
