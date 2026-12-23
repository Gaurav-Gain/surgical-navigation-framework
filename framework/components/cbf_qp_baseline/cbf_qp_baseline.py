"""T17: Control Baselines — BOTH V8 (`EXT-1a/1b` CBF-QP) AND Alternate (`B1–B3b`).

Implements all 6 baseline controllers for unconfounded closed-loop comparison against `Ours`:
  - `B1`     : Pure IBVS (tool centering only, no VQ, no rules, no conformal bounds)
  - `B2`     : IBVS + View Quality (freezes on smoke/contamination)
  - `B3a`    : Rules Only (symbolic roles + safety shield with q_seg=0, q_Z=0, eps_dyn=0)
  - `B3b`    : Conformal Only (conformal bounds on ALL visible structures, no clinical rules)
  - `EXT-1a` : Deterministic CBF-QP (1-step myopic QP with hard RCM <= 1.0 mm, soft FoV slack,
               zero conformal cushions)
  - `EXT-1b` : Conformal CBF-QP (fair V8 baseline: identical VQ + CRC + Clinical Rules +
               Conformal Cushions, solved via 1-step myopic CBF-QP with hard RCM <= 1.0 mm)

Uses `scipy.optimize.minimize` (SLSQP) so zero external QP solver dependencies are required.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ..safety_shield.safety_shield import ConformalSafetyShield, ProtectedAnchor3D


@dataclass
class BaselineOutput:
    method: str
    cmd_vx_vy_vz: Tuple[float, float, float]
    status_tag: str
    action: str
    latency_ms: float
    slack_used: float = 0.0


class CBFQPController:
    """1-step myopic CBF-QP camera controller (EXT-1a Deterministic & EXT-1b Conformal)."""

    def __init__(
        self,
        conformal: bool = True,
        fx: float = 381.4,
        fy: float = 381.4,
        width: int = 640,
        height: int = 480,
        safe_border_frac: float = 0.075,
        ibvs_gain: float = 0.65,
        cbf_gamma: float = 2.0,
        max_vel_m_s: float = 0.04,
        slack_weight: float = 500.0,
    ) -> None:
        self.conformal = bool(conformal)
        self.method_name = "EXT-1b_Conformal_CBF_QP" if conformal else "EXT-1a_Deterministic_CBF_QP"
        self.fx = float(fx)
        self.fy = float(fy)
        self.width = int(width)
        self.height = int(height)
        self.safe_border_frac = float(safe_border_frac)
        self.ibvs_gain = float(ibvs_gain)
        self.cbf_gamma = float(cbf_gamma)
        self.max_vel_m_s = float(max_vel_m_s)
        self.slack_weight = float(slack_weight)

    def _safe_bounds_norm(self) -> Tuple[float, float]:
        hx = (0.5 - self.safe_border_frac) * (self.width / self.fx)
        hy = (0.5 - self.safe_border_frac) * (self.height / self.fy)
        return float(hx), float(hy)

    def compute(
        self,
        tool_x_norm: Tuple[float, float],
        tool_z_m: float,
        protected_anchors: Sequence[ProtectedAnchor3D],
        q_seg: float = 0.0,
        eps_dyn: float = 0.0,
        q_z: float = 0.0,
        abstained: bool = False,
        current_rcm_mm: float = 0.2,
        rcm_limit_mm: float = 1.0,
    ) -> BaselineOutput:
        t0 = time.perf_counter()
        if abstained and self.conformal:
            return BaselineOutput(self.method_name, (0.0, 0.0, 0.0), "ABSTAINED", "Hold", (time.perf_counter() - t0) * 1000.0)

        tz = max(float(tool_z_m), 0.04)
        u_nom = np.array([
            np.clip(self.ibvs_gain * tool_x_norm[0] * tz, -self.max_vel_m_s, self.max_vel_m_s),
            np.clip(self.ibvs_gain * tool_x_norm[1] * tz, -self.max_vel_m_s, self.max_vel_m_s),
            0.0,
        ], dtype=np.float64)

        inflate = (float(q_seg) + float(eps_dyn)) if self.conformal else 0.0
        qz_eff = float(q_z) if self.conformal else 0.0
        hx, hy = self._safe_bounds_norm()

        # Decision vector: [vx, vy, vz, slack >= 0]
        def obj(z):
            du = z[:3] - u_nom
            return float(np.dot(du, du) + self.slack_weight * (z[3] ** 2))

        def jac(z):
            g = np.zeros(4, dtype=np.float64)
            g[:3] = 2.0 * (z[:3] - u_nom)
            g[3] = 2.0 * self.slack_weight * z[3]
            return g

        constraints = []
        # Hard RCM speed constraint: speed * 2.0 * 0.05 <= rcm_limit - current_rcm
        rcm_headroom = max(0.0, rcm_limit_mm - current_rcm_mm)
        max_rcm_speed = min(self.max_vel_m_s, rcm_headroom / 0.10)
        constraints.append({
            "type": "ineq",
            "fun": lambda z, ms=max_rcm_speed: float(ms * ms - np.dot(z[:3], z[:3])),
        })

        # Soft CBF FoV constraints for each protected anchor: h_dot + gamma * h + slack >= 0
        # For conformal EXT-1b, enforce over BOTH z_min and z_max depth interval endpoints
        for a in protected_anchors:
            z_min = max(0.02, a.z_m * (1.0 - qz_eff))
            z_max = max(z_min, a.z_m * (1.0 + qz_eff))
            z_endpoints = (z_min, z_max) if (self.conformal and qz_eff > 1e-6) else (z_min,)
            h_r = hx - (a.x_norm + inflate)
            h_l = (a.x_norm - inflate) + hx
            h_b = hy - (a.y_norm + inflate)
            h_t = (a.y_norm - inflate) + hy
            for ze in z_endpoints:
                constraints.append({
                    "type": "ineq",
                    "fun": lambda z, ax=a.x_norm, ze=ze, h=h_r: float((z[0] - ax * z[2]) / ze + self.cbf_gamma * h + z[3]),
                })
                constraints.append({
                    "type": "ineq",
                    "fun": lambda z, ax=a.x_norm, ze=ze, h=h_l: float((-z[0] + ax * z[2]) / ze + self.cbf_gamma * h + z[3]),
                })
                constraints.append({
                    "type": "ineq",
                    "fun": lambda z, ay=a.y_norm, ze=ze, h=h_b: float((z[1] - ay * z[2]) / ze + self.cbf_gamma * h + z[3]),
                })
                constraints.append({
                    "type": "ineq",
                    "fun": lambda z, ay=a.y_norm, ze=ze, h=h_t: float((-z[1] + ay * z[2]) / ze + self.cbf_gamma * h + z[3]),
                })

        bounds = [
            (-self.max_vel_m_s, self.max_vel_m_s),
            (-self.max_vel_m_s, self.max_vel_m_s),
            (-self.max_vel_m_s, self.max_vel_m_s),
            (0.0, 5.0),
        ]
        x0 = np.array([u_nom[0], u_nom[1], 0.0, 0.0], dtype=np.float64)
        res = minimize(obj, x0, jac=jac, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 30, "ftol": 1e-5})

        u_opt = res.x[:3] if res.success else np.zeros(3)
        slack = float(res.x[3]) if res.success else 1.0
        lat = (time.perf_counter() - t0) * 1000.0
        status = "CERTIFIED" if (res.success and slack < 1e-3) else "DEGRADED_BEST_EFFORT"
        action = "PullBack" if u_opt[2] < -0.005 else ("CenterTool" if np.linalg.norm(u_opt[:2]) > 1e-4 else "Hold")
        return BaselineOutput(
            method=self.method_name,
            cmd_vx_vy_vz=(float(u_opt[0]), float(u_opt[1]), float(u_opt[2])),
            status_tag=status,
            action=action,
            latency_ms=round(lat, 4),
            slack_used=round(slack, 5),
        )


def run_baseline_step(
    method: str,
    tool_x_norm: Tuple[float, float],
    tool_z_m: float,
    protected_anchors: Sequence[ProtectedAnchor3D],
    all_anchors: Sequence[ProtectedAnchor3D],
    q_seg: float,
    eps_dyn: float,
    q_z: float,
    abstained: bool = False,
    oar_alert_tier: str = "NONE",
    min_oar_dist_m: Optional[float] = None,
    shield: Optional[ConformalSafetyShield] = None,
) -> BaselineOutput:
    """Unified dispatcher for B1, B2, B3a, B3b, EXT-1a, EXT-1b, and Ours."""
    sh = shield or ConformalSafetyShield()
    t0 = time.perf_counter()
    tz = max(float(tool_z_m), 0.04)

    if method == "B1":
        vx, vy, vz = sh._clip_vel(sh.ibvs_gain * tool_x_norm[0] * tz, sh.ibvs_gain * tool_x_norm[1] * tz, 0.0)
        return BaselineOutput("B1", (vx, vy, vz), "UNCHECKED", "CenterTool", (time.perf_counter() - t0) * 1000.0)

    if method == "B2":
        if abstained:
            return BaselineOutput("B2", (0.0, 0.0, 0.0), "ABSTAINED", "Hold", (time.perf_counter() - t0) * 1000.0)
        vx, vy, vz = sh._clip_vel(sh.ibvs_gain * tool_x_norm[0] * tz, sh.ibvs_gain * tool_x_norm[1] * tz, 0.0)
        return BaselineOutput("B2", (vx, vy, vz), "UNCHECKED", "CenterTool", (time.perf_counter() - t0) * 1000.0)

    if method == "B3a":
        dec = sh.select_action(tool_x_norm, tool_z_m, protected_anchors, 0.0, 0.0, 0.0, abstained=abstained, oar_alert_tier=oar_alert_tier, min_oar_dist_m=min_oar_dist_m)
        return BaselineOutput("B3a", dec.cmd_vx_vy_vz, dec.status_tag, dec.action, dec.filter_latency_ms)

    if method == "B3b":
        dec = sh.select_action(tool_x_norm, tool_z_m, all_anchors, q_seg, eps_dyn, q_z, abstained=abstained)
        return BaselineOutput("B3b", dec.cmd_vx_vy_vz, dec.status_tag, dec.action, dec.filter_latency_ms)

    if method == "EXT-1a":
        qp = CBFQPController(conformal=False, fx=sh.fx, fy=sh.fy, width=sh.width, height=sh.height, safe_border_frac=sh.safe_border_frac)
        return qp.compute(tool_x_norm, tool_z_m, protected_anchors, 0.0, 0.0, 0.0, abstained=False)

    if method == "EXT-1b":
        qp = CBFQPController(conformal=True, fx=sh.fx, fy=sh.fy, width=sh.width, height=sh.height, safe_border_frac=sh.safe_border_frac)
        return qp.compute(tool_x_norm, tool_z_m, protected_anchors, q_seg, eps_dyn, q_z, abstained=abstained)

    if method == "Ours":
        dec = sh.select_action(tool_x_norm, tool_z_m, protected_anchors, q_seg, eps_dyn, q_z, abstained=abstained, oar_alert_tier=oar_alert_tier, min_oar_dist_m=min_oar_dist_m)
        return BaselineOutput("Ours", dec.cmd_vx_vy_vz, dec.status_tag, dec.action, dec.filter_latency_ms)

    raise ValueError(f"Unknown method: {method}")
