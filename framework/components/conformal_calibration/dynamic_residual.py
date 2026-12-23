"""T11: Latency-Coupled Dynamic Residual `eps_dyn(dt_sys)` (Alternate / Lean Hybrid).

Directly couples measured per-component system latency `dt_sys` from T01
(`ComponentProfiler`) into the conformal safety margin:
    eps_dyn(dt_sys) = v_norm_q * dt_sys + 0.5 * a_norm_q * dt_sys^2 + eps_base

where:
  - `v_norm_q`: empirical q-th percentile (e.g. 95th/99th) of camera-compensated
    anchor speed in focal-normalized units/s (from CholecSeg8k / ImitateCholec)
  - `a_norm_q`: empirical acceleration upper bound (focal-normalized units/s^2)
  - `dt_sys`: measured end-to-end perception + tracking + network latency (s)
  - `eps_base`: residual measurement floor
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class DynamicResidualModel:
    v_norm_q: float      # focal-norm units / s
    a_norm_q: float      # focal-norm units / s^2
    eps_base: float      # focal-norm units
    quantile_pct: float  # e.g. 95.0 or 99.0

    def eps_dyn(self, dt_sys_s: float) -> float:
        """Compute latency-coupled dynamic residual eps_dyn(dt_sys) in focal-norm units."""
        dt = max(float(dt_sys_s), 0.0)
        return float(self.v_norm_q * dt + 0.5 * self.a_norm_q * (dt ** 2) + self.eps_base)

    def eps_dyn_px(self, dt_sys_s: float, focal_px: float = 381.4) -> float:
        return self.eps_dyn(dt_sys_s) * float(focal_px)

    def sweep_latencies(
        self,
        latencies_ms: Sequence[float] = (10.0, 25.0, 50.0, 80.0, 120.0, 200.0, 500.0),
        focal_px: float = 381.4,
    ) -> List[dict]:
        rows = []
        for ms in latencies_ms:
            dt_s = float(ms) / 1000.0
            en = self.eps_dyn(dt_s)
            rows.append({
                "dt_sys_ms": float(ms),
                "eps_dyn_norm": round(en, 6),
                "eps_dyn_px": round(en * focal_px, 3),
            })
        return rows


def fit_dynamic_residual_model(
    anchor_displacements_norm: Sequence[float],
    sample_dt_s: float = 0.04,
    quantile_pct: float = 95.0,
    eps_base: float = 0.002,
) -> DynamicResidualModel:
    """Estimate `v_norm_q` and `a_norm_q` from empirical frame-to-frame anchor displacements."""
    if sample_dt_s <= 0:
        raise ValueError("sample_dt_s must be > 0")
    disp = np.asarray(anchor_displacements_norm, dtype=np.float64)
    if disp.size == 0:
        return DynamicResidualModel(v_norm_q=0.12, a_norm_q=0.05, eps_base=eps_base, quantile_pct=quantile_pct)
    speeds = np.abs(disp) / sample_dt_s
    v_q = float(np.percentile(speeds, quantile_pct))
    if speeds.size >= 2:
        accels = np.abs(np.diff(speeds)) / sample_dt_s
        a_q = float(np.percentile(accels, quantile_pct))
    else:
        a_q = 0.0
    return DynamicResidualModel(
        v_norm_q=round(v_q, 6),
        a_norm_q=round(a_q, 6),
        eps_base=float(eps_base),
        quantile_pct=float(quantile_pct),
    )
