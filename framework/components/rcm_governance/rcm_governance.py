"""T15: RCM Twist Scaling, Recovery-Only Hysteresis & Clinical Governance (`rcm_governance.py`).

Implements:
  1. Uniform scalar twist scaling preserving exact RCM shaft coupling (`e_RCM <= 1.0 mm`).
  2. Recovery-only `0.3 s` dwell hysteresis:
     - Escalations (`CenterTool -> MultiOrganReframe -> PullBack -> Hold -> SafeRetreat/ABSTAINED`)
       execute IMMEDIATELY (0 ms delay).
     - Recoveries (moving toward less conservative actions) require `0.3 s` continuous
       safe dwell before switching back.
  3. `1.5 s` `MANUAL_TAKEOVER_REQUIRED` timeout during persistent `Hold`/`ABSTAINED`
     (or immediate if tool exits frozen FoV), requiring explicit surgeon reset once
     `view_quality` returns to `CLEAR`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

ACTION_SEVERITY = {
    "CenterTool": 0,
    "MultiOrganReframe": 1,
    "PullBack": 2,
    "Hold": 3,
    "SafeRetreat": 4,
    "ABSTAINED": 5,
    "MANUAL_TAKEOVER_REQUIRED": 6,
}


@dataclass
class GovernanceOutput:
    effective_action: str
    status_tag: str
    scaled_twist: Tuple[float, float, float, float, float, float]
    twist_scale: float
    predicted_rcm_mm: float
    manual_takeover_required: bool
    hysteresis_blocked_recovery: bool


class RCMGovernanceController:
    """Enforces RCM <= 1.0 mm, 0.3 s recovery-only hysteresis, and 1.5 s takeover."""

    def __init__(
        self,
        rcm_limit_mm: float = 1.0,
        recovery_dwell_s: float = 0.3,
        takeover_timeout_s: float = 1.5,
    ) -> None:
        self.rcm_limit_mm = float(rcm_limit_mm)
        self.recovery_dwell_s = float(recovery_dwell_s)
        self.takeover_timeout_s = float(takeover_timeout_s)

        self._current_action: str = "CenterTool"
        self._last_twist: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self._recovery_candidate: Optional[str] = None
        self._recovery_start_s: Optional[float] = None
        self._hold_abstain_start_s: Optional[float] = None
        self._manual_takeover: bool = False

    def uniform_scalar_twist_scale(
        self,
        twist_6d: Tuple[float, float, float, float, float, float],
        current_rcm_mm: float,
        rcm_sensitivity_mm_per_unit: float = 2.0,
        dt_s: float = 0.05,
    ) -> Tuple[Tuple[float, float, float, float, float, float], float, float]:
        """Uniformly scale 6D twist so predicted RCM deviation stays <= rcm_limit_mm."""
        vec = np.asarray(twist_6d, dtype=np.float64)
        speed = float(np.linalg.norm(vec))
        if current_rcm_mm >= self.rcm_limit_mm:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0, float(current_rcm_mm)

        delta_rcm = speed * float(rcm_sensitivity_mm_per_unit) * float(dt_s)
        predicted = current_rcm_mm + delta_rcm
        if predicted <= self.rcm_limit_mm or delta_rcm <= 1e-12:
            return tuple(float(x) for x in vec), 1.0, float(predicted)

        headroom = max(0.0, self.rcm_limit_mm - current_rcm_mm)
        scale = float(np.clip(headroom / delta_rcm, 0.0, 1.0))
        scaled = vec * scale
        return tuple(float(x) for x in scaled), round(scale, 5), round(current_rcm_mm + delta_rcm * scale, 5)

    def confirm_surgeon_recovery(self, view_is_clear: bool) -> bool:
        """Explicit surgeon console clutch-release confirmation to exit MANUAL_TAKEOVER_REQUIRED."""
        if not view_is_clear:
            return False
        self._manual_takeover = False
        self._hold_abstain_start_s = None
        self._current_action = "Hold"
        self._last_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self._recovery_candidate = None
        self._recovery_start_s = None
        return True

    def step(
        self,
        proposed_action: str,
        status_tag: str,
        proposed_twist_6d: Tuple[float, float, float, float, float, float],
        current_rcm_mm: float,
        now_s: float,
        tool_in_fov: bool = True,
        dt_s: float = 0.05,
    ) -> GovernanceOutput:
        # 1. If already in MANUAL_TAKEOVER_REQUIRED, stay halted until explicit surgeon reset
        if self._manual_takeover:
            return GovernanceOutput(
                effective_action="Hold",
                status_tag="MANUAL_TAKEOVER_REQUIRED",
                scaled_twist=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                twist_scale=0.0,
                predicted_rcm_mm=float(current_rcm_mm),
                manual_takeover_required=True,
                hysteresis_blocked_recovery=False,
            )

        # 2. Recovery-only 0.3 s dwell hysteresis
        # Treat ABSTAINED status as highest pre-takeover severity (5) so it overrides SafeRetreat (4) immediately
        effective_proposed = "ABSTAINED" if status_tag == "ABSTAINED" else proposed_action
        cur_sev = ACTION_SEVERITY.get(self._current_action, 0)
        prop_sev = ACTION_SEVERITY.get(effective_proposed, 0)
        blocked_recovery = False

        if prop_sev >= cur_sev:
            # Escalation or equal severity -> immediate transition (0 ms delay)
            self._current_action = effective_proposed
            self._recovery_candidate = None
            self._recovery_start_s = None
            self._last_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0) if effective_proposed in ("Hold", "ABSTAINED") else proposed_twist_6d
        else:
            # Recovery transition -> require continuous recovery_dwell_s
            if self._recovery_candidate != effective_proposed:
                self._recovery_candidate = effective_proposed
                self._recovery_start_s = now_s
                blocked_recovery = True
            elif self._recovery_start_s is not None and (now_s - self._recovery_start_s) >= self.recovery_dwell_s:
                self._current_action = effective_proposed
                self._recovery_candidate = None
                self._recovery_start_s = None
                self._last_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0) if effective_proposed in ("Hold", "ABSTAINED") else proposed_twist_6d
            else:
                blocked_recovery = True

        eff_action = "Hold" if self._current_action == "ABSTAINED" else self._current_action

        # 3. 1.5 s takeover timeout during Hold/ABSTAINED (or immediate if tool exits frozen FoV)
        is_frozen = (eff_action == "Hold") or (status_tag == "ABSTAINED") or (self._current_action == "ABSTAINED")
        if is_frozen:
            if not tool_in_fov:
                self._manual_takeover = True
            else:
                if self._hold_abstain_start_s is None:
                    self._hold_abstain_start_s = now_s
                elif (now_s - self._hold_abstain_start_s) >= self.takeover_timeout_s:
                    self._manual_takeover = True
        else:
            self._hold_abstain_start_s = None

        if self._manual_takeover:
            self._last_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            return GovernanceOutput(
                effective_action="Hold",
                status_tag="MANUAL_TAKEOVER_REQUIRED",
                scaled_twist=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                twist_scale=0.0,
                predicted_rcm_mm=float(current_rcm_mm),
                manual_takeover_required=True,
                hysteresis_blocked_recovery=blocked_recovery,
            )

        # 4. Uniform scalar twist scaling for RCM <= 1.0 mm
        # When hysteresis blocks recovery, execute the held conservative twist (never the unapproved proposed twist)
        if eff_action == "Hold" or self._current_action == "ABSTAINED":
            twist_in = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        elif blocked_recovery:
            twist_in = self._last_twist
        else:
            twist_in = proposed_twist_6d
        scaled_twist, scale, pred_rcm = self.uniform_scalar_twist_scale(
            twist_in, current_rcm_mm=current_rcm_mm, dt_s=dt_s
        )
        return GovernanceOutput(
            effective_action=eff_action,
            status_tag=status_tag,
            scaled_twist=scaled_twist,
            twist_scale=scale,
            predicted_rcm_mm=pred_rcm,
            manual_takeover_required=False,
            hysteresis_blocked_recovery=blocked_recovery,
        )

    def adaptive_rcm_scales(
        self,
        rcm_mm: float,
        warn_mm: float = 0.4,
        hard_mm: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Return (vel_scale, drift_comp_scale) throttling velocity and boosting drift correction as RCM grows."""
        lim = self.rcm_limit_mm if hard_mm is None else float(hard_mm)
        if rcm_mm <= warn_mm:
            return 1.0, 1.0
        t = min((float(rcm_mm) - float(warn_mm)) / max(lim - float(warn_mm), 1e-6), 1.0)
        return float(1.0 - t * 0.85), float(1.0 + t * 2.0)

    def compute_a3_pivot_twist_base(
        self,
        v_cam_optical_m_s: Sequence[float],
        r_cam_to_base: np.ndarray,
        p_cam_base: np.ndarray,
        p_ee_base: np.ndarray,
        world_rcm_base: np.ndarray,
        k_drift: float = 3.0,
        max_corr_m_s: float = 0.025,
        warn_mm: float = 0.4,
    ) -> Tuple[np.ndarray, float, float]:
        """A3_Pivot_Drift_AdaptVel: compute 6D EE twist in robot base frame with active RCM drift feedback."""
        shaft_dir = r_cam_to_base @ np.array([0.0, 0.0, 1.0], dtype=float)
        vec = world_rcm_base - p_cam_base
        closest = p_cam_base + float(np.dot(vec, shaft_dir)) * shaft_dir
        e_rcm = world_rcm_base - closest
        rcm_mm = float(np.linalg.norm(e_rcm) * 1000.0)

        vel_scale, comp_scale = self.adaptive_rcm_scales(rcm_mm, warn_mm=warn_mm)
        v_cam_world = (r_cam_to_base @ np.asarray(v_cam_optical_m_s, dtype=float)) * vel_scale
        r_ee = world_rcm_base - p_cam_base
        r_ee_mag = float(np.linalg.norm(r_ee))
        if r_ee_mag > 1e-4:
            r_ee_hat = r_ee / r_ee_mag
            w_pivot = np.cross(v_cam_world, r_ee) / (r_ee_mag ** 2)
            v_ins = float(np.dot(v_cam_world, r_ee_hat)) * r_ee_hat
            v_cam_des = v_ins - np.cross(w_pivot, r_ee)
            rcm_corr = (float(k_drift) * comp_scale) * e_rcm
            rm = float(np.linalg.norm(rcm_corr))
            max_corr = float(max_corr_m_s) * comp_scale
            if rm > max_corr and rm > 1e-9:
                rcm_corr = rcm_corr * (max_corr / rm)
            v_cam_des = v_cam_des + rcm_corr
        else:
            v_cam_des = v_cam_world
            w_pivot = np.zeros(3, dtype=float)
        v_ee_link = v_cam_des - np.cross(w_pivot, p_cam_base - p_ee_base)
        return np.concatenate([v_ee_link, w_pivot]), rcm_mm, vel_scale

    def reset(self) -> None:
        self._current_action = "CenterTool"
        self._last_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self._recovery_candidate = None
        self._recovery_start_s = None
        self._hold_abstain_start_s = None
        self._manual_takeover = False
