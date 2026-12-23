"""T02 & T03: Robot Telemetry Summary JSON Formatter & Organ-Proximity Critical Halt Guard.

Addresses the two verified live-code bugs from `04_MTP_RESULTS_AND_CODE_AUDIT.md`:
  - T02: Populates top-level `rcm_deviation_mm` and `tracking_state` in UDP 5008
    dashboard packets so `/telemetry/summary` reflects live RCM & state instead of
    silently defaulting to `0.0` / `"IDLE"`.
  - T03: Enforces hard organ-proximity critical halt when `dist_3d < 0.04 m`
    (4.0 cm) by halting R2 (`STOP`) and dispatching `STOP_ROBOT` to R1 (UDP 5006).
"""

from __future__ import annotations

import json
import socket
from dataclasses import dataclass
from typing import Callable, Optional


SAFE_ORGAN_PROXIMITY_M = 0.04
UDP_PORT_R1_IMITATION = 5006
UDP_PORT_DASHBOARD = 5008


@dataclass
class SafetyHaltDecision:
    should_halt_r2: bool
    should_stop_r1: bool
    reason: str
    tracking_state: str
    collision_alert: bool


def build_dashboard_telemetry_packet(
    collision_alert: bool,
    dist_cm: float,
    rcm_deviation_mm: float,
    tracking_state: str,
    log_msg: str,
    extra: Optional[dict] = None,
) -> dict:
    """Build a schema-compliant UDP 5008 telemetry packet for `/telemetry/summary`."""
    valid_states = {"IDLE", "CHASING", "HALTED", "SAFE_RETREAT", "ABSTAINED", "MANUAL_TAKEOVER"}
    state = tracking_state if tracking_state in valid_states else "IDLE"
    packet = {
        "collision_alert": bool(collision_alert),
        "dist_cm": round(float(dist_cm), 4),
        "rcm_deviation_mm": round(float(rcm_deviation_mm), 4),
        "tracking_state": state,
        "log_msg": str(log_msg),
    }
    if extra:
        packet.update(extra)
    return packet


def evaluate_critical_halt(
    dist_3d_m: Optional[float],
    rcm_error_mm: float,
    rcm_hard_mm: float = 8.0,
    safe_radius_m: float = SAFE_ORGAN_PROXIMITY_M,
) -> SafetyHaltDecision:
    """Evaluate hard RCM violation and organ-proximity critical halt (T03)."""
    if rcm_error_mm >= rcm_hard_mm:
        return SafetyHaltDecision(
            should_halt_r2=True,
            should_stop_r1=False,
            reason=f"RCM hard limit exceeded ({rcm_error_mm:.2f} mm >= {rcm_hard_mm:.2f} mm)",
            tracking_state="HALTED",
            collision_alert=True,
        )
    if dist_3d_m is not None and dist_3d_m < safe_radius_m:
        return SafetyHaltDecision(
            should_halt_r2=True,
            should_stop_r1=True,
            reason=f"Organ-proximity critical halt ({dist_3d_m*100.0:.2f} cm < {safe_radius_m*100.0:.2f} cm)",
            tracking_state="HALTED",
            collision_alert=True,
        )
    return SafetyHaltDecision(
        should_halt_r2=False,
        should_stop_r1=False,
        reason="NOMINAL",
        tracking_state="CHASING",
        collision_alert=False,
    )


def dispatch_dual_robot_halt(
    r2_stop_fn: Callable[[], None],
    udp_host: str = "127.0.0.1",
    r1_port: int = UDP_PORT_R1_IMITATION,
    dash_port: int = UDP_PORT_DASHBOARD,
    dist_cm: float = 0.0,
    rcm_deviation_mm: float = 0.0,
    reason: str = "Organ-proximity critical halt",
    sock: Optional[socket.socket] = None,
) -> dict:
    """Halt R2 immediately, send STOP_ROBOT to R1 on UDP 5006, and notify dashboard on UDP 5008."""
    r2_stop_fn()
    own_sock = sock is None
    s = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    packet = build_dashboard_telemetry_packet(
        collision_alert=True,
        dist_cm=dist_cm,
        rcm_deviation_mm=rcm_deviation_mm,
        tracking_state="HALTED",
        log_msg=f"[CRITICAL HALT] {reason} — halted R2 & sent STOP_ROBOT to R1",
    )
    try:
        s.sendto(b"STOP_ROBOT", (udp_host, r1_port))
        s.sendto(json.dumps(packet).encode("utf-8"), (udp_host, dash_port))
    finally:
        if own_sock:
            s.close()
    return packet
