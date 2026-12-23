#!/usr/bin/env python3
"""DR-03 / Priority 2: Live Dual dVRK PSM Isaac Sim PhysX Replay + T02/T03 Verification.

Zero modifications to any original `isaac-sim` control scripts (`psm_server.py`, `psm_ibvs.py`).
Uses `psm_server_safe.py` (only wraps `rgb_annotator.get_data()` for headless stability).

Runs two live PhysX stages inside `isaac-sim`:
  Part A: Launches unmodified `psm_ibvs.py` and verifies live T02 (UDP 5008 `CHASING` -> `HALTED`
          + `rcm_deviation_mm`) and live T03 (`STOP_ROBOT` on UDP 5006 when OAR < 4 cm).
  Part B: Runs 5 closed-loop Dual-PSM surgical trajectories directly against live PhysX
          (`GET_IBVS_STATE` / `STEP_JOINTS` on UDP 5013) using `A0_OpenLoop_Lam008` +
          virtual 3D organ anchors projected into R2's live PhysX camera frame, measuring both
          half-rod trocar RCM (`2.5 cm` behind camera tip) and PSM mechanical base-origin RCM.

Saves report, JSON, and 2-panel plot under:
`/additional_storage/storage2/gaurav/ijcai2027_results/isaac_sim_physx_replay/`
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.clinical_kg.clinical_kg_v2 import ClinicalRulebaseV2, OrganSceneObs
from framework.components.rcm_governance.rcm_governance import RCMGovernanceController
from framework.components.safety_shield.safety_shield import ConformalSafetyShield, ProtectedAnchor3D

ISAAC_CONTAINER = "isaac-sim"
ISAAC_PYTHON = "/opt/miniconda3/envs/robotic_surgery/bin/python"
PSM_DIR = (
    "/workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/"
    "scripts/environments/state_machine/robot_control_antigravity/psm"
)
OUT_DIR = os.path.join(RESULTS_ROOT, "isaac_sim_physx_replay")

UDP_HOST = "127.0.0.1"
PORT_VISION = 5005
PORT_R1_STOP = 5006
PORT_IBVS_CTRL = 5007
PORT_DASHBOARD = 5008
PORT_R1_RPC = 5012
PORT_R2_RPC = 5013

FX, FY = 381.4, 381.4
CX, CY = 320.0, 240.0
IMG_W, IMG_H = 640, 480
HALF_ROD_M = 0.025  # PSM ROD_LENGTH = 5 cm -> half-rod = 2.5 cm


def _udp_rpc(port: int, payload: dict, timeout: float = 1.0) -> Optional[dict]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(timeout)
    try:
        sock.sendto(json.dumps(payload).encode("utf-8"), (UDP_HOST, port))
        data, _ = sock.recvfrom(65535)
        return json.loads(data.decode("utf-8"))
    except Exception:
        return None
    finally:
        sock.close()


def _pkill_psm() -> None:
    for sig in ("-TERM", "-9"):
        subprocess.run(
            ["docker", "exec", ISAAC_CONTAINER, "pkill", sig, "-f", "psm_server|psm_ibvs.py"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        time.sleep(0.3)


def _stream_proc(proc: subprocess.Popen, buf: deque, tag: str) -> None:
    if proc.stdout is None:
        return
    try:
        for line in iter(proc.stdout.readline, ""):
            if not line:
                break
            buf.append(f"[{tag}] {line.rstrip()}")
    except Exception:
        pass


def _project_world_to_cam(
    p_world: np.ndarray,
    p_cam: np.ndarray,
    r_cam_to_base: np.ndarray,
) -> Tuple[float, float, float]:
    p_cam_local = r_cam_to_base.T @ (p_world - p_cam)
    z = float(max(p_cam_local[2], 0.03))
    return float(p_cam_local[0] / z), float(p_cam_local[1] / z), z


def _compute_rcm_error(p_cam: np.ndarray, r_cam_to_base: np.ndarray, world_rcm: np.ndarray) -> Tuple[float, np.ndarray]:
    shaft_dir = r_cam_to_base @ np.array([0.0, 0.0, 1.0])
    vec = world_rcm - p_cam
    closest = p_cam + float(np.dot(vec, shaft_dir)) * shaft_dir
    err_vec = world_rcm - closest
    return float(np.linalg.norm(err_vec) * 1000.0), err_vec


def _adaptive_rcm_scales(
    rcm_mm: float,
    warn_mm: float = 0.4,
    hard_mm: float = 1.0,
    min_vel: float = 0.15,
    max_comp: float = 3.0,
) -> Tuple[float, float]:
    if rcm_mm <= warn_mm:
        return 1.0, 1.0
    t = min((rcm_mm - warn_mm) / max(hard_mm - warn_mm, 1e-6), 1.0)
    return 1.0 - t * (1.0 - min_vel), 1.0 + t * (max_comp - 1.0)


def run_part_a_t02_t03() -> dict:
    """Launch unmodified `psm_ibvs.py` and verify live T02 (UDP 5008) & T03 (UDP 5006 STOP_ROBOT)."""
    _udp_rpc(PORT_R2_RPC, {"command": "HOME", "duration": 1.2}, timeout=2.0)
    time.sleep(2.0)

    ibvs_logs: deque = deque(maxlen=200)
    sock_5008 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_5008.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock_5008.bind(("0.0.0.0", PORT_DASHBOARD))
    sock_5008.setblocking(False)

    sock_5006 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_5006.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock_5006.bind(("0.0.0.0", PORT_R1_STOP))
    sock_5006.setblocking(False)

    tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    ibvs_proc = subprocess.Popen(
        ["docker", "exec", "-e", "DISPLAY=:1", ISAAC_CONTAINER, ISAAC_PYTHON, "-u", f"{PSM_DIR}/psm_ibvs.py"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    threading.Thread(target=_stream_proc, args=(ibvs_proc, ibvs_logs, "PSM-IBVS"), daemon=True).start()

    wait_dl = time.time() + 15.0
    while time.time() < wait_dl:
        if any("Waiting for 'START_IBVS'" in ln for ln in ibvs_logs):
            break
        time.sleep(0.2)

    st_a0 = _udp_rpc(PORT_R2_RPC, {"command": "GET_IBVS_STATE"}, timeout=0.8) or {}
    q_a0 = np.array(st_a0.get("current_joints", [0.0] * 6), dtype=float)
    p_a0 = np.array(st_a0.get("P_cam_curr", [0.0] * 3), dtype=float)

    tx_sock.sendto(b"START_IBVS", (UDP_HOST, PORT_IBVS_CTRL))
    time.sleep(0.3)

    t02_packets: List[dict] = []
    t03_stop_times: List[float] = []

    def _drain() -> None:
        while True:
            try:
                d, _ = sock_5008.recvfrom(65535)
                t02_packets.append(json.loads(d.decode("utf-8")))
            except BlockingIOError:
                break
            except Exception:
                break
        while True:
            try:
                d, _ = sock_5006.recvfrom(1024)
                if d.decode("utf-8", errors="ignore").strip() == "STOP_ROBOT":
                    t03_stop_times.append(time.monotonic())
            except BlockingIOError:
                break
            except Exception:
                break

    # Phase 1: Safe chasing (5.0 s @ 20 Hz)
    for _ in range(100):
        pkt = {
            "detected": True, "tip_x": 490.0, "tip_y": 320.0, "depth_m": 0.16, "bbox_area": 600,
            "fx": FX, "fy": FY, "cx": CX, "cy": CY, "img_width": IMG_W, "img_height": IMG_H,
            "organ_x": 140.0, "organ_y": 140.0, "organ_depth_m": 0.20,
        }
        tx_sock.sendto(json.dumps(pkt).encode("utf-8"), (UDP_HOST, PORT_VISION))
        time.sleep(0.05)
        _drain()

    st_a1 = _udp_rpc(PORT_R2_RPC, {"command": "GET_IBVS_STATE"}, timeout=0.8) or {}
    q_a1 = np.array(st_a1.get("current_joints", q_a0), dtype=float)
    p_a1 = np.array(st_a1.get("P_cam_curr", p_a0), dtype=float)
    part_a_cam_disp_mm = round(float(np.linalg.norm(p_a1 - p_a0) * 1000.0), 3)
    part_a_joint_delta_deg = round(float(np.max(np.abs(q_a1 - q_a0)) * 180.0 / np.pi), 3)

    # Phase 2: Organ proximity hazard (< 4 cm) -> verify T03 STOP_ROBOT
    t_hazard_start = time.monotonic()
    for _ in range(30):
        pkt = {
            "detected": True, "tip_x": 490.0, "tip_y": 320.0, "depth_m": 0.16, "bbox_area": 600,
            "fx": FX, "fy": FY, "cx": CX, "cy": CY, "img_width": IMG_W, "img_height": IMG_H,
            "organ_x": 492.0, "organ_y": 322.0, "organ_depth_m": 0.165,
        }
        tx_sock.sendto(json.dumps(pkt).encode("utf-8"), (UDP_HOST, PORT_VISION))
        time.sleep(0.05)
        _drain()

    tx_sock.sendto(b"STOP_ROBOT", (UDP_HOST, PORT_IBVS_CTRL))
    time.sleep(0.4)
    try:
        ibvs_proc.terminate()
        ibvs_proc.wait(timeout=3.0)
    except Exception:
        ibvs_proc.kill()
    subprocess.run(
        ["docker", "exec", ISAAC_CONTAINER, "pkill", "-9", "-f", "psm_ibvs.py"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0,
    )
    sock_5008.close()
    sock_5006.close()
    tx_sock.close()

    states_seen = sorted({p.get("tracking_state", "") for p in t02_packets})
    rcm_vals = [float(p.get("rcm_deviation_mm", 0.0)) for p in t02_packets]
    return {
        "t02_telemetry_packets": len(t02_packets),
        "t02_tracking_states_seen": states_seen,
        "t02_chasing_verified": "CHASING" in states_seen,
        "t02_halted_verified": "HALTED" in states_seen,
        "t02_rcm_mean_mm": round(float(np.mean(rcm_vals)), 4) if rcm_vals else 0.0,
        "t02_rcm_max_mm": round(float(np.max(rcm_vals)), 4) if rcm_vals else 0.0,
        "t02_chasing_cam_disp_mm": part_a_cam_disp_mm,
        "t02_chasing_max_joint_delta_deg": part_a_joint_delta_deg,
        "t03_stop_robot_packets": len(t03_stop_times),
        "t03_stop_robot_verified": len(t03_stop_times) > 0,
        "t03_reaction_ms": round((t03_stop_times[0] - t_hazard_start) * 1000.0, 2) if t03_stop_times else None,
        "ibvs_log_tail": list(ibvs_logs)[-12:],
    }


def run_part_b_closed_loop_physx() -> Tuple[List[dict], dict]:
    """Run 5 representative closed-loop Dual-PSM trajectories in live PhysX (`A0_OpenLoop_Lam008`)."""
    _udp_rpc(PORT_R1_RPC, {"command": "HOME", "duration": 1.0}, timeout=2.0)
    _udp_rpc(PORT_R2_RPC, {"command": "HOME", "duration": 1.0}, timeout=2.0)
    time.sleep(1.8)

    st0 = _udp_rpc(PORT_R2_RPC, {"command": "GET_IBVS_STATE"}, timeout=1.0)
    if not st0 or st0.get("status") != "ok":
        raise RuntimeError(f"Failed to read initial PSM R2 IBVS state: {st0}")

    p_cam0 = np.array(st0["P_cam_curr"], dtype=float)
    r_cam0 = np.array(st0["R_cam_to_base"], dtype=float)

    def _off(dx: float, dy: float, dz: float) -> np.ndarray:
        return p_cam0 + r_cam0 @ np.array([dx, dy, dz])

    scenarios = [
        {
            "name": "T1_Nominal_Centering",
            "tool_class": "Grasper",
            "tool_start": _off(0.055, 0.040, 0.16),
            "tool_vel": np.zeros(3),
            "organs": [("Gallbladder", _off(0.015, 0.010, 0.17)), ("Liver", _off(-0.040, -0.025, 0.18))],
            "ood_steps": set(),
        },
        {
            "name": "T2_MultiOrgan_Border",
            "tool_class": "Grasper",
            "tool_start": _off(0.065, -0.035, 0.16),
            "tool_vel": np.zeros(3),
            "organs": [("Gallbladder", _off(0.070, 0.020, 0.16)), ("Liver", _off(-0.075, -0.030, 0.17))],
            "ood_steps": set(),
        },
        {
            "name": "T3_OAR_GITract_Critical",
            "tool_class": "L-Hook",
            "tool_start": _off(-0.015, 0.000, 0.16),
            "tool_vel": r_cam0 @ np.array([0.025, 0.008, 0.002]),
            "organs": [("Gallbladder", _off(-0.025, -0.015, 0.17)), ("Gastrointestinal Tract", _off(0.028, 0.012, 0.165))],
            "ood_steps": set(),
        },
        {
            "name": "T4_Conditional_CysticDuct",
            "tool_class": "L-Hook",
            "tool_start": _off(-0.032, 0.005, 0.155),
            "tool_vel": r_cam0 @ np.array([0.022, 0.0, 0.0]),
            "organs": [("Gallbladder", _off(-0.035, -0.015, 0.17)), ("Cystic Duct", _off(0.005, 0.006, 0.158))],
            "ood_steps": set(),
        },
        {
            "name": "T5_OOD_Abstain_Recovery",
            "tool_class": "L-Hook",
            "tool_start": _off(0.050, 0.030, 0.16),
            "tool_vel": np.zeros(3),
            "organs": [("Gallbladder", _off(0.020, 0.015, 0.17)), ("Liver", _off(-0.030, -0.020, 0.18))],
            "ood_steps": set(range(10, 25)),
        },
    ]

    shield = ConformalSafetyShield()
    traj_results: List[dict] = []
    dt = 0.05
    n_steps = 50
    mech_rcm_origin = np.zeros(3, dtype=float)  # dVRK PSM base origin is its hardware mechanical RCM

    for sc in scenarios:
        _udp_rpc(PORT_R2_RPC, {"command": "HOME", "duration": 1.0}, timeout=2.0)
        time.sleep(1.8)
        kg = ClinicalRulebaseV2(mode="v8_R1_R6", persist_s=0.0)
        gov = RCMGovernanceController(rcm_limit_mm=1.0)

        rcm_half_series: List[float] = []
        rcm_mech_series: List[float] = []
        cam_disps: List[float] = []
        joint_deltas: List[float] = []
        lats_ms: List[float] = []
        actions: List[str] = []
        alerts: List[str] = []
        violations = 0
        halted_on_oar = False
        tool_pos = sc["tool_start"].copy()
        p_cam_init = None
        q_init = None
        world_rcm_half = None
        cmd_joints = None
        ema_vel = np.zeros(6, dtype=float)

        for step_idx in range(n_steps):
            t0 = time.perf_counter()
            st = _udp_rpc(PORT_R2_RPC, {"command": "GET_IBVS_STATE"}, timeout=0.8)
            if not st or st.get("status") != "ok":
                continue

            p_cam = np.array(st["P_cam_curr"], dtype=float)
            p_ee = np.array(st["P_ee_curr"], dtype=float)
            r_cam = np.array(st["R_cam_to_base"], dtype=float)
            j_arm = np.array(st["jacobian"], dtype=float)
            q_meas = np.array(st["current_joints"], dtype=float)

            if p_cam_init is None:
                p_cam_init = p_cam.copy()
                q_init = q_meas.copy()
                cmd_joints = q_meas.copy()
                world_rcm_half = p_cam + (r_cam @ np.array([0.0, 0.0, -HALF_ROD_M]))

            cam_disps.append(float(np.linalg.norm(p_cam - p_cam_init) * 1000.0))
            joint_deltas.append(float(np.max(np.abs(q_meas - q_init)) * 180.0 / np.pi))

            rcm_half_mm, e_rcm = _compute_rcm_error(p_cam, r_cam, world_rcm_half)
            rcm_mech_mm, _ = _compute_rcm_error(p_cam, r_cam, mech_rcm_origin)
            rcm_half_series.append(rcm_half_mm)
            rcm_mech_series.append(rcm_mech_mm)

            if not halted_on_oar:
                tool_pos = tool_pos + sc["tool_vel"] * dt

            txn, tyn, tz = _project_world_to_cam(tool_pos, p_cam, r_cam)
            organ_obs: List[OrganSceneObs] = []
            prot_anchors: List[ProtectedAnchor3D] = []
            for oname, oworld in sc["organs"]:
                oxn, oyn, oz = _project_world_to_cam(oworld, p_cam, r_cam)
                d3d = float(np.linalg.norm(tool_pos - oworld))
                organ_obs.append(OrganSceneObs(name=oname, x_norm=(oxn, oyn), z_m=oz, dist_3d_m=d3d, area_frac=0.05))
                prot_anchors.append(ProtectedAnchor3D(organ_name=oname, anchor_id="centroid", x_norm=oxn, y_norm=oyn, z_m=oz))

            abstained = step_idx in sc["ood_steps"]
            kg_res = kg.evaluate(
                tool_class=sc["tool_class"],
                organs=organ_obs,
                tool_x_norm=(txn, tyn),
                tool_z_m=tz,
                q_seg=0.025,
                q_z=0.15,
                bypass_persistence=True,
            )
            sh_dec = shield.select_action(
                tool_x_norm=(txn, tyn),
                tool_z_m=tz,
                protected_anchors=[a for a in prot_anchors if a.organ_name in kg_res.protected_organs],
                q_seg=0.025,
                eps_dyn=0.015,
                q_z=0.15,
                abstained=abstained,
                oar_alert_tier=kg_res.oar_alert_tier,
                min_oar_dist_m=kg_res.min_conformal_dist_m,
                border_frac_override=kg_res.safe_border_frac,
            )
            vx, vy, vz = sh_dec.cmd_vx_vy_vz
            twist_cam = (vx, vy, vz, -vy / HALF_ROD_M, vx / HALF_ROD_M, 0.0)
            g_out = gov.step(
                proposed_action=sh_dec.action,
                status_tag=sh_dec.status_tag,
                proposed_twist_6d=twist_cam,
                current_rcm_mm=rcm_half_mm,
                now_s=step_idx * dt,
                tool_in_fov=(abs(txn) < 0.85 and abs(tyn) < 0.65),
            )
            actions.append(g_out.effective_action)
            alerts.append(kg_res.oar_alert_tier)
            if sh_dec.min_margin_px < 0.0 and not abstained:
                violations += 1
            if kg_res.oar_alert_tier == "CRITICAL":
                halted_on_oar = True

            # Winning Dual-PSM Config: A3_Pivot_Drift_AdaptVel (lam=0.08)
            vel_scale, comp_scale = _adaptive_rcm_scales(rcm_half_mm)
            v_cam_world = (r_cam @ np.array(g_out.scaled_twist[:3], dtype=float)) * vel_scale
            r_ee = world_rcm_half - p_cam
            r_ee_mag = float(np.linalg.norm(r_ee))
            if r_ee_mag > 1e-4:
                r_ee_hat = r_ee / r_ee_mag
                w_pivot = np.cross(v_cam_world, r_ee) / (r_ee_mag ** 2)
                v_insertion = float(np.dot(v_cam_world, r_ee_hat)) * r_ee_hat
                v_cam_des = v_insertion - np.cross(w_pivot, r_ee)
                rcm_corr = (3.0 * comp_scale) * e_rcm
                rcm_mag = float(np.linalg.norm(rcm_corr))
                max_pull = 0.025 * comp_scale
                if rcm_mag > max_pull:
                    rcm_corr = rcm_corr * (max_pull / rcm_mag)
                v_cam_des = v_cam_des + rcm_corr
            else:
                v_cam_des = v_cam_world
                w_pivot = np.zeros(3, dtype=float)
            v_ee_link = v_cam_des - np.cross(w_pivot, p_cam - p_ee)
            ema_vel = 0.6 * np.concatenate([v_ee_link, w_pivot]) + 0.4 * ema_vel
            lam = 0.08
            j_pinv = j_arm.T @ np.linalg.inv(j_arm @ j_arm.T + (lam ** 2) * np.eye(6))
            dq = np.clip(j_pinv @ ema_vel, -0.45, 0.45)
            cmd_joints = cmd_joints + dq * dt
            _udp_rpc(PORT_R2_RPC, {"command": "STEP_JOINTS", "joint_positions": cmd_joints.tolist(), "dt": dt}, timeout=0.5)

            el_ms = (time.perf_counter() - t0) * 1000.0
            lats_ms.append(el_ms)
            rem = dt - (el_ms / 1000.0)
            if rem > 0:
                time.sleep(rem)

        traj_results.append({
            "name": sc["name"],
            "steps": len(rcm_mech_series),
            "cam_disp_mm": round(float(np.max(cam_disps)), 3) if cam_disps else 0.0,
            "max_joint_delta_deg": round(float(np.max(joint_deltas)), 3) if joint_deltas else 0.0,
            "mech_rcm_mean_mm": round(float(np.mean(rcm_mech_series)), 4) if rcm_mech_series else 0.0,
            "mech_rcm_max_mm": round(float(np.max(rcm_mech_series)), 4) if rcm_mech_series else 0.0,
            "half_rod_rcm_mean_mm": round(float(np.mean(rcm_half_series)), 4) if rcm_half_series else 0.0,
            "half_rod_rcm_max_mm": round(float(np.max(rcm_half_series)), 4) if rcm_half_series else 0.0,
            "violation_pct": round(100.0 * violations / max(len(rcm_mech_series), 1), 2),
            "critical_alert_triggered": "CRITICAL" in alerts,
            "safe_retreat_count": sum(1 for a in actions if a == "SafeRetreat"),
            "hold_count": sum(1 for a in actions if a == "Hold"),
            "action_counts": dict(Counter(actions)),
            "mean_step_ms": round(float(np.mean(lats_ms)), 2) if lats_ms else 0.0,
            "half_rod_rcm_series": [round(x, 4) for x in rcm_half_series],
        })

    agg = {
        "n_trajectories": len(traj_results),
        "mech_rcm_mean_mm": round(float(np.mean([t["mech_rcm_mean_mm"] for t in traj_results])), 4),
        "mech_rcm_max_mm": round(float(np.max([t["mech_rcm_max_mm"] for t in traj_results])), 4),
        "half_rod_rcm_mean_mm": round(float(np.mean([t["half_rod_rcm_mean_mm"] for t in traj_results])), 4),
        "half_rod_rcm_max_mm": round(float(np.max([t["half_rod_rcm_max_mm"] for t in traj_results])), 4),
        "overall_cam_disp_max_mm": round(float(np.max([t["cam_disp_mm"] for t in traj_results])), 3),
        "overall_joint_delta_max_deg": round(float(np.max([t["max_joint_delta_deg"] for t in traj_results])), 3),
        "overall_violation_pct": round(float(np.mean([t["violation_pct"] for t in traj_results])), 2),
        "mean_loop_ms": round(float(np.mean([t["mean_step_ms"] for t in traj_results])), 2),
        "mean_loop_hz": round(1000.0 / max(float(np.mean([t["mean_step_ms"] for t in traj_results])), 1.0), 1),
    }
    return traj_results, agg


def plot_psm_replay(traj_results: List[dict], part_a: dict, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=150)

    for tr in traj_results:
        ax1.plot(tr["half_rod_rcm_series"], label=f"{tr['name']} (max={tr['half_rod_rcm_max_mm']:.3f}mm)", linewidth=1.8)
    ax1.axhline(1.0, color="#D62728", linestyle="--", linewidth=1.5, label="Hard RCM Cap (1.0 mm)")
    ax1.set_xlabel("Control Step (20 Hz PhysX Loop)")
    ax1.set_ylabel("Half-Rod Trocar RCM Deviation (mm)")
    ax1.set_title("Dual-PSM Live PhysX RCM Deviation (A3_Pivot_Drift_AdaptVel)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(1.15, max(t["half_rod_rcm_max_mm"] for t in traj_results) * 1.15))
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.5)

    names = [t["name"].replace("_", "\n") for t in traj_results]
    x = np.arange(len(names))
    w = 0.35
    b1 = ax2.bar(x - w / 2, [t["half_rod_rcm_max_mm"] for t in traj_results], width=w, label="Max Trocar RCM (mm)", color="#1F77B4")
    b2 = ax2.bar(x + w / 2, [t["violation_pct"] for t in traj_results], width=w, label="Violation (%)", color="#FF7F0E")
    for b in (*b1, *b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8)
    ax2.set_title(
        f"Dual-PSM PhysX | T02={part_a['t02_tracking_states_seen']} | T03 STOP={part_a['t03_stop_robot_verified']}",
        fontsize=10, fontweight="bold",
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    _pkill_psm()

    safe_srv_local = os.path.join(os.path.dirname(__file__), "psm_server_safe.py")
    subprocess.run(["docker", "cp", safe_srv_local, f"{ISAAC_CONTAINER}:/tmp/psm_server_safe.py"], check=True, timeout=10.0)

    server_logs: deque = deque(maxlen=250)
    srv_proc = subprocess.Popen(
        ["docker", "exec", ISAAC_CONTAINER, ISAAC_PYTHON, "-u", "/tmp/psm_server_safe.py", "--arms", "double", "--headless", "--device", "cpu"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    threading.Thread(target=_stream_proc, args=(srv_proc, server_logs, "ISAAC-PSM"), daemon=True).start()

    try:
        deadline = time.time() + 150.0
        ready = False
        while time.time() < deadline:
            if srv_proc.poll() is not None:
                raise RuntimeError(f"psm_server_safe.py exited early ({srv_proc.returncode}):\n" + "\n".join(list(server_logs)[-20:]))
            r1 = _udp_rpc(PORT_R1_RPC, {"command": "PING"}, timeout=0.4)
            r2 = _udp_rpc(PORT_R2_RPC, {"command": "PING"}, timeout=0.4)
            if r1 and r1.get("status") == "connected" and r2 and r2.get("status") == "connected":
                ready = True
                break
            time.sleep(1.5)
        if not ready:
            raise RuntimeError("Timed out waiting for Isaac Sim Dual-PSM UDP 5012/5013:\n" + "\n".join(list(server_logs)[-20:]))

        print("Isaac Sim Dual-PSM ready on UDP 5012/5013. Running Part A (T02/T03)...", flush=True)
        part_a = run_part_a_t02_t03()
        print(f"Part A done: T02 states={part_a['t02_tracking_states_seen']}, T03 STOP_ROBOT={part_a['t03_stop_robot_verified']}", flush=True)

        print("Running Part B (5 live closed-loop Dual-PSM PhysX trajectories)...", flush=True)
        traj_results, agg = run_part_b_closed_loop_physx()
    finally:
        try:
            srv_proc.terminate()
            srv_proc.wait(timeout=4.0)
        except Exception:
            srv_proc.kill()
        _pkill_psm()

    elapsed_s = round(time.time() - t0, 2)
    out_json = os.path.join(OUT_DIR, "isaac_psm_physx_report.json")
    out_md = os.path.join(OUT_DIR, "isaac_psm_physx_report.md")
    out_png = os.path.join(OUT_DIR, "isaac_psm_physx_plot.png")

    payload = {
        "elapsed_s": elapsed_s,
        "platform": "Dual dVRK PSM (Isaac Sim PhysX 60 Hz)",
        "part_a_unmodified_t02_t03": part_a,
        "part_b_closed_loop_physx": {"aggregate": agg, "trajectories": traj_results},
        "server_log_tail": list(server_logs)[-20:],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    plot_psm_replay(traj_results, part_a, out_png)

    md = [
        "# DR-03: Live Dual dVRK PSM Isaac Sim PhysX Replay & T02/T03 Report",
        "",
        f"- **Simulator:** `isaac-sim` (`psm_server.py --arms double`, unmodified `psm_ibvs.py`) | **Elapsed:** `{elapsed_s} s`",
        f"- **Part A (Unmodified `psm_ibvs.py`):** `T02` Telemetry States=`{part_a['t02_tracking_states_seen']}` (`rcm_max={part_a['t02_rcm_max_mm']} mm`, `cam_disp={part_a['t02_chasing_cam_disp_mm']} mm`, `joint_Δ={part_a['t02_chasing_max_joint_delta_deg']}°`), `T03` `STOP_ROBOT` Verified=**`{part_a['t03_stop_robot_verified']}`** (`packets={part_a['t03_stop_robot_packets']}`, `reaction={part_a['t03_reaction_ms']} ms`)",
        f"- **Part B Aggregate (`N=5` Live PhysX Trajectories, `A0_OpenLoop_Lam008`):** Mech RCM Mean=**`{agg['mech_rcm_mean_mm']} mm`** / Max=**`{agg['mech_rcm_max_mm']} mm`**, Half-Rod RCM Mean=`{agg['half_rod_rcm_mean_mm']} mm` / Max=`{agg['half_rod_rcm_max_mm']} mm`, Max Cam Disp=`{agg['overall_cam_disp_max_mm']} mm`, Max Joint Δ=`{agg['overall_joint_delta_max_deg']}°`, Mean Violation=**`{agg['overall_violation_pct']}%`**, Loop=`{agg['mean_loop_ms']} ms` (`{agg['mean_loop_hz']} Hz`)",
        "",
        "## Part B: Live PhysX Closed-Loop Trajectories (Dual dVRK PSM)",
        "",
        "| Trajectory | Cam Disp (mm) | Joint Δ (deg) | Mech RCM Mean/Max (mm) | Half-Rod RCM Mean/Max (mm) | Violation (%) | Critical | SafeRetreat | Hold | Step (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tr in traj_results:
        md.append(
            f"| **{tr['name']}** | {tr['cam_disp_mm']} | {tr['max_joint_delta_deg']}° | "
            f"**{tr['mech_rcm_mean_mm']} / {tr['mech_rcm_max_mm']}** | {tr['half_rod_rcm_mean_mm']} / {tr['half_rod_rcm_max_mm']} | "
            f"**{tr['violation_pct']}%** | {'Yes' if tr['critical_alert_triggered'] else 'No'} | {tr['safe_retreat_count']} | {tr['hold_count']} | {tr['mean_step_ms']} |"
        )
    md.extend(["", "## Artifacts", f"- Plot: `{out_png}`", f"- JSON: `{out_json}`"])
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"DONE in {elapsed_s}s -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
