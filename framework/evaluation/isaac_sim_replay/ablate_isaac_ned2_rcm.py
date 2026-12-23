#!/usr/bin/env python3
"""6-Configuration Live PhysX RCM Ablation on Dual Niryo Ned2 (Half-Rod Trocar = 5.0 cm).

Tests the 4 RCM/IK fixes cleanly in a single `isaac-sim` session (no original scripts modified):
  - `A0_OpenLoop_Lam008`:       Open-loop RCMGovernanceController twist, lam=0.08, no pivot/drift/adapt
  - `A1_PivotOnly_Lam008`:      Closed-form RCM pivot + cam->ee transport, lam=0.08
  - `A2_Pivot_DriftComp`:       A1 + active clamped RCM drift comp (K=3.0, max_pull=0.025 m/s), lam=0.08
  - `A3_Pivot_Drift_AdaptVel`:  A2 + adaptive RCM velocity scaling (warn=0.4mm, hard=1.0mm), lam=0.08
  - `A4_All4_Lam008_Uniform`:   A3 + uniform joint-velocity clamping (max_dq=0.60 rad/s), lam=0.08
  - `A5_All4_Lam001_Uniform`:   A4 with lam=0.01 (isolates low Jacobian damping)

Saves outputs under `/additional_storage/storage2/gaurav/ijcai2027_results/isaac_sim_physx_replay/`:
  - `isaac_ned2_rcm_ablation.md`
  - `isaac_ned2_rcm_ablation.json`
  - `isaac_ned2_rcm_ablation.png`
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections import deque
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
OUT_DIR = os.path.join(RESULTS_ROOT, "isaac_sim_physx_replay")

UDP_HOST = "127.0.0.1"
PORT_R1_RPC = 5012
PORT_R2_RPC = 5013

FX, FY = 381.4, 381.4
CX, CY = 320.0, 240.0
HALF_ROD_M = 0.05  # ROD_LENGTH = 10 cm -> trocar at exact half-rod length (5.0 cm behind camera tip)

ABLATION_CONFIGS = [
    {"name": "A0_OpenLoop_Lam008",      "pivot": False, "drift": False, "adapt": False, "uniform": False, "lam": 0.08},
    {"name": "A1_PivotOnly_Lam008",     "pivot": True,  "drift": False, "adapt": False, "uniform": False, "lam": 0.08},
    {"name": "A2_Pivot_DriftComp",      "pivot": True,  "drift": True,  "adapt": False, "uniform": False, "lam": 0.08},
    {"name": "A3_Pivot_Drift_AdaptVel", "pivot": True,  "drift": True,  "adapt": True,  "uniform": False, "lam": 0.08},
    {"name": "A4_All4_Lam008_Uniform",  "pivot": True,  "drift": True,  "adapt": True,  "uniform": True,  "lam": 0.08},
    {"name": "A5_All4_Lam001_Uniform",  "pivot": True,  "drift": True,  "adapt": True,  "uniform": True,  "lam": 0.01},
]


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


def _pkill_niryo() -> None:
    for sig in ("-TERM", "-9"):
        subprocess.run(
            ["docker", "exec", ISAAC_CONTAINER, "pkill", sig, "-f", "niryo_auto_server|niryo_ibvs.py"],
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


def build_scenarios(p_cam0: np.ndarray, r_cam0: np.ndarray) -> List[dict]:
    def _off(dx: float, dy: float, dz: float) -> np.ndarray:
        return p_cam0 + r_cam0 @ np.array([dx, dy, dz])

    return [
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
            "ood_steps": set(range(8, 20)),
        },
    ]


def run_single_config(cfg: dict, scenarios: List[dict]) -> dict:
    shield = ConformalSafetyShield()
    dt = 0.05
    n_steps = 40  # 2.0 s @ 20 Hz per trajectory
    traj_rows: List[dict] = []

    for sc in scenarios:
        _udp_rpc(PORT_R2_RPC, {"command": "HOME", "duration": 1.0}, timeout=2.0)
        time.sleep(1.8)
        kg = ClinicalRulebaseV2(mode="v8_R1_R6", persist_s=0.0)
        gov = RCMGovernanceController(rcm_limit_mm=1.0)

        rcm_series: List[float] = []
        cam_disps: List[float] = []
        joint_deltas: List[float] = []
        lats_ms: List[float] = []
        violations = 0
        halted_on_oar = False
        tool_pos = sc["tool_start"].copy()
        p_cam_init = None
        q_init = None
        world_rcm_sc = None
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
                world_rcm_sc = p_cam + (r_cam @ np.array([0.0, 0.0, -HALF_ROD_M]))

            cam_disps.append(float(np.linalg.norm(p_cam - p_cam_init) * 1000.0))
            joint_deltas.append(float(np.max(np.abs(q_meas - q_init)) * 180.0 / np.pi))
            rcm_mm, e_rcm = _compute_rcm_error(p_cam, r_cam, world_rcm_sc)
            rcm_series.append(rcm_mm)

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
                current_rcm_mm=rcm_mm,
                now_s=step_idx * dt,
                tool_in_fov=(abs(txn) < 0.85 and abs(tyn) < 0.65),
            )
            if sh_dec.min_margin_px < 0.0 and not abstained:
                violations += 1
            if kg_res.oar_alert_tier == "CRITICAL":
                halted_on_oar = True

            vel_scale, comp_scale = _adaptive_rcm_scales(rcm_mm) if cfg["adapt"] else (1.0, 1.0)
            v_cam_raw = np.array(g_out.scaled_twist[:3], dtype=float)
            w_cam_raw = np.array(g_out.scaled_twist[3:], dtype=float)

            if not cfg["pivot"]:
                v_base = np.concatenate([r_cam @ v_cam_raw, r_cam @ w_cam_raw])
            else:
                v_cam_world = (r_cam @ v_cam_raw) * vel_scale
                r_ee = world_rcm_sc - p_cam
                r_ee_mag = float(np.linalg.norm(r_ee))
                if r_ee_mag > 1e-4:
                    r_ee_hat = r_ee / r_ee_mag
                    w_pivot = np.cross(v_cam_world, r_ee) / (r_ee_mag ** 2)
                    v_insertion = float(np.dot(v_cam_world, r_ee_hat)) * r_ee_hat
                    v_cam_des = v_insertion - np.cross(w_pivot, r_ee)
                    if cfg["drift"]:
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
                desired_vel = np.concatenate([v_ee_link, w_pivot])
                ema_vel = 0.6 * desired_vel + 0.4 * ema_vel
                v_base = ema_vel

            lam = float(cfg["lam"])
            j_pinv = j_arm.T @ np.linalg.inv(j_arm @ j_arm.T + (lam ** 2) * np.eye(6))
            dq = j_pinv @ v_base
            if cfg["uniform"]:
                m_dq = float(np.max(np.abs(dq)))
                if m_dq > 0.60:
                    dq = dq * (0.60 / m_dq)
            else:
                dq = np.clip(dq, -0.45, 0.45)

            cmd_joints = (cmd_joints if cfg["pivot"] else q_meas) + dq * dt
            _udp_rpc(PORT_R2_RPC, {"command": "STEP_JOINTS", "joint_positions": cmd_joints.tolist(), "dt": dt}, timeout=0.5)

            el_ms = (time.perf_counter() - t0) * 1000.0
            lats_ms.append(el_ms)
            rem = dt - (el_ms / 1000.0)
            if rem > 0:
                time.sleep(rem)

        traj_rows.append({
            "name": sc["name"],
            "cam_disp_mm": round(float(np.max(cam_disps)), 3) if cam_disps else 0.0,
            "max_joint_delta_deg": round(float(np.max(joint_deltas)), 3) if joint_deltas else 0.0,
            "rcm_mean_mm": round(float(np.mean(rcm_series)), 4) if rcm_series else 0.0,
            "rcm_max_mm": round(float(np.max(rcm_series)), 4) if rcm_series else 0.0,
            "violation_pct": round(100.0 * violations / max(len(rcm_series), 1), 2),
            "mean_step_ms": round(float(np.mean(lats_ms)), 2) if lats_ms else 0.0,
        })

    return {
        "name": cfg["name"],
        "config": cfg,
        "rcm_mean_mm": round(float(np.mean([t["rcm_mean_mm"] for t in traj_rows])), 4),
        "rcm_max_mm": round(float(np.max([t["rcm_max_mm"] for t in traj_rows])), 4),
        "cam_disp_max_mm": round(float(np.max([t["cam_disp_mm"] for t in traj_rows])), 3),
        "joint_delta_max_deg": round(float(np.max([t["max_joint_delta_deg"] for t in traj_rows])), 3),
        "violation_pct": round(float(np.mean([t["violation_pct"] for t in traj_rows])), 2),
        "mean_step_ms": round(float(np.mean([t["mean_step_ms"] for t in traj_rows])), 2),
        "trajectories": traj_rows,
    }


def plot_ablation(results: List[dict], out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.6), dpi=150)

    names = [r["name"] for r in results]
    x = np.arange(len(names))
    w = 0.34
    b1 = ax1.bar(x - w / 2, [r["rcm_mean_mm"] for r in results], width=w, label="Mean PhysX RCM (mm)", color="#1F77B4")
    b2 = ax1.bar(x + w / 2, [r["rcm_max_mm"] for r in results], width=w, label="Max PhysX RCM (mm)", color="#D62728")
    ax1.axhline(1.0, color="#2CA02C", linestyle="--", linewidth=1.4, label="1.0 mm Target")
    for b in (*b1, *b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=24, ha="right", fontsize=8)
    ax1.set_ylabel("PhysX RCM Deviation (mm)")
    ax1.set_title("Dual-Ned2 Half-Rod (5.0 cm) RCM Fix Ablation", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8)

    b3 = ax2.bar(x - w / 2, [r["cam_disp_max_mm"] for r in results], width=w, label="Max Cam Disp (mm)", color="#9467BD")
    b4 = ax2.bar(x + w / 2, [r["violation_pct"] for r in results], width=w, label="Mean Violation (%)", color="#FF7F0E")
    for b in (*b3, *b4):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=24, ha="right", fontsize=8)
    ax2.set_ylabel("mm / %")
    ax2.set_title("Camera Displacement & Safety Violation Across Ablations", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    _pkill_niryo()

    safe_srv_local = os.path.join(os.path.dirname(__file__), "niryo_auto_server_safe.py")
    subprocess.run(["docker", "cp", safe_srv_local, f"{ISAAC_CONTAINER}:/tmp/niryo_auto_server_safe.py"], check=True, timeout=10.0)

    server_logs: deque = deque(maxlen=200)
    srv_proc = subprocess.Popen(
        ["docker", "exec", "-e", "DISPLAY=:1", ISAAC_CONTAINER, ISAAC_PYTHON, "-u", "/tmp/niryo_auto_server_safe.py", "--arms", "double", "--headless"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    threading.Thread(target=_stream_proc, args=(srv_proc, server_logs, "ISAAC-NIRYO"), daemon=True).start()

    results: List[dict] = []
    try:
        deadline = time.time() + 90.0
        ready = False
        while time.time() < deadline:
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Server exited early ({srv_proc.returncode})")
            r1 = _udp_rpc(PORT_R1_RPC, {"command": "PING"}, timeout=0.4)
            r2 = _udp_rpc(PORT_R2_RPC, {"command": "PING"}, timeout=0.4)
            if r1 and r1.get("status") == "connected" and r2 and r2.get("status") == "connected":
                ready = True
                break
            time.sleep(1.5)
        if not ready:
            raise RuntimeError("Timed out waiting for Isaac Sim UDP 5012/5013.")

        _udp_rpc(PORT_R1_RPC, {"command": "HOME", "duration": 1.0}, timeout=2.0)
        _udp_rpc(PORT_R2_RPC, {"command": "HOME", "duration": 1.0}, timeout=2.0)
        time.sleep(1.8)
        st0 = _udp_rpc(PORT_R2_RPC, {"command": "GET_IBVS_STATE"}, timeout=1.0)
        p_cam0 = np.array(st0["P_cam_curr"], dtype=float)
        r_cam0 = np.array(st0["R_cam_to_base"], dtype=float)
        scenarios = build_scenarios(p_cam0, r_cam0)

        for cfg in ABLATION_CONFIGS:
            print(f"Running {cfg['name']}...", flush=True)
            res = run_single_config(cfg, scenarios)
            results.append(res)
            print(f"  -> MeanRCM={res['rcm_mean_mm']}mm MaxRCM={res['rcm_max_mm']}mm CamDisp={res['cam_disp_max_mm']}mm Viol={res['violation_pct']}%", flush=True)
    finally:
        try:
            srv_proc.terminate()
            srv_proc.wait(timeout=4.0)
        except Exception:
            srv_proc.kill()
        _pkill_niryo()

    best = min(results, key=lambda r: (r["violation_pct"], r["rcm_mean_mm"], r["rcm_max_mm"]))
    elapsed_s = round(time.time() - t0, 2)
    out_json = os.path.join(OUT_DIR, "isaac_ned2_rcm_ablation.json")
    out_md = os.path.join(OUT_DIR, "isaac_ned2_rcm_ablation.md")
    out_png = os.path.join(OUT_DIR, "isaac_ned2_rcm_ablation.png")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"elapsed_s": elapsed_s, "half_rod_trocar_m": HALF_ROD_M, "best_config": best["name"], "results": results}, f, indent=2)
    plot_ablation(results, out_png)

    md = [
        "# Dual Niryo Ned2 Live PhysX RCM Ablation (Half-Rod Trocar = 5.0 cm)",
        "",
        f"- **Geometry:** Endoscope rod length = `10.0 cm` (`ROD_LENGTH = 0.10 m`), camera at `+10.0 cm` from `hand_link`, trocar at exact **half-rod (`5.0 cm`)** behind camera tip | **Elapsed:** `{elapsed_s} s`",
        f"- **Best Performer:** **`{best['name']}`** (Mean RCM=`{best['rcm_mean_mm']} mm`, Max RCM=`{best['rcm_max_mm']} mm`, Violation=`{best['violation_pct']}%`)",
        "",
        "## 1. 6-Config Ablation Summary (5 Trajectories × 40 Steps @ 20 Hz Each)",
        "",
        "| Config | Pivot+Transport | Drift Comp | Adaptive Vel | Uniform Clamp | Damping `λ` | Mean RCM (mm) ↓ | Max RCM (mm) ↓ | Max Cam Disp (mm) | Max Joint Δ (°) | Mean Violation (%) ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        c = r["config"]
        md.append(
            f"| **{r['name']}** | {'Yes' if c['pivot'] else 'No'} | {'Yes' if c['drift'] else 'No'} | "
            f"{'Yes' if c['adapt'] else 'No'} | {'Yes' if c['uniform'] else 'No'} | {c['lam']:.2f} | "
            f"**{r['rcm_mean_mm']}** | **{r['rcm_max_mm']}** | {r['cam_disp_max_mm']} | {r['joint_delta_max_deg']}° | **{r['violation_pct']}%** |"
        )

    md.extend([
        "",
        f"## 2. Per-Trajectory Breakdown for Best Performer (`{best['name']}`)",
        "",
        "| Trajectory | Cam Disp (mm) | Joint Δ (deg) | Mean RCM (mm) | Max RCM (mm) | Violation (%) | Step (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for tr in best["trajectories"]:
        md.append(
            f"| **{tr['name']}** | {tr['cam_disp_mm']} | {tr['max_joint_delta_deg']}° | {tr['rcm_mean_mm']} | **{tr['rcm_max_mm']}** | **{tr['violation_pct']}%** | {tr['mean_step_ms']} |"
        )
    md.extend(["", "## Artifacts", f"- Plot: `{out_png}`", f"- JSON: `{out_json}`"])
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"DONE in {elapsed_s}s | Best={best['name']} -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
