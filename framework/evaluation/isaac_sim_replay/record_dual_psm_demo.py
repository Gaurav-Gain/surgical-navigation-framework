#!/usr/bin/env python3
"""Live Dual dVRK PSM PhysX Visual Demo + Side-by-Side MP4 Recording.

Demonstrates:
  - Physically moving PSM 1 (blue surgical rod via MOVE_WRIST on UDP 5012)
  - 4 colored 3D organ spheres spawned inside Isaac Sim (/World/VirtualOrgans/*)
  - Physically moving PSM 2 (endoscope camera via A3_Pivot_Drift_AdaptVel on UDP 5013)
  - All 5 camera actions: CenterTool, MultiOrganReframe, PullBack, SafeRetreat (+ PSM 1 STOP), Hold
  - Side-by-side 1280x540 MP4 (Overview Cam UDP 5015 + Endoscope Cam UDP 5014 + HUD)

Saves outputs under `/additional_storage/storage2/gaurav/ijcai2027_results/isaac_sim_physx_replay/`:
  - `dual_psm_live_demo.mp4`
  - `dual_psm_demo_keyframes.png`
  - `dual_psm_demo_summary.json`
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

import cv2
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
PORT_ENDO_JPG = 5014
PORT_OVER_JPG = 5015

FX = (18.0 / 20.955) * 640.0  # 549.7495 px (matches UsdGeom.Camera focalLength=18mm, horizAperture=20.955mm)
FY = FX
CX, CY = 320.0, 240.0
HALF_ROD_M = 0.025


class LatestJpegReceiver:
    def __init__(self, port: int) -> None:
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.2)
        self._lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._count = 0
        self._stop = False
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def _run(self) -> None:
        while not self._stop:
            try:
                data, _ = self.sock.recvfrom(65535)
                arr = np.frombuffer(data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    with self._lock:
                        self._latest_bgr = img
                        self._count += 1
            except socket.timeout:
                continue
            except Exception:
                break

    def get(self, fallback_label: str) -> Tuple[np.ndarray, int]:
        with self._lock:
            cnt = self._count
            img = self._latest_bgr.copy() if self._latest_bgr is not None else None
        if img is None:
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(img, f"Waiting for {fallback_label} (UDP {self.port})", (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)
        elif img.shape[:2] != (480, 640):
            img = cv2.resize(img, (640, 480))
        return img, cnt

    def close(self) -> None:
        self._stop = True
        try:
            self.sock.close()
        except Exception:
            pass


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
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5.0,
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
    p_cam_w: np.ndarray,
    r_cam_to_w: np.ndarray,
) -> Tuple[float, float, float, int, int]:
    p_local = r_cam_to_w.T @ (p_world - p_cam_w)
    z = float(max(p_local[2], 0.03))
    xn = float(p_local[0] / z)
    yn = float(p_local[1] / z)
    u = int(round(xn * FX + CX))
    v = int(round(yn * FY + CY))
    return xn, yn, z, u, v


def _compute_rcm_error(p_cam: np.ndarray, r_cam_to_base: np.ndarray, world_rcm: np.ndarray) -> Tuple[float, np.ndarray]:
    shaft_dir = r_cam_to_base @ np.array([0.0, 0.0, 1.0])
    vec = world_rcm - p_cam
    closest = p_cam + float(np.dot(vec, shaft_dir)) * shaft_dir
    err_vec = world_rcm - closest
    return float(np.linalg.norm(err_vec) * 1000.0), err_vec


def _adaptive_rcm_scales(rcm_mm: float, warn_mm: float = 0.4, hard_mm: float = 1.0) -> Tuple[float, float]:
    if rcm_mm <= warn_mm:
        return 1.0, 1.0
    t = min((rcm_mm - warn_mm) / max(hard_mm - warn_mm, 1e-6), 1.0)
    return 1.0 - t * 0.85, 1.0 + t * 2.0


def _draw_hud_and_overlay(
    over_bgr: np.ndarray,
    endo_bgr: np.ndarray,
    scenario: str,
    step_idx: int,
    action: str,
    tier: str,
    rcm_mm: float,
    min_oar_cm: float,
    r1_halted: bool,
    abstained: bool,
    tu: int,
    tv: int,
    organ_proj: List[Tuple[str, int, int, Tuple[int, int, int], bool]],
) -> np.ndarray:
    if abstained:
        veil = np.full_like(endo_bgr, 225)
        endo_bgr = cv2.addWeighted(endo_bgr, 0.45, veil, 0.55, 0)
        cv2.putText(endo_bgr, "OOD SMOKE -> VIEW QUALITY ABSTAIN", (80, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 220), 2)

    # Safe border box on Endoscope
    cv2.rectangle(endo_bgr, (48, 36), (592, 444), (90, 200, 90), 1)

    # Projected 3D organ spheres + conformal padding boxes
    gi_uv = None
    for oname, ou, ov, bgr_col, is_prot in organ_proj:
        if 0 <= ou < 640 and 0 <= ov < 480:
            cv2.circle(endo_bgr, (ou, ov), 9, bgr_col, 2)
            if is_prot:
                cv2.rectangle(endo_bgr, (ou - 24, ov - 24), (ou + 24, ov + 24), bgr_col, 1)
            cv2.putText(endo_bgr, oname, (ou + 12, ov - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bgr_col, 2)
            if oname == "GI Tract":
                gi_uv = (ou, ov)

    # PSM 1 surgical rod tip reticle
    if 0 <= tu < 640 and 0 <= tv < 480:
        tip_col = (0, 0, 255) if r1_halted else (255, 220, 0)
        cv2.drawMarker(endo_bgr, (tu, tv), tip_col, cv2.MARKER_CROSS, 20, 2)
        cv2.putText(endo_bgr, "PSM1 Tip" + (" [HALT]" if r1_halted else ""), (tu + 10, tv + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, tip_col, 2)
        if gi_uv is not None:
            cv2.line(endo_bgr, (tu, tv), gi_uv, (0, 140, 255), 1, cv2.LINE_AA)

    cv2.putText(over_bgr, "Isaac Sim 3D Overview (UDP 5015)", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(endo_bgr, "PSM 2 Endoscope + Safety Shield (UDP 5014)", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

    body = np.hstack([over_bgr, endo_bgr])
    hud = np.full((60, 1280, 3), 24, dtype=np.uint8)
    tier_col = (0, 0, 255) if tier == "CRITICAL" else ((0, 180, 255) if tier == "ADVISORY" else (80, 220, 80))
    txt1 = f"[{scenario} | step {step_idx:03d}] Action: {action}   KG Tier: {tier}"
    txt2 = f"RCM: {rcm_mm:.3f} mm   Min OAR Dist: {min_oar_cm:.2f} cm   PSM1: {'HALTED' if r1_halted else 'ACTIVE'}"
    cv2.putText(hud, txt1, (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, tier_col, 2)
    cv2.putText(hud, txt2, (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1)
    return np.vstack([hud, body])


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    _pkill_psm()

    safe_srv = os.path.join(os.path.dirname(__file__), "psm_server_safe.py")
    subprocess.run(["docker", "cp", safe_srv, f"{ISAAC_CONTAINER}:/tmp/psm_server_safe.py"], check=True, timeout=10.0)
    xauth_src = f"/run/user/{os.getuid()}/gdm/Xauthority"
    if os.path.isfile(xauth_src):
        subprocess.run(["docker", "cp", xauth_src, f"{ISAAC_CONTAINER}:/tmp/.Xauth"], check=True, timeout=10.0)
        subprocess.run(["docker", "exec", ISAAC_CONTAINER, "chmod", "644", "/tmp/.Xauth"], check=True, timeout=5.0)

    rx_endo = LatestJpegReceiver(PORT_ENDO_JPG)
    rx_over = LatestJpegReceiver(PORT_OVER_JPG)

    server_logs: deque = deque(maxlen=250)
    srv_proc = subprocess.Popen(
        [
            "docker", "exec", "-e", "DISPLAY=:1", "-e", "XAUTHORITY=/tmp/.Xauth", ISAAC_CONTAINER,
            ISAAC_PYTHON, "-u", "/tmp/psm_server_safe.py", "--arms", "double", "--arm_half_sep", "0.075",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    threading.Thread(target=_stream_proc, args=(srv_proc, server_logs, "ISAAC-PSM"), daemon=True).start()

    video_path = os.path.join(OUT_DIR, "dual_psm_live_demo.mp4")
    keyframes_path = os.path.join(OUT_DIR, "dual_psm_demo_keyframes.png")
    summary_path = os.path.join(OUT_DIR, "dual_psm_demo_summary.json")

    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (1280, 540))
    scenario_summaries: List[dict] = []
    keyframes: List[Tuple[str, np.ndarray]] = []

    try:
        deadline = time.time() + 120.0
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
            raise RuntimeError("Timed out waiting for Dual-PSM UDP 5012/5013:\n" + "\n".join(list(server_logs)[-20:]))

        _udp_rpc(PORT_R1_RPC, {"command": "HOME", "duration": 1.0}, timeout=2.0)
        _udp_rpc(PORT_R2_RPC, {"command": "HOME", "duration": 1.0}, timeout=2.0)
        time.sleep(2.0)

        a1 = _udp_rpc(PORT_R1_RPC, {"command": "GET_ANCHOR"}, timeout=1.0)
        st2 = _udp_rpc(PORT_R2_RPC, {"command": "GET_IBVS_STATE"}, timeout=1.0)
        r1_ee0 = np.array(a1["hand_position"], dtype=float)
        r1_quat0 = np.array(a1["hand_quat_wxyz"], dtype=float)
        r1_tip0 = np.array(a1["rod_tip_world"], dtype=float)
        tip_offset_w = r1_tip0 - r1_ee0  # constant rod vector for orientation-locked wrist

        p_cam_w0 = np.array(st2["P_cam_world"], dtype=float)
        r_cam_w0 = np.array(st2["R_cam_to_world"], dtype=float)
        cam_right = r_cam_w0[:, 0]
        cam_down = r_cam_w0[:, 1]
        cam_fwd = r_cam_w0[:, 2]
        z0_cm = round(float(np.linalg.norm(r1_tip0 - p_cam_w0) * 100.0), 2)
        print(f"[DEMO] Initial endoscope-to-tool working distance z0 = {z0_cm:.2f} cm", flush=True)

        # Spawn 4 colored 3D organ spheres in close-up laparoscopic workspace around PSM 1
        organs_spec = [
            {"name": "Gallbladder", "kg_name": "Gallbladder", "pos_world": (r1_tip0 - 0.030 * cam_right - 0.015 * cam_down + 0.010 * cam_fwd).tolist(), "color": [0.1, 0.85, 0.25], "bgr": (60, 220, 30), "radius": 0.011},
            {"name": "Liver", "kg_name": "Liver", "pos_world": (r1_tip0 - 0.058 * cam_right + 0.020 * cam_down + 0.010 * cam_fwd).tolist(), "color": [0.65, 0.15, 0.15], "bgr": (40, 40, 175), "radius": 0.013},
            {"name": "GI_Tract", "kg_name": "Gastrointestinal Tract", "pos_world": (r1_tip0 + 0.062 * cam_right + 0.008 * cam_down + 0.005 * cam_fwd).tolist(), "color": [0.95, 0.45, 0.10], "bgr": (25, 115, 245), "radius": 0.011},
            {"name": "Cystic_Duct", "kg_name": "Cystic Duct", "pos_world": (r1_tip0 - 0.042 * cam_right - 0.036 * cam_down + 0.008 * cam_fwd).tolist(), "color": [0.10, 0.85, 0.90], "bgr": (230, 215, 25), "radius": 0.008},
        ]
        _udp_rpc(PORT_R1_RPC, {"command": "SET_ORGANS", "organs": organs_spec}, timeout=1.5)
        time.sleep(0.5)

        scenarios = [
            {"name": "S1_CenterTool", "tool_cls": "Grasper", "r1_delta": -0.014 * cam_right + 0.008 * cam_down, "ood": set()},
            {"name": "S2_MultiOrganReframe", "tool_cls": "Grasper", "r1_delta": 0.022 * cam_right - 0.022 * cam_down, "ood": set()},
            {"name": "S3_PullBack", "tool_cls": "Grasper", "r1_delta": 0.024 * cam_right + 0.018 * cam_down - 0.020 * cam_fwd, "ood": set()},
            {"name": "S4_SafeRetreat_OAR", "tool_cls": "L-Hook", "r1_delta": 0.045 * cam_right + 0.008 * cam_down + 0.005 * cam_fwd, "ood": set()},
            {"name": "S5_Hold_OOD_Recovery", "tool_cls": "Grasper", "r1_delta": -0.015 * cam_right + 0.010 * cam_down, "ood": set(range(8, 23))},
        ]

        shield = ConformalSafetyShield(fx=FX, fy=FY)
        dt = 0.05
        n_steps = 40

        for sc in scenarios:
            _udp_rpc(PORT_R1_RPC, {"command": "HOME", "duration": 0.9}, timeout=2.0)
            _udp_rpc(PORT_R2_RPC, {"command": "HOME", "duration": 0.9}, timeout=2.0)
            time.sleep(1.5)

            st_init = _udp_rpc(PORT_R2_RPC, {"command": "GET_IBVS_STATE"}, timeout=0.8)
            p_cam_b0 = np.array(st_init["P_cam_curr"], dtype=float)
            r_cam_b0 = np.array(st_init["R_cam_to_base"], dtype=float)
            cmd_joints = np.array(st_init["current_joints"], dtype=float)
            world_rcm_b = p_cam_b0 + (r_cam_b0 @ np.array([0.0, 0.0, -HALF_ROD_M]))
            ema_vel = np.zeros(6, dtype=float)

            kg = ClinicalRulebaseV2(mode="v8_R1_R6", persist_s=0.0)
            gov = RCMGovernanceController(rcm_limit_mm=1.0)

            actions: List[str] = []
            rcm_vals: List[float] = []
            r1_tips: List[np.ndarray] = []
            r2_cams: List[np.ndarray] = []
            r1_halted = False
            best_kf = None

            for step_idx in range(n_steps):
                t_step0 = time.perf_counter()
                alpha = min(1.0, (step_idx + 1) / float(n_steps - 5))
                if not r1_halted:
                    r1_target_ee = r1_ee0 + alpha * sc["r1_delta"]
                    _udp_rpc(PORT_R1_RPC, {"command": "MOVE_WRIST", "hand_position": r1_target_ee.tolist(), "hand_orientation_wxyz": r1_quat0.tolist(), "duration": 0.10}, timeout=0.3)

                a1_cur = _udp_rpc(PORT_R1_RPC, {"command": "GET_ANCHOR"}, timeout=0.5)
                st_cur = _udp_rpc(PORT_R2_RPC, {"command": "GET_IBVS_STATE"}, timeout=0.5)
                if not a1_cur or not st_cur or st_cur.get("status") != "ok":
                    continue

                r1_tip_w = np.array(a1_cur["rod_tip_world"], dtype=float)
                r1_tips.append(r1_tip_w)

                p_cam_b = np.array(st_cur["P_cam_curr"], dtype=float)
                p_ee_b = np.array(st_cur["P_ee_curr"], dtype=float)
                r_cam_b = np.array(st_cur["R_cam_to_base"], dtype=float)
                p_cam_w = np.array(st_cur["P_cam_world"], dtype=float)
                r_cam_w = np.array(st_cur["R_cam_to_world"], dtype=float)
                j_arm = np.array(st_cur["jacobian"], dtype=float)
                r2_cams.append(p_cam_w)

                rcm_mm, e_rcm = _compute_rcm_error(p_cam_b, r_cam_b, world_rcm_b)
                rcm_vals.append(rcm_mm)

                txn, tyn, tz, tu, tv = _project_world_to_cam(r1_tip_w, p_cam_w, r_cam_w)
                organ_obs: List[OrganSceneObs] = []
                prot_anchors: List[ProtectedAnchor3D] = []
                organ_proj = []
                min_oar_m = 1.0
                for org in organs_spec:
                    ow = np.array(org["pos_world"], dtype=float)
                    oxn, oyn, oz, ou, ov = _project_world_to_cam(ow, p_cam_w, r_cam_w)
                    d3d = float(np.linalg.norm(r1_tip_w - ow))
                    if org["kg_name"] in ("Gastrointestinal Tract", "Cystic Duct"):
                        min_oar_m = min(min_oar_m, d3d)
                    organ_obs.append(OrganSceneObs(name=org["kg_name"], x_norm=(oxn, oyn), z_m=oz, dist_3d_m=d3d, area_frac=0.05))
                    prot_anchors.append(ProtectedAnchor3D(organ_name=org["kg_name"], anchor_id="centroid", x_norm=oxn, y_norm=oyn, z_m=oz))
                    organ_proj.append((org["name"].replace("_", " "), ou, ov, org["bgr"], org["kg_name"] in ("Gallbladder", "Liver", "Gastrointestinal Tract", "Cystic Duct")))

                abstained = step_idx in sc["ood"]
                kg_res = kg.evaluate(tool_class=sc["tool_cls"], organs=organ_obs, tool_x_norm=(txn, tyn), tool_z_m=tz, q_seg=0.025, q_z=0.05, bypass_persistence=True)
                sh_dec = shield.select_action(
                    tool_x_norm=(txn, tyn), tool_z_m=tz,
                    protected_anchors=[a for a in prot_anchors if a.organ_name in kg_res.protected_organs],
                    q_seg=0.025, eps_dyn=0.015, q_z=0.05, abstained=abstained,
                    oar_alert_tier=kg_res.oar_alert_tier, min_oar_dist_m=kg_res.min_conformal_dist_m,
                    border_frac_override=kg_res.safe_border_frac,
                )
                vx, vy, vz = sh_dec.cmd_vx_vy_vz
                twist_cam = (vx, vy, vz, -vy / HALF_ROD_M, vx / HALF_ROD_M, 0.0)
                g_out = gov.step(
                    proposed_action=sh_dec.action, status_tag=sh_dec.status_tag, proposed_twist_6d=twist_cam,
                    current_rcm_mm=rcm_mm, now_s=step_idx * dt, tool_in_fov=(abs(txn) < 0.85 and abs(tyn) < 0.65),
                )
                actions.append(g_out.effective_action)

                if kg_res.oar_alert_tier == "CRITICAL" and not r1_halted:
                    r1_halted = True
                    _udp_rpc(PORT_R1_RPC, {"command": "STOP"}, timeout=0.4)

                # A3_Pivot_Drift_AdaptVel on PSM 2
                vel_scale, comp_scale = _adaptive_rcm_scales(rcm_mm)
                v_cam_world = (r_cam_b @ np.array(g_out.scaled_twist[:3], dtype=float)) * vel_scale
                r_ee = world_rcm_b - p_cam_b
                r_ee_mag = float(np.linalg.norm(r_ee))
                if r_ee_mag > 1e-4:
                    r_ee_hat = r_ee / r_ee_mag
                    w_pivot = np.cross(v_cam_world, r_ee) / (r_ee_mag ** 2)
                    v_ins = float(np.dot(v_cam_world, r_ee_hat)) * r_ee_hat
                    v_cam_des = v_ins - np.cross(w_pivot, r_ee)
                    rcm_corr = (3.0 * comp_scale) * e_rcm
                    rm = float(np.linalg.norm(rcm_corr))
                    if rm > 0.025 * comp_scale:
                        rcm_corr = rcm_corr * ((0.025 * comp_scale) / rm)
                    v_cam_des = v_cam_des + rcm_corr
                else:
                    v_cam_des = v_cam_world
                    w_pivot = np.zeros(3, dtype=float)
                v_ee_link = v_cam_des - np.cross(w_pivot, p_cam_b - p_ee_b)
                ema_vel = 0.6 * np.concatenate([v_ee_link, w_pivot]) + 0.4 * ema_vel
                j_pinv = j_arm.T @ np.linalg.inv(j_arm @ j_arm.T + (0.08 ** 2) * np.eye(6))
                dq = np.clip(j_pinv @ ema_vel, -0.45, 0.45)
                cmd_joints = cmd_joints + dq * dt
                _udp_rpc(PORT_R2_RPC, {"command": "STEP_JOINTS", "joint_positions": cmd_joints.tolist(), "dt": dt}, timeout=0.4)

                over_bgr, _ = rx_over.get("Overview")
                endo_bgr, _ = rx_endo.get("Endoscope")
                comp = _draw_hud_and_overlay(
                    over_bgr, endo_bgr, sc["name"], step_idx, g_out.effective_action, kg_res.oar_alert_tier,
                    rcm_mm, min_oar_m * 100.0, r1_halted, abstained, tu, tv, organ_proj,
                )
                writer.write(comp)
                if step_idx == (25 if sc["name"] != "S5_Hold_OOD_Recovery" else 15):
                    best_kf = comp.copy()

                el = time.perf_counter() - t_step0
                if el < dt:
                    time.sleep(dt - el)

            if best_kf is not None:
                keyframes.append((sc["name"], best_kf))
            r1_disp = round(float(np.max([np.linalg.norm(p - r1_tips[0]) * 1000.0 for p in r1_tips])), 2) if r1_tips else 0.0
            r2_disp = round(float(np.max([np.linalg.norm(p - r2_cams[0]) * 1000.0 for p in r2_cams])), 2) if r2_cams else 0.0
            scenario_summaries.append({
                "scenario": sc["name"],
                "r1_tip_disp_mm": r1_disp,
                "r2_cam_disp_mm": r2_disp,
                "rcm_mean_mm": round(float(np.mean(rcm_vals)), 4) if rcm_vals else 0.0,
                "rcm_max_mm": round(float(np.max(rcm_vals)), 4) if rcm_vals else 0.0,
                "r1_halted_on_critical": r1_halted,
                "action_counts": dict(Counter(actions)),
            })
            print(f"[{sc['name']}] R1_disp={r1_disp}mm R2_disp={r2_disp}mm RCM_max={scenario_summaries[-1]['rcm_max_mm']}mm actions={scenario_summaries[-1]['action_counts']}", flush=True)

        _, n_endo_rx = rx_endo.get("Endoscope")
        _, n_over_rx = rx_over.get("Overview")
    finally:
        writer.release()
        rx_endo.close()
        rx_over.close()
        try:
            srv_proc.terminate()
            srv_proc.wait(timeout=4.0)
        except Exception:
            srv_proc.kill()
        _pkill_psm()

    if keyframes:
        fig, axes = plt.subplots(len(keyframes), 1, figsize=(13.0, 4.2 * len(keyframes)), dpi=130)
        if len(keyframes) == 1:
            axes = [axes]
        for ax, (sname, kf_bgr) in zip(axes, keyframes):
            ax.imshow(cv2.cvtColor(kf_bgr, cv2.COLOR_BGR2RGB))
            ax.set_title(sname, fontsize=11, fontweight="bold")
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(keyframes_path, dpi=130)
        plt.close(fig)

    elapsed_s = round(time.time() - t0, 2)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "elapsed_s": elapsed_s,
            "working_dist_z0_cm": z0_cm,
            "video_path": video_path,
            "keyframes_path": keyframes_path,
            "udp_5014_endo_frames": n_endo_rx,
            "udp_5015_over_frames": n_over_rx,
            "scenarios": scenario_summaries,
        }, f, indent=2)
    print(f"DONE in {elapsed_s}s | endo_rx={n_endo_rx} over_rx={n_over_rx} -> {video_path}", flush=True)


if __name__ == "__main__":
    main()
