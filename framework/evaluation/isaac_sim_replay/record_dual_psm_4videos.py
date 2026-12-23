#!/usr/bin/env python3
"""Record 4 longer, dedicated Dual dVRK PSM PhysX side-by-side MP4 videos.

Videos saved under `/additional_storage/storage2/gaurav/ijcai2027_results/isaac_sim_physx_replay/`:
  1. `video1_center_tool.mp4`          (6.0 s, 120 steps) -> sustained CenterTool tracking
  2. `video2_multiorgan_reframe.mp4`   (7.0 s, 140 steps) -> sustained MultiOrganReframe
  3. `video3_pullback.mp4`             (7.0 s, 140 steps) -> sustained PullBack
  4. `video4_hold_and_saferetreat.mp4` (11.5 s, 230 steps) -> OOD Smoke Hold (3.75 s) + Recovery + CRITICAL SafeRetreat + PSM1 STOP
  + `dual_psm_4video_keyframes.png` and `dual_psm_4video_summary.json`
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from typing import Callable, Dict, List, Tuple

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
from framework.evaluation.isaac_sim_replay.record_dual_psm_demo import (
    FX,
    FY,
    HALF_ROD_M,
    ISAAC_CONTAINER,
    ISAAC_PYTHON,
    LatestJpegReceiver,
    PORT_ENDO_JPG,
    PORT_OVER_JPG,
    PORT_R1_RPC,
    PORT_R2_RPC,
    _adaptive_rcm_scales,
    _compute_rcm_error,
    _draw_hud_and_overlay,
    _pkill_psm,
    _project_world_to_cam,
    _stream_proc,
    _udp_rpc,
)

OUT_DIR = os.path.join(RESULTS_ROOT, "isaac_sim_physx_replay")


def _run_episode(
    ep_name: str,
    mp4_path: str,
    n_steps: int,
    tool_cls: str,
    organs_spec: List[dict],
    r1_ee0: np.ndarray,
    r1_quat0: np.ndarray,
    delta_fn: Callable[[int, int], np.ndarray],
    ood_range: Tuple[int, int],
    rx_over: LatestJpegReceiver,
    rx_endo: LatestJpegReceiver,
    shield: ConformalSafetyShield,
    target_kf_actions: List[str],
) -> Tuple[dict, Dict[str, np.ndarray]]:
    _udp_rpc(PORT_R1_RPC, {"command": "HOME", "duration": 0.9}, timeout=2.0)
    _udp_rpc(PORT_R2_RPC, {"command": "HOME", "duration": 0.9}, timeout=2.0)
    time.sleep(1.5)

    _udp_rpc(PORT_R1_RPC, {"command": "SET_ORGANS", "organs": organs_spec}, timeout=1.5)
    time.sleep(0.4)

    st_init = _udp_rpc(PORT_R2_RPC, {"command": "GET_IBVS_STATE"}, timeout=0.8)
    p_cam_b0 = np.array(st_init["P_cam_curr"], dtype=float)
    r_cam_b0 = np.array(st_init["R_cam_to_base"], dtype=float)
    cmd_joints = np.array(st_init["current_joints"], dtype=float)
    world_rcm_b = p_cam_b0 + (r_cam_b0 @ np.array([0.0, 0.0, -HALF_ROD_M]))
    ema_vel = np.zeros(6, dtype=float)

    kg = ClinicalRulebaseV2(mode="v8_R1_R6", persist_s=0.0)
    gov = RCMGovernanceController(rcm_limit_mm=1.0)
    writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (1280, 540))

    actions: List[str] = []
    rcm_vals: List[float] = []
    r1_tips: List[np.ndarray] = []
    r2_cams: List[np.ndarray] = []
    r1_halted = False
    dt = 0.05
    kf_map: Dict[str, np.ndarray] = {}

    try:
        for step_idx in range(n_steps):
            t_step0 = time.perf_counter()
            if not r1_halted:
                r1_target_ee = r1_ee0 + delta_fn(step_idx, n_steps)
                _udp_rpc(
                    PORT_R1_RPC,
                    {
                        "command": "MOVE_WRIST",
                        "hand_position": r1_target_ee.tolist(),
                        "hand_orientation_wxyz": r1_quat0.tolist(),
                        "duration": 0.10,
                    },
                    timeout=0.3,
                )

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
                organ_proj.append((org["name"].replace("_", " "), ou, ov, org["bgr"], True))

            abstained = ood_range[0] <= step_idx < ood_range[1]
            kg_res = kg.evaluate(
                tool_class=tool_cls,
                organs=organ_obs,
                tool_x_norm=(txn, tyn),
                tool_z_m=tz,
                q_seg=0.025,
                q_z=0.05,
                bypass_persistence=True,
            )
            sh_dec = shield.select_action(
                tool_x_norm=(txn, tyn),
                tool_z_m=tz,
                protected_anchors=[a for a in prot_anchors if a.organ_name in kg_res.protected_organs],
                q_seg=0.025,
                eps_dyn=0.015,
                q_z=0.05,
                abstained=abstained,
                oar_alert_tier=kg_res.oar_alert_tier,
                min_oar_dist_m=kg_res.min_conformal_dist_m,
                border_frac_override=kg_res.safe_border_frac,
            )
            vx, vy, vz = sh_dec.cmd_vx_vy_vz
            twist_cam = (vx, vy, vz, -vy / HALF_ROD_M, vx / HALF_ROD_M, 0.0)
            if ood_range[1] > 0 and step_idx == ood_range[1]:
                gov.confirm_surgeon_recovery(view_is_clear=True)
            g_out = gov.step(
                proposed_action=sh_dec.action,
                status_tag=sh_dec.status_tag,
                proposed_twist_6d=twist_cam,
                current_rcm_mm=rcm_mm,
                now_s=step_idx * dt,
                tool_in_fov=(abs(txn) < 0.85 and abs(tyn) < 0.65),
            )
            actions.append(g_out.effective_action)

            if kg_res.oar_alert_tier == "CRITICAL" and not r1_halted:
                r1_halted = True
                _udp_rpc(PORT_R1_RPC, {"command": "STOP"}, timeout=0.4)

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
                over_bgr,
                endo_bgr,
                ep_name,
                step_idx,
                g_out.effective_action,
                kg_res.oar_alert_tier,
                rcm_mm,
                min_oar_m * 100.0,
                r1_halted,
                abstained,
                tu,
                tv,
                organ_proj,
            )
            if abstained:
                smoke_s = (step_idx - ood_range[0] + 1) * dt
                cv2.putText(comp, f"CAMERA HOLD (OOD SMOKE {smoke_s:.2f}s)", (700, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 210), 2)
            elif ood_range[1] > 0 and ood_range[1] <= step_idx < ood_range[1] + 15:
                cv2.putText(comp, "SURGEON RECOVERY CONFIRMED -> TRACKING", (690, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 180, 0), 2)
            writer.write(comp)

            for ta in target_kf_actions:
                if g_out.effective_action == ta and ta not in kf_map and step_idx >= 10:
                    kf_map[ta] = comp.copy()
                elif g_out.effective_action == ta and step_idx % 10 == 5:
                    kf_map[ta] = comp.copy()

            el = time.perf_counter() - t_step0
            if el < dt:
                time.sleep(dt - el)
    finally:
        writer.release()

    r1_disp = round(float(np.max([np.linalg.norm(p - r1_tips[0]) * 1000.0 for p in r1_tips])), 2) if r1_tips else 0.0
    r2_disp = round(float(np.max([np.linalg.norm(p - r2_cams[0]) * 1000.0 for p in r2_cams])), 2) if r2_cams else 0.0
    summary = {
        "video": os.path.basename(mp4_path),
        "scenario": ep_name,
        "duration_s": round(n_steps * dt, 2),
        "r1_tip_disp_mm": r1_disp,
        "r2_cam_disp_mm": r2_disp,
        "rcm_mean_mm": round(float(np.mean(rcm_vals)), 4) if rcm_vals else 0.0,
        "rcm_max_mm": round(float(np.max(rcm_vals)), 4) if rcm_vals else 0.0,
        "r1_halted_on_critical": r1_halted,
        "action_counts": dict(Counter(actions)),
    }
    print(
        f"[{ep_name}] ({n_steps*dt:.1f}s) R1={r1_disp}mm R2={r2_disp}mm "
        f"RCM_mean={summary['rcm_mean_mm']}mm RCM_max={summary['rcm_max_mm']}mm "
        f"actions={summary['action_counts']}",
        flush=True,
    )
    return summary, kf_map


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

    summaries: List[dict] = []
    all_kfs: List[Tuple[str, np.ndarray]] = []
    keyframes_path = os.path.join(OUT_DIR, "dual_psm_4video_keyframes.png")
    summary_path = os.path.join(OUT_DIR, "dual_psm_4video_summary.json")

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

        p_cam_w0 = np.array(st2["P_cam_world"], dtype=float)
        r_cam_w0 = np.array(st2["R_cam_to_world"], dtype=float)
        cam_right = r_cam_w0[:, 0]
        cam_down = r_cam_w0[:, 1]
        cam_fwd = r_cam_w0[:, 2]
        z0_cm = round(float(np.linalg.norm(r1_tip0 - p_cam_w0) * 100.0), 2)
        print(f"[4-VIDEO DEMO] Initial endoscope-to-tool working distance z0 = {z0_cm:.2f} cm", flush=True)

        shield = ConformalSafetyShield(fx=FX, fy=FY)

        # Video 1: CenterTool (6.0 s)
        org_v1 = [
            {"name": "Gallbladder", "kg_name": "Gallbladder", "pos_world": (r1_tip0 - 0.025 * cam_right - 0.015 * cam_down + 0.012 * cam_fwd).tolist(), "color": [0.1, 0.85, 0.25], "bgr": (60, 220, 30), "radius": 0.011},
            {"name": "Liver", "kg_name": "Liver", "pos_world": (r1_tip0 - 0.045 * cam_right + 0.022 * cam_down + 0.015 * cam_fwd).tolist(), "color": [0.65, 0.15, 0.15], "bgr": (40, 40, 175), "radius": 0.013},
            {"name": "GI_Tract", "kg_name": "Gastrointestinal Tract", "pos_world": (r1_tip0 + 0.055 * cam_right + 0.025 * cam_down + 0.015 * cam_fwd).tolist(), "color": [0.95, 0.45, 0.10], "bgr": (25, 115, 245), "radius": 0.011},
            {"name": "Cystic_Duct", "kg_name": "Cystic Duct", "pos_world": (r1_tip0 - 0.032 * cam_right - 0.030 * cam_down + 0.015 * cam_fwd).tolist(), "color": [0.10, 0.85, 0.90], "bgr": (230, 215, 25), "radius": 0.008},
        ]
        def delta_v1(i: int, n: int) -> np.ndarray:
            if i < 60:
                a = (i + 1) / 60.0
                return a * (-0.018 * cam_right + 0.010 * cam_down)
            a = (i - 59) / 60.0
            return (1.0 - a) * (-0.018 * cam_right + 0.010 * cam_down) + a * (0.010 * cam_right - 0.012 * cam_down)

        s1, kf1 = _run_episode(
            "V1_CenterTool", os.path.join(OUT_DIR, "video1_center_tool.mp4"), 120, "Grasper",
            org_v1, r1_ee0, r1_quat0, delta_v1, (-1, -1), rx_over, rx_endo, shield, ["CenterTool"],
        )
        summaries.append(s1)
        if "CenterTool" in kf1:
            all_kfs.append(("V1: CenterTool", kf1["CenterTool"]))

        # Video 2: MultiOrganReframe (7.0 s)
        org_v2 = [
            {"name": "Liver", "kg_name": "Liver", "pos_world": (r1_tip0 - 0.062 * cam_right + 0.010 * cam_down + 0.010 * cam_fwd).tolist(), "color": [0.65, 0.15, 0.15], "bgr": (40, 40, 175), "radius": 0.013},
            {"name": "Cystic_Duct", "kg_name": "Cystic Duct", "pos_world": (r1_tip0 - 0.056 * cam_right - 0.030 * cam_down + 0.010 * cam_fwd).tolist(), "color": [0.10, 0.85, 0.90], "bgr": (230, 215, 25), "radius": 0.008},
            {"name": "Gallbladder", "kg_name": "Gallbladder", "pos_world": (r1_tip0 - 0.032 * cam_right - 0.012 * cam_down + 0.010 * cam_fwd).tolist(), "color": [0.1, 0.85, 0.25], "bgr": (60, 220, 30), "radius": 0.011},
            {"name": "GI_Tract", "kg_name": "Gastrointestinal Tract", "pos_world": (r1_tip0 + 0.052 * cam_right + 0.040 * cam_down + 0.020 * cam_fwd).tolist(), "color": [0.95, 0.45, 0.10], "bgr": (25, 115, 245), "radius": 0.011},
        ]
        def delta_v2(i: int, n: int) -> np.ndarray:
            a = min(1.0, (i + 1) / 85.0)
            wobble = 0.004 * np.sin(2.0 * np.pi * max(0, i - 85) / 55.0)
            return a * (0.036 * cam_right - 0.016 * cam_down) + wobble * cam_down

        s2, kf2 = _run_episode(
            "V2_MultiOrganReframe", os.path.join(OUT_DIR, "video2_multiorgan_reframe.mp4"), 140, "Grasper",
            org_v2, r1_ee0, r1_quat0, delta_v2, (-1, -1), rx_over, rx_endo, shield, ["MultiOrganReframe"],
        )
        summaries.append(s2)
        if "MultiOrganReframe" in kf2:
            all_kfs.append(("V2: MultiOrganReframe", kf2["MultiOrganReframe"]))

        # Video 3: PullBack (7.0 s)
        org_v3 = [
            {"name": "Liver", "kg_name": "Liver", "pos_world": (r1_tip0 - 0.0738 * cam_right + 0.006 * cam_down + 0.005 * cam_fwd).tolist(), "color": [0.65, 0.15, 0.15], "bgr": (40, 40, 175), "radius": 0.013},
            {"name": "GI_Tract", "kg_name": "Gastrointestinal Tract", "pos_world": (r1_tip0 + 0.0738 * cam_right + 0.006 * cam_down + 0.005 * cam_fwd).tolist(), "color": [0.95, 0.45, 0.10], "bgr": (25, 115, 245), "radius": 0.011},
            {"name": "Cystic_Duct", "kg_name": "Cystic Duct", "pos_world": (r1_tip0 + 0.005 * cam_right - 0.052 * cam_down + 0.005 * cam_fwd).tolist(), "color": [0.10, 0.85, 0.90], "bgr": (230, 215, 25), "radius": 0.008},
            {"name": "Gallbladder", "kg_name": "Gallbladder", "pos_world": (r1_tip0 + 0.025 * cam_right - 0.012 * cam_down + 0.010 * cam_fwd).tolist(), "color": [0.1, 0.85, 0.25], "bgr": (60, 220, 30), "radius": 0.011},
        ]
        def delta_v3(i: int, n: int) -> np.ndarray:
            a = min(1.0, (i + 1) / 90.0)
            return a * (0.026 * cam_right - 0.008 * cam_down - 0.024 * cam_fwd)

        s3, kf3 = _run_episode(
            "V3_PullBack", os.path.join(OUT_DIR, "video3_pullback.mp4"), 140, "Grasper",
            org_v3, r1_ee0, r1_quat0, delta_v3, (-1, -1), rx_over, rx_endo, shield, ["PullBack"],
        )
        summaries.append(s3)
        if "PullBack" in kf3:
            all_kfs.append(("V3: PullBack", kf3["PullBack"]))

        # Video 4: Hold (OOD Smoke 3.75 s) + Recovery + SafeRetreat (11.5 s)
        org_v4 = [
            {"name": "Gallbladder", "kg_name": "Gallbladder", "pos_world": (r1_tip0 - 0.030 * cam_right - 0.015 * cam_down + 0.010 * cam_fwd).tolist(), "color": [0.1, 0.85, 0.25], "bgr": (60, 220, 30), "radius": 0.011},
            {"name": "Liver", "kg_name": "Liver", "pos_world": (r1_tip0 - 0.056 * cam_right + 0.020 * cam_down + 0.010 * cam_fwd).tolist(), "color": [0.65, 0.15, 0.15], "bgr": (40, 40, 175), "radius": 0.013},
            {"name": "GI_Tract", "kg_name": "Gastrointestinal Tract", "pos_world": (r1_tip0 + 0.058 * cam_right + 0.006 * cam_down + 0.005 * cam_fwd).tolist(), "color": [0.95, 0.45, 0.10], "bgr": (25, 115, 245), "radius": 0.011},
            {"name": "Cystic_Duct", "kg_name": "Cystic Duct", "pos_world": (r1_tip0 - 0.042 * cam_right - 0.036 * cam_down + 0.008 * cam_fwd).tolist(), "color": [0.10, 0.85, 0.90], "bgr": (230, 215, 25), "radius": 0.008},
        ]
        def delta_v4(i: int, n: int) -> np.ndarray:
            if i < 40:
                a = (i + 1) / 40.0
                return a * (-0.012 * cam_right + 0.005 * cam_down)
            if i < 115:
                a = (i - 40) / 75.0
                return (1.0 - a) * (-0.012 * cam_right + 0.005 * cam_down)
            if i < 150:
                a = (i - 115) / 35.0
                return a * (0.010 * cam_right + 0.002 * cam_down)
            a = min(1.0, (i - 150) / 50.0)
            return (1.0 - a) * (0.010 * cam_right + 0.002 * cam_down) + a * (0.048 * cam_right + 0.006 * cam_down + 0.005 * cam_fwd)

        s4, kf4 = _run_episode(
            "V4_Hold_and_SafeRetreat", os.path.join(OUT_DIR, "video4_hold_and_saferetreat.mp4"), 230, "L-Hook",
            org_v4, r1_ee0, r1_quat0, delta_v4, (40, 115), rx_over, rx_endo, shield, ["Hold", "SafeRetreat"],
        )
        summaries.append(s4)
        if "Hold" in kf4:
            all_kfs.append(("V4a: OOD Smoke -> Hold", kf4["Hold"]))
        if "SafeRetreat" in kf4:
            all_kfs.append(("V4b: CRITICAL -> SafeRetreat + PSM1 STOP", kf4["SafeRetreat"]))

        _, n_endo_rx = rx_endo.get("Endoscope")
        _, n_over_rx = rx_over.get("Overview")
    finally:
        rx_endo.close()
        rx_over.close()
        try:
            srv_proc.terminate()
            srv_proc.wait(timeout=4.0)
        except Exception:
            srv_proc.kill()
        _pkill_psm()

    if all_kfs:
        fig, axes = plt.subplots(len(all_kfs), 1, figsize=(13.0, 4.2 * len(all_kfs)), dpi=130)
        if len(all_kfs) == 1:
            axes = [axes]
        for ax, (sname, kf_bgr) in zip(axes, all_kfs):
            ax.imshow(cv2.cvtColor(kf_bgr, cv2.COLOR_BGR2RGB))
            ax.set_title(sname, fontsize=11, fontweight="bold")
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(keyframes_path, dpi=130)
        plt.close(fig)

    elapsed_s = round(time.time() - t0, 2)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_s": elapsed_s,
                "working_dist_z0_cm": z0_cm,
                "keyframes_path": keyframes_path,
                "udp_5014_endo_frames": n_endo_rx,
                "udp_5015_over_frames": n_over_rx,
                "videos": summaries,
            },
            f,
            indent=2,
        )
    print(f"DONE 4 VIDEOS in {elapsed_s}s | endo_rx={n_endo_rx} over_rx={n_over_rx}", flush=True)


if __name__ == "__main__":
    main()
