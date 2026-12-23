#!/usr/bin/env python3
"""
Live Closed-Loop Surgical Navigation Runner for 2-Arm Interactive Liver Retraction.

Connects `psm_liver_retraction_server.py` (Isaac Sim 6.2.0 / Newton) to the full
NeuroSymSurgicalPipeline (`framework/pipeline.py`) in simulator ground-truth mode:
  1. Receives live 640x480 endoscope frames on UDP 5014.
  2. Queries Camera PSM kinematics (`GET_IBVS_STATE`) and projected ground-truth
     deformed organs + Arm 0 grasper tip (`GET_GT_SCENE`) on UDP 5013.
  3. Runs:
       StickyOrganAnchorExtractor -> ClinicalRulebaseV2 -> ConformalSafetyShield
       -> RCMGovernanceController
  4. Drives Arm 2 (Laparoscope) via 3-DOF mechanical RCM Jacobian (`J[:3, :3]`)
     with distal wrist joints locked at 0.0 so RCM error stays < 1.0 mm, plus
     a 35 px / 65 px centering hysteresis deadband and responsive speed tuning.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework.components.anatomy_segmentation.segmentation import OrganMaskPrediction, SegmentationSetting
from framework.pipeline import NeuroSymSurgicalPipeline, _nearest_mask_pixel

UDP_SERVER_IP = "127.0.0.1"
UDP_PORT_R1 = 5012
UDP_PORT_R2 = 5013
UDP_PORT_ENDO_VIDEO = 5014
CONTROL_DT = 0.05
MAX_JOINT_SPEED_RAD_S = 0.80

INNER_DEADBAND_PX = 35.0
OUTER_DEADBAND_PX = 65.0
INNER_DEADBAND_FRAC = 0.25
OUTER_DEADBAND_FRAC = 0.60


def center_radial_frac(tip_px: Tuple[float, float], w: int, h: int) -> float:
    """Normalized elliptical distance from frame center (0=center, 1=frame edge)."""
    dx = (float(tip_px[0]) - w * 0.5) / max(w * 0.5, 1.0)
    dy = (float(tip_px[1]) - h * 0.5) / max(h * 0.5, 1.0)
    return float(np.hypot(dx, dy))


class UDPFrameReceiver:
    """Background non-blocking receiver for 640x480 JPEG frames on UDP 5014."""

    def __init__(self, port: int = UDP_PORT_ENDO_VIDEO) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.2)
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            try:
                data, _ = self.sock.recvfrom(65535)
                arr = np.frombuffer(data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    with self._lock:
                        self._frame = img
            except socket.timeout:
                continue
            except OSError:
                break

    def latest(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def close(self) -> None:
        self._running = False
        try:
            self.sock.close()
        except OSError:
            pass


def rpc(sock: socket.socket, payload: dict, port: int = UDP_PORT_R2) -> dict:
    sock.setblocking(False)
    while True:
        try:
            sock.recvfrom(65535)
        except (BlockingIOError, OSError):
            break
    sock.settimeout(0.5)
    try:
        sock.sendto(json.dumps(payload).encode("utf-8"), (UDP_SERVER_IP, port))
        data, _ = sock.recvfrom(65535)
        return json.loads(data.decode("utf-8"))
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def compute_rcm_error_mm(
    rcm_point_base: np.ndarray,
    p_ee_curr: np.ndarray,
    shaft_axis_base: np.ndarray,
) -> float:
    """Compute perpendicular distance (mm) from locked Trocar RCM to physical PSM shaft line."""
    axis = np.asarray(shaft_axis_base, dtype=float)
    axis /= max(float(np.linalg.norm(axis)), 1e-8)
    diff = rcm_point_base - p_ee_curr
    perp = diff - np.dot(diff, axis) * axis
    return float(np.linalg.norm(perp) * 1000.0)


def rasterize_gt_organs(gt_organs: List[dict], width: int, height: int) -> Tuple[List[OrganMaskPrediction], np.ndarray]:
    """Rasterize projected convex hulls into binary OrganMaskPrediction objects and synthetic depth map."""
    preds: List[OrganMaskPrediction] = []
    depth_map = np.full((height, width), 0.14, dtype=np.float32)

    sorted_organs = sorted(
        gt_organs,
        key=lambda o: float(o.get("nearest_z_m", o.get("z_m", 0.14))),
        reverse=True,
    )
    for idx, org in enumerate(sorted_organs, start=1):
        hull = np.asarray(org.get("hull", []), dtype=np.int32)
        if hull.shape[0] < 3:
            continue
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [hull], 1)
        area_px = int(np.sum(mask > 0))
        if area_px < 10:
            continue
        z_m = float(org.get("nearest_z_m", org.get("z_m", 0.14)))
        depth_map[mask > 0] = z_m
        preds.append(
            OrganMaskPrediction(
                class_id=idx,
                class_name=str(org["name"]),
                mask=mask,
                confidence=0.98,
                area_px=area_px,
            )
        )
    return preds, depth_map


def twist_to_rcm_joint_step(
    cmd_twist_opt: Tuple[float, float, float, float, float, float],
    r_cam_to_base: np.ndarray,
    j_arm: np.ndarray,
    current_joints: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    3-DOF Mechanical RCM Jacobian control:
      Maps optical-frame linear velocity v_opt -> base-frame v_ee_base,
      solves damped 3x3 Jacobian for [yaw, pitch_end, main_insertion],
      and keeps distal wrist joints [3:6] = 0.0 so the PSM pivots purely
      around its mechanical trocar RCM.
    """
    v_opt = np.array(cmd_twist_opt[:3], dtype=float)
    v_ee_base = r_cam_to_base @ v_opt

    j_pos = j_arm[:3, :3]
    damping = 0.015
    a_mat = j_pos @ j_pos.T + (damping ** 2) * np.eye(3)
    dq_rcm = j_pos.T @ np.linalg.solve(a_mat, v_ee_base)

    max_v = float(np.max(np.abs(dq_rcm)))
    if max_v > MAX_JOINT_SPEED_RAD_S:
        dq_rcm = dq_rcm * (MAX_JOINT_SPEED_RAD_S / max_v)

    q_next = np.array(current_joints, dtype=float).copy()
    q_next[:3] = q_next[:3] + dq_rcm * dt
    q_next[3:6] = 0.0
    return q_next


def main() -> None:
    parser = argparse.ArgumentParser(description="Live NeuroSymSurgicalPipeline -> 2-Arm Liver Retraction Server")
    parser.add_argument("--show", action="store_true", help="Show OpenCV HUD window")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window")
    parser.add_argument("--duration", type=float, default=0.0, help="Stop after N seconds (0 = run until Ctrl+C)")
    parser.add_argument("--audit-csv", type=str, default=None, help="Optional rationale audit CSV output path")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print("Connecting to psm_liver_retraction_server on UDP 5013...", flush=True)
    for _ in range(30):
        ping = rpc(sock, {"command": "PING"})
        if ping.get("status") == "connected":
            print(f"[CONNECTED] {ping.get('message')}", flush=True)
            break
        time.sleep(0.5)
    else:
        print("[ERROR] Could not reach psm_liver_retraction_server on UDP 5013.", flush=True)
        return

    st_init = rpc(sock, {"command": "GET_IBVS_STATE"})
    gt_init = rpc(sock, {"command": "GET_GT_SCENE"})
    if st_init.get("status") != "ok" or gt_init.get("status") != "ok":
        print(f"[ERROR] Initial query failed: st={st_init.get('status')}, gt={gt_init.get('status')}", flush=True)
        return

    rcm_point_base = np.array(st_init.get("rcm_point_base", [0.0, 0.0, 0.0]), dtype=float)
    print(f"[RCM] True Mechanical Trocar RCM in base frame: {rcm_point_base.tolist()}", flush=True)

    fx = float(gt_init.get("fx", 427.58))
    fy = float(gt_init.get("fy", 427.58))
    pipeline = NeuroSymSurgicalPipeline(
        seg_setting=SegmentationSetting(name="sim_gt", backend="synthetic_fast"),
        tool_tracker_mode="alternate",
        kg_mode="v8_R1_R6",
        use_crc_gate=True,
        fx=fx,
        fy=fy,
        audit_csv_path=args.audit_csv,
        device="cpu",
    )
    # Calibrate synthetic view-quality thresholds + responsive 3-DOF speed + anti-chatter dwell
    pipeline.view_quality.contrast_smoke_thresh = 0.10
    pipeline.view_quality.contamination_thresh = 0.85
    pipeline.shield.ibvs_gain = 1.2
    pipeline.shield.max_vel_m_s = 0.08
    pipeline.shield.pullback_vel_m_s = 0.05
    pipeline.governance.recovery_dwell_s = 0.8
    pipeline.governance.rcm_limit_mm = 2.0

    vid = UDPFrameReceiver(UDP_PORT_ENDO_VIDEO)
    print("Waiting for first UDP 5014 endoscope frame...", flush=True)
    t_wait = time.time()
    frame = None
    while time.time() - t_wait < 10.0:
        frame = vid.latest()
        if frame is not None:
            break
        time.sleep(0.05)
    if frame is None:
        print("[ERROR] Timed out waiting for UDP 5014 video frames.", flush=True)
        vid.close()
        return

    print("=== LIVE 2-ARM NEURO-SYMBOLIC CAMERA GOVERNANCE ACTIVE ===", flush=True)
    start_t = time.monotonic()
    last_print = 0.0
    center_deadband_holding = True
    boundary_hold = False
    last_tip_3d: Optional[np.ndarray] = None
    last_raw_act: Optional[str] = None
    osc_count = 0

    try:
        while True:
            t0 = time.monotonic()
            if args.duration > 0 and (t0 - start_t) >= args.duration:
                break

            frame = vid.latest()
            if frame is None:
                time.sleep(0.02)
                continue

            st = rpc(sock, {"command": "GET_IBVS_STATE"})
            gt = rpc(sock, {"command": "GET_GT_SCENE"})
            anc = rpc(sock, {"command": "GET_ANCHOR"}, port=UDP_PORT_R1)
            if st.get("status") != "ok" or gt.get("status") != "ok":
                time.sleep(CONTROL_DT)
                continue

            r_cam = np.array(st["R_cam_to_base"], dtype=float)
            p_ee = np.array(st["P_ee_curr"], dtype=float)
            shaft_axis = np.array(st.get("shaft_axis_base", r_cam @ np.array([0.0, 0.0, 1.0])), dtype=float)
            j_arm = np.array(st["jacobian"], dtype=float)
            q_meas = np.array(st["current_joints"], dtype=float)

            rcm_mm = compute_rcm_error_mm(rcm_point_base, p_ee, shaft_axis)

            h, w = frame.shape[:2]
            gt_masks, depth_map = rasterize_gt_organs(gt.get("organs", []), w, h)
            tool_info = gt.get("tool", {})
            tip_px = tuple(tool_info.get("tip_px", [w * 0.5, h * 0.5]))
            tool_depth = float(tool_info.get("depth_m", 0.12))

            tool_moved_3d = False
            if anc.get("status") == "ok" and "actual_tip" in anc:
                tip_3d = np.array(anc["actual_tip"], dtype=float)
                if last_tip_3d is None:
                    last_tip_3d = tip_3d
                if float(np.linalg.norm(tip_3d - last_tip_3d)) > 0.002:  # > 2 mm real 3D tool motion
                    tool_moved_3d = True
                    boundary_hold = False
                    osc_count = 0
                    last_tip_3d = tip_3d

            out = pipeline.step(
                frame_bgr=frame,
                depth_map=depth_map,
                tool_tip_px=tip_px,
                tool_class=str(tool_info.get("class", "Grasper")),
                tool_depth_m=tool_depth,
                current_rcm_mm=rcm_mm,
                now_s=t0,
                precomputed_masks=gt_masks,
            )

            # Detect CenterTool <-> PullBack/MultiOrganReframe limit-cycle while 3D tool is stationary
            if out.action != last_raw_act and out.action in ("CenterTool", "PullBack", "MultiOrganReframe"):
                if last_raw_act in ("CenterTool", "PullBack", "MultiOrganReframe") and not tool_moved_3d:
                    osc_count += 1
                    if osc_count >= 2:
                        boundary_hold = True
            last_raw_act = out.action

            # Percentage-based elliptical hysteresis deadband (25% inner / 60% outer of center-to-edge)
            err_px = float(np.hypot(tip_px[0] - w * 0.5, tip_px[1] - h * 0.5))
            r_frac = center_radial_frac(tip_px, w, h)
            if out.action == "CenterTool":
                if center_deadband_holding:
                    if r_frac > OUTER_DEADBAND_FRAC:
                        center_deadband_holding = False
                else:
                    if r_frac <= INNER_DEADBAND_FRAC:
                        center_deadband_holding = True
            else:
                center_deadband_holding = False

            at_retract_limit = (out.action == "PullBack" and float(q_meas[2]) <= 0.059)
            if out.action == "Hold" or center_deadband_holding or at_retract_limit or boundary_hold:
                effective_act = "Hold"
            else:
                effective_act = out.action

            if effective_act == "Hold":
                rpc(sock, {"command": "STOP"})
            else:
                q_next = twist_to_rcm_joint_step(out.cmd_twist_6d, r_cam, j_arm, q_meas, CONTROL_DT)
                rpc(sock, {"command": "STEP_JOINTS", "joint_positions": q_next.tolist(), "dt": CONTROL_DT})

            tu, tv = float(tip_px[0]), float(tip_px[1])
            tx_n, ty_n = pipeline.anchor_extractor.to_focal_norm(tu, tv)
            p_tool = np.array([tx_n * float(tool_depth), ty_n * float(tool_depth), float(tool_depth)], dtype=np.float64)
            gt_min_dist = {str(o["name"]): float(o["min_dist_m"]) for o in gt.get("organs", []) if "min_dist_m" in o}
            dist_parts = [f"TipZ:{float(tool_depth) * 100.0:.1f}cm"]
            for m in gt_masks:
                if m.class_name in gt_min_dist:
                    d3d_cm = gt_min_dist[m.class_name] * 100.0
                else:
                    nu, nv = _nearest_mask_pixel(m.mask, tu, tv)
                    if nu is None or nv is None:
                        continue
                    nz = float(depth_map[int(nv), int(nu)])
                    nx_n, ny_n = pipeline.anchor_extractor.to_focal_norm(float(nu), float(nv))
                    p_org = np.array([nx_n * nz, ny_n * nz, nz], dtype=np.float64)
                    d3d_cm = float(np.linalg.norm(p_tool - p_org)) * 100.0
                dist_parts.append(f"d({m.class_name}):{d3d_cm:.1f}cm")
            dist_str = " | ".join(dist_parts)

            if t0 - last_print >= 0.5:
                org_names = [m.class_name for m in gt_masks]
                print(
                    f"[F{out.frame_id:04d}] Act={effective_act:<17} Status={out.status_tag:<14} VQ={out.view_quality_state} "
                    f"Err={err_px:5.1f}px RCM={rcm_mm:.2f}mm {dist_str} Rules={out.active_rule_ids} "
                    f"Prot={out.protected_organs} Organs={org_names}",
                    flush=True,
                )
                last_print = t0

            if args.show and not args.headless:
                hud = frame.copy()
                for org in gt.get("organs", []):
                    pts = np.asarray(org["hull"], dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(hud, [pts], True, (0, 220, 120), 2)
                    cv2.putText(hud, org["name"], tuple(pts[0, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 140), 1)
                cv2.circle(hud, (int(tip_px[0]), int(tip_px[1])), 6, (255, 80, 0), -1)
                cx_i, cy_i = int(w * 0.5), int(h * 0.5)
                cv2.ellipse(hud, (cx_i, cy_i), (int(w * 0.5 * INNER_DEADBAND_FRAC), int(h * 0.5 * INNER_DEADBAND_FRAC)), 0, 0, 360, (120, 220, 120), 1)
                cv2.ellipse(hud, (cx_i, cy_i), (int(w * 0.5 * OUTER_DEADBAND_FRAC), int(h * 0.5 * OUTER_DEADBAND_FRAC)), 0, 0, 360, (180, 180, 180), 1)
                cv2.putText(
                    hud,
                    f"{effective_act} | {out.status_tag} | RCM:{rcm_mm:.2f}mm | Err:{err_px:.0f}px",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    hud,
                    f"Rules:{','.join(out.active_rule_ids) or 'None'} | Prot:{','.join(out.protected_organs) or 'None'}",
                    (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )
                cv2.putText(
                    hud,
                    dist_str,
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (120, 255, 255),
                    1,
                )
                cv2.imshow("NeuroSym Live Liver Navigation", hud)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            elapsed = time.monotonic() - t0
            if elapsed < CONTROL_DT:
                time.sleep(CONTROL_DT - elapsed)
    except KeyboardInterrupt:
        pass
    finally:
        rpc(sock, {"command": "STOP"})
        vid.close()
        sock.close()
        if args.show and not args.headless:
            cv2.destroyAllWindows()
        print("Stopped NeuroSym live liver navigation.", flush=True)


if __name__ == "__main__":
    main()
