#!/usr/bin/env python3
"""Managed 2-Arm Simulated Anatomy (Liver Retraction) controller for vision_v2.py."""

from __future__ import annotations

import atexit
import os
import socket
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

FRAMEWORK_ROOT = os.environ.get("SURGICAL_NAV_ROOT", os.path.dirname(os.path.abspath(__file__)))
if FRAMEWORK_ROOT not in sys.path:
    sys.path.insert(0, FRAMEWORK_ROOT)

ISAAC_CONTAINER = os.environ.get("ISAAC_CONTAINER", "isaac-sim-latest")
ISAAC_DISPLAY = os.environ.get("DISPLAY", ":1")

from framework.components.anatomy_segmentation.segmentation import SegmentationSetting
from framework.pipeline import NeuroSymSurgicalPipeline
from run_live_liver_framework import (
    CONTROL_DT,
    INNER_DEADBAND_FRAC,
    OUTER_DEADBAND_FRAC,
    UDP_PORT_R1,
    UDP_PORT_R2,
    center_radial_frac,
    compute_rcm_error_mm,
    rasterize_gt_organs,
    rpc,
    twist_to_rcm_joint_step,
)

LIVER_SERVER_SCRIPT = (
    "/workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/"
    "environments/state_machine/robot_control_antigravity/psm/psm_liver_retraction_server.py"
)

VALID_OVERRIDES = ("auto", "centertool", "hold", "zoom", "saferetreat")
ZOOM_STEP_DIST_M = 0.015
ZOOM_PULSE_DURATION_S = 15.0
ZOOM_IN_VEL_M_S = 0.05
MAX_INSERTION_Q2_M = 0.205

KEY_DELTAS: Dict[str, List[float]] = {
    "w": [0.0, 0.015, 0.0],
    "s": [0.0, -0.015, 0.0],
    "a": [-0.015, 0.0, 0.0],
    "d": [0.015, 0.0, 0.0],
    "q": [0.0, 0.0, 0.015],
    "e": [0.0, 0.0, -0.015],
}


class SimAnatomyManager:
    """Starts/stops psm_liver_retraction_server.py and runs NeuroSymSurgicalPipeline in-process."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._boot_thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._log_fh = None
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._stop_requested = False

        self.booting = False
        self.connected = False
        self.status_message = "SELECT SIMULATED ANATOMY TO LAUNCH"
        self.last_error = ""

        self.pipeline: Optional[NeuroSymSurgicalPipeline] = None
        self.rcm_point_base = np.zeros(3, dtype=float)
        self.center_deadband_holding = True
        self._manual_override: str = "auto"
        self._zoom_until_s: float = 0.0
        self._zoom_target_q2: Optional[float] = None
        self._last_step_t = 0.0
        self._fps = 0.0
        self._last_fps_t = time.monotonic()

        self.frames_processed = 0
        self.latest_action = "IDLE"
        self.latest_raw_action = "IDLE"
        self.latest_rcm_mm = 0.0
        self.latest_organs: List[str] = []
        self.latest_rules: List[str] = []
        self.latest_alert_tier = "NONE"
        self.latest_tool_dist_mm: Optional[float] = None
        self.latest_jpeg_bytes: Optional[bytes] = None
        self.latest_telemetry: dict = {
            "detected": False,
            "is_chasing": False,
            "visual_state": "idle",
            "collision_alert": False,
            "zone_status": "safe",
            "robot_log": "",
            "fps": 0.0,
            "seg_confidence": 0.0,
        }
        atexit.register(self.stop, True)

    def start_async(self) -> dict:
        with self._lock:
            if self.connected or self.booting:
                return self.get_status()
            self._stop_requested = False
            self.booting = True
            self.connected = False
            self.last_error = ""
            self.frames_processed = 0
            self.latest_jpeg_bytes = None
            self.status_message = "STARTING ISAAC SIM LIVER SERVER (25-45s)..."
            self._boot_thread = threading.Thread(target=self._boot_loop, daemon=True)
            self._boot_thread.start()
            return self.get_status()

    def _boot_loop(self) -> None:
        try:
            subprocess.run(
                ["bash", "-c", f"DISPLAY={ISAAC_DISPLAY} xhost +local: >/dev/null 2>&1 || true"],
                timeout=5,
                check=False,
            )
            ping = rpc(self._sock, {"command": "PING"}, port=UDP_PORT_R2)
            if ping.get("status") != "connected":
                self._log_fh = open("/tmp/sim_anatomy_server.log", "w", encoding="utf-8")
                self._proc = subprocess.Popen(
                    [
                        "docker",
                        "exec",
                        "-e",
                        f"DISPLAY={ISAAC_DISPLAY}",
                        "-e",
                        "OMNI_KIT_ACCEPT_EULA=Y",
                        ISAAC_CONTAINER,
                        "/workspace/arena/.venv/bin/python",
                        "-u",
                        LIVER_SERVER_SCRIPT,
                    ],
                    stdout=self._log_fh,
                    stderr=subprocess.STDOUT,
                )

            t_deadline = time.time() + 100.0
            while time.time() < t_deadline and not self._stop_requested:
                ping = rpc(self._sock, {"command": "PING"}, port=UDP_PORT_R2)
                if ping.get("status") == "connected":
                    break
                if self._proc is not None and self._proc.poll() is not None:
                    raise RuntimeError(f"Server exited early (code={self._proc.returncode}). See /tmp/sim_anatomy_server.log")
                time.sleep(0.5)
            else:
                if self._stop_requested:
                    return
                raise TimeoutError("Timed out waiting for psm_liver_retraction_server on UDP 5013")

            if self._stop_requested:
                return

            st_init = rpc(self._sock, {"command": "GET_IBVS_STATE"}, port=UDP_PORT_R2)
            gt_init = rpc(self._sock, {"command": "GET_GT_SCENE"}, port=UDP_PORT_R2)
            if st_init.get("status") != "ok" or gt_init.get("status") != "ok":
                raise RuntimeError(f"Initial query failed: st={st_init.get('status')} gt={gt_init.get('status')}")

            self.rcm_point_base = np.array(st_init.get("rcm_point_base", [0.0, 0.0, 0.0]), dtype=float)
            fx = float(gt_init.get("fx", 427.58))
            fy = float(gt_init.get("fy", 427.58))

            pipe = NeuroSymSurgicalPipeline(
                seg_setting=SegmentationSetting(name="sim_gt", backend="synthetic_fast"),
                tool_tracker_mode="alternate",
                kg_mode="v8_R1_R6",
                use_crc_gate=True,
                fx=fx,
                fy=fy,
                device="cpu",
            )
            pipe.view_quality.contrast_smoke_thresh = 0.10
            pipe.view_quality.contamination_thresh = 0.85
            pipe.shield.ibvs_gain = 1.2
            pipe.shield.max_vel_m_s = 0.08
            pipe.shield.pullback_vel_m_s = 0.05
            pipe.governance.recovery_dwell_s = 0.8
            pipe.governance.rcm_limit_mm = 2.0

            with self._lock:
                self.pipeline = pipe
                self.center_deadband_holding = True
                self.connected = True
                self.booting = False
                self.status_message = "SIMULATED ANATOMY READY"
        except Exception as exc:
            with self._lock:
                self.last_error = str(exc)
                self.booting = False
                self.connected = False
                self.status_message = f"LAUNCH ERROR: {str(exc)[:60]}"

    def process_frame(self, frame_bgr: np.ndarray, show_zones: bool = True) -> None:
        now = time.monotonic()
        with self._lock:
            if not self.connected or self.pipeline is None:
                return
            if (now - self._last_step_t) < (CONTROL_DT * 0.85):
                return
            self._last_step_t = now
            dt_fps = max(now - self._last_fps_t, 1e-4)
            self._last_fps_t = now
            inst_fps = 1.0 / dt_fps
            self._fps = (0.85 * self._fps + 0.15 * inst_fps) if self._fps > 0 else inst_fps
            pipe = self.pipeline

        st = rpc(self._sock, {"command": "GET_IBVS_STATE"}, port=UDP_PORT_R2)
        gt = rpc(self._sock, {"command": "GET_GT_SCENE"}, port=UDP_PORT_R2)
        if st.get("status") != "ok" or gt.get("status") != "ok":
            return

        r_cam = np.array(st["R_cam_to_base"], dtype=float)
        p_ee = np.array(st["P_ee_curr"], dtype=float)
        shaft_axis = np.array(st.get("shaft_axis_base", r_cam @ np.array([0.0, 0.0, 1.0])), dtype=float)
        j_arm = np.array(st["jacobian"], dtype=float)
        q_meas = np.array(st["current_joints"], dtype=float)
        rcm_mm = compute_rcm_error_mm(self.rcm_point_base, p_ee, shaft_axis)

        h, w = frame_bgr.shape[:2]
        gt_organs = gt.get("organs", [])
        gt_masks, depth_map = rasterize_gt_organs(gt_organs, w, h)
        tool_info = gt.get("tool", {})
        tip_px = tuple(tool_info.get("tip_px", [w * 0.5, h * 0.5]))
        tool_depth = float(tool_info.get("depth_m", 0.12))

        out = pipe.step(
            frame_bgr=frame_bgr,
            depth_map=depth_map,
            tool_tip_px=tip_px,
            tool_class=str(tool_info.get("class", "Grasper")),
            tool_depth_m=tool_depth,
            current_rcm_mm=rcm_mm,
            now_s=now,
            precomputed_masks=gt_masks,
        )

        err_px = float(np.hypot(tip_px[0] - w * 0.5, tip_px[1] - h * 0.5))
        r_frac = center_radial_frac(tip_px, w, h)
        override = self.get_manual_override()
        cmd_twist = tuple(float(v) for v in out.cmd_twist_6d)

        if override == "hold":
            self.center_deadband_holding = False
            effective_act = "Hold [OVR]"
            cmd_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        elif override == "centertool":
            tx = (tip_px[0] - w * 0.5) / max(pipe.shield.fx, 1.0)
            ty = (tip_px[1] - h * 0.5) / max(pipe.shield.fy, 1.0)
            tz = max(tool_depth, 0.04)
            vx, vy, vz = pipe.shield._clip_vel(
                pipe.shield.ibvs_gain * tx * tz,
                pipe.shield.ibvs_gain * ty * tz,
                0.0,
            )
            scale = max(float(out.twist_scale), 0.25)
            if self.center_deadband_holding and r_frac > OUTER_DEADBAND_FRAC:
                self.center_deadband_holding = False
            elif (not self.center_deadband_holding) and r_frac <= INNER_DEADBAND_FRAC:
                self.center_deadband_holding = True
            if self.center_deadband_holding:
                effective_act = "Hold [OVR]"
                cmd_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                effective_act = "CenterTool [OVR]"
                cmd_twist = (vx * scale, vy * scale, vz * scale, 0.0, 0.0, 0.0)
        elif override == "zoom":
            self.center_deadband_holding = False
            with self._lock:
                if self._zoom_target_q2 is None:
                    self._zoom_target_q2 = min(float(q_meas[2]) + ZOOM_STEP_DIST_M, MAX_INSERTION_Q2_M)
                target_q2 = self._zoom_target_q2
            rem = target_q2 - float(q_meas[2])
            if rem <= 0.0005:
                with self._lock:
                    self._manual_override = "hold"
                    self._zoom_until_s = 0.0
                    self._zoom_target_q2 = None
                effective_act = "Hold [OVR]"
                cmd_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                vz = min(ZOOM_IN_VEL_M_S, rem / max(CONTROL_DT, 1e-3))
                effective_act = f"ZoomIn [OVR {rem*100:.1f}cm]"
                cmd_twist = (0.0, 0.0, vz, 0.0, 0.0, 0.0)
        elif override == "saferetreat":
            self.center_deadband_holding = False
            effective_act = "SafeRetreat [OVR]"
            cmd_twist = (0.0, 0.0, -pipe.shield.retreat_vel_m_s, 0.0, 0.0, 0.0)
        else:
            if out.action == "CenterTool":
                if self.center_deadband_holding and r_frac > OUTER_DEADBAND_FRAC:
                    self.center_deadband_holding = False
                elif (not self.center_deadband_holding) and r_frac <= INNER_DEADBAND_FRAC:
                    self.center_deadband_holding = True
            else:
                self.center_deadband_holding = False

            at_retract_limit = (out.action == "PullBack" and float(q_meas[2]) <= 0.059)
            effective_act = "Hold" if (out.action == "Hold" or self.center_deadband_holding or at_retract_limit) else out.action

        if effective_act.startswith("Hold"):
            rpc(self._sock, {"command": "STOP"}, port=UDP_PORT_R2)
        else:
            q_next = twist_to_rcm_joint_step(cmd_twist, r_cam, j_arm, q_meas, CONTROL_DT)
            rpc(self._sock, {"command": "STEP_JOINTS", "joint_positions": q_next.tolist(), "dt": CONTROL_DT}, port=UDP_PORT_R2)

        if override == "saferetreat" or out.action == "SafeRetreat" or out.oar_alert_tier == "CRITICAL":
            rpc(self._sock, {"command": "STOP"}, port=UDP_PORT_R1)

        min_d_mm = None
        dists = [float(o["min_dist_m"]) * 1000.0 for o in gt_organs if "min_dist_m" in o]
        if dists:
            min_d_mm = round(min(dists), 2)

        hud = frame_bgr.copy()
        if show_zones:
            for org in gt_organs:
                pts = np.asarray(org["hull"], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(hud, [pts], True, (0, 220, 120), 2)
                cv2.putText(hud, org["name"], tuple(pts[0, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 140), 1)
        cv2.circle(hud, (int(tip_px[0]), int(tip_px[1])), 6, (255, 80, 0), -1)
        cx_i, cy_i = int(w * 0.5), int(h * 0.5)
        cv2.ellipse(hud, (cx_i, cy_i), (int(w * 0.5 * INNER_DEADBAND_FRAC), int(h * 0.5 * INNER_DEADBAND_FRAC)), 0, 0, 360, (120, 220, 120), 1)
        cv2.ellipse(hud, (cx_i, cy_i), (int(w * 0.5 * OUTER_DEADBAND_FRAC), int(h * 0.5 * OUTER_DEADBAND_FRAC)), 0, 0, 360, (180, 180, 180), 1)
        cv2.putText(
            hud,
            f"SimAnatomy | {effective_act} (Raw:{out.action}) | RCM:{rcm_mm:.2f}mm | Err:{err_px:.0f}px",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            hud,
            f"Rules:{','.join(out.active_rule_ids) or 'None'} | Prot:{','.join(out.protected_organs) or 'None'} | VQ:{out.view_quality_state}",
            (10, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
        )
        if override != "auto":
            cv2.putText(
                hud,
                f"MANUAL OVERRIDE: {override.upper()}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 165, 255),
                2,
            )
        ret, buf = cv2.imencode(".jpg", hud)
        if ret:
            self.latest_jpeg_bytes = buf.tobytes()

        z_status = "red" if out.oar_alert_tier == "CRITICAL" else ("orange" if out.oar_alert_tier == "ADVISORY" else "safe")
        v_state = "chasing" if effective_act != "Hold" else "resting"
        self.frames_processed += 1
        self.latest_action = effective_act
        self.latest_raw_action = out.action
        self.latest_rcm_mm = round(rcm_mm, 3)
        self.latest_organs = [m.class_name for m in gt_masks]
        self.latest_rules = list(out.active_rule_ids)
        self.latest_alert_tier = out.oar_alert_tier
        self.latest_tool_dist_mm = min_d_mm
        self.latest_telemetry = {
            "detected": True,
            "is_chasing": (effective_act != "Hold"),
            "visual_state": v_state,
            "collision_alert": (out.oar_alert_tier == "CRITICAL"),
            "zone_status": z_status,
            "robot_log": (
                f"[SIM-ANATOMY F{self.frames_processed:04d}] Act={effective_act} "
                f"RCM={rcm_mm:.2f}mm Err={err_px:.0f}px Rules={out.active_rule_ids}"
            ),
            "fps": round(self._fps, 1),
            "seg_confidence": 0.98,
        }

    def handle_key(self, key: str) -> dict:
        k = str(key).strip().lower()
        if k in KEY_DELTAS:
            res = rpc(self._sock, {"command": "MOVE_TOOL_DELTA", "delta": KEY_DELTAS[k]}, port=UDP_PORT_R1)
            return {"status": "ok", "key": k, "server_resp": res}
        if k == "r":
            r1 = rpc(self._sock, {"command": "HOME"}, port=UDP_PORT_R1)
            r2 = rpc(self._sock, {"command": "HOME", "duration": 0.6}, port=UDP_PORT_R2)
            return {"status": "ok", "key": k, "r1": r1, "r2": r2}
        if k in ("stop", " "):
            r1 = rpc(self._sock, {"command": "STOP"}, port=UDP_PORT_R1)
            r2 = rpc(self._sock, {"command": "STOP"}, port=UDP_PORT_R2)
            return {"status": "ok", "key": k, "r1": r1, "r2": r2}
        return {"status": "ignored", "key": k}

    def set_manual_override(self, mode: str) -> dict:
        m = str(mode).strip().lower()
        if m not in VALID_OVERRIDES:
            return {"status": "error", "message": f"Invalid override: {mode}"}
        with self._lock:
            self._manual_override = m
            self._zoom_until_s = (time.monotonic() + ZOOM_PULSE_DURATION_S) if m == "zoom" else 0.0
            self._zoom_target_q2 = None
        return {"status": "ok", "manual_override": m}

    def get_manual_override(self) -> str:
        with self._lock:
            if self._manual_override == "zoom" and time.monotonic() >= self._zoom_until_s:
                self._manual_override = "hold"
                self._zoom_until_s = 0.0
                self._zoom_target_q2 = None
            return self._manual_override

    def get_status(self) -> dict:
        return {
            "booting": self.booting,
            "connected": self.connected,
            "status_message": self.status_message,
            "last_error": self.last_error,
            "frames_processed": self.frames_processed,
            "action": self.latest_action,
            "raw_action": self.latest_raw_action,
            "manual_override": self.get_manual_override(),
            "rcm_mm": self.latest_rcm_mm,
            "organs": self.latest_organs,
            "rules": self.latest_rules,
            "alert_tier": self.latest_alert_tier,
            "tool_dist_mm": self.latest_tool_dist_mm,
            "fps": round(self._fps, 1),
        }

    def stop(self, stop_docker_server: bool = True) -> dict:
        with self._lock:
            self._stop_requested = True
            self.booting = False
            self.connected = False
            self.status_message = "SIMULATED ANATOMY STOPPED"
            self._manual_override = "auto"
            self._zoom_until_s = 0.0
            self._zoom_target_q2 = None
            pipe = self.pipeline
            self.pipeline = None
            proc = self._proc
            self._proc = None
            log_fh = self._log_fh
            self._log_fh = None

        try:
            rpc(self._sock, {"command": "STOP"}, port=UDP_PORT_R2)
        except Exception:
            pass
        if pipe is not None:
            try:
                pipe.close()
            except Exception:
                pass
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass
        if stop_docker_server:
            subprocess.run(
                [
                    "docker",
                    "exec",
                    ISAAC_CONTAINER,
                    "pkill",
                    "-9",
                    "-f",
                    "psm_liver_retraction_server.py|omni.telemetry.transmitter",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
        return {"status": "stopped"}
