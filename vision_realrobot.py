#!/usr/bin/env python3
"""
Dedicated Single-View Real-Robot Surgical Navigation Dashboard (vision_realrobot.py)

Connects directly to the physical Niryo Ned / Ned2 low-level controller
(`deployment_code/ned2_tracking_deploy.py` inside the `ned2_sim_new` ROS Noetic
Docker container), with a single tracking view and a toggle between:
  1. Original Vision Stack: SAM 2.1 Tiny + ZoeDepth / Depth-Anything-V2 + Mask2Former Auto-Detect
  2. New Neuro-Symbolic Framework: Mask2Former B3 + DARES + YOLOv8 + Conformal Safety Shield + RCM + Manual Override

Run on host in 'sasvi' conda environment:
  cd /home/gaurav && /home/gaurav/.conda/envs/sasvi/bin/python -u /home/gaurav/surgical_navigation_antigravity/vision_realrobot.py
"""

from __future__ import annotations

import argparse
import atexit
import gc
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.utils import secure_filename

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from framework_dashboard_runner import FrameworkDashboardRunner
from telemetry import IOManager
from tracking_math import TipTracker, get_tip_and_angle
from vision_models import (
    Mask2FormerDetector,
    infer_depth,
    load_depth_anything_v2_model,
    load_single_sam2_predictor,
    load_zoedepth_model,
)

app = Flask(
    __name__,
    template_folder=os.path.join(ROOT_DIR, "templates"),
)
UPLOAD_FOLDER = os.path.join(ROOT_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

parser = argparse.ArgumentParser(description="Real-Robot Single-View Surgical Navigation Dashboard")
parser.add_argument("--depth-model", type=str, default="zoedepth", choices=["zoedepth", "depth_anything_v2"])
parser.add_argument("--port", type=int, default=5002)
parser.add_argument("--camera-index", type=int, default=0)
args, _ = parser.parse_known_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[REAL-ROBOT] Starting on {device} | Port {args.port} | Depth={args.depth_model}")

NED2_CONTAINER = os.environ.get("NED2_CONTAINER", "ned2_sim_new")
CONTAINER_DEPLOY_DIR = "/root/ned2_ws/robot_control_antigravity/deployment_code"
HOST_DEPLOY_SCRIPT = os.path.join(ROOT_DIR, "deployment_code", "ned2_tracking_deploy.py")
HOST_SYNCRO5_SCRIPT = os.path.join(ROOT_DIR, "deployment_code", "syncro5_tracking_deploy.py")
ROS_SETUP = "source /opt/ros/noetic/setup.bash && source /root/ned2_ws/devel/setup.bash"

VISION_UDP_PORT = 5010
CONTROL_UDP_PORT = 5007
TELEMETRY_UDP_PORT = 5008

active_depth_model = (
    load_zoedepth_model(device) if args.depth_model == "zoedepth" else load_depth_anything_v2_model(device)
)
io_manager = IOManager()
framework_runner = FrameworkDashboardRunner(device=device)

gpu_lock = threading.Lock()
state_lock = threading.Lock()

source_mode = "camera"          # "camera" | "video"
camera_index = int(args.camera_index)
camera_profile_name = "webcam"  # "webcam" | "laparoscope"
active_video_path = ""
video_paused = True
video_needs_replay = False
last_read_frame = None
video_fps = 30.0

use_framework_enabled = False
fine_dissection_lock_enabled = False
show_safety_zones = True
auto_detect_enabled = False
click_order = "tool_first"

CHECKPOINT_PATH = os.environ.get(
    "SURGICAL_NAV_M2F_CKPT",
    os.path.join(ROOT_DIR, "models", "checkpoints", "mask2former_endoscapes_b3_best.pth"),
)
if not os.path.isfile(CHECKPOINT_PATH):
    legacy_ckpt = "/home/gaurav/automatic_detection_module/mask2former_cholec_dice.pth"
    if os.path.isfile(legacy_ckpt):
        CHECKPOINT_PATH = legacy_ckpt

semantic_detector = None
_detector_lock = threading.Lock()

direct_udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
last_cam_rx_time = 0.0
last_robot_telem_time = 0.0
robot_telem_rcm_mm = 0.0
robot_telem_state = "IDLE"
robot_telem_log = ""


def _make_blank_frame(msg: str) -> bytes:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, msg, (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 120, 255), 2)
    ret, buf = cv2.imencode(".jpg", img)
    return buf.tobytes() if ret else b""


def _blend_mask_inplace(img: np.ndarray, mask: np.ndarray, color_bgr: tuple[int, int, int], alpha: float) -> None:
    if mask is None:
        return
    m = mask > 0
    if not np.any(m):
        return
    col = np.array(color_bgr, dtype=np.float32)
    img[m] = (img[m].astype(np.float32) * (1.0 - alpha) + col * alpha).astype(np.uint8)


class TrackedTarget:
    def __init__(self, obj_id: int, predictor) -> None:
        self.obj_id = obj_id
        self.predictor = predictor
        self.is_active = False
        self.mask = None


class RealRobotVisionSession:
    def __init__(self) -> None:
        self.pred_tool = load_single_sam2_predictor(device)
        self.pred_organ = load_single_sam2_predictor(device)
        self.tool_target = TrackedTarget(1, self.pred_tool)
        self.organ_target = TrackedTarget(2, self.pred_organ)
        self.tracker = TipTracker()
        self.pending_clicks: list[dict] = []
        self.click_lock = threading.Lock()
        self.depth_lock = threading.Lock()
        self.current_rgb_frame = None
        self.current_frame_seq = 0
        self.latest_depth_map = None
        self.latest_jpeg_bytes: bytes | None = None
        self.propagate_counter = 0
        self.frame_counter = 0
        self.smooth_fps = 0.0
        self.last_frame_time = time.time()
        self.map_generated = False
        self.mapx = None
        self.mapy = None
        self.last_profile_name = None
        self.latest_telemetry = {
            "detected": False,
            "is_chasing": False,
            "visual_state": "resting",
            "collision_alert": False,
            "zone_status": "safe",
            "robot_log": "",
            "fps": 0.0,
        }


session = RealRobotVisionSession()


def get_semantic_detector():
    global semantic_detector
    if semantic_detector is None:
        with _detector_lock:
            if semantic_detector is None:
                with gpu_lock:
                    semantic_detector = Mask2FormerDetector(
                        checkpoint_path=CHECKPOINT_PATH,
                        num_classes=13,
                        ignore_indices=[0],
                        device=device,
                    )
    return semantic_detector


class RealRobotControllerManager:
    """Launches & monitors ned2_tracking_deploy.py (ROS Docker) or syncro5_tracking_deploy.py (Python SDK)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.status = "stopped"  # "stopped" | "running" | "error"
        self.mode = "none"       # "none" | "check" | "dry_run" | "live"
        self.robot_type = "niryo_ned2"  # "niryo_ned2" | "syncro5"
        self.message = "Idle — select Robot, enter IP, and click Check Link, Dry Run, or Start Live Robot"
        self.ned2_ip = os.environ.get("NED2_IP", "10.9.7.100")
        self.pc_ip = os.environ.get("PC_IP", "10.9.7.29")
        self.use_rcm = True
        self._proc: subprocess.Popen | None = None
        self._logs: deque[str] = deque(maxlen=80)

    def _log(self, line: str) -> None:
        txt = line.rstrip()
        if txt:
            self._logs.append(txt)

    def _stream(self, proc: subprocess.Popen) -> None:
        if proc.stdout is None:
            return
        try:
            for raw in iter(proc.stdout.readline, ""):
                if not raw:
                    break
                self._log(raw)
        except Exception:
            pass
        rc = proc.poll()
        with self._lock:
            if self._proc is proc:
                self._proc = None
                self.status = "stopped" if (rc in (0, None)) else "error"
                self.message = f"Controller exited (code={rc})"

    def _ensure_container_and_sync(self) -> None:
        state = subprocess.check_output(
            ["docker", "inspect", "-f", "{{.State.Running}}", NED2_CONTAINER],
            text=True,
            timeout=4.0,
        ).strip()
        if state != "true":
            subprocess.run(["docker", "start", NED2_CONTAINER], check=True, timeout=15.0)
        if os.path.isfile(HOST_DEPLOY_SCRIPT):
            subprocess.run(
                ["docker", "cp", HOST_DEPLOY_SCRIPT, f"{NED2_CONTAINER}:{CONTAINER_DEPLOY_DIR}/ned2_tracking_deploy.py"],
                check=True,
                timeout=5.0,
            )

    def launch(self, mode: str, ned2_ip: str, pc_ip: str, use_rcm: bool, robot_type: str = "niryo_ned2") -> dict:
        if mode not in ("check", "dry_run", "live"):
            return {"status": "error", "message": f"Invalid mode: {mode}"}
        if robot_type not in ("niryo_ned2", "syncro5"):
            return {"status": "error", "message": f"Invalid robot_type: {robot_type}"}
        self.stop()
        with self._lock:
            self.robot_type = robot_type
            self.ned2_ip = ned2_ip.strip() or self.ned2_ip
            self.pc_ip = pc_ip.strip() or self.pc_ip
            self.use_rcm = bool(use_rcm)
            self.mode = mode
            self._logs.clear()

        flags = ["--rcm" if self.use_rcm else "--no-rcm", "--port", str(VISION_UDP_PORT)]
        if mode == "check":
            flags.append("--check")
        elif mode == "dry_run":
            flags.extend(["--dry-run", "--yes"])
        else:
            flags.append("--yes")

        if robot_type == "syncro5":
            cmd = [sys.executable, "-u", HOST_SYNCRO5_SCRIPT, "--ip", self.ned2_ip] + flags
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            with self._lock:
                self._proc = proc
                self.status = "running"
                self.message = f"Running Syncro 5 {mode} (RCM={'ON' if self.use_rcm else 'OFF'}) -> {self.ned2_ip}"
            threading.Thread(target=self._stream, args=(proc,), daemon=True).start()
            return self.get_state()

        try:
            self._ensure_container_and_sync()
        except Exception as exc:
            with self._lock:
                self.status = "error"
                self.message = f"Docker error: {exc}"
            return self.get_state()

        inner = (
            f"{ROS_SETUP} && "
            f"export ROS_MASTER_URI=http://{self.ned2_ip}:11311 && "
            f"export ROS_IP={self.pc_ip} && "
            f"cd {CONTAINER_DEPLOY_DIR} && "
            f"python3 -u ned2_tracking_deploy.py {' '.join(flags)}"
        )
        proc = subprocess.Popen(
            ["docker", "exec", NED2_CONTAINER, "bash", "-c", inner],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self._lock:
            self._proc = proc
            self.status = "running"
            self.message = f"Running Ned2 {mode} (RCM={'ON' if self.use_rcm else 'OFF'}) -> {self.ned2_ip}"
        threading.Thread(target=self._stream, args=(proc,), daemon=True).start()
        return self.get_state()

    def stop(self) -> dict:
        io_manager.send_control_signal(b"STOP_ROBOT", CONTROL_UDP_PORT)
        with self._lock:
            proc = self._proc
            self._proc = None
            rtype = self.robot_type
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if rtype == "niryo_ned2":
            try:
                subprocess.run(
                    ["docker", "exec", NED2_CONTAINER, "pkill", "-f", "ned2_tracking_deploy.py"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                )
                time.sleep(0.2)
                subprocess.run(
                    ["docker", "exec", NED2_CONTAINER, "pkill", "-9", "-f", "ned2_tracking_deploy.py"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                )
            except Exception:
                pass
        with self._lock:
            self.status = "stopped"
            self.mode = "none"
            self.message = "Controller stopped"
        return self.get_state()

    def get_state(self) -> dict:
        with self._lock:
            return {
                "status": self.status,
                "mode": self.mode,
                "robot_type": self.robot_type,
                "message": self.message,
                "ned2_ip": self.ned2_ip,
                "pc_ip": self.pc_ip,
                "use_rcm": self.use_rcm,
                "logs": list(self._logs)[-25:],
            }


robot_mgr = RealRobotControllerManager()


def clear_tracking_state() -> None:
    with gpu_lock:
        for t in (session.tool_target, session.organ_target):
            if t.predictor is not None and hasattr(t.predictor, "reset_state"):
                try:
                    t.predictor.reset_state()
                except Exception:
                    pass
            t.is_active = False
            t.mask = None
    session.tracker = TipTracker()
    session.frame_counter = 0


def init_target(target_obj: TrackedTarget, frame: np.ndarray, prompt_data: dict) -> None:
    if target_obj.predictor is None:
        return
    with gpu_lock:
        if hasattr(target_obj.predictor, "reset_state"):
            target_obj.predictor.reset_state()
        target_obj.predictor.load_first_frame(frame)
        if prompt_data["type"] == "box":
            bbox = np.array(prompt_data["bbox"], dtype=np.float32)
            _, out_obj_ids, out_mask_logits = target_obj.predictor.add_new_prompt(
                frame_idx=0, obj_id=target_obj.obj_id, bbox=bbox
            )
        else:
            pts = np.array([[prompt_data["x"], prompt_data["y"]]], dtype=np.float32)
            lbs = np.array([1], dtype=np.int32)
            _, out_obj_ids, out_mask_logits = target_obj.predictor.add_new_prompt(
                frame_idx=0, obj_id=target_obj.obj_id, points=pts, labels=lbs
            )
    target_obj.is_active = True
    target_obj.mask = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze()


def propagate_target(target_obj: TrackedTarget, frame: np.ndarray) -> None:
    if not target_obj.is_active or target_obj.predictor is None:
        return
    try:
        with gpu_lock:
            _, out_mask_logits = target_obj.predictor.track(frame)
        target_obj.mask = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze()
    except Exception:
        pass


def depth_worker() -> None:
    last_seq = -1
    while True:
        if use_framework_enabled:
            time.sleep(0.05)
            continue
        frame_to_proc = None
        seq = -1
        with session.depth_lock:
            if session.current_rgb_frame is not None and session.current_frame_seq != last_seq:
                frame_to_proc = session.current_rgb_frame.copy()
                seq = session.current_frame_seq
        if frame_to_proc is not None:
            with gpu_lock:
                d_map = infer_depth(active_depth_model, frame_to_proc, device, model_type=args.depth_model)
            with session.depth_lock:
                session.latest_depth_map = d_map
                last_seq = seq
        time.sleep(0.02)


def telemetry_rx_worker() -> None:
    global last_robot_telem_time, robot_telem_rcm_mm, robot_telem_state, robot_telem_log
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("0.0.0.0", TELEMETRY_UDP_PORT))
        sock.settimeout(0.5)
    except OSError:
        return
    while True:
        try:
            data, _ = sock.recvfrom(4096)
            pkt = json.loads(data.decode("utf-8"))
            last_robot_telem_time = time.time()
            if "rcm_deviation_mm" in pkt:
                robot_telem_rcm_mm = float(pkt["rcm_deviation_mm"])
            elif "rcm_mm" in pkt:
                robot_telem_rcm_mm = float(pkt["rcm_mm"])
            if "tracking_state" in pkt:
                robot_telem_state = str(pkt["tracking_state"])
            elif "state" in pkt:
                robot_telem_state = str(pkt["state"])
            if "robot_log" in pkt:
                robot_telem_log = str(pkt["robot_log"])
        except (socket.timeout, OSError, ValueError):
            continue


def process_frame(frame: np.ndarray) -> None:
    now = time.time()
    dt = max(now - session.last_frame_time, 1e-4)
    session.last_frame_time = now
    session.smooth_fps = 0.9 * session.smooth_fps + 0.1 * (1.0 / dt) if session.smooth_fps > 0 else (1.0 / dt)

    h_cam, w_cam = frame.shape[:2]
    prof_name = camera_profile_name
    if prof_name in config.CAMERA_PROFILES:
        cam_profile = config.CAMERA_PROFILES[prof_name]
    else:
        cam_profile = {
            "width": w_cam,
            "height": h_cam,
            "fx": float(w_cam),
            "fy": float(w_cam),
            "cx": float(w_cam / 2.0),
            "cy": float(h_cam / 2.0),
            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "calib_factor": 1.0,
        }

    if any(c != 0.0 for c in cam_profile.get("dist_coeffs", [])):
        if (not session.map_generated) or (session.last_profile_name != prof_name):
            cam_matrix = np.array(
                [[cam_profile["fx"], 0.0, cam_profile["cx"]], [0.0, cam_profile["fy"], cam_profile["cy"]], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            session.mapx, session.mapy = cv2.initUndistortRectifyMap(
                cam_matrix, np.array(cam_profile["dist_coeffs"]), None, cam_matrix, (w_cam, h_cam), cv2.CV_32FC1
            )
            session.map_generated = True
            session.last_profile_name = prof_name
        frame = cv2.remap(frame, session.mapx, session.mapy, cv2.INTER_LINEAR)

    if use_framework_enabled:
        hud_bgr, fw_telem, _ = framework_runner.process_frame(
            frame_bgr=frame,
            target_udp_port=VISION_UDP_PORT,
            show_zones=show_safety_zones,
            fine_dissection_lock=fine_dissection_lock_enabled,
            udp_sock=direct_udp_sock,
            udp_host=config.UDP_HOST,
            io_manager=io_manager,
            current_rcm_mm=robot_telem_rcm_mm,
        )
        session.latest_telemetry = fw_telem
        ret, buf = cv2.imencode(".jpg", hud_bgr)
        if ret:
            session.latest_jpeg_bytes = buf.tobytes()
        return

    with session.depth_lock:
        session.current_rgb_frame = frame
        session.current_frame_seq += 1
        local_depth_map = session.latest_depth_map

    with session.click_lock:
        while session.pending_clicks:
            prompt = session.pending_clicks.pop(0)
            if prompt.get("type") == "clear":
                clear_tracking_state()
            elif prompt.get("target") == "tool":
                init_target(session.tool_target, frame, prompt)
            elif prompt.get("target") == "organ":
                init_target(session.organ_target, frame, prompt)
            else:
                if not session.tool_target.is_active:
                    init_target(session.tool_target, frame, prompt)
                elif not session.organ_target.is_active:
                    init_target(session.organ_target, frame, prompt)
                else:
                    clear_tracking_state()
                    init_target(session.tool_target, frame, prompt)

    if auto_detect_enabled and (not session.tool_target.is_active or not session.organ_target.is_active):
        det = get_semantic_detector()
        with gpu_lock:
            tool_pt = det.predict_centroid(frame, [5, 9]) if not session.tool_target.is_active else None
            organ_pt = det.predict_centroid(frame, [10, 8, 2]) if not session.organ_target.is_active else None
        if tool_pt is not None and not session.tool_target.is_active:
            init_target(session.tool_target, frame, {"type": "point", "x": tool_pt[0], "y": tool_pt[1], "target": "tool"})
        if organ_pt is not None and not session.organ_target.is_active:
            init_target(session.organ_target, frame, {"type": "point", "x": organ_pt[0], "y": organ_pt[1], "target": "organ"})

    session.propagate_counter += 1
    if session.propagate_counter % config.PROPAGATE_EVERY == 0:
        propagate_target(session.tool_target, frame)
        propagate_target(session.organ_target, frame)

    processed = frame.copy()
    is_detected = False
    t_x = t_y = b_area = 0
    tool_depth = 0.15
    o_x = o_y = organ_depth = None

    if session.organ_target.is_active and session.organ_target.mask is not None:
        om_u8 = (session.organ_target.mask * 255).astype(np.uint8)
        M = cv2.moments(om_u8)
        if M["m00"] != 0:
            o_x, o_y = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            if local_depth_map is not None:
                patch = local_depth_map[max(0, o_y - 15) : min(h_cam, o_y + 15), max(0, o_x - 15) : min(w_cam, o_x + 15)]
                if patch.size > 0:
                    organ_depth = float(np.median(patch)) * cam_profile["calib_factor"]
            _blend_mask_inplace(processed, session.organ_target.mask, (0, 0, 200), config.ALPHA_OVERLAY)
            if show_safety_zones:
                fx_v = cam_profile["fx"]
                r_red = int((0.04 * fx_v) / organ_depth) if (organ_depth and organ_depth > 0.05) else config.SAFE_RADIUS_PX
                r_org = int((0.08 * fx_v) / organ_depth) if (organ_depth and organ_depth > 0.05) else config.SAFE_RADIUS_PX * 2
                cnts, _ = cv2.findContours(om_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                m_red = np.zeros_like(om_u8)
                m_org = np.zeros_like(om_u8)
                cv2.drawContours(m_red, cnts, -1, 255, max(1, r_red * 2))
                cv2.drawContours(m_org, cnts, -1, 255, max(1, r_org * 2))
                cv2.drawContours(m_red, cnts, -1, 255, -1)
                cv2.drawContours(m_org, cnts, -1, 255, -1)
                _blend_mask_inplace(processed, (m_org > 0) & (m_red == 0), (0, 140, 255), 0.16)
                _blend_mask_inplace(processed, m_red > 0, (0, 0, 255), 0.25)

    if session.tool_target.is_active and session.tool_target.mask is not None:
        tm_u8 = (session.tool_target.mask * 255).astype(np.uint8)
        _blend_mask_inplace(processed, session.tool_target.mask, (0, 255, 0), config.ALPHA_OVERLAY)
        ys, xs = np.where(tm_u8 > 0)
        if xs.size > 0:
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            b_area = (x1 - x0) * (y1 - y0)
            raw_tip, _ = get_tip_and_angle(tm_u8)
            if raw_tip is not None:
                is_detected = True
                t_x, t_y = session.tracker.update(raw_tip[0], raw_tip[1])
                if local_depth_map is not None:
                    patch = local_depth_map[max(0, int(t_y) - 10) : min(h_cam, int(t_y) + 10), max(0, int(t_x) - 10) : min(w_cam, int(t_x) + 10)]
                    if patch.size > 0:
                        tool_depth = float(np.median(patch)) * cam_profile["calib_factor"]
                cv2.circle(processed, (int(t_x), int(t_y)), 6, (255, 80, 0), -1)

    cv2.putText(
        processed,
        f"[ORIGINAL] FPS:{session.smooth_fps:.1f} | Depth:{tool_depth:.2f}m | RCM:{robot_telem_rcm_mm:.2f}mm",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 255, 255),
        2,
    )

    pkt = {
        "governed": False,
        "detected": is_detected,
        "tip_x": float(t_x),
        "tip_y": float(t_y),
        "bbox_area": int(b_area),
        "depth_m": float(tool_depth),
        "fx": float(cam_profile["fx"]),
        "fy": float(cam_profile["fy"]),
        "cx": float(cam_profile["cx"]),
        "cy": float(cam_profile["cy"]),
        "img_width": float(w_cam),
        "img_height": float(h_cam),
    }
    try:
        direct_udp_sock.sendto(json.dumps(pkt).encode("utf-8"), (config.UDP_HOST, VISION_UDP_PORT))
    except Exception:
        pass

    session.latest_telemetry = {
        "detected": is_detected,
        "is_chasing": (robot_telem_state not in ("IDLE", "RESTING", "LOST")),
        "visual_state": "chasing" if robot_telem_state not in ("IDLE", "RESTING", "LOST") else "resting",
        "collision_alert": False,
        "zone_status": "safe",
        "robot_log": robot_telem_log,
        "fps": round(session.smooth_fps, 1),
    }
    ret, buf = cv2.imencode(".jpg", processed)
    if ret:
        session.latest_jpeg_bytes = buf.tobytes()


def capture_loop() -> None:
    global last_cam_rx_time, last_read_frame, video_needs_replay, video_paused
    cam_cap = None
    vid_cap = None
    cur_cam_idx = None
    cur_vid_path = ""

    while True:
        if source_mode == "camera":
            if vid_cap is not None:
                vid_cap.release()
                vid_cap = None
                cur_vid_path = ""
            if cam_cap is None or cur_cam_idx != camera_index:
                if cam_cap is not None:
                    cam_cap.release()
                cam_cap = cv2.VideoCapture(camera_index)
                cur_cam_idx = camera_index
            ok, frame = cam_cap.read() if cam_cap.isOpened() else (False, None)
            if ok and frame is not None:
                last_cam_rx_time = time.time()
                process_frame(frame)
            else:
                session.latest_jpeg_bytes = None
                time.sleep(0.1)
        else:
            if cam_cap is not None:
                cam_cap.release()
                cam_cap = None
                cur_cam_idx = None
            if not active_video_path or not os.path.isfile(active_video_path):
                session.latest_jpeg_bytes = None
                time.sleep(0.1)
                continue
            if vid_cap is None or cur_vid_path != active_video_path:
                if vid_cap is not None:
                    vid_cap.release()
                vid_cap = cv2.VideoCapture(active_video_path)
                cur_vid_path = active_video_path
                last_read_frame = None
            if video_needs_replay:
                vid_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                video_needs_replay = False
                ok, frame = vid_cap.read()
                if ok:
                    last_read_frame = frame
            elif not video_paused or last_read_frame is None:
                ok, frame = vid_cap.read()
                if not ok:
                    vid_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = vid_cap.read()
                if ok:
                    last_read_frame = frame
            if last_read_frame is not None:
                last_cam_rx_time = time.time()
                process_frame(last_read_frame.copy())
                time.sleep(1.0 / max(video_fps, 1.0))
            else:
                time.sleep(0.1)


def generate_frames():
    last_sent = None
    while True:
        fb = session.latest_jpeg_bytes
        if fb is not None:
            if fb is not last_sent:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + fb + b"\r\n"
                last_sent = fb
            time.sleep(0.025)
        else:
            msg = f"WAITING FOR USB CAMERA ({camera_index})" if source_mode == "camera" else "LOAD A VIDEO FOR DRY-RUN"
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + _make_blank_frame(msg) + b"\r\n"
            last_sent = None
            time.sleep(0.25)


@app.route("/")
def index():
    return render_template("index_realrobot.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status", methods=["GET"])
def get_status():
    now = time.time()
    return jsonify({
        "source": source_mode,
        "camera_index": camera_index,
        "profile": camera_profile_name,
        "use_framework": use_framework_enabled,
        "fine_dissection_lock": fine_dissection_lock_enabled,
        "manual_override": framework_runner.get_manual_override(),
        "framework": framework_runner.get_status(),
        "robot": robot_mgr.get_state(),
        "health": {
            "camera_live": (now - last_cam_rx_time) < 2.0,
            "robot_telem_live": (now - last_robot_telem_time) < 2.0,
            "rcm_mm": round(robot_telem_rcm_mm, 2),
            "robot_state": robot_telem_state,
        },
        "telemetry": session.latest_telemetry,
    })


@app.route("/telemetry")
def telemetry_stream():
    def stream():
        last_s = ""
        while True:
            cur = json.dumps(session.latest_telemetry)
            if cur != last_s:
                yield f"data: {cur}\n\n"
                last_s = cur
            time.sleep(0.05)

    return Response(stream(), mimetype="text/event-stream")


@app.route("/set_source", methods=["POST"])
def set_source():
    global source_mode, camera_index, camera_profile_name
    d = request.get_json(silent=True) or {}
    if "source" in d and d["source"] in ("camera", "video"):
        source_mode = d["source"]
    if "camera_index" in d:
        camera_index = int(d["camera_index"])
    if "profile" in d and d["profile"] in ("webcam", "laparoscope"):
        camera_profile_name = d["profile"]
    return jsonify({"status": "success", "source": source_mode, "camera_index": camera_index, "profile": camera_profile_name})


@app.route("/upload_video", methods=["POST"])
def upload_video():
    global active_video_path, source_mode, video_paused, video_needs_replay
    if "video" not in request.files:
        return jsonify({"status": "error", "message": "No file"}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"status": "error", "message": "Empty filename"}), 400
    path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(f.filename))
    f.save(path)
    active_video_path = path
    source_mode = "video"
    video_paused = False
    video_needs_replay = True
    return jsonify({"status": "success", "path": path})


@app.route("/video_control", methods=["POST"])
def video_control():
    global video_paused, video_needs_replay
    d = request.get_json(silent=True) or {}
    act = d.get("action")
    if act == "play":
        video_paused = False
    elif act == "pause":
        video_paused = True
    elif act == "replay":
        video_needs_replay = True
        video_paused = False
    return jsonify({"status": "success", "paused": video_paused})


@app.route("/click", methods=["POST"])
def click():
    d = request.get_json(silent=True) or {}
    with session.click_lock:
        session.pending_clicks.append(d)
    return jsonify({"status": "success"})


@app.route("/clear", methods=["POST"])
def clear():
    with session.click_lock:
        session.pending_clicks.append({"type": "clear"})
    return jsonify({"status": "success"})


@app.route("/toggle_zones", methods=["POST"])
def toggle_zones():
    global show_safety_zones
    d = request.get_json(silent=True) or {}
    show_safety_zones = bool(d.get("show_zones", True))
    return jsonify({"status": "success", "show_zones": show_safety_zones})


@app.route("/toggle_auto_detect", methods=["POST"])
def toggle_auto_detect():
    global auto_detect_enabled
    d = request.get_json(silent=True) or {}
    auto_detect_enabled = bool(d.get("auto_detect", False))
    return jsonify({"status": "success", "auto_detect": auto_detect_enabled})


@app.route("/toggle_framework", methods=["POST"])
def toggle_framework():
    global use_framework_enabled, fine_dissection_lock_enabled, semantic_detector
    d = request.get_json(silent=True) or {}
    if "use_framework" in d:
        use_framework_enabled = bool(d["use_framework"])
        if use_framework_enabled:
            with gpu_lock:
                session.pred_tool = None
                session.pred_organ = None
                semantic_detector = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            framework_runner.ensure_loaded_async()
        else:
            with gpu_lock:
                if session.pred_tool is None:
                    session.pred_tool = load_single_sam2_predictor(device)
                if session.pred_organ is None:
                    session.pred_organ = load_single_sam2_predictor(device)
                session.tool_target = TrackedTarget(1, session.pred_tool)
                session.organ_target = TrackedTarget(2, session.pred_organ)
    if "fine_dissection_lock" in d:
        fine_dissection_lock_enabled = bool(d["fine_dissection_lock"])
    return jsonify({"status": "success", "use_framework": use_framework_enabled, "fine_dissection_lock": fine_dissection_lock_enabled})


@app.route("/set_manual_override", methods=["POST"])
def set_manual_override():
    d = request.get_json(silent=True) or {}
    mode = str(d.get("mode", "auto")).strip().lower()
    res = framework_runner.set_manual_override(mode)
    if res.get("status") != "ok":
        return jsonify(res), 400
    return jsonify({"status": "success", "manual_override": mode})


@app.route("/robot/launch", methods=["POST"])
def robot_launch():
    d = request.get_json(silent=True) or {}
    st = robot_mgr.launch(
        mode=str(d.get("mode", "check")),
        ned2_ip=str(d.get("robot_ip") or d.get("ned2_ip", robot_mgr.ned2_ip)),
        pc_ip=str(d.get("pc_ip", robot_mgr.pc_ip)),
        use_rcm=bool(d.get("use_rcm", True)),
        robot_type=str(d.get("robot_type", robot_mgr.robot_type)),
    )
    return jsonify(st), (400 if st["status"] == "error" else 200)


@app.route("/robot/stop", methods=["POST"])
def robot_stop():
    return jsonify(robot_mgr.stop())


@app.route("/robot/signal", methods=["POST"])
def robot_signal():
    d = request.get_json(silent=True) or {}
    cmd = str(d.get("command", "STOP_ROBOT")).encode("utf-8")
    io_manager.send_control_signal(cmd, CONTROL_UDP_PORT)
    return jsonify({"status": "success", "sent": cmd.decode("utf-8")})


_shutdown_lock = threading.Lock()
_shutdown_done = False


def shutdown_everything(reason: str = "exit") -> None:
    global _shutdown_done
    with _shutdown_lock:
        if _shutdown_done:
            return
        _shutdown_done = True
    print(f"[SHUTDOWN] Stopping real-robot controller and framework ({reason})...", flush=True)
    for fn in (robot_mgr.stop, framework_runner.close):
        try:
            fn()
        except Exception:
            pass
    print(f"[SHUTDOWN] Real-robot dashboard stopped cleanly ({reason}).", flush=True)


def _handle_signal(signum, _frame):
    shutdown_everything(f"signal {signum}")
    os._exit(0)


atexit.register(shutdown_everything, "atexit")
for _sig_name in ("SIGINT", "SIGTERM", "SIGHUP"):
    _sig = getattr(signal, _sig_name, None)
    if _sig is not None:
        try:
            signal.signal(_sig, _handle_signal)
        except Exception:
            pass


if __name__ == "__main__":
    threading.Thread(target=capture_loop, daemon=True).start()
    threading.Thread(target=depth_worker, daemon=True).start()
    threading.Thread(target=telemetry_rx_worker, daemon=True).start()
    print(f"[INFO] Real-Robot Dashboard running at http://0.0.0.0:{args.port}")
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)
