#!/usr/bin/env python3
"""
MTP Unified Surgical Navigation & Multi-Robot Control Server (vision_v3.py)

Supports dynamic selection of:
  - Robot:     Niryo Ned2 ('niryo_ned2') | dVRK PSM ('psm')
  - Simulator: Isaac Sim ('isaac_sim')   | Gazebo ('gazebo')
  - Arms:      Single Arm ('single')     | Double Arm ('double')
  - Tasks:     Imitation, IBVS Tracking, Auto-Detection, 3D Safety Zones, Video Playback

Rules enforced automatically:
  - Selecting 'psm' automatically forces simulator='isaac_sim'.
  - Selecting 'gazebo' automatically forces robot='niryo_ned2' and arms='single'.
  - Routes endoscope & overview camera feeds dynamically between:
      * Isaac Sim (UDP 5014 Endoscope / UDP 5015 Overview)
      * Gazebo    (HTTP 8080 /gazebo_camera/image_raw & /fixed_camera/image_raw)

Run on host in 'sasvi' conda environment:
  python vision_v3.py --depth-model zoedepth
"""

import atexit
import cv2
import torch
import numpy as np
import threading
import socket
import json
import math
import signal
import time
import argparse
import os
import re
import urllib.request
from flask import Flask, render_template, Response, request, jsonify
from werkzeug.utils import secure_filename

# --- INTERNAL MODULES ---
import config
from tracking_math import TipTracker, get_tip_and_angle
import vision_models
from vision_models import (
    load_sam2_predictors,
    load_zoedepth_model,
    load_depth_anything_v2_model,
    infer_depth,
    Mask2FormerDetector,
)
from telemetry import IOManager
from sim_orchestrator import SimOrchestrator
from sim_anatomy_manager import SimAnatomyManager
from framework_dashboard_runner import FrameworkDashboardRunner

# --- COMMAND LINE ARGUMENTS ---
parser = argparse.ArgumentParser(description="MTP Unified Control Center v3: Niryo Ned2 & dVRK PSM")
parser.add_argument(
    '--depth-model',
    type=str,
    choices=['zoedepth', 'depth_anything_v2'],
    default='zoedepth',
    help='Select the depth estimation model to use (default: zoedepth)'
)
parser.add_argument(
    '--port',
    type=int,
    default=5001,
    help='Flask server port (default: 5001)'
)
args, _ = parser.parse_known_args()

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- DIRECTORY SETUP ---
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- DEDICATED UDP PORTS & GAZEBO STREAM URLS ---
UDP_IMITATION_TRACKING_PORT = getattr(config, "UDP_TRACKING_PORT", 5010)
UDP_IBVS_TRACKING_PORT = getattr(config, "UDP_LISTEN_PORT", 5005)
GAZEBO_ENDOSCOPE_URL = "http://127.0.0.1:8080/stream?topic=/gazebo_camera/image_raw"
GAZEBO_OVERVIEW_URL = "http://127.0.0.1:8080/stream?topic=/fixed_camera/image_raw"
direct_udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# --- INITIALIZE DEPTH MODEL & IO ---
if args.depth_model == "zoedepth":
    active_depth_model = load_zoedepth_model(device)
elif args.depth_model == "depth_anything_v2":
    active_depth_model = load_depth_anything_v2_model(device)

io_manager = IOManager()
orchestrator = SimOrchestrator()
sim_anatomy_mgr = SimAnatomyManager()
framework_runner = FrameworkDashboardRunner(device=device)
use_framework_enabled = False
fine_dissection_lock_enabled = False

# --- LAZY-LOADED MASK2FORMER DETECTOR ---
CHECKPOINT_PATH = os.environ.get(
    "SURGICAL_NAV_M2F_CKPT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "checkpoints", "mask2former_endoscapes_b3_best.pth"),
)
semantic_detector = None
_detector_lock = threading.Lock()
auto_detect_enabled = False

def get_semantic_detector():
    global semantic_detector
    if semantic_detector is None:
        with _detector_lock:
            if semantic_detector is None:
                with gpu_lock:
                    print("[LAZY-LOAD] Initializing Mask2Former for Auto-Detection...")
                    semantic_detector = Mask2FormerDetector(
                        checkpoint_path=CHECKPOINT_PATH,
                        num_classes=13,
                        ignore_indices=[0],
                        device=device
                    )
    return semantic_detector

active_video_path = ""
video_paused = True
video_needs_replay = False
last_read_frame = None
video_fps = 30.0

gpu_lock = threading.Lock()
latest_overview_jpeg = None
last_endoscope_rx_time = 0.0
last_overview_rx_time = 0.0

# --- SYSTEM CONFIGURATION STATE ---
system_config = {
    "robot": "psm",           # "niryo_ned2" | "psm"
    "simulator": "isaac_sim", # "isaac_sim"  | "gazebo"
    "arms": "double",         # "single"     | "double"
}
config_lock = threading.Lock()


def normalize_system_config(robot: str, simulator: str, arms: str) -> dict:
    """Enforce hardware/simulator compatibility constraints."""
    robot = robot if robot in ("niryo_ned2", "psm") else "niryo_ned2"
    simulator = simulator if simulator in ("isaac_sim", "gazebo") else "isaac_sim"
    arms = arms if arms in ("single", "double") else "single"

    # Rule 1: dVRK PSM only runs in Isaac Sim
    if robot == "psm":
        simulator = "isaac_sim"

    # Rule 2: Gazebo supports only single-arm Niryo Ned2
    if simulator == "gazebo":
        robot = "niryo_ned2"
        arms = "single"

    return {"robot": robot, "simulator": simulator, "arms": arms}


def get_launch_commands(cfg: dict) -> list:
    """Returns exact Docker terminal commands for the selected (robot, simulator, arms) config."""
    robot = cfg["robot"]
    sim = cfg["simulator"]
    arms = cfg["arms"]

    if sim == "gazebo":
        return [
            {
                "label": "1. Gazebo Simulation (ned2_sim_new)",
                "cmd": "docker exec -it ned2_sim_new bash -c 'source /opt/ros/noetic/setup.bash && source /root/ned2_ws/devel/setup.bash && roslaunch niryo_robot_bringup desktop_gazebo_simulation.launch'"
            },
            {
                "label": "2. MoveIt Planning (ned2_sim_new)",
                "cmd": "docker exec -it ned2_sim_new bash -c 'source /opt/ros/noetic/setup.bash && source /root/ned2_ws/devel/setup.bash && roslaunch niryo_moveit_config_standalone move_group.launch'"
            },
            {
                "label": "3. Web Video Server (HTTP 8080)",
                "cmd": "docker exec -it ned2_sim_new bash -c 'source /opt/ros/noetic/setup.bash && source /root/ned2_ws/devel/setup.bash && rosrun web_video_server web_video_server'"
            },
            {
                "label": "4. Spawn Target Pen (for IBVS)",
                "cmd": "docker exec -it ned2_sim_new bash -c 'source /opt/ros/noetic/setup.bash && source /root/ned2_ws/devel/setup.bash && rosrun gazebo_ros spawn_model -file /root/ned2_ws/objects/pen_morelength.urdf -urdf -model target_pen_original -x 0.3 -y 0.0 -z 0.4'"
            },
            {
                "label": "5a. Gazebo IBVS + RCM Controller",
                "cmd": "docker exec -it ned2_sim_new bash -c 'source /opt/ros/noetic/setup.bash && source /root/ned2_ws/devel/setup.bash && python3 -u /root/ned2_ws/robot_control_antigravity/ibvs_rcm.py'"
            },
            {
                "label": "5b. Gazebo 1:1 Imitation Controller",
                "cmd": "docker exec -it ned2_sim_new bash -c 'source /opt/ros/noetic/setup.bash && source /root/ned2_ws/devel/setup.bash && python3 -u /root/ned2_ws/robot_control_antigravity/imitation_new.py'"
            },
        ]

    if robot == "psm":
        cmds = [
            {
                "label": "1. Isaac Sim Dual PSM Server (GUI on :1)",
                "cmd": "docker exec -it -e DISPLAY=:1 isaac-sim bash -c 'cd /workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/psm && python3 psm_server.py'"
            },
            {
                "label": "2. PSM Robot 1 Imitation (UDP 5010/5006 -> 5012)",
                "cmd": "docker exec -it isaac-sim bash -c 'cd /workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/psm && python3 psm_imitation.py'"
            },
        ]
        if arms == "double":
            cmds.append({
                "label": "3. PSM Robot 2 IBVS + RCM (UDP 5005/5007 -> 5013)",
                "cmd": "docker exec -it isaac-sim bash -c 'cd /workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/psm && python3 psm_ibvs.py'"
            })
        else:
            cmds.append({
                "label": "3 (Optional for IBVS). PSM IBVS + RCM",
                "cmd": "docker exec -it isaac-sim bash -c 'cd /workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/psm && python3 psm_ibvs.py'"
            })
        return cmds

    # Niryo Ned2 + Isaac Sim
    cmds = [
        {
            "label": "1. Launch Isaac Sim GUI (then open niryo_ned2.usd & run niryo_server.py in Script Editor)",
            "cmd": "docker exec -it -e DISPLAY=:1 isaac-sim bash -c 'cd /workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/niryo_ned2 && python3 launch_gui.py'"
        },
        {
            "label": "2. Niryo Robot 1 Imitation",
            "cmd": "docker exec -it isaac-sim bash -c 'cd /workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/niryo_ned2 && python3 niryo_imitation.py'"
        },
        {
            "label": "3. Niryo Robot 2 IBVS + RCM",
            "cmd": "docker exec -it isaac-sim bash -c 'cd /workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/niryo_ned2 && python3 niryo_ibvs.py'"
        },
    ]
    return cmds


def _load_one_sam2_predictor(dev):
    if hasattr(vision_models, "load_single_sam2_predictor"):
        return vision_models.load_single_sam2_predictor(dev)
    pred, _ = load_sam2_predictors(dev)
    return pred


def _is_port_open(host, port, timeout=0.1):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def discover_gazebo_topics(gz_host: str) -> list:
    """Query web_video_server index page and return all advertised ROS image topics."""
    try:
        with urllib.request.urlopen(f"http://{gz_host}:8080/", timeout=1.0) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        return re.findall(r'topic=([^"&<\s]+)', html)
    except Exception:
        return []


class GazeboMJPEGReader:
    """Non-blocking background-thread MJPEG HTTP stream reader (always returns latest frame with zero lag)."""
    def __init__(self, url: str):
        self.url = url
        self._resp = None
        self._opened = False
        self._latest_frame = None
        self._lock = threading.Lock()
        try:
            self._resp = urllib.request.urlopen(url, timeout=3.0)
            self._opened = True
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()
        except Exception:
            self._opened = False

    def _reader_loop(self):
        buf = bytearray()
        try:
            while self._opened and self._resp is not None:
                chunk = self._resp.read(16384)
                if not chunk:
                    break
                buf.extend(chunk)
                # Drain all complete JPEGs in buf so we always keep only the newest frame
                while True:
                    start = buf.find(b"\xff\xd8")
                    if start == -1:
                        if len(buf) > 65536:
                            buf.clear()
                        break
                    end = buf.find(b"\xff\xd9", start + 2)
                    if end == -1:
                        if start > 0:
                            del buf[:start]
                        break
                    jpg = bytes(buf[start:end + 2])
                    del buf[:end + 2]
                    frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        with self._lock:
                            self._latest_frame = frame
        except Exception:
            pass
        finally:
            self.release()

    def isOpened(self) -> bool:
        return self._opened and self._resp is not None

    def read(self):
        if not self.isOpened():
            return False, None
        with self._lock:
            if self._latest_frame is None:
                return False, None
            return True, self._latest_frame.copy()

    def release(self):
        self._opened = False
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None


# ==========================================
# ISAAC SIM UDP CAMERA RECEIVER
# ==========================================
class IsaacCameraReceiver:
    def __init__(self, port=5014):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", port))
        self.sock.setblocking(False)
        self.latest_frame = None
        self.last_rx_time = 0.0
        self._is_opened = True

    def read(self):
        latest_packet = None
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
                latest_packet = data
            except BlockingIOError:
                break
            except OSError:
                break

        if latest_packet is not None:
            np_arr = np.frombuffer(latest_packet, dtype=np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is not None:
                self.latest_frame = frame
                self.last_rx_time = time.time()

        return self.latest_frame is not None, (self.latest_frame.copy() if self.latest_frame is not None else None)

    def isOpened(self):
        return self._is_opened

    def release(self):
        self._is_opened = False
        try:
            self.sock.close()
        except Exception:
            pass


# ==========================================
# STATE MANAGEMENT (PER CAMERA MODE)
# ==========================================
class TrackedTarget:
    def __init__(self, obj_id, predictor_instance):
        self.obj_id = obj_id
        self.predictor = predictor_instance
        self.mask = None
        self.confidence = 0.0
        self.is_active = False
        self.sam2_initialized = False
        self.tip_tracker = TipTracker()


class CameraSession:
    def __init__(self, mode_name, pred_tool, pred_organ, target_udp_port):
        self.mode_name = mode_name
        self.pred_tool = pred_tool
        self.pred_organ = pred_organ
        self.target_udp_port = target_udp_port

        self.tool_target = TrackedTarget(1, pred_tool)
        self.organ_target = TrackedTarget(2, pred_organ)
        self.pending_clicks = []
        self.click_lock = threading.Lock()
        self.depth_lock = threading.Lock()

        self.current_rgb_frame = None
        self.current_frame_seq = 0
        self.last_depth_frame_seq = -1
        self.latest_depth_map = None
        self.latest_jpeg_bytes = None
        self.frame_counter = 0
        self.propagate_counter = 0
        self.needs_redetection = False
        self.tracking_is_chasing = False
        self.smooth_fps = 0.0
        self.map_generated = False
        self.mapx = None
        self.mapy = None

        self.latest_telemetry = {
            "is_chasing": False,
            "detected": False,
            "visual_state": "idle",
            "collision_alert": False,
            "zone_status": "safe",
            "robot_log": "",
            "fps": 0.0,
            "seg_confidence": 0.0,
        }


MODE_PREDICTOR_MAP = {
    "gazebo":     [("gazebo", "tool"), ("gazebo", "organ")],
    "webcam":     [("webcam", "tool")],
    "dual_robot": [("gazebo", "tool"), ("gazebo", "organ"), ("webcam", "tool")],
    "video":      [("video", "tool"), ("video", "organ")],
}

sessions = {
    "gazebo": CameraSession("gazebo", None, None, UDP_IBVS_TRACKING_PORT),
    "webcam": CameraSession("webcam", None, None, UDP_IMITATION_TRACKING_PORT),
    "video":  CameraSession("video",  None, None, UDP_IBVS_TRACKING_PORT),
}

# Default camera mode matches default double-arm PSM setup
active_camera_mode = "dual_robot"
show_safety_zones = True

true_collision_alert = False
true_dist_cm = 0.0
true_rcm_deviation_mm = 0.0
true_tracking_state = "IDLE"
true_robot_log = ""
last_tracker_update = 0.0


def sync_predictors_for_mode(mode):
    required = set(MODE_PREDICTOR_MAP.get(mode, []))

    with gpu_lock:
        for s_name, sess in sessions.items():
            for slot in ("tool", "organ"):
                attr = f"pred_{slot}"
                target = sess.tool_target if slot == "tool" else sess.organ_target

                if (s_name, slot) not in required and getattr(sess, attr) is not None:
                    setattr(sess, attr, None)
                    target.predictor = None
                    target.is_active = False
                    target.sam2_initialized = False
                    target.mask = None
                    target.confidence = 0.0

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for s_name, slot in required:
            sess = sessions[s_name]
            attr = f"pred_{slot}"
            target = sess.tool_target if slot == "tool" else sess.organ_target

            if getattr(sess, attr) is None:
                pred = _load_one_sam2_predictor(device)
                setattr(sess, attr, pred)
                target.predictor = pred

    print(f"[VRAM] Mode '{mode}' active -> loaded {len(required)} SAM 2 predictor(s).")


sync_predictors_for_mode(active_camera_mode)


# ==========================================
# SAM 2 LOGIC
# ==========================================
def init_target_session(target, frame, prompt):
    if target.predictor is None:
        return
    with gpu_lock:
        try:
            with torch.inference_mode():
                if not target.sam2_initialized:
                    if hasattr(target.predictor, "reset_state"):
                        try:
                            target.predictor.reset_state()
                        except Exception:
                            pass
                    target.predictor.load_first_frame(frame)
                    target.sam2_initialized = True

                pts = np.array([[prompt["data"][0], prompt["data"][1]]], dtype=np.float32)
                lbls = np.array([1], dtype=np.int32)

                if prompt["type"] == "point":
                    _, out_obj_ids, out_mask_logits = target.predictor.add_new_prompt(
                        frame_idx=0, obj_id=target.obj_id, points=pts, labels=lbls
                    )
                elif prompt["type"] == "box":
                    box = np.array(prompt["data"], dtype=np.float32)
                    _, out_obj_ids, out_mask_logits = target.predictor.add_new_prompt(
                        frame_idx=0, obj_id=target.obj_id, bbox=box
                    )

                if target.obj_id in out_obj_ids:
                    idx = list(out_obj_ids).index(target.obj_id)
                    logits = out_mask_logits[idx, 0]
                    mask = (logits > 0.0).cpu().numpy()
                    if mask.sum() > 0:
                        target.mask = mask
                        target.confidence = float(torch.sigmoid(logits[logits > 0.0]).mean().item())
                    else:
                        target.confidence = 0.0

                target.is_active = True
        except Exception as e:
            print(f"[Session Init Error - Target {target.obj_id}] {e}")


def propagate_target(target, frame):
    if not target.is_active or target.predictor is None:
        return
    with gpu_lock:
        try:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                out_obj_ids, out_mask_logits = target.predictor.track(frame)
                if target.obj_id in out_obj_ids:
                    idx = list(out_obj_ids).index(target.obj_id)
                    logits = out_mask_logits[idx, 0]
                    mask = (logits > 0.0).cpu().numpy()
                    if mask.sum() > 0:
                        target.mask = mask
                        target.confidence = float(torch.sigmoid(logits[logits > 0.0]).mean().item())
                    else:
                        target.confidence = 0.0
        except Exception as e:
            print(f"[Propagate Error - Target {target.obj_id}] {e}")


def clear_session_tracking_state(sess: CameraSession):
    with gpu_lock:
        try:
            if sess.pred_tool is not None and hasattr(sess.pred_tool, "reset_state"):
                sess.pred_tool.reset_state()
            if sess.pred_organ is not None and hasattr(sess.pred_organ, "reset_state"):
                sess.pred_organ.reset_state()
        except Exception:
            pass

        sess.tool_target = TrackedTarget(1, sess.pred_tool)
        sess.organ_target = TrackedTarget(2, sess.pred_organ)
        sess.pending_clicks = []

    sess.frame_counter = 0
    with sess.depth_lock:
        sess.latest_depth_map = None
        sess.last_depth_frame_seq = -1
    sess.latest_telemetry = {
        "detected": False,
        "is_chasing": False,
        "visual_state": "idle",
        "collision_alert": False,
        "zone_status": "safe",
        "robot_log": "",
        "fps": 0.0,
        "seg_confidence": 0.0,
    }

    if auto_detect_enabled:
        sess.needs_redetection = True


# ==========================================
# BACKGROUND THREADS
# ==========================================
def receive_tracker_telemetry():
    global true_collision_alert, true_dist_cm, true_rcm_deviation_mm
    global true_tracking_state, true_robot_log, last_tracker_update

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((config.UDP_HOST, config.UDP_DASHBOARD_PORT))
    while True:
        try:
            data, _ = sock.recvfrom(2048)
            msg = json.loads(data.decode())
            if "collision_alert" in msg:
                true_collision_alert = msg.get("collision_alert", False)
            if "dist_cm" in msg:
                true_dist_cm = msg.get("dist_cm", 0.0)
            if "rcm_deviation_mm" in msg:
                true_rcm_deviation_mm = float(msg.get("rcm_deviation_mm", 0.0))
            if "tracking_state" in msg:
                true_tracking_state = str(msg.get("tracking_state", "IDLE"))
            true_robot_log = msg.get("log_msg", "")
            last_tracker_update = time.time()
        except Exception:
            pass


def depth_worker():
    while True:
        time.sleep(0.12)
        for mode_name, sess in sessions.items():
            # Only run depth estimation when actively tracking a target and a new frame arrived
            if not (sess.tool_target.is_active or sess.organ_target.is_active):
                continue

            with sess.depth_lock:
                if sess.current_rgb_frame is None or sess.current_frame_seq == sess.last_depth_frame_seq:
                    continue
                frame_to_process = sess.current_rgb_frame.copy()
                frame_seq = sess.current_frame_seq

            try:
                with gpu_lock:
                    d_map = infer_depth(active_depth_model, frame_to_process, device, model_type=args.depth_model)

                with sess.depth_lock:
                    sess.latest_depth_map = d_map
                    sess.last_depth_frame_seq = frame_seq
            except Exception as e:
                print(f"[Depth Inference Error - {mode_name}]: {e}")


def auto_detect_worker():
    global auto_detect_enabled
    target_instruments = [5, 9]

    while True:
        time.sleep(0.3)
        if not auto_detect_enabled:
            continue

        detector = get_semantic_detector()
        for mode_name, sess in sessions.items():
            if not sess.needs_redetection or sess.pred_tool is None:
                continue
            with sess.depth_lock:
                if sess.current_rgb_frame is None:
                    continue
                frame_to_scan = sess.current_rgb_frame.copy()

            with gpu_lock:
                centroid = detector.predict_centroid(
                    frame_to_scan, target_ids=target_instruments, threshold=0.35
                )

            if centroid is not None:
                print(f"[AUTO-DETECT ({mode_name})] Instrument found at {centroid}. Injecting prompt...")
                payload = {"type": "point", "data": centroid, "target": "tool"}
                with sess.click_lock:
                    sess.pending_clicks.append(payload)
                sess.needs_redetection = False


def _blend_mask_inplace(frame: np.ndarray, bool_mask: np.ndarray, bgr_color: tuple, alpha: float):
    """Blend a solid BGR color onto frame in-place only at foreground mask pixels."""
    if not bool_mask.any():
        return
    fg = frame[bool_mask].astype(np.float32)
    inv_a = 1.0 - alpha
    fg *= inv_a
    fg[:, 0] += bgr_color[0] * alpha
    fg[:, 1] += bgr_color[1] * alpha
    fg[:, 2] += bgr_color[2] * alpha
    frame[bool_mask] = fg.astype(np.uint8)


# ==========================================
# CORE PER-FRAME PROCESSING PIPELINE
# ==========================================
def process_session_frame(sess: CameraSession, frame):
    global true_collision_alert, true_dist_cm, true_robot_log, last_tracker_update
    global show_safety_zones, auto_detect_enabled, video_paused

    mode = sess.mode_name
    h_cam, w_cam = frame.shape[:2]

    if mode in config.CAMERA_PROFILES:
        cam_profile = config.CAMERA_PROFILES[mode]
    else:
        cam_profile = {
            "width": w_cam, "height": h_cam,
            "fx": float(w_cam), "fy": float(w_cam),
            "cx": float(w_cam / 2.0), "cy": float(h_cam / 2.0),
            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "calib_factor": 1.0
        }

    if any(c != 0.0 for c in cam_profile.get("dist_coeffs", [])):
        if not sess.map_generated:
            cam_matrix = np.array([
                [cam_profile["fx"], 0.0, cam_profile["cx"]],
                [0.0, cam_profile["fy"], cam_profile["cy"]],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)
            dist_coeffs = np.array(cam_profile["dist_coeffs"])
            sess.mapx, sess.mapy = cv2.initUndistortRectifyMap(
                cam_matrix, dist_coeffs, None, cam_matrix, (w_cam, h_cam), cv2.CV_32FC1
            )
            sess.map_generated = True
        frame = cv2.remap(frame, sess.mapx, sess.mapy, cv2.INTER_LINEAR)

    if use_framework_enabled:
        hud_bgr, fw_telem, _ = framework_runner.process_frame(
            frame_bgr=frame,
            target_udp_port=sess.target_udp_port,
            show_zones=show_safety_zones,
            fine_dissection_lock=fine_dissection_lock_enabled,
            udp_sock=direct_udp_sock,
            udp_host=config.UDP_HOST,
            io_manager=io_manager,
            current_rcm_mm=true_rcm_deviation_mm,
        )
        sess.latest_telemetry = fw_telem
        ret, buffer = cv2.imencode('.jpg', hud_bgr)
        if ret:
            sess.latest_jpeg_bytes = buffer.tobytes()
        return

    with sess.depth_lock:
        sess.current_rgb_frame = frame
        sess.current_frame_seq += 1
        local_depth_map = sess.latest_depth_map

    with sess.click_lock:
        while len(sess.pending_clicks) > 0:
            local_prompt = sess.pending_clicks.pop(0)
            if local_prompt.get("type") == "clear":
                clear_session_tracking_state(sess)
            else:
                req_target = local_prompt.get("target")
                if req_target:
                    if sess.tool_target.is_active and sess.organ_target.is_active:
                        with gpu_lock:
                            try:
                                if sess.pred_tool is not None and hasattr(sess.pred_tool, "reset_state"):
                                    sess.pred_tool.reset_state()
                                if sess.pred_organ is not None and hasattr(sess.pred_organ, "reset_state"):
                                    sess.pred_organ.reset_state()
                            except Exception:
                                pass
                            sess.tool_target = TrackedTarget(1, sess.pred_tool)
                            sess.organ_target = TrackedTarget(2, sess.pred_organ)

                    if req_target == "tool":
                        init_target_session(sess.tool_target, frame, local_prompt)
                    elif req_target == "organ":
                        init_target_session(sess.organ_target, frame, local_prompt)
                else:
                    if not sess.tool_target.is_active:
                        init_target_session(sess.tool_target, frame, local_prompt)
                    elif not sess.organ_target.is_active and sess.pred_organ is not None:
                        init_target_session(sess.organ_target, frame, local_prompt)
                    else:
                        clear_session_tracking_state(sess)
                        init_target_session(sess.tool_target, frame, local_prompt)

    sess.propagate_counter += 1
    if sess.propagate_counter % config.PROPAGATE_EVERY == 0:
        propagate_target(sess.tool_target, frame)
        propagate_target(sess.organ_target, frame)

    processed_frame = frame.copy()
    is_detected = False
    t_x = t_y = b_area = 0

    if sess.tool_target.is_active or sess.organ_target.is_active:
        sess.frame_counter += 1

        # Snapshot active masks/flags locally so concurrent sync_predictors_for_mode() / clear() cannot race
        organ_active = sess.organ_target.is_active
        organ_mask = sess.organ_target.mask
        tool_active = sess.tool_target.is_active
        tool_mask = sess.tool_target.mask

        o_x = o_y = organ_depth = None
        organ_mask_uint8 = None
        if organ_active and organ_mask is not None:
            organ_mask_uint8 = (organ_mask * 255).astype(np.uint8)
            M = cv2.moments(organ_mask_uint8)
            if M["m00"] != 0:
                o_x, o_y = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])

                if local_depth_map is not None:
                    oy_min, oy_max = max(0, o_y - 15), min(local_depth_map.shape[0], o_y + 15)
                    ox_min, ox_max = max(0, o_x - 15), min(local_depth_map.shape[1], o_x + 15)
                    valid_organ_depths = local_depth_map[oy_min:oy_max, ox_min:ox_max]
                    if valid_organ_depths.size > 0:
                        organ_depth = float(np.median(valid_organ_depths)) * cam_profile["calib_factor"]

                _blend_mask_inplace(processed_frame, organ_mask, (0, 0, 200), config.ALPHA_OVERLAY)

                collision_alert = true_collision_alert if time.time() - last_tracker_update < 1.0 else False
                display_dist = true_dist_cm if time.time() - last_tracker_update < 1.0 else None

                if show_safety_zones:
                    FX_val = cam_profile["fx"]
                    if organ_depth is not None and organ_depth > 0.05:
                        dynamic_radius_red_px = int((0.04 * FX_val) / organ_depth)
                        dynamic_radius_orange_px = int((0.08 * FX_val) / organ_depth)
                    else:
                        dynamic_radius_red_px = config.SAFE_RADIUS_PX
                        dynamic_radius_orange_px = config.SAFE_RADIUS_PX * 2

                    contours, _ = cv2.findContours(organ_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    full_red_mask = np.zeros_like(organ_mask_uint8)
                    full_orange_mask = np.zeros_like(organ_mask_uint8)

                    cv2.drawContours(full_orange_mask, contours, -1, 255, thickness=int(dynamic_radius_orange_px * 2))
                    cv2.drawContours(full_red_mask, contours, -1, 255, thickness=int(dynamic_radius_red_px * 2))
                    cv2.drawContours(full_orange_mask, contours, -1, 255, thickness=cv2.FILLED)
                    cv2.drawContours(full_red_mask, contours, -1, 255, thickness=cv2.FILLED)

                    red_bool = full_red_mask > 0
                    orange_only_bool = (full_orange_mask > 0) & (~red_bool)
                    _blend_mask_inplace(processed_frame, orange_only_bool, (0, 165, 255), 0.35)
                    _blend_mask_inplace(processed_frame, red_bool, (0, 0, 255), 0.35)

                    if collision_alert:
                        current_zone_color = (0, 0, 255)
                    elif display_dist is not None and display_dist < 8.0:
                        current_zone_color = (0, 165, 255)
                    else:
                        current_zone_color = (0, 255, 0)

                    cv2.circle(processed_frame, (o_x, o_y), 6, current_zone_color, -1)
                    if display_dist is not None:
                        _, orange_y, _, orange_h = cv2.boundingRect(full_orange_mask)
                        text_y = orange_y - 15 if orange_h > 0 else o_y - dynamic_radius_orange_px - 15
                        cv2.putText(
                            processed_frame,
                            f"3D DIST TO EDGE: {display_dist:.1f}cm",
                            (o_x - 40, max(20, text_y)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, current_zone_color, 2
                        )
                else:
                    if collision_alert:
                        cv2.circle(processed_frame, (o_x, o_y), config.SAFE_RADIUS_PX, (0, 0, 255), 4)
                    else:
                        cv2.circle(processed_frame, (o_x, o_y), 6, (255, 0, 255), -1)
                    if display_dist is not None:
                        color = (0, 0, 255) if collision_alert else (0, 255, 0)
                        cv2.putText(
                            processed_frame,
                            f"3D DIST TO EDGE: {display_dist:.1f}cm",
                            (o_x - 40, o_y - config.SAFE_RADIUS_PX - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                        )

        estimated_depth = estimated_base_depth = None
        smooth_tip = raw_tip = angle_deg = None

        if tool_active and tool_mask is not None:
            mask_uint8 = (tool_mask * 255).astype(np.uint8)

            _blend_mask_inplace(processed_frame, tool_mask, (0, 200, 0), config.ALPHA_OVERLAY)

            result = get_tip_and_angle(mask_uint8)
            raw_tip = (result[0], result[1]) if result else None
            raw_base = (result[2], result[3]) if result else None
            angle_deg = result[4] if result else None

            smooth_tip = sess.tool_target.tip_tracker.update(raw_tip)

            if smooth_tip is not None:
                is_detected = True
                t_x, t_y = smooth_tip
                _, _, bw, bh = cv2.boundingRect(mask_uint8)
                b_area = int(bw * bh)

                if raw_tip and raw_base and local_depth_map is not None:
                    cfac = cam_profile["calib_factor"]
                    ty_min, ty_max = max(0, int(raw_tip[1]) - 15), min(local_depth_map.shape[0], int(raw_tip[1]) + 15)
                    tx_min, tx_max = max(0, int(raw_tip[0]) - 15), min(local_depth_map.shape[1], int(raw_tip[0]) + 15)
                    valid_tip_depths = local_depth_map[ty_min:ty_max, tx_min:tx_max][
                        tool_mask[ty_min:ty_max, tx_min:tx_max]
                    ]
                    estimated_depth = float(np.median(valid_tip_depths)) * cfac if valid_tip_depths.size > 0 else 0.5

                    by_min, by_max = max(0, int(raw_base[1]) - 15), min(local_depth_map.shape[0], int(raw_base[1]) + 15)
                    bx_min, bx_max = max(0, int(raw_base[0]) - 15), min(local_depth_map.shape[1], int(raw_base[0]) + 15)
                    valid_base_depths = local_depth_map[by_min:by_max, bx_min:bx_max][
                        tool_mask[by_min:by_max, bx_min:bx_max]
                    ]
                    estimated_base_depth = float(np.median(valid_base_depths)) * cfac if valid_base_depths.size > 0 else estimated_depth
                else:
                    estimated_depth = 0.5
                    estimated_base_depth = 0.5

                closest_o_x, closest_o_y, edge_organ_depth = o_x, o_y, organ_depth
                if organ_active and organ_mask is not None:
                    oh, ow = organ_mask.shape
                    ix, iy = int(t_x), int(t_y)
                    if 0 <= iy < oh and 0 <= ix < ow and organ_mask[iy, ix]:
                        closest_o_x, closest_o_y = ix, iy
                    else:
                        org_u8 = organ_mask_uint8 if organ_mask_uint8 is not None else (organ_mask * 255).astype(np.uint8)
                        org_contours, _ = cv2.findContours(org_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        if org_contours:
                            pts = np.vstack(org_contours).reshape(-1, 2)
                            d2 = (pts[:, 0] - float(t_x)) ** 2 + (pts[:, 1] - float(t_y)) ** 2
                            min_idx = int(np.argmin(d2))
                            closest_o_x = int(pts[min_idx, 0])
                            closest_o_y = int(pts[min_idx, 1])
                    if closest_o_x is not None and local_depth_map is not None:
                        dh, dw = local_depth_map.shape[:2]
                        dy = min(max(0, int(closest_o_y)), dh - 1)
                        dx = min(max(0, int(closest_o_x)), dw - 1)
                        edge_organ_depth = float(local_depth_map[dy, dx]) * cam_profile["calib_factor"]

                payload = {
                    "frame": sess.frame_counter,
                    "tip_x": float(t_x),
                    "tip_y": float(t_y),
                    "base_x": float(raw_base[0]) if raw_base else None,
                    "base_y": float(raw_base[1]) if raw_base else None,
                    "bbox_area": b_area,
                    "detected": True,
                    "seg_confidence": round(sess.tool_target.confidence, 4),
                    "depth_m": estimated_depth,
                    "base_depth": estimated_base_depth,
                    "organ_x": float(closest_o_x) if closest_o_x is not None else None,
                    "organ_y": float(closest_o_y) if closest_o_y is not None else None,
                    "organ_depth_m": float(edge_organ_depth) if edge_organ_depth is not None else None,
                    "fx": float(cam_profile["fx"]),
                    "fy": float(cam_profile["fy"]),
                    "cx": float(cam_profile["cx"]),
                    "cy": float(cam_profile["cy"]),
                    "img_width": float(cam_profile["width"]),
                    "img_height": float(cam_profile["height"]),
                }

                try:
                    payload_bytes = json.dumps(payload).encode("utf-8")
                    direct_udp_sock.sendto(
                        payload_bytes,
                        (config.UDP_HOST, sess.target_udp_port)
                    )
                    with config_lock:
                        is_gz = (system_config["simulator"] == "gazebo")
                    if is_gz:
                        gz_host = orchestrator.get_gazebo_host()
                        if gz_host != config.UDP_HOST:
                            direct_udp_sock.sendto(payload_bytes, (gz_host, sess.target_udp_port))
                except Exception:
                    pass

                if mode == "gazebo" and sess.organ_target.is_active and true_collision_alert and o_x is not None:
                    cv2.line(processed_frame, (int(t_x), int(t_y)), (closest_o_x, closest_o_y), (0, 0, 255), 3)

                dist_from_center = math.hypot(float(t_x) - cam_profile["cx"], float(t_y) - cam_profile["cy"])
                sess.tracking_is_chasing = False if dist_from_center < 64.0 else (True if dist_from_center > 112.0 else sess.tracking_is_chasing)
                v_state = "resting" if dist_from_center < 64.0 else ("chasing" if dist_from_center > 112.0 else "middle")

                z_status = "safe"
                if sess.organ_target.is_active and (time.time() - last_tracker_update < 1.0):
                    if true_collision_alert:
                        z_status = "red"
                    elif true_dist_cm > 0 and true_dist_cm < 8.0:
                        z_status = "orange"

                sess.latest_telemetry = {
                    "detected": True,
                    "is_chasing": sess.tracking_is_chasing,
                    "visual_state": v_state,
                    "collision_alert": true_collision_alert if sess.organ_target.is_active else False,
                    "zone_status": z_status,
                    "robot_log": true_robot_log if (time.time() - last_tracker_update < 1.0) else "",
                    "fps": round(sess.smooth_fps, 1),
                    "seg_confidence": round(sess.tool_target.confidence, 4),
                }

            if smooth_tip and angle_deg is not None:
                rad = np.radians(angle_deg)
                cv2.line(
                    processed_frame,
                    (smooth_tip[0] - int(50 * np.cos(rad)), smooth_tip[1] - int(50 * np.sin(rad))),
                    (smooth_tip[0] + int(50 * np.cos(rad)), smooth_tip[1] + int(50 * np.sin(rad))),
                    (0, 220, 255), 2
                )
            if raw_tip:
                cv2.circle(processed_frame, raw_tip, 4, (255, 100, 0), -1)
            if smooth_tip:
                cv2.circle(processed_frame, smooth_tip, 7, (0, 255, 80), -1)
                cv2.circle(processed_frame, smooth_tip, 7, (255, 255, 255), 1)

        if not is_detected:
            sess.latest_telemetry = {
                "detected": False,
                "is_chasing": False,
                "visual_state": "idle",
                "collision_alert": False,
                "zone_status": "safe",
                "robot_log": "",
                "fps": round(sess.smooth_fps, 1),
                "seg_confidence": 0.0,
            }

        if mode == active_camera_mode or (active_camera_mode == "dual_robot" and mode == "gazebo"):
            io_manager.log_trajectory(sess.frame_counter, is_detected, t_x, t_y, b_area)
    else:
        sess.latest_telemetry = {
            "detected": False,
            "is_chasing": False,
            "visual_state": "idle",
            "collision_alert": False,
            "zone_status": "safe",
            "robot_log": "",
            "fps": round(sess.smooth_fps, 1),
            "seg_confidence": 0.0,
        }

    if auto_detect_enabled:
        is_paused = (mode == "video" and video_paused)
        if not is_paused and ((not sess.tool_target.is_active) or (not is_detected) or (b_area < 150)):
            sess.needs_redetection = True

    with config_lock:
        cfg_robot = system_config["robot"]
        cfg_sim = system_config["simulator"]

    robot_label = "dVRK PSM" if cfg_robot == "psm" else "NIRYO NED2"
    sim_label = "ISAAC SIM" if cfg_sim == "isaac_sim" else "GAZEBO"

    if mode == "webcam":
        cam_text = f"STANDING WEBCAM ({robot_label} IMITATION)"
    elif mode == "video":
        cam_text = "PRE-RECORDED VIDEO"
        if video_paused:
            cv2.putText(processed_frame, "PAUSED", (w_cam - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
    else:
        cam_text = f"{robot_label} ENDOSCOPE ({sim_label} IBVS)"

    cv2.putText(processed_frame, cam_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    cv2.putText(processed_frame, f"FPS: {sess.smooth_fps:.1f}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2)

    if auto_detect_enabled:
        cv2.putText(processed_frame, "AUTO-DETECT: ON", (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 165, 0), 2)

    ret, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if ret:
        sess.latest_jpeg_bytes = buffer.tobytes()


# ==========================================
# CONCURRENT CAMERA WORKER THREADS (SIM-AWARE)
# ==========================================
def run_simulator_endoscope_worker():
    """Routes Endoscope feed based on selected simulator: Isaac Sim UDP 5014 vs Gazebo HTTP 8080."""
    global last_endoscope_rx_time
    sess = sessions["gazebo"]
    isaac_cap = IsaacCameraReceiver(port=5014)
    gazebo_cap = None
    last_gazebo_probe = 0.0
    prev_frame_time = time.time()
    print(f"[INFO] Simulator Endoscope worker ready (Isaac UDP 5014 / Gazebo HTTP 8080) -> IBVS UDP {sess.target_udp_port}")

    while True:
        try:
            is_tracking = sess.tool_target.is_active or sess.organ_target.is_active
            if active_camera_mode not in ("gazebo", "dual_robot", "sim_anatomy") and not is_tracking:
                time.sleep(0.05)
                continue

            with config_lock:
                sim = system_config["simulator"]

            frame = None
            if sim == "isaac_sim" or active_camera_mode == "sim_anatomy":
                if gazebo_cap is not None:
                    gazebo_cap.release()
                    gazebo_cap = None
                ok, f_isaac = isaac_cap.read()
                if ok and f_isaac is not None and (time.time() - isaac_cap.last_rx_time < 1.5):
                    frame = f_isaac
                    last_endoscope_rx_time = time.time()
                    if active_camera_mode == "sim_anatomy":
                        sim_anatomy_mgr.process_frame(frame, show_zones=show_safety_zones)
                        time.sleep(0.01)
                        continue
                else:
                    sess.latest_jpeg_bytes = None
                    time.sleep(0.02)
                    continue
            else:
                # Gazebo HTTP MJPEG stream (auto-detect gripper/gazebo camera topic)
                if gazebo_cap is None or not gazebo_cap.isOpened():
                    now = time.time()
                    if now - last_gazebo_probe >= 1.0:
                        last_gazebo_probe = now
                        gz_host = "127.0.0.1" if _is_port_open("127.0.0.1", 8080, timeout=0.1) else orchestrator.get_gazebo_host()
                        if _is_port_open(gz_host, 8080, timeout=0.15):
                            topics = discover_gazebo_topics(gz_host)
                            chosen_topic = None
                            for cand in ("/gripper_camera/image_raw", "/gazebo_camera/image_raw", "/custom_camera/image_raw"):
                                if cand in topics:
                                    chosen_topic = cand
                                    break
                            if chosen_topic is None:
                                for t in topics:
                                    if "fixed_camera" not in t and "image_raw" in t:
                                        chosen_topic = t
                                        break
                            if chosen_topic is not None:
                                temp_cap = GazeboMJPEGReader(f"http://{gz_host}:8080/stream?topic={chosen_topic}")
                                if temp_cap.isOpened():
                                    gazebo_cap = temp_cap
                                    print(f"[INFO] Connected to Gazebo Endoscope Camera ({chosen_topic}) on http://{gz_host}:8080")
                                else:
                                    temp_cap.release()
                if gazebo_cap is not None and gazebo_cap.isOpened():
                    ok, f_gz = gazebo_cap.read()
                    if ok and f_gz is not None:
                        frame = f_gz
                        last_endoscope_rx_time = time.time()
                    else:
                        time.sleep(0.02)
                        continue
                else:
                    gazebo_cap = None
                    sess.latest_jpeg_bytes = None
                    time.sleep(0.05)
                    continue

            curr_time = time.time()
            dt = curr_time - prev_frame_time
            if dt > 0:
                inst_fps = 1.0 / dt
                sess.smooth_fps = (0.85 * sess.smooth_fps + 0.15 * inst_fps) if sess.smooth_fps > 0 else inst_fps
            prev_frame_time = curr_time

            process_session_frame(sess, frame)
            time.sleep(0.01)
        except Exception as e:
            print(f"[Endoscope Worker Error]: {e}")
            time.sleep(0.05)


def run_overview_camera_worker():
    """Routes View 2 Overview feed based on selected simulator: Isaac Sim UDP 5015 vs Gazebo HTTP 8080."""
    global latest_overview_jpeg, last_overview_rx_time
    isaac_cap = IsaacCameraReceiver(port=5015)
    gazebo_cap = None
    last_gazebo_probe = 0.0
    print("[INFO] Overview worker ready (Isaac UDP 5015 / Gazebo HTTP 8080)")

    while True:
        if active_camera_mode not in ("gazebo", "webcam", "dual_robot", "sim_anatomy"):
            if gazebo_cap is not None:
                gazebo_cap.release()
                gazebo_cap = None
            time.sleep(0.05)
            continue

        with config_lock:
            sim = system_config["simulator"]
            robot = system_config["robot"]
            arms = system_config["arms"]

        robot_label = "dVRK PSM" if robot == "psm" else "NIRYO NED2"
        arms_label = "DUAL ARM" if arms == "double" else "SINGLE ARM"

        if sim == "isaac_sim" or active_camera_mode == "sim_anatomy":
            if gazebo_cap is not None:
                gazebo_cap.release()
                gazebo_cap = None
            ok_isaac, frame_isaac = isaac_cap.read()
            if ok_isaac and frame_isaac is not None and (time.time() - isaac_cap.last_rx_time < 1.5):
                last_overview_rx_time = time.time()
                cv2.putText(
                    frame_isaac,
                    f"ISAAC SIM OVERVIEW ({robot_label} - {arms_label})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
                )
                ret, buffer = cv2.imencode('.jpg', frame_isaac, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    latest_overview_jpeg = buffer.tobytes()
                time.sleep(0.01)
                continue
            latest_overview_jpeg = None
            time.sleep(0.05)
        else:
            if gazebo_cap is None or not gazebo_cap.isOpened():
                now = time.time()
                if now - last_gazebo_probe >= 1.0:
                    last_gazebo_probe = now
                    gz_host = "127.0.0.1" if _is_port_open("127.0.0.1", 8080, timeout=0.1) else orchestrator.get_gazebo_host()
                    if _is_port_open(gz_host, 8080, timeout=0.15):
                        topics = discover_gazebo_topics(gz_host)
                        if "/fixed_camera/image_raw" in topics:
                            temp_cap = GazeboMJPEGReader(f"http://{gz_host}:8080/stream?topic=/fixed_camera/image_raw")
                            if temp_cap.isOpened():
                                gazebo_cap = temp_cap
                                print(f"[INFO] Connected to Gazebo Overview Camera (/fixed_camera/image_raw) on http://{gz_host}:8080")
                            else:
                                temp_cap.release()

            if gazebo_cap is not None and gazebo_cap.isOpened():
                ok_gz, frame_gz = gazebo_cap.read()
                if ok_gz and frame_gz is not None:
                    last_overview_rx_time = time.time()
                    cv2.putText(
                        frame_gz,
                        f"GAZEBO OVERVIEW ({robot_label} - {arms_label})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
                    )
                    ret, buffer = cv2.imencode('.jpg', frame_gz, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ret:
                        latest_overview_jpeg = buffer.tobytes()
                    time.sleep(0.01)
                    continue
                else:
                    time.sleep(0.02)
                    continue
            else:
                gazebo_cap = None
                latest_overview_jpeg = None
                time.sleep(0.05)


def run_webcam_camera_worker():
    sess = sessions["webcam"]
    cap = None
    prev_frame_time = time.time()
    consecutive_failures = 0

    while True:
        try:
            is_tracking = sess.tool_target.is_active or sess.organ_target.is_active
            if active_camera_mode not in ("webcam", "dual_robot") and not is_tracking:
                if cap is not None:
                    cap.release()
                    cap = None
                time.sleep(0.05)
                continue

            if cap is None or not cap.isOpened():
                for cam_idx in range(3):
                    temp_cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
                    if temp_cap.isOpened():
                        ret, _ = temp_cap.read()
                        if ret:
                            cap = temp_cap
                            consecutive_failures = 0
                            print(f"[INFO] External camera connected on slot {cam_idx} -> Imitation UDP {sess.target_udp_port}")
                            break
                        temp_cap.release()
                    else:
                        temp_cap.release()
                if cap is None:
                    time.sleep(1.0)
                    continue

            success, frame = cap.read()
            if not success or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    print("[WARN] Webcam read failed repeatedly; reconnecting...")
                    cap.release()
                    cap = None
                    consecutive_failures = 0
                time.sleep(0.02)
                continue
            consecutive_failures = 0

            curr_time = time.time()
            dt = curr_time - prev_frame_time
            if dt > 0:
                inst_fps = 1.0 / dt
                sess.smooth_fps = (0.85 * sess.smooth_fps + 0.15 * inst_fps) if sess.smooth_fps > 0 else inst_fps
            prev_frame_time = curr_time

            process_session_frame(sess, frame)
            time.sleep(0.01)
        except Exception as e:
            print(f"[Webcam Worker Error]: {e}")
            time.sleep(0.05)


def run_video_camera_worker():
    global active_video_path, video_paused, video_needs_replay, last_read_frame, video_fps
    sess = sessions["video"]
    cap = None
    current_opened_path = None
    prev_frame_time = time.time()

    while True:
        is_tracking = sess.tool_target.is_active or sess.organ_target.is_active
        if active_camera_mode != "video" and not is_tracking:
            time.sleep(0.05)
            continue

        if current_opened_path != active_video_path:
            if cap is not None:
                cap.release()
            if active_video_path and os.path.exists(active_video_path):
                cap = cv2.VideoCapture(active_video_path)
                video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                success, frame = cap.read()
                if success:
                    last_read_frame = frame.copy()
                video_paused = True
                video_needs_replay = False
                sess.map_generated = False
                print(f"[INFO] Playing pre-recorded video: {active_video_path} at {video_fps} FPS.")
            else:
                cap = None
            current_opened_path = active_video_path

        if cap is None or not cap.isOpened():
            time.sleep(0.2)
            continue

        if video_needs_replay:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            success, frame = cap.read()
            if success:
                last_read_frame = frame.copy()
            video_needs_replay = False
            video_paused = False
            clear_session_tracking_state(sess)

        if video_paused:
            frame = last_read_frame.copy() if last_read_frame is not None else None
            success = frame is not None
            time.sleep(0.05)
        else:
            loop_start = time.time()
            success, frame = cap.read()
            if success:
                last_read_frame = frame.copy()
                sleep_time = (1.0 / video_fps) - (time.time() - loop_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)
            else:
                video_paused = True
                frame = last_read_frame.copy() if last_read_frame is not None else None
                success = frame is not None

        if not success or frame is None:
            continue

        curr_time = time.time()
        dt = curr_time - prev_frame_time
        if dt > 0:
            inst_fps = 1.0 / dt
            sess.smooth_fps = (0.85 * sess.smooth_fps + 0.15 * inst_fps) if sess.smooth_fps > 0 else inst_fps
        prev_frame_time = curr_time

        try:
            process_session_frame(sess, frame)
        except Exception as e:
            print(f"[Video Worker Error]: {e}", flush=True)
            time.sleep(0.05)


threading.Thread(target=receive_tracker_telemetry, daemon=True).start()
threading.Thread(target=depth_worker, daemon=True).start()
threading.Thread(target=auto_detect_worker, daemon=True).start()
threading.Thread(target=run_simulator_endoscope_worker, daemon=True).start()
threading.Thread(target=run_overview_camera_worker, daemon=True).start()
threading.Thread(target=run_webcam_camera_worker, daemon=True).start()
threading.Thread(target=run_video_camera_worker, daemon=True).start()


# ==========================================
# SERVER VIDEO STREAMS
# ==========================================
_BLANK_FRAME_CACHE = {}

def _make_blank_frame(msg, w=640, h=480):
    key = (msg, w, h)
    cached = _BLANK_FRAME_CACHE.get(key)
    if cached is not None:
        return cached
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(blank, msg, (int(w * 0.06), int(h * 0.5)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 255), 2)
    ret, buffer = cv2.imencode('.jpg', blank, [cv2.IMWRITE_JPEG_QUALITY, 80])
    data = buffer.tobytes() if ret else b""
    _BLANK_FRAME_CACHE[key] = data
    return data


def generate_frames(fixed_mode=None):
    last_sent = None
    while True:
        target_mode = fixed_mode if fixed_mode is not None else active_camera_mode
        with config_lock:
            sim = system_config["simulator"]

        if target_mode == "overview":
            frame_bytes = latest_overview_jpeg
            if frame_bytes is not None:
                if frame_bytes is not last_sent:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    last_sent = frame_bytes
                time.sleep(0.025)
            else:
                wait_msg = "WAITING FOR ISAAC SIM OVERVIEW (UDP 5015)" if sim == "isaac_sim" else "WAITING FOR GAZEBO OVERVIEW (HTTP 8080)"
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + _make_blank_frame(wait_msg) + b'\r\n')
                last_sent = None
                time.sleep(0.25)
            continue

        if target_mode == "sim_anatomy":
            frame_bytes = sim_anatomy_mgr.latest_jpeg_bytes
            if frame_bytes is not None:
                if frame_bytes is not last_sent:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    last_sent = frame_bytes
                time.sleep(0.025)
            else:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + _make_blank_frame(sim_anatomy_mgr.status_message) + b'\r\n')
                last_sent = None
                time.sleep(0.25)
            continue

        sess = sessions.get(target_mode, sessions["gazebo"])
        frame_bytes = sess.latest_jpeg_bytes
        if frame_bytes is not None:
            if frame_bytes is not last_sent:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                last_sent = frame_bytes
            time.sleep(0.025)
        else:
            if target_mode == "video":
                display_msg = "PLEASE BROWSE AND LOAD A VIDEO" if not active_video_path else "VIDEO NOT FOUND / UNREADABLE"
            elif target_mode == "gazebo":
                display_msg = "WAITING FOR ISAAC SIM ENDOSCOPE (UDP 5014)" if sim == "isaac_sim" else "WAITING FOR GAZEBO GRIPPER CAM (HTTP 8080)"
            else:
                display_msg = "WEBCAM DISCONNECTED"
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + _make_blank_frame(display_msg) + b'\r\n')
            last_sent = None
            time.sleep(0.25)


# ==========================================
# FLASK ROUTES
# ==========================================
@app.route('/')
def index():
    return render_template('index_v3.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/video_feed/<mode>')
def video_feed_by_mode(mode):
    return Response(generate_frames(fixed_mode=mode), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/config', methods=['GET'])
def get_config():
    with config_lock:
        cfg = dict(system_config)
    now = time.time()
    orch_state = orchestrator.get_state()
    if active_camera_mode == "sim_anatomy" and orch_state.get("status") == "stopped":
        if sim_anatomy_mgr.connected:
            orch_state["status"] = "running"
            orch_state["message"] = "Running: Simulated Anatomy (Liver Retraction)"
        elif sim_anatomy_mgr.booting:
            orch_state["status"] = "starting"
            orch_state["message"] = sim_anatomy_mgr.status_message
        elif sim_anatomy_mgr.last_error:
            orch_state["status"] = "error"
            orch_state["message"] = sim_anatomy_mgr.status_message
    return jsonify({
        "config": cfg,
        "camera_mode": active_camera_mode,
        "launch_commands": get_launch_commands(cfg),
        "manual_override": sim_anatomy_mgr.get_manual_override(),
        "health": {
            "endoscope_live": (now - last_endoscope_rx_time) < 2.0,
            "overview_live": (now - last_overview_rx_time) < 2.0,
            "telemetry_live": (now - last_tracker_update) < 2.0,
        },
        **orch_state,
    })


@app.route('/launch_simulator', methods=['POST'])
def launch_simulator():
    global active_camera_mode
    data = request.get_json(silent=True) or {}
    with config_lock:
        new_cfg = normalize_system_config(
            data.get("robot", system_config["robot"]),
            data.get("simulator", system_config["simulator"]),
            data.get("arms", system_config["arms"]),
        )
        system_config.update(new_cfg)

    if active_camera_mode == "sim_anatomy":
        if orchestrator.status in ("starting", "running"):
            orchestrator.stop_all()
        sim_anatomy_mgr.start_async()
        orch_state = orchestrator.get_state()
        orch_state["status"] = "starting"
        orch_state["message"] = "Starting Simulated Anatomy (Liver Retraction)..."
        return jsonify({
            "config": new_cfg,
            "camera_mode": "sim_anatomy",
            **orch_state,
        })

    if active_camera_mode != "video":
        if new_cfg["arms"] == "double":
            active_camera_mode = "dual_robot"
        elif active_camera_mode == "dual_robot":
            active_camera_mode = "gazebo"
        sync_predictors_for_mode(active_camera_mode)

    orch_state = orchestrator.launch_simulator(
        new_cfg["robot"], new_cfg["simulator"], new_cfg["arms"]
    )
    return jsonify({
        "status": "success",
        "config": new_cfg,
        "camera_mode": active_camera_mode,
        **orch_state,
    })


@app.route('/stop_simulator', methods=['POST'])
def stop_simulator():
    orchestrator.stop_all()
    sim_anatomy_mgr.stop(stop_docker_server=True)
    sim_anatomy_mgr.set_manual_override("auto")
    framework_runner.set_manual_override("auto")
    return jsonify({
        "status": "success",
        **orchestrator.get_state(),
    })


@app.route('/set_config', methods=['POST'])
def set_config():
    global active_camera_mode
    data = request.get_json(silent=True) or {}
    with config_lock:
        new_cfg = normalize_system_config(
            data.get("robot", system_config["robot"]),
            data.get("simulator", system_config["simulator"]),
            data.get("arms", system_config["arms"]),
        )
        system_config.update(new_cfg)

    # If Isaac Sim is already running with the same robot, switch Single <-> Double live!
    orch_state = orchestrator.get_state()
    stack = orch_state.get("active_stack")
    if (
        orch_state.get("sim_status") == "running"
        and stack is not None
        and stack.get("simulator") == "isaac_sim"
        and stack.get("robot") == new_cfg["robot"]
        and stack.get("arms") != new_cfg["arms"]
    ):
        orchestrator.set_arms_live(new_cfg["arms"])

    # Auto-align camera view mode with arm selection unless user is in video mode
    if active_camera_mode == "sim_anatomy":
        if orchestrator.status in ("starting", "running"):
            orchestrator.stop_all()
        sim_anatomy_mgr.start_async()
        orch_state = orchestrator.get_state()
        orch_state["status"] = "starting"
        orch_state["message"] = "Starting Simulated Anatomy (Liver Retraction)..."
        return jsonify({
            "config": new_cfg,
            "camera_mode": "sim_anatomy",
            **orch_state,
        })

    if active_camera_mode != "video":
        if new_cfg["arms"] == "double":
            active_camera_mode = "dual_robot"
        elif active_camera_mode == "dual_robot":
            active_camera_mode = "gazebo"
        sync_predictors_for_mode(active_camera_mode)

    return jsonify({
        "status": "success",
        "config": new_cfg,
        "camera_mode": active_camera_mode,
        "launch_commands": get_launch_commands(new_cfg),
    })


@app.route('/click', methods=['POST'])
def handle_click():
    data = request.json
    target_mode = data.get("camera_mode", active_camera_mode)
    if target_mode not in sessions:
        target_mode = "gazebo"
    sess = sessions[target_mode]
    with sess.click_lock:
        sess.pending_clicks.append(data)
    if data.get("type") != "clear":
        io_manager.reset_csv()
    return jsonify({"status": "success"})


@app.route('/clear', methods=['POST'])
def handle_clear():
    data = request.get_json(silent=True) or {}
    target_mode = data.get("camera_mode", active_camera_mode)
    if target_mode == "dual_robot":
        for m in ("webcam", "gazebo"):
            with sessions[m].click_lock:
                sessions[m].pending_clicks.append({"type": "clear"})
    elif target_mode in sessions:
        with sessions[target_mode].click_lock:
            sessions[target_mode].pending_clicks.append({"type": "clear"})
    return jsonify({"status": "success"})


@app.route('/set_camera', methods=['POST'])
def set_camera():
    global active_camera_mode, active_video_path
    prev_mode = active_camera_mode
    new_mode = request.json.get('camera_mode', 'gazebo')
    active_camera_mode = new_mode
    if new_mode == "sim_anatomy":
        if not sim_anatomy_mgr.connected and not sim_anatomy_mgr.booting:
            sim_anatomy_mgr.status_message = "SIMULATED ANATOMY SELECTED — CLICK LAUNCH TO START"
    else:
        if prev_mode == "sim_anatomy":
            sim_anatomy_mgr.stop(stop_docker_server=True)
        sync_predictors_for_mode(active_camera_mode)
    return jsonify({"status": "success", "camera_mode": active_camera_mode, "video_path": active_video_path})


@app.route('/sim_anatomy/key', methods=['POST'])
def sim_anatomy_key():
    data = request.get_json(silent=True) or {}
    return jsonify(sim_anatomy_mgr.handle_key(data.get("key", "")))


@app.route('/sim_anatomy/stop', methods=['POST'])
def sim_anatomy_stop():
    return jsonify(sim_anatomy_mgr.stop(stop_docker_server=True))


@app.route('/sim_anatomy/status', methods=['GET'])
def sim_anatomy_status():
    return jsonify(sim_anatomy_mgr.get_status())


@app.route('/upload_video', methods=['POST'])
def upload_video():
    global active_camera_mode, active_video_path, video_paused
    if 'video' not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded"})
    file = request.files['video']
    if file.filename == '':
        return jsonify({"status": "error", "message": "Empty file selection"})

    filename = secure_filename(file.filename)
    if not filename:
        return jsonify({"status": "error", "message": "Invalid filename"}), 400
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    active_video_path = filepath
    active_camera_mode = 'video'
    video_paused = True
    sync_predictors_for_mode('video')

    sess = sessions["video"]
    with sess.click_lock:
        sess.pending_clicks.append({"type": "clear"})
    if auto_detect_enabled:
        sess.needs_redetection = True

    return jsonify({"status": "success", "video_path": active_video_path})


@app.route('/video_control', methods=['POST'])
def video_control():
    global video_paused, video_needs_replay
    action = request.json.get('action')
    if action == 'play':
        video_paused = False
    elif action == 'pause':
        video_paused = True
    elif action == 'replay':
        video_needs_replay = True
    return jsonify({"status": "success", "paused": video_paused})


@app.route('/toggle_zones', methods=['POST'])
def toggle_zones():
    global show_safety_zones
    show_safety_zones = bool(request.json.get('show_zones', True))
    return jsonify({"status": "success", "show_zones": show_safety_zones})


@app.route('/toggle_auto_detect', methods=['POST'])
def toggle_auto_detect():
    global auto_detect_enabled
    auto_detect_enabled = bool(request.json.get('auto_detect', False))
    if auto_detect_enabled:
        if active_camera_mode == "dual_robot":
            sessions["gazebo"].needs_redetection = True
        elif active_camera_mode in sessions:
            sessions[active_camera_mode].needs_redetection = True
    return jsonify({"status": "success", "auto_detect": auto_detect_enabled})


@app.route('/toggle_framework', methods=['POST'])
def toggle_framework():
    import gc
    global use_framework_enabled, fine_dissection_lock_enabled, semantic_detector
    data = request.get_json(silent=True) or {}
    if "use_framework" in data:
        use_framework_enabled = bool(data["use_framework"])
        if use_framework_enabled:
            with gpu_lock:
                for s in sessions.values():
                    s.pred_tool = None
                    s.pred_organ = None
                semantic_detector = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            framework_runner.ensure_loaded_async()
        else:
            sync_predictors_for_mode(active_camera_mode)
    if "fine_dissection_lock" in data:
        fine_dissection_lock_enabled = bool(data["fine_dissection_lock"])
    return jsonify({
        "status": "success",
        "use_framework": use_framework_enabled,
        "fine_dissection_lock": fine_dissection_lock_enabled,
        "framework": framework_runner.get_status(),
    })


@app.route('/framework/status', methods=['GET'])
def framework_status():
    st = framework_runner.get_status()
    st["use_framework"] = use_framework_enabled
    st["fine_dissection_lock"] = fine_dissection_lock_enabled
    return jsonify(st)


@app.route('/set_manual_override', methods=['POST'])
def set_manual_override():
    data = request.get_json(silent=True) or {}
    mode = str(data.get("mode", "auto")).strip().lower()
    r1 = sim_anatomy_mgr.set_manual_override(mode)
    r2 = framework_runner.set_manual_override(mode)
    if r1.get("status") != "ok" or r2.get("status") != "ok":
        return jsonify({"status": "error", "message": r1.get("message") or r2.get("message")}), 400
    return jsonify({"status": "success", "manual_override": mode})


@app.route('/control_robot', methods=['POST'])
def control_robot():
    command = request.json.get('command')
    with config_lock:
        cfg = dict(system_config)

    r_tag = "PSM" if cfg["robot"] == "psm" else "Niryo Ned2"
    if command == 'imitation':
        res = orchestrator.start_task("imitation")
        if res.get("status") == "error":
            return jsonify({"status": res["message"], "error": True}), 400
        return jsonify({"status": f"Imitation Started ({r_tag} R1)", "camera_mode": active_camera_mode})
    elif command == 'stop_imitation':
        orchestrator.stop_task("imitation")
        return jsonify({"status": f"Imitation Stopped ({r_tag} R1)"})
    elif command == 'tracking':
        res = orchestrator.start_task("tracking")
        if res.get("status") == "error":
            return jsonify({"status": res["message"], "error": True}), 400
        arm_label = "R2" if cfg["arms"] == "double" else "R1"
        return jsonify({"status": f"IBVS Tracking Started ({r_tag} {arm_label})", "camera_mode": active_camera_mode})
    elif command == 'stop_tracking':
        orchestrator.stop_task("tracking")
        return jsonify({"status": f"IBVS Tracking Stopped ({r_tag})"})
    elif command == 'stop':
        orchestrator.stop_task("imitation")
        orchestrator.stop_task("tracking")
        return jsonify({"status": f"Stopped All {r_tag} Task Controllers"})
    return jsonify({"status": "Unknown command"}), 400


@app.route('/telemetry')
def telemetry():
    def stream_state():
        last_telem_obj = None
        last_state = None
        while True:
            if active_camera_mode == "sim_anatomy":
                telem_obj = sim_anatomy_mgr.latest_telemetry
            else:
                telem_mode = "gazebo" if active_camera_mode == "dual_robot" else active_camera_mode
                sess = sessions.get(telem_mode, sessions["gazebo"])
                telem_obj = sess.latest_telemetry
            if telem_obj is not last_telem_obj:
                last_telem_obj = telem_obj
                current_state = json.dumps(telem_obj)
                if current_state != last_state:
                    yield f"data: {current_state}\n\n"
                    last_state = current_state
            time.sleep(0.05)
    return Response(stream_state(), mimetype='text/event-stream')


@app.route('/telemetry/summary', methods=['GET'])
def telemetry_summary():
    if active_camera_mode == "sim_anatomy":
        st = sim_anatomy_mgr.get_status()
        return jsonify({
            "robot": "psm",
            "simulator": "isaac_sim",
            "arms": "double",
            "tool_organ_distance_mm": st["tool_dist_mm"],
            "seg_confidence": 0.98 if st["connected"] else 0.0,
            "rcm_deviation_mm": st["rcm_mm"],
            "tracking_state": st["action"],
            "collision_alert": (st["alert_tier"] == "CRITICAL"),
            "fps": st["fps"],
            "active_mode": active_camera_mode,
        })
    if use_framework_enabled:
        fst = framework_runner.get_status()
        with config_lock:
            cfg = dict(system_config)
        return jsonify({
            "robot": cfg["robot"],
            "simulator": cfg["simulator"],
            "arms": cfg["arms"],
            "tool_organ_distance_mm": None,
            "seg_confidence": 1.0 if fst["loaded"] else 0.0,
            "rcm_deviation_mm": fst["rcm_mm"],
            "tracking_state": fst["action"],
            "collision_alert": (fst["alert_tier"] == "CRITICAL"),
            "fps": fst["fps"],
            "active_mode": active_camera_mode,
            "framework_loaded": fst["loaded"],
        })
    sess = sessions["gazebo"]
    fresh = (time.time() - last_tracker_update) < 1.5
    with config_lock:
        cfg = dict(system_config)
    return jsonify({
        "robot": cfg["robot"],
        "simulator": cfg["simulator"],
        "arms": cfg["arms"],
        "tool_organ_distance_mm": round(true_dist_cm * 10.0, 2) if fresh else None,
        "seg_confidence": round(sess.tool_target.confidence, 4),
        "rcm_deviation_mm": round(true_rcm_deviation_mm, 3) if fresh else 0.0,
        "tracking_state": true_tracking_state if fresh else "IDLE",
        "collision_alert": bool(true_collision_alert) if fresh else False,
        "fps": round(sess.smooth_fps, 1),
        "active_mode": active_camera_mode,
    })


_shutdown_lock = threading.Lock()
_shutdown_done = False


def shutdown_everything(reason: str = "exit") -> None:
    global _shutdown_done, gazebo_cap, webcam_cap, video_cap
    with _shutdown_lock:
        if _shutdown_done:
            return
        _shutdown_done = True

    print(f"[SHUTDOWN] Stopping all simulators, controllers, and framework workers ({reason})...", flush=True)
    for fn in (
        lambda: sim_anatomy_mgr.stop(stop_docker_server=True),
        lambda: orchestrator.stop_all(),
        lambda: framework_runner.close(),
    ):
        try:
            fn()
        except Exception:
            pass

    for cap_name in ("gazebo_cap", "webcam_cap", "video_cap"):
        try:
            cap = globals().get(cap_name)
            if cap is not None:
                cap.release()
                globals()[cap_name] = None
        except Exception:
            pass
    print(f"[SHUTDOWN] Cleanly stopped all simulators, controllers, and framework workers ({reason}).", flush=True)


def _handle_shutdown_signal(signum, _frame):
    shutdown_everything(f"signal {signum}")
    os._exit(0)


atexit.register(shutdown_everything, "atexit")
for _sig_name in ("SIGINT", "SIGTERM", "SIGHUP"):
    _sig = getattr(signal, _sig_name, None)
    if _sig is not None:
        try:
            signal.signal(_sig, _handle_shutdown_signal)
        except Exception:
            pass


if __name__ == '__main__':
    print(f"[INFO] Starting MTP Unified Dashboard v3 on http://0.0.0.0:{args.port}")
    app.run(host='0.0.0.0', port=args.port, debug=False, threaded=True)
