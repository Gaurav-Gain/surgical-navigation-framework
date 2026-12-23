#!/usr/bin/env python3
"""
Automated Single/Dual Niryo Ned2 Server for NVIDIA Isaac Sim 6.2.0 (Pinocchio + Replicator).

Boots Isaac Sim GUI via AppLauncher, spawns 1 or 2 Niryo Ned2 arms (--arms single|double),
and runs 60 Hz trajectory interpolation + 30 Hz Replicator JPEG streaming + UDP 5012/5013 RPCs.
"""

import argparse
import json
import math
import socket
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Automated Niryo Ned2 Isaac Sim Server")
parser.add_argument("--arms", type=str, choices=["single", "double"], default="double",
                    help="Number of Niryo Ned2 arms to keep active (single or double)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path = [p for p in sys.path if "pip_prebundle" not in p]

import numpy as np
import cv2
import pinocchio as pin

import omni.timeline
import omni.usd
import omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, Gf

# ============================================================
# CONFIGURATION
# ============================================================

USD_SCENE_PATH = "/root/Documents/niryo_ned2.usd"
URDF_PATH      = "/root/Documents/niryo_robot_description/urdf/ned2/niryo_ned2.urdf"
EE_FRAME       = "hand_link"

ROBOT1_ROOT_PRIM = "/niryo_ned2"
ROBOT1_BASE_PATH = "/niryo_ned2/base_link"
ROBOT1_HAND_PATH = "/niryo_ned2/hand_link"
ROBOT1_ROD_PATH  = "/niryo_ned2/hand_link/virtual_rod"
ROBOT1_CAM_PATH  = "/niryo_ned2/hand_link/virtual_rod/endoscope_cam"
UDP_PORT_ROBOT1  = 5012
START_JOINTS_R1  = np.array([0.0, -0.5, 0.0, 0.0, -1.0, 0.0], dtype=float)

ROBOT2_ROOT_PRIM = "/niryo_ned2_01"
ROBOT2_BASE_PATH = "/niryo_ned2_01/base_link"
ROBOT2_HAND_PATH = "/niryo_ned2_01/hand_link"
ROBOT2_ROD_PATH  = "/niryo_ned2_01/hand_link/endoscope_rod"
ROBOT2_CAM_PATH  = "/niryo_ned2_01/hand_link/endoscope_rod/endoscope_cam"
UDP_PORT_ROBOT2  = 5013
HOME_JOINTS_R2   = np.array([0.0, 0.2, -1.0, 0.0, 0.4, 0.0], dtype=float)

OVERVIEW_CAM_PATH        = "/World/OverviewCam"
UDP_OVERVIEW_STREAM_PORT = 5015

CAM_ROLL_DEG          = 90.0
CAM_WIDTH             = 640
CAM_HEIGHT            = 480
UDP_IMAGE_STREAM_IP   = "127.0.0.1"
UDP_IMAGE_STREAM_PORT = 5014
JPEG_QUALITY          = 80

ROD_LENGTH = 0.10
ROD_RADIUS = 0.004
UDP_IP     = "0.0.0.0"

JOINT_LIMITS = np.array([
    [-2.9998719,  2.9998719],
    [-1.8325957,  0.6101671],
    [-1.3400638,  1.4922565],
    [-2.0900318,  2.0900318],
    [-1.9200367,  1.9228292],
    [-2.5300293,  2.5300293],
], dtype=float)

JOINT_NAMES = [f"joint_{i}" for i in range(1, 7)]


# ============================================================
# PINOCCHIO KINEMATICS (FK, JACOBIAN, DLS IK)
# ============================================================

class PinocchioNiryoKinematics:
    def __init__(self, urdf_path: str, ee_frame: str = EE_FRAME):
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.ee_frame_id = self.model.getFrameId(ee_frame)

    def fk_base(self, q: np.ndarray):
        q = np.asarray(q, dtype=float)[:6]
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        oMf = self.data.oMf[self.ee_frame_id]
        return np.array(oMf.translation, dtype=float), np.array(oMf.rotation, dtype=float)

    def jacobian_base(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)[:6]
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        J = pin.getFrameJacobian(
            self.model, self.data, self.ee_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        return np.array(J, dtype=float)

    def ik_base(self, target_pos_b: np.ndarray, target_rot_b: np.ndarray, q_init: np.ndarray,
                max_iters: int = 80, damp: float = 1e-2):
        q = np.clip(np.asarray(q_init, dtype=float)[:6].copy(), JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        for _ in range(max_iters):
            pos, rot = self.fk_base(q)
            err_pos = target_pos_b - pos
            err_rot = pin.log3(target_rot_b @ rot.T)
            err = np.concatenate([err_pos, err_rot])
            if np.linalg.norm(err_pos) < 5e-4 and np.linalg.norm(err_rot) < 5e-3:
                return q, True
            J = self.jacobian_base(q)
            dq = J.T @ np.linalg.solve(J @ J.T + (damp ** 2) * np.eye(6), err)
            q = np.clip(q + 0.5 * dq, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        pos, _ = self.fk_base(q)
        return q, bool(np.linalg.norm(target_pos_b - pos) < 0.02)


def matrix_from_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz / np.linalg.norm(q_wxyz)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=float)


# ============================================================
# SCENE GEOMETRY: RODS, ENDOSCOPE CAM & OVERVIEW CAM
# ============================================================

def create_instrument_rod(rod_path: str, color_rgb=(0.1, 0.4, 0.9)):
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(rod_path).IsValid():
        stage.RemovePrim(rod_path)
    rod = UsdGeom.Cylinder.Define(stage, rod_path)
    rod.CreateRadiusAttr(ROD_RADIUS)
    rod.CreateHeightAttr(ROD_LENGTH)
    rod.CreateAxisAttr(UsdGeom.Tokens.z)
    xform = UsdGeom.Xformable(rod)
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, ROD_LENGTH / 2.0))
    rod.GetDisplayColorAttr().Set([Gf.Vec3f(*color_rgb)])
    print(f"[NIRYO AUTO] Created 10cm rod at {rod_path}", flush=True)


def create_endoscope_camera_on_rod(cam_path: str):
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(cam_path).IsValid():
        stage.RemovePrim(cam_path)
    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
    xform = UsdGeom.Xformable(cam)
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, ROD_LENGTH / 2.0))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(180.0, 0.0, CAM_ROLL_DEG))
    print(f"[NIRYO AUTO] Attached Upright Endoscope Camera at {cam_path}", flush=True)


def ensure_overview_camera(cam_path: str, r1_pos, r2_pos=None):
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(cam_path).IsValid():
        return
    if r2_pos is not None:
        mid = 0.5 * (np.asarray(r1_pos, dtype=float) + np.asarray(r2_pos, dtype=float))
    else:
        mid = np.asarray(r1_pos, dtype=float) + np.array([0.20, 0.0, 0.0], dtype=float)
    target = Gf.Vec3d(float(mid[0]), float(mid[1]), float(mid[2]) + 0.22)
    eye = Gf.Vec3d(float(mid[0]), float(mid[1]) - 1.15, float(mid[2]) + 0.75)
    up = Gf.Vec3d(0.0, 0.0, 1.0)
    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr(20.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
    view_mat = Gf.Matrix4d().SetLookAt(eye, target, up)
    xform = UsdGeom.Xformable(cam)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(view_mat.GetInverse())
    print(f"[NIRYO AUTO] Created Overview Camera at {cam_path}", flush=True)


def setup_camera_annotator(cam_path: str, port: int, label: str, width=CAM_WIDTH, height=CAM_HEIGHT):
    render_product = rep.create.render_product(cam_path, (width, height))
    rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    rgb_annotator.attach([render_product])
    print(f"[NIRYO AUTO] {label} RGB Streamer attached ({width}x{height} -> UDP {port})", flush=True)
    return rgb_annotator, render_product


def set_render_product_active(render_product, enabled: bool):
    try:
        if hasattr(render_product, "hydra_texture") and render_product.hydra_texture is not None:
            render_product.hydra_texture.set_updates_enabled(enabled)
    except Exception:
        pass


def stream_camera_frame(rgb_annotator, img_sock, port: int):
    data = rgb_annotator.get_data()
    if isinstance(data, dict):
        data = data.get("data", data)
    if data is None or len(data) == 0:
        return
    frame_rgba = np.asarray(data, dtype=np.uint8)
    if frame_rgba.ndim == 1:
        frame_rgba = frame_rgba.reshape(CAM_HEIGHT, CAM_WIDTH, -1)
    if frame_rgba.ndim != 3 or frame_rgba.shape[2] < 3:
        return
    frame_bgr = cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR)
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        return
    jpg_bytes = encoded.tobytes()
    if len(jpg_bytes) < 65000:
        try:
            img_sock.sendto(jpg_bytes, (UDP_IMAGE_STREAM_IP, port))
        except BlockingIOError:
            pass


def get_rod_tip_world(rod_path: str):
    stage = omni.usd.get_context().get_stage()
    rod_prim = stage.GetPrimAtPath(rod_path)
    if not rod_prim.IsValid():
        raise RuntimeError(f"Rod not found at {rod_path}")
    rod_tf = UsdGeom.Xformable(rod_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    tip_world = rod_tf.Transform(Gf.Vec3d(0.0, 0.0, ROD_LENGTH / 2.0))
    return np.array([tip_world[0], tip_world[1], tip_world[2]], dtype=float)


def get_prim_world_matrix(prim_path: str) -> np.ndarray:
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found at {prim_path}")
    gf_mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array(gf_mat, dtype=float).T


# ============================================================
# ROBOT CONTROLLER STATE CLASS
# ============================================================

class RobotInstance:
    def __init__(self, name: str, root_prim: str, base_path: str, home_joints: np.ndarray, kin: PinocchioNiryoKinematics):
        self.name = name
        self.root_prim = root_prim
        self.base_path = base_path
        self.home_joints = np.asarray(home_joints, dtype=float)
        self.kin = kin

        stage = omni.usd.get_context().get_stage()
        self.drive_apis = []
        for jname in JOINT_NAMES:
            jpath = f"{root_prim}/joints/{jname}"
            prim = stage.GetPrimAtPath(jpath)
            if not prim.IsValid():
                raise RuntimeError(f"Joint prim not found: {jpath}")
            self.drive_apis.append(UsdPhysics.DriveAPI.Get(prim, "angular"))

        self.current_commanded_joints = self.home_joints.copy()
        self.interp_start_joints = self.home_joints.copy()
        self.interp_target_joints = self.home_joints.copy()
        self.interp_start_time = time.monotonic()
        self.interp_duration = 1.50
        self.use_smoothstep = True

    def get_world_pose_matrix(self) -> np.ndarray:
        return get_prim_world_matrix(self.base_path)

    def get_joint_positions(self) -> np.ndarray:
        return self.current_commanded_joints.copy()

    def schedule_trajectory(self, target_joints: np.ndarray, duration_sec: float, smoothstep=True):
        self.interp_start_joints = self.current_commanded_joints.copy()
        self.interp_target_joints = np.clip(
            np.asarray(target_joints, dtype=float)[:6], JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
        ).copy()
        self.interp_start_time = time.monotonic()
        self.interp_duration = max(0.001, float(duration_sec))
        self.use_smoothstep = smoothstep

    def step_physics(self):
        elapsed = time.monotonic() - self.interp_start_time
        alpha = min(1.0, max(0.0, elapsed / self.interp_duration))
        if self.use_smoothstep:
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        self.current_commanded_joints = (
            (1.0 - alpha) * self.interp_start_joints + alpha * self.interp_target_joints
        )
        for api, q_rad in zip(self.drive_apis, self.current_commanded_joints):
            api.GetTargetPositionAttr().Set(float(math.degrees(q_rad)))


def euler_from_matrix(R: np.ndarray):
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    if sy >= 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


# ============================================================
# ROBOT 1 & ROBOT 2 RPC PROCESSORS
# ============================================================

def process_robot1_command(r1: RobotInstance, data: dict) -> dict:
    cmd = data.get("command")
    if cmd == "PING":
        return {"status": "connected", "message": "Niryo Robot 1 (Imitation) Server Ready"}
    elif cmd == "GET_ANCHOR":
        T_w_b = r1.get_world_pose_matrix()
        pos_b, rot_b = r1.kin.fk_base(r1.get_joint_positions())
        pos_w = T_w_b[:3, :3] @ pos_b + T_w_b[:3, 3]
        rot_w = T_w_b[:3, :3] @ rot_b
        rob_roll, rob_pitch, rob_yaw = euler_from_matrix(rot_w)
        actual_tip = get_rod_tip_world(ROBOT1_ROD_PATH)
        return {
            "status": "ok",
            "hand_position": pos_w.tolist(),
            "rob_roll": float(rob_roll),
            "rob_pitch": float(rob_pitch),
            "rob_yaw": float(rob_yaw),
            "actual_tip": actual_tip.tolist(),
        }
    elif cmd == "MOVE_WRIST":
        target_hand_pos_w = np.asarray(data.get("hand_position"), dtype=float)
        target_quat_wxyz = np.asarray(data.get("hand_orientation_wxyz"), dtype=float)
        duration = float(data.get("duration", 0.15))
        T_w_b = r1.get_world_pose_matrix()
        T_b_w = np.linalg.inv(T_w_b)
        target_pos_b = T_b_w[:3, :3] @ target_hand_pos_w + T_b_w[:3, 3]
        target_rot_b = T_b_w[:3, :3] @ matrix_from_quat_wxyz(target_quat_wxyz)
        joints, ok = r1.kin.ik_base(target_pos_b, target_rot_b, r1.get_joint_positions())
        if not ok:
            return {"status": "error", "message": "Pinocchio IK did not converge"}
        r1.schedule_trajectory(joints, duration, smoothstep=True)
        return {"status": "accepted", "joints": joints.tolist()}
    elif cmd == "HOME":
        r1.schedule_trajectory(r1.home_joints, float(data.get("duration", 1.5)), smoothstep=True)
        return {"status": "ok", "message": "Niryo Robot 1 moving to HOME"}
    elif cmd == "STOP":
        r1.schedule_trajectory(r1.get_joint_positions(), 0.05, smoothstep=False)
        return {"status": "stopped"}
    elif cmd == "SET_ARMS":
        mode = data.get("arms", "double")
        if mode not in ("single", "double"):
            return {"status": "error", "message": f"Invalid arms mode: {mode}"}
        return {"status": "ok", "arms": mode, "_set_arms": mode}
    return {"status": "error", "message": f"Unknown R1 command: {cmd}"}


def get_robot2_ibvs_state(r2: RobotInstance, base_path: str, hand_path: str, cam_path: str) -> dict:
    q_meas = r2.get_joint_positions()
    T_world_base = get_prim_world_matrix(base_path)
    T_base_world = np.linalg.inv(T_world_base)
    T_base_ee = T_base_world @ get_prim_world_matrix(hand_path)
    T_base_cam = T_base_world @ get_prim_world_matrix(cam_path)
    P_ee_curr = T_base_ee[:3, 3]
    P_cam_curr = T_base_cam[:3, 3]
    R_cam_to_base = T_base_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    J = r2.kin.jacobian_base(q_meas)
    return {
        "status": "ok",
        "current_joints": q_meas.tolist(),
        "P_ee_curr": P_ee_curr.tolist(),
        "P_cam_curr": P_cam_curr.tolist(),
        "R_cam_to_base": R_cam_to_base.tolist(),
        "jacobian": J.tolist(),
    }


def process_robot2_command(r2: RobotInstance, base_path: str, hand_path: str, cam_path: str, data: dict) -> dict:
    cmd = data.get("command")
    if cmd == "PING":
        return {"status": "connected", "message": "Niryo Robot 2 (IBVS Endoscope) Server Ready"}
    elif cmd == "GET_IBVS_STATE":
        return get_robot2_ibvs_state(r2, base_path, hand_path, cam_path)
    elif cmd == "STEP_JOINTS":
        joints = np.asarray(data.get("joint_positions"), dtype=float)[:6]
        dt = float(data.get("dt", 0.05))
        joints_clamped = np.clip(joints, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        r2.schedule_trajectory(joints_clamped, dt, smoothstep=False)
        return {"status": "accepted", "joints": joints_clamped.tolist()}
    elif cmd == "STOP":
        measured = r2.get_joint_positions()
        r2.current_commanded_joints = measured.copy()
        r2.schedule_trajectory(measured, 0.02, smoothstep=False)
        return {"status": "stopped"}
    elif cmd == "HOME":
        r2.schedule_trajectory(r2.home_joints, float(data.get("duration", 1.5)), smoothstep=True)
        return {"status": "ok", "message": "Niryo Robot 2 moving to HOME"}
    return {"status": "error", "message": f"Unknown R2 command: {cmd}"}


def _spawn_niryo_robot(stage, prim_path: str, pos_xyz, rot_xyz_deg):
    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(USD_SCENE_PATH)
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*pos_xyz))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz_deg))
    print(f"[NIRYO AUTO] Spawned {prim_path} at pos={pos_xyz}, rot={rot_xyz_deg}", flush=True)


def set_niryo_arms_visibility(mode: str):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(ROBOT2_ROOT_PRIM)
    if prim.IsValid():
        img = UsdGeom.Imageable(prim)
        if mode == "single":
            img.MakeInvisible()
        else:
            img.MakeVisible()
    print(f"[NIRYO AUTO] Switched live arms mode -> {mode.upper()}", flush=True)


def main():
    single_arm = (args_cli.arms == "single")
    usd_ctx = omni.usd.get_context()
    usd_ctx.new_stage()
    for _ in range(5):
        simulation_app.update()

    stage = usd_ctx.get_stage()
    UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    dome_light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome_light.CreateIntensityAttr(1500.0)

    _spawn_niryo_robot(stage, ROBOT1_ROOT_PRIM, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    _spawn_niryo_robot(stage, ROBOT2_ROOT_PRIM, (0.75, 0.0, 0.0), (0.0, 0.0, 180.0))
    for _ in range(15):
        simulation_app.update()

    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_playing():
        timeline.play()
        for _ in range(10):
            simulation_app.update()

    create_instrument_rod(ROBOT1_ROD_PATH, color_rgb=(0.1, 0.4, 0.9))
    create_instrument_rod(ROBOT2_ROD_PATH, color_rgb=(0.1, 0.8, 0.3))
    create_endoscope_camera_on_rod(ROBOT1_CAM_PATH)
    create_endoscope_camera_on_rod(ROBOT2_CAM_PATH)
    simulation_app.update()

    kin = PinocchioNiryoKinematics(URDF_PATH, EE_FRAME)
    r1 = RobotInstance("niryo_r1", ROBOT1_ROOT_PRIM, ROBOT1_BASE_PATH, START_JOINTS_R1, kin)
    r2 = RobotInstance("niryo_r2", ROBOT2_ROOT_PRIM, ROBOT2_BASE_PATH, HOME_JOINTS_R2, kin)

    for _ in range(20):
        r1.step_physics()
        r2.step_physics()
        simulation_app.update()

    r1_pos = r1.get_world_pose_matrix()[:3, 3]
    r2_pos = r2.get_world_pose_matrix()[:3, 3]
    ensure_overview_camera(OVERVIEW_CAM_PATH, r1_pos, r2_pos)
    simulation_app.update()

    endoscope_annotator_r1, endo_rp_r1 = setup_camera_annotator(
        ROBOT1_CAM_PATH, UDP_IMAGE_STREAM_PORT, "Niryo R1 Endoscope", CAM_WIDTH, CAM_HEIGHT
    )
    endoscope_annotator_r2, endo_rp_r2 = setup_camera_annotator(
        ROBOT2_CAM_PATH, UDP_IMAGE_STREAM_PORT, "Niryo R2 Endoscope", CAM_WIDTH, CAM_HEIGHT
    )
    overview_annotator, _ = setup_camera_annotator(
        OVERVIEW_CAM_PATH, UDP_OVERVIEW_STREAM_PORT, "Niryo Overview", CAM_WIDTH, CAM_HEIGHT
    )

    set_niryo_arms_visibility(args_cli.arms)
    set_render_product_active(endo_rp_r1, single_arm)
    set_render_product_active(endo_rp_r2, not single_arm)

    sock_r1 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_r1.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock_r1.bind((UDP_IP, UDP_PORT_ROBOT1))
    sock_r1.setblocking(False)

    sock_r2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_r2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock_r2.bind((UDP_IP, UDP_PORT_ROBOT2))
    sock_r2.setblocking(False)

    img_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    img_sock.setblocking(False)

    print(f"[NIRYO AUTO] Robot 1 listening on UDP {UDP_PORT_ROBOT1}, Robot 2 on {UDP_PORT_ROBOT2}", flush=True)
    frame_counter = 0
    try:
        while simulation_app.is_running():
            while True:
                try:
                    msg, addr = sock_r1.recvfrom(65535)
                except BlockingIOError:
                    break
                try:
                    resp = process_robot1_command(r1, json.loads(msg.decode("utf-8")))
                    if "_set_arms" in resp:
                        new_mode = resp.pop("_set_arms")
                        single_arm = (new_mode == "single")
                        set_niryo_arms_visibility(new_mode)
                        set_render_product_active(endo_rp_r1, single_arm)
                        set_render_product_active(endo_rp_r2, not single_arm)
                except Exception as e:
                    resp = {"status": "error", "message": str(e)}
                sock_r1.sendto(json.dumps(resp).encode("utf-8"), addr)

            ibvs_target = r1 if single_arm else r2
            ibvs_base = ROBOT1_BASE_PATH if single_arm else ROBOT2_BASE_PATH
            ibvs_hand = ROBOT1_HAND_PATH if single_arm else ROBOT2_HAND_PATH
            cam_path = ROBOT1_CAM_PATH if single_arm else ROBOT2_CAM_PATH
            while True:
                try:
                    msg, addr = sock_r2.recvfrom(65535)
                except BlockingIOError:
                    break
                try:
                    resp = process_robot2_command(ibvs_target, ibvs_base, ibvs_hand, cam_path, json.loads(msg.decode("utf-8")))
                except Exception as e:
                    resp = {"status": "error", "message": str(e)}
                sock_r2.sendto(json.dumps(resp).encode("utf-8"), addr)

            r1.step_physics()
            if not single_arm:
                r2.step_physics()
            simulation_app.update()

            frame_counter += 1
            if frame_counter % 2 == 0:
                active_endo = endoscope_annotator_r1 if single_arm else endoscope_annotator_r2
                stream_camera_frame(active_endo, img_sock, UDP_IMAGE_STREAM_PORT)
                stream_camera_frame(overview_annotator, img_sock, UDP_OVERVIEW_STREAM_PORT)
    except KeyboardInterrupt:
        pass
    finally:
        sock_r1.close()
        sock_r2.close()
        img_sock.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
