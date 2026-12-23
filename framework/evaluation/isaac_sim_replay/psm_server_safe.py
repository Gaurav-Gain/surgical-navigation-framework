#!/usr/bin/env python3
"""
Dual dVRK PSM Server for NVIDIA Isaac Sim (Isaac Lab).

Drop-in replacement for niryo_server.py using two dVRK Patient Side Manipulators (PSM):
  - Robot 1 (/World/envs/env_0/Robot_1): 1:1 Imitation with surgical tool (UDP RPC port 5012)
  - Robot 2 (/World/envs/env_0/Robot_2): Autonomous IBVS + RCM with tip-mounted RTX endoscope (UDP RPC port 5013)
  - Endoscope Camera RGB JPEG stream -> 127.0.0.1:5014 (30 Hz)
  - Overview Camera RGB JPEG stream  -> 127.0.0.1:5015 (30 Hz)

Run inside isaac-sim Docker (robotic_surgery conda env):
  DISPLAY=:1 python psm_server.py
"""

import argparse
import json
import math
import socket
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Dual/Single dVRK PSM Server (UDP 5012/5013 + RTX 5014/5015)")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--arms", type=str, choices=["single", "double"], default="double",
                    help="Number of PSM arms to spawn (single or double)")
parser.add_argument("--arm_half_sep", type=float, default=0.14,
                    help="Half separation (m) along X between Robot 1 (+x) and Robot 2 (-x)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Enable cameras so RTX Replicator offscreen render products work cleanly
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Prevent Kit's bundled NumPy 1.x (pip_prebundle) from colliding with conda's NumPy 2.x
sys.path = [p for p in sys.path if "pip_prebundle" not in p]

# ---- Imports requiring SimulationApp ----
import numpy as np
import numpy.lib.recfunctions  # noqa: F401
import cv2
import torch
import omni.usd
import omni.replicator.core as rep
from pxr import Usd, UsdGeom, Gf

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix, subtract_frame_transforms

from robotic.surgery.assets.psm import PSM_HIGH_PD_CFG
from simulation.utils.assets import TABLE_USD

# ============================================================
# CONFIGURATION
# ============================================================

PSM_ARM_JOINT_NAMES = [
    "psm_yaw_joint",
    "psm_pitch_end_joint",
    "psm_main_insertion_joint",
    "psm_tool_roll_joint",
    "psm_tool_pitch_joint",
    "psm_tool_yaw_joint",
]
PSM_GRIPPER_JOINT_NAMES = [
    "psm_tool_gripper1_joint",
    "psm_tool_gripper2_joint",
]
EE_BODY_NAME = "psm_tool_tip_link"

# --- ROBOT 1: IMITATION (SURGICAL TOOL) ---
ROBOT1_BASE_PRIM = "/World/envs/env_0/Robot_1/psm_base_link"
ROBOT1_EE_PRIM   = "/World/envs/env_0/Robot_1/psm_tool_tip_link"
ROBOT1_ROD_PATH  = "/World/envs/env_0/Robot_1/psm_tool_tip_link/virtual_rod"
ROBOT1_CAM_PATH  = "/World/envs/env_0/Robot_1/psm_tool_tip_link/endoscope_cam"
UDP_PORT_ROBOT1  = 5012
HOME_JOINTS_R1   = np.array([0.05, 0.05, 0.08, 0.0, 0.0, 0.0], dtype=float)

# --- ROBOT 2: VISUAL SERVOING (ENDOSCOPE CAMERA) ---
ROBOT2_BASE_PRIM = "/World/envs/env_0/Robot_2/psm_base_link"
ROBOT2_EE_PRIM   = "/World/envs/env_0/Robot_2/psm_tool_tip_link"
ROBOT2_CAM_PATH  = "/World/envs/env_0/Robot_2/psm_tool_tip_link/endoscope_cam"
UDP_PORT_ROBOT2  = 5013
HOME_JOINTS_R2   = np.array([-0.05, 0.05, 0.07, 0.0, 0.0, 0.0], dtype=float)

GRIPPER_DEFAULT  = np.array([-0.09, 0.09], dtype=float)

# --- FIXED OVERVIEW CAMERA ---
OVERVIEW_CAM_PATH        = "/World/OverviewCam"
UDP_OVERVIEW_STREAM_PORT = 5015

# --- CAMERA STREAM CONFIG ---
CAM_WIDTH             = 640
CAM_HEIGHT            = 480
UDP_IMAGE_STREAM_IP   = "127.0.0.1"
UDP_IMAGE_STREAM_PORT = 5014
JPEG_QUALITY          = 80

# High-visibility surgical tool rod mounted on Robot 1's psm_tool_tip_link
ROD_LENGTH = 0.05
ROD_RADIUS = 0.0025

UDP_IP = "0.0.0.0"
SIM_DT = 1.0 / 60.0


# ============================================================
# SCENE DEFINITION (DUAL dVRK PSM)
# ============================================================

@configclass
class SinglePSMSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.95)),
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(usd_path=TABLE_USD),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.457)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot_1 = PSM_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot_1")

    def __post_init__(self):
        super().__post_init__()
        self.robot_1.init_state.pos = (0.0, 0.0, 0.15)
        self.robot_1.init_state.rot = (1.0, 0.0, 0.0, 0.0)


@configclass
class DualPSMSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.95)),
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(usd_path=TABLE_USD),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.457)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot_1 = PSM_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot_1")
    robot_2 = PSM_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot_2")

    def __post_init__(self):
        super().__post_init__()
        # Opposing dual-PSM layout over the surgical table
        sep = float(args_cli.arm_half_sep)
        self.robot_1.init_state.pos = (sep, 0.0, 0.15)
        self.robot_1.init_state.rot = (1.0, 0.0, 0.0, 0.0)
        self.robot_2.init_state.pos = (-sep, 0.0, 0.15)
        self.robot_2.init_state.rot = (1.0, 0.0, 0.0, 0.0)


# ============================================================
# USD GEOMETRY & CAMERA HELPERS
# ============================================================

def get_prim_world_matrix(prim_path: str) -> np.ndarray:
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found at {prim_path}")
    gf_mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array(gf_mat, dtype=float).T


def create_tool_rod_on_robot1(rod_path: str, color_rgb=(0.1, 0.4, 0.9)):
    """Attaches a high-visibility blue surgical instrument rod to Robot 1's tool tip."""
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
    print(f"[PSM SERVER] Created {ROD_LENGTH*100:.1f} cm blue surgical tool rod at {rod_path}", flush=True)


def get_rod_tip_world(rod_path: str) -> np.ndarray:
    stage = omni.usd.get_context().get_stage()
    rod_prim = stage.GetPrimAtPath(rod_path)
    if not rod_prim.IsValid():
        raise RuntimeError(f"Rod not found at {rod_path}")
    rod_tf = UsdGeom.Xformable(rod_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    tip_world = rod_tf.Transform(Gf.Vec3d(0.0, 0.0, ROD_LENGTH / 2.0))
    return np.array([tip_world[0], tip_world[1], tip_world[2]], dtype=float)


def compute_r1_distal_tip_world(ee_pos_w: np.ndarray, R_ee: np.ndarray) -> np.ndarray:
    # Blue rod spans z in [0, +ROD_LENGTH] in psm_tool_tip_link local frame.
    # If local +Z points upward in world (R_ee[2, 2] > 0), z=0 (ee_pos_w) is the distal tip;
    # otherwise z=+ROD_LENGTH is the distal tip.
    if float(R_ee[2, 2]) > 0.0:
        return ee_pos_w.copy()
    return ee_pos_w + R_ee @ np.array([0.0, 0.0, ROD_LENGTH], dtype=float)


def create_endoscope_camera_on_robot2(cam_path: str, r2_ee_pos_w: np.ndarray, r2_ee_rot_w: np.ndarray, r1_tip_world: np.ndarray) -> np.ndarray:
    """
    Attaches an RTX endoscope camera rigidly to Robot 2's psm_tool_tip_link,
    initially oriented directly toward Robot 1's surgical tool tip.
    Returns the fixed 4x4 rigid transform T_ee_cam in Robot 2 EE local frame.
    """
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(cam_path).IsValid():
        stage.RemovePrim(cam_path)

    T_world_ee = np.eye(4, dtype=float)
    T_world_ee[:3, :3] = r2_ee_rot_w
    T_world_ee[:3, 3] = r2_ee_pos_w

    eye_world = r2_ee_pos_w
    target_world = np.asarray(r1_tip_world, dtype=float)

    view_mat = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(*eye_world.tolist()),
        Gf.Vec3d(*target_world.tolist()),
        Gf.Vec3d(0.0, 0.0, 1.0),
    )
    cam_to_world_gf = view_mat.GetInverse()
    T_world_cam = np.array(cam_to_world_gf, dtype=float).T

    # Express camera transform in Robot 2 EE local frame
    T_ee_cam = np.linalg.inv(T_world_ee) @ T_world_cam
    # Convert back to row-major Gf.Matrix4d
    gf_local = Gf.Matrix4d(*T_ee_cam.T.ravel().tolist())

    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * (CAM_HEIGHT / CAM_WIDTH))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))

    xform = UsdGeom.Xformable(cam)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(gf_local)
    print(f"[PSM SERVER] Attached RTX Endoscope Camera at {cam_path} aimed at R1 tip {np.round(target_world, 3)}", flush=True)
    return T_ee_cam


def create_overview_camera(cam_path: str):
    """Creates /World/OverviewCam aimed at both opposing PSM arms."""
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(cam_path).IsValid():
        stage.RemovePrim(cam_path)

    eye = Gf.Vec3d(0.0, 0.55, 0.25)
    target = Gf.Vec3d(0.0, 0.0, 0.03)
    up = Gf.Vec3d(0.0, 0.0, 1.0)

    view_mat = Gf.Matrix4d().SetLookAt(eye, target, up)
    cam_to_world = view_mat.GetInverse()

    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr(20.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))

    xform = UsdGeom.Xformable(cam)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(cam_to_world)
    print(f"[PSM SERVER] Created Overview Camera at {cam_path}", flush=True)


def setup_camera_annotator(cam_path: str, port: int, label: str, width=CAM_WIDTH, height=CAM_HEIGHT):
    render_product = rep.create.render_product(cam_path, (width, height))
    rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_annotator.attach([render_product])
    print(f"[PSM SERVER] {label} RGB Streamer attached ({width}x{height} -> UDP {port})", flush=True)
    return rgb_annotator, render_product


def set_render_product_active(render_product, enabled: bool):
    try:
        if hasattr(render_product, "hydra_texture") and render_product.hydra_texture is not None:
            render_product.hydra_texture.set_updates_enabled(enabled)
    except Exception:
        pass


def stream_camera_frame(rgb_annotator, img_sock, port: int):
    try:
        data = rgb_annotator.get_data()
    except Exception:
        return
    if data is None or len(data) == 0:
        return
    frame_rgba = np.asarray(data, dtype=np.uint8)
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
# PSM ROBOT CONTROLLER WRAPPER
# ============================================================

class PSMInstance:
    def __init__(self, name: str, articulation, home_joints: np.ndarray, device: torch.device):
        self.name = name
        self.robot = articulation
        self.device = device
        self.home_joints = np.asarray(home_joints, dtype=float)

        self.arm_joint_ids, _ = self.robot.find_joints(PSM_ARM_JOINT_NAMES, preserve_order=True)
        self.gripper_joint_ids, _ = self.robot.find_joints(PSM_GRIPPER_JOINT_NAMES, preserve_order=True)
        ee_body_ids, _ = self.robot.find_bodies([EE_BODY_NAME])
        self.ee_body_idx = ee_body_ids[0]
        self.ee_jacobi_idx = self.ee_body_idx - 1 if self.robot.is_fixed_base else self.ee_body_idx

        limits = self.robot.data.soft_joint_pos_limits[0, self.arm_joint_ids].detach().cpu().numpy()
        self.joint_limits = limits.astype(float)

        # Option A: Position-only DLS IK so PSM pivots naturally around its mechanical RCM
        # without fighting orientation with distal wrist joints.
        self.diff_ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="position",
                use_relative_mode=False,
                ik_method="dls",
                ik_params={"lambda_val": 0.02},
            ),
            num_envs=1,
            device=str(device),
        )

        # Joint-space interpolation state
        self.control_mode = "JOINT"  # "JOINT" or "CARTESIAN_IK"
        q_init = self.get_arm_joints()
        self.current_commanded_joints = q_init.copy()
        self.interp_start_joints = q_init.copy()
        self.interp_target_joints = self.home_joints.copy()
        self.interp_start_time = time.monotonic()
        self.interp_duration = 1.0
        self.use_smoothstep = True

        # Cartesian IK interpolation state (for Robot 1 MOVE_WRIST)
        self.cart_start_pos_b = None
        self.cart_target_pos_b = None
        self.cart_target_quat_b = None
        self.cart_start_time = time.monotonic()
        self.cart_duration = 0.15

        print(f"[PSM SERVER] Initialized {name}: arm_ids={self.arm_joint_ids}, ee_idx={self.ee_body_idx}, "
              f"fixed_base={self.robot.is_fixed_base}", flush=True)

    def get_arm_joints(self) -> np.ndarray:
        return self.robot.data.joint_pos[0, self.arm_joint_ids].detach().cpu().numpy().astype(float)

    def get_ee_pose_world(self):
        pos_w = self.robot.data.body_pos_w[0, self.ee_body_idx].detach().cpu().numpy().astype(float)
        quat_w = self.robot.data.body_quat_w[0, self.ee_body_idx].detach().cpu().numpy().astype(float)
        return pos_w, quat_w

    def get_ee_pose_base_torch(self):
        root_pos_w = self.robot.data.root_pos_w[:, :3]
        root_quat_w = self.robot.data.root_quat_w
        ee_pos_w = self.robot.data.body_pos_w[:, self.ee_body_idx]
        ee_quat_w = self.robot.data.body_quat_w[:, self.ee_body_idx]
        return subtract_frame_transforms(root_pos_w, root_quat_w, ee_pos_w, ee_quat_w)

    def get_jacobian_base_frame_torch(self) -> torch.Tensor:
        """Returns 6x6 PhysX geometric Jacobian of psm_tool_tip_link in robot base frame."""
        jac_w = self.robot.root_physx_view.get_jacobians()[:, self.ee_jacobi_idx, :, self.arm_joint_ids]
        root_quat_w = self.robot.data.root_quat_w  # (1, 4) wxyz
        R_world_base = matrix_from_quat(root_quat_w)  # (1, 3, 3)
        R_base_world = R_world_base.transpose(1, 2)
        jac_b = jac_w.clone()
        jac_b[:, :3, :] = torch.bmm(R_base_world, jac_w[:, :3, :])
        jac_b[:, 3:, :] = torch.bmm(R_base_world, jac_w[:, 3:, :])
        return jac_b

    def clamp_joints(self, q: np.ndarray) -> np.ndarray:
        return np.clip(q, self.joint_limits[:, 0], self.joint_limits[:, 1])

    def schedule_joint_trajectory(self, target_joints: np.ndarray, duration_sec: float, smoothstep=True):
        self.control_mode = "JOINT"
        self.interp_start_joints = self.current_commanded_joints.copy()
        self.interp_target_joints = self.clamp_joints(np.asarray(target_joints, dtype=float)[:6]).copy()
        self.interp_start_time = time.monotonic()
        self.interp_duration = max(0.001, float(duration_sec))
        self.use_smoothstep = smoothstep

    def schedule_cartesian_ik(self, target_pos_w: np.ndarray, target_quat_wxyz: np.ndarray, duration_sec: float):
        """
        Option A: Schedules smoothstep 3D position-only IK in base frame using ONLY
        the 3 mechanical RCM joints (yaw, pitch_end, main_insertion) while holding
        the 3 distal wrist joints straight at 0.0.
        """
        t_pos_w = torch.tensor(target_pos_w, dtype=torch.float32, device=self.device).unsqueeze(0)
        dummy_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=self.device)

        root_pos_w = self.robot.data.root_pos_w[:, :3]
        root_quat_w = self.robot.data.root_quat_w
        target_pos_b, _ = subtract_frame_transforms(root_pos_w, root_quat_w, t_pos_w, dummy_quat_w)

        curr_pos_b, curr_quat_b = self.get_ee_pose_base_torch()

        # Immediate one-step 3-DOF RCM position IK preview to validate and return joints
        self.diff_ik.set_command(target_pos_b, ee_quat=curr_quat_b)
        jac_b_rcm = self.get_jacobian_base_frame_torch()[:, :, :3]
        q_curr_rcm = self.robot.data.joint_pos[:, self.arm_joint_ids[:3]]
        q_next_rcm = self.diff_ik.compute(curr_pos_b, curr_quat_b, jac_b_rcm, q_curr_rcm)
        q_next_rcm_np = q_next_rcm[0].detach().cpu().numpy().astype(float)

        if not np.all(np.isfinite(q_next_rcm_np)):
            return None, "Non-finite DLS position IK solution"

        q_full = np.array([q_next_rcm_np[0], q_next_rcm_np[1], q_next_rcm_np[2], 0.0, 0.0, 0.0], dtype=float)

        self.control_mode = "CARTESIAN_IK"
        self.cart_start_pos_b = curr_pos_b.clone()
        self.cart_target_pos_b = target_pos_b.clone()
        self.cart_target_quat_b = curr_quat_b.clone()
        self.cart_start_time = time.monotonic()
        self.cart_duration = max(0.001, float(duration_sec))

        return self.clamp_joints(q_full), None

    def step_control(self):
        if self.control_mode == "JOINT":
            elapsed = time.monotonic() - self.interp_start_time
            alpha = min(1.0, max(0.0, elapsed / self.interp_duration))
            if self.use_smoothstep:
                alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            self.current_commanded_joints = (
                (1.0 - alpha) * self.interp_start_joints + alpha * self.interp_target_joints
            )
            q_des = self.clamp_joints(self.current_commanded_joints)
        else:
            elapsed = time.monotonic() - self.cart_start_time
            alpha = min(1.0, max(0.0, elapsed / self.cart_duration))
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            interp_pos_b = (1.0 - alpha) * self.cart_start_pos_b + alpha * self.cart_target_pos_b

            curr_pos_b, curr_quat_b = self.get_ee_pose_base_torch()
            self.diff_ik.set_command(interp_pos_b, ee_quat=curr_quat_b)
            jac_b_rcm = self.get_jacobian_base_frame_torch()[:, :, :3]
            q_curr_rcm = self.robot.data.joint_pos[:, self.arm_joint_ids[:3]]
            q_next_rcm = self.diff_ik.compute(curr_pos_b, curr_quat_b, jac_b_rcm, q_curr_rcm)
            q_rcm_np = q_next_rcm[0].detach().cpu().numpy().astype(float)
            q_full = np.array([q_rcm_np[0], q_rcm_np[1], q_rcm_np[2], 0.0, 0.0, 0.0], dtype=float)
            q_des = self.clamp_joints(q_full)
            self.current_commanded_joints = q_des.copy()

        # Apply arm + fixed gripper targets
        q_arm_t = torch.tensor(q_des, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_grip_t = torch.tensor(GRIPPER_DEFAULT, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.robot.set_joint_position_target(q_arm_t, joint_ids=self.arm_joint_ids)
        self.robot.set_joint_position_target(q_grip_t, joint_ids=self.gripper_joint_ids)


# ============================================================
# ROBOT 1 (IMITATION) RPC PROCESSOR (PORT 5012)
# ============================================================

def spawn_organ_spheres(organs: list) -> int:
    """Spawn/update colored 3D UsdGeom.Sphere organ markers in /World/VirtualOrgans/."""
    stage = omni.usd.get_context().get_stage()
    count = 0
    for org in organs:
        safe_name = str(org["name"]).replace(" ", "_").replace("/", "_")
        prim_path = f"/World/VirtualOrgans/{safe_name}"
        existing = stage.GetPrimAtPath(prim_path)
        if existing.IsValid():
            stage.RemovePrim(prim_path)
        sp = UsdGeom.Sphere.Define(stage, prim_path)
        sp.CreateRadiusAttr(float(org.get("radius", 0.014)))
        pos = [float(v) for v in org["pos_world"]]
        col = [float(v) for v in org.get("color", [0.2, 0.8, 0.3])]
        xform = UsdGeom.Xformable(sp)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
        sp.GetDisplayColorAttr().Set([Gf.Vec3f(*col)])
        count += 1
    return count


def process_robot1_command(r1: PSMInstance, data: dict) -> dict:
    cmd = data.get("command")

    if cmd == "PING":
        return {"status": "connected", "message": "PSM Robot 1 (Imitation) Server Ready"}

    elif cmd == "SET_ORGANS":
        cnt = spawn_organ_spheres(data.get("organs", []))
        return {"status": "ok", "count": cnt}

    elif cmd == "GET_ANCHOR":
        ee_pos_w, ee_quat_w = r1.get_ee_pose_world()
        R_ee = matrix_from_quat(torch.tensor(ee_quat_w, dtype=torch.float32).unsqueeze(0))[0].numpy()
        rob_roll, rob_pitch, rob_yaw = euler_from_matrix(R_ee)
        rod_tip_w = compute_r1_distal_tip_world(ee_pos_w, R_ee)
        return {
            "status": "ok",
            "hand_position": ee_pos_w.tolist(),
            "hand_quat_wxyz": ee_quat_w.tolist(),
            "rod_tip_world": rod_tip_w.tolist(),
            "rob_roll": float(rob_roll),
            "rob_pitch": float(rob_pitch),
            "rob_yaw": float(rob_yaw),
            "actual_tip": ee_pos_w.tolist(),
        }

    elif cmd == "MOVE_WRIST":
        target_hand_pos = np.asarray(data.get("hand_position"), dtype=float)
        target_quat = np.asarray(data.get("hand_orientation_wxyz"), dtype=float)
        duration = float(data.get("duration", 0.15))

        joints, err = r1.schedule_cartesian_ik(target_hand_pos, target_quat, duration)
        if err is not None:
            return {"status": "error", "message": err}
        return {"status": "accepted", "joints": joints.tolist()}

    elif cmd == "HOME":
        duration = float(data.get("duration", 1.5))
        r1.schedule_joint_trajectory(r1.home_joints, duration, smoothstep=True)
        return {"status": "ok", "message": "PSM Robot 1 moving to HOME"}

    elif cmd == "STOP":
        measured = r1.get_arm_joints()
        r1.schedule_joint_trajectory(measured, 0.05, smoothstep=False)
        return {"status": "stopped"}

    elif cmd == "SET_ARMS":
        mode = data.get("arms", "double")
        if mode not in ("single", "double"):
            return {"status": "error", "message": f"Invalid arms mode: {mode}"}
        return {"status": "ok", "arms": mode, "_set_arms": mode}

    return {"status": "error", "message": f"Unknown R1 command: {cmd}"}


# ============================================================
# ROBOT 2 (IBVS VISUAL SERVOING) RPC PROCESSOR (PORT 5013)
# ============================================================

def get_robot2_ibvs_state(r2: PSMInstance, T_ee_cam: np.ndarray) -> dict:
    q_meas = r2.get_arm_joints()

    ee_pos_b_t, ee_quat_b_t = r2.get_ee_pose_base_torch()
    P_ee_curr = ee_pos_b_t[0].detach().cpu().numpy().astype(float)
    R_base_ee = matrix_from_quat(ee_quat_b_t)[0].detach().cpu().numpy().astype(float)

    T_base_ee = np.eye(4, dtype=float)
    T_base_ee[:3, :3] = R_base_ee
    T_base_ee[:3, 3] = P_ee_curr

    T_base_cam = T_base_ee @ T_ee_cam
    P_cam_curr = T_base_cam[:3, 3]
    R_base_usd_cam = T_base_cam[:3, :3]

    # USD camera (-Z forward, +Y up) -> OpenCV optical (+Z forward, +Y down)
    R_usd_to_optical = np.diag([1.0, -1.0, -1.0])
    R_cam_to_base = R_base_usd_cam @ R_usd_to_optical

    ee_pos_w, ee_quat_w = r2.get_ee_pose_world()
    R_world_ee = matrix_from_quat(torch.tensor(ee_quat_w, dtype=torch.float32).unsqueeze(0))[0].numpy().astype(float)
    T_world_ee = np.eye(4, dtype=float)
    T_world_ee[:3, :3] = R_world_ee
    T_world_ee[:3, 3] = ee_pos_w
    T_world_cam = T_world_ee @ T_ee_cam
    P_cam_world = T_world_cam[:3, 3]
    R_cam_to_world = T_world_cam[:3, :3] @ R_usd_to_optical

    J_base = r2.get_jacobian_base_frame_torch()[0].detach().cpu().numpy().astype(float)

    return {
        "status": "ok",
        "current_joints": q_meas.tolist(),
        "P_ee_curr": P_ee_curr.tolist(),
        "P_cam_curr": P_cam_curr.tolist(),
        "R_cam_to_base": R_cam_to_base.tolist(),
        "P_cam_world": P_cam_world.tolist(),
        "R_cam_to_world": R_cam_to_world.tolist(),
        "jacobian": J_base.tolist(),
    }


def process_robot2_command(r2: PSMInstance, T_ee_cam: np.ndarray, data: dict) -> dict:
    cmd = data.get("command")

    if cmd == "PING":
        return {"status": "connected", "message": "PSM Robot 2 (IBVS Endoscope) Server Ready"}

    elif cmd == "GET_IBVS_STATE":
        return get_robot2_ibvs_state(r2, T_ee_cam)

    elif cmd == "STEP_JOINTS":
        joints = np.asarray(data.get("joint_positions"), dtype=float)[:6]
        dt = float(data.get("dt", 0.05))
        joints_clamped = r2.clamp_joints(joints)
        r2.schedule_joint_trajectory(joints_clamped, dt, smoothstep=False)
        return {"status": "accepted", "joints": joints_clamped.tolist()}

    elif cmd == "STOP":
        measured = r2.get_arm_joints()
        r2.current_commanded_joints = measured.copy()
        r2.schedule_joint_trajectory(measured, 0.02, smoothstep=False)
        return {"status": "stopped"}

    elif cmd == "HOME":
        duration = float(data.get("duration", 1.5))
        r2.schedule_joint_trajectory(r2.home_joints, duration, smoothstep=True)
        return {"status": "ok", "message": "PSM Robot 2 moving to HOME"}

    return {"status": "error", "message": f"Unknown R2 command: {cmd}"}


# ============================================================
# MAIN 60Hz DUAL-PSM SERVER + 30Hz DUAL-CAMERA STREAMER LOOP
# ============================================================

def set_psm_arms_visibility(mode: str):
    """Show/hide Robot 2 in the live stage so Single <-> Double switching is instant."""
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath("/World/envs/env_0/Robot_2")
    if prim.IsValid():
        img = UsdGeom.Imageable(prim)
        if mode == "single":
            img.MakeInvisible()
        else:
            img.MakeVisible()
    print(f"[PSM SERVER] Switched live arms mode -> {mode.upper()}", flush=True)


def main():
    single_arm = (args_cli.arms == "single")
    sim_cfg = sim_utils.SimulationCfg(
        dt=SIM_DT,
        device=args_cli.device,
        use_fabric=not args_cli.disable_fabric,
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[0.0, 0.55, 0.25], target=[0.0, 0.0, 0.03])

    # Always spawn DualPSMSceneCfg so Robot_2 can be toggled live without PhysX teardown
    scene_cfg = DualPSMSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=False)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    scene.update(SIM_DT)

    device = sim.device
    print("\n==========================================", flush=True)
    print(f"INITIALIZING dVRK PSM SERVER (initial arms={args_cli.arms})", flush=True)
    print("==========================================", flush=True)

    r1 = PSMInstance("psm_r1", scene["robot_1"], HOME_JOINTS_R1, device)
    r2 = PSMInstance("psm_r2", scene["robot_2"], HOME_JOINTS_R2, device)

    # Settle both PSMs briefly at HOME before attaching tool & cameras
    r1.schedule_joint_trajectory(HOME_JOINTS_R1, 0.5, smoothstep=True)
    r2.schedule_joint_trajectory(HOME_JOINTS_R2, 0.5, smoothstep=True)
    for _ in range(45):
        r1.step_control()
        r2.step_control()
        scene.write_data_to_sim()
        sim.step()
        scene.update(SIM_DT)

    # 1. Attach surgical tool rod on Robot 1 & RTX Endoscope Cameras on BOTH R1 and R2
    create_tool_rod_on_robot1(ROBOT1_ROD_PATH, color_rgb=(0.1, 0.4, 0.9))
    r1_ee_pos_w, r1_ee_quat_w = r1.get_ee_pose_world()
    r1_R_w = matrix_from_quat(torch.tensor(r1_ee_quat_w, dtype=torch.float32).unsqueeze(0))[0].numpy()
    r1_tip_world = compute_r1_distal_tip_world(r1_ee_pos_w, r1_R_w)
    print(f"[PSM SERVER] R1 startup: ee={np.round(r1_ee_pos_w, 4)}, z_axis={np.round(r1_R_w[:, 2], 3)}, distal_tip={np.round(r1_tip_world, 4)}", flush=True)

    table_target = np.array([r1_ee_pos_w[0], r1_ee_pos_w[1], -0.10], dtype=float)
    T_ee_cam_r1 = create_endoscope_camera_on_robot2(ROBOT1_CAM_PATH, r1_ee_pos_w, r1_R_w, table_target)

    r2_ee_pos_w, r2_ee_quat_w = r2.get_ee_pose_world()
    r2_R_w = matrix_from_quat(torch.tensor(r2_ee_quat_w, dtype=torch.float32).unsqueeze(0))[0].numpy()
    T_ee_cam_r2 = create_endoscope_camera_on_robot2(ROBOT2_CAM_PATH, r2_ee_pos_w, r2_R_w, r1_tip_world)

    create_overview_camera(OVERVIEW_CAM_PATH)

    # Step once so USD cameras register cleanly
    sim.step()
    scene.update(SIM_DT)

    # 2. Setup Replicator RGB Annotators for R1 cam, R2 cam, and Overview
    endoscope_annotator_r1, endo_rp_r1 = setup_camera_annotator(
        ROBOT1_CAM_PATH, UDP_IMAGE_STREAM_PORT, "PSM R1 Endoscope", CAM_WIDTH, CAM_HEIGHT
    )
    endoscope_annotator_r2, endo_rp_r2 = setup_camera_annotator(
        ROBOT2_CAM_PATH, UDP_IMAGE_STREAM_PORT, "PSM R2 Endoscope", CAM_WIDTH, CAM_HEIGHT
    )
    overview_annotator, _ = setup_camera_annotator(
        OVERVIEW_CAM_PATH, UDP_OVERVIEW_STREAM_PORT, "PSM Overview", CAM_WIDTH, CAM_HEIGHT
    )

    set_psm_arms_visibility(args_cli.arms)
    set_render_product_active(endo_rp_r1, single_arm)
    set_render_product_active(endo_rp_r2, not single_arm)

    # 3. Bind UDP sockets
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

    print(f"[PSM SERVER] Robot 1 (Imitation) listening on UDP port {UDP_PORT_ROBOT1}", flush=True)
    print(f"[PSM SERVER] Robot 2 (IBVS Servo) listening on UDP port {UDP_PORT_ROBOT2}", flush=True)
    print(f"[PSM SERVER] Endoscope Video streaming to {UDP_IMAGE_STREAM_IP}:{UDP_IMAGE_STREAM_PORT}", flush=True)
    print(f"[PSM SERVER] Overview Video  streaming to {UDP_IMAGE_STREAM_IP}:{UDP_OVERVIEW_STREAM_PORT}", flush=True)
    print("==========================================\n", flush=True)

    frame_counter = 0

    try:
        while simulation_app.is_running():
            # --- Drain Robot 1 UDP packets ---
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
                        set_psm_arms_visibility(new_mode)
                        set_render_product_active(endo_rp_r1, single_arm)
                        set_render_product_active(endo_rp_r2, not single_arm)
                except Exception as e:
                    resp = {"status": "error", "message": str(e)}
                sock_r1.sendto(json.dumps(resp).encode("utf-8"), addr)

            # --- Drain Robot 2 UDP packets (routed to r1 in single-arm mode) ---
            ibvs_target = r1 if single_arm else r2
            active_T_ee_cam = T_ee_cam_r1 if single_arm else T_ee_cam_r2
            while True:
                try:
                    msg, addr = sock_r2.recvfrom(65535)
                except BlockingIOError:
                    break
                try:
                    resp = process_robot2_command(ibvs_target, active_T_ee_cam, json.loads(msg.decode("utf-8")))
                except Exception as e:
                    resp = {"status": "error", "message": str(e)}
                sock_r2.sendto(json.dumps(resp).encode("utf-8"), addr)

            # --- Step 60 Hz controllers & PhysX ---
            r1.step_control()
            if not single_arm:
                r2.step_control()
            scene.write_data_to_sim()
            sim.step()
            scene.update(SIM_DT)

            # --- Stream Both Cameras at 30 Hz (every 2nd tick) ---
            frame_counter += 1
            if frame_counter % 2 == 0:
                active_endo = endoscope_annotator_r1 if single_arm else endoscope_annotator_r2
                stream_camera_frame(active_endo, img_sock, UDP_IMAGE_STREAM_PORT)
                stream_camera_frame(overview_annotator, img_sock, UDP_OVERVIEW_STREAM_PORT)

    except KeyboardInterrupt:
        print("[PSM SERVER] Interrupted by user.", flush=True)
    finally:
        sock_r1.close()
        sock_r2.close()
        img_sock.close()
        print("[PSM SERVER] All UDP sockets closed.", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
