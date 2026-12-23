#!/usr/bin/env python3
"""
2-Arm Interactive Laparoscopic Liver Retraction + Physical-Tip Camera Server (Isaac Sim 6.2.0 / Newton).

Active 2-arm setup:
  - Arm 0 (PSM_left): Interactive instrument arm (W/S/A/D/Q/E, U/O/I/K/J/L, F/V grip, R reset)
    for live liver retraction inside the abdominal cavity. Also supports `MOVE_TOOL_DELTA` on UDP 5012.
  - Arm 1 (PSM_right): Hidden and parked out of the scene so only 2 arms exist.
  - Arm 2 (PSM_hook -> Laparoscope): Center-front Camera PSM with `/World/LiverEndoscopeCam`
    mounted directly AT Arm 2 physical tip (zero lever-arm offset) and distal wrist joints
    held straight (q[3:6] = 0) so all motion pivots purely around the mechanical RCM [0, 0, 0].
"""

import argparse
import json
import math
import os
import socket
import sys
import time

for p in ("/workspace/arena", "/workspace/common", "/workspace/third_party/IsaacLab-Arena-67f5b19"):
    if p not in sys.path:
        sys.path.insert(0, p)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="2-Arm Interactive Liver Retraction + Physical-Tip Camera Server")
parser.add_argument("--arms", type=str, choices=["single", "double"], default="double")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
if not getattr(args_cli, "visualizer", None):
    args_cli.visualizer = ["kit"]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path = [p for p in sys.path if "pip_prebundle" not in p]

import carb.settings
import cv2
import gymnasium as gym
import numpy as np
import omni.replicator.core as rep
import omni.usd
import torch
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms
from pxr import Gf, Usd, UsdGeom, UsdLux

from i4h_arena.devices.three_psm_keyboard import ThreePSMKeyboard, ThreePSMKeyboardCfg
from i4h_arena.envcfg.three_psm_chole import ThreePSMBuilder, make_environment
from i4h_arena.scenes.base import arena_builder_cfg
from i4h_common.paths import numerical_source

os.environ.setdefault("I4H_DATA", str(numerical_source() / "data"))

UDP_IP = "0.0.0.0"
UDP_PORT_ROBOT1 = 5012
UDP_PORT_ROBOT2 = 5013
UDP_IMAGE_STREAM_IP = "127.0.0.1"
UDP_IMAGE_STREAM_PORT = 5014
UDP_OVERVIEW_STREAM_PORT = 5015
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FOCAL_MM = 14.0
JPEG_QUALITY = 80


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


def get_robot_ee_world_matrix(robot, ee_idx: int) -> np.ndarray:
    pos_w = robot.data.body_pos_w.torch[0, ee_idx].detach().cpu().numpy().astype(float)
    quat_w = robot.data.body_quat_w.torch[0, ee_idx].detach().cpu().numpy().astype(float)
    R_w = matrix_from_quat(torch.tensor(quat_w).unsqueeze(0))[0].numpy().astype(float)
    T = np.eye(4, dtype=float)
    T[:3, :3] = R_w
    T[:3, 3] = pos_w
    return T


def create_endoscope_camera(robot, ee_idx: int, cam_path: str, target_world: np.ndarray):
    """Define /World/LiverEndoscopeCam directly AT Arm 2 physical tip (zero translation offset)."""
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(cam_path).IsValid():
        stage.RemovePrim(cam_path)

    T_world_ee = get_robot_ee_world_matrix(robot, ee_idx)
    front_target = np.asarray(target_world, dtype=float)
    fwd_dir = front_target - T_world_ee[:3, 3]
    fwd_dir /= max(float(np.linalg.norm(fwd_dir)), 1e-8)
    # Place camera at the very distal tip (+4 cm along optical/shaft axis past cylinder end)
    eye_world = T_world_ee[:3, 3] + fwd_dir * 0.04
    view_mat = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(*eye_world.tolist()),
        Gf.Vec3d(*front_target.tolist()),
        Gf.Vec3d(0.0, 0.0, 1.0),
    )
    T_world_cam = np.array(view_mat.GetInverse(), dtype=float).T
    T_ee_cam = np.linalg.inv(T_world_ee) @ T_world_cam

    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr(CAM_FOCAL_MM)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.002, 10.0))
    xform = UsdGeom.Xformable(cam)
    xform.ClearXformOpOrder()
    xform_op = xform.AddTransformOp()
    xform_op.Set(Gf.Matrix4d(*T_world_cam.T.ravel().tolist()))

    light = UsdLux.SphereLight.Define(stage, f"{cam_path}/Headlamp")
    light.CreateIntensityAttr(5000.0)
    light.CreateExposureAttr(2.0)
    light.CreateRadiusAttr(0.01)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.95))

    print(
        f"[LIVER SERVER] Created Physical-Tip Endoscope Camera at {cam_path} "
        f"eye={np.round(eye_world, 3)} aimed at {np.round(target_world, 3)}",
        flush=True,
    )
    return T_ee_cam, xform_op


def create_cavity_overview_camera(cam_path: str):
    """Create a fixed intra-abdominal overview camera using show_anatomy cavity coordinates."""
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(cam_path).IsValid():
        stage.RemovePrim(cam_path)
    eye = np.array([-0.00666, -0.26302, 0.26616], dtype=float)
    target = np.array([-0.01741, 0.0, 0.24961], dtype=float)
    view_mat = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(*eye.tolist()),
        Gf.Vec3d(*target.tolist()),
        Gf.Vec3d(0.0, 0.0, 1.0),
    )
    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.002, 10.0))
    xform = UsdGeom.Xformable(cam)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(view_mat.GetInverse())

    light = UsdLux.SphereLight.Define(stage, f"{cam_path}/CavityLight")
    light.CreateIntensityAttr(5000.0)
    light.CreateExposureAttr(2.0)
    light.CreateRadiusAttr(0.01)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.95))
    print(f"[LIVER SERVER] Created Cavity Overview Camera + Light at {cam_path}", flush=True)


def hide_unused_arm_and_hook_tip(stage):
    """Hide Arm 1 (PSM_right), procedural tool meshes, and Arm 2 distal wrist so lens is unobstructed."""
    for prim_path in ("/World/envs/env_0/PSM_right",):
        prim = stage.GetPrimAtPath(prim_path)
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()
            print(f"[LIVER SERVER] Hidden unused arm prim: {prim_path}", flush=True)

    distal_links = (
        "/psm_tool_roll_link",
        "/psm_tool_yaw_link",
        "/psm_tool_pitch_link",
        "/psm_tool_tip_link",
        "/psm_tool_gripper1_link",
        "/psm_tool_gripper2_link",
    )
    for prim in stage.Traverse():
        pstr = str(prim.GetPath())
        if "/tools/right/" in pstr or "/tools/hook/" in pstr:
            if prim.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(prim).MakeInvisible()
        elif "/PSM_hook/" in pstr and any(pstr.endswith(lnk) or f"{lnk}/" in pstr for lnk in distal_links):
            if prim.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(prim).MakeInvisible()


def setup_camera_annotator(cam_path: str, port: int, label: str):
    rp = rep.create.render_product(cam_path, (CAM_WIDTH, CAM_HEIGHT))
    annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    annotator.attach([rp])
    print(f"[LIVER SERVER] {label} RGB Streamer attached ({CAM_WIDTH}x{CAM_HEIGHT} -> UDP {port})", flush=True)
    return annotator, rp


def stream_camera_frame(annotator, img_sock, port: int):
    data = annotator.get_data()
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


ORGAN_PART_MAP = {
    "liver": "Liver",
    "gallbladder": "Gallbladder",
    "fat": "Fat",
    "cystic_duct": "Cystic Duct",
    "duct": "Cystic Duct",
    "cystic_artery": "Cystic Artery",
    "artery": "Cystic Artery",
    "ligament": "Liver Ligament",
    "gi": "Gastrointestinal Tract",
    "intestine": "Gastrointestinal Tract",
    "colon": "Gastrointestinal Tract",
    "stomach": "Gastrointestinal Tract",
    "hepatic_vein": "Hepatic Vein",
    "vein": "Hepatic Vein",
}


def _map_organ_name(part_name: str):
    key = part_name.lower()
    if key in ORGAN_PART_MAP:
        return ORGAN_PART_MAP[key]
    for k, v in ORGAN_PART_MAP.items():
        if k in key:
            return v
    return None


def get_gt_scene(gym_env, T_world_cam: np.ndarray) -> dict:
    """Project deformed liver/gallbladder/fat meshes and Arm 0 tip into LiverEndoscopeCam."""
    fx = CAM_WIDTH * CAM_FOCAL_MM / 20.955
    fy = fx
    cx, cy = CAM_WIDTH * 0.5, CAM_HEIGHT * 0.5

    T_opt_world = np.diag([1.0, -1.0, -1.0, 1.0]) @ np.linalg.inv(T_world_cam)
    R_ow = T_opt_world[:3, :3]
    t_ow = T_opt_world[:3, 3]

    tip_w = gym_env.robots[0].data.body_pos_w.torch[0, gym_env.ee_ids[0]].detach().cpu().numpy().astype(float)
    tip_c = R_ow @ tip_w + t_ow
    tip_z = float(tip_c[2])
    if tip_z > 0.005:
        tu = float(fx * (tip_c[0] / tip_z) + cx)
        tv = float(fy * (tip_c[1] / tip_z) + cy)
        tool_in_fov = (0.0 <= tu < CAM_WIDTH) and (0.0 <= tv < CAM_HEIGHT)
    else:
        tu, tv, tool_in_fov = cx, cy, False

    R_rot = gym_env.rotation.detach().cpu().numpy().astype(float)
    t_trans = (gym_env.translation + gym_env.scene.env_origins[0]).detach().cpu().numpy().astype(float)
    scene_i4h = gym_env.i4h.scene

    organs = []
    for body in scene_i4h.bodies:
        if body.tet is None:
            continue
        for part_name in body.parts.keys():
            cls_name = _map_organ_name(part_name)
            if cls_name is None:
                continue
            pts_wp = scene_i4h.part_view(scene_i4h.q, body, part_name)[0]
            pts_local = pts_wp.numpy().astype(float)
            if pts_local.shape[0] == 0:
                continue
            pts_w = pts_local @ R_rot.T + t_trans
            pts_c = pts_w @ R_ow.T + t_ow
            dists_3d = np.linalg.norm(pts_w - tip_w[None, :], axis=1)
            min_idx = int(np.argmin(dists_3d))
            min_dist_m = float(dists_3d[min_idx])
            nearest_z_m = float(pts_c[min_idx, 2])
            valid = pts_c[:, 2] > 0.008
            if not np.any(valid):
                continue
            pts_v = pts_c[valid]
            us = fx * (pts_v[:, 0] / pts_v[:, 2]) + cx
            vs = fy * (pts_v[:, 1] / pts_v[:, 2]) + cy
            in_frame = (us >= -20) & (us < CAM_WIDTH + 20) & (vs >= -20) & (vs < CAM_HEIGHT + 20)
            if int(np.sum(in_frame)) < 6:
                continue
            uv = np.stack(
                [np.clip(us[in_frame], 0, CAM_WIDTH - 1), np.clip(vs[in_frame], 0, CAM_HEIGHT - 1)],
                axis=1,
            ).astype(np.int32)
            hull = cv2.convexHull(uv).reshape(-1, 2)
            if hull.shape[0] < 3:
                continue
            organs.append({
                "name": cls_name,
                "hull": hull.tolist(),
                "z_m": float(np.median(pts_v[in_frame, 2])),
                "min_dist_m": min_dist_m,
                "nearest_z_m": nearest_z_m,
            })

    return {
        "status": "ok",
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "tool": {
            "class": "Grasper",
            "tip_px": [tu, tv],
            "depth_m": max(tip_z, 0.02),
            "in_fov": bool(tool_in_fov),
        },
        "organs": organs,
    }


class CameraPSMController:
    """Manages Camera PSM (Arm 2) 3-DOF RCM joint targets and IBVS state extraction."""

    def __init__(self, env, arm_idx: int = 2):
        self.env = env
        self.arm_idx = arm_idx
        self.robot = env.robots[arm_idx]
        self.ee_idx = env.ee_ids[arm_idx]
        self.joint_ids = env.joint_ids[arm_idx]
        self.device = env.device

        limits = self.robot.data.soft_joint_pos_limits.torch[0, self.joint_ids].detach().cpu().numpy()
        self.joint_limits = limits.astype(float)
        q_init = self.get_arm_joints()
        # Keep distal wrist joints straight (0.0) and start at 0.11m so PullBack has 5.4cm headroom
        q_init[2] = 0.11
        q_init[3:6] = 0.0
        self.home_joints = q_init.copy()
        self.current_commanded_joints = self.home_joints.copy()
        self.interp_start_joints = self.home_joints.copy()
        self.interp_target_joints = self.home_joints.copy()
        self.interp_start_time = time.monotonic()
        self.interp_duration = 0.05
        self.use_smoothstep = False

    def get_arm_joints(self) -> np.ndarray:
        return self.robot.data.joint_pos.torch[0, self.joint_ids].detach().cpu().numpy().astype(float)

    def clamp_joints(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)[:6].copy()
        q[3:6] = 0.0  # lock distal wrist joints for pure mechanical RCM
        return np.clip(q, self.joint_limits[:, 0], self.joint_limits[:, 1])

    def schedule_joint_trajectory(self, target_joints: np.ndarray, duration_sec: float, smoothstep=False):
        self.interp_start_joints = self.current_commanded_joints.copy()
        self.interp_target_joints = self.clamp_joints(target_joints).copy()
        self.interp_start_time = time.monotonic()
        self.interp_duration = max(0.001, float(duration_sec))
        self.use_smoothstep = smoothstep

    def compute_target_tensor(self) -> torch.Tensor:
        elapsed = time.monotonic() - self.interp_start_time
        alpha = min(1.0, max(0.0, elapsed / self.interp_duration))
        if self.use_smoothstep:
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        self.current_commanded_joints = (
            (1.0 - alpha) * self.interp_start_joints + alpha * self.interp_target_joints
        )
        q_des = self.clamp_joints(self.current_commanded_joints)
        return torch.tensor(q_des, dtype=torch.float32, device=self.device).unsqueeze(0)

    def get_ibvs_state(self, T_ee_cam: np.ndarray) -> dict:
        q_meas = self.get_arm_joints()
        root_pos_w = self.robot.data.root_pos_w.torch[:, :3]
        root_quat_w = self.robot.data.root_quat_w.torch
        ee_pos_w = self.robot.data.body_pos_w.torch[:, self.ee_idx]
        ee_quat_w = self.robot.data.body_quat_w.torch[:, self.ee_idx]
        ee_pos_b_t, ee_quat_b_t = subtract_frame_transforms(root_pos_w, root_quat_w, ee_pos_w, ee_quat_w)

        P_ee_curr = ee_pos_b_t[0].detach().cpu().numpy().astype(float)
        R_base_ee = matrix_from_quat(ee_quat_b_t)[0].detach().cpu().numpy().astype(float)

        T_base_ee = np.eye(4, dtype=float)
        T_base_ee[:3, :3] = R_base_ee
        T_base_ee[:3, 3] = P_ee_curr

        T_base_cam = T_base_ee @ T_ee_cam
        P_cam_curr = T_base_cam[:3, 3]
        R_cam_to_base = T_base_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        shaft_axis_base = R_base_ee @ np.array([0.0, 0.0, 1.0], dtype=float)

        jac_w = self.robot.data.body_link_jacobian_w.torch[
            :, self.ee_idx - int(self.robot.is_fixed_base), :, self.joint_ids
        ]
        R_world_base = matrix_from_quat(root_quat_w)
        R_base_world = R_world_base.transpose(1, 2)
        jac_b = jac_w.clone()
        jac_b[:, :3, :] = torch.bmm(R_base_world, jac_w[:, :3, :])
        jac_b[:, 3:, :] = torch.bmm(R_base_world, jac_w[:, 3:, :])
        J_base = jac_b[0].detach().cpu().numpy().astype(float)

        return {
            "status": "ok",
            "current_joints": q_meas.tolist(),
            "P_ee_curr": P_ee_curr.tolist(),
            "P_cam_curr": P_cam_curr.tolist(),
            "R_cam_to_base": R_cam_to_base.tolist(),
            "jacobian": J_base.tolist(),
            "shaft_axis_base": shaft_axis_base.tolist(),
            "rcm_point_base": [0.0, 0.0, 0.0],
        }


def main():
    # 1. Override AXES[2] to horizontal front-center laparoscope port BEFORE make_environment()
    import i4h_isaaclab.three_psm.config as three_psm_cfg
    import i4h_isaaclab.three_psm.env as three_psm_env

    axis_cam = np.array([0.0408, -0.9972, 0.0627], dtype=np.float32)
    axis_cam /= np.linalg.norm(axis_cam)
    three_psm_cfg.AXES[2] = axis_cam
    three_psm_env.AXES[2] = axis_cam

    builder_cfg = arena_builder_cfg(
        argparse.Namespace(
            presets="newton",
            solve_relations=False,
            viz="kit",
            headless=args_cli.headless,
            enable_cameras=True,
            device=args_cli.device,
        )
    )
    arena_env = make_environment()
    builder = ThreePSMBuilder(arena_env, builder_cfg)
    cfg, kwargs = builder.build_env_cfg()
    # Pull Arm 2 (PSM_hook) port backward by +0.10m along axis_cam (pairs with q[2]=0.11 for PullBack headroom)
    cfg.scene.hook.init_state.pos = tuple(
        (np.asarray(cfg.scene.hook.init_state.pos, dtype=float) + axis_cam * 0.10).tolist()
    )
    gym_id, cfg, _ = builder.build_registered(env_cfg=cfg, env_kwargs=kwargs)

    gym_env = gym.make(gym_id, cfg=cfg).unwrapped
    gym_env.reset()
    carb.settings.get_settings().set("/rtx/useViewLightingMode", False)

    # Hide unused Arm 1 (PSM_right) and hook tip mesh so only 2 arms exist
    hide_unused_arm_and_hook_tip(gym_env.sim.stage)

    # Interactive keyboard locked to Arm 0 (Left Grasper)
    kb = ThreePSMKeyboard(ThreePSMKeyboardCfg(sim_device=gym_env.device))
    kb.add_callback("R", lambda: gym_env.reset())

    # Override apply_tools: Arm 1 parked, Arm 2 driven by CameraPSMController
    cam_ctrl = CameraPSMController(gym_env, arm_idx=2)
    parked_r1 = torch.tensor(
        [[0.5, -0.5, 0.056, 0.0, 0.0, 0.0]], dtype=torch.float32, device=gym_env.device
    )
    orig_apply_tools = gym_env.apply_tools

    def apply_tools_with_cam_override():
        orig_apply_tools()
        gym_env.robots[1].actuators.target_command.set_position_index(value=parked_r1, joint_ids=gym_env.joint_ids[1])
        q_cam = cam_ctrl.compute_target_tensor()
        gym_env.robots[2].actuators.target_command.set_position_index(value=q_cam, joint_ids=gym_env.joint_ids[2])

    gym_env.apply_tools = apply_tools_with_cam_override

    # Settle Arm 2 with straight wrist (q[3:6]=0) & park Arm 1 before attaching camera
    for _ in range(15):
        gym_env.step(torch.zeros((1, 24), device=gym_env.device))

    # Attach Physical-Tip Endoscope Camera directly AT Arm 2's EE aimed at Liver, Gallbladder & Left Grasper
    liver_target = np.array([-0.035, 0.0, 0.260], dtype=float)
    r2_cam_prim = "/World/LiverEndoscopeCam"
    overview_cam_prim = "/World/CavityOverviewCam"

    T_ee_cam, endo_xform_op = create_endoscope_camera(gym_env.robots[2], gym_env.ee_ids[2], r2_cam_prim, liver_target)
    T_world_cam_now = get_robot_ee_world_matrix(gym_env.robots[2], gym_env.ee_ids[2]) @ T_ee_cam
    create_cavity_overview_camera(overview_cam_prim)

    simulation_app.update()
    endo_annotator, _ = setup_camera_annotator(r2_cam_prim, UDP_IMAGE_STREAM_PORT, "Liver Endoscope")
    overview_annotator, _ = setup_camera_annotator(overview_cam_prim, UDP_OVERVIEW_STREAM_PORT, "Cavity Overview")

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

    print("\n==========================================", flush=True)
    print("[LIVER SERVER] 2-Arm Interactive Liver Retraction + Physical-Tip Camera Ready", flush=True)
    print("[LIVER SERVER] Arm 0 (Left Grasper): W/S/A/D/Q/E move, U/O/I/K/J/L rotate, F/V grip, R reset", flush=True)
    print("[LIVER SERVER] Arm 2 (Laparoscope): UDP 5013 IBVS + Mechanical RCM [0,0,0]", flush=True)
    print("==========================================\n", flush=True)

    try:
        while simulation_app.is_running():
            # Drain R1 UDP (Arm 0 Left Grasper status & programmatic MOVE_TOOL_DELTA)
            while True:
                try:
                    msg, addr = sock_r1.recvfrom(65535)
                except BlockingIOError:
                    break
                try:
                    data = json.loads(msg.decode("utf-8"))
                    cmd = data.get("command")
                    if cmd == "PING":
                        resp = {"status": "connected", "message": "Liver Retraction Arm 0 Ready"}
                    elif cmd == "GET_ANCHOR":
                        pos_w = gym_env.robots[0].data.body_pos_w.torch[0, gym_env.ee_ids[0]].detach().cpu().numpy()
                        quat_w = gym_env.robots[0].data.body_quat_w.torch[0, gym_env.ee_ids[0]].detach().cpu().numpy()
                        R_ee = matrix_from_quat(torch.tensor(quat_w).unsqueeze(0))[0].numpy()
                        r, p_, y = euler_from_matrix(R_ee)
                        resp = {
                            "status": "ok",
                            "hand_position": pos_w.tolist(),
                            "rob_roll": float(r),
                            "rob_pitch": float(p_),
                            "rob_yaw": float(y),
                            "actual_tip": pos_w.tolist(),
                        }
                    elif cmd == "MOVE_TOOL_DELTA":
                        delta = np.asarray(data.get("delta", [0.0, 0.0, 0.0]), dtype=float)[:3]
                        gym_env.target_tcp[0, 0] = (
                            gym_env.target_tcp[0, 0] + torch.tensor(delta, dtype=torch.float32, device=gym_env.device)
                        ).clamp(gym_env.home_tcp[0, 0] - 0.18, gym_env.home_tcp[0, 0] + 0.18)
                        resp = {"status": "accepted", "target_tcp": gym_env.target_tcp[0, 0].detach().cpu().numpy().tolist()}
                    elif cmd == "HOME":
                        gym_env.reset()
                        cam_ctrl.schedule_joint_trajectory(cam_ctrl.home_joints, 0.5, smoothstep=True)
                        resp = {"status": "ok"}
                    elif cmd == "STOP":
                        resp = {"status": "ok"}
                    else:
                        resp = {"status": "error", "message": f"Unsupported R1 cmd: {cmd}"}
                except Exception as e:
                    resp = {"status": "error", "message": str(e)}
                sock_r1.sendto(json.dumps(resp).encode("utf-8"), addr)

            # Drain R2 UDP (Arm 2 Camera PSM IBVS)
            while True:
                try:
                    msg, addr = sock_r2.recvfrom(65535)
                except BlockingIOError:
                    break
                try:
                    data = json.loads(msg.decode("utf-8"))
                    cmd = data.get("command")
                    if cmd == "PING":
                        resp = {"status": "connected", "message": "Liver Retraction Camera PSM (Arm 2) Ready"}
                    elif cmd == "GET_IBVS_STATE":
                        resp = cam_ctrl.get_ibvs_state(T_ee_cam)
                    elif cmd == "GET_GT_SCENE":
                        resp = get_gt_scene(gym_env, T_world_cam_now)
                    elif cmd == "STEP_JOINTS":
                        joints = np.asarray(data.get("joint_positions"), dtype=float)[:6]
                        dt = float(data.get("dt", 0.05))
                        clamped = cam_ctrl.clamp_joints(joints)
                        cam_ctrl.schedule_joint_trajectory(clamped, dt, smoothstep=False)
                        resp = {"status": "accepted", "joints": clamped.tolist()}
                    elif cmd == "STOP":
                        measured = cam_ctrl.get_arm_joints()
                        cam_ctrl.current_commanded_joints = measured.copy()
                        cam_ctrl.schedule_joint_trajectory(measured, 0.02, smoothstep=False)
                        resp = {"status": "stopped"}
                    elif cmd == "HOME":
                        dur = float(data.get("duration", 1.5))
                        cam_ctrl.schedule_joint_trajectory(cam_ctrl.home_joints, dur, smoothstep=True)
                        resp = {"status": "ok", "message": "Camera PSM moving to HOME"}
                    else:
                        resp = {"status": "error", "message": f"Unknown R2 cmd: {cmd}"}
                except Exception as e:
                    resp = {"status": "error", "message": str(e)}
                sock_r2.sendto(json.dumps(resp).encode("utf-8"), addr)

            # Force Arm 0 only for interactive keyboard; zero out Arm 1 (parked) and Arm 2 (camera)
            kb.selected = 0
            action = kb.advance().unsqueeze(0)
            action_reshaped = action.view(1, 3, 8)
            action_reshaped[:, 1, :] = 0.0
            action_reshaped[:, 2, :] = 0.0
            gym_env.step(action_reshaped.view(1, 24))

            T_world_cam_now = get_robot_ee_world_matrix(gym_env.robots[2], gym_env.ee_ids[2]) @ T_ee_cam
            endo_xform_op.Set(Gf.Matrix4d(*T_world_cam_now.T.ravel().tolist()))

            simulation_app.update()
            stream_camera_frame(endo_annotator, img_sock, UDP_IMAGE_STREAM_PORT)
            stream_camera_frame(overview_annotator, img_sock, UDP_OVERVIEW_STREAM_PORT)
    except KeyboardInterrupt:
        pass
    finally:
        kb.close()
        gym_env.close()
        sock_r1.close()
        sock_r2.close()
        img_sock.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
EOF