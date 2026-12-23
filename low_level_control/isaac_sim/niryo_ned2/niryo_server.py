import time
import math
import asyncio
import socket
import json
import numpy as np
import cv2

import omni.timeline
import omni.kit.app
import omni.usd
import omni.replicator.core as rep
from pxr import Usd, UsdGeom, Gf

from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot_motion.motion_generation import (
    LulaKinematicsSolver,
    ArticulationKinematicsSolver
)

# ============================================================
# CONFIGURATION
# ============================================================

URDF_PATH = "/root/Documents/niryo_robot_description/urdf/ned2/niryo_ned2.urdf"
LULA_CONFIG_PATH = "/root/Documents/niryo_ned2.yaml"
EE_FRAME = "hand_link"

# --- ROBOT 1: IMITATION (INSTRUMENT) ---
ROBOT1_PRIM_PATH = "/niryo_ned2/root_joint"
ROBOT1_HAND_PATH = "/niryo_ned2/hand_link"
ROBOT1_ROD_PATH  = "/niryo_ned2/hand_link/virtual_rod"
UDP_PORT_ROBOT1  = 5012
START_JOINTS_R1  = np.array([0.0, -0.5, 0.0, 0.0, -1.0, 0.0], dtype=float)

# --- ROBOT 2: VISUAL SERVOING (ENDOSCOPE + CAMERA) ---
ROBOT2_PRIM_PATH = "/niryo_ned2_01/root_joint"
ROBOT2_BASE_PATH = "/niryo_ned2_01/base_link"
ROBOT2_HAND_PATH = "/niryo_ned2_01/hand_link"
ROBOT2_ROD_PATH  = "/niryo_ned2_01/hand_link/endoscope_rod"
ROBOT2_CAM_PATH  = "/niryo_ned2_01/hand_link/endoscope_rod/endoscope_cam"
UDP_PORT_ROBOT2  = 5013
HOME_JOINTS_R2   = np.array([0.0, 0.2, -1.0, 0.0, 0.4, 0.0], dtype=float)

# --- FIXED OVERVIEW CAMERA (BOTH ROBOTS) ---
OVERVIEW_CAM_PATH        = "/World/OverviewCam"
UDP_OVERVIEW_STREAM_PORT = 5015

# --- CAMERA STREAM CONFIG ---
CAM_ROLL_DEG          = 90.0
CAM_WIDTH             = 640
CAM_HEIGHT            = 480
UDP_IMAGE_STREAM_IP   = "127.0.0.1"
UDP_IMAGE_STREAM_PORT = 5014
JPEG_QUALITY          = 80  # Keeps 640x480 packet well under 60KB UDP limit

ROD_LENGTH = 0.10
ROD_RADIUS = 0.004

UDP_IP = "0.0.0.0"

JOINT_LIMITS = np.array([
    [-2.9998719,  2.9998719],
    [-1.8325957,  0.6101671],
    [-1.3400638,  1.4922565],
    [-2.0900318,  2.0900318],
    [-1.9200367,  1.9228292],
    [-2.5300293,  2.5300293]
], dtype=float)


# ============================================================
# SCENE GEOMETRY: RODS, ENDOSCOPE CAM & OVERVIEW CAM
# ============================================================

def create_instrument_rod(rod_path, color_rgb=(0.1, 0.4, 0.9)):
    stage = omni.usd.get_context().get_stage()
    existing = stage.GetPrimAtPath(rod_path)
    if existing.IsValid():
        stage.RemovePrim(rod_path)

    rod = UsdGeom.Cylinder.Define(stage, rod_path)
    rod.CreateRadiusAttr(ROD_RADIUS)
    rod.CreateHeightAttr(ROD_LENGTH)
    rod.CreateAxisAttr(UsdGeom.Tokens.z)

    xform = UsdGeom.Xformable(rod)
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, ROD_LENGTH / 2.0))
    rod.GetDisplayColorAttr().Set([Gf.Vec3f(*color_rgb)])
    print(f"[SERVER] Created 10cm rod at {rod_path}")


def create_endoscope_camera_on_rod(rod_path, cam_path):
    stage = omni.usd.get_context().get_stage()

    # Clean up any leftover duplicate virtual_rod under Robot 2's hand_link
    leftover_rod = stage.GetPrimAtPath("/niryo_ned2_01/hand_link/virtual_rod")
    if leftover_rod.IsValid():
        stage.RemovePrim("/niryo_ned2_01/hand_link/virtual_rod")
        print("[SERVER] Removed duplicate /niryo_ned2_01/hand_link/virtual_rod")

    existing_cam = stage.GetPrimAtPath(cam_path)
    if existing_cam.IsValid():
        stage.RemovePrim(cam_path)

    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))

    xform = UsdGeom.Xformable(cam)
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, ROD_LENGTH / 2.0))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(180.0, 0.0, CAM_ROLL_DEG))
    print(f"[SERVER] Attached Upright Endoscope Camera at: {cam_path} (Z-Roll={CAM_ROLL_DEG} deg)")


def ensure_overview_camera(cam_path, r1_pos, r2_pos):
    """
    Creates /World/OverviewCam automatically aimed at the midpoint of both robots
    if it does not already exist. Move/rotate it in the viewport to customize.
    """
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(cam_path).IsValid():
        print(f"[SERVER] Using existing Overview Camera at: {cam_path}")
        return

    mid = 0.5 * (np.asarray(r1_pos, dtype=float) + np.asarray(r2_pos, dtype=float))
    target = Gf.Vec3d(float(mid[0]), float(mid[1]), float(mid[2]) + 0.22)

    # Place camera back and above the midpoint so both arms fit comfortably in frame
    eye = Gf.Vec3d(float(mid[0]), float(mid[1]) - 1.15, float(mid[2]) + 0.75)
    up = Gf.Vec3d(0.0, 0.0, 1.0)

    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr(20.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 20.0))

    view_mat = Gf.Matrix4d().SetLookAt(eye, target, up)
    cam_to_world = view_mat.GetInverse()

    xform = UsdGeom.Xformable(cam)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(cam_to_world)
    print(f"[SERVER] Created Overview Camera at {cam_path} looking at {np.round(mid, 3)}")


def setup_camera_annotator(cam_path, port, label, width=CAM_WIDTH, height=CAM_HEIGHT):
    """
    Creates an offscreen Replicator RenderProduct and RGB Annotator attached to
    a camera prim so frames stream over UDP regardless of active viewport selection.
    """
    render_product = rep.create.render_product(cam_path, (width, height))
    rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_annotator.attach([render_product])
    print(f"[SERVER] {label} RGB Streamer attached ({width}x{height} -> UDP {port})")
    return rgb_annotator


def stream_camera_frame(rgb_annotator, img_sock, port):
    """Grabs the latest RGBA buffer from an annotator, encodes JPEG, and sends over UDP."""
    data = rgb_annotator.get_data()
    if data is None or len(data) == 0:
        return

    frame_rgba = np.asarray(data, dtype=np.uint8)
    if frame_rgba.ndim != 3 or frame_rgba.shape[2] < 3:
        return

    frame_bgr = cv2.cvtColor(frame_rgba[:, :, :3], cv2.COLOR_RGB2BGR)

    ok, encoded = cv2.imencode(
        ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if not ok:
        return

    jpg_bytes = encoded.tobytes()
    if len(jpg_bytes) < 65000:
        try:
            img_sock.sendto(jpg_bytes, (UDP_IMAGE_STREAM_IP, port))
        except BlockingIOError:
            pass


def get_rod_tip_world(rod_path):
    stage = omni.usd.get_context().get_stage()
    rod_prim = stage.GetPrimAtPath(rod_path)
    if not rod_prim.IsValid():
        raise RuntimeError(f"Rod not found at {rod_path}")

    rod_tf = UsdGeom.Xformable(rod_prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    tip_world = rod_tf.Transform(Gf.Vec3d(0.0, 0.0, ROD_LENGTH / 2.0))
    return np.array([tip_world[0], tip_world[1], tip_world[2]], dtype=float)


def get_prim_world_matrix(prim_path):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found at {prim_path}")
    gf_mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    return np.array(gf_mat, dtype=float).T


# ============================================================
# ROBOT CONTROLLER STATE CLASS
# ============================================================

class RobotInstance:
    def __init__(self, name, prim_path, home_joints):
        self.name = name
        self.prim_path = prim_path
        self.home_joints = np.asarray(home_joints, dtype=float)

        self.robot = SingleArticulation(prim_path=prim_path, name=name)
        self.robot.initialize()

        self.ik_solver = LulaKinematicsSolver(
            robot_description_path=LULA_CONFIG_PATH,
            urdf_path=URDF_PATH
        )
        base_pos, base_ori = self.robot.get_world_pose()
        self.ik_solver.set_robot_base_pose(base_pos, base_ori)

        self.kinematics_solver = ArticulationKinematicsSolver(
            self.robot, self.ik_solver, EE_FRAME
        )

        measured = np.asarray(self.robot.get_joint_positions(), dtype=float)[:6]
        self.current_commanded_joints = measured.copy()
        self.interp_start_joints = measured.copy()
        self.interp_target_joints = self.home_joints.copy()
        self.interp_start_time = time.monotonic()
        self.interp_duration = 1.50
        self.use_smoothstep = True

    def schedule_trajectory(self, target_joints, duration_sec, smoothstep=True):
        self.interp_start_joints = self.current_commanded_joints.copy()
        self.interp_target_joints = np.asarray(target_joints, dtype=float)[:6].copy()
        self.interp_start_time = time.monotonic()
        self.interp_duration = max(0.001, float(duration_sec))
        self.use_smoothstep = smoothstep

    def step_physics(self):
        if self.interp_target_joints is not None:
            elapsed = time.monotonic() - self.interp_start_time
            alpha = min(1.0, max(0.0, elapsed / self.interp_duration))
            if self.use_smoothstep:
                alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            self.current_commanded_joints = (
                (1.0 - alpha) * self.interp_start_joints
                + alpha * self.interp_target_joints
            )
            self.robot.apply_action(
                ArticulationAction(joint_positions=self.current_commanded_joints)
            )


def euler_from_matrix(R):
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


def within_joint_limits(joints, tolerance=1e-4):
    joints = np.asarray(joints, dtype=float)
    if joints.shape != (6,) or not np.all(np.isfinite(joints)):
        return False
    return bool(
        np.all(joints >= JOINT_LIMITS[:, 0] - tolerance)
        and np.all(joints <= JOINT_LIMITS[:, 1] + tolerance)
    )


def compute_geometric_jacobian_base_frame(r2: RobotInstance, q_current):
    r2.ik_solver.set_robot_base_pose(
        np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])
    )

    q0 = np.asarray(q_current, dtype=float)[:6]
    pos0, R0 = r2.ik_solver.compute_forward_kinematics(EE_FRAME, q0)
    R0 = np.asarray(R0, dtype=float)

    J = np.zeros((6, 6), dtype=float)
    eps = 1e-5

    for i in range(6):
        dq = np.zeros(6, dtype=float)
        dq[i] = eps
        pos_p, R_p = r2.ik_solver.compute_forward_kinematics(EE_FRAME, q0 + dq)
        pos_m, R_m = r2.ik_solver.compute_forward_kinematics(EE_FRAME, q0 - dq)

        J[:3, i] = (np.asarray(pos_p) - np.asarray(pos_m)) / (2.0 * eps)

        dR = (np.asarray(R_p) - np.asarray(R_m)) / (2.0 * eps)
        S = dR @ R0.T
        J[3, i] = 0.5 * (S[2, 1] - S[1, 2])
        J[4, i] = 0.5 * (S[0, 2] - S[2, 0])
        J[5, i] = 0.5 * (S[1, 0] - S[0, 1])

    base_pos, base_ori = r2.robot.get_world_pose()
    r2.ik_solver.set_robot_base_pose(base_pos, base_ori)
    return J


# ============================================================
# ROBOT 1 (IMITATION) COMMAND PROCESSOR (PORT 5012)
# ============================================================

def process_robot1_command(r1: RobotInstance, data):
    cmd = data.get("command")

    if cmd == "PING":
        return {"status": "connected", "message": "Robot 1 (Imitation) Server Ready"}

    elif cmd == "GET_ANCHOR":
        base_pos, base_ori = r1.robot.get_world_pose()
        r1.ik_solver.set_robot_base_pose(base_pos, base_ori)
        hand_pos, rot_mat = r1.kinematics_solver.compute_end_effector_pose()
        rob_roll, rob_pitch, rob_yaw = euler_from_matrix(np.asarray(rot_mat, dtype=float))
        actual_tip = get_rod_tip_world(ROBOT1_ROD_PATH)
        return {
            "status": "ok",
            "hand_position": np.asarray(hand_pos, dtype=float).tolist(),
            "rob_roll": float(rob_roll),
            "rob_pitch": float(rob_pitch),
            "rob_yaw": float(rob_yaw),
            "actual_tip": actual_tip.tolist()
        }

    elif cmd == "MOVE_WRIST":
        target_hand_pos = np.asarray(data.get("hand_position"), dtype=float)
        target_quat = np.asarray(data.get("hand_orientation_wxyz"), dtype=float)
        duration = float(data.get("duration", 0.15))

        target_quat = target_quat / np.linalg.norm(target_quat)
        base_pos, base_ori = r1.robot.get_world_pose()
        r1.ik_solver.set_robot_base_pose(base_pos, base_ori)

        action, success = r1.kinematics_solver.compute_inverse_kinematics(
            target_position=target_hand_pos,
            target_orientation=target_quat
        )
        if not success or action is None or action.joint_positions is None:
            return {"status": "error", "message": "Lula IK did not find a solution"}

        joints = np.asarray(action.joint_positions, dtype=float)[:6]
        if not within_joint_limits(joints):
            return {"status": "error", "message": "IK solution exceeds Niryo joint limits"}

        r1.schedule_trajectory(joints, duration, smoothstep=True)
        return {"status": "accepted", "joints": joints.tolist()}

    elif cmd == "HOME":
        duration = float(data.get("duration", 1.5))
        r1.schedule_trajectory(r1.home_joints, duration, smoothstep=True)
        return {"status": "ok", "message": "Robot 1 moving to HOME"}

    elif cmd == "STOP":
        measured = np.asarray(r1.robot.get_joint_positions(), dtype=float)[:6]
        r1.schedule_trajectory(measured, 0.05, smoothstep=False)
        return {"status": "stopped"}

    return {"status": "error", "message": f"Unknown R1 command: {cmd}"}


# ============================================================
# ROBOT 2 (IBVS VISUAL SERVOING) COMMAND PROCESSOR (PORT 5013)
# ============================================================

def get_robot2_ibvs_state(r2: RobotInstance):
    q_meas = np.asarray(r2.robot.get_joint_positions(), dtype=float)[:6]

    T_world_base = get_prim_world_matrix(ROBOT2_BASE_PATH)
    T_base_world = np.linalg.inv(T_world_base)

    T_world_ee = get_prim_world_matrix(ROBOT2_HAND_PATH)
    T_base_ee = T_base_world @ T_world_ee
    P_ee_curr = T_base_ee[:3, 3]

    T_world_cam = get_prim_world_matrix(ROBOT2_CAM_PATH)
    T_base_cam = T_base_world @ T_world_cam

    P_cam_curr = T_base_cam[:3, 3]
    R_base_usd_cam = T_base_cam[:3, :3]

    R_usd_to_optical = np.diag([1.0, -1.0, -1.0])
    R_cam_to_base = R_base_usd_cam @ R_usd_to_optical

    J = compute_geometric_jacobian_base_frame(r2, q_meas)

    return {
        "status": "ok",
        "current_joints": q_meas.tolist(),
        "P_ee_curr": P_ee_curr.tolist(),
        "P_cam_curr": P_cam_curr.tolist(),
        "R_cam_to_base": R_cam_to_base.tolist(),
        "jacobian": J.tolist()
    }


def process_robot2_command(r2: RobotInstance, data):
    cmd = data.get("command")

    if cmd == "PING":
        return {"status": "connected", "message": "Robot 2 (IBVS Endoscope) Server Ready"}

    elif cmd == "GET_IBVS_STATE":
        return get_robot2_ibvs_state(r2)

    elif cmd == "STEP_JOINTS":
        joints = np.asarray(data.get("joint_positions"), dtype=float)[:6]
        dt = float(data.get("dt", 0.05))
        joints_clamped = np.clip(joints, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        r2.schedule_trajectory(joints_clamped, dt, smoothstep=False)
        return {"status": "accepted", "joints": joints_clamped.tolist()}

    elif cmd == "STOP":
        measured = np.asarray(r2.robot.get_joint_positions(), dtype=float)[:6]
        r2.current_commanded_joints = measured.copy()
        r2.schedule_trajectory(measured, 0.02, smoothstep=False)
        return {"status": "stopped"}

    elif cmd == "HOME":
        duration = float(data.get("duration", 1.5))
        r2.schedule_trajectory(r2.home_joints, duration, smoothstep=True)
        return {"status": "ok", "message": "Robot 2 moving to HOME"}

    return {"status": "error", "message": f"Unknown R2 command: {cmd}"}


# ============================================================
# MAIN 60Hz DUAL-ROBOT SERVER + 30Hz DUAL-CAMERA STREAMER LOOP
# ============================================================

async def dual_isaac_server():
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()

    if not timeline.is_playing():
        timeline.play()
        await app.next_update_async()

    # 1. Create Robot 1's blue surgical rod & Robot 2's green endoscope rod + upright tip camera
    create_instrument_rod(ROBOT1_ROD_PATH, color_rgb=(0.1, 0.4, 0.9))
    create_instrument_rod(ROBOT2_ROD_PATH, color_rgb=(0.1, 0.8, 0.3))
    create_endoscope_camera_on_rod(ROBOT2_ROD_PATH, ROBOT2_CAM_PATH)

    await app.next_update_async()

    # 2. Initialize both robots
    print("\n==========================================")
    print("INITIALIZING DUAL NIRYO NED2 SERVER")
    print("==========================================")
    r1 = RobotInstance("niryo_r1", ROBOT1_PRIM_PATH, START_JOINTS_R1)
    r2 = RobotInstance("niryo_r2", ROBOT2_PRIM_PATH, HOME_JOINTS_R2)

    # 3. Create fixed Overview Camera aimed at both robots (if not already in stage)
    r1_pos, _ = r1.robot.get_world_pose()
    r2_pos, _ = r2.robot.get_world_pose()
    ensure_overview_camera(OVERVIEW_CAM_PATH, r1_pos, r2_pos)

    await app.next_update_async()

    # 4. Setup Replicator Annotators for Endoscope (UDP 5014) and Overview (UDP 5015)
    endoscope_annotator = setup_camera_annotator(
        ROBOT2_CAM_PATH, UDP_IMAGE_STREAM_PORT, "Endoscope", CAM_WIDTH, CAM_HEIGHT
    )
    overview_annotator = setup_camera_annotator(
        OVERVIEW_CAM_PATH, UDP_OVERVIEW_STREAM_PORT, "Overview", CAM_WIDTH, CAM_HEIGHT
    )

    # 5. Bind UDP sockets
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

    print(f"[SERVER] Robot 1 (Imitation) listening on UDP port {UDP_PORT_ROBOT1}")
    print(f"[SERVER] Robot 2 (IBVS Servo) listening on UDP port {UDP_PORT_ROBOT2}")
    print(f"[SERVER] Endoscope Video streaming to {UDP_IMAGE_STREAM_IP}:{UDP_IMAGE_STREAM_PORT}")
    print(f"[SERVER] Overview Video  streaming to {UDP_IMAGE_STREAM_IP}:{UDP_OVERVIEW_STREAM_PORT}")
    print("==========================================\n")

    frame_counter = 0

    try:
        while True:
            # --- Drain Robot 1 UDP packets ---
            while True:
                try:
                    msg, addr = sock_r1.recvfrom(65535)
                except BlockingIOError:
                    break
                try:
                    resp = process_robot1_command(r1, json.loads(msg.decode("utf-8")))
                except Exception as e:
                    resp = {"status": "error", "message": str(e)}
                sock_r1.sendto(json.dumps(resp).encode("utf-8"), addr)

            # --- Drain Robot 2 UDP packets ---
            while True:
                try:
                    msg, addr = sock_r2.recvfrom(65535)
                except BlockingIOError:
                    break
                try:
                    resp = process_robot2_command(r2, json.loads(msg.decode("utf-8")))
                except Exception as e:
                    resp = {"status": "error", "message": str(e)}
                sock_r2.sendto(json.dumps(resp).encode("utf-8"), addr)

            # --- Step 60Hz trajectory interpolators for both robots ---
            r1.step_physics()
            r2.step_physics()

            # --- Stream Both Cameras at 30Hz (every 2nd physics tick) ---
            frame_counter += 1
            if frame_counter % 2 == 0:
                stream_camera_frame(endoscope_annotator, img_sock, UDP_IMAGE_STREAM_PORT)
                stream_camera_frame(overview_annotator, img_sock, UDP_OVERVIEW_STREAM_PORT)

            await app.next_update_async()

    except asyncio.CancelledError:
        print("[SERVER] Dual server cancelled.")
        raise
    finally:
        sock_r1.close()
        sock_r2.close()
        img_sock.close()
        print("[SERVER] All UDP sockets closed.")


asyncio.ensure_future(dual_isaac_server())