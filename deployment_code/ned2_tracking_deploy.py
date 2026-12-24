#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ned2_tracking_deploy.py  --  Real-robot instrument tracking for the Niryo Ned / Ned2
=====================================================================================

A camera is mounted on the robot's tool flange. The vision pipeline (vision_v3.py,
running on the PC) segments the instrument in that camera image and streams
{tip_x, tip_y, depth_m, fx, fy, cx, cy, ...} as UDP/JSON. This script closes the loop:
it moves the arm (through ROS) so that the instrument tip stays at the image centre.

    camera on robot --> vision_v3.py (host) --UDP--> THIS FILE --ROS--> real Ned2

Controller (image-based visual servoing, IBVS):
  * Image Jacobian (u, v, Z)  ->  camera-frame velocity
  * Optional RCM (remote centre of motion / trocar) constraint: the camera shaft is
    pivoted about a fixed point, so lateral tracking becomes wrist pivoting.
    Switch it with the USE_RCM variable below (or --rcm / --no-rcm).
  * Robot Jacobian is computed from the robot's own URDF (/robot_description), so
    MoveIt / move_group is NOT required.
  * Damped least squares with singularity damping, joint-limit braking, joint speed
    limit, twist acceleration limit, commanded-vs-measured lead clamp.
  * Hysteresis dead-band (no jitter when the tip is already centred), packet
    time-out, pixel-jump rejection, depth median filter, dry-run, e-stop via UDP.

Run it INSIDE the ROS Noetic docker (ned2_sim_new), see README.md in this folder.
    python3 -u ned2_tracking_deploy.py --check        # no motion, validates everything
    python3 -u ned2_tracking_deploy.py --dry-run      # computes commands, sends nothing
    python3 -u ned2_tracking_deploy.py                # real tracking (asks for ENTER)
"""

import argparse
import json
import math
import socket
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque

import numpy as np

try:  # ROS is only needed on the robot side; the math classes work without it.
    import rospy
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from std_msgs.msg import Bool
    ROS_AVAILABLE = True
except Exception:  # pragma: no cover
    rospy = None
    ROS_AVAILABLE = False

try:
    from niryo_robot_msgs.srv import SetBool as NiryoSetBool
except Exception:  # pragma: no cover
    NiryoSetBool = None


# ==================================================================================
#                              USER CONFIGURATION
# ==================================================================================

# ---------------------------------- RCM -------------------------------------------
USE_RCM = True              # True  : pivot about a fixed trocar point (RCM constraint)
                            # False : free camera translation, orientation held fixed
RCM_POINT_MODE = "auto"     # "auto"   : lock RCM on the camera axis when tracking starts
                            # "manual" : use RCM_POINT_BASE_XYZ (metres, in base_link)
RCM_BEHIND_CAMERA_M = 0.075 # auto mode: trocar is this far BEHIND the camera on its axis
RCM_POINT_BASE_XYZ = [0.30, 0.0, 0.20]   # manual mode only
RCM_WARN_MM = 3.0           # above this: image gain is reduced, RCM correction boosted
RCM_HARD_MM = 8.0           # above this: tracking pauses, robot only recovers the RCM
RCM_MAX_COMP_SCALE = 3.0
RCM_MIN_GAIN_SCALE = 0.25
RCM_K_COMP = 6.0            # 1/s   RCM error -> correction velocity
RCM_MAX_PULL_M_S = 0.015    # m/s   cap of the RCM correction velocity

# ----------------------------- Robot / ROS ----------------------------------------
ROBOT_DESCRIPTION_PARAM = "/robot_description"
JOINT_STATES_TOPIC = "/joint_states"
TRAJECTORY_TOPIC = "/niryo_robot_follow_joint_trajectory_controller/command"
LEARNING_MODE_TOPIC = "/niryo_robot/learning_mode/state"
LEARNING_MODE_SERVICE = "/niryo_robot/learning_mode/activate"
AUTO_DISABLE_LEARNING_MODE = True   # switch learning mode OFF (needed for motion)

BASE_LINK = "base_link"
TOOL_LINK = "tool_link"
# If this frame exists in the URDF the camera pose comes from the URDF. Otherwise the
# camera pose is TOOL_LINK * (CAMERA_XYZ_IN_TOOL, CAMERA_RPY_IN_TOOL)  (hand-eye).
CAMERA_FRAME = "custom_camera_optical_link"
CAMERA_XYZ_IN_TOOL = [0.0, 0.0, 0.0]   # m,  optical frame origin in tool_link
CAMERA_RPY_IN_TOOL = [0.0, 0.0, 0.0]   # rad, optical frame (x right, y down, z forward)
CAMERA_AXIS_SIGN = [1.0, 1.0, 1.0]     # flip an entry to -1 if the robot moves AWAY
                                       # from the instrument along that camera axis

HOME_JOINT_VALUES = [0.0, 0.0, 0.0, 0.0, -1.0, 0.0]   # must be inside the joint limits
GO_HOME_ON_START = False    # True: slow move to HOME_JOINT_VALUES before tracking
HOME_MOVE_DURATION_S = 6.0

# ------------------------------- Vision link --------------------------------------
VISION_UDP_PORT = 5010      # vision_v3.py "webcam" feed -> 5010 ; sim/video feeds -> 5005
CONTROL_UDP_PORT = 5007     # dashboard: START_IBVS / STOP_ROBOT   (None = disabled)
DASHBOARD_UDP_PORT = 5008   # status/log back to the dashboard      (None = disabled)
DASHBOARD_HOST = "127.0.0.1"
PACKET_TIMEOUT_S = 0.5      # no fresh packet for this long -> target LOST -> ramp to stop
MIN_VALID_AREA = 200        # px^2 bbox area below which a detection is ignored
MAX_PLAUSIBLE_PIXEL_JUMP = 60.0
FRAMES_TO_VERIFY_JUMP = 4   # a big jump must persist this many packets to be believed
TIP_EMA_ALPHA = 0.5         # pixel low-pass (1.0 = no filtering)
DEPTH_MEDIAN_N = 5
DEPTH_EMA_ALPHA = 0.3
DEPTH_MIN_M, DEPTH_MAX_M = 0.03, 1.50
DEPTH_SOURCE = "packet"     # "packet" (monocular depth from vision) | "fixed"
FIXED_DEPTH_M = 0.15        # used when DEPTH_SOURCE == "fixed"

# ------------------------------- Control law --------------------------------------
CONTROL_HZ = 20.0
TARGET_OFFSET_PX = [0.0, 0.0]   # desired tip position relative to image centre
INNER_RADIUS_FRAC = 0.04    # of image width: inside this the robot rests
OUTER_RADIUS_FRAC = 0.08    # of image width: outside this the robot starts chasing
IMG_GAIN = 2.0              # 1/s  pixel error -> pixel rate
MAX_PIXEL_RATE = 120.0      # px/s cap
TRACK_DEPTH = False         # also hold camera-to-instrument distance (monocular depth!)
TARGET_DEPTH_M = None       # None: locked from the first valid detections
DEPTH_GAIN = 1.0
DEPTH_INNER_TOL_M = 0.015
DEPTH_OUTER_TOL_M = 0.03
MAX_DEPTH_RATE = 0.05       # m/s
MAX_CAM_LINEAR_SPEED = 0.05 # m/s   camera speed cap
MAX_LIN_ACCEL = 0.20        # m/s^2 twist ramp (smooth start/stop)
MAX_ANG_ACCEL = 0.80        # rad/s^2
HOLD_ORIENTATION = True     # USE_RCM False: keep the start orientation while translating
K_ORIENTATION = 1.5         # 1/s
MAX_ANG_CORRECTION = 0.20   # rad/s

# ----------------------------- Joint-space safety ---------------------------------
MAX_JOINT_SPEED_RAD_S = 0.40
DLS_DAMPING = 0.01
SINGULARITY_EPS = 0.03      # smallest singular value below which damping is raised
SINGULARITY_MAX_DAMPING = 0.15
JOINT_LIMIT_HARD_MARGIN = 0.05   # rad, never command closer than this to a limit
JOINT_LIMIT_SOFT_MARGIN = 0.20   # rad, joints brake linearly inside this band
MAX_CMD_LEAD_RAD = 0.12     # commanded target may lead the measured pose by this much
TRAJ_TIME_FROM_START_S = 0.10
JOINT_STATE_MAX_AGE_S = 0.5

DRY_RUN = False             # True: compute + log, publish NOTHING to the robot
STATUS_PRINT_HZ = 2.0


# ==================================================================================
#                                  MATH HELPERS
# ==================================================================================
def rpy_to_R(rpy):
    r, p, y = [float(v) for v in rpy]
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def axis_angle_R(axis, angle):
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def make_T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def rotvec_from_R(R):
    """Axis*angle of rotation matrix R (accurate for tiny angles; returns 0 near pi)."""
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = float(np.linalg.norm(v))
    if s < 1e-14:
        return np.zeros(3)
    c = 0.5 * (float(np.trace(R)) - 1.0)
    return v / s * math.atan2(s, c)


def clip_norm(v, max_norm):
    n = float(np.linalg.norm(v))
    if n > max_norm and n > 0.0:
        return v * (max_norm / n)
    return v


def _vec(text, default):
    try:
        return [float(x) for x in text.split()]
    except Exception:
        return list(default)


# ==================================================================================
#                      URDF KINEMATICS  (no MoveIt / KDL needed)
# ==================================================================================
class UrdfKinematics:
    """Forward kinematics + geometric Jacobian of the camera frame, from URDF XML."""

    def __init__(self, urdf_xml, base_link=BASE_LINK, tool_link=TOOL_LINK,
                 camera_frame=CAMERA_FRAME, cam_xyz=CAMERA_XYZ_IN_TOOL, cam_rpy=CAMERA_RPY_IN_TOOL):
        root = ET.fromstring(urdf_xml)
        links = {l.get("name") for l in root.findall("link")}
        by_child = {}
        for j in root.findall("joint"):
            origin = j.find("origin")
            xyz = _vec(origin.get("xyz", "0 0 0"), [0, 0, 0]) if origin is not None else [0, 0, 0]
            rpy = _vec(origin.get("rpy", "0 0 0"), [0, 0, 0]) if origin is not None else [0, 0, 0]
            axis_el = j.find("axis")
            axis = _vec(axis_el.get("xyz", "1 0 0"), [1, 0, 0]) if axis_el is not None else [1, 0, 0]
            lim = j.find("limit")
            lower = float(lim.get("lower", -1e9)) if lim is not None and lim.get("lower") else -1e9
            upper = float(lim.get("upper", 1e9)) if lim is not None and lim.get("upper") else 1e9
            by_child[j.find("child").get("link")] = {
                "name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"),
                "T0": make_T(rpy_to_R(rpy), xyz), "axis": np.array(axis, dtype=float),
                "lower": lower, "upper": upper,
                "movable": j.get("type") in ("revolute", "continuous"),
            }

        if camera_frame and camera_frame in links:
            target, self.T_extra, self.camera_source = camera_frame, np.eye(4), "urdf:" + camera_frame
        else:
            target = tool_link
            self.T_extra = make_T(rpy_to_R(cam_rpy), cam_xyz)
            self.camera_source = "manual hand-eye on " + tool_link
        if target not in links:
            raise RuntimeError("Link '%s' not found in URDF (links: %s)" % (target, sorted(links)))

        chain, link = [], target
        while link != base_link:
            if link not in by_child:
                raise RuntimeError("No joint leads to link '%s' while walking to '%s'" % (link, base_link))
            chain.append(by_child[link])
            link = by_child[link]["parent"]
        chain.reverse()
        self.chain = chain
        self.movable = [j for j in chain if j["movable"]]
        if len(self.movable) != 6:
            raise RuntimeError("Expected 6 movable joints, found %d" % len(self.movable))
        self.joint_names = [j["name"] for j in self.movable]
        self.lower = np.array([j["lower"] for j in self.movable])
        self.upper = np.array([j["upper"] for j in self.movable])

    def fk_jac(self, q):
        """Returns (R_cam, p_cam, J) ; J is 6x6, twist of the camera origin in base frame."""
        T = np.eye(4)
        axes, origins, k = [], [], 0
        for j in self.chain:
            T = T @ j["T0"]
            if j["movable"]:
                axes.append(T[:3, :3] @ j["axis"])
                origins.append(T[:3, 3].copy())
                Tr = np.eye(4)
                Tr[:3, :3] = axis_angle_R(j["axis"], q[k])
                T = T @ Tr
                k += 1
        T = T @ self.T_extra
        p, R = T[:3, 3].copy(), T[:3, :3].copy()
        J = np.zeros((6, 6))
        for i in range(6):
            J[:3, i] = np.cross(axes[i], p - origins[i])
            J[3:, i] = axes[i]
        return R, p, J


# ==================================================================================
#                      VISION PACKET FILTER  (pixel jump / depth)
# ==================================================================================
class TipFilter:
    def __init__(self):
        self.reset()
        self.fx = self.fy = 600.0
        self.cx, self.cy = 320.0, 240.0
        self.img_w = 640.0

    def reset(self):
        self.u = self.v = self.depth = None
        self.governed = False
        self.cmd_twist_6d = None
        self.action = ""
        self._prev = None
        self._cand = None
        self._cand_n = 0
        self._depths = deque(maxlen=DEPTH_MEDIAN_N)

    def update(self, pkt):
        """Feed ONE new packet. Returns True if it was accepted."""
        if not pkt:
            return False
        if pkt.get("governed") and isinstance(pkt.get("cmd_twist_6d"), (list, tuple)) and len(pkt["cmd_twist_6d"]) >= 3:
            self.governed = True
            self.cmd_twist_6d = tuple(float(v) for v in pkt["cmd_twist_6d"][:6])
            self.action = str(pkt.get("action", ""))
            if "fx" in pkt:
                self.fx, self.fy = float(pkt["fx"]), float(pkt["fy"])
                self.cx, self.cy = float(pkt["cx"]), float(pkt["cy"])
                self.img_w = float(pkt.get("img_width", self.cx * 2.0))
            tx, ty = pkt.get("tip_x"), pkt.get("tip_y")
            if tx is not None and ty is not None and math.isfinite(tx) and math.isfinite(ty):
                self.u, self.v = float(tx), float(ty)
            d = FIXED_DEPTH_M if DEPTH_SOURCE == "fixed" else pkt.get("depth_m")
            if d is not None and math.isfinite(d) and DEPTH_MIN_M <= d <= DEPTH_MAX_M:
                self.depth = float(d)
            return True
        self.governed = False
        self.cmd_twist_6d = None
        self.action = ""
        if not pkt.get("detected", False):
            return False
        if pkt.get("bbox_area", 0) < MIN_VALID_AREA:
            return False
        tx, ty = pkt.get("tip_x"), pkt.get("tip_y")
        if tx is None or ty is None or not (math.isfinite(tx) and math.isfinite(ty)):
            return False
        d = FIXED_DEPTH_M if DEPTH_SOURCE == "fixed" else pkt.get("depth_m")
        if d is None or not math.isfinite(d) or d < DEPTH_MIN_M or d > DEPTH_MAX_M:
            return False

        if "fx" in pkt:
            self.fx, self.fy = float(pkt["fx"]), float(pkt["fy"])
            self.cx, self.cy = float(pkt["cx"]), float(pkt["cy"])
            self.img_w = float(pkt.get("img_width", self.cx * 2.0))

        if self._prev is not None and math.hypot(tx - self._prev[0], ty - self._prev[1]) > MAX_PLAUSIBLE_PIXEL_JUMP:
            if self._cand is not None and math.hypot(tx - self._cand[0], ty - self._cand[1]) < 15.0:
                self._cand_n += 1
            else:
                self._cand, self._cand_n = (tx, ty), 1
            if self._cand_n < FRAMES_TO_VERIFY_JUMP:
                return False
            self.u = self.v = None            # jump confirmed: snap the filter
            self._depths.clear()
        self._cand, self._cand_n = None, 0
        self._prev = (tx, ty)

        if self.u is None:
            self.u, self.v = float(tx), float(ty)
        else:
            self.u += TIP_EMA_ALPHA * (tx - self.u)
            self.v += TIP_EMA_ALPHA * (ty - self.v)
        self._depths.append(float(d))
        med = float(np.median(self._depths))
        self.depth = med if self.depth is None else self.depth + DEPTH_EMA_ALPHA * (med - self.depth)
        return True


# ==================================================================================
#                         TRACKING CONTROLLER  (ROS-free)
# ==================================================================================
class TrackingController:
    """step(dt, q_meas, obs) -> (q_cmd or None, info).  obs = TipFilter or None."""

    def __init__(self, kin):
        self.kin = kin
        self.q_cmd = None
        self.twist = np.zeros(6)
        self.chasing = False
        self.recovering = False
        self.rcm_point = None
        self.R_hold = None
        self.target_depth = TARGET_DEPTH_M
        self._depth_samples = []
        self._was_moving = False

    # --------------------------------------------------------------------------
    def arm(self, q_meas):
        R, p, _ = self.kin.fk_jac(q_meas)
        self.q_cmd = np.array(q_meas, dtype=float)
        self.twist[:] = 0.0
        self.chasing = self.recovering = self._was_moving = False
        self.R_hold = R.copy()
        self._depth_samples = []
        self.target_depth = TARGET_DEPTH_M
        self.rcm_point = None
        if USE_RCM:
            if RCM_POINT_MODE == "manual":
                self.rcm_point = np.array(RCM_POINT_BASE_XYZ, dtype=float)
            else:
                self.rcm_point = p - R[:, 2] * RCM_BEHIND_CAMERA_M
        return self.rcm_point

    # --------------------------------------------------------------------------
    @staticmethod
    def _rcm_scales(err_mm):
        if err_mm <= RCM_WARN_MM:
            return 1.0, 1.0
        t = min((err_mm - RCM_WARN_MM) / max(RCM_HARD_MM - RCM_WARN_MM, 1e-6), 1.0)
        return 1.0 - t * (1.0 - RCM_MIN_GAIN_SCALE), 1.0 + t * (RCM_MAX_COMP_SCALE - 1.0)

    def _dls(self, J, twist):
        S = np.linalg.svd(J, compute_uv=False)
        lam = DLS_DAMPING
        if S[-1] < SINGULARITY_EPS:
            lam = max(lam, SINGULARITY_MAX_DAMPING * math.sqrt(max(0.0, 1.0 - (S[-1] / SINGULARITY_EPS) ** 2)))
        return J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), twist), float(S[-1])

    # --------------------------------------------------------------------------
    def step(self, dt, q_meas, obs):
        q_meas = np.asarray(q_meas, dtype=float)
        R, P, _ = self.kin.fk_jac(q_meas)
        info = {"state": "RESTING", "err_px": 0.0, "rcm_mm": 0.0, "sigma_min": 0.0, "speed_mm_s": 0.0}

        # ---- RCM geometry --------------------------------------------------------
        rcm_vec, rcm_mm = np.zeros(3), 0.0
        if USE_RCM and self.rcm_point is not None:
            z = R[:, 2]
            closest = P + float(np.dot(self.rcm_point - P, z)) * z
            rcm_vec = self.rcm_point - closest
            rcm_mm = float(np.linalg.norm(rcm_vec)) * 1000.0
            if rcm_mm >= RCM_HARD_MM:
                self.recovering = True
            elif self.recovering and rcm_mm < RCM_WARN_MM:
                self.recovering = False
        img_scale, comp_scale = self._rcm_scales(rcm_mm) if USE_RCM else (1.0, 1.0)
        info["rcm_mm"] = rcm_mm

        v_world = np.zeros(3)
        w_des = np.zeros(3)

        def rcm_correction():
            c = RCM_K_COMP * comp_scale * rcm_vec
            return clip_norm(c, RCM_MAX_PULL_M_S * comp_scale)

        if self.recovering:
            self.chasing = False
            v_world = rcm_correction()
            info["state"] = "RCM_RECOVERY"
        elif obs is not None and getattr(obs, "governed", False) and obs.cmd_twist_6d is not None:
            v_cmd = np.array(obs.cmd_twist_6d[:3], dtype=float)
            if obs.action.startswith("Hold") or float(np.linalg.norm(v_cmd)) < 1e-6:
                self.chasing = False
                info["state"] = "RESTING"
                if USE_RCM and rcm_mm > RCM_WARN_MM:
                    v_world = rcm_correction()
            else:
                self.chasing = True
                info["state"] = f"GOVERNED:{obs.action or 'ACTIVE'}"
                if obs.u is not None and obs.v is not None:
                    info["err_px"] = math.hypot(obs.u - (obs.cx + TARGET_OFFSET_PX[0]), obs.v - (obs.cy + TARGET_OFFSET_PX[1]))
                v_cam = clip_norm(v_cmd * img_scale * np.array(CAMERA_AXIS_SIGN), MAX_CAM_LINEAR_SPEED)
                v_world = R @ v_cam
                if USE_RCM and self.rcm_point is not None:
                    r_world = self.rcm_point - P
                    mag = float(np.linalg.norm(r_world))
                    if mag > 1e-4:
                        w_des = np.cross(v_world, r_world) / (mag ** 2)
                    v_world = v_world + rcm_correction()
                elif HOLD_ORIENTATION and self.R_hold is not None:
                    w_des = clip_norm(K_ORIENTATION * (rotvec_from_R(self.R_hold @ R.T)), MAX_ANG_CORRECTION)
        elif obs is None or obs.u is None or obs.depth is None:
            self.chasing = False
            info["state"] = "LOST"
        else:
            depth = float(obs.depth)
            ready = True
            if TRACK_DEPTH and self.target_depth is None:
                self._depth_samples.append(depth)
                if len(self._depth_samples) >= 30:
                    self.target_depth = float(np.median(self._depth_samples))
                else:
                    ready = False
                    info["state"] = "CALIBRATING_DEPTH"
            if ready:
                ex = obs.u - (obs.cx + TARGET_OFFSET_PX[0])
                ey = obs.v - (obs.cy + TARGET_OFFSET_PX[1])
                en = math.hypot(ex, ey)
                ez = (depth - self.target_depth) if (TRACK_DEPTH and self.target_depth is not None) else 0.0
                info["err_px"] = en
                inner, outer = obs.img_w * INNER_RADIUS_FRAC, obs.img_w * OUTER_RADIUS_FRAC
                if self.chasing:
                    if en < inner and abs(ez) < DEPTH_INNER_TOL_M:
                        self.chasing = False
                elif en > outer or abs(ez) > DEPTH_OUTER_TOL_M:
                    self.chasing = True

                if self.chasing:
                    info["state"] = "TRACKING"
                    speed = min(IMG_GAIN * img_scale * en, MAX_PIXEL_RATE)
                    u_rate = -speed * ex / en if en > 1e-6 else 0.0
                    v_rate = -speed * ey / en if en > 1e-6 else 0.0
                    z_rate = float(np.clip(-DEPTH_GAIN * ez, -MAX_DEPTH_RATE, MAX_DEPTH_RATE)) if TRACK_DEPTH else 0.0
                    Z = max(depth, 0.01)
                    xn, yn = (obs.u - obs.cx) / obs.fx, (obs.v - obs.cy) / obs.fy
                    J_img = np.array([[-obs.fx / Z, 0.0, obs.fx * xn / Z],
                                      [0.0, -obs.fy / Z, obs.fy * yn / Z],
                                      [0.0, 0.0, -1.0]])
                    pivot = None
                    if USE_RCM and self.rcm_point is not None:
                        r_world = self.rcm_point - P
                        mag = float(np.linalg.norm(r_world))
                        if mag > 1e-4:
                            r_c = R.T @ r_world
                            # pivot constraint in camera frame:  w = (v x r)/|r|^2 = A v
                            A = -np.array([[0.0, -r_c[2], r_c[1]], [r_c[2], 0.0, -r_c[0]], [-r_c[1], r_c[0], 0.0]]) / (mag ** 2)
                            # rotation also moves the image: include it in the interaction matrix
                            J_w = np.array([[obs.fx * xn * yn, -obs.fx * (1.0 + xn * xn), obs.fx * yn],
                                            [obs.fy * (1.0 + yn * yn), -obs.fy * xn * yn, -obs.fy * xn],
                                            [-Z * yn, Z * xn, 0.0]])
                            J_img = J_img + J_w @ A
                            pivot = (r_world, mag)
                    v_cam = np.linalg.lstsq(J_img, np.array([u_rate, v_rate, z_rate]), rcond=None)[0]
                    v_cam = clip_norm(v_cam * np.array(CAMERA_AXIS_SIGN), MAX_CAM_LINEAR_SPEED)
                    v_world = R @ v_cam
                    if pivot is not None:
                        w_des = np.cross(v_world, pivot[0]) / (pivot[1] ** 2)
                        v_world = v_world + rcm_correction()
                    elif USE_RCM and self.rcm_point is not None:
                        v_world = v_world + rcm_correction()
                    elif HOLD_ORIENTATION and self.R_hold is not None:
                        w_des = clip_norm(K_ORIENTATION * (rotvec_from_R(self.R_hold @ R.T)), MAX_ANG_CORRECTION)
                elif USE_RCM and rcm_mm > RCM_WARN_MM:
                    v_world = rcm_correction()        # gently pull back onto the RCM at rest

        # ---- twist ramp (smooth start / stop) -----------------------------------
        desired = np.concatenate((v_world, w_des))
        step_lim = np.array([MAX_LIN_ACCEL * dt] * 3 + [MAX_ANG_ACCEL * dt] * 3)
        self.twist = self.twist + np.clip(desired - self.twist, -step_lim, step_lim)
        info["speed_mm_s"] = float(np.linalg.norm(self.twist[:3])) * 1000.0

        moving = float(np.linalg.norm(self.twist)) > 1e-6
        if not moving:
            send_final = self._was_moving
            self._was_moving = False
            if not send_final:
                self.q_cmd = q_meas.copy()        # idle: follow the real arm
                return None, info
            return self.q_cmd.copy(), info
        self._was_moving = True

        # ---- joint space -------------------------------------------------------------
        _, _, J = self.kin.fk_jac(self.q_cmd)
        qd, smin = self._dls(J, self.twist)
        info["sigma_min"] = smin
        lo, hi = self.kin.lower, self.kin.upper
        for i in range(6):
            if qd[i] < 0:
                qd[i] *= float(np.clip((self.q_cmd[i] - lo[i]) / JOINT_LIMIT_SOFT_MARGIN, 0.0, 1.0))
            elif qd[i] > 0:
                qd[i] *= float(np.clip((hi[i] - self.q_cmd[i]) / JOINT_LIMIT_SOFT_MARGIN, 0.0, 1.0))
        peak = float(np.max(np.abs(qd)))
        if peak > MAX_JOINT_SPEED_RAD_S:
            qd *= MAX_JOINT_SPEED_RAD_S / peak
        q_new = self.q_cmd + qd * dt
        q_new = q_meas + np.clip(q_new - q_meas, -MAX_CMD_LEAD_RAD, MAX_CMD_LEAD_RAD)
        q_new = np.clip(q_new, lo + JOINT_LIMIT_HARD_MARGIN, hi - JOINT_LIMIT_HARD_MARGIN)
        if not np.all(np.isfinite(q_new)):
            self.twist[:] = 0.0
            return None, info
        self.q_cmd = q_new
        return q_new.copy(), info


# ==================================================================================
#                                ROS INTERFACE
# ==================================================================================
class Ned2Interface:
    def __init__(self, joint_names):
        self.names = list(joint_names)
        self._q, self._t = None, 0.0
        self.learning_mode = None
        self.pub = rospy.Publisher(TRAJECTORY_TOPIC, JointTrajectory, queue_size=1)
        rospy.Subscriber(JOINT_STATES_TOPIC, JointState, self._on_joints, queue_size=1)
        rospy.Subscriber(LEARNING_MODE_TOPIC, Bool, self._on_learning, queue_size=1)

    def _on_joints(self, msg):
        try:
            idx = [msg.name.index(n) for n in self.names]
        except ValueError:
            return
        self._q = np.array([msg.position[i] for i in idx], dtype=float)
        self._t = time.monotonic()

    def _on_learning(self, msg):
        self.learning_mode = bool(msg.data)

    def wait_for_state(self, timeout=5.0):
        t0 = time.monotonic()
        while self._q is None and time.monotonic() - t0 < timeout and not rospy.is_shutdown():
            time.sleep(0.05)
        return self._q is not None

    def joints(self):
        """(q, age_s) ; q is None until the first message."""
        if self._q is None:
            return None, 1e9
        return self._q.copy(), time.monotonic() - self._t

    def ensure_motion_enabled(self):
        t0 = time.monotonic()
        while self.learning_mode is None and time.monotonic() - t0 < 2.0:
            time.sleep(0.05)
        if self.learning_mode:
            if AUTO_DISABLE_LEARNING_MODE and NiryoSetBool is not None:
                try:
                    rospy.wait_for_service(LEARNING_MODE_SERVICE, timeout=2.0)
                    rospy.ServiceProxy(LEARNING_MODE_SERVICE, NiryoSetBool)(False)
                    time.sleep(0.5)
                    print("[ROS] Learning mode switched OFF.")
                    return True
                except Exception as exc:
                    print("[ROS] Could not disable learning mode: %s" % exc)
            return False
        return True

    def send(self, q, duration):
        if DRY_RUN:
            return
        msg = JointTrajectory()
        msg.joint_names = self.names
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        pt.time_from_start = rospy.Duration(duration)
        msg.points = [pt]
        self.pub.publish(msg)

    def hold(self):
        q, _ = self.joints()
        if q is not None:
            self.send(q, 0.3)


class VisionLink:
    def __init__(self, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", port))
        self.sock.setblocking(False)
        self.last_time = 0.0

    def poll(self):
        """Returns list of all packets received since the last call (oldest first)."""
        out = []
        while True:
            try:
                data, _ = self.sock.recvfrom(8192)
            except (BlockingIOError, OSError):
                break
            try:
                out.append(json.loads(data.decode("utf-8")))
                self.last_time = time.monotonic()
            except Exception:
                continue
        return out


def open_control_socket(port):
    if port is None:
        return None
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.setblocking(False)
    return s


# ==================================================================================
#                                     MAIN
# ==================================================================================
def load_urdf(path):
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    return rospy.get_param(ROBOT_DESCRIPTION_PARAM)


def apply_cli(args):
    g = globals()
    if args.rcm is not None:
        g["USE_RCM"] = args.rcm
    if args.dry_run:
        g["DRY_RUN"] = True
    if args.home:
        g["GO_HOME_ON_START"] = True
    if args.port is not None:
        g["VISION_UDP_PORT"] = args.port
    if args.track_depth:
        g["TRACK_DEPTH"] = True
    if args.fixed_depth is not None:
        g["DEPTH_SOURCE"], g["FIXED_DEPTH_M"] = "fixed", args.fixed_depth
    if args.rcm_manual is not None:
        g["RCM_POINT_MODE"], g["RCM_POINT_BASE_XYZ"] = "manual", list(args.rcm_manual)
    if args.gain is not None:
        g["IMG_GAIN"] = args.gain


def move_home(robot, kin):
    home = np.array(HOME_JOINT_VALUES, dtype=float)
    if np.any(home < kin.lower + JOINT_LIMIT_HARD_MARGIN) or np.any(home > kin.upper - JOINT_LIMIT_HARD_MARGIN):
        print("[HOME] HOME_JOINT_VALUES are outside the joint limits -> refusing to move.")
        return False
    print("[HOME] Moving to %s over %.1fs (no collision checking - clear the workspace!)" % (home.tolist(), HOME_MOVE_DURATION_S))
    robot.send(home, HOME_MOVE_DURATION_S)
    t0 = time.monotonic()
    while time.monotonic() - t0 < HOME_MOVE_DURATION_S + 3.0 and not rospy.is_shutdown():
        q, _ = robot.joints()
        if q is not None and np.max(np.abs(q - home)) < 0.03:
            break
        time.sleep(0.1)
    return True


def main():
    ap = argparse.ArgumentParser(description="Real Niryo Ned/Ned2 instrument tracking (IBVS + optional RCM)")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--rcm", dest="rcm", action="store_true", default=None, help="force USE_RCM=True")
    grp.add_argument("--no-rcm", dest="rcm", action="store_false", help="force USE_RCM=False")
    ap.add_argument("--rcm-manual", type=float, nargs=3, metavar=("X", "Y", "Z"), help="RCM point in base_link [m]")
    ap.add_argument("--dry-run", action="store_true", help="compute commands but never publish them")
    ap.add_argument("--check", action="store_true", help="validate URDF/ROS/vision link, no motion, then exit")
    ap.add_argument("--yes", action="store_true", help="skip the ENTER confirmation")
    ap.add_argument("--home", action="store_true", help="move to HOME_JOINT_VALUES before tracking")
    ap.add_argument("--port", type=int, help="vision UDP port (default %d)" % VISION_UDP_PORT)
    ap.add_argument("--track-depth", action="store_true", help="also hold camera-instrument distance")
    ap.add_argument("--fixed-depth", type=float, help="use this constant depth [m] instead of vision depth")
    ap.add_argument("--gain", type=float, help="IMG_GAIN override")
    ap.add_argument("--urdf-file", help="read the URDF from a file instead of /robot_description")
    args = ap.parse_args()
    apply_cli(args)

    if not ROS_AVAILABLE:
        print("ROS (rospy) not importable. Run this inside the ROS Noetic docker (ned2_sim_new).")
        return 2
    rospy.init_node("ned2_instrument_tracker", anonymous=True, disable_signals=False)

    kin = UrdfKinematics(load_urdf(args.urdf_file))
    robot = Ned2Interface(kin.joint_names)
    vision = VisionLink(VISION_UDP_PORT)
    ctrl_sock = open_control_socket(CONTROL_UDP_PORT)
    dash = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if DASHBOARD_UDP_PORT else None

    print("=" * 74)
    print(" Ned tracking | RCM=%s (%s) | dry_run=%s | vision UDP %d" % (USE_RCM, RCM_POINT_MODE, DRY_RUN, VISION_UDP_PORT))
    print(" camera pose source : %s" % kin.camera_source)
    print(" joints             : %s" % kin.joint_names)
    print(" limits lo/hi [rad] : %s / %s" % (np.round(kin.lower, 2).tolist(), np.round(kin.upper, 2).tolist()))
    print("=" * 74)

    if not robot.wait_for_state(5.0):
        print("[ERROR] No /joint_states received. Check ROS_MASTER_URI / ROS_IP and that the robot is up.")
        return 3
    q, age = robot.joints()
    R0, P0, _ = kin.fk_jac(q)
    print("[ROS] joints = %s (age %.2fs)" % (np.round(q, 3).tolist(), age))
    print("[KIN] camera position in %s = %s" % (BASE_LINK, np.round(P0, 3).tolist()))
    if np.any(q < kin.lower) or np.any(q > kin.upper):
        print("[WARN] A joint is currently outside the URDF limits.")

    if args.check:
        t0, got, last = time.monotonic(), 0, None
        while time.monotonic() - t0 < 3.0:
            for p in vision.poll():
                got, last = got + 1, p
            time.sleep(0.05)
        print("[VISION] %d packets in 3 s on UDP %d" % (got, VISION_UDP_PORT))
        if last:
            print("[VISION] last: tip=(%.0f,%.0f) depth=%s detected=%s fx=%s" % (
                last.get("tip_x", -1), last.get("tip_y", -1), last.get("depth_m"), last.get("detected"), last.get("fx")))
        print("[ROS] learning mode: %s" % robot.learning_mode)
        print("CHECK DONE (no motion was commanded).")
        return 0

    if not DRY_RUN and not robot.ensure_motion_enabled():
        print("[ERROR] Robot is in learning mode (motors free). Disable it in Niryo Studio and retry.")
        return 4

    if not args.yes:
        if not sys.stdin.isatty():
            print("Not a TTY: run with `docker exec -it` or pass --yes.")
            return 5
        try:
            input("Clear the workspace, keep a hand on the e-stop. Press ENTER to start (Ctrl+C aborts)... ")
        except (KeyboardInterrupt, EOFError):
            return 0

    if GO_HOME_ON_START and not DRY_RUN:
        if not move_home(robot, kin):
            return 6

    rospy.on_shutdown(lambda: robot.hold() if not DRY_RUN else None)

    controller = TrackingController(kin)
    q, _ = robot.joints()
    rcm = controller.arm(q)
    if rcm is not None:
        print("[RCM] locked at %s (base frame)" % np.round(rcm, 4).tolist())
    tipf = TipFilter()
    armed = True
    last_status, last_loop = 0.0, time.monotonic()
    period = 1.0 / CONTROL_HZ
    print("=== TRACKING ACTIVE.  Ctrl+C = stop & hold.  UDP '%s' to port %s pauses. ===" % ("STOP_ROBOT", CONTROL_UDP_PORT))

    rate = rospy.Rate(CONTROL_HZ)
    while not rospy.is_shutdown():
        now = time.monotonic()
        dt = float(np.clip(now - last_loop, 0.5 * period, 2.0 * period))
        last_loop = now

        if ctrl_sock is not None:
            try:
                cmd = ctrl_sock.recvfrom(1024)[0].decode().strip()
                if cmd == "STOP_ROBOT":
                    armed = False
                    robot.hold()
                    print("[CTRL] STOP_ROBOT -> paused")
                elif cmd == "START_IBVS" and not armed:
                    q, _ = robot.joints()
                    controller.arm(q)
                    tipf.reset()
                    armed = True
                    print("[CTRL] START_IBVS -> resumed")
            except (BlockingIOError, OSError):
                pass

        for pkt in vision.poll():
            tipf.update(pkt)
        fresh = (now - vision.last_time) < PACKET_TIMEOUT_S and tipf.u is not None

        q, age = robot.joints()
        if q is None or age > JOINT_STATE_MAX_AGE_S:
            print("[WARN] stale /joint_states (%.1fs) -> not commanding" % age)
            rate.sleep()
            continue

        if armed:
            q_cmd, info = controller.step(dt, q, tipf if fresh else None)
            if q_cmd is not None:
                robot.send(q_cmd, TRAJ_TIME_FROM_START_S)
        else:
            info = {"state": "PAUSED", "err_px": 0.0, "rcm_mm": 0.0, "speed_mm_s": 0.0, "sigma_min": 0.0}

        if now - last_status > 1.0 / STATUS_PRINT_HZ:
            last_status = now
            line = "[%s] tip=(%s,%s) Z=%s err=%.0fpx v=%.0fmm/s RCM=%.1fmm sigma=%.3f" % (
                info["state"],
                "%.0f" % tipf.u if tipf.u is not None else "-", "%.0f" % tipf.v if tipf.v is not None else "-",
                "%.3f" % tipf.depth if tipf.depth is not None else "-",
                info["err_px"], info["speed_mm_s"], info["rcm_mm"], info.get("sigma_min", 0.0))
            print(line)
            if dash is not None:
                try:
                    dash.sendto(json.dumps({
                        "collision_alert": False, "dist_cm": 0.0, "rcm_deviation_mm": info["rcm_mm"],
                        "tracking_state": info["state"], "log_msg": line}).encode(), (DASHBOARD_HOST, DASHBOARD_UDP_PORT))
                except OSError:
                    pass
        rate.sleep()

    print("Stopped.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted - robot holds its last pose.")
