#!/usr/bin/env python3
"""
Standalone Jacobian-based incremental 2D/3D IBVS tracking controller for Niryo Ned2 (Robot 2)
communicating with Isaac Sim via UDP (Port 5013).
Uses a Strict Standard Image Jacobian based on live depth data.
INCLUDES: Closed-Form Analytical Solver for Remote Center of Motion (RCM)
with Real-Time Active Drift Compensation and Organ Safe-Zone Warning Triggers.
"""

import sys
import time
import socket
import math
import json
import numpy as np

# Try importing from your existing config.py; fall back to defaults if not found
try:
    from config import *
except ImportError:
    UDP_LISTEN_PORT = 5005
    UDP_DASHBOARD_PORT = 5008
    UDP_PORT_IBVS = 5007
    UDP_TIMEOUT = 0.5
    MIN_VALID_AREA = 50

# --- PORT CONFIGURATION PIPELINE ---
UDP_BRIDGE_PORT = UDP_LISTEN_PORT
ISAAC_R2_SERVER_IP = "127.0.0.1"
ISAAC_R2_SERVER_PORT = 5013
SERVER_TIMEOUT_SEC = 0.5

# ----------------------------------------------------------------------
# SAFETY / TUNING CONSTANTS (Tuned for Smooth 2D Centering First)
# ----------------------------------------------------------------------
MAX_JOINT_SPEED_RAD_S = 0.60   # Lowered from 0.8 for smooth physical motion
CONTROL_DT = 0.05
JOINT_NAMES = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']

HOME_JOINT_VALUES = [0.0, 0.2, -1.0, 0.0, 0.8, 0.0]

INITIAL_INSERTION_DEPTH_M = -0.075

# Starts smoothly decelerating at 55 / 0.45 = 122 px from center
IMG_JACOBIAN_GAIN = 0.65
MAX_PIXEL_VEL = 60.0

# Pure 2D X/Y centering first (set > 0.0 later once Z-depth is clean)
DEPTH_GAIN = 0.0
SAFE_RADIUS_METERS = 0.04

RCM_WARN_MM         = 3.0    
RCM_HARD_MM         = 8.0    
RCM_MAX_COMP_SCALE  = 3.0    
RCM_MIN_GAIN_SCALE  = 0.25   

BASE_K_RCM_COMP        = 6.0
BASE_MAX_RCM_PULL_M_S  = 0.015

WORLD_RCM_POINT = None


# ---------------------------------------------------------------------
# UDP HELPERS (VISION RECEIVER + ISAAC SIM RPC)
# ---------------------------------------------------------------------
class LocalUDPReceiver:
    """Drop-in replacement for network.UDPReceiver."""
    def __init__(self, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", port))
        self.sock.setblocking(False)

    def latest(self):
        latest_data = None
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
                latest_data = data
            except BlockingIOError:
                break
            except OSError:
                return None
        if latest_data is None:
            return None
        try:
            return json.loads(latest_data.decode("utf-8"))
        except Exception:
            return None


def server_request(sock, payload):
    """Send a JSON request to Robot 2's server in Isaac Sim (port 5013)."""
    sock.setblocking(False)
    while True:
        try:
            sock.recvfrom(65535)
        except (BlockingIOError, OSError):
            break

    sock.settimeout(SERVER_TIMEOUT_SEC)
    try:
        sock.sendto(
            json.dumps(payload).encode("utf-8"),
            (ISAAC_R2_SERVER_IP, ISAAC_R2_SERVER_PORT)
        )
        data, _ = sock.recvfrom(65535)
        return json.loads(data.decode("utf-8"))
    except socket.timeout:
        return {"status": "error", "message": "Isaac Sim R2 server timeout"}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


# ---------------------------------------------------------------------
# STRICT DYNAMIC ANALYTICAL JACOBIAN & RCM MATH
# ---------------------------------------------------------------------
def get_dynamic_jacobian(u, v, depth_m, fx, fy, cx, cy):
    if depth_m is None or depth_m < 0.01:
        depth_m = 0.01

    J = np.array([
        [-fx / depth_m,           0.0, (u - cx) / depth_m],
        [          0.0, -fy / depth_m, (v - cy) / depth_m],
        [          0.0,           0.0,               -1.0]
    ])
    return J


def get_damped_inverse(J, lambda_damping=0.15):
    I = np.eye(J.shape[1])
    return np.linalg.inv(J.T @ J + (lambda_damping**2) * I) @ J.T


def clamp_joint_velocity(joint_velocity, max_speed=MAX_JOINT_SPEED_RAD_S):
    max_vel = np.max(np.abs(joint_velocity))
    if max_vel > max_speed:
        scaling_factor = max_speed / max_vel
        return joint_velocity * scaling_factor
    return joint_velocity


def compute_joint_step_from_jacobian(J, current_joint_values, desired_spatial_velocity, dt):
    J = np.asarray(J, dtype=float)
    damping = 0.01
    JT = J.T
    J_damped_pinv = JT @ np.linalg.inv(J @ JT + (damping ** 2) * np.eye(6))
    joint_velocity = J_damped_pinv @ desired_spatial_velocity
    joint_velocity = clamp_joint_velocity(joint_velocity)
    new_joint_values = np.array(current_joint_values, dtype=float) + joint_velocity * dt
    return new_joint_values, joint_velocity


def get_rcm_adaptive_scales(rcm_error_mm):
    if rcm_error_mm <= RCM_WARN_MM:
        return 1.0, 1.0
    span = max(RCM_HARD_MM - RCM_WARN_MM, 1e-6)
    t = min((rcm_error_mm - RCM_WARN_MM) / span, 1.0)  
    img_gain_scale = 1.0 - t * (1.0 - RCM_MIN_GAIN_SCALE)
    rcm_comp_scale = 1.0 + t * (RCM_MAX_COMP_SCALE - 1.0)
    return img_gain_scale, rcm_comp_scale


# ---------------------------------------------------------------------
# MAIN IBVS LOOP
# ---------------------------------------------------------------------
def main(control_sock, server_sock):
    global WORLD_RCM_POINT

    print("Connecting to Isaac Sim Robot 2 (Endoscope) Server on port 5013...", flush=True)
    ping = server_request(server_sock, {"command": "PING"})
    if ping.get("status") != "connected":
        print(f"[ERROR] Could not connect to Isaac Sim Robot 2 server: {ping}", flush=True)
        return
    print(f"[SERVER] {ping.get('message')}", flush=True)

    udp = LocalUDPReceiver(UDP_BRIDGE_PORT)
    dash_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    print(f"Listening for tip + depth coordinates on UDP port {UDP_BRIDGE_PORT}...", flush=True)
    control_sock.setblocking(False)

    def check_stop():
        try:
            data, _ = control_sock.recvfrom(1024)
            if data.decode("utf-8", errors="ignore").strip() == "STOP_ROBOT":
                return True
        except BlockingIOError:
            pass
        return False

    pkt = None
    while pkt is None:
        if check_stop():
            print("\nStop signal received! Exiting...", flush=True)
            udp.sock.close()
            dash_sock.close()
            return
        pkt = udp.latest()
        time.sleep(0.1)

    print("First packet received -- calibrating target true depth for 3s...", flush=True)
    warmup_end = time.time() + 3.0
    last_packet_time = time.time()

    depth_samples = []

    while time.time() < warmup_end:
        if check_stop():
            udp.sock.close()
            dash_sock.close()
            return
        p = udp.latest()
        if p and p.get("detected", False):
            d_val = p.get("depth_m")
            if d_val is not None and d_val > 0:
                depth_samples.append(float(d_val))
            last_packet_time = time.time()
        time.sleep(0.05)

    if len(depth_samples) == 0:
        target_depth = 0.15
    else:
        target_depth = float(np.median(depth_samples))

    print(f"IBVS Target Baseline Depth Locked: {target_depth:.4f} meters", flush=True)

    # --- RCM WORLD COORDINATE LOCK (In Robot 2 base_link space) ---
    state_init = server_request(server_sock, {"command": "GET_IBVS_STATE"})
    if state_init.get("status") != "ok":
        print(f"[ERROR] Failed to query Robot 2 state from Isaac Sim: {state_init}", flush=True)
        udp.sock.close()
        dash_sock.close()
        return

    if WORLD_RCM_POINT is None:
        print("Locking Remote Center of Motion (Trocar) coordinate in World Space for the FIRST time...", flush=True)
        try:
            P_cam_init = np.array(state_init["P_cam_curr"], dtype=float)
            R_cam_to_base_init = np.array(state_init["R_cam_to_base"], dtype=float)
            
            WORLD_RCM_POINT = P_cam_init + R_cam_to_base_init @ np.array([0.0, 0.0, INITIAL_INSERTION_DEPTH_M])
            print(f"RCM Locked at World Coordinates: {np.round(WORLD_RCM_POINT, 4)}", flush=True)
        except Exception as e:
            print(f"[ERROR] Could not lock RCM: {e}. RCM constraint disabled.", flush=True)
    else:
        print(f"Resuming with previously locked RCM point: {np.round(WORLD_RCM_POINT, 4)}", flush=True)

    print("\n=== LIVE 2D RCM-IBVS STREAMING ACTIVE. Ctrl+C to stop. ===\n", flush=True)

    is_chasing = False
    was_chasing = False   
    
    fx = fy = 381.4
    cx = 320.0
    cy = 240.0
    img_width = cx * 2.0
    INNER_RADIUS_PX = img_width * 0.10
    OUTER_RADIUS_PX = img_width * 0.175
    
    MAX_PLAUSIBLE_PIXEL_JUMP = 100  # Raised from 60 to prevent false brake slams
    FRAMES_TO_VERIFY_JUMP = 4       
    jump_verify_counter = 0
    candidate_tip_x = candidate_tip_y = None
    prev_tip_x = prev_tip_y = None
    
    cmd_joint_values = np.array(state_init["current_joints"], dtype=float)
    
    smoothed_depth = target_depth
    ema_spatial_velocity = np.zeros(6) 
    EMA_ALPHA = 0.6  # Raised from 0.3 for less momentum and cleaner braking at center

    try:
        while True:
            loop_start = time.monotonic()

            if check_stop():
                server_request(server_sock, {"command": "STOP"})
                break

            pkt = udp.latest()
            was_chasing = is_chasing  

            tip_x = tip_y = area = current_depth = None
            error_px_x = error_px_y = error_depth = 0.0
            
            rcm_error_mm = 0.0
            rcm_error_vector = np.array([0.0, 0.0, 0.0])

            # Query Robot 2's live transforms & Jacobian from Isaac Sim
            r2_state = server_request(server_sock, {"command": "GET_IBVS_STATE"})
            if r2_state.get("status") == "ok":
                P_cam_curr = np.array(r2_state["P_cam_curr"], dtype=float)
                R_cam_to_base = np.array(r2_state["R_cam_to_base"], dtype=float)
                P_ee_curr = np.array(r2_state["P_ee_curr"], dtype=float)
                J_arm = np.array(r2_state["jacobian"], dtype=float)
                measured_joints = np.array(r2_state["current_joints"], dtype=float)
            else:
                P_cam_curr = R_cam_to_base = P_ee_curr = J_arm = measured_joints = None

            if pkt is None:
                if time.time() - last_packet_time > UDP_TIMEOUT:
                    is_chasing = False
                else:
                    elapsed = time.monotonic() - loop_start
                    if elapsed < CONTROL_DT:
                        time.sleep(CONTROL_DT - elapsed)
                    continue
            else:
                last_packet_time = time.time()
                tip_x = pkt.get("tip_x")
                tip_y = pkt.get("tip_y")
                area = pkt.get("bbox_area", 0)
                current_depth = pkt.get("depth_m")
                
                # --- DYNAMICALLY UPDATE CAMERA PARAMETERS ---
                if "fx" in pkt:
                    fx = float(pkt["fx"])
                    fy = float(pkt["fy"])
                    cx = float(pkt["cx"])
                    cy = float(pkt["cy"])
                    
                    IMG_WIDTH = float(pkt.get("img_width", cx * 2.0))
                    IMG_HEIGHT = float(pkt.get("img_height", cy * 2.0))
                    
                    INNER_RADIUS_PX = IMG_WIDTH * 0.10
                    OUTER_RADIUS_PX = IMG_WIDTH * 0.175

                if current_depth is not None and pkt.get("detected", False):
                    current_depth = float(current_depth)
                    if current_depth > 10.0:
                        is_chasing = False
                        elapsed = time.monotonic() - loop_start
                        if elapsed < CONTROL_DT:
                            time.sleep(CONTROL_DT - elapsed)
                        continue
                    
                    ALPHA = 0.2 
                    smoothed_depth = (ALPHA * current_depth) + ((1.0 - ALPHA) * smoothed_depth)

                if area < MIN_VALID_AREA or not pkt.get("detected", False) or current_depth is None:
                    is_chasing = False
                else:
                    tip_x = float(tip_x)
                    tip_y = float(tip_y)
                    if prev_tip_x is not None and np.hypot(tip_x - prev_tip_x, tip_y - prev_tip_y) > MAX_PLAUSIBLE_PIXEL_JUMP:
                        if candidate_tip_x is not None and np.hypot(tip_x - candidate_tip_x, tip_y - candidate_tip_y) < 15:
                            jump_verify_counter += 1
                        else:
                            candidate_tip_x, candidate_tip_y = tip_x, tip_y
                            jump_verify_counter = 1
                            
                        if jump_verify_counter >= FRAMES_TO_VERIFY_JUMP:
                            prev_tip_x, prev_tip_y = tip_x, tip_y 
                            jump_verify_counter = 0
                            candidate_tip_x = None
                        else:
                            is_chasing = False 
                    else:
                        jump_verify_counter = 0
                        candidate_tip_x = None
                        prev_tip_x, prev_tip_y = tip_x, tip_y
                        
                        error_px_x = tip_x - cx
                        error_px_y = tip_y - cy
                        error_depth = smoothed_depth - target_depth

                    dist_from_center = np.hypot(error_px_x, error_px_y)

                    # Pure 2D hysteresis: ignore noisy Z-depth for start/stop chasing
                    if is_chasing:
                        if dist_from_center < INNER_RADIUS_PX:
                            is_chasing = False
                    else:
                        if dist_from_center > OUTER_RADIUS_PX:
                            is_chasing = True
                            if measured_joints is not None:
                                cmd_joint_values = measured_joints.copy()

            dist_cm = 0.0
            collision = False
            safe_status = "[WAITING FOR ORGAN]"

            if R_cam_to_base is not None and P_cam_curr is not None:
                if WORLD_RCM_POINT is not None:
                    current_shaft_dir = R_cam_to_base @ np.array([0.0, 0.0, 1.0])
                    vec_to_trocar = WORLD_RCM_POINT - P_cam_curr
                    closest_pt_on_shaft = P_cam_curr + np.dot(vec_to_trocar, current_shaft_dir) * current_shaft_dir
                    
                    rcm_error_vector = WORLD_RCM_POINT - closest_pt_on_shaft
                    rcm_error_meters = np.linalg.norm(rcm_error_vector)
                    rcm_error_mm = rcm_error_meters * 1000.0

                organ_x = pkt.get("organ_x") if pkt else None
                organ_y = pkt.get("organ_y") if pkt else None
                organ_depth = pkt.get("organ_depth_m") if pkt else None
                
                if tip_x is not None and current_depth is not None and organ_x is not None and organ_depth is not None:
                    t_x_cam = (tip_x - cx) * current_depth / fx
                    t_y_cam = (tip_y - cy) * current_depth / fy
                    local_tool = np.array([t_x_cam, t_y_cam, current_depth])
                    world_tool = P_cam_curr + R_cam_to_base @ local_tool
                    
                    o_x_cam = (float(organ_x) - cx) * float(organ_depth) / fx
                    o_y_cam = (float(organ_y) - cy) * float(organ_depth) / fy
                    local_organ = np.array([o_x_cam, o_y_cam, float(organ_depth)])
                    world_organ = P_cam_curr + R_cam_to_base @ local_organ
                    
                    dist_3d = np.linalg.norm(world_tool - world_organ)
                    dist_cm = dist_3d * 100.0
                    collision = bool(dist_3d < SAFE_RADIUS_METERS)
                    safe_status = "[CRITICAL ALERT]" if collision else "[SAFE]"

            if rcm_error_mm >= RCM_HARD_MM:
                if was_chasing:
                    server_request(server_sock, {"command": "STOP"})
                is_chasing = False
                ema_spatial_velocity = np.zeros(6)
                log_str = (f"[SAFETY] RCM constraint violated ({rcm_error_mm:.2f}mm >= "
                           f"{RCM_HARD_MM}mm) — halting motion")
                print(log_str, flush=True)
                try:
                    payload = json.dumps({"collision_alert": True, "dist_cm": float(dist_cm), "rcm_deviation_mm": float(rcm_error_mm), "tracking_state": "HALTED", "log_msg": log_str}).encode()
                    dash_sock.sendto(payload, ("127.0.0.1", UDP_DASHBOARD_PORT))
                except Exception:
                    pass
                elapsed = time.monotonic() - loop_start
                if elapsed < CONTROL_DT:
                    time.sleep(CONTROL_DT - elapsed)
                continue

            if collision:
                server_request(server_sock, {"command": "STOP"})
                try:
                    dash_sock.sendto(b"STOP_ROBOT", ("127.0.0.1", 5006))
                except Exception:
                    pass
                is_chasing = False
                ema_spatial_velocity = np.zeros(6)
                log_str = (
                    f"[CRITICAL HALT] Organ proximity violation ({dist_cm:.2f}cm < "
                    f"{SAFE_RADIUS_METERS*100.0:.1f}cm) — halted R2 & sent STOP_ROBOT to R1"
                )
                print(log_str, flush=True)
                try:
                    payload = json.dumps({
                        "collision_alert": True,
                        "dist_cm": float(dist_cm),
                        "rcm_deviation_mm": float(rcm_error_mm),
                        "tracking_state": "HALTED",
                        "log_msg": log_str,
                    }).encode()
                    dash_sock.sendto(payload, ("127.0.0.1", UDP_DASHBOARD_PORT))
                except Exception:
                    pass
                elapsed = time.monotonic() - loop_start
                if elapsed < CONTROL_DT:
                    time.sleep(CONTROL_DT - elapsed)
                continue

            if not is_chasing:
                if was_chasing:
                    server_request(server_sock, {"command": "STOP"})
                    ema_spatial_velocity = np.zeros(6)
                if tip_x is not None and current_depth is not None:
                    log_str = (
                        f"[DIAG] tip:({tip_x:.0f},{tip_y:.0f}) depth:{current_depth:.3f}m | "
                        f"OrganDist:{dist_cm:.1f}cm {safe_status} | RCM_Err:{rcm_error_mm:.2f}mm | "
                        f"ErrX:{error_px_x:4.0f} ErrY:{error_px_y:4.0f} | Vel:   0mm/s JMax:0.00r/s [RESTING]"
                    )
                    print(log_str, flush=True)
                    try:
                        payload = json.dumps({"collision_alert": collision, "dist_cm": float(dist_cm), "rcm_deviation_mm": float(rcm_error_mm), "tracking_state": "IDLE", "log_msg": log_str}).encode()
                        dash_sock.sendto(payload, ("127.0.0.1", UDP_DASHBOARD_PORT))
                    except Exception:
                        pass
                elapsed = time.monotonic() - loop_start
                if elapsed < CONTROL_DT:
                    time.sleep(CONTROL_DT - elapsed)
                continue

            if R_cam_to_base is None or P_ee_curr is None or J_arm is None:
                elapsed = time.monotonic() - loop_start
                if elapsed < CONTROL_DT:
                    time.sleep(CONTROL_DT - elapsed)
                continue

            img_gain_scale, rcm_comp_scale = get_rcm_adaptive_scales(rcm_error_mm)

            error_norm = np.hypot(error_px_x, error_px_y)
            if error_norm > 0:
                effective_img_gain = IMG_JACOBIAN_GAIN * img_gain_scale
                speed = min(effective_img_gain * error_norm, MAX_PIXEL_VEL)
                u_rate = -speed * (error_px_x / error_norm)
                v_rate = -speed * (error_px_y / error_norm)
            else:
                u_rate = v_rate = 0.0
                
            MAX_DEPTH_VEL = 0.15 
            z_rate = -DEPTH_GAIN * error_depth
            z_rate = max(min(z_rate, MAX_DEPTH_VEL), -MAX_DEPTH_VEL) 

            desired_feature_rate = np.array([u_rate, v_rate, z_rate])
            J_dynamic = get_dynamic_jacobian(tip_x, tip_y, smoothed_depth, fx, fy, cx, cy)
            J_inv = get_damped_inverse(J_dynamic, lambda_damping=0.15)
            
            camera_velocities = J_inv @ desired_feature_rate
            local_opt_vel = np.array([camera_velocities[0], camera_velocities[1], camera_velocities[2]])
            v_cam_world = R_cam_to_base @ local_opt_vel

            if WORLD_RCM_POINT is not None and P_cam_curr is not None:
                r_ee = WORLD_RCM_POINT - P_cam_curr
                r_ee_mag = np.linalg.norm(r_ee)

                if r_ee_mag > 1e-4:
                    r_ee_hat = r_ee / r_ee_mag
                    w_pivot = np.cross(v_cam_world, r_ee) / (r_ee_mag ** 2)
                    v_insertion = np.dot(v_cam_world, r_ee_hat) * r_ee_hat
                    
                    v_cam_desired = v_insertion - np.cross(w_pivot, r_ee)
                    w_cam_desired = w_pivot
                    
                    K_RCM_COMP = BASE_K_RCM_COMP * rcm_comp_scale
                    MAX_RCM_PULL_M_S = BASE_MAX_RCM_PULL_M_S * rcm_comp_scale
                    rcm_correction = K_RCM_COMP * rcm_error_vector
                    rcm_correction_mag = np.linalg.norm(rcm_correction)
                    if rcm_correction_mag > MAX_RCM_PULL_M_S:
                        rcm_correction = rcm_correction * (MAX_RCM_PULL_M_S / rcm_correction_mag)
                    
                    v_cam_desired += rcm_correction
                else:
                    v_cam_desired = v_cam_world
                    w_cam_desired = np.array([0.0, 0.0, 0.0])
            else:
                v_cam_desired = v_cam_world
                w_cam_desired = np.array([0.0, 0.0, 0.0])

            v_ee_link = v_cam_desired - np.cross(w_cam_desired, P_cam_curr - P_ee_curr)
            
            desired_raw_velocity = np.concatenate((v_ee_link, w_cam_desired))
            ema_spatial_velocity = (EMA_ALPHA * desired_raw_velocity) + ((1.0 - EMA_ALPHA) * ema_spatial_velocity)

            try:
                new_joint_values, raw_joint_velocity = compute_joint_step_from_jacobian(
                    J_arm, cmd_joint_values, ema_spatial_velocity, CONTROL_DT
                )
                cmd_joint_values = new_joint_values
            except np.linalg.LinAlgError:
                elapsed = time.monotonic() - loop_start
                if elapsed < CONTROL_DT:
                    time.sleep(CONTROL_DT - elapsed)
                continue

            if np.any(np.isnan(new_joint_values)) or np.any(np.isinf(new_joint_values)):
                elapsed = time.monotonic() - loop_start
                if elapsed < CONTROL_DT:
                    time.sleep(CONTROL_DT - elapsed)
                continue

            ee_speed_mm_s = np.linalg.norm(v_cam_desired) * 1000.0  
            max_j_vel = np.max(np.abs(raw_joint_velocity)) 

            log_str = (f"[DIAG] tip:({tip_x:.0f},{tip_y:.0f}) depth:{current_depth:.3f}m | "
                       f"OrganDist:{dist_cm:.1f}cm {safe_status} | RCM_Err:{rcm_error_mm:.2f}mm "
                       f"(gain x{img_gain_scale:.2f} / comp x{rcm_comp_scale:.2f}) | "
                       f"ErrX:{error_px_x:4.0f} ErrY:{error_px_y:4.0f} | "
                       f"Vel:{ee_speed_mm_s:4.0f}mm/s JMax:{max_j_vel:4.2f}r/s [CHASING]")
            print(log_str, flush=True)
            try:
                payload = json.dumps({"collision_alert": collision, "dist_cm": float(dist_cm), "rcm_deviation_mm": float(rcm_error_mm), "tracking_state": "CHASING", "log_msg": log_str}).encode()
                dash_sock.sendto(payload, ("127.0.0.1", UDP_DASHBOARD_PORT))
            except Exception:
                pass

            # Stream joint step to Robot 2 in Isaac Sim (port 5013)
            server_request(
                server_sock,
                {
                    "command": "STEP_JOINTS",
                    "joint_positions": new_joint_values.tolist(),
                    "dt": CONTROL_DT
                }
            )

            elapsed = time.monotonic() - loop_start
            if elapsed < CONTROL_DT:
                time.sleep(CONTROL_DT - elapsed)

    finally:
        udp.sock.close()
        dash_sock.close()


if __name__ == '__main__':
    control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    control_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    control_sock.bind(("0.0.0.0", UDP_PORT_IBVS))

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    print("IBVS (Strict Jacobian + Analytical RCM + RCM Deviation Tracking) Standalone Client loaded.", flush=True)

    while True:
        print(f"\nWaiting for 'START_IBVS' signal from dashboard on port {UDP_PORT_IBVS}...", flush=True)
        control_sock.setblocking(True)
        data, addr = control_sock.recvfrom(1024)
        command = data.decode("utf-8", errors="ignore").strip()

        if command == "START_IBVS":
            main(control_sock, server_sock)
        elif command == "STOP_ROBOT":
            server_request(server_sock, {"command": "STOP"})
            print("Received STOP signal while idle. Ready for next command.", flush=True)