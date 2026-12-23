#!/usr/bin/env python3
"""
Jacobian-based incremental 3D IBVS tracking controller for the Niryo Ned2.
Uses a Strict Standard Image Jacobian based on live depth data.
INCLUDES: Closed-Form Analytical Solver for Remote Center of Motion (RCM)
with Real-Time Active Drift Compensation.
"""

import sys
import time
import socket
import math
import json
import numpy as np
import rospy
import moveit_commander
import tf.transformations as tf_trans
import tf

from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from config import *
from network import UDPReceiver
from ros_helpers import make_pose

# --- PORT CONFIGURATION PIPELINE ---
UDP_BRIDGE_PORT = UDP_LISTEN_PORT
UDP_DASHBOARD_PORT = UDP_DASHBOARD_PORT

# ----------------------------------------------------------------------
# SAFETY / TUNING CONSTANTS
# ----------------------------------------------------------------------
MAX_JOINT_SPEED_RAD_S = 0.8
CONTROL_DT = 0.05
JOINT_NAMES = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']

HOME_JOINT_VALUES = [0.0, 1.0, 0.0, 0.0, -1.0, 0.0]

INITIAL_INSERTION_DEPTH_M = -0.075

IMG_JACOBIAN_GAIN = 2.0
DEPTH_GAIN = 1.0
SAFE_RADIUS_METERS = 0.04

RCM_WARN_MM         = 3.0    
RCM_HARD_MM         = 8.0    
RCM_MAX_COMP_SCALE  = 3.0    
RCM_MIN_GAIN_SCALE  = 0.25   

BASE_K_RCM_COMP        = 6.0
BASE_MAX_RCM_PULL_M_S  = 0.015

WORLD_RCM_POINT = None

# ---------------------------------------------------------------------
# STRICT DYNAMIC ANALYTICAL JACOBIAN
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
    return np.linalg.solve(J.T @ J + (lambda_damping**2) * I, J.T)

def clamp_joint_velocity(joint_velocity, max_speed=MAX_JOINT_SPEED_RAD_S):
    max_vel = np.max(np.abs(joint_velocity))
    if max_vel > max_speed:
        scaling_factor = max_speed / max_vel
        return joint_velocity * scaling_factor
    return joint_velocity

def get_jacobian(arm, joint_values):
    return np.array(arm.get_jacobian_matrix(list(joint_values)))

def compute_joint_step(arm, current_joint_values, desired_spatial_velocity, dt):
    J = get_jacobian(arm, current_joint_values)
    damping = 0.01
    JT = J.T
    A = J @ JT + (damping ** 2) * np.eye(6)
    joint_velocity = JT @ np.linalg.solve(A, desired_spatial_velocity)
    joint_velocity = clamp_joint_velocity(joint_velocity)
    new_joint_values = np.array(current_joint_values) + joint_velocity * dt
    return new_joint_values, joint_velocity

def publish_joint_trajectory(stream_pub, joint_values, dt):
    msg = JointTrajectory()
    msg.joint_names = JOINT_NAMES
    pt = JointTrajectoryPoint()
    pt.positions = list(joint_values)
    pt.time_from_start = rospy.Duration(dt)
    msg.points = [pt]
    stream_pub.publish(msg)

def get_rcm_adaptive_scales(rcm_error_mm):
    if rcm_error_mm <= RCM_WARN_MM:
        return 1.0, 1.0
    span = max(RCM_HARD_MM - RCM_WARN_MM, 1e-6)
    t = min((rcm_error_mm - RCM_WARN_MM) / span, 1.0)  
    img_gain_scale = 1.0 - t * (1.0 - RCM_MIN_GAIN_SCALE)
    rcm_comp_scale = 1.0 + t * (RCM_MAX_COMP_SCALE - 1.0)
    return img_gain_scale, rcm_comp_scale

def main(control_sock):
    global WORLD_RCM_POINT

    print("Connecting to Niryo Ned 2 and ROS services...")
    arm = moveit_commander.MoveGroupCommander("arm")
    rospy.sleep(1)
    
    moveit_ee_link = arm.get_end_effector_link()
    print(f"MoveIt active End-Effector Link: {moveit_ee_link}")

    print("Setting up Trajectory Streamer...")
    stream_pub = rospy.Publisher(
        '/niryo_robot_follow_joint_trajectory_controller/command',
        JointTrajectory, queue_size=1
    )
    rospy.sleep(0.5)

    # Move to Tracking HOME pose once when START_IBVS is triggered (bypass MoveIt checks)
    print(f"Forcing motors to Tracking HOME position: {HOME_JOINT_VALUES}...")
    publish_joint_trajectory(stream_pub, HOME_JOINT_VALUES, 3.0)
    rospy.sleep(3.5)
    print("Reached Tracking HOME position.")
    WORLD_RCM_POINT = None

    udp = UDPReceiver(UDP_BRIDGE_PORT)
    dash_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    print(f"Listening for tip + depth coordinates on UDP port {UDP_BRIDGE_PORT}...")
    control_sock.setblocking(False)

    def check_stop():
        try:
            data, _ = control_sock.recvfrom(1024)
            if data.decode() == "STOP_ROBOT":
                return True
        except BlockingIOError:
            pass
        return False

    pkt = None
    while pkt is None and not rospy.is_shutdown():
        if check_stop():
            print("\nStop signal received! Exiting...")
            udp.sock.close()
            dash_sock.close()
            return
        pkt = udp.latest()
        time.sleep(0.1)

    if rospy.is_shutdown():
        udp.sock.close()
        dash_sock.close()
        return

    print("First packet received -- calibrating target true depth for 3s...")
    warmup_end = time.time() + 3.0
    last_packet_time = time.time()

    depth_samples = []

    while time.time() < warmup_end and not rospy.is_shutdown():
        if check_stop():
            return
        p = udp.latest()
        if p and p.get("detected", False):
            d_val = p.get("depth_m")
            if d_val is not None and d_val > 0:
                depth_samples.append(d_val)
            last_packet_time = time.time()
        time.sleep(0.05)

    if len(depth_samples) == 0:
        target_depth = 0.15
    else:
        target_depth = np.median(depth_samples)

    print(f"IBVS Target Baseline Depth Locked: {target_depth:.4f} meters")

    # --- RCM WORLD COORDINATE LOCK ---
    tf_listener = tf.TransformListener()
    rospy.sleep(1.0) 

    if WORLD_RCM_POINT is None:
        print("Locking Remote Center of Motion (Trocar) coordinate in World Space for the FIRST time...")
        try:
            (trans, rot) = tf_listener.lookupTransform('base_link', 'custom_camera_optical_link', rospy.Time(0))
            R_cam_to_base_init = tf_trans.quaternion_matrix(rot)[:3, :3]
            P_cam_init = np.array(trans)
            
            WORLD_RCM_POINT = P_cam_init + R_cam_to_base_init @ np.array([0.0, 0.0, INITIAL_INSERTION_DEPTH_M])
            print(f"RCM Locked at World Coordinates: {WORLD_RCM_POINT}")
        except Exception as e:
            print(f"[ERROR] Could not lock RCM: {e}. RCM constraint disabled.")
    else:
        print(f"Resuming with previously locked RCM point: {WORLD_RCM_POINT}")

    print("\n=== LIVE 3D RCM-IBVS STREAMING ACTIVE. Ctrl+C to stop. ===\n")

    rate = rospy.Rate(int(1.0 / CONTROL_DT))
    
    is_chasing = False
    was_chasing = False   
    
    # Initialize defaults to prevent errors on startup
    fx = fy = 381.4
    cx = 320.0
    cy = 240.0
    img_width = cx * 2.0
    INNER_RADIUS_PX = img_width * 0.10
    OUTER_RADIUS_PX = img_width * 0.175
    
    DEPTH_INNER_TOL_M = 0.015
    DEPTH_OUTER_TOL_M = 0.03
    
    MAX_PLAUSIBLE_PIXEL_JUMP = 60
    FRAMES_TO_VERIFY_JUMP = 4       
    jump_verify_counter = 0
    candidate_tip_x = candidate_tip_y = None
    prev_tip_x = prev_tip_y = None
    
    cmd_joint_values = np.array(arm.get_current_joint_values())
    
    smoothed_depth = target_depth
    ema_spatial_velocity = np.zeros(6) 
    EMA_ALPHA = 0.3 

    while not rospy.is_shutdown():
        if check_stop():
            break

        pkt = udp.latest()
        was_chasing = is_chasing  

        tip_x = tip_y = area = current_depth = None
        error_px_x = error_px_y = error_depth = 0.0
        
        rcm_error_mm = 0.0
        rcm_error_vector = np.array([0.0, 0.0, 0.0])

        if pkt is None:
            if time.time() - last_packet_time > UDP_TIMEOUT:
                is_chasing = False
            else:
                rate.sleep()
                continue
        else:
            last_packet_time = time.time()
            tip_x = pkt.get("tip_x")
            tip_y = pkt.get("tip_y")
            area = pkt.get("bbox_area", 0)
            current_depth = pkt.get("depth_m")
            
            # --- DYNAMICALLY UPDATE CAMERA PARAMETERS ---
            if "fx" in pkt:
                fx = pkt["fx"]
                fy = pkt["fy"]
                cx = pkt["cx"]
                cy = pkt["cy"]
                
                # Extract dimensions with a safe fallback
                IMG_WIDTH = pkt.get("img_width", cx * 2.0)
                IMG_HEIGHT = pkt.get("img_height", cy * 2.0)
                
                # Dynamically update safety radii based on the true width
                INNER_RADIUS_PX = IMG_WIDTH * 0.10
                OUTER_RADIUS_PX = IMG_WIDTH * 0.175

            if current_depth is not None and pkt.get("detected", False):
                if current_depth > 10.0:
                    is_chasing = False
                    rate.sleep()
                    continue
                
                ALPHA = 0.2 
                smoothed_depth = (ALPHA * current_depth) + ((1.0 - ALPHA) * smoothed_depth)

            if area < MIN_VALID_AREA or not pkt.get("detected", False) or current_depth is None:
                is_chasing = False
                
            else:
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

                if is_chasing:
                    if dist_from_center < INNER_RADIUS_PX and abs(error_depth) < DEPTH_INNER_TOL_M:
                        is_chasing = False
                else:
                    if dist_from_center > OUTER_RADIUS_PX or abs(error_depth) > DEPTH_OUTER_TOL_M:
                        is_chasing = True
                        cmd_joint_values = np.array(arm.get_current_joint_values())

        dist_cm = 0.0
        collision = False
        safe_status = "[WAITING FOR ORGAN]"
        R_cam_to_base = None
        P_cam_curr = None
        P_ee_curr = None

        try:
            (trans_cam, rot_cam) = tf_listener.lookupTransform('base_link', 'custom_camera_optical_link', rospy.Time(0))
            P_cam_curr = np.array(trans_cam)
            R_cam_to_base = tf_trans.quaternion_matrix(rot_cam)[:3, :3]
            
            (trans_ee, _) = tf_listener.lookupTransform('base_link', moveit_ee_link, rospy.Time(0))
            P_ee_curr = np.array(trans_ee)
            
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
                world_tool = np.array(trans_cam) + R_cam_to_base @ local_tool
                
                o_x_cam = (organ_x - cx) * organ_depth / fx
                o_y_cam = (organ_y - cy) * organ_depth / fy
                local_organ = np.array([o_x_cam, o_y_cam, organ_depth])
                world_organ = np.array(trans_cam) + R_cam_to_base @ local_organ
                
                dist_3d = np.linalg.norm(world_tool - world_organ)
                dist_cm = dist_3d * 100.0
                collision = bool(dist_3d < SAFE_RADIUS_METERS)
                safe_status = "[CRITICAL ALERT]" if collision else "[SAFE]"

        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            pass 

        if rcm_error_mm >= RCM_HARD_MM:
            if was_chasing:
                arm.stop()
            is_chasing = False
            log_str = (f"[SAFETY] RCM constraint violated ({rcm_error_mm:.2f}mm >= "
                       f"{RCM_HARD_MM}mm) — halting motion")
            print(log_str)
            try:
                payload = json.dumps({"collision_alert": True, "dist_cm": float(dist_cm), "log_msg": log_str}).encode()
                dash_sock.sendto(payload, ("127.0.0.1", UDP_DASHBOARD_PORT))
            except Exception: pass
            rate.sleep()
            continue

        if not is_chasing:
            if was_chasing: arm.stop()
            if tip_x is not None and current_depth is not None:
                log_str = f"[DIAG] tip:({tip_x:.0f},{tip_y:.0f}) depth:{current_depth:.3f}m | OrganDist:{dist_cm:.1f}cm {safe_status} | RCM_Err:{rcm_error_mm:.2f}mm | ErrX:{error_px_x:4.0f} ErrY:{error_px_y:4.0f} | Vel:   0mm/s JMax:0.00r/s [RESTING]"
                print(log_str)
                try:
                    payload = json.dumps({"collision_alert": collision, "dist_cm": float(dist_cm), "log_msg": log_str}).encode()
                    dash_sock.sendto(payload, ("127.0.0.1", UDP_DASHBOARD_PORT))
                except Exception: pass
            rate.sleep()
            continue

        if R_cam_to_base is None or P_ee_curr is None:
            rate.sleep()
            continue

        img_gain_scale, rcm_comp_scale = get_rcm_adaptive_scales(rcm_error_mm)

        error_norm = np.hypot(error_px_x, error_px_y)
        if error_norm > 0:
            MAX_PIXEL_VEL = 80.0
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
            new_joint_values, raw_joint_velocity = compute_joint_step(
                arm, cmd_joint_values, ema_spatial_velocity, CONTROL_DT
            )
            cmd_joint_values = new_joint_values

        except np.linalg.LinAlgError:
            rate.sleep()
            continue

        if np.any(np.isnan(new_joint_values)) or np.any(np.isinf(new_joint_values)):
            rate.sleep()
            continue

        ee_speed_mm_s = np.linalg.norm(v_cam_desired) * 1000.0  
        max_j_vel = np.max(np.abs(raw_joint_velocity)) 

        log_str = (f"[DIAG] tip:({tip_x:.0f},{tip_y:.0f}) depth:{current_depth:.3f}m | "
                   f"OrganDist:{dist_cm:.1f}cm {safe_status} | RCM_Err:{rcm_error_mm:.2f}mm "
                   f"(gain x{img_gain_scale:.2f} / comp x{rcm_comp_scale:.2f}) | "
                   f"ErrX:{error_px_x:4.0f} ErrY:{error_px_y:4.0f} | "
                   f"Vel:{ee_speed_mm_s:4.0f}mm/s JMax:{max_j_vel:4.2f}r/s [CHASING]")
        print(log_str)
        try:
            payload = json.dumps({"collision_alert": collision, "dist_cm": float(dist_cm), "log_msg": log_str}).encode()
            dash_sock.sendto(payload, ("127.0.0.1", UDP_DASHBOARD_PORT))
        except Exception: pass

        publish_joint_trajectory(stream_pub, new_joint_values, CONTROL_DT)
        rate.sleep()

if __name__ == '__main__':
    moveit_commander.roscpp_initialize(sys.argv)
    rospy.init_node('tip_tracker_live_ibvs_dynamic', anonymous=True, log_level=rospy.ERROR)

    control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    control_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    control_sock.bind(("127.0.0.1", UDP_PORT_IBVS))
    print("IBVS (Strict Jacobian + Analytical RCM + RCM Deviation Tracking) script loaded. ROS initialized.")

    waiting_logged = False
    while not rospy.is_shutdown():
        if not waiting_logged:
            print(f"\nWaiting for 'START_IBVS' signal from dashboard on port {UDP_PORT_IBVS}...")
            waiting_logged = True
        control_sock.settimeout(0.5)
        try:
            data, addr = control_sock.recvfrom(1024)
        except socket.timeout:
            continue
        waiting_logged = False
        command = data.decode()

        if command == "START_IBVS":
            main(control_sock)
        elif command == "STOP_ROBOT":
            print("Received STOP signal while idle. Ready for next command.")