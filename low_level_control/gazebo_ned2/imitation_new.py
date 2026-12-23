#!/usr/bin/env python3
import sys
import time
import math
import json
import rospy
import socket 
import moveit_commander
from collections import deque
from tf.transformations import quaternion_from_euler, euler_from_quaternion

from config import *
from network import UDPReceiver
import geometry_msgs.msg

from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import PositionIKRequest
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

# ==========================================
# 3D TRACKING CONFIGURATION (Webcam -> Robot)
# ==========================================
DELAY_FRAMES           = 2     
WARMUP_DURATION        = 2.0   
DETECTION_LOST_TIMEOUT = 1.0   
BUFFER_RESET_TIMEOUT   = 2.0   

# --- TOOL CONFIGURATION ---
TOOL_LENGTH_M = 0.10  # 10 cm virtual tool

# --- WORKSPACE LIMITS (Safety Clamps) ---
ROBOT_X_MIN = 0.15     
ROBOT_X_MAX = 0.45     
ROBOT_Y_MIN = -0.25    
ROBOT_Y_MAX = 0.25     
ROBOT_Z_MIN = 0.10     
ROBOT_Z_MAX = 0.45     

MAX_YAW_DEG   = 144.0
MAX_YAW       = math.radians(MAX_YAW_DEG)
MAX_PITCH_DEG = 80.0   
MAX_PITCH     = math.radians(MAX_PITCH_DEG)
IK_TIMEOUT_SEC = 0.08

# --- SIGNAL FILTER ALPHAS (0.0 to 1.0) ---
ALPHA_XY = 0.40
ALPHA_Z  = 0.15
HOME_JOINT_VALUES = [0.0, 0.0, 0.0, 0.0, -1.5, 0.0]

UDP_DASHBOARD_PORT = 5008 

def get_metric_cam_space(u, v, depth_m, fx, fy, cx, cy):
    x_metric = ((u - cx) * depth_m) / fx
    y_metric = ((v - cy) * depth_m) / fy
    z_metric = depth_m
    return x_metric, y_metric, z_metric

def calculate_1to1_pose(curr_tip_x, curr_tip_y, curr_tip_depth,
                        curr_base_x, curr_base_y, curr_base_depth,
                        anchor_cam_pos, safe_start_pos, fx, fy, cx, cy):
    
    # 1. TRANSLATION (XYZ POSITION)
    curr_base_m_x, curr_base_m_y, curr_base_m_z = get_metric_cam_space(curr_base_x, curr_base_y, curr_base_depth, fx, fy, cx, cy)
    curr_tip_m_x, curr_tip_m_y, curr_tip_m_z = get_metric_cam_space(curr_tip_x, curr_tip_y, curr_tip_depth, fx, fy, cx, cy)
    
    delta_m_x = curr_tip_m_x - anchor_cam_pos['x']
    delta_m_y = curr_tip_m_y - anchor_cam_pos['y']
    delta_m_z = curr_tip_m_z - anchor_cam_pos['z']
    
    # Strict Top-Down Mapping
    target_x = safe_start_pos['x'] - delta_m_y 
    target_y = safe_start_pos['y'] - delta_m_x 
    target_z = safe_start_pos['z'] - delta_m_z 
    
    # 2. ORIENTATION (RAW HAND ANGLES)
    vec_cam_x = curr_tip_m_x - curr_base_m_x
    vec_cam_y = curr_tip_m_y - curr_base_m_y
    vec_depth = curr_tip_m_z - curr_base_m_z
    
    hand_yaw = math.atan2(-vec_cam_x, -vec_cam_y) 
    hand_pitch = math.atan2(-vec_depth, math.hypot(vec_cam_x, vec_cam_y))
    
    hand_yaw = 0 # Comment this out when you get true base detection
    
    return target_x, target_y, target_z, hand_pitch, hand_yaw

def main(control_sock):
    print("Connecting to Robot and ROS services...")

    arm = moveit_commander.MoveGroupCommander("arm")
    arm.set_workspace([-0.5, -0.5, 0.0, 0.5, 0.5, 0.5]) 
    rospy.sleep(1)

    stream_pub = rospy.Publisher(
        '/niryo_robot_follow_joint_trajectory_controller/command',
        JointTrajectory, queue_size=1)
    rospy.sleep(0.5)

    # Move to Imitation HOME pose once when START_IMITATION is triggered (bypass MoveIt checks)
    print(f"Forcing motors to Imitation HOME position: {HOME_JOINT_VALUES}...")
    msg = JointTrajectory()
    msg.joint_names = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
    pt = JointTrajectoryPoint()
    pt.positions = list(HOME_JOINT_VALUES)
    pt.time_from_start = rospy.Duration(3.0)
    msg.points = [pt]
    stream_pub.publish(msg)
    rospy.sleep(3.5)
    print("Reached Imitation HOME position.")

    rospy.wait_for_service('compute_ik')
    compute_ik = rospy.ServiceProxy('compute_ik', GetPositionIK)

    udp = UDPReceiver(5010)
    dash_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    path_buffer = deque()

    print("\n=== LIVE 1:1 METRIC TRACKING ACTIVE ===")
    
    # Dynamic Camera Defaults (Will be instantly updated by UDP stream)
    fx, fy, cx, cy = 415.0, 415.0, 240.0, 160.0
    
    anchor_cam_pos = {'x': 0.0, 'y': 0.0, 'z': 0.0}
    safe_start_pos = {'x': 0.0, 'y': 0.0, 'z': 0.0}
    
    initial_yaw = 0.0
    initial_pitch = 0.0
    first_detect_time = None
    rate = rospy.Rate(20)  

    # 1. Wait for SAM to lock onto the instrument
    while not rospy.is_shutdown():
        control_sock.setblocking(False)
        try:
            data, _ = control_sock.recvfrom(1024)
            if data.decode() == "STOP_ROBOT":
                udp.sock.close()
                dash_sock.close()
                return
        except BlockingIOError: pass

        pkt = udp.latest()
        if pkt is not None:
            if "fx" in pkt:
                fx, fy, cx, cy = pkt["fx"], pkt["fy"], pkt["cx"], pkt["cy"]
                
            if pkt.get("detected", False):
                base_x, base_y = pkt.get("base_x"), pkt.get("base_y")
                tip_depth = pkt.get("depth_m", 0.5)
                base_depth = pkt.get("base_depth", tip_depth) 

                if base_x is not None and base_y is not None:
                    if first_detect_time is None:
                        first_detect_time = time.time()
                        print(f"Instrument found! Stabilizing for {WARMUP_DURATION}s...")

                    if time.time() - first_detect_time >= WARMUP_DURATION:
                        _, _, _, initial_pitch, initial_yaw = calculate_1to1_pose(
                            pkt["tip_x"], pkt["tip_y"], tip_depth, base_x, base_y, base_depth, 
                            {'x':0, 'y':0, 'z':0}, safe_start_pos, fx, fy, cx, cy)
                        print(f"Hand Anchor Acquired! Initial Pitch: {math.degrees(initial_pitch):.1f}°, Yaw: {math.degrees(initial_yaw):.1f}°")
                        break
        rate.sleep()

    # 2. Grab the robot's true physical state
    start_pose = arm.get_current_pose().pose
    
    # Convert Robot's starting quaternion to Euler angles
    q_start = [start_pose.orientation.x, start_pose.orientation.y, start_pose.orientation.z, start_pose.orientation.w]
    rob_roll, rob_pitch, rob_yaw = euler_from_quaternion(q_start)
    
    # Calculate exactly where the robot's virtual TIP is right now
    tip_start_x = start_pose.position.x + (TOOL_LENGTH_M * math.cos(rob_yaw) * math.cos(rob_pitch))
    tip_start_y = start_pose.position.y + (TOOL_LENGTH_M * math.sin(rob_yaw) * math.cos(rob_pitch))
    tip_start_z = start_pose.position.z + (TOOL_LENGTH_M * math.sin(rob_pitch))
    
    safe_start_pos['x'] = tip_start_x
    safe_start_pos['y'] = tip_start_y
    safe_start_pos['z'] = tip_start_z
    print(f"Robot anchor locked at virtual TIP position (X:{safe_start_pos['x']:.2f}, Y:{safe_start_pos['y']:.2f}, Z:{safe_start_pos['z']:.2f})")
    
    # 3. Lock the camera's baseline reading
    rospy.sleep(0.5) 
    while not rospy.is_shutdown():
        pkt = udp.latest()
        if pkt is not None:
            if "fx" in pkt:
                fx, fy, cx, cy = pkt["fx"], pkt["fy"], pkt["cx"], pkt["cy"]
                
            if pkt.get("detected", False):
                t_x, t_y = pkt.get("tip_x"), pkt.get("tip_y")
                t_d = pkt.get("depth_m", 0.5)
                if t_x is not None:
                    a_x, a_y, a_z = get_metric_cam_space(t_x, t_y, t_d, fx, fy, cx, cy)
                    anchor_cam_pos['x'], anchor_cam_pos['y'], anchor_cam_pos['z'] = a_x, a_y, a_z
                    print(f"Camera anchor locked! Starting Z-Depth: {a_z:.2f}m")
                    break
        rate.sleep()

    print("\nRobot is fully aligned. Starting live metric tracking loop...\n")

    last_base_x = last_base_y = last_base_depth = None
    last_valid_time = time.time()
    last_pub_time = time.time()
    
    s_tx = s_ty = s_bx = s_by = s_d = s_bd = None
    control_sock.setblocking(False)

    while not rospy.is_shutdown():
        try:
            data, _ = control_sock.recvfrom(1024)
            if data.decode() == "STOP_ROBOT": break 
        except BlockingIOError: pass 

        pkt = udp.latest()
        valid_detection = False

        if pkt is not None:
            # Dynamically update math from UDP
            if "fx" in pkt:
                fx, fy, cx, cy = pkt["fx"], pkt["fy"], pkt["cx"], pkt["cy"]
                
            if pkt.get("detected", False):
                tip_x, tip_y = pkt["tip_x"], pkt["tip_y"]
                
                # Explicitly handle 'None' values sent over JSON
                raw_tip_d = pkt.get("depth_m")
                tip_depth = raw_tip_d if raw_tip_d is not None else 0.5
                
                base_x = pkt.get("base_x") if pkt.get("base_x") is not None else last_base_x
                base_y = pkt.get("base_y") if pkt.get("base_y") is not None else last_base_y
                
                raw_base_d = pkt.get("base_depth")
                base_depth = raw_base_d if raw_base_d is not None else tip_depth
                if base_x is not None and base_y is not None:
                    last_base_x, last_base_y, last_base_depth = base_x, base_y, base_depth
                    last_valid_time = time.time()
                    valid_detection = True

        if valid_detection:
            if s_tx is None:
                s_tx, s_ty, s_bx, s_by, s_d, s_bd = tip_x, tip_y, base_x, base_y, tip_depth, base_depth
            else:
                dist_normal = math.hypot(tip_x - s_tx, tip_y - s_ty)
                dist_flipped = math.hypot(base_x - s_tx, base_y - s_ty)
                if dist_flipped < dist_normal and dist_flipped < 50:
                    tip_x, base_x = base_x, tip_x
                    tip_y, base_y = base_y, tip_y

                s_tx = ALPHA_XY * tip_x + (1 - ALPHA_XY) * s_tx
                s_ty = ALPHA_XY * tip_y + (1 - ALPHA_XY) * s_ty
                s_bx = ALPHA_XY * base_x + (1 - ALPHA_XY) * s_bx
                s_by = ALPHA_XY * base_y + (1 - ALPHA_XY) * s_by
                s_d  = ALPHA_Z * tip_depth + (1 - ALPHA_Z) * s_d
                s_bd = ALPHA_Z * base_depth + (1 - ALPHA_Z) * s_bd

            # target_x, y, z = Target TIP positions. hand_pitch, yaw = Raw camera angles.
            target_x, target_y, target_z, hand_pitch, hand_yaw = calculate_1to1_pose(
                s_tx, s_ty, s_d, s_bx, s_by, s_bd, 
                anchor_cam_pos, safe_start_pos, fx, fy, cx, cy
            )
            
            # --- APPLY RELATIVE DELTAS ---
            # We apply how much the hand moved to the Robot's original orientation
            exec_pitch = rob_pitch + (hand_pitch - initial_pitch)
            exec_yaw = rob_yaw + (hand_yaw - initial_yaw)
            
            exec_pitch = max(-MAX_PITCH, min(exec_pitch, MAX_PITCH))
            exec_yaw = max(-MAX_YAW, min(exec_yaw, MAX_YAW))

            path_buffer.append((target_x, target_y, target_z, exec_pitch, exec_yaw, s_tx, s_ty, s_bx, s_by, s_d, s_bd))

        else:
            if time.time() - last_valid_time > BUFFER_RESET_TIMEOUT:
                path_buffer.clear()
                s_tx = None  

        if len(path_buffer) > DELAY_FRAMES:
            exec_x, exec_y, exec_z, exec_pitch, exec_yaw, out_tx, out_ty, out_bx, out_by, out_td, out_bd = path_buffer.popleft()

            # New correct line (using tx, ty, td for the TIP):
            h_x, h_y, h_z = get_metric_cam_space(out_tx, out_ty, out_td, fx, fy, cx, cy)
            human_move_cm = math.sqrt((h_x - anchor_cam_pos['x'])**2 + 
                                      (h_y - anchor_cam_pos['y'])**2 + 
                                      (h_z - anchor_cam_pos['z'])**2) * 100.0

            robot_move_cm = math.sqrt((exec_x - safe_start_pos['x'])**2 + 
                                      (exec_y - safe_start_pos['y'])**2 + 
                                      (exec_z - safe_start_pos['z'])**2) * 100.0

            # Generate target orientation using the Robot's original roll to prevent twists
            dynamic_quat = quaternion_from_euler(rob_roll, exec_pitch, exec_yaw)
            target_pose = geometry_msgs.msg.Pose()
            
            # --- MATHEMATICAL TOOL OFFSET ---
            # Calculate where the robot's WRIST needs to be to place the 10cm TOOL TIP 
            # at the requested exec_x, exec_y, exec_z coordinates.
            wrist_x = exec_x - (TOOL_LENGTH_M * math.cos(exec_yaw) * math.cos(exec_pitch))
            wrist_y = exec_y - (TOOL_LENGTH_M * math.sin(exec_yaw) * math.cos(exec_pitch))
            wrist_z = exec_z - (TOOL_LENGTH_M * math.sin(exec_pitch))
            
            # Clamp the calculated WRIST position to the physical safety limits
            wrist_x = max(ROBOT_X_MIN, min(wrist_x, ROBOT_X_MAX))
            wrist_y = max(ROBOT_Y_MIN, min(wrist_y, ROBOT_Y_MAX))
            wrist_z = max(ROBOT_Z_MIN, min(wrist_z, ROBOT_Z_MAX))
            
            target_pose.position.x = wrist_x
            target_pose.position.y = wrist_y
            target_pose.position.z = wrist_z

            target_pose.orientation.x = dynamic_quat[0]
            target_pose.orientation.y = dynamic_quat[1]
            target_pose.orientation.z = dynamic_quat[2]
            target_pose.orientation.w = dynamic_quat[3]

            ik_req = PositionIKRequest()
            ik_req.group_name = "arm"
            ik_req.pose_stamped.header.frame_id = "world"
            ik_req.pose_stamped.pose = target_pose
            ik_req.avoid_collisions = False
            ik_req.timeout = rospy.Duration(IK_TIMEOUT_SEC)

            try:
                ik_resp = compute_ik(ik_req)
                if ik_resp.error_code.val == 1: 
                    target_joints = ik_resp.solution.joint_state.position[:6]
                    
                    if time.time() - last_pub_time > 0.1:
                        msg = JointTrajectory()
                        msg.header.stamp = rospy.Time.now()
                        msg.header.frame_id = "world"
                        msg.joint_names = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
                        pt = JointTrajectoryPoint()
                        pt.positions = list(target_joints)
                        pt.time_from_start = rospy.Duration(0.15) 
                        msg.points = [pt]
                        stream_pub.publish(msg)
                        last_pub_time = time.time()
                        
                        print("\n--------------------------------------------------")
                        print(f"[SUCCESS] Shift -> Human: {human_move_cm:.1f}cm | Robot: {robot_move_cm:.1f}cm")
                        print(f" HUMAN  -> Tip: (X:{int(out_tx)}, Y:{int(out_ty)}, Z:{out_td:.2f}m) | Base: (X:{int(out_bx)}, Y:{int(out_by)}, Z:{out_bd:.2f}m)")
                        print(f" GAZEBO -> Tip: (X:{exec_x:.2f}, Y:{exec_y:.2f}, Z:{exec_z:.2f}m) | Wrist: (X:{wrist_x:.2f}, Y:{wrist_y:.2f}, Z:{wrist_z:.2f}m)")
                        
                        log_str = (f"[IMITATION] Shift H:{human_move_cm:.1f}cm R:{robot_move_cm:.1f}cm | "
           f"H_Tip(px:{int(out_tx)},{int(out_ty)} Z:{out_td:.2f}m) | "
           f"R_Tip(X:{exec_x:.2f}, Y:{exec_y:.2f}, Z:{exec_z:.2f})")
                        try:
                            payload = json.dumps({"log_msg": log_str}).encode()
                            dash_sock.sendto(payload, ("127.0.0.1", UDP_DASHBOARD_PORT))
                        except Exception: pass

                else:
                    log_str = f"[IK ERROR] Cannot reach! Error: {ik_resp.error_code.val}. Human Tip Z:{out_td:.2f}m"
                    print(log_str)
                    try:
                        payload = json.dumps({"log_msg": log_str}).encode()
                        dash_sock.sendto(payload, ("127.0.0.1", UDP_DASHBOARD_PORT))
                    except Exception: pass

            except rospy.ServiceException: pass
        
        rate.sleep()

    print("\nTracking Stopped.")
    arm.stop()
    udp.sock.close() 
    dash_sock.close()

if __name__ == '__main__':
    moveit_commander.roscpp_initialize(sys.argv)
    
    rospy.init_node('tip_tracker_live_pbvs_imitation', anonymous=True, log_level=rospy.ERROR)
    
    control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    control_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    control_sock.bind(("127.0.0.1", 5006))
    print("3D 1:1 Metric Imitation script loaded. ROS initialized.")

    waiting_logged = False
    while not rospy.is_shutdown():
        if not waiting_logged:
            print("\nWaiting for 'START_IMITATION' signal from dashboard on port 5006...")
            waiting_logged = True
        control_sock.settimeout(0.5)
        try:
            data, addr = control_sock.recvfrom(1024)
        except socket.timeout:
            continue
        waiting_logged = False
        if data.decode() == "START_IMITATION": main(control_sock)