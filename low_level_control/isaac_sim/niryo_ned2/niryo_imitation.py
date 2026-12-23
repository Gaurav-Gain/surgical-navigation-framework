import time
import math
import json
import socket
import numpy as np
from collections import deque

# ============================================================
# CONFIGURATION
# ============================================================

# Isaac Sim Server UDP Connection
SERVER_IP = "127.0.0.1"
SERVER_PORT = 5012
SERVER_TIMEOUT_SEC = 0.5

# Rod offset from hand_link along local +Z
ROD_LENGTH = 0.10
ROD_TIP_LOCAL_FROM_HAND = np.array([0.0, 0.0, ROD_LENGTH], dtype=float)

# Tracking parameters retained from the original Gazebo implementation
DELAY_FRAMES = 2
WARMUP_DURATION = 2.0
DETECTION_LOST_TIMEOUT = 1.0
BUFFER_RESET_TIMEOUT = 2.0

# Original Gazebo workspace limits (applied to wrist/hand target)
ROBOT_X_MIN, ROBOT_X_MAX = 0.15, 0.45
ROBOT_Y_MIN, ROBOT_Y_MAX = -0.25, 0.25
ROBOT_Z_MIN, ROBOT_Z_MAX = 0.10, 0.45

MAX_YAW = math.radians(144.0)
MAX_PITCH = math.radians(80.0)

# Original Gazebo smoothing parameters
ALPHA_XY = 0.40
ALPHA_Z = 0.15

UDP_TRACKING_PORT = 5010
UDP_CONTROL_PORT = 5006
UDP_DASHBOARD_PORT = 5008
DASHBOARD_HOST = "127.0.0.1"

# Original ROS loop ran at 20 Hz and published at most every 0.1 s with 0.15 s trajectory duration
TRACKING_LOOP_PERIOD_SEC = 0.05  # 20 Hz tracking loop
CONTROL_PERIOD_SEC = 0.10        # 10 Hz robot command rate
TRAJECTORY_DURATION_SEC = 0.15   # Matches Gazebo's rospy.Duration(0.15)


# ============================================================
# SERVER UDP RPC HELPER
# ============================================================

def server_request(sock, payload):
    """Send JSON command to server.py in Isaac Sim and return parsed response."""
    sock.setblocking(False)
    while True:
        try:
            sock.recvfrom(65535)
        except (BlockingIOError, OSError):
            break

    sock.settimeout(SERVER_TIMEOUT_SEC)
    try:
        sock.sendto(json.dumps(payload).encode("utf-8"), (SERVER_IP, SERVER_PORT))
        data, _ = sock.recvfrom(65535)
        return json.loads(data.decode("utf-8"))
    except socket.timeout:
        return {"status": "error", "message": "Isaac Sim server timeout"}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


# ============================================================
# MATH / VALIDATION UTILITIES
# ============================================================

def is_finite_number(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def get_metric_cam_space(u, v, depth_m, fx, fy, cx, cy):
    x_metric = ((float(u) - float(cx)) * float(depth_m)) / float(fx)
    y_metric = ((float(v) - float(cy)) * float(depth_m)) / float(fy)
    return x_metric, y_metric, float(depth_m)


def euler_to_quat_wxyz(roll, pitch, yaw):
    """Quaternion in Isaac/Lula WXYZ ordering."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    q = np.array([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def rotate_vector_by_quaternion_wxyz(vector, quat_wxyz):
    """Rotate a 3D vector using a normalized [w, x, y, z] quaternion."""
    q = np.asarray(quat_wxyz, dtype=float)
    q = q / np.linalg.norm(q)
    w = q[0]
    v = q[1:4]
    vec = np.asarray(vector, dtype=float)

    return (
        (w * w - np.dot(v, v)) * vec
        + 2.0 * np.dot(v, vec) * v
        + 2.0 * w * np.cross(v, vec)
    )


def calculate_1to1_pose(
    curr_tip_x, curr_tip_y, curr_tip_depth,
    curr_base_x, curr_base_y, curr_base_depth,
    anchor_cam_pos, safe_start_pos, fx, fy, cx, cy
):
    base_m_x, base_m_y, base_m_z = get_metric_cam_space(
        curr_base_x, curr_base_y, curr_base_depth, fx, fy, cx, cy
    )
    tip_m_x, tip_m_y, tip_m_z = get_metric_cam_space(
        curr_tip_x, curr_tip_y, curr_tip_depth, fx, fy, cx, cy
    )

    delta_m_x = tip_m_x - anchor_cam_pos["x"]
    delta_m_y = tip_m_y - anchor_cam_pos["y"]
    delta_m_z = tip_m_z - anchor_cam_pos["z"]

    # Keep the original Gazebo camera-to-robot mapping unchanged
    target_x = safe_start_pos["x"] - delta_m_y
    target_y = safe_start_pos["y"] - delta_m_x
    target_z = safe_start_pos["z"] - delta_m_z

    vec_cam_x = tip_m_x - base_m_x
    vec_cam_y = tip_m_y - base_m_y
    vec_depth = tip_m_z - base_m_z

    hand_yaw = 0.0
    hand_pitch = math.atan2(
        -vec_depth, math.hypot(vec_cam_x, vec_cam_y)
    )

    return target_x, target_y, target_z, hand_pitch, hand_yaw


def read_udp_latest(sock):
    """Drain queued UDP packets and return only the newest valid JSON packet."""
    latest_data = None
    while True:
        try:
            data, _ = sock.recvfrom(4096)
            latest_data = data
        except BlockingIOError:
            break
        except OSError as exc:
            print(f"[UDP] Receive error: {exc}", flush=True)
            return None

    if latest_data is None:
        return None

    try:
        packet = json.loads(latest_data.decode("utf-8"))
        return packet if isinstance(packet, dict) else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        print("[UDP] Ignoring malformed JSON tracking packet.", flush=True)
        return None


def decode_control_message(sock):
    """Return the newest control message, if any."""
    latest = None
    while True:
        try:
            data, _ = sock.recvfrom(1024)
            latest = data.decode("utf-8", errors="ignore").strip()
        except BlockingIOError:
            break
        except OSError as exc:
            print(f"[CONTROL UDP] Receive error: {exc}", flush=True)
            break
    return latest


def valid_intrinsics(fx, fy, cx, cy):
    return (
        all(is_finite_number(v) for v in (fx, fy, cx, cy))
        and float(fx) > 1e-6
        and float(fy) > 1e-6
    )


def valid_tip_packet(packet):
    if not packet or not packet.get("detected", False):
        return False
    return all(
        is_finite_number(packet.get(key))
        for key in ("tip_x", "tip_y", "depth_m")
    ) and float(packet["depth_m"]) > 0.0


def valid_base_packet(packet):
    return (
        packet is not None
        and is_finite_number(packet.get("base_x"))
        and is_finite_number(packet.get("base_y"))
    )


def send_dashboard(sock, message):
    try:
        payload = json.dumps({"log_msg": message}).encode("utf-8")
        sock.sendto(payload, (DASHBOARD_HOST, UDP_DASHBOARD_PORT))
    except OSError:
        pass


def clamp_wrist_target(position):
    return np.array([
        np.clip(position[0], ROBOT_X_MIN, ROBOT_X_MAX),
        np.clip(position[1], ROBOT_Y_MIN, ROBOT_Y_MAX),
        np.clip(position[2], ROBOT_Z_MIN, ROBOT_Z_MAX),
    ], dtype=float)


# ============================================================
# MAIN EXTERNAL CONTROL LOOP
# ============================================================

def main():
    tracking_sock = None
    control_sock = None
    dashboard_sock = None
    server_sock = None

    try:
        tracking_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tracking_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        tracking_sock.bind(("0.0.0.0", UDP_TRACKING_PORT))
        tracking_sock.setblocking(False)

        control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        control_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        control_sock.bind(("0.0.0.0", UDP_CONTROL_PORT))
        control_sock.setblocking(False)

        dashboard_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        print("\n========== CONNECTING TO ISAAC SIM SERVER ==========", flush=True)
        ping = server_request(server_sock, {"command": "PING"})
        if ping.get("status") != "connected":
            raise RuntimeError(
                f"Cannot reach server.py at {SERVER_IP}:{SERVER_PORT} -> {ping}"
            )
        print(f"[SERVER] {ping.get('message')}", flush=True)

        print("[ROBOT] Moving to START/HOME pose...", flush=True)
        server_request(server_sock, {"command": "HOME", "duration": 1.5})
        time.sleep(1.6)

        print(
            f"\n[UDP] Tracking:{UDP_TRACKING_PORT}, "
            f"Control:{UDP_CONTROL_PORT}, Dashboard:{UDP_DASHBOARD_PORT}, "
            f"IsaacServer:{SERVER_PORT}",
            flush=True
        )

        # ----------------------------------------------------
        # Outer loop: wait for START_IMITATION
        # ----------------------------------------------------
        while True:
            print(
                f"\n[IDLE] Waiting for START_IMITATION on UDP "
                f"{UDP_CONTROL_PORT}...",
                flush=True
            )

            started = False
            while not started:
                command = decode_control_message(control_sock)
                if command == "START_IMITATION":
                    started = True
                    break
                time.sleep(0.02)

            print("\n=== START_IMITATION RECEIVED ===", flush=True)

            path_buffer = deque()
            fx, fy, cx, cy = 415.0, 415.0, 240.0, 160.0
            anchor_cam_pos = {"x": 0.0, "y": 0.0, "z": 0.0}
            safe_start_pos = {"x": 0.0, "y": 0.0, "z": 0.0}

            initial_pitch = 0.0
            initial_yaw = 0.0
            first_detect_time = None
            stop_requested = False

            # ------------------------------------------------
            # Phase 1: wait for stable human instrument lock
            # ------------------------------------------------
            locked = False
            while not locked and not stop_requested:
                command = decode_control_message(control_sock)
                if command == "STOP_ROBOT":
                    stop_requested = True
                    break

                packet = read_udp_latest(tracking_sock)

                # Only process when a UDP packet actually arrived; do NOT reset
                # first_detect_time on empty non-blocking socket ticks!
                if packet is not None:
                    if "fx" in packet:
                        candidate = (
                            packet.get("fx"), packet.get("fy"),
                            packet.get("cx"), packet.get("cy")
                        )
                        if valid_intrinsics(*candidate):
                            fx, fy, cx, cy = map(float, candidate)

                    if valid_tip_packet(packet) and valid_base_packet(packet):
                        if first_detect_time is None:
                            first_detect_time = time.time()
                            print(
                                f"[VISION] Instrument detected. "
                                f"Stabilizing for {WARMUP_DURATION:.1f}s...",
                                flush=True
                            )

                        if time.time() - first_detect_time >= WARMUP_DURATION:
                            lock_base_depth = packet.get("base_depth")
                            if not is_finite_number(lock_base_depth):
                                lock_base_depth = packet["depth_m"]

                            _, _, _, initial_pitch, initial_yaw = calculate_1to1_pose(
                                packet["tip_x"], packet["tip_y"], packet["depth_m"],
                                packet["base_x"], packet["base_y"],
                                lock_base_depth,
                                {"x": 0.0, "y": 0.0, "z": 0.0},
                                safe_start_pos, fx, fy, cx, cy,
                            )
                            print(
                                "[VISION] Human orientation anchor acquired: "
                                f"pitch={math.degrees(initial_pitch):.1f}°, "
                                f"yaw={math.degrees(initial_yaw):.1f}°",
                                flush=True
                            )
                            locked = True

                time.sleep(0.02)

            if stop_requested:
                print("[CONTROL] STOP received during human lock.", flush=True)
                server_request(server_sock, {"command": "HOME", "duration": 1.5})
                time.sleep(1.6)
                continue

            # ------------------------------------------------
            # Phase 2: capture actual robot tool-tip anchor from server
            # ------------------------------------------------
            anchor_resp = server_request(server_sock, {"command": "GET_ANCHOR"})
            if anchor_resp.get("status") != "ok":
                raise RuntimeError(f"Failed to get anchor from server: {anchor_resp}")

            rob_roll = float(anchor_resp["rob_roll"])
            rob_pitch = float(anchor_resp["rob_pitch"])
            rob_yaw = float(anchor_resp["rob_yaw"])
            tip_start = np.asarray(anchor_resp["actual_tip"], dtype=float)

            safe_start_pos["x"] = float(tip_start[0])
            safe_start_pos["y"] = float(tip_start[1])
            safe_start_pos["z"] = float(tip_start[2])

            print(
                "[ROBOT] Actual rod-tip anchor: "
                f"({tip_start[0]:.4f}, {tip_start[1]:.4f}, {tip_start[2]:.4f}) m",
                flush=True
            )

            time.sleep(0.2)

            # ------------------------------------------------
            # Phase 3: lock camera baseline
            # ------------------------------------------------
            camera_locked = False
            while not camera_locked and not stop_requested:
                command = decode_control_message(control_sock)
                if command == "STOP_ROBOT":
                    stop_requested = True
                    break

                packet = read_udp_latest(tracking_sock)
                if packet is not None:
                    if "fx" in packet:
                        candidate = (
                            packet.get("fx"), packet.get("fy"),
                            packet.get("cx"), packet.get("cy")
                        )
                        if valid_intrinsics(*candidate):
                            fx, fy, cx, cy = map(float, candidate)

                    if valid_tip_packet(packet):
                        cam_x, cam_y, cam_z = get_metric_cam_space(
                            packet["tip_x"], packet["tip_y"], packet["depth_m"],
                            fx, fy, cx, cy,
                        )
                        anchor_cam_pos.update(
                            {"x": cam_x, "y": cam_y, "z": cam_z}
                        )
                        print(
                            f"[VISION] Camera baseline locked at "
                            f"({cam_x:.4f}, {cam_y:.4f}, {cam_z:.4f}) m",
                            flush=True
                        )
                        camera_locked = True

                time.sleep(0.02)

            if stop_requested:
                print("[CONTROL] STOP received during camera-baseline lock.", flush=True)
                server_request(server_sock, {"command": "HOME", "duration": 1.5})
                time.sleep(1.6)
                continue

            print("\n[CONTROL] Alignment complete. Live imitation active.\n", flush=True)

            # ------------------------------------------------
            # Phase 4: live tracking/control
            # ------------------------------------------------
            last_base_x = None
            last_base_y = None
            last_base_depth = None
            last_valid_time = time.time()

            s_tx = s_ty = s_bx = s_by = s_d = s_bd = None
            last_command_time = 0.0
            last_successful_wrist_target = None

            while not stop_requested:
                loop_start_time = time.monotonic()
                command = decode_control_message(control_sock)
                if command == "STOP_ROBOT":
                    stop_requested = True
                    break

                packet = read_udp_latest(tracking_sock)
                valid_detection = False

                if packet is not None:
                    if "fx" in packet:
                        candidate = (
                            packet.get("fx"), packet.get("fy"),
                            packet.get("cx"), packet.get("cy")
                        )
                        if valid_intrinsics(*candidate):
                            fx, fy, cx, cy = map(float, candidate)

                    if valid_tip_packet(packet):
                        tip_x = float(packet["tip_x"])
                        tip_y = float(packet["tip_y"])
                        tip_depth = float(packet["depth_m"])

                        if valid_base_packet(packet):
                            base_x = float(packet["base_x"])
                            base_y = float(packet["base_y"])
                            base_depth_value = packet.get("base_depth")
                            base_depth = (
                                float(base_depth_value)
                                if is_finite_number(base_depth_value)
                                else tip_depth
                            )
                            last_base_x = base_x
                            last_base_y = base_y
                            last_base_depth = base_depth
                        elif last_base_x is not None:
                            base_x = last_base_x
                            base_y = last_base_y
                            base_depth = (
                                last_base_depth
                                if last_base_depth is not None else tip_depth
                            )
                        else:
                            base_x = base_y = None
                            base_depth = tip_depth

                        if base_x is not None and base_y is not None:
                            valid_detection = True
                            last_valid_time = time.time()

                if valid_detection:
                    if s_tx is None:
                        s_tx, s_ty = tip_x, tip_y
                        s_bx, s_by = base_x, base_y
                        s_d, s_bd = tip_depth, base_depth
                    else:
                        # Preserve original tip/base identity correction
                        dist_normal = math.hypot(tip_x - s_tx, tip_y - s_ty)
                        dist_flipped = math.hypot(base_x - s_tx, base_y - s_ty)

                        if dist_flipped < dist_normal and dist_flipped < 50.0:
                            tip_x, base_x = base_x, tip_x
                            tip_y, base_y = base_y, tip_y
                            tip_depth, base_depth = base_depth, tip_depth

                        # Restore original Gazebo filter coefficients
                        s_tx = ALPHA_XY * tip_x + (1.0 - ALPHA_XY) * s_tx
                        s_ty = ALPHA_XY * tip_y + (1.0 - ALPHA_XY) * s_ty
                        s_bx = ALPHA_XY * base_x + (1.0 - ALPHA_XY) * s_bx
                        s_by = ALPHA_XY * base_y + (1.0 - ALPHA_XY) * s_by
                        s_d = ALPHA_Z * tip_depth + (1.0 - ALPHA_Z) * s_d
                        s_bd = ALPHA_Z * base_depth + (1.0 - ALPHA_Z) * s_bd

                    target_x, target_y, target_z, hand_pitch, hand_yaw = (
                        calculate_1to1_pose(
                            s_tx, s_ty, s_d, s_bx, s_by, s_bd,
                            anchor_cam_pos, safe_start_pos,
                            fx, fy, cx, cy,
                        )
                    )

                    exec_pitch = rob_pitch + (hand_pitch - initial_pitch)
                    exec_yaw = rob_yaw + (hand_yaw - initial_yaw)
                    exec_pitch = max(-MAX_PITCH, min(exec_pitch, MAX_PITCH))
                    exec_yaw = max(-MAX_YAW, min(exec_yaw, MAX_YAW))

                    path_buffer.append((
                        target_x, target_y, target_z,
                        exec_pitch, exec_yaw,
                        s_tx, s_ty, s_bx, s_by, s_d, s_bd,
                    ))

                else:
                    elapsed_lost = time.time() - last_valid_time

                    if elapsed_lost > DETECTION_LOST_TIMEOUT:
                        path_buffer.clear()

                    if elapsed_lost > BUFFER_RESET_TIMEOUT:
                        s_tx = s_ty = s_bx = s_by = s_d = s_bd = None
                        last_base_x = last_base_y = last_base_depth = None

                # Execute only after the original two-frame delay and at ~10 Hz
                now = time.time()
                if (
                    len(path_buffer) > DELAY_FRAMES
                    and now - last_command_time >= CONTROL_PERIOD_SEC
                ):
                    (
                        exec_x, exec_y, exec_z,
                        exec_pitch, exec_yaw,
                        out_tx, out_ty, out_bx, out_by, out_td, out_bd,
                    ) = path_buffer.popleft()

                    human_x, human_y, human_z = get_metric_cam_space(
                        out_tx, out_ty, out_td, fx, fy, cx, cy
                    )
                    human_move_cm = math.sqrt(
                        (human_x - anchor_cam_pos["x"]) ** 2
                        + (human_y - anchor_cam_pos["y"]) ** 2
                        + (human_z - anchor_cam_pos["z"]) ** 2
                    ) * 100.0

                    robot_move_cm = math.sqrt(
                        (exec_x - safe_start_pos["x"]) ** 2
                        + (exec_y - safe_start_pos["y"]) ** 2
                        + (exec_z - safe_start_pos["z"]) ** 2
                    ) * 100.0

                    # Desired hand orientation. The rod axis is local +Z.
                    target_quat = euler_to_quat_wxyz(
                        rob_roll, exec_pitch, exec_yaw
                    )

                    # Compute 10 cm tool offset from the actual rod axis (+Z)
                    desired_tool_offset = rotate_vector_by_quaternion_wxyz(
                        ROD_TIP_LOCAL_FROM_HAND, target_quat
                    )
                    desired_hand_pos = np.array(
                        [exec_x, exec_y, exec_z], dtype=float
                    ) - desired_tool_offset

                    # Preserve original workspace bounds on wrist/hand
                    unclamped_hand_pos = desired_hand_pos.copy()
                    target_hand_pos = clamp_wrist_target(desired_hand_pos)
                    workspace_clamped = not np.allclose(
                        unclamped_hand_pos, target_hand_pos, atol=1e-9
                    )

                    # Recompute the tip implied by the clamped hand pose
                    commanded_tip = target_hand_pos + desired_tool_offset

                    movement_distance = (
                        0.0 if last_successful_wrist_target is None
                        else float(np.linalg.norm(
                            target_hand_pos - last_successful_wrist_target
                        ))
                    )

                    # Send to server.py to solve IK and interpolate over 0.15s
                    resp = server_request(
                        server_sock,
                        {
                            "command": "MOVE_WRIST",
                            "hand_position": target_hand_pos.tolist(),
                            "hand_orientation_wxyz": target_quat.tolist(),
                            "duration": TRAJECTORY_DURATION_SEC
                        }
                    )

                    if resp.get("status") == "accepted":
                        target_joints = np.asarray(resp["joints"], dtype=float)
                        last_successful_wrist_target = target_hand_pos.copy()
                        last_command_time = now

                        print("\n--------------------------------------------------", flush=True)
                        print(
                            f"[SUCCESS] Human shift: {human_move_cm:.1f} cm | "
                            f"Robot requested shift: {robot_move_cm:.1f} cm",
                            flush=True
                        )
                        print(
                            f"[HUMAN] Tip=({out_tx:.1f}, {out_ty:.1f}, "
                            f"{out_td:.3f}m) | "
                            f"Base=({out_bx:.1f}, {out_by:.1f}, {out_bd:.3f}m)",
                            flush=True
                        )
                        print(
                            f"[ISAAC] Requested tip=({exec_x:.3f}, "
                            f"{exec_y:.3f}, {exec_z:.3f})m",
                            flush=True
                        )
                        print(
                            f"[ISAAC] Commanded tip after workspace clamp="
                            f"({commanded_tip[0]:.3f}, "
                            f"{commanded_tip[1]:.3f}, "
                            f"{commanded_tip[2]:.3f})m",
                            flush=True
                        )
                        print(
                            f"[ISAAC] Hand target=({target_hand_pos[0]:.3f}, "
                            f"{target_hand_pos[1]:.3f}, "
                            f"{target_hand_pos[2]:.3f})m",
                            flush=True
                        )
                        print(
                            f"[DEBUG] Hand target change={movement_distance*1000:.1f}mm | "
                            f"Workspace clamped={workspace_clamped} | "
                            f"Joints={np.round(target_joints, 3)}",
                            flush=True
                        )

                        log_msg = (
                            f"[IMITATION] Shift H:{human_move_cm:.1f}cm "
                            f"R:{robot_move_cm:.1f}cm | "
                            f"H_Tip(px:{int(out_tx)},{int(out_ty)} "
                            f"Z:{out_td:.2f}m) | "
                            f"R_Tip(X:{commanded_tip[0]:.2f}, "
                            f"Y:{commanded_tip[1]:.2f}, "
                            f"Z:{commanded_tip[2]:.2f})"
                        )
                        send_dashboard(dashboard_sock, log_msg)

                    else:
                        last_command_time = now
                        reason = resp.get("message", "Unknown IK error")
                        error_msg = (
                            f"[IK ERROR] {reason}; human tip depth={out_td:.3f}m"
                        )
                        print(error_msg, flush=True)
                        send_dashboard(dashboard_sock, error_msg)

                # Maintain exact 20 Hz tracking loop cadence
                elapsed = time.monotonic() - loop_start_time
                if elapsed < TRACKING_LOOP_PERIOD_SEC:
                    time.sleep(TRACKING_LOOP_PERIOD_SEC - elapsed)

            # ------------------------------------------------
            # STOP: controlled return to home
            # ------------------------------------------------
            print("\n=== STOP_ROBOT RECEIVED ===", flush=True)
            print("[CONTROL] Holding current robot pose...", flush=True)
            server_request(server_sock, {"command": "STOP"})
            print("[CONTROL] Robot paused in place. Waiting for next START command.", flush=True)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.", flush=True)
    except Exception as exc:
        print(f"\n[FATAL] Imitation controller stopped: {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        for sock in (tracking_sock, control_sock, dashboard_sock, server_sock):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        print("[UDP] Sockets closed.", flush=True)


if __name__ == "__main__":
    main()