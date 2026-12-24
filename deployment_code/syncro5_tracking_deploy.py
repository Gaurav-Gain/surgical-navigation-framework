#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
syncro5_tracking_deploy.py  --  Real-robot instrument tracking for Addverb Syncro 5
==================================================================================

Pure-Python controller using Addverb's official `cobot` Python SDK (`cobot_py`
from https://github.com/HumanoidAddverb/Syncro_5/tree/python_examples).
No ROS or Docker is required — runs directly on the host PC alongside vision_realrobot.py.

    camera on Syncro 5 --> vision_realrobot.py (host) --UDP 5010--> THIS FILE --cobot_py--> Syncro 5
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

# Allow pointing to a cloned HumanoidAddverb/Syncro_5 `python_examples/cobot_py/src`
_sdk_path = os.environ.get("SYNCRO5_SDK_PATH", "")
if _sdk_path and os.path.isdir(_sdk_path) and _sdk_path not in sys.path:
    sys.path.insert(0, _sdk_path)

import ned2_tracking_deploy as base_ctrl  # noqa: E402

DEFAULT_SYNCRO5_URDF = os.path.join(THIS_DIR, "test_assets", "syncro5.urdf")
BASE_LINK = "base_link"
TOOL_LINK = "Link_6"
DEFAULT_ROBOT_IP = os.environ.get("SYNCRO5_IP", "192.168.0.12")
DEFAULT_RATE_HZ = 20.0
MAX_JOINT_VEL_RAD_S = 0.40


def load_syncro5_kinematics(urdf_path: str = DEFAULT_SYNCRO5_URDF) -> base_ctrl.UrdfKinematics:
    with open(urdf_path, "r", encoding="utf-8") as fh:
        urdf_xml = fh.read()
    # Configure hand-eye offset on Link_6 (adjust CAMERA_XYZ_IN_TOOL / RPY if needed)
    base_ctrl.CAMERA_FRAME = "custom_camera_optical_link"
    return base_ctrl.UrdfKinematics(urdf_xml, BASE_LINK, TOOL_LINK)


def _import_cobot_sdk():
    try:
        from cobot import API, Cobot
        return API, Cobot
    except ImportError as exc:
        raise ImportError(
            "Addverb Syncro 5 Python SDK ('cobot') not found. "
            "Clone https://github.com/HumanoidAddverb/Syncro_5 (branch 'python_examples') "
            "and set SYNCRO5_SDK_PATH=/path/to/Syncro_5/cobot_py/src (or pip install -e cobot_py)."
        ) from exc


def _send_dashboard_telem(sock: socket.socket, info: dict, state_override: str | None = None) -> None:
    st = state_override or info.get("state", "IDLE")
    pkt = {
        "rcm_mm": round(float(info.get("rcm_mm", 0.0)), 3),
        "rcm_deviation_mm": round(float(info.get("rcm_mm", 0.0)), 3),
        "state": st,
        "tracking_state": st,
        "robot_log": (
            f"[SYNCRO5] {st} | RCM={info.get('rcm_mm', 0.0):.2f}mm | "
            f"Err={info.get('err_px', 0.0):.1f}px | Spd={info.get('speed_mm_s', 0.0):.1f}mm/s"
        ),
    }
    try:
        sock.sendto(json.dumps(pkt).encode("utf-8"), (base_ctrl.DASHBOARD_HOST, base_ctrl.DASHBOARD_UDP_PORT))
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Addverb Syncro 5 Real-Robot Tracking (cobot_py SDK)")
    parser.add_argument("--ip", type=str, default=DEFAULT_ROBOT_IP, help="Syncro 5 IP address")
    parser.add_argument("--urdf", type=str, default=DEFAULT_SYNCRO5_URDF, help="Path to syncro5.urdf")
    parser.add_argument("--port", type=int, default=base_ctrl.VISION_UDP_PORT, help="Vision UDP port (default 5010)")
    parser.add_argument("--rate-hz", type=float, default=DEFAULT_RATE_HZ, help="Control loop rate Hz")
    parser.add_argument("--rcm", dest="rcm", action="store_true", default=True)
    parser.add_argument("--no-rcm", dest="rcm", action="store_false")
    parser.add_argument("--check", action="store_true", help="Verify URDF, SDK connection, and UDP without moving")
    parser.add_argument("--dry-run", action="store_true", help="Compute IBVS+RCM commands without sending velocities")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation before motion")
    args = parser.parse_args()

    base_ctrl.USE_RCM = bool(args.rcm)
    base_ctrl.VISION_UDP_PORT = int(args.port)
    kin = load_syncro5_kinematics(args.urdf)
    print(f"[SYNCRO5] Loaded URDF ({args.urdf}) | joints={kin.joint_names} | RCM={'ON' if args.rcm else 'OFF'}", flush=True)

    API, Cobot = _import_cobot_sdk()

    vision = base_ctrl.VisionLink(args.port)
    ctrl_sock = base_ctrl.open_control_socket(base_ctrl.CONTROL_UDP_PORT)
    telem_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    obs = base_ctrl.TipFilter()
    ctrl = base_ctrl.TrackingController(kin)

    stop_flag = {"stop": False}

    def _on_sig(_s, _f):
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    with Cobot(args.ip) as bot:
        fb = bot.feedback()
        q0 = np.array(fb.joint_position, dtype=float)
        print(f"[SYNCRO5] Connected to {args.ip} | state={bot.state.name} | q0={np.round(q0, 4).tolist()}", flush=True)

        if args.check:
            time.sleep(0.5)
            pkts = vision.poll()
            print(f"[SYNCRO5 CHECK] UDP {args.port} packets received={len(pkts)} | CHECK PASSED", flush=True)
            return 0

        rcm_pt = ctrl.arm(q0)
        if rcm_pt is not None:
            print(f"[SYNCRO5] RCM trocar locked at {np.round(rcm_pt, 4).tolist()}", flush=True)

        if not args.dry_run and not args.yes:
            input("[SYNCRO5] Clear workspace and press ENTER to power on and start tracking...")

        dt = 1.0 / max(float(args.rate_hz), 1.0)
        paused = False

        if args.dry_run:
            print(f"[SYNCRO5] DRY-RUN active at {args.rate_hz:.1f} Hz (no motion commands sent).", flush=True)
            while not stop_flag["stop"]:
                t_loop = time.monotonic()
                if ctrl_sock is not None:
                    try:
                        msg, _ = ctrl_sock.recvfrom(1024)
                        cmd = msg.decode("utf-8", errors="ignore").strip()
                        if cmd == "STOP_ROBOT":
                            paused = True
                        elif cmd in ("START_IBVS", "RESUME"):
                            paused = False
                    except (BlockingIOError, OSError):
                        pass
                for pkt in vision.poll():
                    obs.update(pkt)
                fresh = (time.monotonic() - vision.last_time) < base_ctrl.PACKET_TIMEOUT_S
                fb = bot.feedback()
                q_meas = np.array(fb.joint_position, dtype=float)
                q_cmd, info = ctrl.step(dt, q_meas, obs if (fresh and not paused) else None)
                _send_dashboard_telem(telem_sock, info, "PAUSED" if paused else None)
                elapsed = time.monotonic() - t_loop
                if elapsed < dt:
                    time.sleep(dt - elapsed)
            return 0

        bot.power_on()
        try:
            with bot.control_stream(API.EXTERNAL_VELOCITY, rate_hz=int(args.rate_hz)) as stream:
                for _t in stream.ticks():
                    if stop_flag["stop"]:
                        break
                    if ctrl_sock is not None:
                        try:
                            msg, _ = ctrl_sock.recvfrom(1024)
                            cmd = msg.decode("utf-8", errors="ignore").strip()
                            if cmd == "STOP_ROBOT":
                                paused = True
                            elif cmd in ("START_IBVS", "RESUME"):
                                paused = False
                        except (BlockingIOError, OSError):
                            pass
                    for pkt in vision.poll():
                        obs.update(pkt)
                    fresh = (time.monotonic() - vision.last_time) < base_ctrl.PACKET_TIMEOUT_S
                    fb = bot.feedback()
                    q_meas = np.array(fb.joint_position, dtype=float)
                    q_cmd, info = ctrl.step(dt, q_meas, obs if (fresh and not paused) else None)
                    if paused or q_cmd is None:
                        bot.set_velocity([0.0] * 6)
                    else:
                        qd = np.clip((q_cmd - q_meas) / dt, -MAX_JOINT_VEL_RAD_S, MAX_JOINT_VEL_RAD_S)
                        bot.set_velocity(qd.tolist())
                    _send_dashboard_telem(telem_sock, info, "PAUSED" if paused else None)
                bot.set_velocity([0.0] * 6)
        finally:
            try:
                bot.set_velocity([0.0] * 6)
            except Exception:
                pass
            try:
                bot.power_off()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
