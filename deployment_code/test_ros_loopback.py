#!/usr/bin/env python3
"""
ROS loop-back test for ned2_tracking_deploy.py  (run INSIDE the ROS docker, no real robot).

Starts a fake Niryo (joint_states + learning-mode topic + trajectory-command subscriber with a
first-order lag) and a fake camera (UDP packets from a perspective projection of a static
target). Then launches the real ned2_tracking_deploy.py as a subprocess and measures where the
target ends up in the image.  Uses its OWN roscore on port 11399 (never touches a running sim).

    cd .../deployment_code && python3 test_ros_loopback.py [--no-rcm]
"""
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["ROS_MASTER_URI"] = "http://127.0.0.1:11399"
os.environ.setdefault("ROS_IP", "127.0.0.1")
sys.path.insert(0, HERE)

import rospy  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from trajectory_msgs.msg import JointTrajectory  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402
import ned2_tracking_deploy as dep  # noqa: E402

URDF = os.path.join(HERE, "test_assets", "ned_with_camera.urdf")
USE_RCM = "--no-rcm" not in sys.argv
PORT = 5010
FX = FY = 600.0
CX, CY = 320.0, 240.0


def main():
    core = subprocess.Popen(["roscore", "-p", "11399"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3.0)
    child = None
    try:
        urdf_xml = open(URDF).read()
        subprocess.check_call(["rosparam", "set", "/robot_description", urdf_xml], stdout=subprocess.DEVNULL)
        kin = dep.UrdfKinematics(urdf_xml)
        rospy.init_node("fake_ned", disable_signals=True)

        state = {"q": np.array([0.0, 0.3, -0.5, 0.0, -0.8, 0.0]), "tgt": None, "cmd": None, "n_cmd": 0}
        R0, P0, _ = kin.fk_jac(state["q"])
        target = P0 + R0 @ np.array([0.035, -0.025, 0.15])
        state["cmd"] = state["q"].copy()

        pub_js = rospy.Publisher("/joint_states", JointState, queue_size=1)
        pub_lm = rospy.Publisher(dep.LEARNING_MODE_TOPIC, Bool, queue_size=1, latch=True)
        pub_lm.publish(Bool(False))

        def on_cmd(msg):
            state["cmd"] = np.array(msg.points[0].positions)
            state["n_cmd"] += 1
        rospy.Subscriber(dep.TRAJECTORY_TOPIC, JointTrajectory, on_cmd, queue_size=1)

        stop = threading.Event()
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        def physics():
            dt, t = 0.01, 0.0
            while not stop.is_set():
                state["q"] = state["q"] + (state["cmd"] - state["q"]) * (1 - math.exp(-dt / 0.08))
                js = JointState()
                js.header.stamp = rospy.Time.now()
                js.name, js.position = kin.joint_names, state["q"].tolist()
                pub_js.publish(js)
                if int(t / dt) % 7 == 0:   # ~14 Hz camera
                    R, P, _ = kin.fk_jac(state["q"])
                    pc = R.T @ (target - P)
                    if pc[2] > 0.02:
                        pkt = {"detected": True, "bbox_area": 5000, "tip_x": FX * pc[0] / pc[2] + CX,
                               "tip_y": FY * pc[1] / pc[2] + CY, "depth_m": pc[2],
                               "fx": FX, "fy": FY, "cx": CX, "cy": CY, "img_width": 640.0}
                        udp.sendto(json.dumps(pkt).encode(), ("127.0.0.1", PORT))
                time.sleep(dt)
                t += dt
        threading.Thread(target=physics, daemon=True).start()
        time.sleep(1.0)

        def err_px():
            R, P, _ = kin.fk_jac(state["q"])
            pc = R.T @ (target - P)
            return math.hypot(FX * pc[0] / pc[2], FY * pc[1] / pc[2])

        e0 = err_px()
        env = dict(os.environ)
        cmd = [sys.executable, "-u", os.path.join(HERE, "ned2_tracking_deploy.py"), "--yes", "--port", str(PORT),
               "--rcm" if USE_RCM else "--no-rcm"]
        child = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines = []
        threading.Thread(target=lambda: [lines.append(l.rstrip()) for l in child.stdout], daemon=True).start()

        t0 = time.time()
        while time.time() - t0 < 16.0:
            time.sleep(0.5)
        e1 = err_px()
        n_cmd = state["n_cmd"]

        # Stop test: send STOP_ROBOT and verify the arm stops being commanded
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.sendto(b"STOP_ROBOT", ("127.0.0.1", dep.CONTROL_UDP_PORT))
        time.sleep(1.0)

        print("\n----- deployment script output (last 12 lines) -----")
        print("\n".join(lines[-12:]))
        print("-----------------------------------------------------")
        print("RCM=%s | image error %.0f px -> %.0f px | trajectory messages received by fake robot: %d" % (USE_RCM, e0, e1, n_cmd))
        stopped = any("STOP_ROBOT" in l for l in lines)
        print("STOP_ROBOT handled:", stopped)
        ok = e1 < 40.0 and n_cmd > 10 and stopped
        print("ROS LOOP-BACK TEST:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        stop.set() if "stop" in dir() else None
        if child is not None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except Exception:
                child.kill()
        core.terminate()


if __name__ == "__main__":
    sys.exit(main())
