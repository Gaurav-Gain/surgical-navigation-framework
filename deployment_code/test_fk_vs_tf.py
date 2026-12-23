#!/usr/bin/env python3
"""
FK ground-truth check (run INSIDE the ROS docker): our URDF kinematics vs ROS tf
(robot_state_publisher) for random joint vectors. Uses its own roscore on port 11399.
"""
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["ROS_MASTER_URI"] = "http://127.0.0.1:11399"
os.environ.setdefault("ROS_IP", "127.0.0.1")
sys.path.insert(0, HERE)

import rospy  # noqa: E402
import tf  # noqa: E402
import tf.transformations as tft  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
import ned2_tracking_deploy as dep  # noqa: E402


def check(urdf_name, target_link, **kin_kw):
    xml = open(os.path.join(HERE, "test_assets", urdf_name)).read()
    subprocess.check_call(["rosparam", "set", "/robot_description", xml], stdout=subprocess.DEVNULL)
    rsp = subprocess.Popen(["rosrun", "robot_state_publisher", "robot_state_publisher"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2.0)
    kin = dep.UrdfKinematics(xml, **kin_kw)
    pub = rospy.Publisher("/joint_states", JointState, queue_size=1)
    lis = tf.TransformListener()
    time.sleep(1.0)
    rng = np.random.default_rng(3)
    worst_p = worst_r = 0.0
    for _ in range(8):
        q = rng.uniform(kin.lower * 0.6, kin.upper * 0.6)
        for _ in range(10):
            js = JointState()
            js.header.stamp = rospy.Time.now()
            js.name, js.position = kin.joint_names, q.tolist()
            pub.publish(js)
            time.sleep(0.05)
        t, rot = lis.lookupTransform("base_link", target_link, rospy.Time(0))
        R_tf = tft.quaternion_matrix(rot)[:3, :3]
        R, p, _ = kin.fk_jac(q)
        worst_p = max(worst_p, float(np.linalg.norm(p - np.array(t))))
        worst_r = max(worst_r, float(np.linalg.norm(dep.rotvec_from_R(R @ R_tf.T))))
    rsp.terminate()
    ok = worst_p < 1e-4 and worst_r < 1e-4
    print("%-24s -> %-28s max pos err %.2e m | max rot err %.2e rad -> %s" % (urdf_name, target_link, worst_p, worst_r, "PASS" if ok else "FAIL"))
    return ok


def main():
    core = subprocess.Popen(["roscore", "-p", "11399"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3.0)
    try:
        rospy.init_node("fk_check", disable_signals=True)
        a = check("ned_with_camera.urdf", "custom_camera_optical_link")
        b = check("ned2.urdf", "tool_link", camera_frame=None, cam_xyz=[0, 0, 0], cam_rpy=[0, 0, 0])
        print("FK vs TF:", "ALL PASS" if (a and b) else "FAIL")
        return 0 if (a and b) else 1
    finally:
        core.terminate()


if __name__ == "__main__":
    sys.exit(main())
