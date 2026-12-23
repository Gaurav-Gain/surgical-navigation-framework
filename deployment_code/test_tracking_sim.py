#!/usr/bin/env python3
"""
Offline self-test for ned2_tracking_deploy.py (no ROS, no robot, no GPU needed).

  1. Kinematics: analytic Jacobian == finite-difference of FK (both URDFs).
  2. Closed-loop simulation: simulated arm (first-order lag), simulated camera with
     perspective projection, 150 ms vision latency, ~15 Hz packets, 1.5 px noise,
     10 % packet drop-outs.  Checks the instrument converges to the image centre,
     motion stays smooth, joints stay inside limits and (with RCM) the pivot error
     stays small.

Run (any python with numpy):  python3 test_tracking_sim.py
"""
import math
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ned2_tracking_deploy as dep  # noqa: E402


def load(name, **kw):
    with open(os.path.join(HERE, "test_assets", name), "r", encoding="utf-8") as fh:
        return dep.UrdfKinematics(fh.read(), **kw)


def test_jacobian(kin, label):
    rng = np.random.default_rng(0)
    worst_v = worst_w = 0.0
    for _ in range(25):
        q = rng.uniform(kin.lower * 0.6, kin.upper * 0.6)
        R, p, J = kin.fk_jac(q)
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = 1e-6
            R2, p2, _ = kin.fk_jac(q + dq)
            lin = (p2 - p) / 1e-6
            ang = dep.rotvec_from_R(R2 @ R.T) / 1e-6
            worst_v = max(worst_v, np.max(np.abs(lin - J[:3, i])))
            worst_w = max(worst_w, np.max(np.abs(ang - J[3:, i])))
    ok = worst_v < 1e-4 and worst_w < 1e-4
    print("[%s] Jacobian vs finite-difference: max lin err %.2e, max ang err %.2e -> %s"
          % (label, worst_v, worst_w, "PASS" if ok else "FAIL"))
    return ok


def simulate(kin, q0, use_rcm, moving_target, seconds=30.0, seed=1, label=""):
    dep.USE_RCM = use_rcm
    dep.RCM_POINT_MODE = "auto"
    rng = np.random.default_rng(seed)
    dt = 0.05
    FX = FY = 600.0
    CX, CY, W = 320.0, 240.0, 640.0

    ctrl = dep.TrackingController(kin)
    q = np.array(q0, dtype=float)
    ctrl.arm(q)
    tipf = dep.TipFilter()
    R0, P0, _ = kin.fk_jac(q)
    target0 = P0 + R0 @ np.array([0.035, -0.025, 0.15])      # 4 cm off-centre, 15 cm ahead

    def target_at(t):
        if not moving_target:
            return target0
        return target0 + np.array([0.0, 0.03 * math.sin(2 * math.pi * 0.10 * t), 0.015 * math.sin(2 * math.pi * 0.07 * t)])

    obs_queue = deque()                 # (deliver_time, packet) for 150 ms latency
    errs, speeds, rcms, jumps = [], [], [], []
    prev_qd = np.zeros(6)
    next_pkt, last_vis_t = 0.0, -1.0
    q_cmd_target = q.copy()
    t = 0.0
    while t < seconds:
        R, P, _ = kin.fk_jac(q)
        # ---- camera produces a packet (~15 Hz) ----
        if t >= next_pkt:
            next_pkt = t + 1.0 / 15.0
            pc = R.T @ (target_at(t) - P)
            if pc[2] > 0.02 and rng.random() > 0.10:
                u = FX * pc[0] / pc[2] + CX + rng.normal(0, 1.5)
                v = FY * pc[1] / pc[2] + CY + rng.normal(0, 1.5)
                obs_queue.append((t + 0.15, {"detected": True, "bbox_area": 5000, "tip_x": u, "tip_y": v,
                                             "depth_m": pc[2] * (1 + rng.normal(0, 0.02)),
                                             "fx": FX, "fy": FY, "cx": CX, "cy": CY, "img_width": W}))
        while obs_queue and obs_queue[0][0] <= t:
            tipf.update(obs_queue.popleft()[1])
            last_vis_t = t
        fresh = (t - last_vis_t) < dep.PACKET_TIMEOUT_S and tipf.u is not None

        q_cmd, info = ctrl.step(dt, q, tipf if fresh else None)
        if q_cmd is not None:
            q_cmd_target = q_cmd
        else:
            q_cmd_target = q
        q_prev = q.copy()
        q = q + (q_cmd_target - q) * (1 - math.exp(-dt / 0.08))      # arm follows with lag
        prev_qd = (q - q_prev) / dt

        # ---- metrics (true geometry) ----
        pc_true = R.T @ (target_at(t) - P)
        if pc_true[2] > 0.02:
            errs.append(math.hypot(FX * pc_true[0] / pc_true[2], FY * pc_true[1] / pc_true[2]))
        speeds.append(float(np.max(np.abs(prev_qd))))
        rcms.append(info["rcm_mm"])
        jumps.append(float(np.max(np.abs(q_cmd_target - q))))
        assert np.all(q >= kin.lower - 1e-6) and np.all(q <= kin.upper + 1e-6), "joint limit violated"
        t += dt

    errs = np.array(errs)
    tail = errs[int(len(errs) * 0.6):]
    inner = W * dep.INNER_RADIUS_FRAC
    outer = W * dep.OUTER_RADIUS_FRAC
    sign_flips = int(np.sum(np.diff(np.sign(np.diff(tail))) != 0))
    res = {
        "start_px": errs[0], "end_px": errs[-1], "tail_mean_px": float(tail.mean()), "tail_max_px": float(tail.max()),
        "peak_joint_speed": max(speeds), "max_rcm_mm": max(rcms), "tail_flips": sign_flips,
    }
    if moving_target:
        ok = res["tail_mean_px"] < 2.5 * outer and res["peak_joint_speed"] <= dep.MAX_JOINT_SPEED_RAD_S * 1.15
    else:
        ok = res["tail_max_px"] <= outer * 1.6 and res["peak_joint_speed"] <= dep.MAX_JOINT_SPEED_RAD_S * 1.15
    if use_rcm:
        ok = ok and res["max_rcm_mm"] < dep.RCM_HARD_MM
    print("[%s] rcm=%-5s moving=%-5s | start %.0fpx -> end %.0fpx | tail mean/max %.1f/%.1f px (inner %.0f, outer %.0f) | "
          "peak joint speed %.2f rad/s | max RCM err %.2f mm | tail oscillation count %d -> %s"
          % (label, use_rcm, moving_target, res["start_px"], res["end_px"], res["tail_mean_px"], res["tail_max_px"],
             inner, outer, res["peak_joint_speed"], res["max_rcm_mm"], sign_flips, "PASS" if ok else "FAIL"))
    return ok


def main():
    results = []
    kin_cam = load("ned_with_camera.urdf")          # camera frame read from URDF
    kin_ned2 = load("ned2.urdf", camera_frame=None,  # Ned2: manual hand-eye on tool_link
                    cam_xyz=[0.0, 0.0, 0.05], cam_rpy=[0.0, 0.0, 0.0])
    print("Ned  camera source :", kin_cam.camera_source, "| joints", kin_cam.joint_names)
    print("Ned2 camera source :", kin_ned2.camera_source, "| limits lo", np.round(kin_ned2.lower, 2).tolist(),
          "hi", np.round(kin_ned2.upper, 2).tolist())
    results.append(test_jacobian(kin_cam, "Ned+cam"))
    results.append(test_jacobian(kin_ned2, "Ned2   "))

    q_home = [0.0, 0.3, -0.5, 0.0, -0.8, 0.0]
    for kin, label in ((kin_ned2, "Ned2"), (kin_cam, "Ned+cam")):
        for rcm in (False, True):
            for moving in (False, True):
                results.append(simulate(kin, q_home, rcm, moving, label=label))
    print("\nOVERALL:", "ALL PASS" if all(results) else "FAILURES PRESENT")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
