# Simulation & Real-Robot Setup Guide

This guide explains how to connect the **low-level robot control scripts** (`low_level_control/`) to the **Isaac Sim** and **Gazebo** containers so that `vision_v3.py` and `sim_orchestrator.py` can launch and control every robot mode with one click.

---

## 1. Isaac Sim (`i4h-workflows`) — dVRK PSM & Niryo Ned2

1. Clone and build the upstream Isaac Sim robotic surgery environment:
   - Upstream repo: https://github.com/isaac-for-healthcare/i4h-workflows
2. Name your container `isaac-sim-latest` (or export `ISAAC_CONTAINER=<your-container-name>` before running `vision_v3.py`).
3. Copy the low-level scripts from this repository into the container:
   ```bash
   docker cp low_level_control/isaac_sim/psm \
     isaac-sim-latest:/workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/psm

   docker cp low_level_control/isaac_sim/niryo_ned2 \
     isaac-sim-latest:/workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/niryo_ned2
   ```
4. Allow X11 rendering for Isaac Sim on the host:
   ```bash
   DISPLAY=:1 xhost +local:
   ```
5. Launch the unified dashboard on the host:
   ```bash
   python vision_v3.py
   ```
   - **Standard dVRK PSM / Niryo Ned2:** Select `Isaac Sim` -> `PSM` or `Niryo Ned2` -> `Single` or `Double` Arm -> **Launch Simulator**, then start **Imitation** and/or **Tracking** (optionally tick **Use Neuro-Symbolic Framework**).
   - **Simulated Anatomy (2-Arm Liver Retraction):** In the Feed selector choose **Load Simulated Anatomy (Liver Retraction)**. This automatically starts `psm_liver_retraction_server.py` inside `isaac-sim-latest` and runs `NeuroSymSurgicalPipeline` with keyboard controls (`W/S/A/D/Q/E/R/Stop`).
   - **Standalone HUD mode (without dashboard):**
     ```bash
     # Terminal 1 (inside Docker)
     docker exec -it -e DISPLAY=:1 -e OMNI_KIT_ACCEPT_EULA=Y isaac-sim-latest \
       /workspace/arena/.venv/bin/python -u \
       /workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/psm/psm_liver_retraction_server.py

     # Terminal 2 (on host)
     DISPLAY=:1 python -u run_live_liver_framework.py --show
     ```

---

## 2. Gazebo / ROS Noetic (`ned_ros`) — Niryo Ned2

1. Set up the upstream Niryo Ned2 ROS Noetic + Gazebo + MoveIt workspace:
   - Upstream repo: https://github.com/NiryoRobotics/ned_ros
2. Name your container `ned2_sim_new` (or export `GAZEBO_CONTAINER=<your-container-name>`).
3. Copy the Gazebo low-level scripts into the container:
   ```bash
   docker cp low_level_control/gazebo_ned2 \
     ned2_sim_new:/root/ned2_ws/robot_control_antigravity
   ```
4. Launch `vision_v3.py` on the host, select `Gazebo` -> `Niryo Ned2` -> **Launch Simulator**, and toggle **Imitation** or **Tracking**.

---

## 3. Physical Niryo Ned2 Cobot Deployment (`deployment_code/`)

For real-robot tracking without MoveIt (direct URDF Jacobian IBVS with RCM constraint), see:
- [`deployment_code/README.md`](../deployment_code/README.md)
- [`framework/components/deployment_ned2/HOW_TO_DEPLOY.md`](../framework/components/deployment_ned2/HOW_TO_DEPLOY.md)
- [`framework/components/deployment_ned2/HOW_TO_RUN.md`](../framework/components/deployment_ned2/HOW_TO_RUN.md)

Quick validation with zero robot motion:
```bash
python3 deployment_code/ned2_tracking_deploy.py --check
python3 deployment_code/ned2_tracking_deploy.py --dry-run
```
