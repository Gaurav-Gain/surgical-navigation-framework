# Real Niryo Ned / Ned2 Instrument Tracking Deployment

This folder contains the real-robot visual servoing controller ([`ned2_tracking_deploy.py`](ned2_tracking_deploy.py)) for keeping a surgical instrument centered in a camera mounted on the Niryo Ned / Ned2 tool flange.

---

## Where to Run Each Part (Host vs. Docker)

| Component | Where to Run | Why |
| :--- | :--- | :--- |
| **Vision & Dashboard** (`vision_v3.py`) | **Host PC** (`sasvi` conda env) | Uses host GPU (SAM 2 + Depth + Mask2Former) and reads the USB/endoscope camera; streams tip + depth packets over UDP (`127.0.0.1:5010` for `webcam` feed, `5005` for `gazebo`/endoscope feed). |
| **Robot Tracking Controller** (`ned2_tracking_deploy.py`) | **Inside `ned2_sim_new` Docker** | Has ROS Noetic + `niryo_robot_msgs` preinstalled and runs with `NETMODE=host`, so it shares `127.0.0.1` with `vision_v3.py` on the host AND reaches the physical Niryo Ned / Ned2 over LAN via `ROS_MASTER_URI` / `ROS_IP`. |

> **Do NOT run `ned2_tracking_deploy.py` on the host** (no ROS Noetic) and **do NOT run `vision_v3.py` inside Docker** (`sasvi` CUDA stack is on the host).

---

## Step-by-Step Real-Robot Bringup

### 1. Start the Vision Server on the Host
```bash
conda activate sasvi
cd /home/gaurav/surgical_navigation_antigravity
python vision_v3.py --depth-model zoedepth
```
In the dashboard (`http://127.0.0.1:5001`), switch **Feed** to **`External Web Camera (2-View)`** (streams tip/depth to UDP `5010`) and click/segment the instrument tip.

### 2. Enter the ROS Docker & Point ROS to the Physical Robot
Replace `<NED2_IP>` with your Niryo Ned / Ned2 IP address and `<PC_IP>` with your host PC's LAN IP on the same subnet:
```bash
docker exec -it ned2_sim_new bash
source /opt/ros/noetic/setup.bash
source /root/ned2_ws/devel/setup.bash
export ROS_MASTER_URI=http://<NED2_IP>:11311
export ROS_IP=<PC_IP>
cd /root/ned2_ws/robot_control_antigravity/deployment_code
```

### 3. Safe 3-Step Launch Sequence

1. **System & Link Check (zero robot motion):**
   ```bash
   python3 -u ned2_tracking_deploy.py --check
   ```
   Verifies `/robot_description` URDF, `/joint_states`, learning mode status, and incoming UDP vision packets on port `5010`.

2. **Dry-Run (computes full IBVS + RCM commands, publishes nothing):**
   ```bash
   python3 -u ned2_tracking_deploy.py --dry-run --yes
   ```
   Watch `[TRACKING]` / `[RESTING]` logs, pixel error, and `RCM` deviation (`mm`) while moving the instrument in front of the camera.

3. **Live Tracking (with or without RCM):**
   - **With RCM constraint** (`USE_RCM = True`, pivots camera shaft about trocar):
     ```bash
     python3 -u ned2_tracking_deploy.py --rcm
     ```
   - **Without RCM constraint** (`USE_RCM = False`, free camera translation, orientation held):
     ```bash
     python3 -u ned2_tracking_deploy.py --no-rcm
     ```

---

## Key Configuration Knobs (Top of `ned2_tracking_deploy.py`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `USE_RCM` | `True` | `True` = pivot about trocar point (RCM constraint); `False` = free translation with fixed orientation. |
| `RCM_POINT_MODE` | `"auto"` | `"auto"` locks RCM `RCM_BEHIND_CAMERA_M` behind camera at arming; `"manual"` uses `RCM_POINT_BASE_XYZ`. |
| `RCM_BEHIND_CAMERA_M` | `0.075` | Distance (m) behind camera along its optical axis for auto RCM lock. |
| `CAMERA_FRAME` | `"custom_camera_optical_link"` | Uses URDF frame if present; otherwise uses `TOOL_LINK` + `CAMERA_XYZ_IN_TOOL` / `CAMERA_RPY_IN_TOOL`. |
| `CAMERA_XYZ_IN_TOOL` / `CAMERA_RPY_IN_TOOL` | `[0,0,0]` / `[0,0,0]` | Hand-eye mount offset on `tool_link` (used when `CAMERA_FRAME` is not in `/robot_description`). |
| `CAMERA_AXIS_SIGN` | `[1.0, 1.0, 1.0]` | Flip any axis to `-1.0` if your camera moves away from the instrument along that axis. |
| `VISION_UDP_PORT` | `5010` | `5010` for `vision_v3.py` USB camera (`webcam` feed); `5005` for endoscope/video feed. |
| `TRACK_DEPTH` | `False` | `False` centers `(u, v)` only; `True` also regulates Z distance using monocular depth. |

---

## Safety Checklist
- Clear the robot workspace and keep a hand on the physical E-Stop before pressing `ENTER`.
- Learning mode is automatically disabled if `AUTO_DISABLE_LEARNING_MODE = True` (or disable it in Niryo Studio).
- **`Ctrl+C`** cleanly halts and commands the robot to hold its current pose (`robot.hold()`).
- Sending `STOP_ROBOT` to UDP `5007` (or clicking **STOP ALL ROBOTS** in the dashboard) pauses motion immediately.
