# Real-Robot Deployment Guide (Addverb Syncro 5 & Niryo Ned2)

Use the dedicated single-view dashboard **`vision_realrobot.py`** (port `5002`) when deploying onto a physical robot. It connects your camera feed and either vision pipeline (**Original SAM2 + Depth** or **New Neuro-Symbolic Framework**) directly to the low-level robot controller.

---

## Architecture

```text
Camera on Robot Flange ──► vision_realrobot.py (Host PC, Port 5002)
                              ├── Original: SAM2 + ZoeDepth / Depth-Anything-V2
                              └── New Framework: Mask2Former B3 + DARES + YOLOv8 + Safety Shield
                                   │
                    UDP 5010 (tip / depth / governed cmd_twist_6d)
                    UDP 5007 (START_IBVS / STOP_ROBOT)
                    ◄── UDP 5008 (RCM error & controller telemetry)
                                   │
        ┌──────────────────────────┴──────────────────────────┐
        ▼                                                     ▼
Addverb Syncro 5 (Host Python SDK)                  Niryo Ned2 (ROS Noetic Docker)
deployment_code/syncro5_tracking_deploy.py          deployment_code/ned2_tracking_deploy.py
+ deployment_code/test_assets/syncro5.urdf          + /robot_description URDF
```

---

## Option A — Addverb Syncro 5 (Pure-Python SDK, No ROS/Docker)

### 1. Install Addverb's Python SDK (`cobot_py`)
```bash
git clone -b python_examples https://github.com/HumanoidAddverb/Syncro_5.git ~/Syncro_5_py
cd ~/Syncro_5_py
sudo mkdir -p /opt/addverb/
sudo cp -r cobot_backend /opt/addverb/
python3 -m pip install -e cobot_py
```
Verify `/opt/addverb/cobot_backend/config/ip.csv` matches the robot's IP and port (Addverb default: `192.168.0.12` on line 1, `15263` on line 2).

### 2. Test Network & SDK Link
Make sure `./heal_server` is running on the Syncro 5 controller (and no other ROS 2/SDK client is connected — Syncro 5 allows only one active client):
```bash
python3 -m cobot.diagnose 192.168.0.12 15263
```

### 3. Launch `vision_realrobot.py`
```bash
export SYNCRO5_SDK_PATH=~/Syncro_5_py/cobot_py/src   # only needed if not pip-installed
python vision_realrobot.py --port 5002
```
Open `http://127.0.0.1:5002`:
1. Select **Camera** (`Cam 0/1/2`) and **Profile** (`Webcam` or `Laparoscope`).
2. Choose **Original** (click/drag instrument) or tick **Use Neuro-Symbolic Framework**.
3. Under **Physical Robot Controller**, select **`Addverb Syncro 5 (Python SDK)`** and enter the robot's IP.
4. Run the safe 3-step sequence: **`Check Link`** (`--check`) → **`Dry Run`** (`--dry-run`) → **`▶ Start Live Robot`**.

---

## Option B — Physical Niryo Ned2 (ROS Noetic Docker)

1. Ensure `ned2_sim_new` (ROS Noetic + `niryo_robot_msgs`, `--network host`) is available on the host.
2. Start `python vision_realrobot.py --port 5002`.
3. Under **Physical Robot Controller**, select **`Niryo Ned2 (ROS Docker)`**, enter **`Ned2 IP`** and **`Host PC IP`**, and run **`Check Link`** → **`Dry Run`** → **`▶ Start Live Robot`**.

*(See [`deployment_code/README.md`](../deployment_code/README.md) for manual CLI instructions.)*

---

## First-Time Camera Mount Calibration (Important)

Both controllers compute the camera-to-robot Jacobian from the URDF (`base_link` → `Link_6` for Syncro 5, `base_link` → `tool_link` for Ned2). Before live motion, set your physical camera mount offset in [`deployment_code/ned2_tracking_deploy.py`](../deployment_code/ned2_tracking_deploy.py):

- `CAMERA_XYZ_IN_TOOL = [x, y, z]` (metres from flange link to camera optical center)
- `CAMERA_RPY_IN_TOOL = [r, p, y]` (radians; optical frame convention: `+X` right, `+Y` down, `+Z` forward)
- `CAMERA_AXIS_SIGN = [1.0, 1.0, 1.0]` (flip an entry to `-1.0` if the robot moves away from the target during `--dry-run` / initial low-speed test)

---

## Safety Checklist
- Keep a hand on the physical E-Stop before clicking **`▶ Start Live Robot`**.
- Clicking **`⏹ EMERGENCY STOP`**, **`⏹ Stop Controller`**, or pressing **`Ctrl+C`** in the terminal immediately sends `STOP_ROBOT` (UDP `5007`), zeroes joint velocities, and shuts down the controller.
- Keep **Enforce RCM Trocar Constraint** checked when operating through a trocar port (`USE_RCM = True`); uncheck it for free-space translation (`USE_RCM = False`).
