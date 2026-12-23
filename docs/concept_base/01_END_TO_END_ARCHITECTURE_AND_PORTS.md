# End-to-End Architecture, Signal Flow & Network Contracts

## 1. End-to-End Closed-Loop Pipeline (Capture → Perception → Safety → Robot)

```
  +-----------------------------------------------------------------------------+
  | 1. OFFLINE ZERO-RETRAINING CALIBRATION (Run Once -> calibration.json)       |
  |  - Disjoint Datasets: CholecSeg8k + m2caiSeg + Endoscapes2023 + SCARED-C    |
  |  - 1D CRC Gate (delta_FN = 0.05 -> lambda_hat = 0.0)                        |
  |  - Split-Conformal per-organ q_seg (alpha = 0.10, 95.4% combined coverage)  |
  |  - Leak-free LOSO DARES depth bound q_Z = 0.61528 (89.0% coverage)          |
  |  - Latency-coupled dynamic residual eps_dyn(dt_sys) from T01 + BAPES        |
  +-------------------------------------+---------------------------------------+
                                        | calibration.json
                                        v
  +-----------------------------------------------------------------------------+
  | 2. ONLINE CLOSED-LOOP CONTROL (25.18 FPS Async M2F | CPU Stack < 1.3 ms)    |
  |                                                                             |
  |  [Raw RGB Input: 640x480 @ 25 Hz (Isaac Sim UDP 5014 / LC Video / Webcam)]  |
  |     |                                                                       |
  |     +--> Sync GPU (Every Frame):                                            |
  |     |      * YOLOv8 (best.pt): 6 tool classes + distal tip + EMA (alpha=0.25)
  |     |      * DARES: metric depth Z_hat = 0.2427 * Z_raw (10.8 ms, 93.5 FPS) |
  |     +--> Async CUDA Thread (12.4 Hz) / Strided (k=3):                       |
  |            * Mask2Former B3 (14 classes, 384x384 FP32, +Cystic Artery)      |
  |     |                                                                       |
  |     v                                                                       |
  |  [VQ & 1D CRC Gate (1.0 ms)]      [Sticky Anchors & Depth]                  |
  |   - Smoke/Blur -> ABSTAINED        - 5 anchors/organ (0/68 protected drops) |
  |   - 100% OOD glare rejection       - Occlusion depth hold (DEGRADED)        |
  |     |                                |                                      |
  |     +----------------+---------------+                                      |
  |                      v                                                      |
  |  [Clinical KG v2 (0.08 ms)]  --Rules R1-R6 + Delta_d_conf (2.5/1.5/1.0 cm)  |
  |     |  (protected organs, alert tier: NONE / ADVISORY / CRITICAL)           |
  |     v                                                                       |
  |  [Conformal 5-Action Safety Shield (0.09 ms)]                               |
  |     * Inflates anchors by (q_seg_a + eps_dyn, q_Z) over dt = 0.25 s         |
  |     * Lexicographic: CenterTool -> MultiOrganReframe -> PullBack -> Hold    |
  |     * Overrides immediately to SafeRetreat on CRITICAL OAR proximity        |
  |     |                                                                       |
  |     v                                                                       |
  |  [RCM Governance A3 (0.05 ms)]  +  [14-Col PHI-Free Audit CSV (ISO 14971)]  |
  |     * Uniform scalar twist scaling (RCM <= 1.0 mm) + A3 pivot drift feedback|
  |     * 0 ms escalation / 0.3 s recovery hysteresis / 1.5 s takeover timeout  |
  |     |                                                                       |
  |     v                                                                       |
  |  [Robot Actuators in isaac-sim Docker (UDP 5012/5013)]                      |
  |     * Robot 1 (Tool Arm): MOVE_WRIST (1:1 Imitation) / STOP_ROBOT on CRIT.  |
  |     * Robot 2 (Camera Arm): STEP_JOINTS (IBVS + RCM)                        |
  |     * Updated Endoscope Pose -> New RGB Frame on UDP 5014 (Closed Loop)     |
  +-----------------------------------------------------------------------------+
```

---

## 2. Complete Network Port Map (Host ↔ Dashboard ↔ `isaac-sim` Docker)

| Port | Protocol | Direction | Purpose | Source / Consumer |
| :---: | :---: | :--- | :--- | :--- |
| **`5001`** | HTTP | Browser ↔ Host | Flask Operator Dashboard UI + `/telemetry/summary` | `vision_v3.py` / `app_allmodules.py` |
| **`5005`** | UDP | Host → Docker R2 | Endoscope 2D tool tip + organ edges + depth telemetry | `vision_v3.py` → `niryo_ibvs.py` / `psm_ibvs.py` |
| **`5006`** | UDP | Host → Docker R1 | Control signals (`START_IMITATION`, `STOP_ROBOT` on `< 4 cm` OAR) | `vision_v3.py` / `ibvs` → `niryo_imitation.py` / `psm_imitation.py` |
| **`5007`** | UDP | Host → Docker R2 | Control signals (`START_IBVS`, `STOP_IBVS`) | `vision_v3.py` → `niryo_ibvs.py` / `psm_ibvs.py` |
| **`5008`** | UDP | Docker R2 → Host | Reverse telemetry (`rcm_deviation_mm`, `tracking_state`, `dist_cm`, `collision_alert`) | `niryo_ibvs.py` / `psm_ibvs.py` → `vision_v3.py` |
| **`5010`** | UDP | Host → Docker R1 | External webcam 3D human hand/tool pose telemetry | `vision_v3.py` → `niryo_imitation.py` / `psm_imitation.py` |
| **`5012`** | UDP RPC | Client → Isaac Sim | Robot 1 RPC (`PING`, `HOME`, `GET_ANCHOR`, `MOVE_WRIST`, `STOP`, `SET_ORGANS`) | `psm_server*.py` / `niryo_auto_server*.py` |
| **`5013`** | UDP RPC | Client → Isaac Sim | Robot 2 RPC (`PING`, `HOME`, `GET_IBVS_STATE`, `STEP_JOINTS`, `STOP`) | `psm_server*.py` / `niryo_auto_server*.py` |
| **`5014`** | UDP JPEG | Isaac Sim → Host | Robot 2 tip-mounted RTX Endoscope RGB stream (`640×480` @ 30 Hz) | Replicator `rgb` annotator → Dashboard / Replay scripts |
| **`5015`** | UDP JPEG | Isaac Sim → Host | Fixed `/World/OverviewCam` RGB stream (`640×480` @ 30 Hz) | Replicator `rgb` annotator → Dashboard / Replay scripts |

---

## 3. Isaac Sim UDP RPC Message Contracts (`5012` / `5013`)

### Robot 1 (`5012`)
- `{"command": "PING"}` → `{"status": "connected", ...}`
- `{"command": "HOME", "duration": 1.0}` → smoothstep joint interpolation to home pose
- `{"command": "GET_ANCHOR"}` → returns `hand_position`, `hand_quat_wxyz`, and `rod_tip_world` (distal blue rod tip via `compute_r1_distal_tip_world` in `psm_server_safe.py`)
- `{"command": "MOVE_WRIST", "hand_position": [x,y,z], "hand_orientation_wxyz": [w,x,y,z], "duration": 0.10}` → Differential IK / Lula IK wrist step
- `{"command": "STOP"}` → immediately locks measured joint positions (`0.05 s`)
- `{"command": "SET_ORGANS", "organs": [{"name": ..., "pos_world": [...], "color": [...], "radius": ...}]}` *(in `psm_server_safe.py`)* → spawns colored 3D `UsdGeom.Sphere` organ markers under `/World/VirtualOrgans/`

### Robot 2 (`5013`)
- `{"command": "GET_IBVS_STATE"}` → returns `current_joints`, `P_ee_curr`, `P_cam_curr`, `R_cam_to_base` (OpenCV optical `+Z` forward, `+Y` down), `P_cam_world`, `R_cam_to_world`, and `jacobian` (`6×6` PhysX/numerical Jacobian in Robot 2 base frame)
- `{"command": "STEP_JOINTS", "joint_positions": [...], "dt": 0.05}` → commands 6-DOF joint target

---

## 4. Docker `isaac-sim` Execution Modes (RTX Rendering vs. Headless Physics)

| Mode | Command Flags / Env | Use Case | Notes |
| :--- | :--- | :--- | :--- |
| **Live RTX GPU Rendering (UDP 5014/5015)** | `DISPLAY=:1`, `XAUTHORITY=/tmp/.Xauth` (copied from `/run/user/<uid>/gdm/Xauthority`, `chmod 644`) | Visual MP4 recording (`record_dual_psm_4videos.py`), live GUI/Overview streaming | Enables full RTX Replicator offscreen cameras on the two RTX 5080 GPUs. |
| **Headless CPU PhysX (Fast Physics Only)** | `--headless --device cpu` | Fast batch RCM ablations (`eval_isaac_*_physx.py`, `ablate_isaac_*_rcm.py`) | Avoids GLFW/GPU Foundation `Xauthority` hangs when camera pixels are not needed. |
