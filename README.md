# Neuro-Symbolic Conformal Surgical Navigation Framework

End-to-end **neuro-symbolic conformal surgical navigation**, **unified robotics dashboard (`vision_v3.py`)**, **low-level Isaac Sim & Gazebo robot controllers**, and **physical Niryo Ned2 deployment stack**.

---

## Architecture Overview

```text
Endoscope / Camera Feed
   │
   ├─► ViewQualityGate + CRC Abstention Gate (smoke, blur, lens stain detection)
   ├─► Mask2Former B3 (14-class surgical anatomy) ──► StickyOrganAnchorExtractor (+ q_seg)
   ├─► YOLOv8 Surgical Tool Detector (7 classes)   ──► Kalman TipTracker
   ├─► DARES Monocular Metric Depth                ──► Pairwise Relative-Depth Calibration
   │
   ▼
Clinical Knowledge Graph v2 (R1–R6 rules)
   │
   ▼
5-Action Conformal Safety Shield
  ├── CenterTool         (35/65 px hysteresis deadband)
  ├── MultiOrganReframe  (keep target + critical OARs in view)
  ├── PullBack           (safe camera retraction)
  ├── SafeRetreat        (halt/retreat instrument on CRITICAL violation)
  └── Hold               (freeze motion when ViewQualityGate abstains)
   │
   ▼
RCM Governance Controller (< 1 mm trocar pivot error)
   │
   ▼
Low-Level Robot Controllers (UDP / ROS)
  ├── Isaac Sim: dVRK PSM (1-arm, 2-arm, Liver Retraction) & Niryo Ned2
  ├── Gazebo / ROS Noetic: Niryo Ned2 (IBVS + Imitation)
  ├── Physical Cobots: Addverb Syncro 5 (`cobot_py` SDK) & Niryo Ned2 (ROS Noetic) via `vision_realrobot.py`
```

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `framework/` | Core modular neuro-symbolic framework (`pipeline.py`, 16 components, evaluations, 37 unit tests) |
| `calibration/calibration.json` | Split-conformal & pairwise relative-depth calibration parameters + CRC $\lambda$ |
| `vision_v3.py` & `templates/index_v3.html` | Unified Flask web dashboard (Legacy SAM2, Neuro-Symbolic Framework Mode, Simulated Anatomy, Imitation, Dual-Arm) |
| `vision_realrobot.py` & `templates/index_realrobot.html` | Dedicated single-view real-robot dashboard (port `5002`) for Addverb Syncro 5 & Niryo Ned2 |
| `sim_orchestrator.py` | One-click Docker simulator & task controller orchestrator (Isaac Sim + Gazebo) |
| `sim_anatomy_manager.py` & `framework_dashboard_runner.py` | In-process Live Liver Retraction & async B3+DARES+YOLO dashboard runners |
| `run_live_liver_framework.py` | Standalone OpenCV HUD runner for 2-Arm Simulated Liver Retraction |
| `models/` | Mask2Former training, Endoscapes fine-tuning, and checkpoint evaluation scripts |
| `deployment_code/` | Physical robot controllers (`syncro5_tracking_deploy.py`, `ned2_tracking_deploy.py`), URDFs (`syncro5.urdf`, `ned2.urdf`), and verification tests |
| `low_level_control/isaac_sim/` | Low-level dVRK PSM & Niryo Ned2 servers, IBVS, and imitation scripts for Isaac Sim |
| `low_level_control/gazebo_ned2/` | Low-level ROS Noetic + MoveIt IBVS-RCM & imitation scripts for Gazebo Niryo Ned2 |
| `docs/` | [`REAL_ROBOT_DEPLOYMENT.md`](docs/REAL_ROBOT_DEPLOYMENT.md), [`SIMULATION_SETUP.md`](docs/SIMULATION_SETUP.md), [`WEIGHTS_AND_DATASETS.md`](docs/WEIGHTS_AND_DATASETS.md), and [`concept_base/`](docs/concept_base/) |

---

## Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Gaurav-Gain/surgical-navigation-framework.git
cd surgical-navigation-framework
conda create -n surgnav python=3.10 -y
conda activate surgnav
pip install -r requirements.txt
```

### 2. Download Fine-Tuned Checkpoints (GitHub Release)
Downloads our fine-tuned **Mask2Former B3 (`mask2former_endoscapes_b3_best.pth`)** and **YOLOv8 Surgical Tool Detector (`yolov8_surgical_tools_best.pt`)** from the [`v1.0.0-weights`](https://github.com/Gaurav-Gain/surgical-navigation-framework/releases/tag/v1.0.0-weights) release into `models/checkpoints/`:
```bash
chmod +x scripts/download_weights.sh
./scripts/download_weights.sh
```

### 3. Download Third-Party Weights (Upstream Repositories)
See [`docs/WEIGHTS_AND_DATASETS.md`](docs/WEIGHTS_AND_DATASETS.md) for exact placement paths. Upstream repositories:

| Component | Upstream Repository | Purpose |
| :--- | :--- | :--- |
| **DARES** | https://github.com/mobarakol/DARES | Monocular surgical metric depth (`depth_model.pth`) |
| **SAM2 Real-Time** | https://github.com/Gy920/segment-anything-2-real-time | Legacy SAM2 tracking mode (`sam2.1_hiera_tiny.pt`) |
| **Depth-Anything-V2** | https://github.com/DepthAnything/Depth-Anything-V2 | Optional metric depth backend in dashboard |
| **ZoeDepth** | https://github.com/isl-org/ZoeDepth | Optional metric depth backend in dashboard |
| **SASVi** | https://github.com/MECLabTUDA/SASVi | Temporal surgical video segmentation baseline |

### 4. Verify Installation (37 Unit Tests)
```bash
python framework/tests/run_all_tests.py
```

### 5. Launch the Dashboards
- **Simulation / Unified Dashboard (port `5001`):**
```bash
python vision_v3.py
# Open http://127.0.0.1:5001 in your browser
```
- **Real-Robot Single-View Dashboard (port `5002` — Addverb Syncro 5 & Niryo Ned2):**
```bash
python vision_realrobot.py --port 5002
# Open http://127.0.0.1:5002 in your browser (see docs/REAL_ROBOT_DEPLOYMENT.md)
```
From the dashboard, you can launch **Isaac Sim** (`psm`, `niryo_ned2`, `psm_liver`) or **Gazebo** (`ned2`), switch between **Imitation**, **Tracking (Legacy SAM2)**, **Tracking (Neuro-Symbolic Framework)**, **Dual-Arm Simultaneous**, and **Load Simulated Anatomy (Liver Retraction)**.

---

## Simulator Repositories (Isaac Sim & Gazebo)

To reproduce the closed-loop robot simulations, set up the upstream simulator containers and copy our `low_level_control/` scripts inside them as documented in [`docs/SIMULATION_SETUP.md`](docs/SIMULATION_SETUP.md):

- **Isaac Sim + dVRK Robotic Surgery (`i4h-workflows`)**: https://github.com/isaac-for-healthcare/i4h-workflows
- **Gazebo + ROS Noetic + Niryo Ned2 (`ned_ros`)**: https://github.com/NiryoRobotics/ned_ros
- **Addverb Syncro 5 Python SDK & URDF (`Syncro_5`)**: https://github.com/HumanoidAddverb/Syncro_5
