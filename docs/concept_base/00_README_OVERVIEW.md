# Current Concept Base: Neuro-Symbolic Conformal Safety Shield for Autonomous Laparoscopic Camera Control (IJCAI 2027)

> **Author / Researcher:** Gaurav Gain (Roll No: `25MM61R04`), M.Tech in Medical Imaging and Informatics, School of Medical Science and Technology, IIT Kharagpur  
> **Supervisors:** Dr. Debdoot Sheet & Dr. Subhamoy Mandal | **Primary Mentor:** Raviteja Sista  
> **Last Updated:** December 23, 2026 | **Framework Status:** Production-Integrated (`38/38` Unit Tests PASS, `vision_v3.py` Unified Dashboard `28/28` PASS, Public GitHub Repo + `v1.0.0-weights` Release Live, `9`-page IJCAI 2027 Paper Compiled)

---

## 1. Purpose of This Concept Base
This folder (`/home/gaurav/surgical_navigation_antigravity/current concept base/`) is a complete, self-contained technical handoff. Giving this folder to any new chat/agent enables it to immediately understand the **entire end-to-end system** — from raw endoscope/webcam RGB capture, through AI perception, distribution-free conformal calibration, symbolic clinical reasoning, the Flask operator dashboard, the `isaac-sim` Docker PhysX control servers and clients (both untouched originals and isolated safe replay/demo scripts), physical Niryo Ned2 deployment, and the compiled 9-page IJCAI 2027 paper.

---

## 2. Project Evolution (Phases 1 → 3)

| Phase | Stack & Simulator | Robot Platforms | Key Capabilities |
| :--- | :--- | :--- | :--- |
| **Phase 1** | ROS / MoveIt / Gazebo (Dockerized) | Single Niryo Ned2 | Sequential toggle between 1:1 Imitation OR IBVS Tracking, SAM 2 Tiny + ZoeDepth/DA_V2, software RCM, 3D organ proximity. |
| **Phase 2** | NVIDIA Isaac Sim 5.1.0 + Isaac Lab (`isaac-sim` Docker) + Host Flask UI | Dual opposing Niryo Ned2 (`niryo_ned2` & `niryo_ned2_01`) | Decoupled dual-server UDP architecture (no ROS), concurrent R1 Imitation + R2 IBVS/RCM via pure visual coupling, 30 Hz RTX Replicator streaming, 3-View Flask dashboard (`http://localhost:5001`). |
| **Phase 3 (Current)** | Modular IJCAI 2027 Framework (`framework/`) + Unified `vision_v3.py` + `isaac-sim-latest` PhysX + 10 Real Surgical Datasets | **Dual dVRK PSM** (`Robot_1`/`Robot_2`, incl. **2-Arm Liver Retraction**), **Dual Niryo Ned2**, & **Gazebo Ned2** (plus parked physical Ned2) | Fine-tuned **14-class Mask2Former B3** (`+Endoscapes2023`), **YOLOv8** (`distal+EMA_0.25`), **DARES** metric depth, **pairwise relative-depth calibration**, split-conformal (`q_seg`, `q_Z`, `eps_dyn`) + **4-dataset joint CRC (`lambda=0.35`)**, **Option 1 local-plume smoke detection**, **Clinical KG v2 (`R1–R6`)**, **5-Action Conformal Safety Shield** (`18 px` reframe hysteresis), **25%/60% elliptical centering hysteresis**, **RCM Governance**, **Manual Override (`Auto`/`CenterTool`/`Hold`/`Zoom +1.5cm->Hold`/`SafeRetreat`)**, **25.18 FPS** async GPU execution, and public GitHub repo (`Gaurav-Gain/surgical-navigation-framework`). |

---

## 3. Environment, Hardware & Storage Map

| Subsystem | Host / Container | Conda Env / Tool | Exact Path |
| :--- | :--- | :--- | :--- |
| **GPU Hardware** | Host Linux | — | NVIDIA RTX 5080 (16.6 GB VRAM, Blackwell `sm_120`) |
| **Core Framework & Tests** | Host Linux | `sasvi` (`/home/gaurav/.conda/envs/sasvi/bin/python`) | `/home/gaurav/surgical_navigation_antigravity/framework/` |
| **Legacy Vision & Orchestrator** | Host Linux | `sasvi` | `/home/gaurav/surgical_navigation_antigravity/` (`vision_v3.py`, `sim_orchestrator.py`) |
| **Standalone SAM3 Dashboard** | Host Linux | `sasvi` | `/home/gaurav/sam3_dashboard/` |
| **Original M2F + SAM3 Scripts** | Host Linux | `sasvi` | `/home/gaurav/automatic_detection_module/` |
| **Datasets, Results, Videos, Plots** | Host Linux (Large Storage) | — | `/additional_storage/storage2/gaurav/` |
| **Isaac Sim Control (Originals)** | Docker `isaac-sim` | `robotic_surgery` (`/opt/miniconda3/envs/robotic_surgery/bin/python`) | `/workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/` |
| **Isaac Sim PhysX Replay (Safe)** | Host → copied to `/tmp/` in `isaac-sim` | `sasvi` + `robotic_surgery` | `/home/gaurav/surgical_navigation_antigravity/framework/evaluation/isaac_sim_replay/` |
| **IJCAI 2027 Paper & Figures** | Host Linux | `/home/gaurav/.local/bin/tectonic` | `/home/gaurav/surgical_navigation_antigravity/ijcai2027_paper/` |

---

## 4. Hard Engineering Rules (Always Follow)
1. **Never modify original `isaac-sim` control scripts** (`psm_server.py`, `psm_ibvs.py`, `psm_imitation.py`, `niryo_auto_server.py`, `niryo_ibvs.py`, `niryo_imitation.py`) or `/home/gaurav/surgical_navigation_antigravity/sim_orchestrator.py`. All replay/demo variants live strictly in `/home/gaurav/surgical_navigation_antigravity/framework/evaluation/isaac_sim_replay/`.
2. **Clean container teardown:** Always verify zero orphan processes in `isaac-sim` after any simulation run:
   `docker exec isaac-sim pgrep -af 'psm_server|niryo_auto_server' || echo CLEAN_NO_ORPHANS`
3. **Storage rule:** All datasets, reports, videos, and plots go under `/additional_storage/storage2/gaurav/`, never in `/tmp` or cluttering the workspace.
4. **Regression verification:** Always run the master test suite after any edit to `framework/`:
   `/home/gaurav/.conda/envs/sasvi/bin/python /home/gaurav/surgical_navigation_antigravity/framework/tests/run_all_tests.py`

---

## 5. Quick-Start Commands
- **Run all 38 framework unit/integration tests:**
  `/home/gaurav/.conda/envs/sasvi/bin/python /home/gaurav/surgical_navigation_antigravity/framework/tests/run_all_tests.py`
- **Launch Unified Dashboard v3 (Legacy SAM2 + Neuro-Symbolic Framework + Simulated Anatomy + Gazebo/Isaac Sim):**
  `cd /home/gaurav && /home/gaurav/.conda/envs/sasvi/bin/python -u /home/gaurav/surgical_navigation_antigravity/vision_v3.py`
- **Public GitHub Repository & Fine-Tuned Weights (`v1.0.0-weights`):**
  `https://github.com/Gaurav-Gain/surgical-navigation-framework` (`./scripts/download_weights.sh`)
- **Record all 4 live Dual-PSM Isaac Sim RTX MP4 demos (`15.81 cm` working distance):**
  `/home/gaurav/.conda/envs/sasvi/bin/python /home/gaurav/surgical_navigation_antigravity/framework/evaluation/isaac_sim_replay/record_dual_psm_4videos.py`
- **Compile IJCAI 2027 paper (`main.pdf`):**
  `cd /home/gaurav/surgical_navigation_antigravity/ijcai2027_paper && /home/gaurav/.local/bin/tectonic main.tex`

---

## 6. Document Index
- **[01_END_TO_END_ARCHITECTURE_AND_PORTS.md](./01_END_TO_END_ARCHITECTURE_AND_PORTS.md)** — Full signal flow, UDP/HTTP port map, JSON RPC contracts, and Docker RTX `Xauthority` setup.
- **[02_CORE_FRAMEWORK_AND_16_COMPONENTS.md](./02_CORE_FRAMEWORK_AND_16_COMPONENTS.md)** — `NeuroSymSurgicalPipeline` (`pipeline.py`) and every component (`T01–T25`) with exact script paths, math, and tests.
- **[03_DASHBOARD_AND_LEGACY_VISION_STACK.md](./03_DASHBOARD_AND_LEGACY_VISION_STACK.md)** — Flask UI (`5001`), `vision_v3.py`, `sim_orchestrator.py`, `sam3_dashboard`, and `automatic_detection_module`.
- **[04_DOCKER_ISAAC_SIM_AND_ROBOT_CONTROL.md](./04_DOCKER_ISAAC_SIM_AND_ROBOT_CONTROL.md)** — Original `isaac-sim` scripts, isolated safe PhysX replay (`Dual dVRK PSM` & `Dual Niryo Ned2`), 4-video demo, and physical Ned2 deployment.
- **[05_DATASETS_MODELS_AND_CALIBRATION.md](./05_DATASETS_MODELS_AND_CALIBRATION.md)** — All 10 datasets, model checkpoints (`B0/B2/B3`, `YOLOv8`, `DARES`), fine-tuning, and `calibration.json` constants.
- **[06_VERIFIED_RESULTS_PAPER_AND_STATUS.md](./06_VERIFIED_RESULTS_PAPER_AND_STATUS.md)** — Master benchmarks, evaluation scripts, 9-page IJCAI 2027 paper map, and current freeze status.
