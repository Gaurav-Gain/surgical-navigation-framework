# Operator Dashboard, Raw Frame Capture & Legacy Vision Stack

Before and alongside the modular IJCAI 2027 `framework/`, the live operator dashboard and vision servers handle raw frame acquisition (webcam / RTSP / Isaac Sim UDP `5014`/`5015`), Flask web rendering, and interactive teleoperation.

---

## 1. Main Workspace Vision & Dashboard Scripts (`/home/gaurav/surgical_navigation_antigravity/`)

| Script Path | Role & Key Details |
| :--- | :--- |
| `/home/gaurav/surgical_navigation_antigravity/vision_v3.py` + `templates/index_v3.html` | Unified Flask v3 dashboard (`http://localhost:5001`, verified `28/28` integration checks). Supports Gazebo (`ned2_sim_new`), Isaac Sim (`isaac-sim-latest` PSM/Ned2), Legacy SAM2/ZoeDepth/DA_V2, **Neuro-Symbolic Framework Mode** (`Use Neuro-Symbolic Framework` + `Fine Dissection Lock`), **Load Simulated Anatomy (Liver Retraction)** (Launch-gated via `▶ Launch`, instant 2-view switch, `W/S/A/D/Q/E/R/Stop`), **Manual Override** dropdown (`Auto`, `CenterTool`, `Hold`, `Zoom In (+1.5cm → Hold)`, `SafeRetreat`), and clean `shutdown_everything()` teardown (`atexit`, `SIGINT`, `SIGTERM`, `SIGHUP`, unconditional `⏹ Stop`). |
| `/home/gaurav/surgical_navigation_antigravity/sim_anatomy_manager.py` | Thread-safe (`RLock`) in-process controller for 2-Arm Simulated Liver Retraction (`psm_liver_retraction_server.py`): runs `NeuroSymSurgicalPipeline`, enforces **`25% / 60%` elliptical centering hysteresis**, exact **`1.5 cm` `q2` zoom step -> `Hold`**, and clean Docker teardown. |
| `/home/gaurav/surgical_navigation_antigravity/framework_dashboard_runner.py` | Thread-safe (`RLock`) async `Mask2Former B3 + DARES + YOLOv8` runner for Framework Mode in `vision_v3.py` (sets `torch.backends.cudnn.benchmark = False` for fast Blackwell startup, applies `25% / 60%` centering hysteresis + Manual Override, broadcasts governed UDP packets). |
| `/home/gaurav/surgical_navigation_antigravity/run_live_liver_framework.py` | Standalone OpenCV HUD runner for 2-Arm Liver Retraction + `center_radial_frac()` (`25%` inner / `60%` outer elliptical deadband helper). |
| `/home/gaurav/surgical_navigation_antigravity/vision_v2.py` | Earlier Phase 2 dual-robot Flask vision server with `/telemetry/summary` hook. |
| `/home/gaurav/surgical_navigation_antigravity/sim_orchestrator.py` | Automates launching the host dashboard and Docker `isaac-sim` servers/clients for Dual Ned2 / PSM sessions (**kept untouched**). |
| `/home/gaurav/surgical_navigation_antigravity/vision_models.py` | Unified wrapper for `SAM 2.1 Hiera Tiny`, `Mask2Former`, `Depth Anything V2 Small`, and `ZoeDepth`. |
| `/home/gaurav/surgical_navigation_antigravity/tracking_math.py` | Legacy 4-state Kalman `TipTracker` and `get_tip_and_angle` mask tip extractor (reused by `framework/components/tool_tracking/tool_tracker.py`). |
| `/home/gaurav/surgical_navigation_antigravity/telemetry.py` | Thread-safe UDP telemetry broadcaster & listener helpers. |
| `/home/gaurav/surgical_navigation_antigravity/config.py` | Port constants (`5001`, `5005–5015`), camera defaults, and model paths. |
| `/home/gaurav/surgical_navigation_antigravity/camera_intrinsic.py` | Pinhole camera intrinsics calibration and pixel-to-3D backprojection helpers. |

---

## 2. Standalone SAM3 Dashboard (`/home/gaurav/sam3_dashboard/`)

| Script Path | Role & Key Details |
| :--- | :--- |
| `/home/gaurav/sam3_dashboard/app_allmodules.py` | All-in-one Flask app combining SAM3/SAM2 segmentation, depth, and UI streaming. |
| `/home/gaurav/sam3_dashboard/vision_v2.py` & `vision.py` | Dashboard-specific vision loops and overlay renderers. |
| `/home/gaurav/sam3_dashboard/depth_calibration.py` | Metric depth scaling helpers. |
| `/home/gaurav/sam3_dashboard/config.py` | Dashboard configuration. |
| `/home/gaurav/sam3_dashboard/templates/index.html` | 2-View / 3-View HTML operator console (Endoscope feed, Overview feed, Webcam feed, click/drag target init, AR 3D safety zone overlay, and live RCM/OAR telemetry cards). |

---

## 3. Standalone Segmentation & Auto-Prompting (`/home/gaurav/automatic_detection_module/`)

| File Path | Role & Key Details |
| :--- | :--- |
| `/home/gaurav/automatic_detection_module/mask2former_cholec_dice.pth` | **Original baseline `B0` Mask2Former checkpoint** (13 `CholecSeg8k` classes). |
| `/home/gaurav/automatic_detection_module/allorgan.py` | Multi-organ segmentation inference script. |
| `/home/gaurav/automatic_detection_module/allorgan_sasvi.py` | `sasvi`-env multi-organ + SASVI integration test script. |
| `/home/gaurav/automatic_detection_module/mask2formerSAM3.py` | Mask2Former auto-prompting + SAM3 refinement pipeline. |

---

## 4. How Raw Frames Flow Into the IJCAI 2027 Framework
1. **Live Simulation Mode:** `psm_server_safe.py` (or `niryo_auto_server_safe.py`) renders `640×480` RTX Endoscope (`UDP 5014`) and Overview (`UDP 5015`) frames inside `isaac-sim`. The host controller (`LatestJpegReceiver`) decodes them to BGR `np.ndarray` and feeds `NeuroSymSurgicalPipeline.step(frame_bgr, ...)` or the closed-loop IBVS+KG+Shield loop.
2. **Offline Clinical Video / Dataset Mode:** Evaluation scripts (`eval_private_lc_videos.py`, `eval_realtime_fps_optimization.py`, `eval_cholect50_real.py`) read frames via `cv2.VideoCapture` or `cv2.imread`, pass them into `NeuroSymSurgicalPipeline.step()`, and log per-frame latency, conformal margins, KG rules, and 14-column audit CSVs.
