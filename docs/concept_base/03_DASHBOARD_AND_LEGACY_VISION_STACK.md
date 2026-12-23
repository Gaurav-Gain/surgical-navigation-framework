# Operator Dashboard, Raw Frame Capture & Legacy Vision Stack

Before and alongside the modular IJCAI 2027 `framework/`, the live operator dashboard and vision servers handle raw frame acquisition (webcam / RTSP / Isaac Sim UDP `5014`/`5015`), Flask web rendering, and interactive teleoperation.

---

## 1. Main Workspace Vision & Dashboard Scripts (`/home/gaurav/surgical_navigation_antigravity/`)

| Script Path | Role & Key Details |
| :--- | :--- |
| `/home/gaurav/surgical_navigation_antigravity/vision_v3.py` | Latest live Flask + multi-robot vision server (`http://localhost:5001`). Captures external webcam frames (Robot 1 hand/tool tracking) and Isaac Sim UDP `5014`/`5015` JPEG streams (Endoscope + Overview), runs SAM 2 Tiny + Mask2Former + Depth, exposes `/telemetry/summary` (`T02`), and dispatches UDP `5005` (endoscope detections), `5006` (`START_IMITATION`/`STOP_ROBOT`), `5007` (`START_IBVS`), and `5010` (3D hand pose). |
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
