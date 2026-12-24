# Docker `isaac-sim` Control Scripts, Safe PhysX Replay & Robot Deployment

## 1. Original Untouched Scripts Inside `isaac-sim` Docker
**Location inside container `isaac-sim` (`conda` env `robotic_surgery`):**  
`/workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/scripts/environments/state_machine/robot_control_antigravity/`

> **Rule:** Never modify these original scripts. All replay/demo changes live in `framework/evaluation/isaac_sim_replay/`.

| Script (Inside Docker) | Role |
| :--- | :--- |
| `launch_gui.py` | Boots Isaac Sim GUI via `AppLauncher(headless=False)`. |
| `niryo_server.py` / `niryo_auto_server.py` | Dual Niryo Ned2 PhysX server (`10 cm` surgical/endoscope rods, Lula Positional IK, numerical 6×6 Jacobian, UDP `5012`/`5013` RPC, UDP `5014`/`5015` 30 Hz RTX JPEG). |
| `niryo_imitation.py` / `niryo_ibvs.py` | Dual Ned2 R1 1:1 imitation (`5010`/`5006` $\to$ `5012`) and R2 IBVS+RCM (`5005`/`5007` $\to$ `5013`, `5008` telemetry, `< 4 cm` `STOP_ROBOT` `T03`). |
| `psm_server.py` | Dual dVRK PSM PhysX server (`5 cm` blue rod on `Robot_1`, tip-mounted RTX endoscope on `Robot_2`, `DifferentialIKController` + PhysX `get_jacobians()`). |
| `psm_liver_retraction_server.py` | (`isaac-sim-latest`) 2-Arm Interactive Liver Retraction server with deformed abdominal organs (`Liver`, `Gallbladder`, `Fat`), keyboard Arm 0 control (`W/S/A/D/Q/E`), `GET_GT_SCENE`, `GET_IBVS_STATE`, and UDP `5014`/`5015` streaming. |
| `psm_imitation.py` / `psm_ibvs.py` | Dual dVRK PSM R1 1:1 imitation and R2 IBVS+RCM (`T02` `CHASING`/`HALTED` + `T03` `STOP_ROBOT` in `50.11 ms`). |

**Mounted USD/URDF Assets:** `/home/gaurav/docker/isaac-sim/documents` $\to$ `/root/Documents` (`niryo_ned2.usd`, `niryo_ned2.yaml`, `niryo_ned2.urdf`).

---

## 2. Isolated Live PhysX Replay & Demo Scripts (Host → Docker `/tmp/`)
**Directory:** `/home/gaurav/surgical_navigation_antigravity/framework/evaluation/isaac_sim_replay/`

| Script Path | Purpose & Key Fixes / Features |
| :--- | :--- |
| `psm_server_safe.py` | Safe copy of `psm_server.py`: wraps `rgb_annotator.get_data()` for headless safety; sets explicit square-pixel USD apertures (`horizontalAperture=20.955 mm`, `verticalAperture=15.716 mm`, `focalLength=18.0 mm`); adds `compute_r1_distal_tip_world()` so `GET_ANCHOR` returns the true distal blue tip (`z=0`); adds `SET_ORGANS` to spawn colored 3D `UsdGeom.Sphere` organ markers; adds `--arm_half_sep` (`0.14 m` default, `0.075 m` for `15.81 cm` close-up demo). |
| `niryo_auto_server_safe.py` | Safe copy of `niryo_auto_server.py`: wraps `get_data()` for headless safety and computes `r2` FK via `r2.ik_solver.compute_forward_kinematics` (`+10 cm` rod tip) to avoid stale headless USD Xform caches. |
| `eval_isaac_psm_physx.py` & `ablate_isaac_psm_rcm.py` | Runs **Part A** (unmodified `psm_ibvs.py`: `0.1927 mm` max RCM, `50.11 ms` `STOP_ROBOT`) and **Part B** (closed-loop `NeuroSym` shield + 6-config half-rod `2.5 cm` RCM ablation; winner **`A3_Pivot_Drift_AdaptVel`**: **`0.81 mm` mean / `2.08 mm` max RCM**, `0.0%` viol @ 40 steps). |
| `eval_isaac_ned2_physx.py` & `ablate_isaac_ned2_rcm.py` | Runs Dual Ned2 Part A + Part B (6-config half-rod `5.0 cm` RCM ablation; winner **`A0_OpenLoop_Lam008`**: `2.81 mm` mean / `3.77 mm` max RCM, `150.3 ms` `STOP_ROBOT`). |
| `record_dual_psm_demo.py` | Single combined 5-scenario live RTX MP4 demo (`FX=FY=549.75 px` matching USD camera, `ConformalSafetyShield(fx=FX, fy=FY)`, `dual_psm_live_demo.mp4`). |
| `test_liver_retraction_5modes.py` | Extensive 5-mode verification against `psm_liver_retraction_server.py` in `isaac-sim-latest` (`CenterTool`, `MultiOrganReframe`, `PullBack` `q2: 11.0→6.47 cm`, `SafeRetreat` + Arm 0 `STOP`, `Hold` on smoke + recovery; **`0.000–0.001 mm` max RCM**). |

---

## 3. Dual Niryo Ned2 vs. Dual dVRK PSM Configuration Differences
The **neuro-symbolic safety brain is 100% identical**; only the low-level hardware kinematics adapter changes:

| Parameter | Dual Niryo Ned2 (6-DOF Cobot) | Dual dVRK PSM (Surgical RCM) |
| :--- | :--- | :--- |
| **Endoscope Rod / Trocar** | `10.0 cm` rod $\to$ **`5.0 cm`** half-rod | `5.0 cm` rod $\to$ **`2.5 cm`** half-rod |
| **RCM Low-Level Controller** | **`A0_OpenLoop_Lam008`** (`2.81 mm` mean / `3.77 mm` max) | **`A3_Pivot_Drift_AdaptVel`** (`0.81 mm` mean / `2.08 mm` max; Part A `0.193 mm`) |
| **Emergency Halt (`T03`)** | `150.3 ms` (`STOP_ROBOT` on UDP `5006`) | `50.11 ms` (`STOP_ROBOT` on UDP `5006`) |

---

## 4. Real-Robot Deployment (`vision_realrobot.py`, Niryo Ned2 & Addverb Syncro 5)
- **Dedicated Single-View Dashboard:** `/home/gaurav/surgical_navigation_antigravity/vision_realrobot.py` + `templates/index_realrobot.html` (port `5002`): supports switching between **Original Mode** (`SAM2 + ZoeDepth/DA_V2`) and **New Neuro-Symbolic Framework Mode** (`Mask2Former B3 + DARES + YOLOv8 + Conformal Safety Shield + Manual Override`), streaming on UDP `5010` (`START_IBVS`/`STOP_ROBOT` on `5007`, telemetry on `5008`).
- **Physical Niryo Ned2 (ROS Noetic Docker `ned2_sim_new`):** `/home/gaurav/surgical_navigation_antigravity/deployment_code/ned2_tracking_deploy.py` (`--rcm` / `--no-rcm`, supports both legacy IBVS and governed `cmd_twist_6d` execution with URDF Jacobian + RCM pivot + joint-limit safety).
- **Physical Addverb Syncro 5 (Pure-Python `cobot_py` SDK):** `/home/gaurav/surgical_navigation_antigravity/deployment_code/syncro5_tracking_deploy.py` + official kinematic URDF `deployment_code/test_assets/syncro5.urdf` (`base_link` $\to$ `Link_6`, `Joint_1..Joint_6`), running directly on host via `HumanoidAddverb/Syncro_5` (`python_examples` branch).
- **Readiness & Tests:** `/home/gaurav/surgical_navigation_antigravity/framework/components/deployment_ned2/` (`HOW_TO_DEPLOY.md`, `HOW_TO_RUN.md`, `EVALUATION_SCENARIOS.md`, `tests/test_deployment_ned2.py`).
