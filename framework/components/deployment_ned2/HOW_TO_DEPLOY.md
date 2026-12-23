# T25 (Parked for Hardware Run): How to Deploy on Physical Niryo Ned2 Cobot

> **Status:** Parked for physical hardware execution per project schedule; deployment code (`deployment_code/ned2_tracking_deploy.py`) and verification assets (`deployment_code/test_assets/ned2.urdf`) are verified and ready.

## 1. Hardware & Network Prerequisites
- **Robot:** Physical Niryo Ned2 (6-DOF cobot) powered on, calibrated, and reachable over Ethernet/Wi-Fi (default IP `10.10.10.10` or lab static IP).
- **Endoscope / Wrist Camera:** USB laparoscopic camera or webcam mounted on the Ned2 end-effector with rigid flange offset matching `deployment_code/test_assets/ned_with_camera.urdf`.
- **Host Workstation:** Ubuntu Linux with conda environment `sasvi` (`torch`, `opencv-python`, `numpy`, `scipy`) and ROS / `pyniryo` SDK installed.
- **Safety:** Physical E-stop button within reach; clear 60 cm radius around the Ned2 workspace; printed/phantom laparoscopic cholecystectomy board positioned 10–18 cm in front of the endoscope tip.

## 2. Pre-Deployment Verification Checklist (Offline — No Motion)
Run the existing offline verification tests before powering the physical arm:
```bash
cd /home/gaurav/surgical_navigation_antigravity
/home/gaurav/.conda/envs/sasvi/bin/python -m py_compile deployment_code/ned2_tracking_deploy.py
/home/gaurav/.conda/envs/sasvi/bin/python deployment_code/test_tracking_sim.py
```
Verify:
1. Forward kinematics & Jacobian match `ned2.urdf` (`test_fk_vs_tf.py`).
2. UDP loopback ports `5005` (tip telemetry), `5006` (R1 stop), `5007` (IBVS control), `5008` (dashboard telemetry) are free (`test_ros_loopback.py`).
3. Camera intrinsics in `config.py` (`CAMERA_PROFILES["laparoscope"]` or `"webcam"`) match the attached camera.

## 3. Deployment Steps
1. **Mount & Home:** Attach the camera mount, run Niryo Studio / `pyniryo` auto-calibration, and move the Ned2 to the trocar entry home pose.
2. **Record RCM Trocar Anchor:** Position the endoscope shaft through the phantom trocar ring and lock the world RCM point (`WORLD_RCM_POINT`).
3. **Start Perception & Safety Shield:** Launch `vision_v3.py` (with `ConformalSafetyShield` + `RCMGovernanceController` enabled, `RCM_HARD_MM = 1.0` to `3.0` mm for physical cobot).
4. **Launch Deploy Controller:** Start `deployment_code/ned2_tracking_deploy.py --rcm` in dry-run mode first (`--dry-run` if testing twists without actuation), then live mode at reduced velocity (`MAX_VEL <= 25 mm/s`).
