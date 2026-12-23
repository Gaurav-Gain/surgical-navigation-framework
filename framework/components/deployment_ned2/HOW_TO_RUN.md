# T25 (Parked for Hardware Run): How to Run Physical Niryo Ned2 Tracking & Safety Shield

## 1. Terminal 1 — Vision, Conformal Shield & Audit Logger
```bash
cd /home/gaurav/surgical_navigation_antigravity
conda activate sasvi
python vision_v3.py
```
Open the dashboard at `http://localhost:5001` and verify:
- Live camera feed is active (`CLEAR` in `ViewQualityGate`).
- `/telemetry/summary` displays live `rcm_deviation_mm` and `tracking_state` (T02 fix).

## 2. Terminal 2 — Physical Niryo Ned2 RCM-IBVS Controller
```bash
cd /home/gaurav/surgical_navigation_antigravity/deployment_code
conda activate sasvi
python ned2_tracking_deploy.py --rcm --robot-ip 10.10.10.10
```

## 3. Live Controls & Safety Overrides
- **Start Tracking:** Click **Start Tracking** in the dashboard (sends `START_IBVS` on UDP `5007`).
- **Emergency Stop (Software):** Click **Stop** (sends `STOP_ROBOT` on UDP `5006`/`5007`) or press `Ctrl+C` (triggers clean zero-velocity stop).
- **Organ-Proximity Auto-Halt (T03):** If 3D tool-to-OAR distance drops below `4.0 cm`, the controller automatically halts R2 and broadcasts `STOP_ROBOT` to R1.
- **Takeover Reset (T15):** If smoke/occlusion persists `> 1.5 s`, status transitions to `MANUAL_TAKEOVER_REQUIRED`; clean lens until `CLEAR` and confirm console recovery before resuming.

## 4. Output Artifacts
- 14-column PHI-free Rationale Trace CSV: `/additional_storage/storage2/gaurav/ijcai2027_results/traces/ned2_physical_trace.csv`
- Per-component latency/VRAM CSV: `/additional_storage/storage2/gaurav/ijcai2027_results/stress_test/ned2_physical_profile.csv`
