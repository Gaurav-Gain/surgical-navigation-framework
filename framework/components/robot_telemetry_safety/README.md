# T02 & T03: Robot Telemetry JSON Schema & Organ-Proximity Critical Halt

## i. Why It Is Used
Fixes two verified live-code safety/telemetry bugs from `04_MTP_RESULTS_AND_CODE_AUDIT.md`: missing `rcm_deviation_mm`/`tracking_state` fields in UDP 5008 packets and unenforced organ-proximity halt (< 4.0 cm).

## ii. Where It Is Used
Patched live inside `isaac-sim` (`niryo_ibvs.py` & `psm_ibvs.py`) and modularized in `framework/components/robot_telemetry_safety/telemetry_safety.py`.

## iii. What It Does
Formats schema-compliant UDP 5008 dashboard packets and enforces dual-robot critical halt (stops R2 via `STOP` and sends `STOP_ROBOT` to R1 on UDP 5006 when `dist_3d < 0.04 m`).

## iv. How It Does It
`evaluate_critical_halt()` checks hard RCM and 4.0 cm proximity thresholds; `dispatch_dual_robot_halt()` executes R2 stop callback and UDP broadcast.

## v. References & Citations
- ISO 14971:2019 *Medical devices — Application of risk management*.
- Kazanzides et al. (2014), *dVRK*, ICRA.

## vi. Test Results
- `test_telemetry_safety.py`: 2/2 PASSED (packet schema, halt decision logic, and live UDP loopback verification) + `py_compile` PASSED inside `isaac-sim`.
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
Live `niryo_ibvs.py` and `psm_ibvs.py` patched and syntax-verified; 100% dual-robot halt delivery verified over UDP loopback.
