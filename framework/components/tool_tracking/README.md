# T05: Tool Detection & Tip Tracking (Both Alternate TipTracker KF & V8 YOLO+KF)

## i. Why It Is Used
Tracks surgical instrument tips smoothly through frame dropouts and identifies tool hazard classes for symbolic clinical rules.

## ii. Where It Is Used
Stage 3 of `framework/pipeline.py` and `framework/evaluation/eval_tracking_degradation.py`.

## iii. What It Does
Implements BOTH Alternate (`AlternateTipTracker` wrapping `tracking_math.TipTracker` 4-state KF) AND V8 (`V8YOLOToolTracker` 6-class CholecTrack20 detector + multi-track KF) plus side-by-side ablation.

## iv. How It Does It
Uses 4-state constant-velocity `cv2.KalmanFilter` for sub-millisecond prediction/correction and nearest-neighbor multi-tool track association.

## v. References & Citations
- Nwoye et al. (2024), *CholecTrack20: Multi-Perspective Surgical Tool Tracking*.
- Kalman, R. E. (1960), *A New Approach to Linear Filtering and Prediction Problems*.

## vi. Test Results
- `test_tool_tracker.py`: 2/2 PASSED (independent Alt & V8 trackers, dropout recovery, multi-tool association, E2E integration).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
T05/T20 Ablation: Alt TipTracker KF jitter=`4.633 px` (vs Raw `6.932 px`), p50=`0.0068 ms`, dropout recovery=`99.33%`; V8 YOLO+KF RMSE=`5.086 px`, jitter=`4.624 px`, p50=`0.0072 ms`, dropout recovery=`99.33%`, 0 ID switches.
