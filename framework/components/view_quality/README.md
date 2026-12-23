# T08: Sub-Millisecond OpenCV View-Quality Gate

## i. Why It Is Used
Detects electrocautery smoke, blur, and hemorrhage/specular lens contamination in < 1 ms CPU so the camera freezes gracefully instead of jittering on corrupted frames.

## ii. Where It Is Used
Stage 1 of `framework/pipeline.py` and `framework/evaluation/eval_tracking_degradation.py`.

## iii. What It Does
Classifies frames into `CLEAR`, `SMOKE`, or `CONTAMINATED` using Focus F(t) (Laplacian variance), Contrast C(t) (p95-p5 luminance), and persistent Contamination S_cont(t).

## iv. How It Does It
Uses fast stride-slicing downsampling (160x120), OpenCV `Laplacian`, percentile contrast, and specular/dark/blood-wash pixel fractions with persistence counter.

## v. References & Citations
- Nwoye et al. (2024), *CholecTrack20* (1 fps visual challenge tags).

## vi. Test Results
- `test_view_quality.py`: 2/2 PASSED (clear/smoke/contaminated classification, empty input edge case, E2E abstention).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
T20 Eval on real surgical video + degradation challenges: Precision=`1.0`, Recall=`1.0`, F1=`1.0`, p50=`0.5087 ms` (< 1 ms verified; `0.7160 ms` across 21 LC videos).
