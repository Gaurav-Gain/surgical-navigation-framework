# T07: Per-Anchor Metric Depth & Occlusion Maintenance

## i. Why It Is Used
Provides per-anchor conformal depth intervals `[Zj(1-qZ), Zj(1+qZ)]` and prevents foreground tool occlusion or monocular depth spikes from corrupting 3D safety bounds.

## ii. Where It Is Used
Stage 4 of `framework/pipeline.py` (paired with `DA_V2_Metric vits` / `ZoeDepth` in `vision_models.py`).

## iii. What It Does
Samples robust median patch depth scaled by `beta_surg`, forward-fills occluded anchors as `DEGRADED_OCCLUDED` with staleness inflation, and clamps non-physical frame-to-frame Z-jumps.

## iv. How It Does It
Checks overlap with tool mask, applies `max_z_jump_m` rate limiter, and outputs `AnchorDepthInterval` objects.

## v. References & Citations
- Yang et al. (2024), *Depth Anything V2*, NeurIPS.
- Fehrentz et al. (2026), *Surg4D*, arXiv:2604.00867.

## vi. Test Results
- `test_depth_maintenance.py`: 2/2 PASSED (interval math, occlusion forward-fill, Z-jump filtering, fallback, E2E integration).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
Integrated in RTX 5080 pipeline: combined `anchors_and_depth` p50=`4.9925 ms` (`195.76 FPS`).
