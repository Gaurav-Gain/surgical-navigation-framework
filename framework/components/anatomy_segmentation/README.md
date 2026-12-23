# T04: Anatomy Segmentation & Multi-Setting Ablation

## i. Why It Is Used
Provides per-class surgical anatomy masks and confidence scores required for 5-anchor extraction, R6 hemorrhage area checking, and CRC abstention.

## ii. Where It Is Used
Stage 2 of `framework/pipeline.py` and `framework/evaluation/eval_private_lc_videos.py`.

## iii. What It Does
Verifies local checkpoints (`mask2former_cholec_dice.pth`, `sam2.1_hiera_tiny.pt`), runs multi-class `Mask2Former` inference, and benchmarks precision/resolution/threshold settings.

## iv. How It Does It
Translates legacy Swin keys, runs PyTorch inference in FP32/BF16 at configurable input size (299/384/512), upsamples mask logits, and returns per-class `OrganMaskPrediction` objects.

## v. References & Citations
- Cheng et al. (2022), *Mask2Former*, CVPR.
- Hong et al. (2020), *CholecSeg8k*, arXiv:2012.12453.
- Ravi et al. (2024), *SAM 2*, Meta AI.

## vi. Test Results
- `test_segmentation.py`: 2/2 PASSED (checkpoint verification, fast synthetic mode, ablation runner, E2E pipeline).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
Real RTX 5080 Ablation (`mask2former_cholec_dice.pth`): FP32@299=`24.742 ms p50` (`40.47 FPS`, `523.11 MB`) outperformed BF16@299=`29.345 ms p50` (`33.74 FPS`, `520.26 MB`); BF16@384=`30.557 ms p50` (`31.94 FPS`, `579.46 MB`, conf `0.998`).
