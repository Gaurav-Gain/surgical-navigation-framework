# T12: 1D Conformal Risk Control (CRC) Gate (Both V8 & Alternate + Ablation)

## i. Why It Is Used
Prevents silent perception failure (un-abstained OAR false negatives) by calibrating an abstention gate with a finite-sample expected risk guarantee.

## ii. Where It Is Used
Stage 5 of `framework/pipeline.py` and `framework/evaluation/eval_conformal_coverage.py`.

## iii. What It Does
Implements BOTH V8 (`CRCAbstentionGate` 1D monotone `lambda -> (tau_conf, tau_iou)` calibrated via Angelopoulos et al. ICLR 2024) AND Alternate (`VQConfidenceGate`) with ablation.

## iv. How It Does It
Selects smallest `lambda` on calibration set satisfying `(n * R_hat(lambda) + 1)/(n + 1) <= delta_FN`.

## v. References & Citations
- Angelopoulos, Bates, Fisch, Lei & Schuster (2024), *Conformal Risk Control*, ICLR 2024.

## vi. Test Results
- `test_crc_gate.py`: 2/2 PASSED (CRC calibration, VQ fallback, 6-setting ablation, E2E abstention).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
T12 Ablation: V8 CRC (`delta=0.02`) achieved `1.0%` empirical FN leakage at `87.25%` CERTIFIED; V8 Clip-Grouped CRC (`delta=0.05`) achieved `0.0%` FN leakage at `23.25%` CERTIFIED; Alt VQ+Conf (`tau=0.35`) achieved `1.75%` FN leakage at `92.25%` CERTIFIED. CPU latency p50=`0.0311 ms`.
