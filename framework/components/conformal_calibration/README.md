# T09, T10 & T11: Split-Conformal `q_seg`, Leak-Free Nested LOSO `q_Z` & Latency-Coupled `eps_dyn(dt_sys)`

## i. Why It Is Used
Provides distribution-free, zero-retraining finite-sample uncertainty bounds for segmentation, monocular depth, and latency-induced spatial drift — the core IJCAI 2027 AI contribution.

## ii. Where It Is Used
Offline calibration (`eval_conformal_coverage.py`) feeding `calibration.json` into `framework/pipeline.py` (T11 runs online using T01 latency).

## iii. What It Does
Implements stratified clip-disjoint `CholecSeg8k` `q_seg` (clip & frame level), leak-free nested LOSO `SCARED` (`2 inner-train / 4 inner-cal`, `alpha_Z=0.20` + fixed-subject arm `alpha_Z=1/6`), and latency-coupled `eps_dyn(dt_sys)`.

## iv. How It Does It
Computes exact `ceil((n+1)(1-alpha))/n` split-conformal quantiles, clip-clustered 95% bootstrap CIs, median depth scale `beta_surg`, and velocity-integrated latency drift.

## v. References & Citations
- Angelopoulos & Bates (2023), *Conformal Prediction: A Gentle Introduction*.
- Allan et al. (2021), *SCARED*, arXiv:2101.01133.
- Lindemann et al. (2023), IEEE RA-L.

## vi. Test Results
- `test_conformal_calibration.py`: 3/3 PASSED (T09 clip-disjoint, T10 nested LOSO + secondary arm, T11 latency monotonicity & E2E).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
Eval 1A (proxy): clip cov=`0.8333`, frame a=0.10 cov=`0.9823` (`q_seg=0.024235`). Eval 1B SCARED LOSO: point cov=`0.9663`, `q_Z=0.12181`. Real BAPES kinematics (`tool1 p95=10.909 cm/s`, `v_norm_95=0.909083`): `eps_dyn(50ms)=0.065697`, `eps_dyn(100ms)=0.165879`.
