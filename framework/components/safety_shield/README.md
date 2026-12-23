# T14 (Alternate): Conformal IBVS-RCM Safety Filter (T14-v8 Parked)

## i. Why It Is Used
Enforces FoV preservation of protected anatomy under calibrated segmentation, depth, and latency uncertainty in < 0.5 ms CPU.

## ii. Where It Is Used
Stage 7 of `framework/pipeline.py` and `framework/evaluation/eval_closed_loop_sim.py`. Note: T14-v8 (5-step Euler interval rollout) is explicitly PARKED.

## iii. What It Does
Inflates protected organ anchors by `(q_seg + eps_dyn(dt_sys), q_Z)` and lexicographically selects `{CenterTool, MultiOrganReframe, PullBack, Hold, SafeRetreat}` with deadlock-free fallback.

## iv. How It Does It
Projects short-horizon worst-case camera motion across `[Z_min, Z_max]` and checks safe inner border `S` (7.5% or 10% under hemorrhage).

## v. References & Citations
- Zhou et al. (2026), *Event-Driven Graph Mining for Autonomous Laparoscopic Camera Control*, arXiv:2602.20500.
- Lindemann et al. (2023), IEEE RA-L.

## vi. Test Results
- `test_safety_shield.py`: 2/2 PASSED (all 5 actions, SafeRetreat override, reaction-time ablation, E2E integration).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
T14 Reaction-Time Ablation across `dt_sys in [15, 160] ms`: filter latency=`0.0082–0.0098 ms`; `q_seg=0.025` auto-scales `PullBack` rate from `2%` (15 ms) to `9%` (160 ms) keeping `0.0%–1.0%` true violation (vs `2.0%–4.0%` uncalibrated `q_seg=0.0`), while `q_seg=0.05` maintains `0.0%` true violation (`11% -> 25%` `PullBack`). RTX 5080 pipeline p50=`0.0811 ms`.
