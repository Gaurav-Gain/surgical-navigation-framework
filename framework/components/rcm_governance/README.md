# T15: RCM Twist Scaling, Recovery-Only Hysteresis & Clinical Governance

## i. Why It Is Used
Guarantees hard Remote Center of Motion compliance (`e_RCM <= 1.0 mm`), prevents mode chatter without delaying safety escalations, and enforces 1.5 s takeover escalation.

## ii. Where It Is Used
Stage 8 of `framework/pipeline.py` and `framework/evaluation/eval_closed_loop_sim.py`.

## iii. What It Does
Applies uniform scalar twist scaling (preserving shaft coupling), 0.3 s recovery-only dwell hysteresis, and 1.5 s `MANUAL_TAKEOVER_REQUIRED` timeout with explicit surgeon reset.

## iv. How It Does It
Ranks action severity (`CenterTool < MultiOrganReframe < PullBack < Hold < SafeRetreat`), permits 0 ms escalation, enforces dwell on recovery, and scales 6D twist by available RCM headroom.

## v. References & Citations
- Kazanzides et al. (2014), *dVRK*, ICRA.
- IEC 62304 *Medical device software lifecycle*.

## vi. Test Results
- `test_rcm_governance.py`: 2/2 PASSED (0 ms escalation, 0.3 s recovery block/release, RCM <= 1.0 mm scaling, 1.5 s takeover + reset, E2E).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
Closed-loop RCM adherence: Dual Niryo Ned2 mean=`0.225 mm`, dVRK PSM mean=`0.145 mm` (strictly <= 1.0 mm); CPU p50=`0.0447 ms`.
