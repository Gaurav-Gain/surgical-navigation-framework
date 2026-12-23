# T17: Control Baselines — Both V8 (`EXT-1a/1b` CBF-QP) & Alternate (`B1–B3b`)

## i. Why It Is Used
Provides fair, unconfounded control-theoretic baselines (including Conformal CBF-QP with identical VQ, CRC, rules, and conformal cushions) for IJCAI closed-loop evaluation.

## ii. Where It Is Used
`framework/evaluation/eval_closed_loop_sim.py` (T23).

## iii. What It Does
Implements `B1` (Pure IBVS), `B2` (IBVS+VQ), `B3a` (Rules-Only), `B3b` (Conformal-Only), `EXT-1a` (Deterministic CBF-QP), `EXT-1b` (Conformal CBF-QP), and unified dispatcher.

## iv. How It Does It
Formulates 1-step myopic CBF-QP with hard RCM constraint and soft FoV slack variable, solved via `scipy.optimize.minimize` (SLSQP).

## v. References & Citations
- Ames et al. (2019), *Control Barrier Functions: Theory and Applications*, ECC.
- Uncertainty-Adaptive CBF-QP for Laparoscopic FoV Control (2024–2026 surgical robotics literature).

## vi. Test Results
- `test_cbf_qp_baseline.py`: 1/1 PASSED (EXT-1a, EXT-1b, and all 7 method dispatches + invalid-method error path).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
T23 dVRK OOD: `Ours` (`1.13%` viol, `0.0113 ms`) significantly outperforms `EXT-1a` (`28.53%`, `2.5484 ms`, `p_holm=3.6e-5`) and `EXT-1b` (`2.07%`, `4.4386 ms`, `p_holm=0.0174`) at `~393x` lower compute. Dual Ned2 OOD: `Ours` (`1.00%`, `0.0120 ms`) beats `EXT-1a` (`34.53%`, `2.5434 ms`) and `EXT-1b` (`2.00%`, `4.4679 ms`, `p_holm=0.0170`).
