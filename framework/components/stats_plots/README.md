# T24: Statistical Tests & Publication Plots (Both V8 & Alternate)

## i. Why It Is Used
Ensures rigorous non-parametric statistical testing and generates camera-ready IJCAI publication figures.

## ii. Where It Is Used
`framework/evaluation/eval_closed_loop_sim.py` outputting to `/additional_storage/storage2/gaurav/ijcai2027_results/plots/`.

## iii. What It Does
Computes paired Wilcoxon signed-rank tests with Holm-Bonferroni correction, Cliff's delta effect sizes, and renders `violation_vs_alpha.png`, `violation_vs_certified_pareto.png`, and `latency_vs_safety_pareto.png`.

## iv. How It Does It
Uses `scipy.stats.wilcoxon`, exact step-down Holm-Bonferroni adjustment, Romano et al. effect-size thresholds, and headless Matplotlib Agg rendering.

## v. References & Citations
- Holm, S. (1979), *A Simple Sequentially Rejective Multiple Test Procedure*, Scand. J. Stat.
- Cliff, N. (1993), *Dominance Statistics*, Psychological Bulletin.

## vi. Test Results
- `test_stats_plots.py`: 1/1 PASSED (Wilcoxon, Cliff's delta, and all 3 plot generators).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
Generated all 3 publication PNG plots in `/additional_storage/storage2/gaurav/ijcai2027_results/plots/` and Holm-Bonferroni tables for both Dual Niryo Ned2 and dVRK PSM1+PSM2 (`p_holm < 0.05` vs `B1`, `B2`, `EXT-1a`, and `EXT-1b` across all 4 arms: `p_holm < 0.001` vs `B1`/`B2`/`EXT-1a`, `p_holm = 0.011–0.039` vs `EXT-1b`; `B3a`/`B3b` not significant at `alpha=0.05`).
