# T06: Sticky Interior-Tracking Organ Anchors (+ Naive Ablation)

## i. Why It Is Used
Prevents the progressive border-cropping loophole where naive controllers drop organ anchors as soon as an organ touches the image edge.

## ii. Where It Is Used
Stage 4 of `framework/pipeline.py` and `framework/evaluation/eval_conformal_coverage.py`.

## iii. What It Does
Extracts 5 canonical anchors (`centroid + top/bottom/left/right extrema`) in focal-normalized coordinates; never drops `Target_Structure`, `Conditional_Target`, or `Organ_at_Risk`; applies 2 px / 6 px hysteresis strictly to oversized `Liver` / `Abdominal Wall`.

## iv. How It Does It
Projects pixel extrema via `(u-cx)/fx, (v-cy)/fy`, checks oversized span (>50% W/H), and maintains per-anchor exclusion hysteresis.

## v. References & Citations
- Strasberg & Brunt (2010), *Critical View of Safety*, JACS.
- Mascagni et al. (2023), *Endoscapes*.

## vi. Test Results
- `test_organ_anchors.py`: 2/2 PASSED (OAR never-drop invariant, 2/6 px Liver hysteresis, naive ablation, E2E integration).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
T06 Ablation (25 border frames): Sticky OAR anchor drops=`0` vs Naive drops=`25`; oversized Liver centroid preserved `25/25` frames.
