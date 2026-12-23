# T13: Symbolic Clinical Safety Rulebase v2 (Both V8 `R1–R6` & Alternate `R1–R5`)

## i. Why It Is Used
Grounds camera protection and proximity alerts in traceable SAGES Safe Cholecystectomy clinical roles so the camera protects OARs while ignoring harmless `Fat`.

## ii. Where It Is Used
Stage 6 of `framework/pipeline.py`, `framework/evaluation/eval_clinical_rules.py`, and synced with `IJCAI 2027/neurosym/clinical_kg.json`. See `KG_DOCUMENTATION.md` for full 5-part KG proof & schema.

## iii. What It Does
Implements 7-role ontology, exact conformal 3D distance lower bound `Delta_d_conf`, Horn-clause rules `R1–R5` (Alternate) and `R1–R6` (V8 adding hemorrhage escalation), and 0.5 s persistence / 2.0 s cooldown.

## iv. How It Does It
Evaluates canonicalized observations in O(|O_vis|) deterministic Python predicates with per-organ persistence & refractory timers.

## v. References & Citations
- Strasberg & Brunt (2010), *JACS*.
- SAGES (2018), *Safe Cholecystectomy Program*.
- Nwoye et al. (2022), *CholecT50*, Medical Image Analysis.

## vi. Test Results
- `test_clinical_kg_v2.py`: 2/2 PASSED (Delta_d_conf, R1-R6 rules, persistence/cooldown, V8 vs Alt ablation, E2E).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
T19 Stratified Eval: V8 `R1–R6` OAR-Alert Recall=`100.0%` (Alt `R1–R5`=`90.0%`, missing 10 hemorrhage cases), False-Alert Rate=`0.0%` on both no-OAR and passive-OAR strata; mean latency=`0.00299 ms` (V8) / `0.00337 ms` (Alt).
