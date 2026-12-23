# T16: 14-Column PHI-Free Rationale Trace CSV Logger

## i. Why It Is Used
Provides deterministic, post-hoc clinical M&M and regulatory auditability (ISO 14971 / IEC 62304) without storing patient-identifiable health information (PHI).

## ii. Where It Is Used
Stage 9 of `framework/pipeline.py` and `framework/evaluation/eval_private_lc_videos.py`.

## iii. What It Does
Logs exact 14-column CSV per frame (`timestamp_ms`, `frame_id`, `tool_class`, `active_rule_ids`, `protected_organs`, `min_margin_px`, `q_seg`, `q_z`, `crc_lambda_score`, `status_tag`, `oar_alert_tier`, `fine_dissection_lock`, `rcm_error_mm`, `twist_scale`).

## iv. How It Does It
Thread-safe `csv.DictWriter` with configurable periodic flush and context-manager cleanup.

## v. References & Citations
- ISO 14971 & IEC 62304 clinical QA traceability guidelines.

## vi. Test Results
- `test_audit_logger.py`: 2/2 PASSED (14-column schema verification + E2E pipeline logging).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
Generated 210-row 14-column PHI-free rationale trace CSV at `/additional_storage/storage2/gaurav/ijcai2027_results/traces/private_lc_rationale_trace.csv` across 21 real LC videos.
