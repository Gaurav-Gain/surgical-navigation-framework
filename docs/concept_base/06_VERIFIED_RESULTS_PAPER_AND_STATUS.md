# Verified Benchmarks, Evaluation Scripts, IJCAI 2027 Paper & Project Status

## 1. Evaluation Scripts (`/home/gaurav/surgical_navigation_antigravity/framework/evaluation/`)

| Script | What It Evaluates & Key Output Directory (`/additional_storage/storage2/gaurav/ijcai2027_results/`) |
| :--- | :--- |
| `eval_cholect50_real.py` | Real `CholecT50` Track A (`77,267` triplets: **`100%` Recall / `0%` FAR**) & Track B (`900` PNGs, `B3+C2`: **`66.67%` Recall**, `J=+29.50`) $\to$ `cholect50_clinical_rules/` |
| `eval_imitatecholec_full_ablation.py` | `21`-combo 3D zero-origin tool tracking ablation (`16` demos, `3,455` frames; **`distal+EMA_0.25` = `11.10 mm` RMSE**, `1.50×` path) $\to$ `imitatecholec/` |
| `eval_cholectrack20_camera_compliance.py` | `533` camera transitions (`Full Shield 31.71%` 7-cls, `54.5%` Pan-X) $\to$ `cholectrack20_camera_compliance/` |
| `eval_private_lc_videos.py` & `eval_realtime_fps_optimization.py` | `21` LC videos (`10.59 FPS` sync, `ΔZ p50=1.38 mm`) & `3,200`-frame async FPS benchmark (**`25.18 FPS`**, `38.89 ms p50`, `874.2 MB` VRAM) $\to$ `stress_test/`, `realtime_fps/` |
| `eval_closed_loop_sim.py` | `N=25` paired OOD trajectories × `7` methods on dVRK PSM & Dual Ned2 (`Ours`: `12.40%` border cushion, **`0.00%` `<80%` clinical crop**, `0.0172 ms` vs `EXT-1b` `4.13 ms`) $\to$ `sim_results/` |
| `eval_comprehensive_ablation_and_trajectories.py` | `48`-config E2E stack ablation + `14,862` `BAPES` steps (`0.236 mm` max RCM) $\to$ `comprehensive_ablation/` |
| `isaac_sim_replay/` (`eval_isaac_*_physx.py`, `record_dual_psm_4videos.py`) | Live 60 Hz PhysX RCM & 4 dedicated RTX MP4 demos (`15.81 cm` working dist., `0.81 mm` dVRK mean RCM, `50.11 ms` halt) $\to$ `isaac_sim_physx_replay/` |
| `generate_ijcai_final_plots_and_filmstrips.py` | Regenerates `T24` Pareto/alpha plots + `T16` filmstrip (`ijcai_t16_qualitative_audit_filmstrip.png`) $\to$ `plots/` |
| `eval_organ_anchors_ablation.py` & `eval_qseg_border_containment.py` | Dual-dataset `OrganAnchor` per-organ ablation (`0/68` & `0/1,199` protected drops) + `q_seg` true-border containment (`96.8%–98.7%` CholecSeg8k, `91.8%` protected OOD m2caiSeg) $\to$ `organ_anchors_ablation/` |
| `eval_view_quality_smoke_ablation.py`, `eval_vq_crc_cholectrack20.py`, `calibrate_joint_crc_lambda.py` | Leak-free 3-split smoke ablation (Option 1 wins `64.67%` SMOKE / `83.67%` CLEAR), 5-category `VQ+CRC` eval (`70.0%` SMOKE abst at `lambda=0.35`), & joint 4-dataset CRC calibration $\to$ `view_quality_smoke_ablation/`, `vq_crc_cholectrack20/`, `calibration/joint_crc_lambda/` |
| `test_vision_v3_integration.py` | Full `vision_v3.py` integration test (`28/28` PASS across Legacy, Framework Mode, and Simulated Anatomy) $\to$ `dashboard_v3_integration_test/` |

---

## 2. Master Reports & Todo Tracking
- **Master Report (MD + PDF):** `/additional_storage/storage2/gaurav/ijcai2027_results/MASTER_COMPONENT_AND_SYSTEM_PERFORMANCE_REPORT.md` & `.pdf`
- **Side-by-Side Todo Comparison:** `/home/gaurav/surgical_navigation_antigravity/IJCAI 2027/IJCAI2027_Side_by_Side_Todo_Comparison.md` (**`29` Original Items DONE**, `0` partial, `0` pending, `1` parked `T25`, **`11` Extra Items DONE** `E01–E11`).

---

## 3. IJCAI 2027 Paper (`/home/gaurav/surgical_navigation_antigravity/ijcai2027_paper/`)
- **Title:** *"A Real-Time Neuro-Symbolic Conformal Safety Shield for Autonomous Laparoscopic Camera Control"*
- **Main Files:** `main.tex`, `references.bib`, compiled **`main.pdf` (`9` pages total**, zero blank half-pages).
- **Compile Command:** `cd /home/gaurav/surgical_navigation_antigravity/ijcai2027_paper && /home/gaurav/.local/bin/tectonic main.tex`
- **Figures (`ijcai2027_paper/figs/`):**
  - `fig1_architecture.pdf` (`fig1_architecture.py`) — Publication-grade Offline Calibration + Online Dual-Rate Closed-Loop Diagram
  - `fig2_conformal_and_b3.pdf` (`fig2_conformal_and_b3.py`) — `B0` vs `B2` vs `B3` Dice + per-organ $q_{\text{seg}}$ & coverage
  - `fig3_seg_and_anchors.png` (`generate_all_new_paper_figs.py`) — Same-frame `B0`/`B2`/`B3` segmentation + `B3` masks / 5 sticky anchors / conformal padding
  - `fig4_tools_and_3d_tracking.png` (`generate_all_new_paper_figs.py`) — `2×3` `YOLOv8` 6-instrument detection + distal tips + *ImitateCholec* `tissue_12` 3D zero-origin trajectory
  - `fig3_closed_loop_pareto.pdf` (`fig3_closed_loop_pareto.py`) — OOD violation vs filter latency + `3,200`-frame async throughput
  - `fig4_physx_audit_filmstrip.png` (`make_fig4_filmstrip.py`) — `1×5` live Isaac Sim Dual-PSM Endoscope strip across all 5 actions

---

## 4. Current Status, Public GitHub Release & Optional Items
- **All Core Engineering, Unified Dashboard (`vision_v3.py`), Live PhysX Demos & Paper Draft: COMPLETE ✅** (`38/38` framework unit tests PASS, `28/28` `vision_v3.py` integration checks PASS).
- **Public GitHub Repository:** https://github.com/Gaurav-Gain/surgical-navigation-framework (with fine-tuned Mask2Former B3 + YOLOv8 checkpoints released at `v1.0.0-weights`).
- **Optional Post-Freeze Items:**
  1. Surgeon sign-off on `/additional_storage/storage2/gaurav/ijcai2027_results/clinical_kg_verification/surgeon_signoff_risk_matrix_1page.md`.
  2. Physical Niryo Ned2 cobot execution (`T25`, `ned2_tracking_deploy.py --rcm`).
  3. Walkthrough Blocks `13–16` (`robot_telemetry_safety`, `cbf_qp_baseline`, `stats_plots`, `deployment_ned2`) if desired for interactive code review.
