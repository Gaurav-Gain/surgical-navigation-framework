# Datasets, Model Checkpoints & Conformal Calibration

## 1. Datasets Inventory (`/additional_storage/storage2/gaurav/datasets/`)

| Dataset | Local Path | Size / Scale Used | Role in Framework |
| :--- | :--- | :--- | :--- |
| **CholecSeg8k** | `.../datasets/CholecSeg8k/` | `17` clips, `13` classes (`192` val / `257` test) | M2F training (`B2`/`B3`), zero-forgetting check, split-conformal `q_seg` & `1D CRC`. |
| **m2caiSeg** | `.../datasets/m2caiSeg/` | `test` (`62` frames, `8` classes) + `train` | Cross-dataset generalization (`B0 → B2 → B3`), sticky anchors (`0/68` drops), `q_seg`. |
| **Endoscapes2023** | `.../datasets/Endoscapes2023/endoscapes/` | `343` train_seg, `76` val_seg, `74` test_seg + `semseg/` | **`B3` fine-tuning** (`Cystic Duct`, `Cystic Artery`, `Gallbladder`) + per-organ `q_seg`. |
| **SCARED-C** | `.../datasets/SCARED-C/` | `25` keyframes across `5` subjects | Leak-free nested LOSO metric depth calibration (`beta_surg`, `q_Z`) for `DARES` vs `DA_V2`. |
| **CholecT50** | `.../datasets/CholecT50/` | `50` videos (`77,267` Track A triplets + `900` Track B PNGs) | Clinical KG `R1–R6` evaluation (Track A symbolic + Track B real-GPU). |
| **CholecTrack20** | `.../datasets/CholecTrack20/Testing/` | `8` videos (`3,060` frames, `5,999` GT boxes, `533` cam trans.) | `YOLOv8` bbox IoU/mAP, `ViewQualityGate`, active camera compliance. |
| **ImitateCholec** | `.../datasets/ImitateCholec/` | `16` full-length demos (`3,455` frames, `stride=1`) | 3D zero-origin tool tracking ablation (`distal+EMA_0.25`) + `fine_dissection_lock` usability. |
| **AutoLaparo_Task2** | `.../datasets/AutoLaparo_Task2/` | `300` hysterectomy clips | Supporting camera-action alignment check (`No-OAR 24.33%`, `Static 78.2%`). |
| **DatasetB_BAPES_val** | `.../datasets/DatasetB_BAPES_val/` | `14,862` real surgical kinematic steps | `v_norm_95 = 0.909` for `eps_dyn(dt_sys)` & `48`-config E2E RCM verification (`0.236 mm` max). |
| **21 Clinical LC Videos** | Local private LC video directory | `21` videos (`420` sync / `3,200` async frames) | Real-world GPU FPS, VRAM, depth jitter (`ΔZ`), abstention (`5.71%`), and 14-col audit trace. |

---

## 2. Model Checkpoints Inventory

| Model | Exact Path | Specs & Measured Highlight |
| :--- | :--- | :--- |
| **Mask2Former `B0` (Orig.)** | `/home/gaurav/automatic_detection_module/mask2former_cholec_dice.pth` | `13` classes, `299×299` FP32. `Endoscapes`: CD `0.11%`, CA `0.00%`, GB `57.68%`; `m2caiSeg`: `53.23%`; `CholecSeg8k`: `93.24%`. |
| **Mask2Former `B2`** | `/home/gaurav/surgical_navigation_antigravity/models/checkpoints/mask2former_generalized_best.pth` | `13` classes, `299×299` FP32. `Endoscapes`: CD `3.01%`, CA `0.00%`, GB `70.76%`; `m2caiSeg`: `63.82%`; `CholecSeg8k`: `92.09%`. |
| **Mask2Former `B3` (Current Default)** | `/home/gaurav/surgical_navigation_antigravity/models/checkpoints/mask2former_endoscapes_b3_best.pth` | `14` classes (`+13: Cystic Artery`), `384×384` FP32 (`408 MB`). `Endoscapes`: **CD `38.11%`, CA `28.41%`, GB `86.70%`**; `m2caiSeg`: **`66.94%`**; `CholecSeg8k`: **`92.15%`**. |
| **YOLOv8 Tool Detector** | `/home/gaurav/Downloads/best.pt` | `6` `CholecTrack20` classes; `7.64 ms` (`114 FPS`), **Mean IoU `0.7393`**, `mAP@0.50 = 0.5087`. |
| **DARES Depth (Default)** | `/home/gaurav/surgical_navigation_antigravity/models/DARES/` | `10.83 ms` (`93.5 FPS`), `beta_surg=0.2427`, `SCARED-C` scaled `RMSE=5.81 mm`, LOSO `19.40 mm`. |
| **SAM 2.1 Hiera Tiny** | `/home/gaurav/sam2_latest/checkpoints/sam2.1_hiera_tiny.pt` | Used in legacy dashboard (`vision_v3.py`) & `T04` hybrid ablation. |

- **B3 Fine-Tuning Script:** `/home/gaurav/surgical_navigation_antigravity/models/finetune_mask2former_endoscapes.py` (warm-started from `B2`, expanding `13 → 14` labels, frame-level oversampling `Endoscapes 2×` + rare `CD/HV 4×`, class-weighted Dice+Focal aux loss, `15` epochs, best epoch `12`).

---

## 3. Calibrated Conformal Constants (`/additional_storage/storage2/gaurav/ijcai2027_results/calibration/calibration.json`)
- **Calibration Scripts:** `framework/components/conformal_calibration/calibrate_real_qseg.py` and `calibrate_real_depth_scared_c.py`.
- **Active Values ($\alpha = 0.10$, $\delta_{\text{FN}} = 0.05$):**
  - `crc_lambda`: **`0.35`** (verified via joint 4-dataset calibration across `CholecSeg8k + m2caiSeg + Endoscapes2023 + CholecTrack20/Train+Val` as the optimal elbow: `87.46%` Seg cert, `77.67%` CT20 CLEAR cert, `70.00%` CT20 SMOKE abstention)
  - `q_seg_norm_alpha_010`: **`0.292679`** (`111.63 px @640w`, **`95.4%`** combined coverage; true-border containment **`97.5%` / `98.7%` protected** on `CholecSeg8k` and **`91.8%` protected** OOD on `m2caiSeg`)
  - `q_seg_per_organ_norm_alpha_010` (`px @640w`): `Liver = 0.105824` (`40.36 px`), `Cystic Artery = 0.182736` (`69.70 px`), `Cystic Duct = 0.194526` (`74.19 px`), `Gallbladder = 0.208346` (`79.46 px`), `Gastrointestinal Tract = 0.304072` (`115.97 px`)
  - `dares`: `beta_surg = 0.2427`, `q_z_rel_alpha_010 = 0.61528` (`89.0%` LOSO coverage)
  - `pairwise_relative_depth_alpha_010`: `q_s = 0.5245`, `q_dz_rel_m = 0.01902`, `q_pair_abs_m = 0.01631` (`42.09 mm` SCARED-C LOSO mean $\Delta d_{\mathrm{conf}}$, `100.0%` coverage)
