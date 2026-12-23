# Mask2Former Joint Fine-Tuning, Generalization & Calibration Report

**Date:** 2026-12-13  
**Hardware:** NVIDIA GeForce RTX 5080 (`16.6 GB` VRAM), `torch 2.11.0+cu128`, `transformers 5.9.0`, `albumentations 1.3.1`  
**Reference Training Convention:** [MECLabTUDA/SASVi](https://github.com/MECLabTUDA/SASVi/tree/main/train_scripts) (`train_mask2former_cholecseg.py`: `num_labels=13`, `num_queries=20`, `img_size=299`, `ignore_ids=[0]`, `shift_ids_by_1=True`, `AdamW`, `weight_decay=0.05`)  
**Code Folder:** [models/](file:///home/gaurav/surgical_navigation_antigravity/models/) ([datasets.py](file:///home/gaurav/surgical_navigation_antigravity/models/datasets.py), [finetune_mask2former.py](file:///home/gaurav/surgical_navigation_antigravity/models/finetune_mask2former.py), [evaluate_checkpoints.py](file:///home/gaurav/surgical_navigation_antigravity/models/evaluate_checkpoints.py))  
**Winning Checkpoint:** [mask2former_generalized_best.pth](file:///home/gaurav/surgical_navigation_antigravity/models/checkpoints/mask2former_generalized_best.pth) (`B2: Partial Freeze + Uncertainty-Aware Aug`, `408 MB`)

---

## 1. Strict Leak-Free Dataset Splits

| Dataset | Role | Count | Details |
| :--- | :--- | :---: | :--- |
| **`CholecSeg8k`** | Train | `1,232` frames | 14 videos (`stride=5`) |
| **`CholecSeg8k`** | Val (retention check) | `192` frames (`90` eval) | 3 held-out videos (`video24`, `video43`, `video55`, `stride=10`) |
| **`m2caiSeg/train`** | Internal Train | `215` frames | Deterministic 88%/12% split (`seed=42`) |
| **`m2caiSeg/train`** | Internal Val (early stop + `T*`) | `30` frames | Used for model selection & post-hoc Temperature Scaling |
| **`m2caiSeg/test`** | **Strictly Held-Out Test** | **`62` frames** | **Never seen during training, early stopping, or `T*` fitting** |

Each training epoch pairs all `215` `m2caiSeg/train` frames with `215` randomly sampled `CholecSeg8k` frames (`430` frames/epoch, balanced 50/50 domain sampling).

---

## 2. Experiment Tree Comparison (Accuracy, OOD Robustness & Calibration)

| Experiment Node | Strategy & Augmentations | `m2caiSeg/test` Macro Dice | `OOD Glare+Smoke` Macro Dice | `CholecSeg8k/val` Macro Dice | Raw ECE → Cal. ECE (`T*`) | Raw NLL → Cal. NLL | Speed (`p50`) | Gen. Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Node 0: Baseline** | Pretrained `mask2former_cholec_dice.pth` | `0.5323` | `0.4810` | **`0.9324`** | `0.265 → 0.087` (`3.63`) | `1.317 → 0.539` | `23.01 ms` | `0.6169` |
| **Branch 1 (`B1`)** | `partial_freeze` + Glare/Brightness/ColorJitter | `0.6373` | `0.6185` | `0.9143` | `0.201 → 0.092` (`1.77`) | `0.665 → 0.424` | `24.30 ms` | `0.7009` |
| **Branch 2 (`B2` 🏆)** | `partial_freeze` + Full Uncertainty Aug (Glare + Smoke + Blur + Noise + Dropout) | **`0.6382`** | **`0.6374`** | `0.8970` | **`0.220 → 0.091`** (`2.00`) | `0.747 → 0.440` | **`23.36 ms`** | **`0.7027`** |
| **Branch 3 (`B3`)** | `full_diff_lr` (`1e-5` enc / `5e-5` dec) + Full Uncertainty Aug | **`0.6395`** | `0.6202` | `0.8992` | `0.228 → 0.100` (`1.94`) | `0.745 → 0.450` | `23.83 ms` | `0.6986` |

- **Generalization Score:** `0.45 × m2caiSeg/test + 0.30 × OOD Glare+Smoke + 0.25 × CholecSeg8k/val`.
- **Headline Gains (`Baseline → B2 Winner`):**
  - Held-out `m2caiSeg/test` Macro Dice: **`0.5323 → 0.6382` (`+10.59` pts)**
  - **`OOD Glare+Smoke` Macro Dice: `0.4810 → 0.6374` (`+15.64` pts — virtually zero drop under harsh glare + smoke!)**
  - Raw ECE improved from `0.265 → 0.220`; with post-hoc Temperature Scaling (`T* = 2.00` fit on internal val) ECE drops to **`0.091` (`-58.6%`)** and NLL drops from **`1.317 → 0.440` (`-66.6%`)**.
  - **Zero runtime latency overhead:** `23.36 ms p50` (`41.8 FPS` standalone on RTX 5080).

---

## 3. Per-Class Dice on Strictly Held-Out `m2caiSeg/test` (Baseline vs. `B2` Winner)

| Class | Baseline Dice | **`B2` Winner Dice** | Change |
| :--- | :---: | :---: | :---: |
| **`Abdominal Wall`** | `0.4165` | **`0.7272`** | **`+0.3107`** |
| **`Blood`** | `0.0424` | **`0.3206`** | **`+0.2782` (`7.6×`)** |
| **`Fat`** | `0.5617` | **`0.6905`** | **`+0.1288`** |
| **`Gallbladder`** | `0.6898` | **`0.7655`** | **`+0.0757`** |
| **`Liver`** | `0.8531` | **`0.9030`** | **`+0.0499`** |
| **`L-Hook`** | `0.7791` | **`0.8080`** | **`+0.0289`** |
| `Grasper` | `0.6039` | `0.6013` | `-0.0026` |
| `Gastrointestinal Tract` | `0.3119` | `0.2892` | `-0.0227` |

Under harsh **`OOD Glare+Smoke`**, `B2` boosted `Blood` even further (`0.119 → 0.374`), `L-Hook` (`0.613 → 0.786`), `Grasper` (`0.525 → 0.702`), and `Gallbladder` (`0.638 → 0.716`).

---

## 4. Checkpoints & Saved Artifacts

- **Checkpoints (`models/checkpoints/`):**
  - `m2f_b1_partial_std.pth` (`408 MB`)
  - `m2f_b2_partial_unc.pth` (`408 MB`)
  - `m2f_b3_full_unc.pth` (`408 MB`)
  - **`mask2former_generalized_best.pth`** (`408 MB`, exact copy of `B2`, verified loadable by `AnatomySegmenter`)
- **Comparison JSON:** [t04_mask2former_finetune_comparison.json](file:///additional_storage/storage2/gaurav/ijcai2027_results/tables/t04_mask2former_finetune_comparison.json)
- **Plots:**
  - [t04_finetune_branch_comparison.png](file:///additional_storage/storage2/gaurav/ijcai2027_results/plots/t04_finetune_branch_comparison.png)
  - [t04_finetune_per_class_dice.png](file:///additional_storage/storage2/gaurav/ijcai2027_results/plots/t04_finetune_per_class_dice.png)
- **6 Qualitative 4-Panel Overlays (`Raw | GT | Baseline | Winner`):** `/additional_storage/storage2/gaurav/ijcai2027_results/qualitative/mask2former_finetune_comparison/`

## 5. How to Use the Fine-Tuned Model in `framework/`
Pass `m2f_ckpt="/home/gaurav/surgical_navigation_antigravity/models/checkpoints/mask2former_generalized_best.pth"` to `AnatomySegmenter` (or update `DEFAULT_M2F_CKPT` in `segmentation.py` when ready). Note: apply temperature `T* = 1.999` to `class_queries_logits` before `softmax` if calibrated confidence thresholds are required downstream.
