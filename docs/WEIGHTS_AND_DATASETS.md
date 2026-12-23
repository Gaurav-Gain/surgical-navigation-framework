# Weights & Datasets Guide

## 1. Fine-Tuned Checkpoints (Included via GitHub Release `v1.0.0-weights`)

Run `./scripts/download_weights.sh` to automatically download and place:

| File | Destination | Description |
| :--- | :--- | :--- |
| `mask2former_endoscapes_b3_best.pth` | `models/checkpoints/` | Fine-tuned 14-class Mask2Former B3 surgical anatomy segmenter |
| `yolov8_surgical_tools_best.pt` | `models/checkpoints/` | Fine-tuned 7-class YOLOv8 surgical instrument & distal tip detector |

You can also override paths with environment variables:
- `SURGICAL_NAV_M2F_CKPT`
- `SURGICAL_NAV_YOLO_WEIGHTS`
- `SURGICAL_NAV_CALIBRATION` (defaults to `calibration/calibration.json`)

---

## 2. Third-Party Pretrained Weights (Download from Upstream Repos)

| Model | Upstream Repository | Expected Path / Env Var |
| :--- | :--- | :--- |
| **DARES** (`depth_model.pth`) | https://github.com/mobarakol/DARES | `models/DARES/weights/best_weights/depth_model.pth` |
| **SAM2 Real-Time** (`sam2.1_hiera_tiny.pt`) | https://github.com/Gy920/segment-anything-2-real-time | `models/checkpoints/sam2.1_hiera_tiny.pt` (or `SURGICAL_NAV_SAM2_CKPT`) |
| **Depth-Anything-V2** | https://github.com/DepthAnything/Depth-Anything-V2 | Placed per `vision_models.py` / `Depth-Anything-V2/checkpoints/` |
| **ZoeDepth** | https://github.com/isl-org/ZoeDepth | Loaded via `torch.hub` / local ZoeDepth repo |

---

## 3. Clinical Datasets (For Running `framework/evaluation/` Benchmarks)

If you want to re-run the clinical evaluations in `framework/evaluation/`, download the public datasets from their official sources (subject to their respective research licenses):
- **CholecSeg8k** (8,080 pixel-annotated cholecystectomy frames)
- **m2caiSeg** (surgical anatomy + instrument segmentation)
- **Endoscapes2023** (CVS anatomy + bounding boxes)
- **CholecTrack20** (multi-tool tracking + view degradation GT)
- **SCARED** (stereoscopic endoscopic depth ground truth)
