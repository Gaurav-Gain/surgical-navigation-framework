import os
import sys
import cv2  
import torch
import torch.nn as nn
import PIL.Image
import numpy as np

# Import SAM2 variables and our dynamic search utility from config
from config import SAM2_CKPT, SAM2_CFG, find_path

# --- TIMM IMPORTS FOR ZOEDEPTH ---
import timm.models.vision_transformer
try:
    import timm.models.beit
except ImportError:
    pass

# --- MASK2FORMER IMPORTS ---
import albumentations as A
import torch.nn.functional as F
from transformers import Mask2FormerForUniversalSegmentation

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

_SAM2_ROOT_CACHE = None

def _get_sam2_builder():
    global _SAM2_ROOT_CACHE
    if _SAM2_ROOT_CACHE is None:
        sam2_core_file = find_path("build_sam.py")
        _SAM2_ROOT_CACHE = os.path.dirname(os.path.dirname(sam2_core_file))
        if _SAM2_ROOT_CACHE not in sys.path:
            sys.path.append(_SAM2_ROOT_CACHE)
    from sam2.build_sam import build_sam2_camera_predictor
    return build_sam2_camera_predictor

def load_single_sam2_predictor(device="cuda"):
    """Load a single SAM 2 camera predictor (avoids double-allocating VRAM)."""
    build_sam2_camera_predictor = _get_sam2_builder()
    print("Loading single SAM 2 Tiny Predictor...")
    predictor = build_sam2_camera_predictor(SAM2_CFG, SAM2_CKPT, device=device)
    return predictor

def load_sam2_predictors(device="cuda"):
    build_sam2_camera_predictor = _get_sam2_builder()
    print("Loading SAM 2 Tiny Predictors...")
    predictor_tool = build_sam2_camera_predictor(SAM2_CFG, SAM2_CKPT, device=device)
    predictor_organ = build_sam2_camera_predictor(SAM2_CFG, SAM2_CKPT, device=device)
    print("SAM 2 Predictors loaded successfully.")
    return predictor_tool, predictor_organ

def load_zoedepth_model(device="cuda"):
    # Apply TIMM v1.0 compatibility patch
    if not hasattr(timm.models.vision_transformer.Block, 'drop_path'):
        timm.models.vision_transformer.Block.drop_path = property(lambda self: getattr(self, 'drop_path1', nn.Identity()))
    if 'timm.models.beit' in sys.modules and hasattr(timm.models.beit, 'BeitBlock'):
        if not hasattr(timm.models.beit.BeitBlock, 'drop_path'):
            timm.models.beit.BeitBlock.drop_path = property(lambda self: getattr(self, 'drop_path1', nn.Identity()))

    print("Loading ZoeDepth metric estimator...")
    
    # Dynamically find the ZoeDepth python module folder and append its parent
    # Find the capitalized repository folder and put it at the FRONT of sys.path
    zoedepth_repo_dir = find_path("ZoeDepth")
    sys.path.insert(0, zoedepth_repo_dir)
    
    from zoedepth.models.builder import build_model
    from zoedepth.utils.config import get_config

    conf = get_config("zoedepth", "infer")
    zoe_model = build_model(conf).to(device)
    for name, module in zoe_model.named_modules():
        if 'Block' in module.__class__.__name__:
            if not hasattr(module, 'drop_path'):
                module.add_module('drop_path', nn.Identity())
    zoe_model.eval()
    print("ZoeDepth Loaded successfully.")
    return zoe_model

def load_depth_anything_v2_model(device="cuda"):
    print("Loading Depth Anything V2 Small (Metric) estimator...")
    
    # Dynamically find the metric_depth folder
    metric_depth_path = find_path("metric_depth")
    sys.path.append(metric_depth_path)
    
    from depth_anything_v2.dpt import DepthAnythingV2
    
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    }
    
    # max_depth=20 is standard for indoor hypersim metric models
    model = DepthAnythingV2(**{**model_configs['vits'], 'max_depth': 20})
    
    # Dynamically target the weights file anywhere in the project
    try:
        ckpt_path = find_path("depth_anything_v2_metric_hypersim_vits.pth")
        model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    except FileNotFoundError:
        print("[WARNING] Depth Anything V2 checkpoint not found!")
        
    model = model.to(device).eval()
    print("Depth Anything V2 Loaded successfully.")
    return model

def infer_depth(model, frame, device, model_type="zoedepth"):
    """Helper function to cleanly infer depth from an RGB frame."""
    if model_type == "zoedepth":
        img_rgb = PIL.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        with torch.inference_mode():
            if device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    return model.infer_pil(img_rgb)
            return model.infer_pil(img_rgb)

    elif model_type == "depth_anything_v2":
        # Depth Anything V2 natively takes the BGR numpy array
        with torch.inference_mode():
            if device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    return model.infer_image(frame)
            return model.infer_image(frame)

# ==============================================================================
# AUTHOR: Gaurav Gain (Roll: 25MM61R04)
# MODULE: Mask2Former Semantic Detection Integration
# ==============================================================================

def remap_labels(reduced_labels: torch.Tensor, num_classes: int, ignored_indices: list) -> torch.Tensor:
    original_classes = torch.tensor([*range(num_classes)])
    ignored_classes = torch.tensor(ignored_indices[1:] if ignored_indices[0] is None or ignored_indices[0] > num_classes else ignored_indices) if ignored_indices else torch.tensor([])
    valid_classes = torch.tensor([cls for cls in original_classes if cls not in ignored_classes], device=reduced_labels.device)
    return valid_classes[reduced_labels]

def box_iou(box_a, box_b):
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_area = max(0, min(xa2, xb2) - max(xa1, xb1)) * max(0, min(ya2, yb2) - max(ya1, yb1))
    union = (max(0, xa2 - xa1) * max(0, ya2 - ya1)) + (max(0, xb2 - xb1) * max(0, yb2 - yb1)) - inter_area
    return inter_area / union if union > 0 else 0.0

def class_wise_nms(detections, iou_thresh=0.5):
    kept = []
    by_class = {}
    for det in detections: by_class.setdefault(det["class_id"], []).append(det)
    for cls_id, dets in by_class.items():
        dets = sorted(dets, key=lambda d: d["score"], reverse=True)
        chosen = []
        for det in dets:
            if all(box_iou(det["bbox"], c["bbox"]) < iou_thresh for c in chosen): chosen.append(det)
        kept.extend(chosen)
    return kept

class Mask2FormerDetector:
    def __init__(self, checkpoint_path, num_classes, ignore_indices, dataset_type="CHOLECSEG8K", device="cuda"):
        self.device = device
        self.dataset_type = dataset_type
        self.num_classes = num_classes
        self.ignore_indices = ignore_indices
        self.num_train_classes = num_classes - len(ignore_indices) + 1

        self.transform = A.Compose([A.Resize(299, 299), A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))])
        
        print("Loading Mask2Former Detector...")
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(
            "facebook/mask2former-swin-base-coco-instance",
            num_labels=self.num_train_classes,
            ignore_mismatched_sizes=True,
            num_queries=20
        ).to(self.device)

        old_state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        updated_state_dict = self._translate_keys(old_state_dict)
        self.model.load_state_dict(updated_state_dict, strict=False)
        self.model.eval()

        # Precompute label remapping lookup tensor once
        ignored = (
            ignore_indices[1:]
            if ignore_indices and (ignore_indices[0] is None or ignore_indices[0] > num_classes)
            else (ignore_indices or [])
        )
        valid_list = [cls for cls in range(num_classes) if cls not in ignored]
        self._valid_classes = torch.tensor(valid_list, device=self.device)

    def _translate_keys(self, old_state_dict):
        updated = {}
        for k, v in old_state_dict.items():
            k = k.replace("model.pixel_level_module.encoder.embeddings", "model.pixel_level_module.encoder.swin.embeddings")
            k = k.replace("model.pixel_level_module.encoder.encoder.", "model.pixel_level_module.encoder.swin.encoder.")
            k = k.replace("model.pixel_level_module.encoder.layernorm", "model.pixel_level_module.encoder.swin.layernorm")
            k = k.replace("attention.self.query", "attention.q_proj").replace("attention.self.key", "attention.k_proj")
            k = k.replace("attention.self.value", "attention.v_proj").replace("attention.output.dense", "attention.o_proj")
            k = k.replace("intermediate.dense", "mlp.fc1").replace("output.dense", "mlp.fc2")
            updated[k] = v
        return updated

    @torch.inference_mode()
    def predict_centroid(self, frame_bgr, target_ids, threshold=0.35):
        """Optimized to only return the highest confidence centroid for SAM injection."""
        h_orig, w_orig = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        transformed = self.transform(image=frame_rgb)['image']
        tensor_img = torch.from_numpy(transformed.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device)

        if self.device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = self.model(pixel_values=tensor_img)
        else:
            outputs = self.model(pixel_values=tensor_img)
        class_logits = outputs.class_queries_logits[0]
        mask_logits = outputs.masks_queries_logits[0]

        probs = torch.softmax(class_logits, dim=-1)
        scores, labels = probs.max(dim=-1)
        keep_mask = (labels != self.num_train_classes) & (scores > threshold)

        if not keep_mask.any(): return None

        kept_masks = mask_logits[keep_mask]
        kept_scores = scores[keep_mask]
        kept_labels = labels[keep_mask]
        
        # Adjust dataset labels using precomputed lookup tensor
        if self.dataset_type == "CHOLECSEG8K": kept_labels = kept_labels - 1
        remapped_labels = self._valid_classes[kept_labels]

        best_score = -1
        best_centroid = None

        upsampled = F.interpolate(kept_masks.unsqueeze(1), size=(h_orig, w_orig), mode="bilinear", align_corners=False).squeeze(1)
        binary_masks = (upsampled > 0.5).cpu().numpy().astype(np.uint8)

        for mask, label, score in zip(binary_masks, remapped_labels, kept_scores):
            class_id = int(label.item())
            if class_id not in target_ids: continue
            
            val = float(score.item())
            if val > best_score:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    M = cv2.moments(largest)
                    if M["m00"] != 0:
                        cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                        best_centroid = [cx, cy]
                        best_score = val

        return best_centroid