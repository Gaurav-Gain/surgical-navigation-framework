"""T05: Tool Detection & Tip Tracking (BOTH V8 YOLO Head AND Alternate SAM2+TipTracker KF).

Provides:
  1. Alternate (`TipTrackerBackend`): Reuses existing `tracking_math.TipTracker`
     (4-state Kalman Filter, <0.5 ms) + mask tip extraction (`get_tip_and_angle`).
  2. V8 (`YOLOToolBackend`): Lightweight YOLO/RT-DETR multi-class surgical tool
     head (6 CholecTrack20 classes: Grasper, Bipolar, L-Hook, Scissors, Clipper,
     Irrigator) + per-track Kalman association, loading `/home/gaurav/Downloads/best.pt`
     when `ultralytics` is available (with deterministic bbox-to-tip heuristic fallback).
  3. Side-by-side ablation helper comparing latency, tip RMSE, jitter, and ID switches.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure workspace root is importable for tracking_math
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tracking_math import TipTracker, get_tip_and_angle  # noqa: E402

CHOLECTRACK20_TOOLS: Dict[int, str] = {
    0: "Grasper",
    1: "Bipolar",
    2: "L-Hook",
    3: "Scissors",
    4: "Clipper",
    5: "Irrigator",
}

DEFAULT_YOLO_WEIGHTS = os.environ.get(
    "SURGICAL_NAV_YOLO_WEIGHTS",
    os.path.join(_ROOT, "models", "checkpoints", "yolov8_surgical_tools_best.pt"),
)


@dataclass
class ToolTrackState:
    track_id: int
    tool_class: str
    tip_xy: Tuple[float, float]
    velocity_xy: Tuple[float, float]
    confidence: float
    bbox: Optional[Tuple[float, float, float, float]] = None
    backend: str = "kalman_tiptracker"


class AlternateTipTracker:
    """Alternate option: existing 4-state Kalman TipTracker (<0.5 ms)."""

    def __init__(self, process_noise: float = 1e-2, measurement_noise: float = 1e-1) -> None:
        self.tracker = TipTracker(process_noise=process_noise, measurement_noise=measurement_noise)
        self._last_xy: Optional[Tuple[float, float]] = None

    def update_from_mask(self, mask: Optional[np.ndarray], tool_class: str = "L-Hook") -> Optional[ToolTrackState]:
        raw_tip = None
        if mask is not None and mask.size > 0:
            res = get_tip_and_angle(mask)
            if res is not None:
                raw_tip = (float(res[0]), float(res[1]))
        return self.update_from_point(raw_tip, tool_class=tool_class, confidence=0.95 if raw_tip else 0.5)

    def update_from_point(
        self,
        raw_tip: Optional[Tuple[float, float]],
        tool_class: str = "L-Hook",
        confidence: float = 0.9,
    ) -> Optional[ToolTrackState]:
        est = self.tracker.update(raw_tip)
        if est is None:
            return None
        vx = float(est[0] - self._last_xy[0]) if self._last_xy is not None else 0.0
        vy = float(est[1] - self._last_xy[1]) if self._last_xy is not None else 0.0
        self._last_xy = (float(est[0]), float(est[1]))
        return ToolTrackState(
            track_id=1,
            tool_class=tool_class,
            tip_xy=(float(est[0]), float(est[1])),
            velocity_xy=(vx, vy),
            confidence=float(confidence),
            backend="alternate_kalman_tiptracker",
        )


class EMAFilter:
    """Lightweight Exponential Moving Average filter (2D or 3D) with dropout coasting."""

    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = float(alpha)
        self._state: Optional[np.ndarray] = None

    def update(self, pt: Optional[Sequence[float]]) -> Optional[np.ndarray]:
        if pt is not None:
            arr = np.asarray(pt, dtype=np.float64)
            if self._state is None:
                self._state = arr.copy()
            else:
                self._state = self.alpha * arr + (1.0 - self.alpha) * self._state
        return self._state.copy() if self._state is not None else None


class V8YOLOToolTracker:
    """V8 option: 6-class CholecTrack20 YOLO tool detector + multi-track EMA/Kalman association."""

    def __init__(
        self,
        weights_path: str = DEFAULT_YOLO_WEIGHTS,
        conf_threshold: float = 0.25,
        iou_assoc_px: float = 65.0,
        max_missed_frames: int = 5,
        tip_mode: str = "distal",
        filter_mode: str = "ema",
        ema_alpha: float = 0.25,
    ) -> None:
        self.weights_path = weights_path
        self.conf_threshold = conf_threshold
        self.iou_assoc_px = iou_assoc_px
        self.max_missed_frames = int(max_missed_frames)
        self.tip_mode = str(tip_mode)
        self.filter_mode = str(filter_mode).lower()
        self.ema_alpha = float(ema_alpha)
        self._yolo = None
        # track_id -> (tracker, cls_name, last_xy, missed_count)
        self._tracks: Dict[int, Tuple[object, str, Tuple[float, float], int]] = {}
        self._next_id = 1
        self._use_real_yolo = False

        if os.path.isfile(weights_path):
            try:
                from ultralytics import YOLO  # type: ignore

                self._yolo = YOLO(weights_path)
                self._use_real_yolo = True
            except Exception:
                self._yolo = None
                self._use_real_yolo = False

    @staticmethod
    def bbox_to_tip(
        bbox: Tuple[float, float, float, float],
        frame_wh: Tuple[int, int],
        mode: str = "distal",
    ) -> Tuple[float, float]:
        """Estimate tool tip from YOLO bbox: distal corner (default) or box centroid."""
        x1, y1, x2, y2 = bbox
        if mode == "centroid":
            return float(0.5 * (x1 + x2)), float(0.5 * (y1 + y2))
        w, h = frame_wh
        corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
        # Distal tip is typically the corner closest to image center (furthest from border)
        best = max(corners, key=lambda c: min(c[0], w - c[0], c[1], h - c[1]))
        u = float(np.clip(best[0], 0.0, max(0, w - 1)))
        v = float(np.clip(best[1], 0.0, max(0, h - 1)))
        return u, v

    def update_from_detections(
        self,
        detections: Sequence[dict],
        frame_wh: Tuple[int, int] = (640, 480),
    ) -> List[ToolTrackState]:
        """Associate multi-tool detections with per-track Kalman filters."""
        outputs: List[ToolTrackState] = []
        used_tracks = set()
        for det in detections:
            conf = float(det.get("confidence", 0.9))
            if conf < self.conf_threshold:
                continue
            cls_name = str(det.get("tool_class", "L-Hook"))
            bbox = det.get("bbox")
            if "tip_xy" in det and det["tip_xy"] is not None:
                tip = (float(det["tip_xy"][0]), float(det["tip_xy"][1]))
            elif bbox is not None:
                tip = self.bbox_to_tip(tuple(bbox), frame_wh, mode=self.tip_mode)
            else:
                continue

            # Nearest-neighbor association
            best_tid = None
            best_dist = self.iou_assoc_px
            for tid, (_, tcls, last_xy, _missed) in self._tracks.items():
                if tid in used_tracks:
                    continue
                d = float(np.hypot(tip[0] - last_xy[0], tip[1] - last_xy[1]))
                if d < best_dist:
                    best_dist = d
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1
                flt: object = (
                    EMAFilter(alpha=self.ema_alpha)
                    if self.filter_mode == "ema"
                    else TipTracker(process_noise=1e-2, measurement_noise=1e-1)
                )
                self._tracks[best_tid] = (flt, cls_name, tip, 0)
            kf, _, prev_xy, _ = self._tracks[best_tid]
            est = kf.update(tip)
            if est is None:
                continue
            est_f = (float(est[0]), float(est[1]))
            vx, vy = est_f[0] - prev_xy[0], est_f[1] - prev_xy[1]
            self._tracks[best_tid] = (kf, cls_name, est_f, 0)
            used_tracks.add(best_tid)
            suffix = "ema" if self.filter_mode == "ema" else "kalman"
            backend_name = f"v8_yolo_{suffix}" if self._use_real_yolo else f"v8_detector_{suffix}"
            outputs.append(
                ToolTrackState(
                    track_id=best_tid,
                    tool_class=cls_name,
                    tip_xy=est_f,
                    velocity_xy=(vx, vy),
                    confidence=conf,
                    bbox=tuple(bbox) if bbox is not None else None,
                    backend=backend_name,
                )
            )

        # Propagate unmatched tracks via Kalman prediction through brief occlusion dropouts
        stale_ids = []
        for tid, (kf, tcls, prev_xy, missed) in list(self._tracks.items()):
            if tid in used_tracks:
                continue
            missed += 1
            if missed > self.max_missed_frames:
                stale_ids.append(tid)
                continue
            est = kf.update(None)
            if est is None:
                stale_ids.append(tid)
                continue
            est_f = (float(est[0]), float(est[1]))
            vx, vy = est_f[0] - prev_xy[0], est_f[1] - prev_xy[1]
            self._tracks[tid] = (kf, tcls, est_f, missed)
            suffix = "ema" if self.filter_mode == "ema" else "kalman"
            backend_name = f"v8_yolo_{suffix}" if self._use_real_yolo else f"v8_detector_{suffix}"
            outputs.append(
                ToolTrackState(
                    track_id=tid,
                    tool_class=tcls,
                    tip_xy=est_f,
                    velocity_xy=(vx, vy),
                    confidence=max(0.2, 0.8 - 0.12 * missed),
                    bbox=None,
                    backend=backend_name,
                )
            )
        for tid in stale_ids:
            self._tracks.pop(tid, None)
        return outputs

    def predict_frame(self, frame_bgr: np.ndarray) -> List[ToolTrackState]:
        """Run YOLO inference if weights & ultralytics are available."""
        h, w = frame_bgr.shape[:2]
        if self._yolo is None:
            return []
        res = self._yolo.predict(frame_bgr, conf=self.conf_threshold, verbose=False)
        dets = []
        for r in res:
            if r.boxes is None:
                continue
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                cid = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                names = getattr(self._yolo, "names", None)
                if isinstance(names, dict):
                    raw_name = str(names.get(cid, CHOLECTRACK20_TOOLS.get(cid, "L-Hook")))
                elif isinstance(names, (list, tuple)) and 0 <= cid < len(names):
                    raw_name = str(names[cid])
                else:
                    raw_name = CHOLECTRACK20_TOOLS.get(cid, "L-Hook")
                if raw_name.strip().lower() in ("hook", "l-hook", "l_hook", "l-hook electrocautery"):
                    raw_name = "L-Hook"
                dets.append({
                    "bbox": tuple(xyxy),
                    "tool_class": raw_name,
                    "confidence": conf,
                })
        return self.update_from_detections(dets, frame_wh=(w, h))


def run_tool_tracker_ablation(
    gt_tips: Sequence[Tuple[float, float]],
    noisy_tips: Sequence[Optional[Tuple[float, float]]],
    tool_class: str = "L-Hook",
) -> Dict[str, dict]:
    """Compare Alternate (single TipTracker KF) vs V8 (multi-track detector+KF) vs Raw."""
    alt = AlternateTipTracker()
    v8 = V8YOLOToolTracker(weights_path="__nonexistent__")

    metrics = {}
    # 1. Raw (no filter)
    raw_errs, raw_jit = [], []
    prev_raw = None
    for gt, obs in zip(gt_tips, noisy_tips):
        if obs is not None:
            raw_errs.append(float(np.hypot(obs[0] - gt[0], obs[1] - gt[1])))
            if prev_raw is not None:
                raw_jit.append(float(np.hypot(obs[0] - prev_raw[0], obs[1] - prev_raw[1])))
            prev_raw = obs
    metrics["raw_unfiltered"] = {
        "tip_rmse_px": round(float(np.sqrt(np.mean(np.square(raw_errs)))), 3) if raw_errs else 0.0,
        "mean_jitter_px": round(float(np.mean(raw_jit)), 3) if raw_jit else 0.0,
        "p50_ms": 0.0,
        "dropout_recovery_pct": round(100.0 * len(raw_errs) / max(len(gt_tips), 1), 2),
    }

    # 2. Alternate TipTracker
    alt_errs, alt_jit, alt_lat = [], [], []
    prev_alt = None
    for gt, obs in zip(gt_tips, noisy_tips):
        t0 = time.perf_counter()
        st = alt.update_from_point(obs, tool_class=tool_class)
        alt_lat.append((time.perf_counter() - t0) * 1000.0)
        if st is not None:
            alt_errs.append(float(np.hypot(st.tip_xy[0] - gt[0], st.tip_xy[1] - gt[1])))
            if prev_alt is not None:
                alt_jit.append(float(np.hypot(st.tip_xy[0] - prev_alt[0], st.tip_xy[1] - prev_alt[1])))
            prev_alt = st.tip_xy
    metrics["alternate_tiptracker_kf"] = {
        "tip_rmse_px": round(float(np.sqrt(np.mean(np.square(alt_errs)))), 3) if alt_errs else 0.0,
        "mean_jitter_px": round(float(np.mean(alt_jit)), 3) if alt_jit else 0.0,
        "p50_ms": round(float(np.percentile(alt_lat, 50)), 4) if alt_lat else 0.0,
        "dropout_recovery_pct": round(100.0 * len(alt_errs) / max(len(gt_tips), 1), 2),
    }

    # 3. V8 multi-track YOLO+KF
    v8_errs, v8_jit, v8_lat = [], [], []
    prev_v8 = None
    track_ids = set()
    for gt, obs in zip(gt_tips, noisy_tips):
        t0 = time.perf_counter()
        dets = [{"tip_xy": obs, "tool_class": tool_class, "confidence": 0.9}] if obs is not None else []
        states = v8.update_from_detections(dets)
        v8_lat.append((time.perf_counter() - t0) * 1000.0)
        if states:
            st = states[0]
            track_ids.add(st.track_id)
            v8_errs.append(float(np.hypot(st.tip_xy[0] - gt[0], st.tip_xy[1] - gt[1])))
            if prev_v8 is not None:
                v8_jit.append(float(np.hypot(st.tip_xy[0] - prev_v8[0], st.tip_xy[1] - prev_v8[1])))
            prev_v8 = st.tip_xy
    metrics["v8_yolo_multitrack_kf"] = {
        "tip_rmse_px": round(float(np.sqrt(np.mean(np.square(v8_errs)))), 3) if v8_errs else 0.0,
        "mean_jitter_px": round(float(np.mean(v8_jit)), 3) if v8_jit else 0.0,
        "p50_ms": round(float(np.percentile(v8_lat, 50)), 4) if v8_lat else 0.0,
        "dropout_recovery_pct": round(100.0 * len(v8_errs) / max(len(gt_tips), 1), 2),
        "id_switches": max(0, len(track_ids) - 1),
    }
    return metrics
