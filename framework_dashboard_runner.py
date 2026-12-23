#!/usr/bin/env python3
"""In-process NeuroSymSurgicalPipeline (Mask2Former B3 + DARES + YOLOv8) runner for vision_v2.py."""

from __future__ import annotations

import atexit
import json
import os
import sys
import threading
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

FRAMEWORK_ROOT = os.environ.get("SURGICAL_NAV_ROOT", os.path.dirname(os.path.abspath(__file__)))
if FRAMEWORK_ROOT not in sys.path:
    sys.path.insert(0, FRAMEWORK_ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.eval_cholecseg8k_accuracy import CLASS_ID_TO_BGR
from framework.components.conformal_calibration.calibrate_real_depth_scared_c import (
    infer_dares,
    load_dares,
)
from framework.pipeline import NeuroSymSurgicalPipeline

_REPO_CAL_JSON = os.path.join(FRAMEWORK_ROOT, "calibration", "calibration.json")
_FALLBACK_CAL_JSON = os.path.join(RESULTS_ROOT, "calibration", "calibration.json")
DEFAULT_CAL_JSON = os.environ.get(
    "SURGICAL_NAV_CALIBRATION",
    _REPO_CAL_JSON if os.path.isfile(_REPO_CAL_JSON) else _FALLBACK_CAL_JSON,
)
VALID_OVERRIDES = ("auto", "centertool", "hold", "zoom", "saferetreat")
ZOOM_PULSE_DURATION_S = 1.0
ZOOM_IN_VEL_M_S = 0.025
INNER_DEADBAND_FRAC = 0.25
OUTER_DEADBAND_FRAC = 0.60


class FrameworkDashboardRunner:
    """Lazy-loaded full Neuro-Symbolic pipeline (B3 async + DARES + YOLOv8) for dashboard feeds."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._lock = threading.RLock()
        self.loading = False
        self.loaded = False
        self.last_error = ""

        self._dares = None
        self.pipeline: Optional[NeuroSymSurgicalPipeline] = None

        self.frames_processed = 0
        self.latest_action = "IDLE"
        self.latest_status_tag = "IDLE"
        self.latest_vq_state = "CLEAR"
        self.latest_alert_tier = "NONE"
        self.latest_rcm_mm = 0.0
        self.latest_min_margin_px = 0.0
        self.latest_rules: list[str] = []
        self.latest_protected: list[str] = []
        self._manual_override: str = "auto"
        self._zoom_until_s: float = 0.0
        self.center_deadband_holding: bool = True
        self._fps = 0.0
        self._last_t = time.monotonic()

        atexit.register(self.close)

    def ensure_loaded_async(self) -> dict:
        with self._lock:
            if self.loaded or self.loading:
                return self.get_status()
            self.loading = True
            self.last_error = ""
            t = threading.Thread(target=self._load_models, daemon=True)
            t.start()
            return self.get_status()

    def _load_models(self) -> None:
        try:
            import torch
            torch.backends.cudnn.benchmark = False
            dares_model = load_dares(device=self.device)
            cal_path = DEFAULT_CAL_JSON if os.path.isfile(DEFAULT_CAL_JSON) else None
            pipe = NeuroSymSurgicalPipeline(
                calibration_json_path=cal_path,
                use_per_organ_q_seg=True,
                tool_tracker_mode="v8",
                kg_mode="v8_R1_R6",
                use_crc_gate=True,
                crc_lambda=0.35,
                async_seg=True,
                device=self.device,
            )
            pipe.segmenter.load()
            with self._lock:
                self._dares = dares_model
                self.pipeline = pipe
                self.loaded = True
                self.loading = False
        except Exception as exc:
            with self._lock:
                self.last_error = str(exc)
                self.loading = False
                self.loaded = False

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        target_udp_port: int,
        show_zones: bool = True,
        fine_dissection_lock: bool = False,
        udp_sock=None,
        udp_host: str = "127.0.0.1",
        io_manager=None,
        current_rcm_mm: float = 0.25,
    ) -> Tuple[np.ndarray, dict, dict]:
        if not self.loaded:
            self.ensure_loaded_async()
            vis = frame_bgr.copy()
            msg = "LOADING FRAMEWORK (B3 + DARES + YOLO)..." if self.loading else f"FRAMEWORK ERR: {self.last_error[:45]}"
            cv2.putText(vis, msg, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
            telem = {
                "detected": False,
                "is_chasing": False,
                "visual_state": "idle",
                "collision_alert": False,
                "zone_status": "safe",
                "robot_log": msg,
                "fps": 0.0,
                "seg_confidence": 0.0,
            }
            return vis, telem, self.get_status()

        assert self.pipeline is not None and self._dares is not None
        now = time.monotonic()
        dt = max(now - self._last_t, 1e-4)
        self._last_t = now
        inst_fps = 1.0 / dt
        self._fps = (0.85 * self._fps + 0.15 * inst_fps) if self._fps > 0 else inst_fps

        h, w = frame_bgr.shape[:2]
        t_d0 = time.perf_counter()
        depth_map = infer_dares(self._dares, frame_bgr, device=self.device)
        t_d1 = time.perf_counter()
        if depth_map.shape[:2] != (h, w):
            depth_map = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)

        out = self.pipeline.step(
            frame_bgr=frame_bgr,
            depth_map=depth_map,
            current_rcm_mm=current_rcm_mm,
            now_s=now,
            fine_dissection_lock=fine_dissection_lock,
        )
        t_s1 = time.perf_counter()
        if self.frames_processed == 0:
            print(f"[FW] Frame 1: dares={(t_d1 - t_d0)*1000:.1f}ms, step={(t_s1 - t_d1)*1000:.1f}ms, act={out.action}", flush=True)

        # Draw HUD overlay (B3 masks + sticky anchors + q_seg zones + YOLO tip)
        hud = frame_bgr.copy()
        masks = self.pipeline._cached_masks or []
        if masks:
            overlay = hud.copy()
            for pred in masks:
                if pred.mask is not None and pred.area_px >= 25:
                    color = CLASS_ID_TO_BGR.get(pred.class_id, (0, 220, 120))
                    overlay[pred.mask > 0] = color
            hud = cv2.addWeighted(overlay, 0.28, hud, 0.72, 0.0)

        if show_zones and masks:
            for pred in masks:
                if pred.class_name not in out.protected_organs or pred.mask is None:
                    continue
                ys, xs = np.where(pred.mask > 0)
                if xs.size == 0:
                    continue
                color = CLASS_ID_TO_BGR.get(pred.class_id, (0, 220, 120))
                q_a = (
                    self.pipeline.per_organ_q_seg.get(pred.class_name, self.pipeline.q_seg)
                    if self.pipeline.per_organ_q_seg
                    else self.pipeline.q_seg
                )
                px_pad = int(round(q_a * self.pipeline.shield.fx * 0.25))
                x0 = max(0, int(xs.min()) - px_pad)
                y0 = max(0, int(ys.min()) - px_pad)
                x1 = min(w - 1, int(xs.max()) + px_pad)
                y1 = min(h - 1, int(ys.max()) + px_pad)
                cv2.rectangle(hud, (x0, y0), (x1, y1), color, 1)
                cv2.circle(hud, (int(xs.mean()), int(ys.mean())), 4, color, -1)
                cv2.putText(hud, pred.class_name, (x0 + 3, max(14, y0 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1)

        # Draw tracked tools
        tip_x, tip_y = w * 0.5, h * 0.5
        tool_detected = False
        tool_conf = 0.0
        tool_cls = "Tool"
        if self.pipeline.v8_tracker is not None and self.pipeline.v8_tracker._tracks:
            best_t = max(self.pipeline.v8_tracker._tracks.values(), key=lambda t: t.confidence)
            tip_x, tip_y = float(best_t.tip_xy[0]), float(best_t.tip_xy[1])
            tool_detected = True
            tool_conf = float(best_t.confidence)
            tool_cls = str(best_t.tool_class)
            cv2.circle(hud, (int(tip_x), int(tip_y)), 6, (255, 80, 0), -1)
            cv2.putText(hud, f"{tool_cls} ({tool_conf:.2f})", (int(tip_x) + 8, int(tip_y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)

        tip_depth = float(
            self.pipeline.depth_maint.query_anchor_depth(depth_map, "Tool", "active", tip_x, tip_y).z_m
        )
        override = self.get_manual_override()
        effective_act = out.action
        effective_status = out.status_tag
        effective_twist = tuple(float(v) for v in out.cmd_twist_6d)

        if override == "hold":
            effective_act = "Hold [OVR]"
            effective_status = "MANUAL_OVERRIDE"
            effective_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        elif override == "centertool":
            tx = (tip_x - w * 0.5) / max(self.pipeline.shield.fx, 1.0)
            ty = (tip_y - h * 0.5) / max(self.pipeline.shield.fy, 1.0)
            tz = max(tip_depth, 0.04)
            vx, vy, vz = self.pipeline.shield._clip_vel(
                self.pipeline.shield.ibvs_gain * tx * tz,
                self.pipeline.shield.ibvs_gain * ty * tz,
                0.0,
            )
            scale = max(float(out.twist_scale), 0.25)
            effective_act = "CenterTool [OVR]"
            effective_status = "MANUAL_OVERRIDE"
            effective_twist = (vx * scale, vy * scale, vz * scale, 0.0, 0.0, 0.0)
        elif override == "zoom":
            scale = max(float(out.twist_scale), 0.25)
            effective_act = "ZoomIn [OVR]"
            effective_status = "MANUAL_OVERRIDE"
            effective_twist = (0.0, 0.0, ZOOM_IN_VEL_M_S * scale, 0.0, 0.0, 0.0)
        elif override == "saferetreat":
            effective_act = "SafeRetreat [OVR]"
            effective_status = "MANUAL_OVERRIDE"
            effective_twist = (0.0, 0.0, -self.pipeline.shield.retreat_vel_m_s, 0.0, 0.0, 0.0)

        if tool_detected and effective_act in ("CenterTool", "CenterTool [OVR]"):
            dx_f = (tip_x - w * 0.5) / max(w * 0.5, 1.0)
            dy_f = (tip_y - h * 0.5) / max(h * 0.5, 1.0)
            r_frac = float(np.hypot(dx_f, dy_f))
            if self.center_deadband_holding and r_frac > OUTER_DEADBAND_FRAC:
                self.center_deadband_holding = False
            elif (not self.center_deadband_holding) and r_frac <= INNER_DEADBAND_FRAC:
                self.center_deadband_holding = True
            if self.center_deadband_holding:
                effective_act = "Hold [OVR]" if override == "centertool" else "Hold"
                effective_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        elif effective_act not in ("CenterTool", "CenterTool [OVR]"):
            self.center_deadband_holding = False

        cx_i, cy_i = int(w * 0.5), int(h * 0.5)
        cv2.ellipse(hud, (cx_i, cy_i), (int(w * 0.5 * INNER_DEADBAND_FRAC), int(h * 0.5 * INNER_DEADBAND_FRAC)), 0, 0, 360, (120, 220, 120), 1)
        cv2.ellipse(hud, (cx_i, cy_i), (int(w * 0.5 * OUTER_DEADBAND_FRAC), int(h * 0.5 * OUTER_DEADBAND_FRAC)), 0, 0, 360, (180, 180, 180), 1)

        cv2.putText(
            hud,
            f"[FRAMEWORK] {effective_act} | {effective_status} | VQ:{out.view_quality_state} | FPS:{self._fps:.1f}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            hud,
            f"Rules:{','.join(out.active_rule_ids) or 'None'} | Alert:{out.oar_alert_tier} | Margin:{out.min_margin_px:.1f}px | RCM:{out.predicted_rcm_mm:.2f}mm",
            (10, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
        )
        if override != "auto":
            cv2.putText(
                hud,
                f"MANUAL OVERRIDE: {override.upper()}",
                (10, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 165, 255),
                2,
            )

        # Send governed UDP command + telemetry packet
        if udp_sock is not None:
            payload = {
                "governed": True,
                "frame": out.frame_id,
                "tip_x": tip_x,
                "tip_y": tip_y,
                "detected": tool_detected,
                "tool_class": tool_cls,
                "seg_confidence": round(tool_conf, 4),
                "depth_m": round(tip_depth, 4),
                "action": effective_act,
                "status_tag": effective_status,
                "cmd_twist_6d": [round(float(v), 5) for v in effective_twist],
                "twist_scale": round(float(out.twist_scale), 4),
                "oar_alert_tier": out.oar_alert_tier,
                "active_rule_ids": out.active_rule_ids,
                "protected_organs": out.protected_organs,
                "min_margin_px": out.min_margin_px,
                "predicted_rcm_mm": out.predicted_rcm_mm,
                "view_quality_state": out.view_quality_state,
                "fx": float(self.pipeline.shield.fx),
                "fy": float(self.pipeline.shield.fy),
                "cx": float(w * 0.5),
                "cy": float(h * 0.5),
                "img_width": float(w),
                "img_height": float(h),
            }
            try:
                udp_sock.sendto(json.dumps(payload).encode("utf-8"), (udp_host, target_udp_port))
            except Exception:
                pass
            if out.oar_alert_tier == "CRITICAL" or out.action == "SafeRetreat" or override == "saferetreat":
                if io_manager is not None:
                    try:
                        io_manager.send_control_signal(b"STOP_ROBOT", 5006)
                    except Exception:
                        pass

        self.frames_processed += 1
        self.latest_action = effective_act
        self.latest_status_tag = effective_status
        self.latest_vq_state = out.view_quality_state
        self.latest_alert_tier = out.oar_alert_tier
        self.latest_rcm_mm = out.predicted_rcm_mm
        self.latest_min_margin_px = out.min_margin_px
        self.latest_rules = list(out.active_rule_ids)
        self.latest_protected = list(out.protected_organs)

        z_status = "red" if out.oar_alert_tier == "CRITICAL" else ("orange" if out.oar_alert_tier == "ADVISORY" else "safe")
        v_state = "chasing" if not effective_act.startswith("Hold") else "resting"
        telem = {
            "detected": tool_detected or bool(out.protected_organs),
            "is_chasing": (not effective_act.startswith("Hold")),
            "visual_state": v_state,
            "collision_alert": (out.oar_alert_tier == "CRITICAL"),
            "zone_status": z_status,
            "robot_log": (
                f"[FRAMEWORK F{self.frames_processed:04d}] Act={effective_act} "
                f"Status={effective_status} VQ={out.view_quality_state} Rules={out.active_rule_ids}"
            ),
            "fps": round(self._fps, 1),
            "seg_confidence": round(tool_conf, 4),
        }
        return hud, telem, self.get_status()

    def set_manual_override(self, mode: str) -> dict:
        m = str(mode).strip().lower()
        if m not in VALID_OVERRIDES:
            return {"status": "error", "message": f"Invalid override: {mode}"}
        with self._lock:
            self._manual_override = m
            self._zoom_until_s = (time.monotonic() + ZOOM_PULSE_DURATION_S) if m == "zoom" else 0.0
        return {"status": "ok", "manual_override": m}

    def get_manual_override(self) -> str:
        with self._lock:
            if self._manual_override == "zoom" and time.monotonic() >= self._zoom_until_s:
                self._manual_override = "hold"
                self._zoom_until_s = 0.0
            return self._manual_override

    def get_status(self) -> dict:
        return {
            "loading": self.loading,
            "loaded": self.loaded,
            "last_error": self.last_error,
            "frames_processed": self.frames_processed,
            "action": self.latest_action,
            "status_tag": self.latest_status_tag,
            "manual_override": self.get_manual_override(),
            "view_quality_state": self.latest_vq_state,
            "alert_tier": self.latest_alert_tier,
            "rcm_mm": self.latest_rcm_mm,
            "min_margin_px": self.latest_min_margin_px,
            "rules": self.latest_rules,
            "protected_organs": self.latest_protected,
            "fps": round(self._fps, 1),
        }

    def close(self) -> None:
        with self._lock:
            pipe = self.pipeline
            self.pipeline = None
            self.loaded = False
            self.loading = False
        if pipe is not None:
            try:
                pipe.close()
            except Exception:
                pass
