"""Unified End-to-End Conformal Neuro-Symbolic Surgical Navigation Pipeline.

Integrates all modular components:
  - T01: ComponentProfiler
  - T04: AnatomySegmenter
  - T05: AlternateTipTracker / V8YOLOToolTracker
  - T06: StickyOrganAnchorExtractor
  - T07: DepthMaintenance
  - T08: ViewQualityGate
  - T09-T11: Conformal bounds (q_seg, q_z, eps_dyn(dt_sys))
  - T12: CRCAbstentionGate / VQConfidenceGate
  - T13: ClinicalRulebaseV2 (R1-R5 or R1-R6)
  - T14: ConformalSafetyShield (Alternate; T14-v8 parked)
  - T15: RCMGovernanceController
  - T16: RationaleAuditLogger
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .components.anatomy_segmentation.segmentation import AnatomySegmenter, OrganMaskPrediction, SegmentationSetting
from .components.audit_logger.audit_logger import RationaleAuditLogger
from .components.clinical_kg.clinical_kg_v2 import ClinicalRulebaseV2, OrganSceneObs
from .components.conformal_calibration.dynamic_residual import DynamicResidualModel
from .components.crc_gate.crc_gate import CRCAbstentionGate, VQConfidenceGate
from .components.depth_maintenance.depth_maintenance import DepthMaintenance
from .components.organ_anchors.organ_anchors import StickyOrganAnchorExtractor
from .components.profiler.profiler import ComponentProfiler
from .components.rcm_governance.rcm_governance import RCMGovernanceController
from .components.safety_shield.safety_shield import ConformalSafetyShield, ProtectedAnchor3D
from .components.tool_tracking.tool_tracker import AlternateTipTracker, V8YOLOToolTracker
from .components.view_quality.view_quality import ViewQualityGate


OAR_FILTER_TARGETS = frozenset({"Gastrointestinal Tract", "Hepatic Vein"})
TIER_RANK = {"NONE": 0, "ADVISORY": 1, "CRITICAL": 2}


def _nearest_mask_pixel(mask: np.ndarray, u: float, v: float) -> Tuple[float, float]:
    """Return nearest foreground pixel (x, y) on `mask` to tool tip `(u, v)`."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return u, v
    if len(ys) > 2000:
        ys, xs = ys[::2], xs[::2]
    d2 = (xs.astype(np.float32) - float(u)) ** 2 + (ys.astype(np.float32) - float(v)) ** 2
    idx = int(np.argmin(d2))
    return float(xs[idx]), float(ys[idx])


@dataclass
class PipelineFrameOutput:
    frame_id: int
    action: str
    status_tag: str
    cmd_twist_6d: Tuple[float, float, float, float, float, float]
    twist_scale: float
    predicted_rcm_mm: float
    view_quality_state: str
    active_rule_ids: List[str]
    protected_organs: List[str]
    oar_alert_tier: str
    min_margin_px: float
    eps_dyn_norm: float
    e2e_latency_ms: float


class NeuroSymSurgicalPipeline:
    """Modular, end-to-end conformal neuro-symbolic camera safety pipeline."""

    def __init__(
        self,
        q_seg: float = 0.025,
        q_z: float = 0.15,
        beta_surg: float = 1.0,
        kg_mode: str = "v8_R1_R6",
        use_crc_gate: bool = True,
        crc_lambda: float = 0.35,
        seg_setting: Optional[SegmentationSetting] = None,
        audit_csv_path: Optional[str] = None,
        device: str = "cpu",
        tool_tracker_mode: str = "alternate",
        oar_min_area_frac: float = 0.005,
        oar_min_conf: float = 0.50,
        fx: float = 381.4,
        fy: float = 381.4,
        calibration_json_path: Optional[str] = None,
        use_per_organ_q_seg: bool = False,
        seg_stride: int = 1,
        async_seg: bool = False,
        use_pairwise_depth: Optional[bool] = None,
        q_s: Optional[float] = None,
        q_dz_rel_m: Optional[float] = None,
    ) -> None:
        self.per_organ_q_seg: Optional[Dict[str, float]] = None
        if calibration_json_path and os.path.isfile(calibration_json_path):
            with open(calibration_json_path, "r", encoding="utf-8") as f:
                cal = json.load(f)
            q_seg = float(cal.get("q_seg_norm_alpha_010", q_seg))
            q_z = float(cal.get("q_z_rel", q_z))
            beta_surg = float(cal.get("beta_surg", beta_surg))
            if use_per_organ_q_seg and isinstance(cal.get("q_seg_per_organ_norm_alpha_010"), dict):
                self.per_organ_q_seg = {
                    str(k): float(v) for k, v in cal["q_seg_per_organ_norm_alpha_010"].items()
                }
            pairwise_cal = cal.get("pairwise_relative_depth_alpha_010")
            if isinstance(pairwise_cal, dict):
                if q_s is None and "q_s" in pairwise_cal:
                    q_s = float(pairwise_cal["q_s"])
                if q_dz_rel_m is None and "q_dz_rel_m" in pairwise_cal:
                    q_dz_rel_m = float(pairwise_cal["q_dz_rel_m"])

        if use_pairwise_depth is not None:
            self.use_pairwise_depth = bool(use_pairwise_depth)
        else:
            self.use_pairwise_depth = (q_s is not None and q_dz_rel_m is not None)
        self.q_s: Optional[float] = (
            0.5245 if (self.use_pairwise_depth and q_s is None)
            else (float(q_s) if q_s is not None else None)
        )
        self.q_dz_rel_m: Optional[float] = (
            0.01902 if (self.use_pairwise_depth and q_dz_rel_m is None)
            else (float(q_dz_rel_m) if q_dz_rel_m is not None else None)
        )

        self.q_seg = float(q_seg)
        self.q_z = float(q_z)
        self.tool_tracker_mode = tool_tracker_mode
        self.oar_min_area_frac = float(oar_min_area_frac)
        self.oar_min_conf = float(oar_min_conf)
        self.seg_stride = max(1, int(seg_stride))
        self.async_seg = bool(async_seg)
        self._cached_masks: Optional[List[OrganMaskPrediction]] = None
        self._async_lock = threading.Lock()
        self._async_event = threading.Event()
        self._async_stop: Optional[threading.Event] = None
        self._async_thread: Optional[threading.Thread] = None
        self._pending_frame: Optional[np.ndarray] = None

        self.profiler = ComponentProfiler(cuda_sync=(device == "cuda"))
        default_seg = (
            SegmentationSetting("m2f_b3_fp32_384_t035")
            if device == "cuda"
            else SegmentationSetting("synthetic_fast", backend="synthetic_fast")
        )
        self.segmenter = AnatomySegmenter(
            setting=seg_setting or default_seg,
            device=device,
        )
        self.tip_tracker = AlternateTipTracker()
        self.v8_tracker = V8YOLOToolTracker() if tool_tracker_mode == "v8" else None
        self.anchor_extractor = StickyOrganAnchorExtractor(fx=fx, fy=fy)
        self._base_wh = (640, 480)
        self._base_fx = float(fx)
        self._base_fy = float(fy)
        self.depth_maint = DepthMaintenance(beta_surg=beta_surg, q_z=q_z)
        self.view_quality = ViewQualityGate()
        self.dyn_model = DynamicResidualModel(v_norm_q=0.14, a_norm_q=0.05, eps_base=0.002, quantile_pct=95.0)
        self.gate = CRCAbstentionGate(lambda_hat=crc_lambda) if use_crc_gate else VQConfidenceGate(conf_threshold=crc_lambda)
        self.clinical_kg = ClinicalRulebaseV2(mode=kg_mode)
        self.shield = ConformalSafetyShield(fx=fx, fy=fy)
        self.governance = RCMGovernanceController()
        self.audit_logger = RationaleAuditLogger(audit_csv_path) if audit_csv_path else None
        self._frame_id = 0

        if self.async_seg:
            self._async_stop = threading.Event()
            self._async_thread = threading.Thread(target=self._seg_worker_loop, daemon=True)
            self._async_thread.start()

    def _seg_worker_loop(self) -> None:
        while self._async_stop is not None and not self._async_stop.is_set():
            if not self._async_event.wait(timeout=0.1):
                continue
            self._async_event.clear()
            with self._async_lock:
                frame = self._pending_frame
                self._pending_frame = None
            if frame is not None:
                res = list(self.segmenter.segment(frame))
                with self._async_lock:
                    self._cached_masks = res

    def _get_masks_for_frame(self, frame_bgr: np.ndarray) -> List[OrganMaskPrediction]:
        if self.async_seg:
            with self._async_lock:
                cached = self._cached_masks
            if cached is None:
                res = list(self.segmenter.segment(frame_bgr))
                with self._async_lock:
                    self._cached_masks = res
                return res
            with self._async_lock:
                self._pending_frame = frame_bgr.copy()
            self._async_event.set()
            return list(cached)
        if self.seg_stride > 1:
            if self._cached_masks is None or (self._frame_id - 1) % self.seg_stride == 0:
                self._cached_masks = list(self.segmenter.segment(frame_bgr))
            return list(self._cached_masks)
        return list(self.segmenter.segment(frame_bgr))

    def step(
        self,
        frame_bgr: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        tool_tip_px: Optional[Tuple[float, float]] = None,
        tool_class: str = "L-Hook",
        tool_depth_m: float = 0.12,
        current_rcm_mm: float = 0.25,
        now_s: Optional[float] = None,
        precomputed_masks: Optional[Sequence[OrganMaskPrediction]] = None,
        temporal_iou: float = 0.85,
        fine_dissection_lock: bool = False,
        extra_tools: Optional[Sequence[Tuple[str, Tuple[float, float], float]]] = None,
    ) -> PipelineFrameOutput:
        t_start = time.perf_counter()
        self._frame_id += 1
        ts = time.monotonic() if now_s is None else float(now_s)

        # Dynamically sync camera intrinsics to incoming frame resolution
        fh, fw = frame_bgr.shape[:2]
        if fw > 0 and fh > 0 and (self.shield.width != fw or self.shield.height != fh):
            sx = fw / float(self._base_wh[0])
            sy = fh / float(self._base_wh[1])
            self.anchor_extractor.fx = self._base_fx * sx
            self.anchor_extractor.fy = self._base_fy * sy
            self.anchor_extractor.cx = fw * 0.5
            self.anchor_extractor.cy = fh * 0.5
            self.shield.fx = self._base_fx * sx
            self.shield.fy = self._base_fy * sy
            self.shield.width = int(fw)
            self.shield.height = int(fh)

        # 1. View Quality Gate (T08)
        with self.profiler.stage("view_quality"):
            vq = self.view_quality.evaluate(frame_bgr)

        # 2. Anatomy Segmentation (T04)
        with self.profiler.stage("segmentation"):
            masks = list(precomputed_masks) if precomputed_masks is not None else self._get_masks_for_frame(frame_bgr)

        # 3. Tool Tip Tracking (T05, F1_AllTools)
        tools_eval: List[Tuple[str, float, float, float]] = []
        with self.profiler.stage("tool_tracking"):
            if self.v8_tracker is not None:
                if tool_tip_px is not None:
                    dets = [{"tip_xy": tool_tip_px, "tool_class": tool_class, "confidence": 0.9}]
                    v8_states = self.v8_tracker.update_from_detections(dets, frame_wh=(fw, fh))
                else:
                    v8_states = sorted(self.v8_tracker.predict_frame(frame_bgr), key=lambda t: t.confidence, reverse=True)
                track_state = v8_states[0] if v8_states else None
                for st_t in v8_states:
                    u_t, v_t = float(st_t.tip_xy[0]), float(st_t.tip_xy[1])
                    z_t = (
                        self.depth_maint.query_anchor_depth(depth_map, "Tool", "active", u_t, v_t).z_m
                        if depth_map is not None
                        else tool_depth_m
                    )
                    tools_eval.append((st_t.tool_class, u_t, v_t, z_t))
            else:
                track_state = self.tip_tracker.update_from_point(tool_tip_px, tool_class=tool_class)
            if track_state is not None:
                tu, tv = track_state.tip_xy
                tool_class = track_state.tool_class
            else:
                tu, tv = fw * 0.5, fh * 0.5
            if not tools_eval:
                tools_eval.append((tool_class, float(tu), float(tv), float(tool_depth_m)))
            if extra_tools:
                for et_cls, (et_u, et_v), et_z in extra_tools:
                    tools_eval.append((str(et_cls), float(et_u), float(et_v), float(et_z)))
            tx_norm, ty_norm = self.anchor_extractor.to_focal_norm(tu, tv)

        # 4. Sticky Organ Anchors (T06) + Per-Anchor Depth Maintenance (T07) + F3a Mild OAR Filter
        anchors_by_organ: Dict[str, List[ProtectedAnchor3D]] = {}
        valid_organs: List[Tuple[OrganMaskPrediction, float, bool, Tuple[float, float], float]] = []
        any_occluded = False
        min_conf = 1.0
        frame_area = float(max(fh * fw, 1))

        with self.profiler.stage("anchors_and_depth"):
            for pred in masks:
                area_frac = pred.area_px / frame_area
                if pred.class_name in OAR_FILTER_TARGETS and (
                    area_frac < self.oar_min_area_frac or float(pred.confidence) < self.oar_min_conf
                ):
                    continue
                min_conf = min(min_conf, pred.confidence)
                oa = self.anchor_extractor.extract(pred.class_name, pred.mask)
                if oa is None or not oa.active_anchors:
                    continue
                p_anchors: List[ProtectedAnchor3D] = []
                centroid_z = tool_depth_m
                centroid_xn = (0.0, 0.0)
                organ_occluded = False
                for ap in oa.active_anchors:
                    di = self.depth_maint.query_anchor_depth(depth_map, pred.class_name, ap.anchor_id, ap.u_px, ap.v_px)
                    if di.status == "DEGRADED_OCCLUDED":
                        organ_occluded = True
                        any_occluded = True
                    p_anchors.append(ProtectedAnchor3D(pred.class_name, ap.anchor_id, ap.x_norm, ap.y_norm, di.z_m))
                    if ap.anchor_id == "centroid":
                        centroid_z = di.z_m
                        centroid_xn = (ap.x_norm, ap.y_norm)
                anchors_by_organ[pred.class_name] = p_anchors
                valid_organs.append((pred, area_frac, organ_occluded, centroid_xn, centroid_z))

        # 5. CRC / View-Quality Abstention Gate (T12)
        with self.profiler.stage("crc_gate"):
            eff_conf = min_conf if valid_organs else 0.90
            gate_dec = self.gate.should_abstain(eff_conf, temporal_iou=temporal_iou, view_clear=vq.is_clear)

        # 6. Clinical KG Rulebase v2 (T13, F1_AllTools + F2_NearestPx)
        with self.profiler.stage("clinical_kg"):
            kg_res = None
            best_rank = -1
            merged_rules: List[str] = []
            merged_protected: List[str] = []
            for tc, t_u, t_v, t_z in tools_eval:
                t_xn, t_yn = self.anchor_extractor.to_focal_norm(t_u, t_v)
                p_tool = np.array([t_xn * t_z, t_yn * t_z, t_z])
                organ_obs_list: List[OrganSceneObs] = []
                for pred, area_frac, organ_occluded, c_xn, c_z in valid_organs:
                    if pred.mask is not None and int(np.any(pred.mask > 0)):
                        nu, nv = _nearest_mask_pixel(pred.mask, t_u, t_v)
                        nz = (
                            self.depth_maint.query_anchor_depth(depth_map, pred.class_name, "nearest_px", nu, nv).z_m
                            if depth_map is not None
                            else c_z
                        )
                        nx_n, ny_n = self.anchor_extractor.to_focal_norm(nu, nv)
                    else:
                        nx_n, ny_n = c_xn
                        nz = c_z
                    p_org = np.array([nx_n * nz, ny_n * nz, nz])
                    d3d = float(np.linalg.norm(p_tool - p_org))
                    organ_obs_list.append(
                        OrganSceneObs(
                            name=pred.class_name,
                            x_norm=(nx_n, ny_n),
                            z_m=nz,
                            dist_3d_m=d3d,
                            area_frac=area_frac,
                            is_occluded=organ_occluded,
                        )
                    )
                res_t = self.clinical_kg.evaluate(
                    tool_class=tc,
                    organs=organ_obs_list,
                    tool_x_norm=(t_xn, t_yn),
                    tool_z_m=t_z,
                    q_seg=self.q_seg,
                    q_z=self.q_z,
                    now_s=ts,
                    use_pairwise_depth=self.use_pairwise_depth,
                    q_s=self.q_s,
                    q_dz_rel_m=self.q_dz_rel_m,
                )
                for r_id in res_t.active_rule_ids:
                    if r_id not in merged_rules:
                        merged_rules.append(r_id)
                for p_org_name in res_t.protected_organs:
                    if p_org_name not in merged_protected:
                        merged_protected.append(p_org_name)
                rank = TIER_RANK.get(res_t.oar_alert_tier, 0)
                if rank > best_rank or kg_res is None:
                    best_rank = rank
                    kg_res = res_t
            kg_res.active_rule_ids = merged_rules
            kg_res.protected_organs = merged_protected

        protected_anchors: List[ProtectedAnchor3D] = []
        for oname in kg_res.protected_organs:
            protected_anchors.extend(anchors_by_organ.get(oname, []))

        # 7. Latency-Coupled Dynamic Residual (T11) + Safety Shield (T14)
        dt_sys_s = max(self.profiler.total_pipeline_latency_s(95.0), 0.02)
        eps_dyn = self.dyn_model.eps_dyn(dt_sys_s)

        with self.profiler.stage("safety_shield"):
            shield_dec = self.shield.select_action(
                tool_x_norm=(tx_norm, ty_norm),
                tool_z_m=tool_depth_m,
                protected_anchors=protected_anchors,
                q_seg=self.q_seg,
                eps_dyn=eps_dyn,
                q_z=self.q_z,
                abstained=gate_dec.abstain,
                occluded=any_occluded,
                oar_alert_tier=kg_res.oar_alert_tier,
                min_oar_dist_m=kg_res.min_conformal_dist_m,
                border_frac_override=kg_res.safe_border_frac,
                fine_dissection_lock=fine_dissection_lock,
                per_organ_q_seg=self.per_organ_q_seg,
            )

        # 8. RCM Governance & Hysteresis (T15)
        vx, vy, vz = shield_dec.cmd_vx_vy_vz
        # RCM-coupled angular velocity: omega_y = vx / d_ins, omega_x = -vy / d_ins, omega_z = 0
        d_ins = 0.15
        twist_6d = (vx, vy, vz, -vy / d_ins, vx / d_ins, 0.0)
        with self.profiler.stage("rcm_governance"):
            gov = self.governance.step(
                proposed_action=shield_dec.action,
                status_tag=shield_dec.status_tag,
                proposed_twist_6d=twist_6d,
                current_rcm_mm=current_rcm_mm,
                now_s=ts,
                tool_in_fov=(abs(tx_norm) < 0.85 and abs(ty_norm) < 0.65),
            )

        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        self.profiler.record_frame_ms(e2e_ms)

        # 9. PHI-Free Audit Logger (T16)
        if self.audit_logger is not None:
            self.audit_logger.log_frame(
                frame_id=self._frame_id,
                tool_class=tool_class,
                active_rule_ids=kg_res.active_rule_ids,
                protected_organs=kg_res.protected_organs,
                min_margin_px=shield_dec.min_margin_px,
                q_seg=self.q_seg,
                q_z=self.q_z,
                crc_lambda_score=gate_dec.lambda_score,
                status_tag=gov.status_tag,
                oar_alert_tier=kg_res.oar_alert_tier,
                fine_dissection_lock=fine_dissection_lock,
                rcm_error_mm=gov.predicted_rcm_mm,
                twist_scale=gov.twist_scale,
            )

        return PipelineFrameOutput(
            frame_id=self._frame_id,
            action=gov.effective_action,
            status_tag=gov.status_tag,
            cmd_twist_6d=gov.scaled_twist,
            twist_scale=gov.twist_scale,
            predicted_rcm_mm=gov.predicted_rcm_mm,
            view_quality_state=vq.state,
            active_rule_ids=kg_res.active_rule_ids,
            protected_organs=kg_res.protected_organs,
            oar_alert_tier=kg_res.oar_alert_tier,
            min_margin_px=shield_dec.min_margin_px,
            eps_dyn_norm=round(eps_dyn, 6),
            e2e_latency_ms=round(e2e_ms, 4),
        )

    def close(self) -> None:
        if self._async_stop is not None:
            self._async_stop.set()
            self._async_event.set()
            if self._async_thread is not None and self._async_thread.is_alive():
                self._async_thread.join(timeout=1.0)
        if self.audit_logger is not None:
            self.audit_logger.close()
