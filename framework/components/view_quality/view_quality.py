"""T08: Sub-Millisecond OpenCV View-Quality Gate (`view_quality.py`).

Classifies endoscopic frames into `CLEAR`, `SMOKE`, or `CONTAMINATED` in < 1 ms CPU:
  - Focus F(t): variance of Laplacian on downsampled luminance (detects blur/smoke)
  - Contrast C(t): normalized 95th-5th percentile luminance range (detects smoke haze)
  - Physics-based haze cue: Dark Channel D(t) * (1 - Saturation S(t)) on valid pixels
    (camera-agnostic smoke veil detector)
  - Adaptive per-session clear-frame EMA baseline: detects relative haze jumps and
    sharpness drops compared to the current camera's own clear baseline
  - Contamination S_cont(t): fraction of saturated white/specular, blood-washed,
    or dark lens-occluded pixels with temporal persistence counter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class ViewQualityResult:
    state: str  # "CLEAR" | "SMOKE" | "CONTAMINATED"
    focus_score: float
    contrast_score: float
    contamination_score: float
    is_clear: bool
    latency_ms: float
    persistence_count: int
    dark_channel: float = 0.0
    saturation_score: float = 0.0
    haze_score: float = 0.0
    adaptive_triggered: bool = False
    blurred_tile_frac: float = 0.0
    tile_haze_p75: float = 0.0


class ViewQualityGate:
    """< 1 ms CPU OpenCV smoke, blur, and lens-contamination abstention gate."""

    def __init__(
        self,
        downsample_wh: tuple[int, int] = (160, 120),
        focus_smoke_thresh: float = 35.0,
        contrast_smoke_thresh: float = 0.30,
        contamination_thresh: float = 0.42,
        contam_persist_frames: int = 2,
        haze_smoke_thresh: float = 0.20,
        haze_max_contrast: float = 0.72,
        enable_adaptive_baseline: bool = True,
        baseline_warmup_frames: int = 5,
        baseline_ema_alpha: float = 0.05,
        local_blur_var_thresh: float = 15.0,
        local_blur_frac_thresh: float = 0.50,
        enable_local_plume_smoke: bool = True,
        plume_haze_thresh: float = 0.28,
        plume_max_contrast: float = 0.78,
    ) -> None:
        self.downsample_wh = downsample_wh
        self.focus_smoke_thresh = float(focus_smoke_thresh)
        self.contrast_smoke_thresh = float(contrast_smoke_thresh)
        self.contamination_thresh = float(contamination_thresh)
        self.contam_persist_frames = int(contam_persist_frames)
        self.haze_smoke_thresh = float(haze_smoke_thresh)
        self.haze_max_contrast = float(haze_max_contrast)
        self.enable_adaptive_baseline = bool(enable_adaptive_baseline)
        self.baseline_warmup_frames = int(baseline_warmup_frames)
        self.baseline_ema_alpha = float(baseline_ema_alpha)
        self.local_blur_var_thresh = float(local_blur_var_thresh)
        self.local_blur_frac_thresh = float(local_blur_frac_thresh)
        self.enable_local_plume_smoke = bool(enable_local_plume_smoke)
        self.plume_haze_thresh = float(plume_haze_thresh)
        self.plume_max_contrast = float(plume_max_contrast)
        self._contam_streak = 0
        self._clear_frames_seen: int = 0
        self._baseline_focus: Optional[float] = None
        self._baseline_haze: Optional[float] = None
        self._baseline_sat: Optional[float] = None
        self._baseline_contrast: Optional[float] = None
        self._baseline_tile_haze_p75: Optional[float] = None
        self._baseline_tile_sat_p25: Optional[float] = None

    def evaluate(self, frame_bgr: np.ndarray) -> ViewQualityResult:
        t0 = time.perf_counter()
        if frame_bgr is None or frame_bgr.size == 0:
            return ViewQualityResult("CONTAMINATED", 0.0, 0.0, 1.0, False, 0.0, self._contam_streak)

        h, w = frame_bgr.shape[:2]
        step_y = max(1, h // self.downsample_wh[1])
        step_x = max(1, w // self.downsample_wh[0])
        if step_y > 1 or step_x > 1:
            small = frame_bgr[::step_y, ::step_x]
        else:
            small = cv2.resize(frame_bgr, self.downsample_wh, interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # Auto-detect permanent black endoscope border (circular vignette / letterbox)
        # while keeping full-frame handling on borderless cameras and blackout frames.
        ch, cw = min(4, gray.shape[0]), min(4, gray.shape[1])
        black_corners = sum(
            1
            for corner in (gray[:ch, :cw], gray[:ch, -cw:], gray[-ch:, :cw], gray[-ch:, -cw:])
            if corner.size > 0 and float(corner.mean()) < 12.0
        )
        lit_mask = gray > 12
        lit_frac = float(np.mean(lit_mask))
        has_black_border = (black_corners >= 2) and (lit_frac >= 0.25)

        # Precompute downsampled color channels for global & tile haze/saturation cues
        col = small[::2, ::2]
        gcol = gray[::2, ::2]
        b = col[:, :, 0]
        g = col[:, :, 1]
        r = col[:, :, 2]
        cmin_all = np.minimum(np.minimum(b, g), r)
        cmax_all = np.maximum(np.maximum(b, g), r).astype(np.float32)

        # 1. Focus F(t): Laplacian variance + 4x4 tile-wise local blur & plume-haze check
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        focus_score = float(lap.var())
        th, tw = lap.shape[0] // 4, lap.shape[1] // 4
        blurred_tile_frac = 0.0
        tile_hazes: list[float] = []
        tile_sats: list[float] = []
        if th > 0 and tw > 0:
            blurred_tiles = 0
            valid_tiles = 0
            for ri in range(4):
                r0, r1 = ri * th, (ri + 1) * th
                sr0, sr1 = r0 // 2, max(r0 // 2 + 1, r1 // 2)
                for ci in range(4):
                    c0, c1 = ci * tw, (ci + 1) * tw
                    sc0, sc1 = c0 // 2, max(c0 // 2 + 1, c1 // 2)
                    gt = gray[r0:r1, c0:c1]
                    if float(np.mean(gt > 15)) < 0.25:
                        continue
                    valid_tiles += 1
                    if float(lap[r0:r1, c0:c1].var()) < self.local_blur_var_thresh:
                        blurred_tiles += 1
                    if self.enable_local_plume_smoke:
                        tcmin = cmin_all[sr0:sr1, sc0:sc1]
                        tcmax = cmax_all[sr0:sr1, sc0:sc1]
                        tdc = float(tcmin.mean()) / 255.0
                        tsat = float(((tcmax - tcmin.astype(np.float32)) / np.maximum(tcmax, 1.0)).mean())
                        tile_hazes.append(tdc * (1.0 - tsat))
                        tile_sats.append(tsat)
            if valid_tiles > 0:
                blurred_tile_frac = blurred_tiles / float(valid_tiles)

        # 2. Contrast C(t): normalized [p5, p95] luminance spread in [0, 1]
        if has_black_border:
            p5, p95 = np.percentile(gray[lit_mask], [5.0, 95.0])
        else:
            p5, p95 = np.percentile(gray, [5.0, 95.0])
        contrast_score = float((p95 - p5) / 255.0)

        # 3. Physics-based haze cue: Dark Channel * (1 - Saturation) on valid pixels
        valid = gcol > 15
        if int(np.count_nonzero(valid)) < 25:
            valid = np.ones_like(gcol, dtype=bool)
        cmin = cmin_all[valid]
        cmax = cmax_all[valid]
        dark_channel = float(cmin.mean()) / 255.0
        sat_score = float(((cmax - cmin.astype(np.float32)) / np.maximum(cmax, 1.0)).mean())
        haze_score = dark_channel * (1.0 - sat_score)

        if tile_hazes:
            tile_haze_p75 = float(np.percentile(tile_hazes, 75))
            tile_sat_p25 = float(np.percentile(tile_sats, 25))
        else:
            tile_haze_p75 = haze_score
            tile_sat_p25 = sat_score

        # 4. Contamination S_cont(t): specular glare + dark occlusion + heavy red blood wash
        r_f = r.astype(np.float32)
        g_f = g.astype(np.float32)
        b_f = b.astype(np.float32)
        specular = gcol > 245
        blood_wash = (r_f > 130.0) & (r_f > 1.75 * np.maximum(g_f, 1.0)) & (r_f > 1.75 * np.maximum(b_f, 1.0))
        if has_black_border:
            fov_col = gcol > 12
            if np.any(fov_col):
                contam_score = float(np.mean((specular | blood_wash)[fov_col]))
            else:
                contam_score = 1.0
        else:
            dark = gcol < 12
            contam_score = float(np.mean(specular | dark | blood_wash))

        # 5. Adaptive per-session baseline check + Option 1 local-plume smoke
        adaptive_smoke = False
        local_plume_adaptive = False
        if (
            self.enable_adaptive_baseline
            and self._clear_frames_seen >= self.baseline_warmup_frames
            and self._baseline_focus is not None
            and self._baseline_haze is not None
            and self._baseline_sat is not None
        ):
            haze_jump = (
                haze_score >= max(self._baseline_haze + 0.08, self._baseline_haze * 1.65)
                and sat_score <= self._baseline_sat * 0.80
            )
            focus_drop = (
                focus_score <= self._baseline_focus * 0.45
                and haze_score >= self._baseline_haze + 0.04
            )
            adaptive_smoke = haze_jump or focus_drop
            if (
                self.enable_local_plume_smoke
                and self._baseline_contrast is not None
                and self._baseline_tile_haze_p75 is not None
                and self._baseline_tile_sat_p25 is not None
            ):
                plume_jump = (
                    tile_haze_p75 >= max(self._baseline_tile_haze_p75 + 0.07, self._baseline_tile_haze_p75 * 1.55)
                    and tile_sat_p25 <= self._baseline_tile_sat_p25 * 0.82
                )
                contrast_plume = (
                    (self._baseline_contrast - contrast_score) >= 0.12
                    and (tile_haze_p75 - self._baseline_tile_haze_p75) >= 0.04
                )
                local_plume_adaptive = plume_jump or contrast_plume

        physics_smoke = (haze_score >= self.haze_smoke_thresh) and (contrast_score < self.haze_max_contrast)
        local_plume_static = (
            self.enable_local_plume_smoke
            and (tile_haze_p75 >= self.plume_haze_thresh)
            and (contrast_score < self.plume_max_contrast)
        )

        # 6. Classification with contamination persistence
        if (
            contam_score >= self.contamination_thresh
            or blurred_tile_frac >= self.local_blur_frac_thresh
            or focus_score < 5.0
        ):
            self._contam_streak += 1
        else:
            self._contam_streak = 0

        if self._contam_streak >= self.contam_persist_frames or focus_score < 5.0:
            state = "CONTAMINATED"
            adaptive_smoke = False
            local_plume_adaptive = False
        elif (
            focus_score < self.focus_smoke_thresh
            or contrast_score < self.contrast_smoke_thresh
            or physics_smoke
            or adaptive_smoke
            or local_plume_static
            or local_plume_adaptive
        ):
            state = "SMOKE"
        else:
            state = "CLEAR"
            if self._clear_frames_seen == 0:
                self._baseline_focus = focus_score
                self._baseline_haze = haze_score
                self._baseline_sat = sat_score
                self._baseline_contrast = contrast_score
                self._baseline_tile_haze_p75 = tile_haze_p75
                self._baseline_tile_sat_p25 = tile_sat_p25
            else:
                a = self.baseline_ema_alpha
                self._baseline_focus = (1.0 - a) * float(self._baseline_focus) + a * focus_score
                self._baseline_haze = (1.0 - a) * float(self._baseline_haze) + a * haze_score
                self._baseline_sat = (1.0 - a) * float(self._baseline_sat) + a * sat_score
                self._baseline_contrast = (1.0 - a) * float(self._baseline_contrast) + a * contrast_score
                self._baseline_tile_haze_p75 = (1.0 - a) * float(self._baseline_tile_haze_p75) + a * tile_haze_p75
                self._baseline_tile_sat_p25 = (1.0 - a) * float(self._baseline_tile_sat_p25) + a * tile_sat_p25
            self._clear_frames_seen += 1

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return ViewQualityResult(
            state=state,
            focus_score=round(focus_score, 3),
            contrast_score=round(contrast_score, 4),
            contamination_score=round(contam_score, 4),
            is_clear=(state == "CLEAR"),
            latency_ms=round(lat_ms, 4),
            persistence_count=self._contam_streak,
            dark_channel=round(dark_channel, 4),
            saturation_score=round(sat_score, 4),
            haze_score=round(haze_score, 4),
            adaptive_triggered=bool(adaptive_smoke or local_plume_adaptive),
            blurred_tile_frac=round(blurred_tile_frac, 4),
            tile_haze_p75=round(tile_haze_p75, 4),
        )

    def reset(self) -> None:
        self._contam_streak = 0
        self._clear_frames_seen = 0
        self._baseline_focus = None
        self._baseline_haze = None
        self._baseline_sat = None
        self._baseline_contrast = None
        self._baseline_tile_haze_p75 = None
        self._baseline_tile_sat_p25 = None
