"""T07: Per-Anchor Metric Depth & Occlusion Maintenance (`depth_maintenance.py`).

Reuses `vision_models.py` (`DA_V2_Metric vits` / `ZoeDepth`) with calibrated surgical
scale factor `beta_surg`, computes per-anchor conformal depth intervals
`[Z_j * (1 - q_Z), Z_j * (1 + q_Z)]`, forward-fills occluded anchors with
`DEGRADED_OCCLUDED` status tagging, and rejects non-physical frame-to-frame
Z-jumps (Surg4D-inspired depth stability filter).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class AnchorDepthInterval:
    organ_name: str
    anchor_id: str
    z_m: float
    z_min_m: float
    z_max_m: float
    status: str  # "VALID" | "DEGRADED_OCCLUDED" | "JUMP_FILTERED" | "FALLBACK"
    stale_frames: int = 0


class DepthMaintenance:
    """Maintains per-anchor metric depth intervals across occlusion and Z-jumps."""

    def __init__(
        self,
        beta_surg: float = 1.0,
        q_z: float = 0.15,
        max_z_jump_m: float = 0.045,
        z_min_clip_m: float = 0.02,
        z_max_clip_m: float = 0.35,
        patch_radius_px: int = 3,
        max_stale_frames: int = 30,
    ) -> None:
        self.beta_surg = float(beta_surg)
        self.q_z = float(q_z)
        self.max_z_jump_m = float(max_z_jump_m)
        self.z_min_clip_m = float(z_min_clip_m)
        self.z_max_clip_m = float(z_max_clip_m)
        self.patch_radius_px = int(patch_radius_px)
        self.max_stale_frames = int(max_stale_frames)
        # (organ_name, anchor_id) -> (last_valid_z_m, stale_count)
        self._history: Dict[Tuple[str, str], Tuple[float, int]] = {}

    def _sample_patch_depth(self, depth_map: np.ndarray, u: float, v: float) -> Optional[float]:
        h, w = depth_map.shape[:2]
        ui, vi = int(round(u)), int(round(v))
        if ui < 0 or ui >= w or vi < 0 or vi >= h:
            return None
        r = self.patch_radius_px
        y0, y1 = max(0, vi - r), min(h, vi + r + 1)
        x0, x1 = max(0, ui - r), min(w, ui + r + 1)
        patch = depth_map[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def query_anchor_depth(
        self,
        depth_map: Optional[np.ndarray],
        organ_name: str,
        anchor_id: str,
        u_px: float,
        v_px: float,
        tool_mask: Optional[np.ndarray] = None,
        q_z_override: Optional[float] = None,
    ) -> AnchorDepthInterval:
        """Return conformal depth interval `[Zj(1-qZ), Zj(1+qZ)]` with occlusion & Z-jump handling."""
        qz = float(self.q_z if q_z_override is None else q_z_override)
        key = (organ_name, anchor_id)

        # Check foreground tool occlusion at anchor pixel
        is_occluded = False
        if tool_mask is not None and tool_mask.size > 0:
            h, w = tool_mask.shape[:2]
            ui, vi = int(np.clip(round(u_px), 0, w - 1)), int(np.clip(round(v_px), 0, h - 1))
            is_occluded = bool(tool_mask[vi, ui] > 0)

        raw_z = None
        if not is_occluded and depth_map is not None and depth_map.size > 0:
            sampled = self._sample_patch_depth(depth_map, u_px, v_px)
            if sampled is not None:
                raw_z = float(np.clip(self.beta_surg * sampled, self.z_min_clip_m, self.z_max_clip_m))

        prev = self._history.get(key)
        if is_occluded or raw_z is None:
            if prev is not None:
                last_z, stale = prev
                stale = min(stale + 1, self.max_stale_frames)
                self._history[key] = (last_z, stale)
                # Inflate uncertainty slightly with staleness
                eff_qz = min(0.5, qz + 0.005 * stale)
                return AnchorDepthInterval(
                    organ_name=organ_name,
                    anchor_id=anchor_id,
                    z_m=last_z,
                    z_min_m=max(self.z_min_clip_m, last_z * (1.0 - eff_qz)),
                    z_max_m=last_z * (1.0 + eff_qz),
                    status="DEGRADED_OCCLUDED",
                    stale_frames=stale,
                )
            fallback_z = 0.12
            return AnchorDepthInterval(
                organ_name=organ_name,
                anchor_id=anchor_id,
                z_m=fallback_z,
                z_min_m=max(self.z_min_clip_m, fallback_z * (1.0 - qz)),
                z_max_m=fallback_z * (1.0 + qz),
                status="FALLBACK",
                stale_frames=1,
            )

        # Z-jump rejection filter (prevents monocular depth spikes from corrupting 3D intervals)
        if prev is not None:
            last_z, _ = prev
            if abs(raw_z - last_z) > self.max_z_jump_m:
                # Clamped smooth update toward raw_z
                step = np.sign(raw_z - last_z) * self.max_z_jump_m
                filtered_z = float(np.clip(last_z + step, self.z_min_clip_m, self.z_max_clip_m))
                self._history[key] = (filtered_z, 0)
                return AnchorDepthInterval(
                    organ_name=organ_name,
                    anchor_id=anchor_id,
                    z_m=filtered_z,
                    z_min_m=max(self.z_min_clip_m, filtered_z * (1.0 - qz)),
                    z_max_m=filtered_z * (1.0 + qz),
                    status="JUMP_FILTERED",
                    stale_frames=0,
                )

        self._history[key] = (raw_z, 0)
        return AnchorDepthInterval(
            organ_name=organ_name,
            anchor_id=anchor_id,
            z_m=raw_z,
            z_min_m=max(self.z_min_clip_m, raw_z * (1.0 - qz)),
            z_max_m=raw_z * (1.0 + qz),
            status="VALID",
            stale_frames=0,
        )

    def reset(self) -> None:
        self._history.clear()
