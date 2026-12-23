"""T06: Sticky Interior-Tracking Organ Anchors (V8 & Alternate Identical + Naive Ablation).

Extracts 5 anchors per visible organ (`centroid + top, bottom, left, right extrema`)
in focal-normalized coordinates `x_tilde = ((u - cx)/fx, (v - cy)/fy)`.

Key safety invariant (fixes progressive border-dropping loophole):
  - Anchors for `Target_Structure`, `Conditional_Target`, and `Organ_at_Risk`
    are NEVER dropped at the frame boundary.
  - Border-touching exclusion (`<= 2 px` exclude, `> 6 px` re-include hysteresis)
    applies STRICTLY to chronically oversized background structures
    (`Liver`, `Abdominal Wall`) spanning > 50% of frame width or height, while
    always preserving centroid protection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

OVERSIZED_BG_STRUCTURES = frozenset({"Liver", "Abdominal Wall"})
NEVER_DROP_ROLES = frozenset({"Target_Structure", "Conditional_Target", "Organ_at_Risk"})

DEFAULT_ORGAN_ROLES: Dict[str, str] = {
    "Gallbladder": "Target_Structure",
    "Liver": "Anatomical_Landmark",
    "Cystic Duct": "Conditional_Target",
    "Cystic Artery": "Conditional_Target",
    "Gastrointestinal Tract": "Organ_at_Risk",
    "Hepatic Vein": "Organ_at_Risk",
    "Blood": "Field_Hazard_Cue",
    "Liver Ligament": "Moderate",
    "Fat": "Low_Risk",
    "Connective Tissue": "Low_Risk",
    "Abdominal Wall": "Low_Risk",
}


@dataclass
class AnchorPoint:
    anchor_id: str  # "centroid" | "top" | "bottom" | "left" | "right"
    u_px: float
    v_px: float
    x_norm: float
    y_norm: float
    border_excluded: bool = False


@dataclass
class OrganAnchors:
    organ_name: str
    role: str
    anchors: List[AnchorPoint]
    active_anchors: List[AnchorPoint]
    is_oversized_bg: bool
    mask_area_px: int


class StickyOrganAnchorExtractor:
    """Stateful sticky 5-anchor extractor with 2 px / 6 px hysteresis for oversized BG only."""

    def __init__(
        self,
        fx: float = 381.4,
        fy: float = 381.4,
        cx: float = 320.0,
        cy: float = 240.0,
        exclude_border_px: float = 2.0,
        reinclude_border_px: float = 6.0,
        oversized_fraction: float = 0.50,
    ) -> None:
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.exclude_border_px = float(exclude_border_px)
        self.reinclude_border_px = float(reinclude_border_px)
        self.oversized_fraction = float(oversized_fraction)
        # Tracks hysteresis state: (organ_name, anchor_id) -> bool (True = currently excluded)
        self._excluded_state: Dict[Tuple[str, str], bool] = {}

    def to_focal_norm(self, u: float, v: float) -> Tuple[float, float]:
        return (u - self.cx) / self.fx, (v - self.cy) / self.fy

    def _border_dist(self, u: float, v: float, w: int, h: int) -> float:
        return float(min(u, (w - 1) - u, v, (h - 1) - v))

    def extract(
        self,
        organ_name: str,
        mask: np.ndarray,
        role: Optional[str] = None,
    ) -> Optional[OrganAnchors]:
        """Extract 5 sticky anchors from a binary organ mask."""
        if mask is None or mask.size == 0:
            return None
        ys, xs = np.where(mask > 0)
        if xs.size == 0:
            return None

        h, w = mask.shape[:2]
        organ_role = role or DEFAULT_ORGAN_ROLES.get(organ_name, "Low_Risk")
        span_w = (float(xs.max()) - float(xs.min())) / max(float(w), 1.0)
        span_h = (float(ys.max()) - float(ys.min())) / max(float(h), 1.0)
        is_oversized_bg = (
            organ_name in OVERSIZED_BG_STRUCTURES
            and (span_w > self.oversized_fraction or span_h > self.oversized_fraction)
        )

        # 5 canonical points: centroid + 4 extrema
        cu, cv = float(xs.mean()), float(ys.mean())
        idx_top = int(np.argmin(ys))
        idx_bot = int(np.argmax(ys))
        idx_left = int(np.argmin(xs))
        idx_right = int(np.argmax(xs))

        raw_pts = [
            ("centroid", cu, cv),
            ("top", float(xs[idx_top]), float(ys[idx_top])),
            ("bottom", float(xs[idx_bot]), float(ys[idx_bot])),
            ("left", float(xs[idx_left]), float(ys[idx_left])),
            ("right", float(xs[idx_right]), float(ys[idx_right])),
        ]

        anchors: List[AnchorPoint] = []
        active: List[AnchorPoint] = []
        for aid, u, v in raw_pts:
            xn, yn = self.to_focal_norm(u, v)
            key = (organ_name, aid)

            # Never drop centroid; never drop Target / Conditional / OAR; only oversized BG extrema
            if aid == "centroid" or organ_role in NEVER_DROP_ROLES or not is_oversized_bg:
                excluded = False
                self._excluded_state[key] = False
            else:
                bdist = self._border_dist(u, v, w, h)
                prev_ex = self._excluded_state.get(key, False)
                if prev_ex:
                    excluded = not (bdist > self.reinclude_border_px)
                else:
                    excluded = bdist <= self.exclude_border_px
                self._excluded_state[key] = excluded

            ap = AnchorPoint(aid, u, v, xn, yn, border_excluded=excluded)
            anchors.append(ap)
            if not excluded:
                active.append(ap)

        return OrganAnchors(
            organ_name=organ_name,
            role=organ_role,
            anchors=anchors,
            active_anchors=active,
            is_oversized_bg=is_oversized_bg,
            mask_area_px=int(xs.size),
        )

    def reset(self) -> None:
        self._excluded_state.clear()


def extract_naive_border_dropping_anchors(
    organ_name: str,
    mask: np.ndarray,
    fx: float = 381.4,
    fy: float = 381.4,
    cx: float = 320.0,
    cy: float = 240.0,
    drop_border_px: float = 4.0,
) -> Optional[OrganAnchors]:
    """Naive baseline (for ablation): drops ANY anchor within `drop_border_px` of frame edge."""
    if mask is None or mask.size == 0:
        return None
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    h, w = mask.shape[:2]
    role = DEFAULT_ORGAN_ROLES.get(organ_name, "Low_Risk")
    raw_pts = [
        ("centroid", float(xs.mean()), float(ys.mean())),
        ("top", float(xs[int(np.argmin(ys))]), float(ys[int(np.argmin(ys))])),
        ("bottom", float(xs[int(np.argmax(ys))]), float(ys[int(np.argmax(ys))])),
        ("left", float(xs[int(np.argmin(xs))]), float(ys[int(np.argmin(xs))])),
        ("right", float(xs[int(np.argmax(xs))]), float(ys[int(np.argmax(xs))])),
    ]
    anchors, active = [], []
    for aid, u, v in raw_pts:
        bdist = min(u, (w - 1) - u, v, (h - 1) - v)
        excluded = bdist <= drop_border_px
        ap = AnchorPoint(aid, u, v, (u - cx) / fx, (v - cy) / fy, border_excluded=excluded)
        anchors.append(ap)
        if not excluded:
            active.append(ap)
    return OrganAnchors(organ_name, role, anchors, active, False, int(xs.size))
