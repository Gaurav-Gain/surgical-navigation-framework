"""T12: 1D Conformal Risk Control (CRC) Abstention Gate (BOTH V8 AND Alternate + Ablation).

Implements:
  1. V8 (`CRCAbstentionGate`): 1D monotone parameter lambda in [0, 1] mapping
     lambda -> (tau_conf(lambda) = lambda, tau_iou(lambda) = 0.5 * lambda),
     calibrated via Angelopoulos et al. (ICLR 2024) Conformal Risk Control so
     E[L(lambda_hat)] <= delta_FN, where L(lambda) = 1{OAR_FN and not ABSTAINED}.
  2. Alternate (`VQConfidenceGate`): Lightweight `view_quality` + fixed confidence
     threshold gate.
  3. Side-by-side ablation comparing un-abstained OAR FN leakage vs % CERTIFIED.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CRCSample:
    confidence: float
    temporal_iou: float
    view_clear: bool
    has_oar_fn: bool
    clip_id: Optional[str] = None


@dataclass
class GateDecision:
    abstain: bool
    status_tag: str  # "CERTIFIED" | "ABSTAINED"
    reason: str
    lambda_score: float


class CRCAbstentionGate:
    """V8: 1D Conformal Risk Control gate bounding un-abstained OAR FN risk <= delta_FN."""

    def __init__(self, lambda_hat: float = 0.50, iou_ratio: float = 0.50, delta_fn: float = 0.05) -> None:
        self.lambda_hat = float(np.clip(lambda_hat, 0.0, 1.0))
        self.iou_ratio = float(iou_ratio)
        self.delta_fn = float(delta_fn)

    @property
    def tau_conf(self) -> float:
        return self.lambda_hat

    @property
    def tau_iou(self) -> float:
        return self.iou_ratio * self.lambda_hat

    def should_abstain(self, confidence: float, temporal_iou: float, view_clear: bool = True) -> GateDecision:
        if not view_clear:
            return GateDecision(True, "ABSTAINED", "VIEW_QUALITY_DEGRADED", self.lambda_hat)
        if confidence < self.tau_conf or temporal_iou < self.tau_iou:
            return GateDecision(
                True,
                "ABSTAINED",
                f"CRC_BREACH(conf={confidence:.2f}<{self.tau_conf:.2f} or iou={temporal_iou:.2f}<{self.tau_iou:.2f})",
                self.lambda_hat,
            )
        return GateDecision(False, "CERTIFIED", "CRC_PASS", self.lambda_hat)

    @classmethod
    def calibrate(
        cls,
        cal_samples: Sequence[CRCSample],
        delta_fn: float = 0.05,
        iou_ratio: float = 0.50,
        grid_size: int = 201,
    ) -> "CRCAbstentionGate":
        """Angelopoulos et al. (ICLR 2024) finite-sample CRC calibration:
        Find smallest lambda in [0, 1] such that (n * R_hat(lambda) + 1) / (n + 1) <= delta_fn.
        """
        n = len(cal_samples)
        if n == 0:
            return cls(lambda_hat=0.5, iou_ratio=iou_ratio, delta_fn=delta_fn)

        lambdas = np.linspace(0.0, 1.0, grid_size)
        chosen = 1.0
        for lam in lambdas:
            tau_c = float(lam)
            tau_i = float(iou_ratio * lam)
            losses = []
            for s in cal_samples:
                abstained = (not s.view_clear) or (s.confidence < tau_c) or (s.temporal_iou < tau_i)
                loss = 1.0 if (s.has_oar_fn and not abstained) else 0.0
                losses.append(loss)
            r_hat = float(np.mean(losses))
            upper = (n * r_hat + 1.0) / (n + 1.0)
            if upper <= delta_fn:
                chosen = float(lam)
                break
        return cls(lambda_hat=chosen, iou_ratio=iou_ratio, delta_fn=delta_fn)

    @classmethod
    def calibrate_clip_grouped(
        cls,
        cal_samples: Sequence[CRCSample],
        delta_fn: float = 0.05,
        iou_ratio: float = 0.50,
        grid_size: int = 201,
    ) -> "CRCAbstentionGate":
        """Clip-grouped CRC (Angelopoulos et al. ICLR 2024 Theorem 1):
        Each video clip is 1 exchangeable calibration unit with bounded loss
        L_c(lambda) = mean_{t in clip c} 1{OAR_FN_t and not ABSTAINED_t} in [0, 1].
        """
        by_clip: Dict[str, List[CRCSample]] = {}
        for idx, s in enumerate(cal_samples):
            cid = s.clip_id if s.clip_id is not None else f"unit_{idx}"
            by_clip.setdefault(cid, []).append(s)
        n_clips = len(by_clip)
        if n_clips == 0:
            return cls(lambda_hat=0.5, iou_ratio=iou_ratio, delta_fn=delta_fn)

        lambdas = np.linspace(0.0, 1.0, grid_size)
        chosen = 1.0
        for lam in lambdas:
            tau_c = float(lam)
            tau_i = float(iou_ratio * lam)
            clip_losses = []
            for samples in by_clip.values():
                losses = [
                    1.0
                    if (s.has_oar_fn and not ((not s.view_clear) or (s.confidence < tau_c) or (s.temporal_iou < tau_i)))
                    else 0.0
                    for s in samples
                ]
                clip_losses.append(float(np.mean(losses)))
            r_hat = float(np.mean(clip_losses))
            upper = (n_clips * r_hat + 1.0) / (n_clips + 1.0)
            if upper <= delta_fn:
                chosen = float(lam)
                break
        return cls(lambda_hat=chosen, iou_ratio=iou_ratio, delta_fn=delta_fn)


class VQConfidenceGate:
    """Alternate: view_quality + fixed confidence threshold abstention gate."""

    def __init__(self, conf_threshold: float = 0.35) -> None:
        self.conf_threshold = float(conf_threshold)

    def should_abstain(self, confidence: float, temporal_iou: float = 1.0, view_clear: bool = True) -> GateDecision:
        if not view_clear:
            return GateDecision(True, "ABSTAINED", "VIEW_QUALITY_DEGRADED", self.conf_threshold)
        if confidence < self.conf_threshold:
            return GateDecision(True, "ABSTAINED", f"LOW_CONF({confidence:.2f}<{self.conf_threshold:.2f})", self.conf_threshold)
        return GateDecision(False, "CERTIFIED", "VQ_CONF_PASS", self.conf_threshold)


def run_crc_vs_vq_ablation(
    cal_samples: Sequence[CRCSample],
    test_samples: Sequence[CRCSample],
    deltas: Sequence[float] = (0.02, 0.05, 0.10),
    alt_conf_thresholds: Sequence[float] = (0.25, 0.35, 0.50),
) -> List[dict]:
    """Compare V8 1D CRC across delta_FN levels vs Alternate VQ+conf across thresholds."""
    rows = []
    for d in deltas:
        gate = CRCAbstentionGate.calibrate(cal_samples, delta_fn=d)
        fn_leaks, certified = [], []
        for s in test_samples:
            dec = gate.should_abstain(s.confidence, s.temporal_iou, s.view_clear)
            certified.append(0.0 if dec.abstain else 1.0)
            fn_leaks.append(1.0 if (s.has_oar_fn and not dec.abstain) else 0.0)
        rows.append({
            "method": f"V8_CRC(delta={d:.2f})",
            "variant": "V8",
            "param": round(gate.lambda_hat, 4),
            "target_delta_fn": d,
            "empirical_fn_leakage": round(float(np.mean(fn_leaks)), 4) if fn_leaks else 0.0,
            "certified_pct": round(100.0 * float(np.mean(certified)), 2) if certified else 0.0,
            "abstained_pct": round(100.0 * (1.0 - float(np.mean(certified))), 2) if certified else 0.0,
        })

    for tc in alt_conf_thresholds:
        gate = VQConfidenceGate(conf_threshold=tc)
        fn_leaks, certified = [], []
        for s in test_samples:
            dec = gate.should_abstain(s.confidence, s.temporal_iou, s.view_clear)
            certified.append(0.0 if dec.abstain else 1.0)
            fn_leaks.append(1.0 if (s.has_oar_fn and not dec.abstain) else 0.0)
        rows.append({
            "method": f"Alt_VQ+Conf(tau={tc:.2f})",
            "variant": "Alternate",
            "param": tc,
            "target_delta_fn": None,
            "empirical_fn_leakage": round(float(np.mean(fn_leaks)), 4) if fn_leaks else 0.0,
            "certified_pct": round(100.0 * float(np.mean(certified)), 2) if certified else 0.0,
            "abstained_pct": round(100.0 * (1.0 - float(np.mean(certified))), 2) if certified else 0.0,
        })
    return rows
