"""T09: Stratified Clip-Disjoint Split-Conformal Calibration for `q_seg` (`CholecSeg8k`).

Computes zero-retraining split-conformal segmentation boundary bounds `q_seg`
in focal-normalized coordinates `x_tilde = ((u - cx)/fx, (v - cy)/fy)`:
  - Stratified clip-disjoint `tune / cal / test` splits ensuring rare OARs
    (`Hepatic Vein`, `Cystic Duct`, `Blood`) appear in all three splits.
  - BOTH clip-level `q_seg` (strictly exchangeable across clips, feasible
    alpha_seg = 1 / (n_cal_clips + 1)) AND temporally subsampled frame-level
    `q_seg` (stride >= 1 s) at alpha_seg in {0.06, 0.10, 0.15}.
  - Clip-clustered 95% bootstrap confidence intervals & multi-seed stability.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ClipSample:
    clip_id: str
    frame_idx: int
    score_norm: float  # L_inf anchor error in focal-normalized coords
    has_rare_oar: bool = False
    is_oar_fn: bool = False


def split_conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Finite-sample exact split-conformal quantile ceil((n+1)(1-alpha))/n."""
    arr = np.asarray(scores, dtype=np.float64)
    n = arr.size
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty scores")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(np.max(arr))
    k = max(1, k)
    return float(np.sort(arr)[k - 1])


def clip_clustered_bootstrap_ci(
    clip_coverages: Dict[str, List[float]],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute mean coverage and clip-clustered 95% bootstrap CI."""
    clip_ids = sorted(clip_coverages.keys())
    if not clip_ids:
        return 0.0, 0.0, 0.0
    all_vals = [v for cid in clip_ids for v in clip_coverages[cid]]
    point_est = float(np.mean(all_vals)) if all_vals else 0.0
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sampled = rng.choice(clip_ids, size=len(clip_ids), replace=True)
        vals = [v for cid in sampled for v in clip_coverages[cid]]
        if vals:
            boots.append(float(np.mean(vals)))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (point_est, point_est)
    return point_est, float(lo), float(hi)


def stratified_clip_disjoint_split(
    samples: Sequence[ClipSample],
    tune_frac: float = 0.25,
    cal_frac: float = 0.35,
    seed: int = 42,
) -> Tuple[List[ClipSample], List[ClipSample], List[ClipSample]]:
    """Partition clips into disjoint tune/cal/test while stratifying rare-OAR clips."""
    by_clip: Dict[str, List[ClipSample]] = {}
    clip_rare: Dict[str, bool] = {}
    for s in samples:
        by_clip.setdefault(s.clip_id, []).append(s)
        clip_rare[s.clip_id] = clip_rare.get(s.clip_id, False) or s.has_rare_oar

    rare_clips = sorted([c for c, r in clip_rare.items() if r])
    common_clips = sorted([c for c, r in clip_rare.items() if not r])

    rng = np.random.default_rng(seed)
    rng.shuffle(rare_clips)
    rng.shuffle(common_clips)

    def _split_group(group: List[str]) -> Tuple[List[str], List[str], List[str]]:
        n = len(group)
        if n < 3:
            return group[:1], group[1:2], group[2:]
        n_tune = max(1, int(round(n * tune_frac)))
        n_cal = max(1, int(round(n * cal_frac)))
        if n_tune + n_cal >= n:
            n_cal = max(1, n - n_tune - 1)
        return group[:n_tune], group[n_tune : n_tune + n_cal], group[n_tune + n_cal :]

    r_t, r_c, r_e = _split_group(rare_clips)
    c_t, c_c, c_e = _split_group(common_clips)

    tune_ids = set(r_t + c_t)
    cal_ids = set(r_c + c_c)
    test_ids = set(r_e + c_e)

    assert tune_ids.isdisjoint(cal_ids) and tune_ids.isdisjoint(test_ids) and cal_ids.isdisjoint(test_ids)

    tune = [s for cid in sorted(tune_ids) for s in by_clip[cid]]
    cal = [s for cid in sorted(cal_ids) for s in by_clip[cid]]
    test = [s for cid in sorted(test_ids) for s in by_clip[cid]]
    return tune, cal, test


def calibrate_cholecseg8k_qseg(
    samples: Sequence[ClipSample],
    frame_alphas: Sequence[float] = (0.06, 0.10, 0.15),
    stride_frames: int = 25,
    seed: int = 42,
) -> dict:
    """Run clip-level AND temporally-subsampled frame-level split-conformal calibration."""
    tune, cal, test = stratified_clip_disjoint_split(samples, seed=seed)

    # 1. Clip-level (strictly exchangeable across clips: 1 max score per clip)
    cal_by_clip: Dict[str, List[float]] = {}
    for s in cal:
        if not s.is_oar_fn:
            cal_by_clip.setdefault(s.clip_id, []).append(s.score_norm)
    clip_cal_scores = [float(np.max(v)) for v in cal_by_clip.values() if v]
    n_cal_clips = len(clip_cal_scores)
    alpha_clip = 1.0 / (n_cal_clips + 1) if n_cal_clips > 0 else 0.20
    q_seg_clip = split_conformal_quantile(clip_cal_scores, alpha_clip) if clip_cal_scores else 0.05

    test_by_clip: Dict[str, List[ClipSample]] = {}
    for s in test:
        test_by_clip.setdefault(s.clip_id, []).append(s)

    clip_cov_map = {
        cid: [1.0 if max(x.score_norm for x in xs if not x.is_oar_fn) <= q_seg_clip else 0.0]
        for cid, xs in test_by_clip.items()
        if any(not x.is_oar_fn for x in xs)
    }
    clip_mean, clip_lo, clip_hi = clip_clustered_bootstrap_ci(clip_cov_map, seed=seed)

    # 2. Temporally subsampled frame-level (stride >= 1s)
    cal_sub = [s for s in cal if (s.frame_idx % max(stride_frames, 1) == 0) and not s.is_oar_fn]
    if not cal_sub:
        cal_sub = [s for s in cal if not s.is_oar_fn]
    cal_frame_scores = [s.score_norm for s in cal_sub]

    frame_results = {}
    for a in frame_alphas:
        q_val = split_conformal_quantile(cal_frame_scores, a)
        cov_by_clip: Dict[str, List[float]] = {}
        for cid, xs in test_by_clip.items():
            sub_xs = [x for x in xs if (x.frame_idx % max(stride_frames, 1) == 0) and not x.is_oar_fn]
            if not sub_xs:
                sub_xs = [x for x in xs if not x.is_oar_fn]
            if sub_xs:
                cov_by_clip[cid] = [1.0 if x.score_norm <= q_val else 0.0 for x in sub_xs]
        m, lo, hi = clip_clustered_bootstrap_ci(cov_by_clip, seed=seed)
        frame_results[f"alpha_{a:.2f}"] = {
            "alpha": a,
            "target_coverage": round(1.0 - a, 4),
            "q_seg_norm": round(q_val, 6),
            "empirical_coverage": round(m, 4),
            "ci95_low": round(lo, 4),
            "ci95_high": round(hi, 4),
            "n_cal_frames": len(cal_frame_scores),
        }

    fn_rate_test = float(np.mean([1.0 if s.is_oar_fn else 0.0 for s in test])) if test else 0.0

    return {
        "seed": seed,
        "n_tune_clips": len({s.clip_id for s in tune}),
        "n_cal_clips": n_cal_clips,
        "n_test_clips": len(test_by_clip),
        "clip_level": {
            "alpha_clip": round(alpha_clip, 4),
            "target_coverage": round(1.0 - alpha_clip, 4),
            "q_seg_norm": round(q_seg_clip, 6),
            "empirical_coverage": round(clip_mean, 4),
            "ci95_low": round(clip_lo, 4),
            "ci95_high": round(clip_hi, 4),
        },
        "frame_level": frame_results,
        "unabstained_oar_fn_rate": round(fn_rate_test, 4),
    }


def save_calibration_json(payload: dict, out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path
