"""T10: Leak-Free Nested LOSO `SCARED` Monocular Depth Calibrator (`q_Z`, `beta_surg`).

Implements both required arms on the 7 clean SCARED porcine subjects:
  1. Primary Arm — Leak-Free Nested LOSO:
     In each outer fold (1 held-out test subject, 6 remaining):
       - 2 inner-train subjects fit `beta_surg = median(Z_gt / Z_hat)`
       - 4 disjoint inner-cal subjects compute subject-max relative depth
         nonconformity `s_Z = max_{t,j} |Z_gt - beta_surg * Z_hat| / (beta_surg * Z_hat)`
       - Exact feasible level `alpha_Z = 1 / (n_cal + 1) = 1 / 5 = 0.20`
  2. Secondary Arm — Fixed-Subject Scale + 6-Subject LOSO:
     - 1 designated subject fixes `beta_surg` once
     - Remaining 6 subjects run LOSO (`n_cal = 5 -> alpha_Z = 1/6 ≈ 0.1667`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .conformal_calibrator import split_conformal_quantile


@dataclass
class SubjectDepthRecords:
    subject_id: str
    z_gt_m: np.ndarray   # shape (N,)
    z_hat_m: np.ndarray  # shape (N,)


def fit_beta_surg(subjects: Sequence[SubjectDepthRecords]) -> float:
    """Fit surgical depth scale factor beta_surg = median(Z_gt / Z_hat)."""
    ratios = []
    for sub in subjects:
        valid = np.isfinite(sub.z_gt_m) & np.isfinite(sub.z_hat_m) & (sub.z_hat_m > 1e-6) & (sub.z_gt_m > 1e-6)
        if np.any(valid):
            ratios.append(sub.z_gt_m[valid] / sub.z_hat_m[valid])
    if not ratios:
        return 1.0
    return float(np.median(np.concatenate(ratios)))


def subject_relative_errors(sub: SubjectDepthRecords, beta_surg: float) -> np.ndarray:
    valid = np.isfinite(sub.z_gt_m) & np.isfinite(sub.z_hat_m) & (sub.z_hat_m > 1e-6) & (sub.z_gt_m > 1e-6)
    if not np.any(valid):
        return np.array([0.0], dtype=np.float64)
    scaled = beta_surg * sub.z_hat_m[valid]
    return np.abs(sub.z_gt_m[valid] - scaled) / scaled


def run_scared_nested_loso(
    subjects: Sequence[SubjectDepthRecords],
    n_inner_train: int = 2,
    subject_stat: str = "p95",  # "max" (strictest) or "p95"
) -> dict:
    """Primary leak-free nested LOSO arm (default: 7 subjects -> 1 test, 2 inner-train, 4 inner-cal)."""
    n_sub = len(subjects)
    if n_sub < 4:
        raise ValueError(f"Nested LOSO requires >= 4 subjects, got {n_sub}")

    folds = []
    for test_idx in range(n_sub):
        test_sub = subjects[test_idx]
        rem = [s for i, s in enumerate(subjects) if i != test_idx]
        # Deterministic rotation for inner-train vs inner-cal (strictly disjoint)
        inner_train = rem[:n_inner_train]
        inner_cal = rem[n_inner_train:]

        beta = fit_beta_surg(inner_train)
        cal_scores = []
        for csub in inner_cal:
            errs = subject_relative_errors(csub, beta)
            cal_scores.append(float(np.max(errs)) if subject_stat == "max" else float(np.percentile(errs, 95)))

        n_cal = len(cal_scores)
        alpha_z = 1.0 / (n_cal + 1)
        q_z = split_conformal_quantile(cal_scores, alpha_z)

        test_errs = subject_relative_errors(test_sub, beta)
        test_sub_score = float(np.max(test_errs)) if subject_stat == "max" else float(np.percentile(test_errs, 95))
        point_cov = float(np.mean(test_errs <= q_z))
        subject_cov = 1.0 if test_sub_score <= q_z else 0.0
        abs_rel = float(np.mean(test_errs))
        rmse_mm = float(np.sqrt(np.mean((test_sub.z_gt_m - beta * test_sub.z_hat_m) ** 2)) * 1000.0)

        folds.append({
            "test_subject": test_sub.subject_id,
            "inner_train_subjects": [s.subject_id for s in inner_train],
            "inner_cal_subjects": [s.subject_id for s in inner_cal],
            "beta_surg": round(beta, 5),
            "alpha_z": round(alpha_z, 4),
            "q_z": round(q_z, 5),
            "point_coverage": round(point_cov, 4),
            "subject_covered": subject_cov,
            "abs_rel": round(abs_rel, 4),
            "rmse_mm": round(rmse_mm, 3),
        })

    return {
        "arm": "nested_loso_primary",
        "n_subjects": n_sub,
        "n_inner_train": n_inner_train,
        "n_inner_cal": n_sub - 1 - n_inner_train,
        "alpha_z": round(1.0 / (n_sub - n_inner_train), 4),
        "mean_beta_surg": round(float(np.mean([f["beta_surg"] for f in folds])), 5),
        "mean_q_z": round(float(np.mean([f["q_z"] for f in folds])), 5),
        "mean_point_coverage": round(float(np.mean([f["point_coverage"] for f in folds])), 4),
        "subject_coverage_rate": round(float(np.mean([f["subject_covered"] for f in folds])), 4),
        "mean_abs_rel": round(float(np.mean([f["abs_rel"] for f in folds])), 4),
        "mean_rmse_mm": round(float(np.mean([f["rmse_mm"] for f in folds])), 3),
        "folds": folds,
    }


def run_scared_fixed_subject_arm(
    subjects: Sequence[SubjectDepthRecords],
    scale_subject_idx: int = 0,
    subject_stat: str = "p95",
) -> dict:
    """Secondary arm: fix beta_surg on 1 subject, run LOSO over remaining 6 (n_cal=5, alpha_Z=1/6)."""
    if len(subjects) < 3:
        raise ValueError("Need at least 3 subjects for fixed-subject arm")
    scale_sub = subjects[scale_subject_idx]
    beta_fixed = fit_beta_surg([scale_sub])
    loso_subs = [s for i, s in enumerate(subjects) if i != scale_subject_idx]

    folds = []
    for idx, test_sub in enumerate(loso_subs):
        cal_subs = [s for j, s in enumerate(loso_subs) if j != idx]
        cal_scores = []
        for csub in cal_subs:
            errs = subject_relative_errors(csub, beta_fixed)
            cal_scores.append(float(np.max(errs)) if subject_stat == "max" else float(np.percentile(errs, 95)))
        alpha_z = 1.0 / (len(cal_scores) + 1)
        q_z = split_conformal_quantile(cal_scores, alpha_z)
        test_errs = subject_relative_errors(test_sub, beta_fixed)
        test_sub_score = float(np.max(test_errs)) if subject_stat == "max" else float(np.percentile(test_errs, 95))
        folds.append({
            "test_subject": test_sub.subject_id,
            "q_z": round(q_z, 5),
            "point_coverage": round(float(np.mean(test_errs <= q_z)), 4),
            "subject_covered": 1.0 if test_sub_score <= q_z else 0.0,
        })

    return {
        "arm": "fixed_subject_secondary",
        "scale_subject": scale_sub.subject_id,
        "beta_surg_fixed": round(beta_fixed, 5),
        "n_cal": len(loso_subs) - 1,
        "alpha_z": round(1.0 / len(loso_subs), 4),
        "mean_q_z": round(float(np.mean([f["q_z"] for f in folds])), 5),
        "mean_point_coverage": round(float(np.mean([f["point_coverage"] for f in folds])), 4),
        "subject_coverage_rate": round(float(np.mean([f["subject_covered"] for f in folds])), 4),
        "folds": folds,
    }
