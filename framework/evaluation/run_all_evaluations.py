#!/usr/bin/env python3
"""Master Evaluation Runner: executes T18-T24 + all ablations and saves unified results to additional_storage."""

from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.evaluation.eval_camera_alignment import run_eval_camera_alignment
from framework.evaluation.eval_clinical_rules import run_eval_clinical_rules
from framework.evaluation.eval_closed_loop_sim import run_eval_closed_loop_sim
from framework.evaluation.eval_conformal_coverage import run_eval_conformal_coverage
from framework.evaluation.eval_private_lc_videos import run_private_lc_stress_test
from framework.evaluation.eval_tracking_degradation import run_eval_tracking_degradation


def main() -> int:
    t0 = time.perf_counter()
    print("[1/6] Running T18 Conformal Coverage (CholecSeg8k + SCARED) + T12 CRC + T06 Anchor Ablations...")
    r1 = run_eval_conformal_coverage(RESULTS_ROOT)

    print("[2/6] Running T19 Clinical Rules (CholecT50 Stratified) + T13 V8 vs Alt Ablation...")
    r2 = run_eval_clinical_rules(RESULTS_ROOT)

    print("[3/6] Running T20 Tracking & Smoke/Degradation (CholecTrack20) + T05 Tracker Ablation...")
    r3 = run_eval_tracking_degradation(RESULTS_ROOT)

    print("[4/6] Running T21 Camera-Motion Alignment (ImitateCholec / AutoLaparo / StereoMIS / Real BAPES)...")
    r4 = run_eval_camera_alignment(RESULTS_ROOT)

    print("[5/6] Running T22 + T01 + T04 Real RTX 5080 GPU Stress Test on Local LC Videos...")
    r5 = run_private_lc_stress_test(RESULTS_ROOT, max_videos=21, frames_per_video=10, device="cuda")

    print("[6/6] Running T23 Dual Niryo Ned2 & dVRK PSM1+PSM2 Closed-Loop Sim + T14 + T17 + T24 Plots...")
    r6 = run_eval_closed_loop_sim(RESULTS_ROOT)

    master = {
        "total_eval_wall_time_s": round(time.perf_counter() - t0, 2),
        "results_root": RESULTS_ROOT,
        "eval_1ab_conformal": r1,
        "eval_2_clinical_rules": r2,
        "eval_3_tracking_degradation": r3,
        "eval_4_camera_alignment": r4,
        "eval_private_lc_videos": r5,
        "eval_closed_loop_sim": r6,
    }
    master_path = os.path.join(RESULTS_ROOT, "master_evaluation_summary.json")
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"\n[DONE] Saved master evaluation summary -> {master_path} ({master['total_eval_wall_time_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
