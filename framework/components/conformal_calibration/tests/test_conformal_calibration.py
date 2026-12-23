"""Tests for T09 (CholecSeg8k q_seg), T10 (SCARED nested LOSO q_Z), T11 (eps_dyn(dt_sys))."""
import unittest
import numpy as np

from framework.components.conformal_calibration.conformal_calibrator import (
    ClipSample,
    calibrate_cholecseg8k_qseg,
    split_conformal_quantile,
)
from framework.components.conformal_calibration.dynamic_residual import fit_dynamic_residual_model
from framework.components.conformal_calibration.scared_calibrator import (
    SubjectDepthRecords,
    run_scared_fixed_subject_arm,
    run_scared_nested_loso,
)
from framework.pipeline import NeuroSymSurgicalPipeline


class TestConformalCalibration(unittest.TestCase):
    def test_t09_clip_disjoint_qseg(self):
        rng = np.random.default_rng(42)
        samples = []
        for c in range(17):
            has_rare = (c % 3 == 0)
            for f in range(0, 100, 5):
                samples.append(ClipSample(f"clip_{c:02d}", f, float(abs(rng.normal(0.015, 0.008))), has_rare_oar=has_rare))
        res = calibrate_cholecseg8k_qseg(samples, stride_frames=25, seed=42)
        self.assertGreater(res["n_cal_clips"], 0)
        self.assertGreater(res["n_test_clips"], 0)
        self.assertIn("alpha_0.10", res["frame_level"])
        # Edge cases
        with self.assertRaises(ValueError):
            split_conformal_quantile([], 0.1)
        with self.assertRaises(ValueError):
            split_conformal_quantile([0.1, 0.2], 1.5)

    def test_t10_scared_leak_free_nested_loso(self):
        rng = np.random.default_rng(12)
        subs = []
        for i in range(7):
            z_gt = rng.uniform(0.06, 0.18, size=200)
            z_hat = (z_gt / 1.25) * (1.0 + rng.normal(0.0, 0.06, size=200))
            subs.append(SubjectDepthRecords(f"pig_{i+1}", z_gt, z_hat))
        prim = run_scared_nested_loso(subs, n_inner_train=2)
        self.assertEqual(prim["n_inner_cal"], 4)
        self.assertAlmostEqual(prim["alpha_z"], 0.20, places=3)
        self.assertGreater(prim["mean_point_coverage"], 0.75)

        sec = run_scared_fixed_subject_arm(subs, scale_subject_idx=0)
        self.assertEqual(sec["n_cal"], 5)
        self.assertAlmostEqual(sec["alpha_z"], 1.0 / 6.0, places=3)

    def test_t11_latency_coupled_eps_dyn_and_integration(self):
        disps = np.abs(np.random.default_rng(3).normal(0.004, 0.002, size=200))
        model = fit_dynamic_residual_model(disps, sample_dt_s=0.04)
        self.assertLess(model.eps_dyn(0.02), model.eps_dyn(0.20))
        sweep = model.sweep_latencies([20.0, 100.0])
        self.assertEqual(len(sweep), 2)

        pipe = NeuroSymSurgicalPipeline(device="cpu")
        frame = np.random.default_rng(2).integers(40, 220, size=(240, 320, 3), dtype=np.uint8)
        out = pipe.step(frame, tool_tip_px=(160.0, 120.0), now_s=0.1)
        self.assertGreater(out.eps_dyn_norm, 0.0)
        pipe.close()


if __name__ == "__main__":
    unittest.main()
