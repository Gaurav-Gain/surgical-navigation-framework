"""Tests for T17 Control Baselines (Both V8 EXT-1a/1b CBF-QP & Alternate B1-B3b)."""
import unittest

from framework.components.cbf_qp_baseline.cbf_qp_baseline import CBFQPController, run_baseline_step
from framework.components.safety_shield.safety_shield import ProtectedAnchor3D


class TestCBFQPBaseline(unittest.TestCase):
    def test_independent_ext1a_ext1b_and_all_7_methods(self):
        anchors = [
            ProtectedAnchor3D("Gallbladder", "left", -0.60, 0.0, 0.12),
            ProtectedAnchor3D("GI Tract", "right", 0.55, 0.1, 0.11),
        ]
        all_anchors = anchors + [ProtectedAnchor3D("Fat", "top", 0.0, -0.45, 0.12)]

        qp_det = CBFQPController(conformal=False)
        r_det = qp_det.compute((0.2, 0.1), 0.12, anchors)
        self.assertEqual(r_det.method, "EXT-1a_Deterministic_CBF_QP")

        qp_conf = CBFQPController(conformal=True)
        r_conf = qp_conf.compute((0.2, 0.1), 0.12, anchors, q_seg=0.025, eps_dyn=0.01, q_z=0.15)
        self.assertEqual(r_conf.method, "EXT-1b_Conformal_CBF_QP")

        for m in ("B1", "B2", "B3a", "B3b", "EXT-1a", "EXT-1b", "Ours"):
            out = run_baseline_step(m, (0.2, 0.1), 0.12, anchors, all_anchors, 0.025, 0.01, 0.15)
            self.assertEqual(len(out.cmd_vx_vy_vz), 3)

        with self.assertRaises(ValueError):
            run_baseline_step("INVALID", (0.0, 0.0), 0.12, [], [], 0.0, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
