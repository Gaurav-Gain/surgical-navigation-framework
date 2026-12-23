"""Tests for T15 RCM Twist Scaling, Recovery-Only Hysteresis & 1.5s Takeover Governance."""
import unittest
import numpy as np

from framework.components.rcm_governance.rcm_governance import RCMGovernanceController
from framework.pipeline import NeuroSymSurgicalPipeline


class TestRCMGovernance(unittest.TestCase):
    def test_independent_rcm_scaling_hysteresis_and_takeover(self):
        gov = RCMGovernanceController(rcm_limit_mm=1.0, recovery_dwell_s=0.3, takeover_timeout_s=1.5)

        # Escalation CenterTool -> PullBack is IMMEDIATE (0 ms delay)
        o1 = gov.step("PullBack", "CERTIFIED", (0.0, 0.0, -0.03, 0.0, 0.0, 0.0), 0.3, now_s=0.0)
        self.assertEqual(o1.effective_action, "PullBack")
        self.assertFalse(o1.hysteresis_blocked_recovery)

        # Recovery PullBack -> CenterTool blocked at 0.1 s, MUST keep PullBack twist (not CenterTool's +0.02!)
        o2 = gov.step("CenterTool", "CERTIFIED", (0.02, 0.0, 0.0, 0.0, 0.0, 0.0), 0.3, now_s=0.1)
        self.assertEqual(o2.effective_action, "PullBack")
        self.assertTrue(o2.hysteresis_blocked_recovery)
        self.assertAlmostEqual(o2.scaled_twist[0], 0.0, places=5)
        self.assertLess(o2.scaled_twist[2], 0.0)

        o3 = gov.step("CenterTool", "CERTIFIED", (0.02, 0.0, 0.0, 0.0, 0.0, 0.0), 0.3, now_s=0.45)
        self.assertEqual(o3.effective_action, "CenterTool")
        self.assertGreater(o3.scaled_twist[0], 0.0)

        # ABSTAINED during SafeRetreat MUST override immediately (0 ms delay) and command zero twist
        gov.step("SafeRetreat", "CERTIFIED", (0.0, 0.0, -0.04, 0.0, 0.0, 0.0), 0.3, now_s=0.46)
        o_abs = gov.step("Hold", "ABSTAINED", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.3, now_s=0.48)
        self.assertEqual(o_abs.effective_action, "Hold")
        self.assertFalse(o_abs.hysteresis_blocked_recovery)
        self.assertEqual(o_abs.scaled_twist, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        gov.reset()

        # Hard RCM <= 1.0 mm uniform scalar twist scaling
        o4 = gov.step("CenterTool", "CERTIFIED", (1.0, 1.0, 0.0, 1.0, 1.0, 0.0), 0.95, now_s=0.5)
        self.assertLessEqual(o4.predicted_rcm_mm, 1.0001)
        self.assertLess(o4.twist_scale, 1.0)

        # 1.5 s takeover timeout during ABSTAINED/Hold + explicit recovery
        gov.step("Hold", "ABSTAINED", (0, 0, 0, 0, 0, 0), 0.2, now_s=1.0)
        o5 = gov.step("Hold", "ABSTAINED", (0, 0, 0, 0, 0, 0), 0.2, now_s=2.6)
        self.assertTrue(o5.manual_takeover_required)
        self.assertEqual(o5.status_tag, "MANUAL_TAKEOVER_REQUIRED")
        self.assertFalse(gov.confirm_surgeon_recovery(view_is_clear=False))
        self.assertTrue(gov.confirm_surgeon_recovery(view_is_clear=True))

    def test_framework_integration(self):
        pipe = NeuroSymSurgicalPipeline(device="cpu")
        smoke = np.full((240, 320, 3), 150, dtype=np.uint8)
        pipe.step(smoke, now_s=0.0)
        out = pipe.step(smoke, now_s=1.6)
        self.assertEqual(out.status_tag, "MANUAL_TAKEOVER_REQUIRED")
        pipe.close()

    def test_a3_pivot_and_adaptive_rcm_scales(self):
        gov = RCMGovernanceController(rcm_limit_mm=1.0)
        s_low, c_low = gov.adaptive_rcm_scales(0.2)
        s_hi, c_hi = gov.adaptive_rcm_scales(0.85)
        self.assertEqual((s_low, c_low), (1.0, 1.0))
        self.assertLess(s_hi, 1.0)
        self.assertGreater(c_hi, 1.0)

        # RCM shifted +0.8 mm along +X -> active drift correction pulls camera toward +X
        twist_6d, rcm_mm, vel_scale = gov.compute_a3_pivot_twist_base(
            v_cam_optical_m_s=(0.0, 0.0, 0.0),
            r_cam_to_base=np.eye(3),
            p_cam_base=np.array([0.0, 0.0, 0.05]),
            p_ee_base=np.array([0.0, 0.0, 0.05]),
            world_rcm_base=np.array([0.0008, 0.0, 0.025]),
        )
        self.assertAlmostEqual(rcm_mm, 0.8, places=4)
        self.assertLess(vel_scale, 1.0)
        self.assertGreater(twist_6d[0], 0.0)


if __name__ == "__main__":
    unittest.main()
