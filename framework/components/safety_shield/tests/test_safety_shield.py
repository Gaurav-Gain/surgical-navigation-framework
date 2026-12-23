"""Tests for T14 Conformal Safety Shield (Alternate + Ablation vs Reaction Time)."""
import unittest
import numpy as np

from framework.components.safety_shield.safety_shield import (
    ConformalSafetyShield,
    ProtectedAnchor3D,
    run_safety_shield_ablation_vs_reaction_time,
)
from framework.pipeline import NeuroSymSurgicalPipeline


class TestSafetyShield(unittest.TestCase):
    def test_independent_5_actions_and_reaction_time_ablation(self):
        sh = ConformalSafetyShield()

        # Safe centered organ -> CenterTool certified
        d1 = sh.select_action((0.05, 0.05), 0.12, [ProtectedAnchor3D("Gallbladder", "c", 0.0, 0.0, 0.12)], 0.02, 0.01, 0.15)
        self.assertEqual(d1.action, "CenterTool")
        self.assertEqual(d1.status_tag, "CERTIFIED")

        # Critical OAR alert -> SafeRetreat (even if fine_dissection_lock=True)
        d2 = sh.select_action((0.0, 0.0), 0.12, [], 0.02, 0.01, 0.15, oar_alert_tier="CRITICAL", fine_dissection_lock=True)
        self.assertEqual(d2.action, "SafeRetreat")

        # Abstained -> Hold
        d3 = sh.select_action((0.1, 0.1), 0.12, [], 0.02, 0.01, 0.15, abstained=True)
        self.assertEqual(d3.action, "Hold")
        self.assertEqual(d3.status_tag, "ABSTAINED")

        # Reaction-time ablation
        ab = run_safety_shield_ablation_vs_reaction_time(dt_sys_ms_list=(20.0, 100.0), q_seg_list=(0.0, 0.03))
        self.assertEqual(len(ab), 4)
        self.assertTrue(all(r["total_reaction_time_ms"] >= r["dt_sys_ms"] for r in ab))

    def test_framework_integration(self):
        pipe = NeuroSymSurgicalPipeline(device="cpu")
        frame = np.random.default_rng(4).integers(40, 220, size=(240, 320, 3), dtype=np.uint8)
        out = pipe.step(frame, tool_tip_px=(160.0, 120.0), now_s=0.1)
        self.assertIn(out.action, ("CenterTool", "MultiOrganReframe", "PullBack", "Hold", "SafeRetreat"))

        # Verify dynamic intrinsics scaling on 1080p HD frames (center pixel must map to (0, 0), not trigger false takeover)
        hd_frame = np.random.default_rng(5).integers(40, 220, size=(1080, 1920, 3), dtype=np.uint8)
        out_hd = pipe.step(hd_frame, tool_tip_px=(960.0, 540.0), now_s=0.2)
        self.assertEqual(pipe.shield.width, 1920)
        self.assertEqual(pipe.shield.height, 1080)
        self.assertNotEqual(out_hd.status_tag, "MANUAL_TAKEOVER_REQUIRED")
        pipe.close()

    def test_per_organ_q_seg_and_pipeline_strided_async_calibration(self):
        sh = ConformalSafetyShield(fx=549.75, fy=549.75)
        anchor = [ProtectedAnchor3D("Liver", "left", -0.35, 0.0, 0.15)]
        d_tight = sh.select_action((0.0, 0.0), 0.15, anchor, q_seg=0.025, eps_dyn=0.01, q_z=0.05, per_organ_q_seg={"Liver": 0.106})
        d_loose = sh.select_action((0.0, 0.0), 0.15, anchor, q_seg=0.025, eps_dyn=0.01, q_z=0.05, per_organ_q_seg={"Liver": 0.304})
        self.assertGreater(d_tight.min_margin_px, d_loose.min_margin_px)

        cal_path = "/additional_storage/storage2/gaurav/ijcai2027_results/calibration/calibration.json"
        pipe_strided = NeuroSymSurgicalPipeline(
            device="cpu",
            fx=549.75,
            fy=549.75,
            calibration_json_path=cal_path,
            use_per_organ_q_seg=True,
            seg_stride=3,
        )
        self.assertEqual(pipe_strided.shield.fx, 549.75)
        self.assertIsNotNone(pipe_strided.per_organ_q_seg)
        calls = {"n": 0}
        orig_seg = pipe_strided.segmenter.segment

        def wrapped_seg(img):
            calls["n"] += 1
            return orig_seg(img)

        pipe_strided.segmenter.segment = wrapped_seg
        frame = np.random.default_rng(9).integers(40, 220, size=(480, 640, 3), dtype=np.uint8)
        for i in range(4):
            pipe_strided.step(frame, tool_tip_px=(320.0, 240.0), now_s=i * 0.03)
        self.assertEqual(calls["n"], 2)  # frames 1 and 4 only
        pipe_strided.close()

        pipe_async = NeuroSymSurgicalPipeline(device="cpu", fx=549.75, fy=549.75, async_seg=True)
        for i in range(3):
            out = pipe_async.step(frame, tool_tip_px=(320.0, 240.0), now_s=i * 0.03)
            self.assertIn(out.action, ("CenterTool", "MultiOrganReframe", "PullBack", "Hold", "SafeRetreat"))
        pipe_async.close()

    def test_reframe_to_centertool_hysteresis_prevents_chatter(self):
        sh = ConformalSafetyShield(fx=381.4, fy=381.4, reframe_exit_hysteresis_px=18.0)
        # Half-width hx = (0.5 - 0.075) * (640 / 381.4) ~= 0.71316
        # Tool on right (+0.45) pulls camera right (+vx), pushing left organ anchor further left.
        # 1) Anchor near left edge (-0.63) -> CenterTool violates margin (< 0) -> MultiOrganReframe
        d1 = sh.select_action(
            (0.45, 0.0),
            0.12,
            [ProtectedAnchor3D("Gallbladder", "left", -0.63, 0.0, 0.12)],
            q_seg=0.02,
            eps_dyn=0.01,
            q_z=0.10,
        )
        self.assertEqual(d1.action, "MultiOrganReframe")

        # 2) Move anchor slightly inward (-0.59) so CenterTool margin is positive (~4.5 px) but < 18 px hysteresis -> stays MultiOrganReframe
        d2 = sh.select_action(
            (0.45, 0.0),
            0.12,
            [ProtectedAnchor3D("Gallbladder", "left", -0.59, 0.0, 0.12)],
            q_seg=0.02,
            eps_dyn=0.01,
            q_z=0.10,
        )
        self.assertEqual(d2.action, "MultiOrganReframe")

        # 3) Move anchor further inward (-0.55) so CenterTool margin (~19.8 px) exceeds 18 px hysteresis -> returns to CenterTool
        d3 = sh.select_action(
            (0.45, 0.0),
            0.12,
            [ProtectedAnchor3D("Gallbladder", "left", -0.55, 0.0, 0.12)],
            q_seg=0.02,
            eps_dyn=0.01,
            q_z=0.10,
        )
        self.assertEqual(d3.action, "CenterTool")
        self.assertGreaterEqual(d3.min_margin_px, 18.0)


if __name__ == "__main__":
    unittest.main()
