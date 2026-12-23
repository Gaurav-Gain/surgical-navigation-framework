"""Tests for T13 Clinical KG Rulebase v2 (Both V8 R1-R6 & Alternate R1-R5 + Ablation)."""
import unittest
import numpy as np

from framework.components.clinical_kg.clinical_kg_v2 import (
    ClinicalRulebaseV2,
    OrganSceneObs,
    compute_delta_d_conf,
    compute_delta_d_conf_pairwise,
    run_kg_v8_vs_alt_ablation,
)
from framework.pipeline import NeuroSymSurgicalPipeline


class TestClinicalKGV2(unittest.TestCase):
    def test_independent_rules_delta_d_conf_and_cooldown(self):
        dd = compute_delta_d_conf((0.0, 0.0), 0.12, (0.0, 0.0), 0.12, q_seg=0.02, q_z=0.15)
        self.assertGreater(dd, 0.03)  # non-zero even at principal point!

        kg_v8 = ClinicalRulebaseV2(mode="v8_R1_R6", persist_s=0.5, cooldown_s=2.0)
        obs = [
            OrganSceneObs("Gastrointestinal Tract", (0.1, 0.1), 0.12, dist_3d_m=0.03),
            OrganSceneObs("Fat", (-0.2, 0.0), 0.12, dist_3d_m=0.02),
            OrganSceneObs("Blood", (0.0, 0.0), 0.12, dist_3d_m=0.05, area_frac=0.10),
        ]
        # t=0.0: starts persistence timer -> not fired yet
        r0 = kg_v8.evaluate("L-Hook", obs, now_s=0.0)
        self.assertIn("R1", r0.active_rule_ids)
        self.assertIn("R2", r0.active_rule_ids)
        self.assertIn("R3", r0.active_rule_ids)
        self.assertIn("R6", r0.active_rule_ids)
        self.assertEqual(r0.oar_alert_tier, "NONE")
        self.assertAlmostEqual(r0.safe_border_frac, 0.10)

        # t=0.6: persistence satisfied -> CRITICAL fires
        r1 = kg_v8.evaluate("L-Hook", obs, now_s=0.6)
        self.assertEqual(r1.oar_alert_tier, "CRITICAL")

        # t=1.2: inside 2.0 s refractory cooldown -> suppressed
        r2 = kg_v8.evaluate("L-Hook", obs, now_s=1.2)
        self.assertEqual(r2.oar_alert_tier, "NONE")

        # Alternate R1-R5 does NOT fire R6 on Blood
        kg_alt = ClinicalRulebaseV2(mode="alt_R1_R5")
        ra = kg_alt.evaluate("Grasper", [OrganSceneObs("Blood", (0.0, 0.0), 0.12, 0.05, area_frac=0.12)], bypass_persistence=True)
        self.assertNotIn("R6", ra.active_rule_ids)

        # Ablation check
        ab = run_kg_v8_vs_alt_ablation([
            {"tool": "L-Hook", "organs": [OrganSceneObs("GI Tract", (0.0, 0.0), 0.12, 0.02)], "expected_alert": True},
            {"tool": "Grasper", "organs": [OrganSceneObs("Fat", (0.0, 0.0), 0.12, 0.02)], "expected_alert": False},
            {"tool": "Grasper", "organs": [OrganSceneObs("Blood", (0.0, 0.0), 0.12, 0.06, area_frac=0.15)], "expected_alert": True},
        ])
        self.assertGreater(ab["v8_R1_R6"]["r6_hemorrhage_triggers"], 0)
        self.assertEqual(ab["alt_R1_R5"]["r6_hemorrhage_triggers"], 0)

    def test_framework_integration(self):
        pipe = NeuroSymSurgicalPipeline(kg_mode="v8_R1_R6", device="cpu")
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[50:150, 50:150] = (0, 200, 50)  # Gallbladder
        out = pipe.step(frame, tool_tip_px=(100.0, 100.0), now_s=0.1)
        self.assertIn("R1", out.active_rule_ids)
        pipe.close()

    def test_pairwise_relative_depth_integration(self):
        import math
        import os

        q_seg = 0.292679
        q_z = 0.61528
        q_s = 0.5245
        q_dz_rel_m = 0.01902
        z_org = 0.12
        z_tool = 0.12
        dist_3d = 0.03

        dd_pair = compute_delta_d_conf_pairwise(z_org, z_tool, dist_3d, q_seg, q_s=q_s, q_dz_rel_m=q_dz_rel_m)
        expected_pair = math.sqrt(2.0) * q_seg * (z_org + z_tool) + q_s * dist_3d + q_dz_rel_m
        self.assertAlmostEqual(dd_pair, expected_pair, places=7)

        dd_indep = compute_delta_d_conf((0.0, 0.0), z_org, (0.0, 0.0), z_tool, q_seg=q_seg, q_z=q_z)
        self.assertLess(dd_pair, dd_indep)

        obs = [OrganSceneObs("Gastrointestinal Tract", (0.0, 0.0), z_org, dist_3d_m=dist_3d)]
        kg_indep = ClinicalRulebaseV2(mode="v8_R1_R6")
        kg_pair = ClinicalRulebaseV2(mode="v8_R1_R6")
        r_indep = kg_indep.evaluate("L-Hook", obs, tool_z_m=z_tool, q_seg=q_seg, q_z=q_z, bypass_persistence=True)
        r_pair = kg_pair.evaluate(
            "L-Hook",
            obs,
            tool_z_m=z_tool,
            q_seg=q_seg,
            q_z=q_z,
            bypass_persistence=True,
            use_pairwise_depth=True,
            q_s=q_s,
            q_dz_rel_m=q_dz_rel_m,
        )
        self.assertLess(r_pair.delta_d_conf_m, r_indep.delta_d_conf_m)
        self.assertIn("R1", r_pair.active_rule_ids)
        self.assertIn("R3", r_pair.active_rule_ids)

        cal_path = "/additional_storage/storage2/gaurav/ijcai2027_results/calibration/calibration.json"
        if os.path.isfile(cal_path):
            pipe = NeuroSymSurgicalPipeline(calibration_json_path=cal_path, device="cpu")
            self.assertTrue(pipe.use_pairwise_depth)
            self.assertAlmostEqual(pipe.q_s, 0.5245, places=6)
            self.assertAlmostEqual(pipe.q_dz_rel_m, 0.01902, places=6)
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[50:150, 50:150] = (0, 200, 50)
            out = pipe.step(frame, tool_tip_px=(100.0, 100.0), now_s=0.1)
            self.assertIn("R1", out.active_rule_ids)
            pipe.close()

            pipe_off = NeuroSymSurgicalPipeline(
                calibration_json_path=cal_path,
                use_pairwise_depth=False,
                device="cpu",
            )
            self.assertFalse(pipe_off.use_pairwise_depth)
            pipe_off.close()


if __name__ == "__main__":
    unittest.main()
