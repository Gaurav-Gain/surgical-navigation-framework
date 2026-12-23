"""Tests for T06 Sticky Interior-Tracking Organ Anchors & Naive Ablation."""
import unittest
import numpy as np

from framework.components.organ_anchors.organ_anchors import (
    StickyOrganAnchorExtractor,
    extract_naive_border_dropping_anchors,
)
from framework.pipeline import NeuroSymSurgicalPipeline


class TestOrganAnchors(unittest.TestCase):
    def test_independent_never_drop_oar_and_hysteresis_oversized_bg(self):
        ext = StickyOrganAnchorExtractor()
        # OAR touching left border (u=0): MUST NEVER drop any anchor
        oar_mask = np.zeros((480, 640), dtype=np.uint8)
        oar_mask[100:200, 0:80] = 1
        oa_oar = ext.extract("Gastrointestinal Tract", oar_mask)
        self.assertIsNotNone(oa_oar)
        self.assertEqual(len(oa_oar.active_anchors), 5)

        # Compare against naive border-dropping baseline (drops left anchor!)
        naive = extract_naive_border_dropping_anchors("Gastrointestinal Tract", oar_mask)
        self.assertLess(len(naive.active_anchors), 5)

        # Oversized Liver (>50% width) touching left border: excludes left extremum at <=2px,
        # stays excluded at 4px (hysteresis), re-includes at >6px, never drops centroid!
        liver1 = np.zeros((480, 640), dtype=np.uint8)
        liver1[50:350, 1:420] = 1
        res1 = ext.extract("Liver", liver1)
        self.assertTrue(res1.is_oversized_bg)
        self.assertTrue(any(a.anchor_id == "left" and a.border_excluded for a in res1.anchors))
        self.assertTrue(any(a.anchor_id == "centroid" and not a.border_excluded for a in res1.anchors))

        liver2 = np.zeros((480, 640), dtype=np.uint8)
        liver2[50:350, 4:420] = 1
        res2 = ext.extract("Liver", liver2)
        self.assertTrue(any(a.anchor_id == "left" and a.border_excluded for a in res2.anchors))

        liver3 = np.zeros((480, 640), dtype=np.uint8)
        liver3[50:350, 10:420] = 1
        res3 = ext.extract("Liver", liver3)
        self.assertTrue(any(a.anchor_id == "left" and not a.border_excluded for a in res3.anchors))

        # Empty mask edge case
        self.assertIsNone(ext.extract("Liver", np.zeros((10, 10), dtype=np.uint8)))

    def test_framework_integration(self):
        pipe = NeuroSymSurgicalPipeline(device="cpu")
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[40:120, 0:60] = (0, 200, 50)  # border-touching gallbladder
        out = pipe.step(frame, tool_tip_px=(160.0, 120.0), now_s=0.1)
        self.assertIn("Gallbladder", out.protected_organs)
        pipe.close()


if __name__ == "__main__":
    unittest.main()
