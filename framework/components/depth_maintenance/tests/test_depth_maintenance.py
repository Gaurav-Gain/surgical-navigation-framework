"""Tests for T07 Per-Anchor Metric Depth & Occlusion Maintenance."""
import unittest
import numpy as np

from framework.components.depth_maintenance.depth_maintenance import DepthMaintenance
from framework.pipeline import NeuroSymSurgicalPipeline


class TestDepthMaintenance(unittest.TestCase):
    def test_independent_intervals_occlusion_and_z_jump(self):
        dm = DepthMaintenance(beta_surg=1.0, q_z=0.15, max_z_jump_m=0.04)
        depth = np.full((240, 320), 0.12, dtype=np.float32)

        # Normal valid query
        d1 = dm.query_anchor_depth(depth, "Gallbladder", "centroid", 160.0, 120.0)
        self.assertEqual(d1.status, "VALID")
        self.assertAlmostEqual(d1.z_min_m, 0.12 * 0.85, places=4)
        self.assertAlmostEqual(d1.z_max_m, 0.12 * 1.15, places=4)

        # Occluded by tool mask -> DEGRADED_OCCLUDED forward-fill
        tool_mask = np.zeros((240, 320), dtype=np.uint8)
        tool_mask[110:130, 150:170] = 1
        d2 = dm.query_anchor_depth(depth, "Gallbladder", "centroid", 160.0, 120.0, tool_mask=tool_mask)
        self.assertEqual(d2.status, "DEGRADED_OCCLUDED")
        self.assertAlmostEqual(d2.z_m, 0.12, places=4)
        self.assertEqual(d2.stale_frames, 1)

        # Sudden non-physical Z-jump -> JUMP_FILTERED
        spike_depth = np.full((240, 320), 0.30, dtype=np.float32)
        d3 = dm.query_anchor_depth(spike_depth, "Gallbladder", "centroid", 160.0, 120.0)
        self.assertEqual(d3.status, "JUMP_FILTERED")
        self.assertAlmostEqual(d3.z_m, 0.16, places=4)

        # None depth map fallback
        d4 = dm.query_anchor_depth(None, "NewOrgan", "top", 50.0, 50.0)
        self.assertEqual(d4.status, "FALLBACK")

    def test_framework_integration(self):
        pipe = NeuroSymSurgicalPipeline(device="cpu")
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[60:140, 60:140] = (0, 200, 50)
        depth = np.full((240, 320), 0.11, dtype=np.float32)
        out = pipe.step(frame, depth_map=depth, tool_tip_px=(160.0, 120.0), now_s=0.1)
        self.assertIn(out.status_tag, ("CERTIFIED", "DEGRADED_BEST_EFFORT", "ABSTAINED"))
        pipe.close()


if __name__ == "__main__":
    unittest.main()
