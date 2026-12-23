"""Tests for T05 Tool Tracking (Both Alternate TipTracker KF & V8 YOLO+KF + Ablation)."""
import unittest
import numpy as np

from framework.components.tool_tracking.tool_tracker import (
    AlternateTipTracker,
    V8YOLOToolTracker,
    run_tool_tracker_ablation,
)
from framework.pipeline import NeuroSymSurgicalPipeline


class TestToolTracking(unittest.TestCase):
    def test_independent_alt_and_v8_and_ablation(self):
        gt = [(100.0 + 3.0 * i, 120.0 + 1.5 * i) for i in range(30)]
        rng = np.random.default_rng(0)
        noisy = [None if i in (8, 9, 20) else (x + rng.normal(0, 2.0), y + rng.normal(0, 2.0)) for i, (x, y) in enumerate(gt)]

        ab = run_tool_tracker_ablation(gt, noisy)
        self.assertIn("alternate_tiptracker_kf", ab)
        self.assertIn("v8_yolo_multitrack_kf", ab)
        self.assertEqual(ab["alternate_tiptracker_kf"]["dropout_recovery_pct"], 100.0)
        # V8 multi-track Kalman must also propagate through brief occlusion dropouts
        self.assertGreaterEqual(ab["v8_yolo_multitrack_kf"]["dropout_recovery_pct"], 95.0)

        # Edge case: uninitialized None returns None
        alt = AlternateTipTracker()
        self.assertIsNone(alt.update_from_point(None))

        # V8 multi-tool tracking (default: tip_mode="distal", filter_mode="ema", ema_alpha=0.25)
        v8 = V8YOLOToolTracker(weights_path="__none__")
        self.assertEqual(v8.tip_mode, "distal")
        self.assertEqual(v8.filter_mode, "ema")
        self.assertEqual(v8.ema_alpha, 0.25)
        st = v8.update_from_detections([
            {"bbox": (10, 10, 120, 140), "tool_class": "L-Hook", "confidence": 0.9},
            {"bbox": (450, 200, 620, 420), "tool_class": "Grasper", "confidence": 0.85},
        ])
        self.assertEqual(len(st), 2)
        # Default tip_mode="distal" uses corner closest to image center
        self.assertEqual(V8YOLOToolTracker.bbox_to_tip((10, 10, 120, 140), (640, 480)), (120.0, 140.0))
        self.assertEqual(V8YOLOToolTracker.bbox_to_tip((450, 200, 620, 420), (640, 480)), (450.0, 200.0))
        self.assertEqual(V8YOLOToolTracker.bbox_to_tip((10, 10, 120, 140), (640, 480), mode="centroid"), (65.0, 75.0))
        self.assertAlmostEqual(st[0].tip_xy[0], 120.0, delta=10.0)
        self.assertAlmostEqual(st[0].tip_xy[1], 140.0, delta=10.0)

    def test_framework_integration(self):
        pipe = NeuroSymSurgicalPipeline(device="cpu")
        frame = np.full((240, 320, 3), 100, dtype=np.uint8)
        out1 = pipe.step(frame, tool_tip_px=(150.0, 110.0), now_s=0.1)
        out2 = pipe.step(frame, tool_tip_px=None, now_s=0.15)  # Kalman predicts through dropout
        self.assertEqual(out1.frame_id, 1)
        self.assertEqual(out2.frame_id, 2)
        pipe.close()


if __name__ == "__main__":
    unittest.main()
