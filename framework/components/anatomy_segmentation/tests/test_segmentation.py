"""Tests for T04 Anatomy Segmentation & Settings Ablation."""
import unittest
import numpy as np

from framework.components.anatomy_segmentation.segmentation import (
    AnatomySegmenter,
    SegmentationSetting,
    run_segmentation_ablation,
    verify_checkpoints,
)
from framework.pipeline import NeuroSymSurgicalPipeline


class TestAnatomySegmentation(unittest.TestCase):
    def test_independent_checkpoint_check_and_fast_segment(self):
        ckpts = verify_checkpoints()
        self.assertIn("mask2former", ckpts)
        self.assertIn("sam2_tiny", ckpts)

        seg = AnatomySegmenter(SegmentationSetting("fast", backend="synthetic_fast"), device="cpu")
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[40:120, 40:120] = (0, 200, 50)  # greenish gallbladder proxy
        preds = seg.segment(frame)
        self.assertGreaterEqual(len(preds), 1)
        self.assertEqual(preds[0].class_name, "Gallbladder")
        # Empty input edge case
        self.assertEqual(seg.segment(np.array([], dtype=np.uint8)), [])

    def test_ablation_and_framework_integration(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[50:150, 50:150] = (0, 200, 50)
        res = run_segmentation_ablation(
            [frame, frame],
            settings=[SegmentationSetting("fast_a", "synthetic_fast", 299, "fp32", 0.35)],
            device="cpu",
        )
        self.assertEqual(len(res), 1)
        self.assertGreater(res[0]["fps"], 0.0)

        pipe = NeuroSymSurgicalPipeline(device="cpu")
        out = pipe.step(frame, tool_tip_px=(160.0, 120.0), now_s=0.1)
        self.assertIn("Gallbladder", out.protected_organs)
        pipe.close()


if __name__ == "__main__":
    unittest.main()
