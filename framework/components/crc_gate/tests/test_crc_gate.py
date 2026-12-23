"""Tests for T12 1D CRC Gate (Both V8 & Alternate + Ablation)."""
import unittest
import numpy as np

from framework.components.crc_gate.crc_gate import (
    CRCAbstentionGate,
    CRCSample,
    VQConfidenceGate,
    run_crc_vs_vq_ablation,
)
from framework.pipeline import NeuroSymSurgicalPipeline


class TestCRCGate(unittest.TestCase):
    def test_independent_crc_calibration_and_ablation(self):
        rng = np.random.default_rng(11)
        cal, test = [], []
        for split in (cal, test):
            for _ in range(200):
                conf = float(rng.uniform(0.1, 0.99))
                iou = float(rng.uniform(0.1, 0.99))
                fn = (conf < 0.45 and rng.random() < 0.6) or (iou < 0.25 and rng.random() < 0.5)
                split.append(CRCSample(conf, iou, True, fn))

        gate = CRCAbstentionGate.calibrate(cal, delta_fn=0.05)
        self.assertGreaterEqual(gate.lambda_hat, 0.0)
        self.assertLessEqual(gate.lambda_hat, 1.0)
        self.assertTrue(gate.should_abstain(0.05, 0.9, True).abstain)
        self.assertTrue(gate.should_abstain(0.95, 0.9, False).abstain)

        vq_gate = VQConfidenceGate(conf_threshold=0.35)
        self.assertFalse(vq_gate.should_abstain(0.8, 0.8, True).abstain)

        rows = run_crc_vs_vq_ablation(cal, test)
        self.assertEqual(len(rows), 6)

        # Clip-grouped CRC calibration (Angelopoulos et al. ICLR 2024 exact clip exchangeability)
        cal_clips = [
            CRCSample(s.confidence, s.temporal_iou, s.view_clear, s.has_oar_fn, clip_id=f"c{i // 10}")
            for i, s in enumerate(cal)
        ]
        cg = CRCAbstentionGate.calibrate_clip_grouped(cal_clips, delta_fn=0.10)
        self.assertGreaterEqual(cg.lambda_hat, 0.0)
        self.assertLessEqual(cg.lambda_hat, 1.0)

    def test_framework_integration(self):
        pipe = NeuroSymSurgicalPipeline(use_crc_gate=True, crc_lambda=0.40, device="cpu")
        clear = np.random.default_rng(9).integers(30, 225, size=(240, 320, 3), dtype=np.uint8)
        out = pipe.step(clear, tool_tip_px=(160.0, 120.0), temporal_iou=0.05, now_s=0.1)
        self.assertEqual(out.status_tag, "ABSTAINED")
        pipe.close()


if __name__ == "__main__":
    unittest.main()
