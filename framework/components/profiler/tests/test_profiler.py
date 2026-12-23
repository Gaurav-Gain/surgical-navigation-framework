"""Tests for T01 Profiler: (i) independent, (ii) framework integration, (iii) E2E pipeline."""
import os
import tempfile
import time
import unittest
import numpy as np

from framework.components.profiler.profiler import ComponentProfiler
from framework.pipeline import NeuroSymSurgicalPipeline


class TestProfiler(unittest.TestCase):
    def test_independent_latency_and_step_response(self):
        p = ComponentProfiler(cuda_sync=False)
        for _ in range(10):
            with p.stage("dummy"):
                time.sleep(0.0005)
        st = p.stage_summary("dummy")
        self.assertEqual(st.count, 10)
        self.assertGreater(st.p50_ms, 0.0)
        self.assertGreaterEqual(st.p99_ms, st.p95_ms)
        rt = p.measure_step_response_ms([0.0, 0.3, 0.7, 0.92, 1.0], target_value=1.0, dt_ms=40.0)
        self.assertAlmostEqual(rt, 120.0)
        # Edge cases
        self.assertEqual(p.stage_summary("missing").count, 0)
        with self.assertRaises(ValueError):
            p.record_stage_ms("bad", -1.0)
        with tempfile.TemporaryDirectory() as td:
            jp = p.export_json(os.path.join(td, "p.json"))
            cp = p.export_csv(os.path.join(td, "p.csv"))
            self.assertTrue(os.path.isfile(jp) and os.path.isfile(cp))

    def test_integration_and_e2e_pipeline(self):
        pipe = NeuroSymSurgicalPipeline(device="cpu")
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        for i in range(3):
            pipe.step(frame, tool_tip_px=(160.0 + i, 120.0), now_s=float(i) * 0.05)
        summ = pipe.profiler.summary()
        self.assertIn("view_quality", summ["stages"])
        self.assertIn("safety_shield", summ["stages"])
        self.assertGreater(summ["end_to_end"]["count"], 0)
        self.assertGreater(pipe.profiler.total_pipeline_latency_s(95.0), 0.0)
        pipe.close()


if __name__ == "__main__":
    unittest.main()
