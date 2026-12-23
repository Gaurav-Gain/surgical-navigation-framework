"""Tests for T16 14-Column PHI-Free Rationale Audit Logger."""
import csv
import os
import tempfile
import unittest
import numpy as np

from framework.components.audit_logger.audit_logger import AUDIT_COLUMNS, RationaleAuditLogger
from framework.pipeline import NeuroSymSurgicalPipeline


class TestAuditLogger(unittest.TestCase):
    def test_independent_14_column_schema(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "trace.csv")
            with RationaleAuditLogger(p, flush_every=1) as log:
                log.log_frame(1, "L-Hook", ["R1", "R3"], ["Gallbladder", "GI Tract"], 12.5, 0.02, 0.15, 0.35, "CERTIFIED", "CRITICAL", False, 0.33, 1.0)
            with open(p, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(list(rows[0].keys()), AUDIT_COLUMNS)
            self.assertEqual(len(AUDIT_COLUMNS), 14)

    def test_framework_integration(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "e2e_trace.csv")
            pipe = NeuroSymSurgicalPipeline(audit_csv_path=p, device="cpu")
            frame = np.random.default_rng(5).integers(40, 220, size=(240, 320, 3), dtype=np.uint8)
            for i in range(4):
                pipe.step(frame, tool_tip_px=(160.0, 120.0), now_s=float(i) * 0.05)
            pipe.close()
            with open(p, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)


if __name__ == "__main__":
    unittest.main()
