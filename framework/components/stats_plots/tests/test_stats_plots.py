"""Tests for T24 Statistical Tests & Publication Plots (Both V8 & Alternate)."""
import os
import tempfile
import unittest

from framework.components.stats_plots.stats_plots import (
    cliffs_delta,
    holm_bonferroni_wilcoxon,
    plot_latency_vs_safety_pareto,
    plot_violation_vs_alpha,
    plot_violation_vs_certified_pareto,
)


class TestStatsPlots(unittest.TestCase):
    def test_independent_wilcoxon_cliffs_and_plots(self):
        ours = [1.0, 1.2, 0.8, 1.1, 0.9, 1.0, 1.3, 0.7, 1.1, 0.9]
        b1 = [14.0, 15.2, 13.5, 16.1, 14.8, 15.0, 14.2, 13.9, 15.5, 14.6]
        b3a = [5.0, 5.5, 4.8, 6.1, 5.2, 5.4, 5.1, 4.9, 5.6, 5.3]

        d, mag = cliffs_delta(ours, b1)
        self.assertEqual(d, -1.0)
        self.assertEqual(mag, "large")

        res = holm_bonferroni_wilcoxon(ours, {"B1": b1, "B3a": b3a}, alternative="less")
        self.assertEqual(len(res), 2)
        self.assertTrue(all(r["significant_005"] for r in res))

        with tempfile.TemporaryDirectory() as td:
            p1 = plot_violation_vs_alpha([0.05, 0.10, 0.15], [3.5, 7.2, 11.1], [2.0, 5.5, 9.0], [5.0, 9.0, 13.0], os.path.join(td, "a.png"))
            p2 = plot_violation_vs_certified_pareto(
                [
                    {"method": "B1", "certified_pct": 0.0, "violation_pct": 80.6},
                    {"method": "B2", "certified_pct": 0.0, "violation_pct": 79.87},
                    {"method": "B3a", "certified_pct": 97.0, "violation_pct": 1.27},
                    {"method": "B3b", "certified_pct": 85.73, "violation_pct": 1.2},
                    {"method": "EXT-1a", "certified_pct": 100.0, "violation_pct": 28.53},
                    {"method": "EXT-1b", "certified_pct": 93.33, "violation_pct": 2.07},
                    {"method": "Ours", "certified_pct": 95.67, "violation_pct": 1.13},
                ],
                os.path.join(td, "b.png"),
            )
            p3 = plot_latency_vs_safety_pareto(
                [
                    {"label": "Uncal(dt=15ms)", "latency_ms": 15.0, "violation_pct": 4.0},
                    {"label": "Uncal(dt=160ms)", "latency_ms": 160.0, "violation_pct": 4.0},
                    {"label": "Ours(dt=15ms)", "latency_ms": 15.0, "violation_pct": 1.0},
                    {"label": "Ours(dt=160ms)", "latency_ms": 160.0, "violation_pct": 0.0},
                ],
                os.path.join(td, "c.png"),
            )
            self.assertTrue(os.path.isfile(p1) and os.path.isfile(p2) and os.path.isfile(p3))
            self.assertGreater(os.path.getsize(p2), 5000)
            self.assertGreater(os.path.getsize(p3), 5000)


if __name__ == "__main__":
    unittest.main()
