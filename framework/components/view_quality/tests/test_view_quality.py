"""Tests for T08 OpenCV View-Quality Gate (<1 ms CPU)."""
import unittest
import numpy as np

from framework.components.view_quality.view_quality import ViewQualityGate
from framework.pipeline import NeuroSymSurgicalPipeline


class TestViewQuality(unittest.TestCase):
    def test_independent_clear_smoke_contaminated(self):
        vq = ViewQualityGate(contam_persist_frames=2)

        # Clear high-frequency structured frame (checkerboard + organ contrast)
        clear = np.full((480, 640, 3), 50, dtype=np.uint8)
        clear[60:220, 80:300] = (90, 180, 140)
        clear[240:420, 320:560] = (180, 140, 90)
        clear[::8, :] = 220
        clear[:, ::8] = 35
        r_clear = vq.evaluate(clear)
        self.assertEqual(r_clear.state, "CLEAR")
        self.assertTrue(r_clear.is_clear)
        self.assertLess(r_clear.latency_ms, 10.0)

        # Smoke hazy low-contrast smooth frame
        smoke = np.full((480, 640, 3), 150, dtype=np.uint8)
        smoke[::2, ::2] = 160
        r_smoke = vq.evaluate(smoke)
        self.assertIn(r_smoke.state, ("SMOKE", "CONTAMINATED"))
        self.assertFalse(r_smoke.is_clear)

        # Blood-washed contaminated frame (2 frames for persistence)
        blood = np.zeros((480, 640, 3), dtype=np.uint8)
        blood[:, :, 2] = 200  # heavy red channel
        vq.evaluate(blood)
        r_contam = vq.evaluate(blood)
        self.assertEqual(r_contam.state, "CONTAMINATED")

        # Empty frame edge case
        r_empty = vq.evaluate(np.array([], dtype=np.uint8))
        self.assertEqual(r_empty.state, "CONTAMINATED")

    def test_physics_haze_and_adaptive_baseline(self):
        # 1. Physics-based haze cue catches elevated dark channel + low saturation
        #    even when focus_score > 35 and contrast_score > 0.30.
        vq_phys = ViewQualityGate(enable_adaptive_baseline=False)
        hazy = np.full((480, 640, 3), (120, 125, 130), dtype=np.uint8)
        hazy[::8, :] = (205, 208, 212)  # sharp edges -> high focus and contrast
        hazy[:, ::8] = (75, 78, 82)
        r_hazy = vq_phys.evaluate(hazy)
        self.assertGreater(r_hazy.focus_score, 35.0)
        self.assertGreater(r_hazy.contrast_score, 0.30)
        self.assertGreaterEqual(r_hazy.haze_score, 0.20)
        self.assertEqual(r_hazy.state, "SMOKE")
        self.assertFalse(r_hazy.is_clear)

        # 2. Adaptive per-session baseline catches moderate smoke below absolute 0.20 threshold
        vq_adapt = ViewQualityGate(enable_adaptive_baseline=True, baseline_warmup_frames=5)
        clear_warm = np.full((480, 640, 3), (20, 120, 150), dtype=np.uint8)
        clear_warm[80:280, 100:400] = (30, 175, 210)
        clear_warm[::8, :] = (10, 65, 95)
        clear_warm[:, ::8] = (40, 195, 235)
        for _ in range(6):
            rc = vq_adapt.evaluate(clear_warm)
            self.assertEqual(rc.state, "CLEAR")
            self.assertFalse(rc.adaptive_triggered)

        # Moderate smoke veil: lifts dark channel & lowers saturation, stays < 0.20 haze
        mod_smoke = np.clip(clear_warm.astype(np.float32) * 0.70 + 52.0, 0, 255).astype(np.uint8)
        rs = vq_adapt.evaluate(mod_smoke)
        self.assertLess(rs.haze_score, 0.20)
        self.assertGreater(rs.focus_score, 35.0)
        self.assertGreater(rs.contrast_score, 0.30)
        self.assertEqual(rs.state, "SMOKE")
        self.assertTrue(rs.adaptive_triggered)

        # reset() clears the adaptive baseline
        vq_adapt.reset()
        self.assertEqual(vq_adapt._clear_frames_seen, 0)
        self.assertIsNone(vq_adapt._baseline_focus)
        self.assertIsNone(vq_adapt._baseline_haze)
        self.assertIsNone(vq_adapt._baseline_sat)

    def test_half_blocked_local_blur_contamination(self):
        vq = ViewQualityGate(contam_persist_frames=1, enable_adaptive_baseline=False)
        # Sharp edges in top-left quadrant, medium-brown out-of-focus occlusion covering >=50%
        frame = np.full((480, 640, 3), (55, 65, 95), dtype=np.uint8)
        frame[:200, :300] = (90, 140, 180)
        frame[:200:8, :300] = (230, 230, 230)
        frame[:200, :300:8] = (25, 25, 25)
        r = vq.evaluate(frame)
        self.assertGreater(r.focus_score, 35.0)
        self.assertGreaterEqual(r.blurred_tile_frac, 0.50)
        self.assertEqual(r.state, "CONTAMINATED")
        self.assertFalse(r.is_clear)

    def test_circular_black_border_generalization(self):
        vq = ViewQualityGate(contam_persist_frames=1, enable_adaptive_baseline=False)
        h, w = 480, 640
        yy, xx = np.ogrid[:h, :w]
        circle = ((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2) <= (220.0 ** 2)

        # 1. Clear textured surgical-like frame with large circular black border (~50% black area)
        clear = np.zeros((h, w, 3), dtype=np.uint8)
        interior = np.full((h, w, 3), (45, 95, 165), dtype=np.uint8)
        interior[100:260, 180:360] = (60, 145, 200)
        interior[::8, :] = (25, 55, 110)
        interior[:, ::8] = (75, 165, 220)
        clear[circle] = interior[circle]
        rc = vq.evaluate(clear)
        self.assertEqual(rc.state, "CLEAR")
        self.assertTrue(rc.is_clear)
        self.assertLess(rc.contamination_score, 0.10)

        # 2. Smoky frame inside circular black border (high haze >= 0.20, sharp edges)
        smoky = np.zeros((h, w, 3), dtype=np.uint8)
        haze_int = np.full((h, w, 3), (145, 150, 155), dtype=np.uint8)
        haze_int[::8, :] = (195, 198, 202)
        haze_int[:, ::8] = (105, 108, 112)
        smoky[circle] = haze_int[circle]
        rs = vq.evaluate(smoky)
        self.assertEqual(rs.state, "SMOKE")
        self.assertFalse(rs.is_clear)

        # 3. Complete blackout lens (lit_frac < 0.25) must still trigger CONTAMINATED
        dark = np.full((h, w, 3), 5, dtype=np.uint8)
        rd = vq.evaluate(dark)
        self.assertEqual(rd.state, "CONTAMINATED")
        self.assertFalse(rd.is_clear)

    def test_local_plume_smoke_detection(self):
        vq = ViewQualityGate(
            enable_adaptive_baseline=True,
            baseline_warmup_frames=5,
            enable_local_plume_smoke=True,
        )
        clear_warm = np.full((480, 640, 3), (20, 120, 150), dtype=np.uint8)
        clear_warm[80:280, 100:400] = (30, 175, 210)
        clear_warm[::8, :] = (10, 65, 95)
        clear_warm[:, ::8] = (40, 195, 235)
        for _ in range(6):
            rc = vq.evaluate(clear_warm)
            self.assertEqual(rc.state, "CLEAR")

        # Localized cautery smoke plume in ~35% of the frame (bottom-right region)
        # Global haze stays < 0.20 and global focus stays > 35, while tile_haze_p75 jumps.
        plume = clear_warm.copy()
        plume[210:, 260:] = np.clip(plume[210:, 260:].astype(np.float32) * 0.35 + 140.0, 0, 255).astype(np.uint8)
        rs = vq.evaluate(plume)
        self.assertLess(rs.haze_score, 0.20)
        self.assertGreater(rs.focus_score, 35.0)
        self.assertGreater(rs.tile_haze_p75, 0.15)
        self.assertEqual(rs.state, "SMOKE")
        self.assertFalse(rs.is_clear)
        self.assertTrue(rs.adaptive_triggered)

        vq.reset()
        self.assertIsNone(vq._baseline_contrast)
        self.assertIsNone(vq._baseline_tile_haze_p75)
        self.assertIsNone(vq._baseline_tile_sat_p25)

    def test_framework_integration_abstains_on_smoke(self):
        pipe = NeuroSymSurgicalPipeline(device="cpu")
        smoke = np.full((240, 320, 3), 155, dtype=np.uint8)
        out = pipe.step(smoke, tool_tip_px=(160.0, 120.0), now_s=0.1)
        self.assertEqual(out.status_tag, "ABSTAINED")
        self.assertEqual(out.action, "Hold")
        pipe.close()


if __name__ == "__main__":
    unittest.main()
