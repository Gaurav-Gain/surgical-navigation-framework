"""Tests for T02 & T03 Robot Telemetry & Organ-Proximity Critical Halt."""
import json
import socket
import unittest

from framework.components.robot_telemetry_safety.telemetry_safety import (
    build_dashboard_telemetry_packet,
    dispatch_dual_robot_halt,
    evaluate_critical_halt,
)


class TestRobotTelemetrySafety(unittest.TestCase):
    def test_independent_t02_packet_and_t03_halt(self):
        pkt = build_dashboard_telemetry_packet(False, 6.2, 0.41, "CHASING", "ok")
        self.assertIn("rcm_deviation_mm", pkt)
        self.assertIn("tracking_state", pkt)
        self.assertEqual(pkt["tracking_state"], "CHASING")
        # Invalid state safely defaults to IDLE
        pkt_bad = build_dashboard_telemetry_packet(False, 5.0, 0.2, "GARBAGE", "ok")
        self.assertEqual(pkt_bad["tracking_state"], "IDLE")

        # T03 organ proximity < 0.04 m halts BOTH R2 and R1
        dec = evaluate_critical_halt(dist_3d_m=0.032, rcm_error_mm=0.5)
        self.assertTrue(dec.should_halt_r2)
        self.assertTrue(dec.should_stop_r1)
        self.assertEqual(dec.tracking_state, "HALTED")

        # RCM violation halts R2
        dec_rcm = evaluate_critical_halt(dist_3d_m=0.10, rcm_error_mm=8.5)
        self.assertTrue(dec_rcm.should_halt_r2)
        self.assertFalse(dec_rcm.should_stop_r1)

        # Safe case
        dec_ok = evaluate_critical_halt(dist_3d_m=0.08, rcm_error_mm=0.4)
        self.assertFalse(dec_ok.should_halt_r2)
        self.assertFalse(dec_ok.should_stop_r1)

    def test_integration_udp_loopback_dual_halt(self):
        # Bind ephemeral loopback sockets to verify STOP_ROBOT (R1) + UDP 5008 JSON (dashboard)
        r1_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        dash_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        r1_sock.bind(("127.0.0.1", 0))
        dash_sock.bind(("127.0.0.1", 0))
        r1_sock.settimeout(1.0)
        dash_sock.settimeout(1.0)
        r2_halted = {"called": False}
        try:
            dispatch_dual_robot_halt(
                r2_stop_fn=lambda: r2_halted.__setitem__("called", True),
                r1_port=r1_sock.getsockname()[1],
                dash_port=dash_sock.getsockname()[1],
                dist_cm=3.1,
                rcm_deviation_mm=0.62,
            )
            self.assertTrue(r2_halted["called"])
            r1_msg, _ = r1_sock.recvfrom(1024)
            self.assertEqual(r1_msg, b"STOP_ROBOT")
            dash_raw, _ = dash_sock.recvfrom(4096)
            dash_json = json.loads(dash_raw.decode("utf-8"))
            self.assertEqual(dash_json["tracking_state"], "HALTED")
            self.assertAlmostEqual(dash_json["rcm_deviation_mm"], 0.62, places=2)
        finally:
            r1_sock.close()
            dash_sock.close()


if __name__ == "__main__":
    unittest.main()
