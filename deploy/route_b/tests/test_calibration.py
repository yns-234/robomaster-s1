"""Unit tests for route B stick-gain calibration and the arm gate.

Run from project root with the sim venv:
    & .venv-sim/Scripts/python.exe -m unittest discover -s deploy_route_b/tests -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROUTE_B = os.path.dirname(_HERE)
if _ROUTE_B not in sys.path:
    sys.path.insert(0, _ROUTE_B)

from pc_adapter.bridge import (  # noqa: E402
    BridgeLimits,
    HALCommand,
    SBusBridge,
    hal_to_channels,
)
from pc_adapter.calibration import (  # noqa: E402
    SpeedTierGain,
    StickCalibration,
    uncalibrated_template,
)
from pc_adapter.sbus_protocol import SBUS_CHANNEL_CENTER  # noqa: E402


def _good_calibration() -> StickCalibration:
    slow = SpeedTierGain(0.35, 0.30, 1.20, 1.50, 1.50)
    mid = SpeedTierGain(0.70, 0.60, 2.40, 3.00, 3.00)
    fast = SpeedTierGain(1.20, 1.00, 4.00, 3.00, 3.00)
    return StickCalibration(tiers=(slow, mid, fast), measured_on="2026-12-22 bench",
                            measured_by="test", notes="synthetic values for unit tests")


class TestCalibrationObject(unittest.TestCase):
    def test_template_is_not_calibrated(self):
        cal = uncalibrated_template()
        self.assertFalse(cal.calibrated)
        self.assertTrue(cal.problems())

    def test_good_calibration_is_calibrated(self):
        cal = _good_calibration()
        self.assertTrue(cal.calibrated)
        self.assertEqual(cal.problems(), [])

    def test_missing_measured_on_is_not_calibrated(self):
        cal = _good_calibration()
        cal2 = StickCalibration(tiers=cal.tiers, measured_on="")
        self.assertFalse(cal2.calibrated)

    def test_zero_gain_is_rejected(self):
        bad = SpeedTierGain(0.0, 0.3, 1.0, 1.0, 1.0)
        cal = StickCalibration(tiers=(bad, bad, bad), measured_on="2026-12-22")
        self.assertFalse(cal.calibrated)

    def test_tier_clamped(self):
        cal = _good_calibration()
        self.assertEqual(cal.tier(-5).vx_m_s, cal.tiers[0].vx_m_s)
        self.assertEqual(cal.tier(9).vx_m_s, cal.tiers[2].vx_m_s)

    def test_save_load_roundtrip(self):
        cal = _good_calibration()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "cal.json")
            cal.save(p)
            back = StickCalibration.load(p)
        self.assertTrue(back.calibrated)
        self.assertAlmostEqual(back.tiers[1].vx_m_s, cal.tiers[1].vx_m_s)


class TestMappingWithCalibration(unittest.TestCase):
    def setUp(self):
        self.limits = BridgeLimits()
        self.cal = _good_calibration()

    def test_placeholder_mode_unchanged(self):
        """No calibration -> historical mapping (full deflection == envelope)."""
        ch = hal_to_channels(HALCommand(vx=self.limits.vx_max), self.limits, enabled=True)
        self.assertEqual(ch[1], SBUS_CHANNEL_CENTER + self.limits.stick_half)

    def test_calibrated_deflection_is_smaller_for_larger_gain(self):
        """0.2 m/s on a 0.7 m/s tier must not be full deflection."""
        cmd = HALCommand(vx=0.20)
        ch = hal_to_channels(cmd, self.limits, enabled=True, speed_level=1,
                             calibration=self.cal)
        expected = round(0.20 / 0.70 * self.limits.stick_half)
        self.assertEqual(ch[1], SBUS_CHANNEL_CENTER + expected)
        self.assertLess(ch[1], SBUS_CHANNEL_CENTER + self.limits.stick_half)

    def test_calibrated_clamps_to_envelope_then_converts(self):
        """A huge command is clamped to the safety envelope FIRST, then converted.

        With a 0.70 m/s tier and a 0.20 m/s envelope the stick must sit at 0.20/0.70 of
        full deflection: the envelope limits the physical speed, not the stick.
        """
        cmd = HALCommand(vx=99.0)
        ch = hal_to_channels(cmd, self.limits, enabled=True, speed_level=1,
                             calibration=self.cal)
        expected = round(self.limits.vx_max / 0.70 * self.limits.stick_half)
        self.assertEqual(ch[1], SBUS_CHANNEL_CENTER + expected)
        self.assertLessEqual(ch[1], SBUS_CHANNEL_CENTER + self.limits.stick_half)

    def test_calibrated_never_exceeds_full_deflection(self):
        """Even if the gain is tiny, the stick must stay inside the endpoints."""
        weak = SpeedTierGain(0.05, 0.05, 0.05, 0.05, 0.05)
        cal = StickCalibration(tiers=(weak, weak, weak), measured_on="2026-12-22 bench")
        ch = hal_to_channels(HALCommand(vx=0.20), self.limits, enabled=True,
                             speed_level=1, calibration=cal)
        self.assertEqual(ch[1], SBUS_CHANNEL_CENTER + self.limits.stick_half)

    def test_uncalibrated_object_falls_back_to_placeholder(self):
        ch = hal_to_channels(HALCommand(vx=self.limits.vx_max), self.limits, enabled=True,
                             calibration=uncalibrated_template())
        self.assertEqual(ch[1], SBUS_CHANNEL_CENTER + self.limits.stick_half)


class TestBridgeGate(unittest.TestCase):
    def test_ready_false_without_calibration(self):
        br = SBusBridge(BridgeLimits())
        ok, reasons = br.ready()
        self.assertFalse(ok)
        self.assertTrue(reasons)

    def test_ready_true_with_good_calibration(self):
        br = SBusBridge(BridgeLimits(), calibration=_good_calibration())
        ok, reasons = br.ready()
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

    def test_strict_arm_refuses_uncalibrated(self):
        br = SBusBridge(BridgeLimits(), calibration=uncalibrated_template())
        self.assertFalse(br.arm(require_calibrated=True))
        self.assertFalse(br.enabled)

    def test_strict_arm_allows_calibrated(self):
        br = SBusBridge(BridgeLimits(), calibration=_good_calibration())
        self.assertTrue(br.arm(require_calibrated=True))
        self.assertTrue(br.enabled)

    def test_default_arm_keeps_historical_behaviour(self):
        br = SBusBridge(BridgeLimits())
        self.assertTrue(br.arm())
        self.assertTrue(br.enabled)

    def test_status_reports_calibrated_flag(self):
        br = SBusBridge(BridgeLimits(), calibration=uncalibrated_template())
        br.arm()
        br.update(HALCommand(vx=0.1), now_ms=0)
        _frame, status = br.poll(now_ms=20)
        self.assertFalse(status["calibrated"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
