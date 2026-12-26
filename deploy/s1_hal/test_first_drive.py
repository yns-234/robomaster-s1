"""Pure-CPU loopback tests for the RealFirstDriveProfile envelope.

Uses MockRealHAL (NO robot, NO MuJoCo, NO GPU). Verifies:
  * out-of-range chassis commands are clamped to the first-drive envelope;
  * gimbal rate / absolute targets are clamped;
  * e-stop still latches and re-arm is required;
  * a disarmed HAL zeroes every command;
  * DJI up-positive -> canonical down-positive sign conversion.

Run with the sim venv:
    $env:CUDA_VISIBLE_DEVICES=""
    & .venv-sim/Scripts/python.exe -m unittest deploy.s1_hal.test_first_drive -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve()
_DEPLOY = _HERE.parent.parent
_REPO = _DEPLOY.parent
for p in (str(_DEPLOY), str(_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from s1_hal import (  # noqa: E402
    ChassisCommand, GimbalCommand, HALCommand, MockRealHAL,
    RealFirstDriveProfile, dji_up_positive_to_canonical,
)

DEG = math.pi / 180.0
EPS = 1e-3


def _make_hal() -> MockRealHAL:
    profile = RealFirstDriveProfile.official_first_drive()
    return MockRealHAL(
        mode="loopback",
        chassis_limits=profile.chassis,
        gimbal_limits=profile.gimbal,
        telemetry_latency_s=0.0,
    )


class TestFirstDriveEnvelope(unittest.TestCase):
    def test_chassis_command_clamped(self):
        hal = _make_hal()
        hal.connect()
        hal.arm()
        # Command well outside the first-drive envelope.
        cmd = HALCommand(chassis=ChassisCommand(vx=3.0, vy=2.0, wz=3.0))
        for _ in range(15):
            st = hal.step(cmd)
        self.assertLessEqual(abs(st.vbx_m_s), 1.0 + EPS)
        self.assertLessEqual(abs(st.vby_m_s), 1.0 + EPS)
        self.assertLessEqual(abs(st.wbz_rad_s), 120.0 * DEG + EPS)
        hal.disconnect()

    def test_gimbal_rate_clamped(self):
        hal = _make_hal()
        hal.connect()
        hal.arm()
        cmd = HALCommand(gimbal=GimbalCommand(
            use_rate=True,
            yaw_rate_rad_s=300.0 * DEG,
            pitch_rate_rad_s=-300.0 * DEG,
        ))
        for _ in range(15):
            st = hal.step(cmd)
        self.assertLessEqual(abs(st.gimbal_yaw_rate_rad_s), 120.0 * DEG + EPS)
        self.assertLessEqual(abs(st.gimbal_pitch_rate_rad_s), 120.0 * DEG + EPS)
        hal.disconnect()

    def test_gimbal_position_clamped(self):
        hal = _make_hal()
        hal.connect()
        hal.arm()
        # yaw 300 deg, pitch +40 deg (down) -> must be clamped to ±250 / down 20.
        cmd = HALCommand(gimbal=GimbalCommand(
            yaw_rad=300.0 * DEG, pitch_rad=40.0 * DEG,
        ))
        for _ in range(25):
            st = hal.step(cmd)
        self.assertLessEqual(abs(st.gimbal_yaw_rad), 250.0 * DEG + EPS)
        self.assertGreaterEqual(st.gimbal_pitch_rad, -35.0 * DEG - EPS)
        self.assertLessEqual(st.gimbal_pitch_rad, 20.0 * DEG + EPS)
        hal.disconnect()

    def test_estop_latches_and_rearm_required(self):
        hal = _make_hal()
        hal.connect()
        hal.arm()
        hal.step(HALCommand(chassis=ChassisCommand(vx=0.3)))
        hal.estop("test_estop")
        # Estop zeroes the command; residual velocity is the first-order lag
        # decaying to zero over subsequent ticks (not a command).
        st = None
        for _ in range(12):
            st = hal.step(HALCommand(chassis=ChassisCommand(vx=0.5)))
        self.assertTrue(hal.safety_status().estop_latched)
        self.assertLessEqual(abs(st.vbx_m_s), 0.01)
        # arm() is refused while latched.
        ok, _ = hal.arm()
        self.assertFalse(ok)
        # clear stays disarmed; explicit re-arm required.
        hal.clear_estop()
        self.assertFalse(hal.safety_status().armed)
        ok2, _ = hal.arm()
        self.assertTrue(ok2)
        hal.disconnect()

    def test_disarmed_zeroes_command(self):
        hal = _make_hal()
        hal.connect()
        # Fresh HAL is disarmed: command must be zeroed.
        st = hal.step(HALCommand(
            chassis=ChassisCommand(vx=0.5, vy=0.4, wz=0.5),
            gimbal=GimbalCommand(use_rate=True, yaw_rate_rad_s=1.0, pitch_rate_rad_s=-1.0),
        ))
        self.assertEqual(st.vbx_m_s, 0.0)
        self.assertEqual(st.vby_m_s, 0.0)
        self.assertEqual(st.wbz_rad_s, 0.0)
        self.assertEqual(st.gimbal_yaw_rate_rad_s, 0.0)
        self.assertEqual(st.gimbal_pitch_rate_rad_s, 0.0)
        hal.disconnect()

    def test_dji_sign_conversion(self):
        # DJI up+ -> HAL down+ : negate.
        self.assertAlmostEqual(dji_up_positive_to_canonical(20.0), -20.0)
        self.assertAlmostEqual(dji_up_positive_to_canonical(-35.0), 35.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
