"""Pure-CPU unit tests for route B SBus encoding, mapping, clamping, failsafe.

Run from project root with the sim venv:
    $env:CUDA_VISIBLE_DEVICES=""
    & .venv-sim/Scripts/python.exe -m unittest discover -s deploy_route_b/tests -v

No hardware, no MuJoCo, no GPU.
"""

from __future__ import annotations

import os
import sys
import unittest

# Make the deploy_route_b package importable regardless of CWD.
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
from pc_adapter.sbus_protocol import (  # noqa: E402
    SBUS_CHANNEL_CENTER,
    SBUS_CHANNEL_MAX,
    SBUS_FRAME_LEN,
    clip_channel,
    decode_channels,
    decode_flags,
    encode_channels,
)


class TestSBusProtocol(unittest.TestCase):
    def test_frame_length_and_header_footer(self):
        frame = encode_channels([1024] * 16)
        self.assertEqual(len(frame), SBUS_FRAME_LEN)
        self.assertEqual(frame[0], 0x0F)
        self.assertEqual(frame[-1], 0x00)

    def test_center_roundtrip(self):
        frame = encode_channels([SBUS_CHANNEL_CENTER] * 16)
        self.assertEqual(decode_channels(frame), [SBUS_CHANNEL_CENTER] * 16)

    def test_packing_roundtrip_random(self):
        rng = [((i * 137) % 2048) for i in range(16)]
        frame = encode_channels(rng)
        self.assertEqual(decode_channels(frame), rng)

    def test_clip_channel(self):
        self.assertEqual(clip_channel(-50), 0)
        self.assertEqual(clip_channel(3000), SBUS_CHANNEL_MAX)
        self.assertEqual(clip_channel(1024.6), 1025)
        self.assertEqual(clip_channel(1024.4), 1024)

    def test_out_of_range_input_is_clipped_not_rejected(self):
        frame = encode_channels([-100, 3000, 1024])
        ch = decode_channels(frame)
        self.assertEqual(ch[0], 0)
        self.assertEqual(ch[1], SBUS_CHANNEL_MAX)
        self.assertEqual(ch[2], 1024)

    def test_failsafe_flag_set(self):
        frame = encode_channels([1024] * 16, failsafe=True, frame_lost=True)
        flags = decode_flags(frame)
        self.assertTrue(flags["failsafe"])
        self.assertTrue(flags["frame_lost"])

    def test_decode_rejects_bad_length(self):
        with self.assertRaises(ValueError):
            decode_channels(b"\x0f\x00")


class TestHALMapping(unittest.TestCase):
    def setUp(self):
        self.limits = BridgeLimits()

    def test_disarm_centers_sticks_and_disables_ch7(self):
        cmd = HALCommand(vx=0.5, vy=-0.4, wz=0.9, pitch_rate=0.8, yaw_rate=-0.7)
        ch = hal_to_channels(cmd, self.limits, enabled=False)
        self.assertEqual(ch[0], SBUS_CHANNEL_CENTER)
        self.assertEqual(ch[1], SBUS_CHANNEL_CENTER)
        self.assertEqual(ch[2], SBUS_CHANNEL_CENTER)
        self.assertEqual(ch[3], SBUS_CHANNEL_CENTER)
        self.assertEqual(ch[6], self.limits.enable_off)

    def test_enabled_stick_within_endpoints(self):
        cmd = HALCommand(vx=9.9, vy=9.9, wz=9.9, pitch_rate=9.9, yaw_rate=9.9)
        ch = hal_to_channels(cmd, self.limits, enabled=True)
        half = self.limits.stick_half
        for i in range(4):
            self.assertGreaterEqual(ch[i], SBUS_CHANNEL_CENTER - half)
            self.assertLessEqual(ch[i], SBUS_CHANNEL_CENTER + half)
        self.assertEqual(ch[6], self.limits.enable_on)

    def test_axis_sign_mapping(self):
        # Positive vx -> ch2 above center; positive vy -> ch1 above center.
        ch_fwd = hal_to_channels(HALCommand(vx=0.1), self.limits, enabled=True)
        ch_left = hal_to_channels(HALCommand(vy=0.1), self.limits, enabled=True)
        self.assertGreater(ch_fwd[1], SBUS_CHANNEL_CENTER)
        self.assertGreater(ch_left[0], SBUS_CHANNEL_CENTER)

    def test_speed_level_and_mode(self):
        ch0 = hal_to_channels(HALCommand(), self.limits, enabled=True,
                              speed_level=0, free_mode=False)
        ch2 = hal_to_channels(HALCommand(), self.limits, enabled=True,
                              speed_level=2, free_mode=True)
        self.assertEqual(ch0[4], self.limits.speed_levels[0])
        self.assertEqual(ch0[5], self.limits.mode_chassis)
        self.assertEqual(ch2[4], self.limits.speed_levels[2])
        self.assertEqual(ch2[5], self.limits.mode_free)

    def test_unused_channels_stay_center(self):
        ch = hal_to_channels(HALCommand(vx=0.1), self.limits, enabled=True)
        self.assertTrue(all(c == SBUS_CHANNEL_CENTER for c in ch[7:]))


class TestBridgeFailsafe(unittest.TestCase):
    def setUp(self):
        self.br = SBusBridge(BridgeLimits(failsafe_timeout_ms=150))

    def test_no_command_is_failsafe(self):
        frame, status = self.br.poll(now_ms=0)
        self.assertTrue(status["failsafe"])
        self.assertTrue(status["stale"])
        self.assertFalse(status["enabled"])
        flags = decode_flags(frame)
        self.assertTrue(flags["failsafe"])
        ch = status["channels"]
        self.assertEqual(ch[6], self.br.limits.enable_off)
        self.assertEqual(ch[0], SBUS_CHANNEL_CENTER)

    def test_heartbeat_refresh_clears_failsafe(self):
        self.br.arm()
        self.br.update(HALCommand(vx=0.1), now_ms=0)
        frame, status = self.br.poll(now_ms=20)
        self.assertFalse(status["failsafe"])
        self.assertFalse(status["stale"])
        self.assertTrue(status["enabled"])
        self.assertGreater(status["channels"][1], SBUS_CHANNEL_CENTER)

    def test_stale_after_timeout_triggers_failsafe(self):
        self.br.arm()
        self.br.update(HALCommand(vx=0.1), now_ms=0)
        _, fresh = self.br.poll(now_ms=20)
        self.assertFalse(fresh["failsafe"])
        _, stale = self.br.poll(now_ms=200)
        self.assertTrue(stale["failsafe"])
        self.assertTrue(stale["stale"])
        self.assertFalse(stale["enabled"])
        self.assertEqual(stale["channels"][6], self.br.limits.enable_off)

    def test_estop_latch_and_clear(self):
        self.br.arm()
        self.br.update(HALCommand(vx=0.1), now_ms=0)
        self.br.estop()
        _, status = self.br.poll(now_ms=10)
        self.assertTrue(status["failsafe"])
        self.assertTrue(status["estop_latched"])
        self.assertFalse(status["enabled"])
        # arm() must not clear an estop latch.
        self.br.arm()
        _, status2 = self.br.poll(now_ms=20)
        self.assertTrue(status2["estop_latched"])
        # explicit clear then arm is required.
        self.br.clear_estop()
        self.br.arm()
        _, status3 = self.br.poll(now_ms=30)
        self.assertFalse(status3["estop_latched"])
        self.assertTrue(status3["enabled"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
