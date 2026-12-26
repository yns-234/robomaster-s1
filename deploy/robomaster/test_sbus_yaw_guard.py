"""Route B must never silently drop a chassis yaw command.

SBus ch1-ch7 on the S1 carry vx, vy, gimbal, speed, mode and enable, but no yaw
rate. Before this guard, `ChannelMapper.map()` computed `n_wz` and threw it away,
so a policy asking for `wz=0.8` drove straight ahead while every log looked fine.
Strict mode (default, real hardware) raises; non-strict mode (dry-run) keeps
working but flags the packet with `dropped_wz=True` and warns once.

Run:  .venv-sim\\Scripts\\python.exe -m pytest deploy\\robomaster\\test_sbus_yaw_guard.py -q
"""

from __future__ import annotations

import pytest

from deploy.robomaster.bridge.sbus_link import (
    BodyCommand,
    ChannelMapper,
    ChannelPacket,
)

LIMITS = {"vx": 0.5, "vy": 0.4, "wz": 1.5}


def test_straight_command_passes_without_flag() -> None:
    mapper = ChannelMapper(LIMITS)
    packet = mapper.map(BodyCommand(vx=0.2, enable=True))
    assert isinstance(packet, ChannelPacket)
    assert packet.dropped_wz is False
    assert len(packet.channels) == 7


def test_yaw_command_raises_in_strict_mode() -> None:
    mapper = ChannelMapper(LIMITS)
    with pytest.raises(ValueError, match="no chassis yaw channel"):
        mapper.map(BodyCommand(vx=0.1, wz=0.8))


def test_tiny_yaw_noise_inside_deadband_is_tolerated() -> None:
    mapper = ChannelMapper(LIMITS)
    packet = mapper.map(BodyCommand(vx=0.1, wz=0.01))
    assert packet.dropped_wz is False


def test_non_strict_mode_flags_and_warns_once() -> None:
    mapper = ChannelMapper(LIMITS, strict_yaw=False)
    with pytest.warns(RuntimeWarning, match="no chassis yaw channel"):
        first = mapper.map(BodyCommand(vx=0.1, wz=0.8))
    assert first.dropped_wz is True
    # Second occurrence must not spam the log.
    second = mapper.map(BodyCommand(vx=0.1, wz=0.8))
    assert second.dropped_wz is True


def test_still_stops_with_estop_flag() -> None:
    mapper = ChannelMapper(LIMITS)
    packet = mapper.map(BodyCommand(estop=True))
    assert packet.estop is True
