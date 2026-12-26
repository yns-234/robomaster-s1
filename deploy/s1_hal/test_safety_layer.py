"""Regression tests for the heartbeat window across e-stop / re-arm.

The failure this pins: `_last_eval_ts` survived `arm()`, `disarm()` and
`clear_estop()`, so re-arming after a pause (an operator inspecting the robot)
made the first `evaluate()` see a gap larger than `heartbeat_timeout_s` and
latch a fresh e-stop ("loop_stalled"). On the bench that looks like a broken
e-stop and invites the operator to bypass the layer.

Run:  .venv-sim\\Scripts\\python.exe -m pytest deploy\\s1_hal\\test_safety_layer.py -q
"""

from __future__ import annotations

from deploy.s1_hal.safety import SafetyConfig, SafetyLayer
from deploy.s1_hal.types import (
    ChassisCommand,
    ChassisLimits,
    GimbalCommand,
    GimbalLimits,
    HALCommand,
)


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _layer(clock: _Clock) -> SafetyLayer:
    return SafetyLayer(
        ChassisLimits(),
        GimbalLimits(),
        SafetyConfig(heartbeat_timeout_s=0.25, telemetry_timeout_s=0.50),
        clock=clock,
    )


def _cmd(vx: float = 0.1) -> HALCommand:
    return HALCommand(chassis=ChassisCommand(vx=vx), gimbal=GimbalCommand())


def test_rearm_after_pause_does_not_relatch() -> None:
    clock = _Clock()
    layer = _layer(clock)
    layer.arm()
    assert layer.evaluate(_cmd(), now=clock.t)[1] == "ok"

    # Operator e-stops, walks away for 10 s, then clears and re-arms.
    layer.estop("operator")
    clock.t += 10.0
    ok, _ = layer.clear_estop()
    assert ok
    ok, _ = layer.arm()
    assert ok

    safe, reason = layer.evaluate(_cmd(), now=clock.t)
    assert reason == "ok", f"re-arm must restart the heartbeat window, got {reason}"
    assert safe.chassis.vx == 0.1


def test_heartbeat_still_latches_while_running() -> None:
    clock = _Clock()
    layer = _layer(clock)
    layer.arm()
    assert layer.evaluate(_cmd(), now=clock.t)[1] == "ok"

    clock.t += 0.5  # a genuinely stalled loop, no disarm in between
    _, reason = layer.evaluate(_cmd(), now=clock.t)
    assert "loop_stalled" in reason, reason
    assert layer.estop_latched


def test_disarm_resets_window_too() -> None:
    clock = _Clock()
    layer = _layer(clock)
    layer.arm()
    layer.evaluate(_cmd(), now=clock.t)
    layer.disarm("operator pause")
    clock.t += 5.0
    layer.arm()
    assert layer.evaluate(_cmd(), now=clock.t)[1] == "ok"


def test_cleared_estop_stays_disarmed() -> None:
    layer = _layer(_Clock())
    layer.arm()
    layer.estop("test")
    ok, _ = layer.clear_estop()
    assert ok
    assert layer.armed is False
    _, reason = layer.evaluate(_cmd(), now=0.0)
    assert reason == "disarmed"
