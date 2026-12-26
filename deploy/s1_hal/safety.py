"""SafetyLayer: default-disarmed, explicit ARM, heartbeat watchdog, latched e-stop,
clamp + gimbal rate/step limit, non-finite rejection. No fire command exists.

Semantics mirror deploy/robomaster/runtime/safety.py (the shared core, NOT modified here)
so behaviour is consistent across the project, but this layer is self-contained and works
on the canonical HALCommand / HALState types with per-backend limits.

Key rules:
  * A fresh layer is DISARMED; motion requires an explicit arm().
  * arm() is refused while e-stop is latched.
  * estop() latches: outputs zero chassis + holds gimbal; commands are refused.
  * clear_estop() clears the latch but stays disarmed -> a re-arm is mandatory.
  * The heartbeat watchdog latches e-stop if consecutive evaluate() calls are farther
    apart than heartbeat_timeout_s (a stalled control loop must not keep driving).
  * Non-finite command values latch e-stop.
  * Gimbal absolute targets are clamped to limits and slew-rate limited per tick.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .types import (
    ChassisCommand,
    ChassisLimits,
    GimbalCommand,
    GimbalLimits,
    HALCommand,
    HALState,
    SafetyStatus,
)


@dataclass
class SafetyConfig:
    heartbeat_timeout_s: float = 0.25
    telemetry_timeout_s: float = 0.50
    control_hz: float = 20.0
    estop_on_timeout: bool = True


class SafetyLayer:
    def __init__(
        self,
        chassis_limits: ChassisLimits,
        gimbal_limits: GimbalLimits,
        cfg: SafetyConfig | None = None,
        *,
        clock=time.monotonic,
    ) -> None:
        self.chassis_limits = chassis_limits
        self.gimbal_limits = gimbal_limits
        self.cfg = cfg or SafetyConfig()
        self._clock = clock
        self.armed = False
        self.estop_latched = False
        self._reason = "disarmed"
        self._last_eval_ts: float | None = None
        self._prev_gimbal: tuple[float, float] | None = None

    # ── state control ──────────────────────────────────────────────────────────────
    def arm(self) -> tuple[bool, str]:
        if self.estop_latched:
            return False, "estop_latched"
        self.armed = True
        self._prev_gimbal = None
        # Restart the heartbeat window: time spent disarmed or in e-stop must not
        # be counted as a stalled loop, otherwise re-arming after a pause would
        # latch a second e-stop on the very first evaluate().
        self._last_eval_ts = None
        self._reason = "armed"
        return True, "armed"

    def disarm(self, reason: str = "disarmed") -> None:
        self.armed = False
        self._prev_gimbal = None
        self._last_eval_ts = None
        self._reason = reason

    def estop(self, reason: str = "operator_estop") -> None:
        self.estop_latched = True
        self.armed = False
        self._reason = reason
        self._prev_gimbal = None

    def clear_estop(self) -> tuple[bool, str]:
        if not self.estop_latched:
            return False, "not_latched"
        self.estop_latched = False
        self.armed = False  # stay disarmed; explicit re-arm required
        self._reason = "estop_cleared_rearm_required"
        self._prev_gimbal = None
        self._last_eval_ts = None
        return True, "estop_cleared_rearm_required"

    def status(self) -> SafetyStatus:
        return SafetyStatus(armed=self.armed, estop_latched=self.estop_latched, reason=self._reason)

    def _latch(self, reason: str) -> None:
        if not self.estop_latched:
            self.estop(reason)

    # ── per-tick evaluation ────────────────────────────────────────────────────────
    def evaluate(
        self,
        raw: HALCommand,
        state: HALState | None = None,
        now: float | None = None,
        *,
        telemetry_required: bool = False,
    ) -> tuple[HALCommand, str]:
        """Return (safe_command, reason). safe_command is zeroed when not allowed to move."""
        now = self._clock() if now is None else float(now)
        if self._last_eval_ts is not None and self.cfg.estop_on_timeout:
            gap = now - self._last_eval_ts
            if gap > self.cfg.heartbeat_timeout_s:
                self._latch(f"loop_stalled({gap:.3f}s)")
        self._last_eval_ts = now

        if raw.estop:
            self._latch("raw_estop")
            return self._zero(raw), f"estop:{self._reason}"
        if self.estop_latched:
            return self._zero(raw), f"estop_latched:{self._reason}"
        if not self.armed:
            return self._zero(raw), "disarmed"

        if telemetry_required:
            if state is None or not state.valid or state.age_s > self.cfg.telemetry_timeout_s:
                age = None if state is None else state.age_s
                self._latch(f"telemetry_invalid(age={age})")
                return self._zero(raw), f"estop_latched:telemetry_invalid(age={age})"

        vals = [raw.chassis.vx, raw.chassis.vy, raw.chassis.wz,
                raw.gimbal.yaw_rad, raw.gimbal.pitch_rad,
                raw.gimbal.yaw_rate_rad_s, raw.gimbal.pitch_rate_rad_s]
        if any(not math.isfinite(float(v)) for v in vals):
            self._latch("non_finite_command")
            return self._zero(raw), "estop_latched:non_finite_command"

        cl = self.chassis_limits
        vx = min(max(float(raw.chassis.vx), cl.vx_min), cl.vx_max)
        vy = min(max(float(raw.chassis.vy), -cl.vy_limit), cl.vy_limit)
        wz = min(max(float(raw.chassis.wz), -cl.wz_limit), cl.wz_limit)
        safe_chassis = ChassisCommand(vx=vx, vy=vy, wz=wz)

        gl = self.gimbal_limits
        if raw.gimbal.use_rate:
            rmax = gl.max_rate_rad_s
            safe_gimbal = GimbalCommand(
                use_rate=True,
                yaw_rate_rad_s=min(max(float(raw.gimbal.yaw_rate_rad_s), -rmax), rmax),
                pitch_rate_rad_s=min(max(float(raw.gimbal.pitch_rate_rad_s), -rmax), rmax),
            )
        else:
            ty = min(max(float(raw.gimbal.yaw_rad), -gl.yaw_limit_rad), gl.yaw_limit_rad)
            tp = min(max(float(raw.gimbal.pitch_rad), gl.pitch_min_rad), gl.pitch_max_rad)
            if self._prev_gimbal is None:
                if state is not None and state.valid:
                    py = min(max(state.gimbal_yaw_rad, -gl.yaw_limit_rad), gl.yaw_limit_rad)
                    pp = min(max(state.gimbal_pitch_rad, gl.pitch_min_rad), gl.pitch_max_rad)
                else:
                    py, pp = 0.0, 0.0
            else:
                py, pp = self._prev_gimbal
            step = gl.max_step_rad
            dy = min(max(ty - py, -step), step)
            dp = min(max(tp - pp, -step), step)
            cy = min(max(py + dy, -gl.yaw_limit_rad), gl.yaw_limit_rad)
            cp = min(max(pp + dp, gl.pitch_min_rad), gl.pitch_max_rad)
            self._prev_gimbal = (cy, cp)
            safe_gimbal = GimbalCommand(yaw_rad=cy, pitch_rad=cp)

        out = HALCommand(chassis=safe_chassis, gimbal=safe_gimbal, estop=False, source=raw.source)
        return out, "ok"

    def _zero(self, raw: HALCommand) -> HALCommand:
        return HALCommand(
            chassis=ChassisCommand(0.0, 0.0, 0.0),
            gimbal=GimbalCommand(use_rate=True, yaw_rate_rad_s=0.0, pitch_rate_rad_s=0.0),
            estop=self.estop_latched,
            source=raw.source,
        )


__all__ = ["SafetyLayer", "SafetyConfig"]
