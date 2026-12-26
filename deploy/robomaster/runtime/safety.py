"""安全层：默认失能、显式 ARM、心跳/卡死看门狗、急停锁存、限速限位、云台步长限速。

设计要点（针对真机）：
  * 首个控制拍不会因 ``last_ts=0`` 被误判心跳超时（旧 s1_bridge.py 的死锁根因）；
    心跳以“控制循环是否按时调用 evaluate”为准，相邻两拍间隔超过
    ``heartbeat_timeout_s`` 才触发 ``loop_stalled`` 急停锁存。
  * 急停锁存后 ``clear_estop`` 只清除锁存并保持失能，必须再显式 ARM，避免误恢复。
  * 遥测失效（策略依赖云台编码器时）或动作非有限值 -> 锁存急停，不发送危险指令。
  * 不发送任何开火指令；所有输出最高只到配置的保守包络。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .protocols import RobotAction, SafetyOutput, Telemetry


@dataclass
class SafetyConfig:
    vx_limit: float = 0.20
    vy_limit: float = 0.15
    wz_limit: float = 0.60
    gimbal_yaw_limit_rad: float = math.radians(250.0)
    gimbal_pitch_min_rad: float = math.radians(-20.0)
    gimbal_pitch_max_rad: float = math.radians(30.0)
    max_gimbal_step_dps: float = 540.0
    max_gimbal_rate_dps: float = 180.0
    heartbeat_timeout_s: float = 0.25
    telemetry_timeout_s: float = 0.50
    control_hz: float = 20.0
    estop_on_timeout: bool = True


class SafetyGuard:
    def __init__(self, cfg: SafetyConfig | None = None):
        self.cfg = cfg or SafetyConfig()
        self.armed = False
        self.estop_latched = False
        self._estop_reason = ""
        self._last_eval_ts: float | None = None
        self._prev_gimbal_target: tuple[float, float] | None = None
        self._last_heartbeat_ts: float | None = None

    # ── 状态控制 ──────────────────────────────────────────────────────────
    def arm(self) -> tuple[bool, str]:
        if self.estop_latched:
            return False, "estop_latched"
        self.armed = True
        self._prev_gimbal_target = None
        return True, "armed"

    def disarm(self, reason: str = "disarmed") -> None:
        self.armed = False
        self._prev_gimbal_target = None
        self._disarm_reason = reason

    def request_arm_toggle(self) -> tuple[bool, str]:
        if self.armed:
            self.disarm("operator_disarm")
            return False, "operator_disarm"
        return self.arm()

    def trigger_estop(self, reason: str = "operator_estop") -> None:
        self._estop_reason = reason
        self.estop_latched = True
        self.armed = False
        self._prev_gimbal_target = None

    def clear_estop(self) -> tuple[bool, str]:
        if not self.estop_latched:
            return False, "not_latched"
        self.estop_latched = False
        self._estop_reason = ""
        self.armed = False          # 清除后仍失能，必须重新 ARM
        self._prev_gimbal_target = None
        return True, "estop_cleared_rearm_required"

    def _latch(self, reason: str) -> None:
        if not self.estop_latched:
            self.trigger_estop(reason)

    # ── 每拍保护 ──────────────────────────────────────────────────────────
    def evaluate(
        self,
        raw: RobotAction,
        telemetry: Telemetry | None = None,
        now: float | None = None,
        *,
        telemetry_required: bool = False,
    ) -> SafetyOutput:
        now = time.monotonic() if now is None else float(now)
        if self._last_eval_ts is not None and self.cfg.estop_on_timeout:
            gap = now - self._last_eval_ts
            if gap > self.cfg.heartbeat_timeout_s:
                self._latch(f"loop_stalled({gap:.3f}s)")
        self._last_eval_ts = now
        self._last_heartbeat_ts = now

        if raw.estop:
            self._latch("raw_estop")
            return self._safe_output(raw, "estop", telemetry_required=telemetry_required)

        if self.estop_latched:
            return self._safe_output(raw, f"estop_latched:{self._estop_reason}",
                                     telemetry_required=telemetry_required)

        if not self.armed:
            return self._safe_output(raw, "disarmed", telemetry_required=telemetry_required)

        if telemetry_required:
            if telemetry is None or not telemetry.valid or telemetry.age_s > self.cfg.telemetry_timeout_s:
                age = None if telemetry is None else telemetry.age_s
                self._latch(f"telemetry_invalid(age={age})")
                return self._safe_output(raw, f"estop_latched:telemetry_invalid(age={age})",
                                         telemetry_required=True)

        vals = [raw.vx, raw.vy, raw.wz, raw.gimbal_yaw_rate_rad_s, raw.gimbal_pitch_rate_rad_s]
        if raw.gimbal_yaw_rad is not None:
            vals.append(raw.gimbal_yaw_rad)
        if raw.gimbal_pitch_rad is not None:
            vals.append(raw.gimbal_pitch_rad)
        if any((not math.isfinite(float(v))) for v in vals):
            self._latch("non_finite_command")
            return self._safe_output(raw, "estop_latched:non_finite_command",
                                     telemetry_required=telemetry_required)

        vx = min(max(float(raw.vx), -self.cfg.vx_limit), self.cfg.vx_limit)
        vy = min(max(float(raw.vy), -self.cfg.vy_limit), self.cfg.vy_limit)
        wz = min(max(float(raw.wz), -self.cfg.wz_limit), self.cfg.wz_limit)
        speed_norm = min(max(float(raw.speed_norm), 0.0), 1.0)

        out = RobotAction(
            vx=vx, vy=vy, wz=wz,
            gimbal_yaw_norm=min(max(float(raw.gimbal_yaw_norm), -1.0), 1.0),
            gimbal_pitch_norm=min(max(float(raw.gimbal_pitch_norm), -1.0), 1.0),
            speed_norm=speed_norm,
            mode=int(raw.mode),
            estop=False,
            source=raw.source,
            armed=True,
            reason="ok",
            gimbal_use_rate=bool(raw.gimbal_use_rate),
            extra=dict(raw.extra),
        )

        yaw_lim = self.cfg.gimbal_yaw_limit_rad
        pitch_lo = self.cfg.gimbal_pitch_min_rad
        pitch_hi = self.cfg.gimbal_pitch_max_rad
        if (not raw.gimbal_use_rate) and raw.gimbal_yaw_rad is not None and raw.gimbal_pitch_rad is not None:
            ty = min(max(float(raw.gimbal_yaw_rad), -yaw_lim), yaw_lim)
            tp = min(max(float(raw.gimbal_pitch_rad), pitch_lo), pitch_hi)
            if self._prev_gimbal_target is None:
                if telemetry is not None and telemetry.valid:
                    py = min(max(float(telemetry.gimbal_yaw_rad), -yaw_lim), yaw_lim)
                    pp = min(max(float(telemetry.gimbal_pitch_rad), pitch_lo), pitch_hi)
                else:
                    py, pp = 0.0, 0.0
            else:
                py, pp = self._prev_gimbal_target
            step = math.radians(self.cfg.max_gimbal_step_dps) / max(self.cfg.control_hz, 1e-6)
            dy = min(max(ty - py, -step), step)
            dp = min(max(tp - pp, -step), step)
            cy = min(max(py + dy, -yaw_lim), yaw_lim)
            cp = min(max(pp + dp, pitch_lo), pitch_hi)
            self._prev_gimbal_target = (cy, cp)
            out.gimbal_yaw_rad = cy
            out.gimbal_pitch_rad = cp
        elif raw.gimbal_use_rate:
            rmax = math.radians(self.cfg.max_gimbal_rate_dps)
            out.gimbal_use_rate = True
            out.gimbal_yaw_rate_rad_s = min(max(float(raw.gimbal_yaw_rate_rad_s), -rmax), rmax)
            out.gimbal_pitch_rate_rad_s = min(max(float(raw.gimbal_pitch_rate_rad_s), -rmax), rmax)
            out.gimbal_yaw_rad = None
            out.gimbal_pitch_rad = None

        return SafetyOutput(action=out, reason="ok", armed=True, estop_latched=False,
                            telemetry_required=telemetry_required)

    def _safe_output(self, raw: RobotAction, reason: str, *, telemetry_required: bool = False) -> SafetyOutput:
        action = RobotAction(
            vx=0.0, vy=0.0, wz=0.0,
            gimbal_yaw_rad=None, gimbal_pitch_rad=None,
            gimbal_yaw_norm=0.0, gimbal_pitch_norm=0.0,
            gimbal_yaw_rate_rad_s=0.0, gimbal_pitch_rate_rad_s=0.0,
            speed_norm=min(max(float(raw.speed_norm), 0.0), 1.0),
            mode=0,
            estop=self.estop_latched,
            source=raw.source,
            armed=False,
            reason=reason,
            gimbal_use_rate=False,
        )
        return SafetyOutput(action=action, reason=reason, armed=False,
                            estop_latched=self.estop_latched,
                            telemetry_required=telemetry_required)