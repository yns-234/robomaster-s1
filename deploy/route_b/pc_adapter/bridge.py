"""PC-side bridge for route B: HAL chassis/gimbal commands -> SBus channel values.

Pure CPU, no hardware access. This module is the host counterpart to the ESP32
firmware (`firmware/esp32_sbus_bridge/`). It:

  * clamps HAL commands to a conservative safety envelope;
  * maps the 5 HAL axes onto SBus ch1..ch4 (ch5 speed level, ch6 mode,
    ch7 chassis enable are discrete switches);
  * maintains a heartbeat: if no command arrives within the failsafe timeout,
    the channel set goes to neutral / chassis disabled and the SBus failsafe
    flag is asserted.

S1 SBus channel map (official DJI community, fixed, no telemetry return):
  ch1 底盘左右 (strafe)      ch2 底盘前后 (forward/back)
  ch3 云台上下 (pitch rate)  ch4 云台左右 (yaw rate)
  ch5 速度档 (快/中/慢)       ch6 模式 (云台+底盘 / 自由模式)
  ch7 底盘使能 (开/关)
  ch8..ch16 固定中位 1024.

WARNING: stick signs and the discrete-channel thresholds below are PLACEHOLDER
defaults. They must be verified on the bench (wheels off the ground) before use.
The S1 SBus link has NO feedback; this bridge cannot read wheel/gyro state.

References:
  https://bbs.dji.com/pro/detail?tid=233744
  https://bbs.dji.com/pro/detail?tid=233471
"""

from __future__ import annotations

from dataclasses import dataclass

from .calibration import StickCalibration
from .sbus_protocol import (
    SBUS_CHANNEL_CENTER,
    encode_channels,
)


@dataclass
class HALCommand:
    """Body-frame HAL command.

    vx forward+, vy left+, wz CCW+ (m/s, m/s, rad/s);
    pitch_rate down+, yaw_rate CCW+ (rad/s).
    """

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    pitch_rate: float = 0.0
    yaw_rate: float = 0.0


@dataclass
class BridgeLimits:
    """Conservative envelope + SBus stick endpoints (bench-verify placeholders)."""

    vx_max: float = 0.20          # m/s, first-pass bench envelope
    vy_max: float = 0.15          # m/s
    wz_max: float = 0.60          # rad/s
    gimbal_rate_max: float = 1.0  # rad/s
    stick_half: int = 852         # SBus units from center (endpoints ~172/1876)
    # ch5 speed level: 0=慢, 1=中, 2=快 (placeholder SBus values)
    speed_levels: tuple[int, int, int] = (368, 1024, 1680)
    mode_chassis: int = 1024       # ch6: 云台+底盘模式 (placeholder)
    mode_free: int = 368          # ch6: 自由模式 (placeholder)
    enable_off: int = 0           # ch7: 底盘失能 (placeholder, matches config.h)
    enable_on: int = 1024         # ch7: 底盘使能 (placeholder, matches config.h)
    failsafe_timeout_ms: int = 150
    # False by default: the SBus map below writes strafe/forward/gimbal-pitch/gimbal-yaw to
    # ch1..ch4 and has NO channel for chassis rotation, so a wz command is dropped. Set
    # True only after a bench test shows which channel carries rotation in the mode used.
    transmits_wz: bool = False


def _clip_norm(value: float, limit: float) -> float:
    if limit <= 0:
        return 0.0
    return max(-1.0, min(1.0, value / limit))


def hal_to_channels(cmd: HALCommand, limits: BridgeLimits,
                    enabled: bool, speed_level: int = 1,
                    free_mode: bool = False,
                    calibration: StickCalibration | None = None) -> list[int]:
    """Map a HAL command to the 16 SBus channel values.

    enabled=False forces ch7 off and centers the stick channels.
    speed_level: 0 slow, 1 medium, 2 fast.
    free_mode: False = 云台+底盘模式, True = 自由模式.

    Without a calibration the mapping is the historical placeholder: full stick
    deflection is ASSUMED to equal the BridgeLimits envelope, i.e. the stick gain is
    unknown. With a calibrated StickCalibration the commanded physical value is first
    clamped by the safety envelope and then divided by the MEASURED full-deflection gain
    of the selected ch5 tier, so the stick deflection actually corresponds to the
    requested speed.
    """
    if calibration is not None and calibration.calibrated:
        g = calibration.tier(speed_level)
        vx = max(-limits.vx_max, min(limits.vx_max, cmd.vx))
        vy = max(-limits.vy_max, min(limits.vy_max, cmd.vy))
        wz = max(-limits.wz_max, min(limits.wz_max, cmd.wz))
        pr = max(-limits.gimbal_rate_max, min(limits.gimbal_rate_max, cmd.pitch_rate))
        yr = max(-limits.gimbal_rate_max, min(limits.gimbal_rate_max, cmd.yaw_rate))
        n_vx = _clip_norm(vx, g.vx_m_s)
        n_vy = _clip_norm(vy, g.vy_m_s)
        n_wz = _clip_norm(wz, g.wz_rad_s)
        n_pitch = _clip_norm(pr, g.pitch_rate_rad_s)
        n_yaw = _clip_norm(yr, g.yaw_rate_rad_s)
    else:
        n_vx = _clip_norm(cmd.vx, limits.vx_max)
        n_vy = _clip_norm(cmd.vy, limits.vy_max)
        n_wz = _clip_norm(cmd.wz, limits.wz_max)
        n_pitch = _clip_norm(cmd.pitch_rate, limits.gimbal_rate_max)
        n_yaw = _clip_norm(cmd.yaw_rate, limits.gimbal_rate_max)

    if not enabled:
        n_vx = n_vy = n_wz = n_pitch = n_yaw = 0.0

    half = limits.stick_half
    ch1 = SBUS_CHANNEL_CENTER + round(n_vy * half)   # strafe
    ch2 = SBUS_CHANNEL_CENTER + round(n_vx * half)   # forward/back
    ch3 = SBUS_CHANNEL_CENTER + round(n_pitch * half)  # pitch
    ch4 = SBUS_CHANNEL_CENTER + round(n_yaw * half)   # yaw
    # n_wz is computed above but NOT transmitted: no channel in this map carries chassis
    # rotation, and guessing one would move the gimbal or the chassis unpredictably. The
    # bridge reports it through BridgeLimits.transmits_wz / status["wz_transmitted"] so the
    # preflight can refuse a first drive instead of silently losing rotation.
    _ = n_wz
    # ch4 also carries chassis rotation in free mode on the real S1; here yaw
    # rate is mapped to ch4 per the gimbal+chassis convention. Bench-verify.

    lv = max(0, min(2, int(speed_level)))
    ch5 = limits.speed_levels[lv]
    ch6 = limits.mode_free if free_mode else limits.mode_chassis
    ch7 = limits.enable_on if enabled else limits.enable_off

    channels = [ch1, ch2, ch3, ch4, ch5, ch6, ch7]
    channels += [SBUS_CHANNEL_CENTER] * (16 - len(channels))
    return channels


class SBusBridge:
    """Host-side SBus bridge with heartbeat / failsafe latch.

    Typical use (no hardware here):
        br = SBusBridge(BridgeLimits())
        br.arm()
        br.update(HALCommand(vx=0.1), now_ms=0)
        frame, status = br.poll(now_ms=20)
    """

    def __init__(self, limits: BridgeLimits | None = None,
                 calibration: StickCalibration | None = None) -> None:
        self.limits = limits or BridgeLimits()
        self.calibration = calibration
        self.enabled: bool = False
        self._estop_latched: bool = False
        self._last_cmd_ms: int | None = None
        self._last_cmd: HALCommand = HALCommand()
        self.speed_level: int = 1
        self.free_mode: bool = False

    # -- readiness -------------------------------------------------------------
    def ready(self) -> tuple[bool, list[str]]:
        """(ok, reasons). False while the stick gains are unmeasured."""
        reasons: list[str] = []
        if self.calibration is None:
            reasons.append("no StickCalibration supplied: stick->velocity gains are unknown")
        elif not self.calibration.calibrated:
            reasons.extend(self.calibration.problems())
        return (not reasons), reasons

    # -- arm / disarm / estop -------------------------------------------------
    def arm(self, require_calibrated: bool = False) -> bool:
        """Enable motion. Returns True if armed.

        require_calibrated=True refuses to arm while ready() is False; the default keeps
        the historical behaviour so existing callers and tests are unaffected, and the
        preflight reports the missing calibration as a NO_GO either way.
        """
        if self._estop_latched:
            return False  # estop latch must be cleared explicitly
        if require_calibrated:
            ok, _reasons = self.ready()
            if not ok:
                return False
        self.enabled = True
        return True

    def disarm(self) -> None:
        self.enabled = False

    def estop(self) -> None:
        """Latch emergency stop: chassis disabled, sticks centered."""
        self.enabled = False
        self._estop_latched = True

    def clear_estop(self) -> None:
        """Clear the estop latch; still requires arm() before motion."""
        self._estop_latched = False
        self.enabled = False

    # -- command feed ----------------------------------------------------------
    def update(self, cmd: HALCommand, now_ms: int) -> None:
        self._last_cmd = cmd
        self._last_cmd_ms = now_ms

    # -- frame production -----------------------------------------------------
    def poll(self, now_ms: int) -> tuple[bytes, dict]:
        """Produce the current SBus frame + status dict.

        Failsafe is active when: estop latched, or no command within the
        failsafe timeout. Under failsafe, sticks center, ch5 lowest speed,
        ch7 disabled, and the SBus failsafe flag is set.
        """
        timeout = self.limits.failsafe_timeout_ms
        stale = (self._last_cmd_ms is None) or (now_ms - self._last_cmd_ms > timeout)
        failsafe = self._estop_latched or stale

        if failsafe:
            channels = [
                SBUS_CHANNEL_CENTER,  # ch1
                SBUS_CHANNEL_CENTER,  # ch2
                SBUS_CHANNEL_CENTER,  # ch3
                SBUS_CHANNEL_CENTER,  # ch4
                self.limits.speed_levels[0],  # ch5 最慢档
                self.limits.mode_chassis,    # ch6 默认模式
                self.limits.enable_off,       # ch7 失能
            ]
            channels += [SBUS_CHANNEL_CENTER] * (16 - len(channels))
        else:
            channels = hal_to_channels(
                self._last_cmd, self.limits,
                enabled=self.enabled,
                speed_level=self.speed_level,
                free_mode=self.free_mode,
                calibration=self.calibration,
            )

        frame = encode_channels(channels, failsafe=failsafe, frame_lost=stale)
        status = {
            "failsafe": failsafe,
            "stale": stale,
            "enabled": self.enabled and not failsafe,
            "estop_latched": self._estop_latched,
            "calibrated": bool(self.calibration is not None and self.calibration.calibrated),
            "wz_transmitted": bool(self.limits.transmits_wz),
            "channels": channels,
        }
        return frame, status
