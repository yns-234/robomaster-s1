"""控制策略封装：键盘遥操作、4b 视觉避障、云台目标跟踪、4a 外部观测回放。"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Protocol

from .keyboard import KeyEvents, KeyboardSource
from .protocols import RobotAction, Telemetry


class Policy(Protocol):
    name: str
    requires_camera: bool
    requires_telemetry: bool
    uses_absolute_gimbal: bool

    def reset(self) -> None: ...
    def act(self, obs: dict[str, Any]) -> RobotAction: ...


class TeleopPolicy:
    name = "teleop"
    requires_camera = False
    requires_telemetry = False
    uses_absolute_gimbal = True

    def __init__(self, keyboard: KeyboardSource, *, limits: dict[str, float],
                 absolute_gimbal: bool, control_hz: float = 20.0,
                 gimbal_rate_dps: float = 60.0,
                 yaw_limit_rad: float = math.radians(250.0),
                 pitch_min_rad: float = math.radians(-20.0),
                 pitch_max_rad: float = math.radians(30.0)):
        self.keyboard = keyboard
        self.vx_limit = float(limits.get("vx", 0.20))
        self.vy_limit = float(limits.get("vy", 0.15))
        self.wz_limit = float(limits.get("wz", 0.60))
        self.absolute_gimbal = bool(absolute_gimbal)
        self.uses_absolute_gimbal = bool(absolute_gimbal)
        self.gimbal_step_rad = math.radians(float(gimbal_rate_dps)) / max(float(control_hz), 1e-6)
        self.yaw_limit_rad = float(yaw_limit_rad)
        self.pitch_min_rad = float(pitch_min_rad)
        self.pitch_max_rad = float(pitch_max_rad)
        self._gy = 0.0
        self._gp = 0.0
        self._gimbal_active = False

    def reset(self) -> None:
        pass

    def act(self, obs: dict[str, Any]) -> RobotAction:
        events: KeyEvents = obs.get("keys") or KeyEvents(held=frozenset(), supported=False)
        held = events.held
        vx = ((1.0 if "W" in held else 0.0) - (1.0 if "S" in held else 0.0)) * self.vx_limit
        vy = ((1.0 if "A" in held else 0.0) - (1.0 if "D" in held else 0.0)) * self.vy_limit
        wz = ((1.0 if "Q" in held else 0.0) - (1.0 if "E" in held else 0.0)) * self.wz_limit
        gim_any = any(k in held for k in ("I", "K", "J", "L"))
        action = RobotAction(vx=vx, vy=vy, wz=wz, speed_norm=0.5, mode=0, source="teleop")
        if self.absolute_gimbal:
            if gim_any:
                tel: Telemetry | None = obs.get("telemetry")
                if tel is None or not tel.valid:
                    # 没有有效编码器回传时禁止盲发绝对云台目标（底盘仍可遥操作）
                    self._gimbal_active = False
                else:
                    if not self._gimbal_active:
                        self._gy = float(tel.gimbal_yaw_rad)
                        self._gp = float(tel.gimbal_pitch_rad)
                    # 仿真约定：pitch 正=向下；I=抬头(减小)，K=低头(增大)；J=左转(增大)，L=右转(减小)
                    self._gy += ((1.0 if "J" in held else 0.0) - (1.0 if "L" in held else 0.0)) * self.gimbal_step_rad
                    self._gp += ((1.0 if "K" in held else 0.0) - (1.0 if "I" in held else 0.0)) * self.gimbal_step_rad
                    self._gy = min(max(self._gy, -self.yaw_limit_rad), self.yaw_limit_rad)
                    self._gp = min(max(self._gp, self.pitch_min_rad), self.pitch_max_rad)
                    action.gimbal_yaw_rad = self._gy
                    action.gimbal_pitch_rad = self._gp
                    self._gimbal_active = True
            else:
                self._gimbal_active = False
                # 路线 B 不支持绝对云台目标；路线 A 松开按键即保持当前云台位置
        else:
            action.gimbal_yaw_norm = (1.0 if "J" in held else 0.0) - (1.0 if "L" in held else 0.0)
            action.gimbal_pitch_norm = (1.0 if "K" in held else 0.0) - (1.0 if "I" in held else 0.0)
        return action


class VisionAvoidPolicy:
    """4b 视觉学生：相机 RGB -> 底盘三轴速度。"""

    name = "vision_onnx"
    requires_camera = True
    requires_telemetry = False
    uses_absolute_gimbal = False

    def __init__(self, hook: Any):
        self.hook = hook

    def reset(self) -> None:
        self.hook.reset()

    def act(self, obs: dict[str, Any]) -> RobotAction:
        image = obs.get("image")
        if image is None:
            raise RuntimeError("视觉避障策略需要相机帧，但本拍没有图像")
        cmd = self.hook.infer({"image": image})
        return RobotAction(vx=float(cmd.vx), vy=float(cmd.vy), wz=float(cmd.wz),
                           speed_norm=0.5, mode=0, source=self.name)


class GimbalTrackPolicy:
    """Stage C 云台跟踪视觉学生：相机 + 云台编码器 -> 绝对云台目标；底盘零速。"""

    name = "gimbal_onnx"
    requires_camera = True
    requires_telemetry = True
    uses_absolute_gimbal = True

    def __init__(self, hook: Any):
        self.hook = hook

    def reset(self) -> None:
        self.hook.reset()

    def act(self, obs: dict[str, Any]) -> RobotAction:
        tel: Telemetry | None = obs.get("telemetry")
        if tel is None or not tel.valid:
            raise RuntimeError("云台跟踪策略需要有效的云台编码器回传（路线 A），当前遥测无效")
        image = obs.get("image")
        if image is None:
            raise RuntimeError("云台跟踪策略需要相机帧，但本拍没有图像")
        t = self.hook.infer({
            "image": image,
            "gimbal_yaw_rad": tel.gimbal_yaw_rad,
            "gimbal_pitch_rad": tel.gimbal_pitch_rad,
            "gimbal_yaw_vel_rad_s": tel.gimbal_yaw_vel_rad_s,
            "gimbal_pitch_vel_rad_s": tel.gimbal_pitch_vel_rad_s,
        })
        return RobotAction(vx=0.0, vy=0.0, wz=0.0,
                           gimbal_yaw_rad=float(t.yaw_rad),
                           gimbal_pitch_rad=float(t.pitch_rad),
                           speed_norm=0.5, mode=0, source=self.name)


class LowDimExternalPolicy:
    """4a 低维策略：观测由外部文件（定位/感知模块）提供，文件过期即拒动。"""

    name = "lowdim_onnx"
    requires_camera = False
    requires_telemetry = False
    uses_absolute_gimbal = False

    def __init__(self, hook: Any, observation_file: Path, max_age_s: float = 1.0):
        self.hook = hook
        self.observation_file = Path(observation_file)
        self.max_age_s = float(max_age_s)

    def reset(self) -> None:
        self.hook.reset()

    def act(self, obs: dict[str, Any]) -> RobotAction:
        p = self.observation_file
        if not p.is_file():
            raise RuntimeError(f"低维策略外部观测文件不存在：{p}")
        age = time.time() - p.stat().st_mtime
        if age > self.max_age_s:
            raise RuntimeError(f"低维策略外部观测过期（{age:.2f}s > {self.max_age_s:.2f}s）：{p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        payload = data.get("observation", data)
        cmd = self.hook.infer(payload)
        return RobotAction(vx=float(cmd.vx), vy=float(cmd.vy), wz=float(cmd.wz),
                           speed_norm=0.5, mode=0, source=self.name)


def build_policy(mode: str, policy_cfg: dict[str, Any], *, adapter: Any,
                 keyboard: KeyboardSource, limits: dict[str, float],
                 control_hz: float, safety_cfg: Any) -> Policy:
    """按模式构造策略；对不支持的硬件路线给出明确错误（不静默降级）。"""
    mode = (mode or "teleop").strip().lower()
    repo_root = Path(__file__).resolve().parents[3]

    def _res(val: str | Path) -> Path:
        p = Path(val)
        return p if p.is_absolute() else (repo_root / p)

    bridge_dir = Path(__file__).resolve().parents[1] / "bridge"
    import sys

    if str(bridge_dir) not in sys.path:
        sys.path.insert(0, str(bridge_dir))
    import onnx_policy  # noqa: E402

    if mode == "teleop":
        return TeleopPolicy(
            keyboard, limits=limits, absolute_gimbal=bool(adapter.supports_gimbal_target),
            control_hz=control_hz, yaw_limit_rad=safety_cfg.gimbal_yaw_limit_rad,
            pitch_min_rad=safety_cfg.gimbal_pitch_min_rad,
            pitch_max_rad=safety_cfg.gimbal_pitch_max_rad,
        )
    if mode == "vision_onnx":
        if not adapter.supports_camera:
            raise ValueError("该路线没有可用相机输入（路线 B SBus 无内置回传；请配 USB 摄像头或改用路线 A）")
        c = policy_cfg["vision"]
        return VisionAvoidPolicy(onnx_policy.VisionOnnxHook(str(_res(c["onnx_path"])), str(_res(c["layout_path"]))))
    if mode == "gimbal_onnx":
        if not (adapter.supports_camera and adapter.supports_telemetry and adapter.supports_gimbal_target):
            raise ValueError("云台跟踪需要 相机 + 云台编码器回传 + 绝对云台目标下发，仅路线 A 明文 SDK 支持（路线 B 无回传）")
        c = policy_cfg["gimbal"]
        return GimbalTrackPolicy(onnx_policy.GimbalOnnxHook(str(_res(c["onnx_path"])), str(_res(c["layout_path"]))))
    if mode == "lowdim_onnx":
        c = policy_cfg["lowdim"]
        obs_file = _res(c.get("observation_file", "logs/robomaster_s1/lowdim_obs.json"))
        return LowDimExternalPolicy(
            onnx_policy.LowDimOnnxHook(str(_res(c["onnx_path"])), str(_res(c["layout_path"]))),
            obs_file, max_age_s=float(c.get("max_age_s", 1.0)),
        )
    raise ValueError(f"未知策略模式：{mode!r}")