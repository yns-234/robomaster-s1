"""运行时公共数据结构：遥测、机器人动作、安全层输出。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Telemetry:
    """一帧机器人回传状态（无回传路线 B 时 connected=True 且 valid=False）。"""

    connected: bool = False
    valid: bool = False
    gimbal_yaw_rad: float = 0.0
    gimbal_pitch_rad: float = 0.0
    gimbal_yaw_vel_rad_s: float = 0.0
    gimbal_pitch_vel_rad_s: float = 0.0
    chassis_x_m: float = 0.0
    chassis_y_m: float = 0.0
    chassis_yaw_rad: float = 0.0
    chassis_pitch_rad: float = 0.0
    chassis_roll_rad: float = 0.0
    age_s: float = 0.0


@dataclass
class RobotAction:
    """一拍控制意图（物理单位或归一化云台通道，安全层负责限幅/限速/武装）。"""

    vx: float = 0.0                 # m/s，前为正
    vy: float = 0.0                 # m/s，左为正
    wz: float = 0.0                 # rad/s，逆时针为正
    # 路线 A 绝对云台目标（rad，仿真约定：pitch 正=向下）；未使用为 None
    gimbal_yaw_rad: float | None = None
    gimbal_pitch_rad: float | None = None
    # 路线 B 归一化云台通道 [-1, 1]（或速度模式归一化）
    gimbal_yaw_norm: float = 0.0
    gimbal_pitch_norm: float = 0.0
    # 云台速度模式（rad/s），当前路线 A 默认位置模式，保留接口
    gimbal_yaw_rate_rad_s: float = 0.0
    gimbal_pitch_rate_rad_s: float = 0.0
    speed_norm: float = 0.5
    mode: int = 0
    estop: bool = False
    source: str = "teleop"
    armed: bool = False
    reason: str = "ok"
    gimbal_use_rate: bool = False
    extra: dict = field(default_factory=dict)


@dataclass
class SafetyOutput:
    action: RobotAction
    reason: str
    armed: bool
    estop_latched: bool
    telemetry_required: bool = False