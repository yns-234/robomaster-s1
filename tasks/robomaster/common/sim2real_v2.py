"""Sim2Real 域随机化 DR v2（在 v1 三档基础上的扩展层，后向兼容）。

v1 模块 :mod:`tasks.robomaster.common.sim2real` 提供 train / eval /
robot_conservative 三档基础配置；本模块在**不改动 v1** 的前提下，把下列
真机差距维度纳入统一可开关、可分档的配置：

* 底盘传动：牵引 / 麦轮侧移效率 / 一阶电机滞后 τ / 动作延迟步数 / 死区 /
  轮系阻尼摩擦 / 电机限扭与限速缩放 / 控制抖动；
* 质量惯量 / 关节阻尼 / 关节摩擦（v1 已有，统一列出）；
* 云台动力学：位置执行器 kp / 阻尼 / 力程 / 摩擦 / 滞后 τ / 速度上限
  （540°/s）/ 控制-机械限位差；
* 视觉退化：光照方向 / 强度 / 色温 / 阴影渐变、材质颜色 / 纹理 / 白平衡 /
  色偏、镜头噪声 / 径向畸变 / 曝光 / 伽马 / 运动模糊 / 低帧率 / 反光；
* IMU 噪声 / 零偏（陀螺 + 加速度计）；
* 出生位姿 / 障碍布局；
* 电池电压衰减（sag）与低电限速；
* 速度包络（动作裁剪上限）。

实现状态标注（诚实声明，避免把"配置项"误当成"已进入仿真观测/动力学"）：

* ``wired``：该档取值会被 :func:`apply_to_env_cfg` 真正写进环境构造
  （动作项区间、启动事件参数、出生位姿区间、观测噪声项）。
* ``tensor_equiv``：只能在观测张量层做张量级等效实现（视觉退化、控制抖动、
  电池 sag 等），不改变 MuJoCo 物理模型。
* ``reserved``：受当前仿真/XML 结构限制，仅登记为配置项，需后续改 XML /
  事件 / 观测管线才能真正生效（障碍布局抖动、云台执行器参数、反光/材质等）。

本模块不被任何正在训练的文件 import；导入它不影响 4a/4b 训练。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal

from . import sim2real as v1

PresetName = Literal["train", "eval", "robot_conservative"]

CONTROL_DT_S: float = v1.CONTROL_DT_S  # 0.05 s = 20 Hz，与 constants.py 对齐

# ── 官方云台参数（2026-12 核实，见 constants.py）─────────────────────────────
# yaw 控制 ±250° / 机械 ±270°；pitch 控制 -20°~+35° / 机械 -24°~+41°；
# 最大转速 540°/s。
GIMBAL_YAW_CONTROL_RAD: float = 250.0 * 3.141592653589793 / 180.0
GIMBAL_YAW_MECH_RAD: float = 270.0 * 3.141592653589793 / 180.0
GIMBAL_PITCH_CONTROL_RAD: tuple[float, float] = (
    -20.0 * 3.141592653589793 / 180.0,
    35.0 * 3.141592653589793 / 180.0,
)
GIMBAL_PITCH_MECH_RAD: tuple[float, float] = (
    -24.0 * 3.141592653589793 / 180.0,
    41.0 * 3.141592653589793 / 180.0,
)
GIMBAL_MAX_SPEED_RPS: float = 540.0 * 3.141592653589793 / 180.0


# ── 分节配置 ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ChassisDynamics:
    """底盘动力学 DR（动作项 + 启动事件层，多数可 wired）。"""

    # 质量 / 惯量（dr.pseudo_inertia alpha 偏移）
    mass_inertia_alpha: tuple[float, float]
    # 关节阻尼乘性区间（dr.joint_damping, scale）
    joint_damping_scale: tuple[float, float]
    # 关节摩擦（frictionloss 乘性，reserved：待 XML 标定）
    joint_friction: tuple[float, float]
    # 牵引系数（地面打滑，动作项 traction_range）
    traction: tuple[float, float]
    # 麦轮侧移效率（动作项 lateral_efficiency_range）
    lateral_efficiency: tuple[float, float]
    # 轮系阻尼摩擦（张量级等效：在 achieved 速度上叠加粘性折损，tensor_equiv）
    wheel_damping_friction: tuple[float, float]
    # 电机一阶滞后 τ（s，动作项 tau_range_s）
    motor_tau_s: tuple[float, float]
    # 动作延迟（步，动作项 delay_min/max_lag；1 步 = CONTROL_DT_S）
    delay_min_steps: int
    delay_max_steps: int
    delay_distribution: Literal["uniform", "gamma"]
    # 电机死区（m/s, rad/s；动作项 deadzone）
    deadzone_lin: float
    deadzone_ang: float
    # 电机限扭 / 限速缩放（张量级等效：对 achieved 指令力/速度乘性折损）
    torque_limit_scale: tuple[float, float]
    # 控制抖动（动作指令叠加零均值高斯噪声，rad/s 或 m/s 等效，tensor_equiv）
    control_jitter_std: float


@dataclass(frozen=True)
class GimbalDynamics:
    """云台 DR（当前任务策略不控制云台；参数化登记，reserved 待执行器/XML 接入）。"""

    enabled: bool
    # 位置执行器 kp / 阻尼 / 力程 / 摩擦 乘性区间
    kp_scale: tuple[float, float]
    damping_scale: tuple[float, float]
    forcerange_scale: tuple[float, float]
    friction: tuple[float, float]
    # 云台一阶滞后 τ（s，tensor_equiv 占位）
    tau_s: tuple[float, float]
    # 最大转速上限（rad/s），标称 540°/s
    velocity_limit_rps: float
    # 控制 / 机械限位（rad，只读登记，来自官方参数）
    yaw_control_rad: float
    yaw_mech_rad: float
    pitch_control_rad: tuple[float, float]
    pitch_mech_rad: tuple[float, float]


@dataclass(frozen=True)
class VisionDriftV2:
    """视觉 DR（张量级等效为主；渲染器层项标注 reserved）。"""

    enabled: bool
    # 已有张量 photometric（brightness/contrast/saturation/gamma/noise）
    brightness_range: tuple[float, float]
    contrast_range: tuple[float, float]
    saturation_range: tuple[float, float]
    gamma_range: tuple[float, float]
    noise_std: float
    # 新增：色温 / 白平衡 / 色偏（张量 RGB 通道增益与偏移，tensor_equiv）
    color_temp_range: tuple[float, float]
    white_balance_gain: tuple[float, float]
    color_cast: tuple[float, float]
    # 光照方向 / 强度 / 阴影渐变（reserved：需改渲染场景灯光/材质）
    light_dir_jitter_deg: tuple[float, float]
    light_intensity_range: tuple[float, float]
    shadow_gradient: tuple[float, float]
    # 材质颜色 / 纹理（reserved：需改 geom rgba / 纹理）
    obstacle_color_jitter: bool
    texture_jitter: bool
    # 镜头：径向畸变 / 曝光 / 运动模糊 / 低帧率 / 反光
    radial_distortion: tuple[float, float]
    exposure_range: tuple[float, float]
    motion_blur_sigma: float
    low_frame_rate_drop: int
    reflection_jitter: bool


@dataclass(frozen=True)
class ImuNoise:
    gyro_noise: float
    gyro_bias: tuple[float, float]
    accel_noise: float
    accel_bias: tuple[float, float]


@dataclass(frozen=True)
class SpawnLayout:
    spawn_x: tuple[float, float]
    spawn_y: tuple[float, float]
    spawn_yaw: tuple[float, float]
    obstacle_x_jitter: float
    obstacle_side_offset: tuple[float, float]


@dataclass(frozen=True)
class BatteryModel:
    """电池电压衰减 / 低电限速（张量级等效，tensor_equiv）。"""

    enabled: bool
    # 电压 sag 造成的最大速度折损区间（0~1，相对标称）
    voltage_sag_scale: tuple[float, float]
    # 低电允许的最低速度地板（相对标称包络）
    low_speed_floor: float
    # 低电限扭区间（相对标称力程）
    torque_derating: tuple[float, float]


@dataclass(frozen=True)
class Envelope:
    max_lin_vel_mps: float
    max_lin_vel_bwd_mps: float
    max_lin_vel_lat_mps: float
    max_ang_vel_rps: float


@dataclass(frozen=True)
class Sim2RealProfileV2:
    name: str
    description: str
    chassis: ChassisDynamics
    gimbal: GimbalDynamics
    vision: VisionDriftV2
    imu: ImuNoise
    spawn: SpawnLayout
    battery: BatteryModel
    envelope: Envelope

    # ── v1 兼容访问器（把 v2 字段平铺到 v1 同名键）───────────────────────────
    def legacy_dict(self) -> dict:
        c = self.chassis
        return {
            "mass_inertia_alpha": c.mass_inertia_alpha,
            "joint_damping_scale": c.joint_damping_scale,
            "joint_friction": c.joint_friction,
            "traction": c.traction,
            "lateral_efficiency": c.lateral_efficiency,
            "motor_tau_s": c.motor_tau_s,
            "delay_min_steps": c.delay_min_steps,
            "delay_max_steps": c.delay_max_steps,
            "delay_distribution": c.delay_distribution,
            "imu_gyro_noise": self.imu.gyro_noise,
            "imu_gyro_bias": self.imu.gyro_bias,
            "spawn_x": self.spawn.spawn_x,
            "spawn_y": self.spawn.spawn_y,
            "spawn_yaw": self.spawn.spawn_yaw,
            "obstacle_x_jitter": self.spawn.obstacle_x_jitter,
            "obstacle_side_offset": self.spawn.obstacle_side_offset,
            "max_lin_vel_mps": self.envelope.max_lin_vel_mps,
            "max_lin_vel_bwd_mps": self.envelope.max_lin_vel_bwd_mps,
            "max_lin_vel_lat_mps": self.envelope.max_lin_vel_lat_mps,
            "max_ang_vel_rps": self.envelope.max_ang_vel_rps,
        }

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "chassis": asdict(self.chassis),
            "gimbal": asdict(self.gimbal),
            "vision": asdict(self.vision),
            "imu": asdict(self.imu),
            "spawn": asdict(self.spawn),
            "battery": asdict(self.battery),
            "envelope": asdict(self.envelope),
            "legacy": self.legacy_dict(),
        }


# ── 三档 v2 预设（数值对齐 v1；新增维度按档位松紧展开）────────────────────────
def _build(name: PresetName) -> Sim2RealProfileV2:
    b = v1.get_profile(name)
    nominal = name == "eval"

    chassis = ChassisDynamics(
        mass_inertia_alpha=b.mass_inertia_alpha,
        joint_damping_scale=b.joint_damping_scale,
        joint_friction=b.joint_friction,
        traction=b.traction,
        lateral_efficiency=b.lateral_efficiency,
        wheel_damping_friction=(1.0, 1.0) if nominal else ((0.95, 1.05) if name == "robot_conservative" else (0.90, 1.10)),
        motor_tau_s=b.motor_tau_s,
        delay_min_steps=b.delay_min_steps,
        delay_max_steps=b.delay_max_steps,
        delay_distribution=b.delay_distribution,
        deadzone_lin=0.0,
        deadzone_ang=0.0,
        torque_limit_scale=(1.0, 1.0) if nominal else ((0.95, 1.0) if name == "robot_conservative" else (0.85, 1.0)),
        control_jitter_std=0.0 if nominal else (0.02 if name == "robot_conservative" else 0.04),
    )

    gimbal = GimbalDynamics(
        enabled=not nominal,
        kp_scale=(1.0, 1.0) if nominal else ((0.9, 1.1) if name == "robot_conservative" else (0.8, 1.2)),
        damping_scale=(1.0, 1.0) if nominal else ((0.9, 1.1) if name == "robot_conservative" else (0.8, 1.2)),
        forcerange_scale=(1.0, 1.0) if nominal else ((0.95, 1.05) if name == "robot_conservative" else (0.9, 1.1)),
        friction=(1.0, 1.0) if nominal else ((0.95, 1.05) if name == "robot_conservative" else (0.9, 1.1)),
        tau_s=(0.0, 0.0) if nominal else ((0.02, 0.06) if name == "robot_conservative" else (0.02, 0.10)),
        velocity_limit_rps=GIMBAL_MAX_SPEED_RPS,
        yaw_control_rad=GIMBAL_YAW_CONTROL_RAD,
        yaw_mech_rad=GIMBAL_YAW_MECH_RAD,
        pitch_control_rad=GIMBAL_PITCH_CONTROL_RAD,
        pitch_mech_rad=GIMBAL_PITCH_MECH_RAD,
    )

    if nominal:
        vision = VisionDriftV2(
            enabled=False,
            brightness_range=(1.0, 1.0), contrast_range=(1.0, 1.0),
            saturation_range=(1.0, 1.0), gamma_range=(1.0, 1.0), noise_std=0.0,
            color_temp_range=(6500.0, 6500.0), white_balance_gain=(1.0, 1.0),
            color_cast=(0.0, 0.0), light_dir_jitter_deg=(0.0, 0.0),
            light_intensity_range=(1.0, 1.0), shadow_gradient=(0.0, 0.0),
            obstacle_color_jitter=False, texture_jitter=False,
            radial_distortion=(0.0, 0.0), exposure_range=(1.0, 1.0),
            motion_blur_sigma=0.0, low_frame_rate_drop=0, reflection_jitter=False,
        )
        imu = ImuNoise(gyro_noise=0.0, gyro_bias=(0.0, 0.0), accel_noise=0.0, accel_bias=(0.0, 0.0))
        spawn = SpawnLayout(spawn_x=(0.0, 0.0), spawn_y=(0.0, 0.0), spawn_yaw=(0.0, 0.0),
                           obstacle_x_jitter=0.0, obstacle_side_offset=b.obstacle_side_offset)
        battery = BatteryModel(enabled=False, voltage_sag_scale=(1.0, 1.0), low_speed_floor=1.0,
                               torque_derating=(1.0, 1.0))
    else:
        tight = name == "robot_conservative"
        vision = VisionDriftV2(
            enabled=True,
            brightness_range=(0.90, 1.10) if tight else (0.80, 1.20),
            contrast_range=(0.90, 1.10) if tight else (0.80, 1.20),
            saturation_range=(0.85, 1.15) if tight else (0.70, 1.30),
            gamma_range=(0.90, 1.10) if tight else (0.85, 1.15),
            noise_std=4.0 if tight else 8.0,
            color_temp_range=(5500.0, 7500.0) if tight else (4500.0, 8500.0),
            white_balance_gain=(0.95, 1.05),
            color_cast=(-0.03, 0.03) if tight else (-0.06, 0.06),
            light_dir_jitter_deg=(-10.0, 10.0) if tight else (-25.0, 25.0),
            light_intensity_range=(0.90, 1.10) if tight else (0.75, 1.25),
            shadow_gradient=(0.0, 0.05) if tight else (0.0, 0.12),
            obstacle_color_jitter=True, texture_jitter=True,
            radial_distortion=(0.0, 0.02) if tight else (0.0, 0.05),
            exposure_range=(0.92, 1.08) if tight else (0.80, 1.20),
            motion_blur_sigma=0.4 if tight else 1.0,
            low_frame_rate_drop=1 if tight else 2,
            reflection_jitter=True,
        )
        imu = ImuNoise(
            gyro_noise=b.imu_gyro_noise, gyro_bias=b.imu_gyro_bias,
            accel_noise=0.02 if tight else 0.05,
            accel_bias=(-0.01, 0.01) if tight else (-0.02, 0.02),
        )
        spawn = SpawnLayout(
            spawn_x=b.spawn_x, spawn_y=b.spawn_y, spawn_yaw=b.spawn_yaw,
            obstacle_x_jitter=b.obstacle_x_jitter, obstacle_side_offset=b.obstacle_side_offset,
        )
        battery = BatteryModel(
            enabled=True,
            voltage_sag_scale=(0.95, 1.0) if tight else (0.85, 1.0),
            low_speed_floor=0.85 if tight else 0.70,
            torque_derating=(0.95, 1.0) if tight else (0.85, 1.0),
        )

    envelope = Envelope(
        max_lin_vel_mps=b.max_lin_vel_mps,
        max_lin_vel_bwd_mps=b.max_lin_vel_bwd_mps,
        max_lin_vel_lat_mps=b.max_lin_vel_lat_mps,
        max_ang_vel_rps=b.max_ang_vel_rps,
    )

    return Sim2RealProfileV2(name=name, description=b.description, chassis=chassis,
                             gimbal=gimbal, vision=vision, imu=imu, spawn=spawn,
                             battery=battery, envelope=envelope)


_PRESETS: dict[str, Sim2RealProfileV2] = {n: _build(n) for n in v1.list_presets()}


def get_profile_v2(name: str) -> Sim2RealProfileV2:
    if name not in _PRESETS:
        raise KeyError(f"未知 DR v2 预设 {name!r}；可用：{sorted(_PRESETS)}")
    return _PRESETS[name]


def list_presets_v2() -> list[str]:
    return sorted(_PRESETS)


# ── 环境构造接线（dry inspect 时返回 applied/skipped 清单）────────────────────
def apply_to_env_cfg(env_cfg, profile: Sim2RealProfileV2, task: str = "avoid") -> dict:
    """把 v2 档取值写进已构造的 env_cfg（不改动训练文件，只在评测 harness 内改副本）。

    返回 ``{"wired": [...], "tensor_equiv": [...], "reserved": [...]}``，
    每项为 ``{"key": ..., "location": ..., "value": ...}``。
    """
    wired: list[dict] = []
    tensor_equiv: list[dict] = []
    reserved: list[dict] = []

    c = profile.chassis
    act = env_cfg.actions["chassis_vel"]
    for key, val in (
        ("traction_range", c.traction),
        ("lateral_efficiency_range", c.lateral_efficiency),
        ("tau_range_s", c.motor_tau_s),
        ("delay_min_lag", c.delay_min_steps),
        ("delay_max_lag", c.delay_max_steps),
        ("deadzone_lin", c.deadzone_lin),
        ("deadzone_ang", c.deadzone_ang),
    ):
        setattr(act, key, val)
        wired.append({"key": f"chassis.{key}", "location": "BodyFrameVelocityActionCfg", "value": list(val) if isinstance(val, tuple) else val})

    # 启动事件：质量惯量 / 关节阻尼（play=True 默认未挂，评测 DR 时按需注入）。
    from mjlab.envs.mdp import dr
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from .constants import CHASSIS_JOINTS

    if any(x != 0.0 for x in c.mass_inertia_alpha) or c.joint_damping_scale != (1.0, 1.0):
        env_cfg.events["dr_mass_inertia"] = EventTermCfg(
            mode="startup", func=dr.pseudo_inertia,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
                    "alpha_range": c.mass_inertia_alpha},
        )
        env_cfg.events["dr_damping"] = EventTermCfg(
            mode="startup", func=dr.joint_damping,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=CHASSIS_JOINTS),
                    "ranges": c.joint_damping_scale, "operation": "scale"},
        )
        wired.append({"key": "chassis.mass_inertia_alpha", "location": "event dr_mass_inertia",
                      "value": list(c.mass_inertia_alpha)})
        wired.append({"key": "chassis.joint_damping_scale", "location": "event dr_damping",
                      "value": list(c.joint_damping_scale)})
    else:
        reserved.append({"key": "chassis.mass/damping", "location": "event layer",
                         "value": "nominal: 未注入质量/阻尼事件"})

    # 出生位姿（reset 事件参数）
    spawn_ev = env_cfg.events["reset_avoid_robot_spawn"]
    spawn_ev.params["x_range"] = profile.spawn.spawn_x
    spawn_ev.params["y_range"] = profile.spawn.spawn_y
    spawn_ev.params["yaw_range"] = profile.spawn.spawn_yaw
    wired.append({"key": "spawn.pose", "location": "event reset_avoid_robot_spawn",
                  "value": {"x": list(profile.spawn.spawn_x), "y": list(profile.spawn.spawn_y),
                            "yaw": list(profile.spawn.spawn_yaw)}})

    # IMU 陀螺噪声（观测项 Unoise）
    ang_term = env_cfg.observations["actor"].terms["base_ang_vel"]
    ang_term.noise.n_min = -profile.imu.gyro_noise
    ang_term.noise.n_max = profile.imu.gyro_noise
    wired.append({"key": "imu.gyro_noise", "location": "obs base_ang_vel noise",
                  "value": profile.imu.gyro_noise})

    # 仅登记、当前未真正进仿真的项
    reserved.append({"key": "spawn.obstacle_layout", "location": "mdp/avoid.sample_avoid_layouts 常量",
                     "value": {"x_jitter": profile.spawn.obstacle_x_jitter,
                               "side_offset": list(profile.spawn.obstacle_side_offset)}})
    reserved.append({"key": "gimbal.*", "location": "XML position actuators / 任务动作项",
                     "value": "策略不控制云台；kp/阻尼/力程/摩擦/τ/限位为配置登记"})
    reserved.append({"key": "vision.light/material/reflection", "location": "渲染场景灯光/材质",
                     "value": "需渲染器层改场景；当前仅张量 photometric 可生效"})
    tensor_equiv.append({"key": "chassis.wheel_damping_friction", "location": "动作/速度层张量级折损",
                         "value": list(c.wheel_damping_friction)})
    tensor_equiv.append({"key": "chassis.torque_limit_scale", "location": "限扭张量级折损",
                         "value": list(c.torque_limit_scale)})
    tensor_equiv.append({"key": "chassis.control_jitter_std", "location": "动作指令高斯噪声",
                         "value": c.control_jitter_std})
    tensor_equiv.append({"key": "battery.*", "location": "速度/限扭张量级等效",
                         "value": profile.battery.to_dict() if hasattr(profile.battery, "to_dict") else asdict(profile.battery)})
    tensor_equiv.append({"key": "vision.tensor_drift", "location": "观测张量 photometric/噪声/畸变",
                         "value": "brightness/contrast/saturation/gamma/noise/color/曝光/模糊/降帧"})

    return {"wired": wired, "tensor_equiv": tensor_equiv, "reserved": reserved}


def describe_markdown(profile: Sim2RealProfileV2) -> str:
    d = profile.to_dict()
    lines = [
        f"### DR v2 预设：`{profile.name}`", "", profile.description, "",
        "| 分组 | 项 | 取值 | 实现状态 |", "|---|---|---|---|",
    ]
    c = d["chassis"]
    for k, label in (
        ("mass_inertia_alpha", "质量/惯量 α"), ("joint_damping_scale", "关节阻尼 ×"),
        ("joint_friction", "关节摩擦 ×"), ("traction", "牵引系数"),
        ("lateral_efficiency", "侧移效率"), ("wheel_damping_friction", "轮系阻尼摩擦"),
        ("motor_tau_s", "电机 τ (s)"), ("torque_limit_scale", "限扭缩放"),
        ("control_jitter_std", "控制抖动 σ"),
    ):
        lines.append(f"| 底盘 | {label} | `{c[k]}` | wired/tensor |")
    lines.append(f"| 底盘 | 延迟 {c['delay_min_steps']}..{c['delay_max_steps']} 步 | `{c['delay_distribution']}` | wired |")
    g = d["gimbal"]
    lines.append(f"| 云台 | kp/阻尼/力程/摩擦/τ | `{g['kp_scale']}`/`{g['damping_scale']}`/`{g['forcerange_scale']}`/`{g['friction']}`/`{g['tau_s']}` | reserved |")
    lines.append(f"| 云台 | 限位/限速 | yaw ±{g['yaw_control_rad']:.2f} rad 控制 / ±{g['yaw_mech_rad']:.2f} 机械；pitch {g['pitch_control_rad']} / {g['pitch_mech_rad']}；≤{g['velocity_limit_rps']:.2f} rad/s | 登记 |")
    v = d["vision"]
    lines.append(f"| 视觉 | 光度/噪声 | brightness `{v['brightness_range']}`, contrast `{v['contrast_range']}`, sat `{v['saturation_range']}`, gamma `{v['gamma_range']}`, noise σ={v['noise_std']} | tensor |")
    lines.append(f"| 视觉 | 色温/白平衡/色偏/曝光/畸变/模糊/降帧 | `{v['color_temp_range']}`/`{v['white_balance_gain']}`/`{v['color_cast']}`/`{v['exposure_range']}`/`{v['radial_distortion']}`/σ={v['motion_blur_sigma']}/drop={v['low_frame_rate_drop']} | tensor |")
    lines.append(f"| 视觉 | 光照/阴影/材质/反光 | dir `{v['light_dir_jitter_deg']}`, intensity `{v['light_intensity_range']}`, shadow `{v['shadow_gradient']}`, color={v['obstacle_color_jitter']}, texture={v['texture_jitter']}, reflection={v['reflection_jitter']} | reserved |")
    im = d["imu"]
    lines.append(f"| IMU | 陀螺噪声/偏置；加计噪声/偏置 | σ={im['gyro_noise']} `{im['gyro_bias']}`；σ={im['accel_noise']} `{im['accel_bias']}` | wired/reserved |")
    s = d["spawn"]
    lines.append(f"| 布局 | 出生 x/y/yaw；障碍抖动/侧偏 | `{s['spawn_x']}`/`{s['spawn_y']}`/`{s['spawn_yaw']}`；±{s['obstacle_x_jitter']} m, `{s['obstacle_side_offset']}` | wired/reserved |")
    b = d["battery"]
    lines.append(f"| 电池 | sag/地板/限扭 | `{b['voltage_sag_scale']}` / {b['low_speed_floor']} / `{b['torque_derating']}` | tensor |")
    e = d["envelope"]
    lines.append(f"| 包络 | vx/vy/wz | {e['max_lin_vel_bwd_mps']}..{e['max_lin_vel_mps']} / ±{e['max_lin_vel_lat_mps']} / ±{e['max_ang_vel_rps']} m/s·rad/s | wired |")
    return "\n".join(lines)


def _self_check() -> None:
    for name in list_presets_v2():
        p = get_profile_v2(name)
        for sec in ("chassis", "gimbal", "vision", "imu", "spawn", "battery", "envelope"):
            obj = getattr(p, sec)
            for fld in ("mass_inertia_alpha", "joint_damping_scale", "joint_friction", "traction",
                        "lateral_efficiency", "motor_tau_s"):
                if hasattr(obj, fld):
                    lo, hi = getattr(obj, fld)
                    if hi < lo:
                        raise AssertionError(f"{name}.{sec}.{fld} 区间非法")
        if p.chassis.delay_max_steps < p.chassis.delay_min_steps:
            raise AssertionError(f"{name} 延迟步数非法")
        if p.envelope.max_lin_vel_mps <= 0 or p.envelope.max_ang_vel_rps <= 0:
            raise AssertionError(f"{name} 速度包络必须为正")


def write_json(out_path: Path) -> None:
    payload = {
        "schema": "robomaster_sim2real_dr_v2/1",
        "control_dt_s": CONTROL_DT_S,
        "gimbal_limits": {
            "yaw_control_rad": GIMBAL_YAW_CONTROL_RAD,
            "yaw_mech_rad": GIMBAL_YAW_MECH_RAD,
            "pitch_control_rad": list(GIMBAL_PITCH_CONTROL_RAD),
            "pitch_mech_rad": list(GIMBAL_PITCH_MECH_RAD),
            "max_speed_rps": GIMBAL_MAX_SPEED_RPS,
        },
        "profiles": {n: get_profile_v2(n).to_dict() for n in list_presets_v2()},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _self_check()
    import argparse

    ap = argparse.ArgumentParser(description="DR v2 配置自查 + 导出 JSON")
    ap.add_argument("--json", type=Path, default=None, help="写出配置 JSON 的路径")
    args = ap.parse_args()
    for n in list_presets_v2():
        print(describe_markdown(get_profile_v2(n)))
    if args.json:
        write_json(args.json)
        print(f"[dr-v2] wrote {args.json}")
