"""Sim2Real 域随机化（DR）预设：train / eval / 真机保守 三档。

本模块是 **Batch-4a 之后新增的独立 DR 层**，刻意不修改正在训练的
`tasks/robomaster/avoid/*`、`common/mdp/avoid.py`、`common/scene_obstacles.py`、
`common/ppo.py`、`common/constants.py` 与任何 `tools/`、`scripts/`、`rl/` 文件。
它只提供：

1. 一份结构化的 DR 配置（数据类 + 三档预设）；
2. 把配置翻译成现有 `BodyFrameVelocityActionCfg` 与 mujoco `dr` 事件参数的函数；
3. 一份 Markdown 描述，供部署/标定文档引用。

覆盖的随机化维度（对照真机 S1 的已知约束）：

| 维度 | 字段 | 对应现有机制 |
|---|---|---|
| 底盘质量 / 惯量 | `mass_inertia_alpha` | `mjlab.envs.mdp.dr.pseudo_inertia`（`alpha_range`） |
| 关节阻尼 | `joint_damping_scale` | `mjlab.envs.mdp.dr.joint_damping`（`ranges`, `operation="scale"`） |
| 关节摩擦（占位） | `joint_friction` | 预留：后续在 XML / 事件里改 `frictionloss` |
| 牵引系数（地面打滑） | `traction` | `BodyFrameVelocityActionCfg.traction_range` |
| 麦轮侧移效率 | `lateral_efficiency` | `BodyFrameVelocityActionCfg.lateral_efficiency_range` |
| 电机时间常数 | `motor_tau_s` | `BodyFrameVelocityActionCfg.tau_range_s`（一阶滞后） |
| 动作延迟（0..N 步） | `delay_min_steps` / `delay_max_steps` / `delay_distribution` | `BodyFrameVelocityActionCfg.delay_min_lag` / `delay_max_lag` |
| IMU 陀螺噪声 / 零偏 | `imu_gyro_noise` / `imu_gyro_bias` | 观测项噪声 + 真机偏置占位 |
| 初始位姿随机化 | `spawn_x` / `spawn_y` / `spawn_yaw` | reset 事件的位姿区间 |
| 障碍布局随机化 | `obstacle_x_jitter` / `obstacle_side_offset` | `reset_avoid_obstacles` 采样区间 |
| 观测传感器噪声 | `obs_noise_scale` | 观测项比例扰动（占位） |
| 速度包络 | `max_lin_*` / `max_ang_*` | 动作裁剪上限（真机保守档收窄） |

────────────────────────────────────────────────────────────────────────────
如何接入现任务（**补丁建议，不在本仓库实际改动训练文件**）
────────────────────────────────────────────────────────────────────────────
在 `tasks/robomaster/avoid/env_cfg.py` 训练分支（`play=False`）内，把现有写死的
区间替换为 `get_profile("train")` 取出的值，核心只有两行：

```python
from ..common.sim2real import get_profile
_dr = get_profile("train")   # 评测用 "eval"；真机上机前演练用 "robot_conservative"

lateral_eff_range = _dr.lateral_efficiency
traction_range = _dr.traction
tau_range = _dr.motor_tau_s
delay_max = _dr.delay_max_steps
```

事件层（质量/惯量、阻尼）同理：用 `dr_event_params(_dr)` 返回的 `alpha_range`、
`ranges` 填 `EventTermCfg.params`。`eval` 档位所有区间坍缩到标称值、延迟为 0、
零偏为 0，与现有 `play=True` 行为一致；`robot_conservative` 档位把速度包络
压到约 0.7×，延迟上限 2 步，供真机上机前的保守演练。

注意：本模块不被任何训练文件 import，导入它不会影响正在运行的 4a 训练。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

PresetName = Literal["train", "eval", "robot_conservative"]

# 控制步长（秒），与 common/constants.py 的 CONTROL_DT_S 对齐；延迟步数 × dt = 延迟秒。
CONTROL_DT_S: float = 0.05


@dataclass(frozen=True)
class Sim2RealProfile:
    """一套完整的 Sim2Real DR 配置。

    所有 `tuple[float, float]` 区间：训练时按区间逐环境采样；`eval` 档位两端相等
    （标称值）；`robot_conservative` 档位区间收窄、包络下调。
    """

    name: str
    description: str

    # ── 动力学：质量 / 惯量 / 阻尼 / 摩擦 ────────────────────────────────────
    #: 相对标称质量与惯量的比例偏移（alpha 偏移，dr.pseudo_inertia alpha_range）。
    mass_inertia_alpha: tuple[float, float]
    #: 关节阻尼乘性区间（dr.joint_damping, operation="scale"）。
    joint_damping_scale: tuple[float, float]
    #: 关节摩擦（frictionloss）乘性区间；占位，待 XML 标定后启用。
    joint_friction: tuple[float, float]

    # ── 底盘传动：牵引 / 侧移效率 / 电机滞后 ────────────────────────────────
    #: 牵引系数：vx/vy 达到指令速度的效率（地面打滑占位）。
    traction: tuple[float, float]
    #: 麦轮侧移效率：vy 相对 vx 的额外折损（滚轮打滑占位）。
    lateral_efficiency: tuple[float, float]
    #: 电机 + 传动一阶滞后时间常数 τ（s）。
    motor_tau_s: tuple[float, float]

    # ── 通信 / 控制延迟 ────────────────────────────────────────────────────
    delay_min_steps: int
    delay_max_steps: int
    delay_distribution: Literal["uniform", "gamma"]

    # ── 传感器：IMU 噪声 / 零偏 ─────────────────────────────────────────────
    #: 陀螺角速度均匀噪声 ±（rad/s）。
    imu_gyro_noise: float
    #: 陀螺零偏漂移区间（rad/s）；eval 为 0。
    imu_gyro_bias: tuple[float, float]

    # ── 初始位姿随机化（环境局部坐标）───────────────────────────────────────
    spawn_x: tuple[float, float]
    spawn_y: tuple[float, float]
    spawn_yaw: tuple[float, float]

    # ── 障碍布局随机化 ──────────────────────────────────────────────────────
    #: 障碍 x 站位抖动半宽（m，±）。
    obstacle_x_jitter: float
    #: 障碍相对中心线的侧偏区间（m）。
    obstacle_side_offset: tuple[float, float]

    # ── 观测噪声（比例扰动，占位）───────────────────────────────────────────
    obs_noise_scale: float

    # ── 速度包络（动作裁剪上限，m/s, rad/s）───────────────────────────────
    max_lin_vel_mps: float
    max_lin_vel_bwd_mps: float
    max_lin_vel_lat_mps: float
    max_ang_vel_rps: float

    # ── 派生工具 ───────────────────────────────────────────────────────────
    def action_cfg_kwargs(self) -> dict:
        """翻译成 `BodyFrameVelocityActionCfg` 可直接接收的关键字参数。"""
        return {
            "delay_min_lag": int(self.delay_min_steps),
            "delay_max_lag": int(self.delay_max_steps),
            "lateral_efficiency_range": self.lateral_efficiency,
            "traction_range": self.traction,
            "tau_range_s": self.motor_tau_s,
        }

    def dr_event_params(self) -> dict:
        """翻译成 mujoco `dr` 事件参数（质量/惯量、阻尼）。"""
        return {
            "pseudo_inertia_alpha_range": self.mass_inertia_alpha,
            "joint_damping_ranges": self.joint_damping_scale,
            "joint_damping_operation": "scale",
        }

    def limits(self) -> dict:
        """动作裁剪包络（body frame）。"""
        return {
            "vx": (-self.max_lin_vel_bwd_mps, self.max_lin_vel_mps),
            "vy": (-self.max_lin_vel_lat_mps, self.max_lin_vel_lat_mps),
            "wz": (-self.max_ang_vel_rps, self.max_ang_vel_rps),
        }

    def to_dict(self) -> dict:
        return asdict(self)


# ── 三档预设 ────────────────────────────────────────────────────────────────
# 标称基线取自 common/constants.py（Batch-2 拟真参数）：
#   traction 0.90-1.00 / lateral 0.85-1.00 / tau 0.03-0.10 s / 延迟 0-3 步。
# train 档在基线之上把质量惯量、阻尼、摩擦、IMU 偏置、位姿/布局抖动一并放开；
# eval 档全部坍缩到标称；robot_conservative 档收窄扰动、下调包络，供真机演练。

_PRESETS: dict[str, Sim2RealProfile] = {
    "train": Sim2RealProfile(
        name="train",
        description="强 DR 训练档：放开动力学/传动/延迟/传感/位姿/布局扰动，覆盖真机到仿真的差距。",
        mass_inertia_alpha=(-0.10, 0.10),
        joint_damping_scale=(0.5, 2.0),
        joint_friction=(0.9, 1.1),
        traction=(0.85, 1.00),
        lateral_efficiency=(0.80, 1.00),
        motor_tau_s=(0.03, 0.12),
        delay_min_steps=0,
        delay_max_steps=3,
        delay_distribution="uniform",
        imu_gyro_noise=0.05,
        imu_gyro_bias=(-0.02, 0.02),
        spawn_x=(-0.15, 0.0),
        spawn_y=(-0.08, 0.08),
        spawn_yaw=(-0.15, 0.15),
        obstacle_x_jitter=0.04,
        obstacle_side_offset=(0.28, 0.33),
        obs_noise_scale=0.02,
        max_lin_vel_mps=0.50,
        max_lin_vel_bwd_mps=0.36,
        max_lin_vel_lat_mps=0.40,
        max_ang_vel_rps=1.50,
    ),
    "eval": Sim2RealProfile(
        name="eval",
        description="标称评测档：所有区间坍缩到标称值，延迟 0、零偏 0，与 play=True 行为一致。",
        mass_inertia_alpha=(0.0, 0.0),
        joint_damping_scale=(1.0, 1.0),
        joint_friction=(1.0, 1.0),
        traction=(0.95, 0.95),
        lateral_efficiency=(0.925, 0.925),
        motor_tau_s=(0.065, 0.065),
        delay_min_steps=0,
        delay_max_steps=0,
        delay_distribution="uniform",
        imu_gyro_noise=0.0,
        imu_gyro_bias=(0.0, 0.0),
        spawn_x=(0.0, 0.0),
        spawn_y=(0.0, 0.0),
        spawn_yaw=(0.0, 0.0),
        obstacle_x_jitter=0.0,
        obstacle_side_offset=(0.28, 0.28),
        obs_noise_scale=0.0,
        max_lin_vel_mps=0.50,
        max_lin_vel_bwd_mps=0.36,
        max_lin_vel_lat_mps=0.40,
        max_ang_vel_rps=1.50,
    ),
    "robot_conservative": Sim2RealProfile(
        name="robot_conservative",
        description="真机保守演练档：扰动区间收窄、速度包络约 0.7×，延迟上限 2 步；上机前先在该档跑通仿真。",
        mass_inertia_alpha=(-0.05, 0.05),
        joint_damping_scale=(0.75, 1.30),
        joint_friction=(0.95, 1.05),
        traction=(0.88, 0.98),
        lateral_efficiency=(0.85, 0.97),
        motor_tau_s=(0.04, 0.10),
        delay_min_steps=0,
        delay_max_steps=2,
        delay_distribution="uniform",
        imu_gyro_noise=0.03,
        imu_gyro_bias=(-0.01, 0.01),
        spawn_x=(-0.08, 0.0),
        spawn_y=(-0.05, 0.05),
        spawn_yaw=(-0.10, 0.10),
        obstacle_x_jitter=0.03,
        obstacle_side_offset=(0.29, 0.32),
        obs_noise_scale=0.01,
        max_lin_vel_mps=0.35,
        max_lin_vel_bwd_mps=0.25,
        max_lin_vel_lat_mps=0.28,
        max_ang_vel_rps=1.00,
    ),
}


def get_profile(name: str) -> Sim2RealProfile:
    """按名字取 DR 预设；未知名字报错并列出可用档位。"""
    if name not in _PRESETS:
        raise KeyError(
            f"未知 DR 预设 {name!r}；可用：{sorted(_PRESETS)}"
        )
    return _PRESETS[name]


def list_presets() -> list[str]:
    return sorted(_PRESETS)


def describe_markdown(profile: Sim2RealProfile) -> str:
    """生成该档位的 Markdown 摘要（供部署/标定文档引用）。"""
    d = profile.to_dict()
    lines = [
        f"### DR 预设：`{profile.name}`",
        "",
        profile.description,
        "",
        "| 维度 | 区间 / 值 |",
        "|---|---|",
    ]
    for key, label in [
        ("mass_inertia_alpha", "质量/惯量 α 偏移"),
        ("joint_damping_scale", "关节阻尼（×）"),
        ("joint_friction", "关节摩擦（×，占位）"),
        ("traction", "牵引系数"),
        ("lateral_efficiency", "麦轮侧移效率"),
        ("motor_tau_s", "电机时间常数 τ (s)"),
        ("imu_gyro_noise", "IMU 陀螺噪声 ±(rad/s)"),
        ("imu_gyro_bias", "IMU 陀螺零偏 (rad/s)"),
        ("spawn_x", "出生 x (m)"),
        ("spawn_y", "出生 y (m)"),
        ("spawn_yaw", "出生 yaw (rad)"),
        ("obstacle_x_jitter", "障碍 x 抖动 ±(m)"),
        ("obstacle_side_offset", "障碍侧偏 (m)"),
        ("obs_noise_scale", "观测比例噪声（占位）"),
    ]:
        lines.append(f"| {label} | `{d[key]}` |")
    lines += [
        f"| 动作延迟 | {profile.delay_min_steps}..{profile.delay_max_steps} 步 "
        f"（分布：{profile.delay_distribution}，1 步 = {CONTROL_DT_S * 1000:.0f} ms） |",
        "| 速度包络 | "
        f"vx ∈ [{profile.max_lin_vel_bwd_mps}, {profile.max_lin_vel_mps}] m/s，"
        f"vy ∈ ±{profile.max_lin_vel_lat_mps} m/s，"
        f"wz ∈ ±{profile.max_ang_vel_rps} rad/s |",
        "",
    ]
    return "\n".join(lines)


# ── 静态自查（不启动训练、不碰 GPU）─────────────────────────────────────────
def _self_check() -> None:
    for name in list_presets():
        p = get_profile(name)
        for fld in (
            "mass_inertia_alpha",
            "joint_damping_scale",
            "joint_friction",
            "traction",
            "lateral_efficiency",
            "motor_tau_s",
            "imu_gyro_bias",
            "spawn_x",
            "spawn_y",
            "spawn_yaw",
            "obstacle_side_offset",
        ):
            lo, hi = getattr(p, fld)
            if hi < lo:
                raise AssertionError(f"{name}.{fld} 区间非法：{(lo, hi)}")
        if p.delay_max_steps < p.delay_min_steps:
            raise AssertionError(f"{name} 延迟步数非法")
        if p.max_lin_vel_mps <= 0 or p.max_ang_vel_rps <= 0:
            raise AssertionError(f"{name} 速度包络必须为正")


if __name__ == "__main__":
    _self_check()
    for name in list_presets():
        print(describe_markdown(get_profile(name)))
