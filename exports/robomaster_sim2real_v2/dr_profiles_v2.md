# Sim2Real 域随机化 DR v2 档位说明

> 机器可读配置：[`config/dr_profiles_v2.json`](config/dr_profiles_v2.json)
> 代码：`tasks/robomaster/common/sim2real_v2.py`（后向兼容 v1 `sim2real.py` 三档）。
> 接线入口：`tools/robomaster/eval_dr_avoid.py`、`tools/robomaster/eval_dr_vision.py`。

## 0. 实现状态约定（诚实标注）

| 状态 | 含义 |
|---|---|
| **wired** | 取值在评测 harness 内真正写进环境构造（动作项区间、启动事件参数、出生位姿区间、观测噪声项），参与仿真动力学/观测。 |
| **tensor_equiv** | 只能在观测/动作张量层做张量级等效（亮度/噪声/抖动/电池 sag 等），不改变 MuJoCo 物理模型。 |
| **reserved** | 受当前仿真/XML 结构限制，仅登记为配置项；需后续改 XML / 事件 / 观测管线才能真正生效。 |

三档：`train`（强 DR 训练档）、`eval`（标称坍缩，对照基线）、`robot_conservative`（真机保守档，收紧扰动、下调包络、0..2 步延迟）。

## 1. 底盘动力学与传动

| 项 | 实现位置 | 状态 | train | eval | robot_conservative |
|---|---|---|---|---|---|
| 质量/惯量 α 偏移 | 事件 `dr.pseudo_inertia`，body `base_link` | wired（保守/训练档注入） | (-0.10, 0.10) | 0 | (-0.05, 0.05) |
| 关节阻尼 × | 事件 `dr.joint_damping`，底盘关节 | wired | (0.50, 2.00) | 1.0 | (0.75, 1.30) |
| 关节摩擦 × | XML joint frictionloss（待 Stage-D 辨识） | reserved | (0.90, 1.10) | 1.0 | (0.95, 1.05) |
| 牵引系数（打滑） | `BodyFrameVelocityActionCfg.traction_range` | wired | (0.85, 1.00) | 0.95 | (0.88, 0.98) |
| 麦轮侧移效率 | `lateral_efficiency_range` | wired | (0.80, 1.00) | 0.925 | (0.85, 0.97) |
| 轮系阻尼摩擦 | 动作/速度层张量级粘性折损 | tensor_equiv | (0.90, 1.10) | 1.0 | (0.95, 1.05) |
| 电机一阶滞后 τ (s) | `tau_range_s`（动作项低通） | wired | (0.03, 0.12) | 0.065 | (0.04, 0.10) |
| 动作延迟（步，1 步=0.05s） | `delay_min/max_lag` | wired | 0..3 | 0 | 0..2 |
| 电机死区（m/s, rad/s） | `deadzone_lin/ang` | wired 占位 | 0 | 0 | 0 |
| 限扭缩放 | 张量级力/速度折损 | tensor_equiv | (0.85, 1.00) | 1.0 | (0.95, 1.00) |
| 控制抖动 σ | 动作指令零均值高斯 | tensor_equiv | 0.04 | 0 | 0.02 |

## 2. 云台动力学（本策略不控制云台，参数化登记）

| 项 | 实现位置 | 状态 | train | eval | robot_conservative |
|---|---|---|---|---|---|
| 位置执行器 kp × | XML `act_gyaw/act_gpitch` | reserved | (0.80, 1.20) | 1.0 | (0.90, 1.10) |
| 阻尼 × | 云台关节 damping | reserved | (0.80, 1.20) | 1.0 | (0.90, 1.10) |
| 力程 × | XML forcerange | reserved | (0.90, 1.10) | 1.0 | (0.95, 1.05) |
| 摩擦 | 关节摩擦（待辨识） | reserved | (0.90, 1.10) | 1.0 | (0.95, 1.05) |
| 滞后 τ (s) | 云台位置低通（占位） | tensor_equiv | (0.02, 0.10) | 0 | (0.02, 0.06) |
| 最大转速 | 任务动作项限速 540°/s = 9.4248 rad/s | 登记 | 9.4248 rad/s（恒定上限） | 同左 | 同左 |
| yaw 限位 | 控制 ±250° / 机械 ±270° | 登记 | ±4.3633 / ±4.7124 rad | 同左 | 同左 |
| pitch 限位 | 控制 -20°~+35° / 机械 -24°~+41° | 登记 | (-0.349, 0.611) / (-0.419, 0.716) rad | 同左 | 同左 |

## 3. 视觉退化

### 3.1 已在观测张量层实现（`eval_dr_vision.py` `DriftActor`，张量级等效）

| 项 | 状态 | train | eval | robot_conservative |
|---|---|---|---|---|
| 亮度 brightness | tensor_equiv | (0.80, 1.20) | 1.0 | (0.90, 1.10) |
| 对比度 contrast | tensor_equiv | (0.80, 1.20) | 1.0 | (0.90, 1.10) |
| 饱和度 saturation | tensor_equiv | (0.70, 1.30) | 1.0 | (0.85, 1.15) |
| 伽马 gamma | tensor_equiv | (0.85, 1.15) | 1.0 | (0.90, 1.10) |
| 传感器噪声 σ（0..255 标度） | tensor_equiv | 8.0 | 0 | 4.0 |
| 色温 color temp (K) | tensor_equiv（通道增益占位） | (4500, 8500) | 6500 | (5500, 7500) |
| 白平衡增益 | tensor_equiv | (0.95, 1.05) | 1.0 | (0.95, 1.05) |
| 色偏 color cast | tensor_equiv（逐通道偏移） | (-0.06, 0.06) | 0 | (-0.03, 0.03) |
| 曝光 exposure | tensor_equiv | (0.80, 1.20) | 1.0 | (0.92, 1.08) |

### 3.2 受限/未在本评测实现（reserved，需渲染器层或真机标定）

| 项 | 状态 | 说明 |
|---|---|---|
| 光照方向扰动 | reserved | 需改场景方向光；当前张量层无法改入射方向。 |
| 光照强度/渐变阴影 | reserved | 需改灯光与阴影贴图；仅曝光/亮度张量近似。 |
| 障碍材质颜色抖动 | reserved | 需改 geom rgba / 纹理。 |
| 纹理抖动 | reserved | 需纹理资源。 |
| 径向畸变 | reserved | 需网格重映射；当前未在评测中施加。 |
| 运动模糊 | reserved | 需时域帧混合（多帧积分）。 |
| 低帧率丢帧 | reserved | 需跳帧/保持上一帧策略。 |
| 反光/高光 | reserved | 需渲染材质与环境贴图。 |

## 4. 传感与位姿

| 项 | 实现位置 | 状态 | train | eval | robot_conservative |
|---|---|---|---|---|---|
| 陀螺噪声 σ | 观测项 `base_ang_vel` Unoise | wired | 0.05 | 0 | 0.03 |
| 陀螺零偏 | 观测偏置（占位） | reserved | (-0.02, 0.02) | 0 | (-0.01, 0.01) |
| 加计噪声 σ / 零偏 | 真机 IMU 加计（任务未采） | reserved | 0.05 / (-0.02,0.02) | 0 | 0.02 / (-0.01,0.01) |
| 出生 x / y / yaw | 事件 `reset_avoid_robot_spawn` 参数 | wired | 见 JSON | 0 | 见 JSON |
| 障碍 x 抖动 / 侧偏 | `mdp/avoid.sample_avoid_layouts` 常量 | reserved | ±0.04 m / (0.28,0.33) | 0 / 0.28 | ±0.03 m / (0.29,0.32) |

## 5. 电池与包络

| 项 | 状态 | train | eval | robot_conservative |
|---|---|---|---|---|
| 电压 sag 速度折损 | tensor_equiv | (0.85, 1.00) | 1.0 | (0.95, 1.00) |
| 低电速度地板 | tensor_equiv | 0.70 | 1.0 | 0.85 |
| 低电限扭 | tensor_equiv | (0.85, 1.00) | 1.0 | (0.95, 1.00) |
| 包络 vx / bwd / vy / wz (m/s, rad/s) | 动作裁剪 | wired | 0.50 / 0.36 / 0.40 / 1.50 | 同左 | 同左 |

> 电池曲线、电机发热/温升、编码器量化、麦轮滑移非线性等真机特性未建模，列入 Stage-D 真机辨识清单。
