# 03 · 任务与环境（MDP 设计）

本文件讲 `tasks/robomaster/` 下的六个任务：**观测怎么来、动作怎么执行、奖励怎么给、什么时候终止**。
`world_track_phys` 那条真物理车道是另一套（不走 mjlab manager），见 [04](04_场景与场地建模.md) 与 [05](05_模型与训练管线.md)。

---

## 1. 六个任务一览

| task id | 目标 | 相机 | 动作维 | 观测（actor） | 训练入口 |
|---|---|---|---|---|---|
| `robomaster.flat` | 平地速度跟踪 | 无 | 3 | 本体 + 指令 | `scripts/train.py` |
| `robomaster.avoid` | 蛇形走廊避障（4a） | 无 | 3 | 27 维特权 | `scripts/train.py` |
| `robomaster.vision_avoid` | 相机避障（4b） | 96×54 | 3 | RGB + 少量本体 | `tools/robomaster/train_vision_distill.py` |
| `robomaster.vision_avoid_hard` | 8.1 m 硬走廊（阶段 B） | 96×54 / 224×126 | 3 | RGB (+proprio) | `tools/robomaster/train_vision_distill_hard.py` |
| `robomaster.gimbal` | 云台静态指向（阶段 A） | 无 | 2 | 关节位置 + 目标角 | `scripts/train.py` |
| `robomaster.gimbal_track` | 运动目标跟踪（阶段 C） | 224×126 | 2 | RGB + 云台角/角速度 | `tools/robomaster/train_gimbal_track_distill.py` |

---

## 2. 共用机制：麦轮速度动作项

文件：[tasks/robomaster/common/actions.py](../jumper-main/jumper-main/tasks/robomaster/common/actions.py)

`BodyFrameVelocityActionCfg` 把一个 3 维归一化动作 `(a_x, a_y, a_yaw) ∈ [-1,1]³` 变成底盘速度，并叠了四层"真实感近似"：

| 机制 | 参数 | 作用 |
|---|---|---|
| 速度包络裁剪 | `base_x ∈ [-0.36, 0.5]`、`base_y ∈ ±0.40`、`base_yaw ∈ ±1.5` | 官方规格按比例收窄成安全包络（前进/后退/横移非对称） |
| 侧移效率 | `lateral_efficiency_range=(0.85, 1.0)` | 麦轮横移天生弱于直行 |
| 牵引效率 | `traction_range=(0.90, 1.0)` | 地面附着力不足时的整体折损 |
| 电机一阶滞后 | `tau_range_s=(0.03, 0.10)` | 指令不会瞬间变成轮速 |
| 控制延迟 | `delay_min_lag=0, delay_max_lag=3`（训练）；评估为 0 | 模拟图传/通信延迟 |
| 死区 | `deadzone_lin/ang = 0`（未标定） | 等台架测量后填入 |

> 关键点：这些量**每回合每环境重新采样**，是域随机化的一部分；`play=True` 时全部锁到标称值（`LATERAL_EFFICIENCY_NOMINAL=0.925`、`TRACTION_NOMINAL=0.95`、`MOTOR_TAU_NOMINAL_S=0.065`、延迟 0）。

---

## 3. `robomaster.avoid`（4a 蛇形走廊）

`tasks/robomaster/avoid/env_cfg.py`

**场景**：走廊 `|y| ≤ 0.62 m`（视觉护栏在 ±0.84 m），5 个障碍在 `x = 0.90/1.85/2.80/3.75/4.70 m`，左右交错；终点线 `x = 5.15 m`。

**观测（actor 27 维）**：

| 项 | 维度 | 内容 |
|---|---|---|
| `base_ang_vel` | 3 | IMU 角速度（带均匀噪声 ±0.05 rad/s） |
| `obstacles` | 15 | 5 个障碍 ×（相对位置 2 + 半径 1） |
| `goal` | 3 | 终点单位方向 2 + 归一化距离 1 |
| `corridor` | 3 | `y/0.62`、`sin(yaw)`、`cos(yaw)` |
| `actions` | 3 | 上一帧动作 |

`critic` 30 维 = 上述 + 特权机体线速度 3 维。**4a 不渲染相机**。

**奖励**（框架统一乘 `dt=0.05 s`）：

| 项 | 权重 | 折算 |
|---|---|---|
| progress（世界系前向速度） | +8.0 | 每秒约 +0.4 |
| time_penalty | −0.25 | 每秒 −0.0125 |
| clearance_penalty（<0.07 m 余量平方） | −2.0 | 贴障碍扣分 |
| lane_guidance（偏离连续蛇形赛车线） | −4.0 | 防"换道惩罚悬崖" |
| gate_bonus（每过一个障碍） | +40.0 | 一次性 +2.0 |
| action_rate_l2 | −0.05 | 平滑 |
| collision / out_of_bounds | −120.0 | 一次性 −6 |
| goal_bonus | +600.0 | 一次性 +30 |

**终止**：超时 20 s（评估 60 s）、碰撞、出界（`|y|>0.62`）、到达终点。

**历史意义**：这个任务失败过 3 次，第 4 次（v2.6）才成功。前两次的根因不是策略而是**赛道几何无解**（站距 0.70 m 时相邻膨胀圆间距仅 0~1.4 cm，1.4% 布局物理不可解）。这条经验直接催生了后面所有任务的"几何可行性检查"。

---

## 4. `robomaster.vision_avoid_hard`（阶段 B 硬走廊）

`tasks/robomaster/vision_avoid_hard/{constants,mdp,scene,vision_cfg,env_cfg}.py`

与 4a 的区别：

- 走廊拉长到 **8.10 m**，7 个障碍（`1.05 m` 站距），混合圆柱/细柱/方块/宽板。
- **两段视觉坡道**：因为 v4 XML 是平面滑移模型没有 z/pitch 自由度，坡道是"视觉 + 基于 x 的前向速度衰减因子"，不是真实爬坡。这一点在 README 里明说了。
- 每个环境的布局随机（站距抖动 ±0.05 m、侧偏 0.27–0.33 m、起始侧随机），并带**几何可行性检查**，无解布局直接重采样。
- 学生输入：96×54 RGB（阶段 B 正式评估口径）；阶段 C 用 224×126。

**指标**（`tools/robomaster/eval_vision_avoid_hard.py`）：success / collision / oob / timeout / stall / final_x / min_clearance / max|y| / duration。验收：success ≥95%、collision ≤5%、oob=0。

---

## 5. `robomaster.gimbal`（阶段 A 静态指向）

`tasks/robomaster/gimbal/{env_cfg,mdp/gimbal}.py`

- 动作：2 维归一化**绝对关节位置目标**（yaw、pitch），经 `GimbalPositionActionCfg` 限幅到 ±250° / [−20°, +35°]，每 tick 最多 27°（540°/s × 0.05 s）。
- 观测：云台关节位置/速度、目标在世界系的角度、上一动作。
- 奖励：角度对齐项 + 精度惩罚 + 动作平滑 + 越限惩罚。
- **验收口径很重要**：用**稳态尾段**（tail）误差，不是整段平均。整段均值含起始大偏差瞬态（v4 整段 39.4°），不能用来判断"能不能指哪打哪"。

---

## 6. `robomaster.gimbal_track`（阶段 C 运动目标跟踪）

`tasks/robomaster/gimbal_track/{env_cfg,mdp/gimbal_track}.py`

**目标轨迹**：每环境独立正弦。

| 量 | 范围 |
|---|---|
| yaw | 幅值 55–65°、频率 0.15–0.35 Hz |
| pitch | 中心 −6°、幅值 9–11°、频率 0.10–0.25 Hz，硬限 [−15°, 0°] |
| 距离 | 1.5–2.2 m |
| 起始相位 | yaw 15°、pitch 6°（"已经锁上"起步，因为相机半视场只有约 56°，丢出画面后学生无从观察） |

**为什么 pitch 上限是 0°**：相机只比地面高 0.215 m，球半径 9 cm，目标在 2.2 m 外，pitch 超过约 +3° 球就会埋进地板——这正是历史 bug「球埋地板、学生永远卡在 40°」的根因。

**观测**：
- 教师（低维特权）：云台关节位置/速度、目标角度、角度误差、上一动作。
- 学生（可部署）：224×126 RGB + `proprio`（`[pos_yaw, pos_pitch]`，v4-vel 升级为 `[pos_yaw, pos_pitch, vel_yaw, vel_pitch]`）+ 可选 keypoint 辅助监督。
- **残差结构**：动作 = proprio + 学生预测的残差。给学生一个"保持当前姿势"的先验，把问题化简成"图像 → 方位角"。

**奖励**（`W_ALIGN=5.0`、`W_CENTER=3.0`、`W_PRECISION=-16.0`、`W_LIMIT=-0.5`、`W_TIME=-0.01`、动作平滑 −0.05）。

**指标**：`composite mean`（yaw/pitch 合成角误差）、`in_view_ratio`（目标在视场内比例）、`gate_3deg`（误差 ≤3° 的步数占比）、`over_limit`。验收：composite ≤4°、in_view ≥95%、over_limit <1%。

---

## 7. 域随机化（DR）预设

文件：`tasks/robomaster/common/sim2real.py`、`sim2real_v2.py`

| 档位 | 用途 | 覆盖内容 |
|---|---|---|
| `train` | 训练 | 质量/惯量 ±7%、关节阻尼 0.5–2×、牵引/侧移效率、电机时间常数、动作延迟 0–3 步、IMU 噪声/偏置、出生位姿、障碍布局、观测噪声 |
| `eval` | 评估 | 关闭大部分随机化，固定种子，保证可复现 |
| `robot_conservative` | 真机首传 | 在 eval 基础上再收窄速度包络（`vx ≤ 0.20`、`vy ≤ 0.15`、`wz ≤ 0.60`） |

> 教训：**DR 里的镜像（左右翻转）曾经产生约 12% 左右错样本**，必须按"翻转同时翻转动作符号"处理，否则学生在真机上会反向打舵。

---

## 8. 环境数量与显存（8 GB 单卡的硬约束）

| 场景 | 环境数 | 图像 | 显存行为 |
|---|---|---|---|
| 阶段 A 云台 | 64–128 | 无 | 轻松 |
| 阶段 B 视觉避障 | 32 | 96×54 | 与阶段 C 并发时 Warp CUDA OOM（INC-18） |
| 阶段 C 跟踪 | 32 | 224×126 | 单跑可；buffer 用 uint8 常驻 CPU RAM |
| 真物理七场景 | 8 | 128×72 | 训练时 3 env/scene × 4 场景 |

处理办法（已落地）：图像 buffer 用 `uint8` 放 CPU RAM、`batch ≤ 256`、**同一时间只跑一个训练/评估**、评估与训练不同时占用显存。
