# RoboMaster S1 真机适配层设计文档（仿真—真机统一接口契约）v1

> **文档性质**：离线设计文档。本次调研为**只读**：未修改任何源码、v4 资产、训练脚本或训练产物；未连接真机，未执行 adb / root / 串口 / 网络控制 / 固件烧录，未下发任何运动指令。
> **编写日期**：2026-12-21。**适用对象**：电脑外置大脑（PC 进程）↔ RoboMaster S1 的仿真—真机统一适配层。
> **现役模型**：`assets\robomaster\robomaster_s1_v4_cad.xml`（v4 CAD 资产；5 关节 / 5 执行器，接口与 v2/v3 相同）。本阶段底盘前/后装甲灯环改为正中单环，**不影响关节、执行器与接口契约**。
> **环境隔离硬约束**：仿真环境 `.venv-sim`（PyTorch / MuJoCo / onnxruntime）；真机 SDK 环境为独立 `.venv-s1`（Python 3.8–3.9 + official robomaster），**严禁混装**（来源：`D:\robomaster project\GEMINI.md` 第 10 行）。

---

## 实现状态更新（2026-12-21 15:xx，覆盖文中旧的“仅骨架/未导出”描述）

- **已实现并通过离线测试（25/25）**：`deploy/robomaster/run_s1.py`（`doctor` / `live-check` / `drive`）、`runtime/{protocols,safety,keyboard,adapters,policies,app,doctor}.py`、兼容入口 `bridge/s1_bridge.py` 与 `adb_sdk_route/sdk_bridge.py`；路线 A `RealSdkAdapter` 已具备真实 SDK 连接/相机/遥测/底盘/云台/零速/急停/断开实现（假 SDK 全链路测试通过）；路线 B 固件安全结构修正但**未编译未烧录**。
- **云台 ONNX 已导出**：`exports/robomaster_sim2real_v3/gimbal_track_onnx_single` 与 `gimbal_track_onnx_stack2`，onnx.checker 通过，torch vs ORT max_abs 1.19e-7 / 2.98e-7；与 `bridge/onnx_policy.py` 的 `GimbalOnnxHook` 对齐，CPU 推理测试通过。
- **仍然未验证/未达标（详见 `exports/robomaster_sim2real_v3/REAL_ROBOT_READINESS_AUDIT.md`）**：真车未接、SDK 未开通、40923 未验证、云台 sign/零位/相机颜色未标定、真实延迟/急停距离未测；云台跟踪 20 场评估 5.302°/5.341° > 4° 目标；4a 依赖外部 27 维观测；4b/云台 sim2real 未验证；路线 B 无 wz 通道、ch6 编码占位、固件未编译。本文以下“设计契约/风险矩阵”仍然有效，但“尚未实现/未导出”的旧状态以本块为准。

---

## 0. 摘要与现状声明

- 当前真机**未接通、官方 SDK 未开通、无任何真机验证**（来源：`D:\robomaster project\exports\robomaster_sim2real_v2\README.md` 第 3 行；`REAL_ROBOT_PLAN.md` 第 3 行）。
- 已存在的 sim2real 产物：4a 低维避障 ONNX（27→3）、4b 视觉学生 ONNX（3×54×96→3）、路线 B SBus+ESP32 桥接骨架、路线 A 明文 SDK 骨架（`--connect` 禁用）、DR v2 三档配置、阶跃响应与离线校验报告。
- 本设计在既有产物之上，定义一套**仿真与真机同构（isomorphic）的适配层接口**：上层策略（ONNX 推理 / 遥操作）只面对统一的 canonical 观测字典与动作字典；`SimAdapter` 接 MuJoCo 仿真，`RealSdkAdapter`（路线 A）与 `RealSbusAdapter`（路线 B）接真机。真机未就绪前，适配层只在离线单测与干跑（dry-run）下运行。
- 文中每条常量均标注来源文件与行号；凡只能从官方公开资料或长期记录推断、真机尚未证实的接口，统一标注 **【待真机验证】**；已由仓库代码 / 配置文件确认的标注 **【代码确认】**。

---

## 1. 模型输入（观测）契约

### 1.1 观测总览（按现役可部署策略分契约）

| 策略契约 | 观测形态 | 维度 | 频率 | 归一化 | 来源 |
|---|---|---|---|---|---|
| 4a 低维避障 `robomaster.avoid` | 低维向量（特权量） | 27 | 20 Hz（每拍 50 ms） | 观测归一化已烘进 ONNX 图，**部署侧不要再归一化一次** | `exports\robomaster_sim2real\avoid_onnx\layout.json` 第 18–62 行；`tools\robomaster\export_onnx_avoid.py` 第 102–124 行 |
| 4b 视觉避障 `robomaster.vision_avoid` | 相机 RGB 图像 | `[1,3,54,96]`（NCHW，H=54, W=96） | 20 Hz | 像素 /255 → [0,1]，NCHW；学生无观测归一化层，**不要再次标准化** | `exports\robomaster_sim2real_v2\vision_onnx\layout_vision.json` 第 15–27 行 |
| 云台跟踪 `gimbal_track`（学生，尚未导出 ONNX） | 图像 + proprio 向量 | 图像默认 224×126（蒸馏 CLI）；proprio 6 维（`proprio_dim=2/4/6` 取前导通道） | 20 Hz | 位置按控制范围半宽归一化；速度按 2.5 rad/s 归一化 | `tasks\robomaster\gimbal_track\env_cfg.py` 第 184–194 行；`tools\robomaster\train_gimbal_track_distill.py` 第 255–264、329–337 行 |

> 说明：4a 的 `obstacles / goal / corridor` 是**教师特权量**，真机不可直接测量；真机自主运行时应由视觉模型（4b）或定位模块输出等价量，或回退遥操作（来源：`layout.json` 第 31–46 行；`deploy\robomaster\bridge\s1_bridge.py` 第 16–17 行）。

### 1.2 4a 低维观测 27 维逐项契约（`[0:27]`，float32）

| 区间 | 项 | 维数 | 含义 | 单位 / 范围 | 仿真来源 | 真机来源（待验证） |
|---|---|---|---|---|---|---|
| `[0:3]` | `base_ang_vel` | 3 | 底盘 body frame 角速度 `[ωx, ωy, ωz]`；任务只用 ωz（偏航） | rad/s；body frame；训练噪声均匀 ±0.05 rad/s | `tasks\robomaster\common\mdp\observations.py` 第 54–64 行；噪声常量 `common\constants.py` 第 65 行 | S1 IMU 陀螺角速度（rad/s），body frame；**轴向与符号上机前核对**【待真机验证】 |
| `[3:18]` | `obstacles` | 15 | 5 个障碍在 body frame 的相对量，每障碍 `(dx/4, dy/4, r/0.3)` | 无量纲归一化 | `tasks\robomaster\common\mdp\avoid.py`（`avoid_obstacle_rel_b`） | 特权量，真机需视觉/测距等价重建【待真机验证】 |
| `[18:21]` | `goal` | 3 | 目标方向单位向量 + 归一化距离 `(goal_x, 0, …)` | 无量纲 | `avoid.py`（`avoid_goal_rel_b`） | 定位/导航模块提供【待真机验证】 |
| `[21:24]` | `corridor` | 3 | 走廊状态 `(y/half_width, sin yaw, cos yaw)` | 无量纲 | `avoid.py`（`avoid_corridor_rel`） | 定位模块提供【待真机验证】 |
| `[24:27]` | `actions` | 3 | 上一拍策略**原始输出** `a_{t-1}`；首拍填 `[0,0,0]` | 无量纲 ∈ [-1,1] | `mdp.last_action` | 桥接层记忆上一拍 ONNX 原始输出（与仿真同构）【代码确认】 |

### 1.3 4b 视觉观测契约

- 张量：`[N, 3, H, W] = [1, 3, 54, 96]`，RGB 通道顺序；值域 `[0,1]`，由 uint8 帧 `/255` 得到（`layout_vision.json` 第 18–26 行；`deploy\robomaster\bridge\onnx_policy.py` 第 103–116 行）。
- 真机帧链路：真机原始帧（官方 FHD 1920×1080@30，见 §2）→ 等比缩放/裁切到 96×54 → `/255` → HWC→CHW → 送 ONNX。**禁止再做均值方差标准化**（`layout_vision.json` 第 26 行）。
- 仿真渲染 DR：亮度/对比/饱和/伽马/噪声/色偏/梯度光照在张量层施加；仿射平移/旋转/镜像/径向畸变在图像空间施加；训练开启、play/eval 关闭（`tasks\robomaster\vision_avoid_hard\vision_cfg.py` 第 39–62、103–172 行）。

### 1.4 云台 proprio 编码器观测（2 维角度为核心，扩展 4 / 6 维）

云台任务 `gimbal_track` 的 `proprio` 组顺序固定为：

```
[ pos_yaw, pos_pitch, vel_yaw, vel_pitch, act_yaw, act_pitch ]
```

（来源：`tasks\robomaster\gimbal_track\env_cfg.py` 第 184–190 行；`train_gimbal_track_distill.py` 第 258–260 行。）

| 通道 | 含义 | 单位 / 归一化 | 仿真接口（代码确认） | 真机接口（待验证） |
|---|---|---|---|---|
| `pos_yaw`（核心 2 维之一） | 云台偏航角 | 归一化 `qpos_yaw / YAW_CTRL 半宽`，YAW 半宽 = 250° = 4.3633 rad | `gimbal_track\mdp\gimbal_track.py` 第 254–262 行 | 真机云台电机编码器偏航角读数【待真机验证】 |
| `pos_pitch`（核心 2 维之一） | 云台俯仰角 | 归一化 `(qpos_pitch − PITCH 中位)/PITCH 半宽`；PITCH 控制范围 -20°~+35°，中位 +7.5°，半宽 27.5° | 同上 | 真机云台电机编码器俯仰角读数【待真机验证】 |
| `vel_yaw` | 云台偏航角速度 | 归一化 `qvel_yaw / 2.5`（rad/s） | 第 265–285 行，`_VEL_NORM = 2.5` | 真机编码器速度环反馈【待真机验证】 |
| `vel_pitch` | 云台俯仰角速度 | 归一化 `qvel_pitch / 2.5` | 同上 | 同上【待真机验证】 |
| `act_yaw` | 上一拍偏航指令 | 无量纲 ∈ [-1,1] | `mdp.last_action` | 桥接层记忆【代码确认】 |
| `act_pitch` | 上一拍俯仰指令 | 无量纲 ∈ [-1,1] | 同上 | 同上【代码确认】 |

> 旧 `proprio_dim=2/4` checkpoint 只取前导通道；新学生按实际 `proprio_dim` 切片（`train_gimbal_track_distill.py` 第 255–264 行）。适配层必须按策略契约里登记的 `proprio_dim` 组装，不得多喂/少喂通道。
> 静态指针对照任务 `robomaster.gimbal` 的 actor 观测为 10 维：`joint_pos(2) + joint_vel(2) + target_angles(2) + target_error(2) + last_action(2)`（`tasks\robomaster\gimbal\env_cfg.py` 第 7–10 行）。

### 1.5 观测采样频率与时序

- 策略控制频率 **20 Hz**（`control_dt = 0.05 s`）；仿真物理步长 `0.005 s`，`decimation = 10`（`common\constants.py` 第 31–33 行；`layout.json` 第 12–17 行；`deploy\robomaster\bridge\config_v2.json` 第 9–11 行）。
- 每拍时序：取传感器帧 → 组装 canonical 观测 → 策略前向 → 安全层裁剪 → 下发指令。`actions` 项回填上一拍**原始输出**（未乘 scale），与仿真 `mdp.last_action` 口径一致（`layout.json` 第 47–52、54–61 行）。

---

## 2. 相机：分辨率、FOV、内参/外参与真机图传对齐

### 2.1 官方相机规格（2026-12 核实，登记到常量）

| 项 | 官方值 | 仿真取值 | 状态 |
|---|---|---|---|
| 对角 FOV | 120° | 120° 对角，16:9，按 `camera_fovy_from_diagonal_fov()` 换算 MuJoCo 垂直 fovy | 数值对齐；**畸变未建模**【代码确认 FOV 数值；待真机验证畸变】 |
| 传感器 | 1/4" CMOS 5 MP | 未建感光模型 | 占位 |
| 视频 | 1920×1080 @30 fps | 学生输入 96×54（16:9）；预览 640×360（16:9） | 需上机缩放/裁切 |
| 拍照 | 2560×1440 | 不使用 | — |

来源：`common\constants.py` 第 79–100 行；`exports\robomaster_sim2real_v2\README.md` 第 62–69 行；`MODEL_FIDELITY.md` 第 22 行。

### 2.2 仿真相机外参（挂载位姿，v4 CAD 实测锚点）

| 参数 | 取值 | 来源 |
|---|---|---|
| 相机名 | `front_camera` | `constants.py` 第 94 行 |
| 挂载父体 | `robot/gimbal_pitch_link`（随云台俯仰/偏航一起转动） | `constants.py` 第 95 行 |
| 挂载位置 `CAMERA_POS_IN_HEAD` | `(0.068, 0.0, 0.050)` m（云台俯仰连杆坐标系；镜片物理中心 CAD 测量为 `(0.061, 0, 0.0375)`，镜面前沿 x=0.067；渲染锚点在镜面前方 1 mm、边框上沿） | `constants.py` 第 86–91、96 行；v4 XML 第 15–16 行注释 |
| 下俯角 `CAMERA_PITCH_DOWN_DEG` | 10.0°（绕 +Y 向下） | `constants.py` 第 97、117–135 行 |
| 渲染分辨率 | 学生输入 96×54；常量预览 640×360 | `vision_cfg.py` 第 65–66 行；`constants.py` 第 99–100 行 |
| 垂直 fovy 换算 | `tan(vertical/2) = tan(diag/2) / sqrt(1 + aspect²)` | `constants.py` 第 103–114 行 |

### 2.3 真机图传对齐方式（差距与备选）

| 对齐项 | 仿真现状 | 真机对齐方案 | 状态 |
|---|---|---|---|
| 取流链路 | MuJoCo 渲染张量 | 优先试机身内置相机流直传电脑；**能否直传 = 硬件待验证**。备选：外接 USB 摄像头 / ESP32 摄像头装前置位，电脑取 USB 帧 | 【待真机验证】 |
| 分辨率 | 96×54（CNN 下采样后） | 真机 1080p30 帧 → 等比缩放/裁切到 96×54；先确认缩放后画质可用 | 【待真机验证】 |
| FOV | 120° 对角（换算 fovy） | 真机镜头实际 FOV / 径向畸变系数待支架阶段标定；当前仿真未建模桶形/枕形畸变 | 【待真机验证】 |
| 挂载位姿 | 占位 CAD 锚点 `(0.068,0,0.050)`、10° 下俯 | 真机镜头相对云台转轴的平移/俯仰偏差待标定；若用外接摄像头需重新标定外参 | 【待真机验证】 |
| 色彩 | 纯色/材质渲染 | 真机自动曝光、白平衡、降噪、锐化、反光高光链路未对齐；DR 仅张量级近似 | 【待真机验证】 |
| 帧率 | 20 Hz 策略拍 | 真机相机 30 fps 出流；适配层按 20 Hz 取最新帧（必要时跳帧/保持上一帧），延迟与降帧待上机测量 | 【待真机验证】 |

> 内参（焦距 fx/fy、主点 cx/cy、畸变 k1/k2/p1/p2）在仿真中由 fovy + 画幅隐式给定；真机必须在支架阶段用棋盘格标定，并存入标定记录（模板见 §11）。**当前仓库内不存在真机相机内参文件**【代码确认】。

---

## 3. 控制频率、动作归一化、关节限位与速度/加速度限制

### 3.1 控制时序（仿真与真机统一）

| 参数 | 值 | 来源 |
|---|---|---|
| 物理步长 `physics_dt` | 0.005 s | `common\constants.py` 第 31 行；`layout.json` 第 15 行 |
| 抽稀 `decimation` | 10 | `constants.py` 第 32 行；`config_v2.json` 第 11 行 |
| 策略控制周期 `control_dt` | 0.05 s（20 Hz） | `constants.py` 第 33 行；`config_v2.json` 第 9–10 行 |
| 动作延迟保守假设 | 2 步（≈0.10 s）；DR 档训练延迟 0–3 步，保守档 0–2 步 | `config_v2.json` 第 12–13 行；`dr_profiles_v2.md` 第 28 行 |

### 3.2 底盘动作契约（3 维，body frame 速度控制）

| 通道 | 名称 | 单位 | 含义/符号约定 | scale（×raw） | 缩放后裁剪区间 |
|---|---|---|---|---|---|
| 0 | `vx` | m/s | 前为正（+X 前） | 0.50 | [-0.36, +0.50] |
| 1 | `vy` | m/s | 左为正（+Y 左） | 0.50 | [-0.40, +0.40] |
| 2 | `wz` | rad/s | 逆时针为正（+yaw CCW） | 1.50 | [-1.50, +1.50] |

映射公式：`body_cmd[i] = clip(raw_action[i] * scale[i], clip_after_scale[i])`；`raw_action ∈ [-1,1]`（ONNX 输出已在图内裁剪到 [-1,1]）。
来源：`layout.json` 第 63–103 行；`layout_vision.json` 第 28–61 行；`onnx_policy.py` 第 41–52 行；仿真动作裁剪 `avoid\env_cfg.py` 第 176–180 行。

**底盘速度包络（仿真训练包络 vs 官方极速）**：

| 轴向 | 官方极速（DJI 规格） | 仿真低速包络 | 来源 |
|---|---|---|---|
| 前进 | 3.5 m/s | 0.50 m/s | `constants.py` 第 37–41 行 |
| 后退 | 2.5 m/s | 0.36 m/s（≈0.5 × 2.5/3.5） | `constants.py` 第 42 行 |
| 横移 | 2.8 m/s | ±0.40 m/s（麦轮横移偏弱） | `constants.py` 第 43 行 |
| 偏航 | ≈600 °/s（≈10.47 rad/s） | ±1.50 rad/s | `constants.py` 第 44 行 |

- 单位换算：真机速度接口若用 `deg/s`，`wz(rad/s) × 57.2957795 = deg/s`（`layout.json` 第 117 行；`layout_vision.json` 第 65 行）。
- 仿真动作项内的传动等效：牵引系数（vx/vy）、侧移效率（仅 vy）、一阶电机滞后 τ、死区；训练按区间采样，play/eval 取标称值（`common\actions.py` 第 162–174 行；`constants.py` 第 51–57 行）。

### 3.3 云台动作契约（2 维，位置控制）

| 关节 | 执行器 | 控制类型 | 控制限位 | 机械限位 | 来源 |
|---|---|---|---|---|---|
| `gimbal_yaw` | `act_gyaw` | 位置 | ±250°（±4.3633 rad） | ±270°（±4.7124 rad） | `constants.py` 第 72–73 行；v4 XML 第 78–79、105 行 |
| `gimbal_pitch` | `act_gpitch` | 位置 | -20° ~ +35°（-0.3491 ~ +0.6109 rad） | -24° ~ +41°（-0.4189 ~ +0.7156 rad） | `constants.py` 第 74–75 行；v4 XML 第 86–87、106 行 |

- 动作映射：`target = offset + action * scale`，再裁剪进控制限位；每步目标位移不得超过 `GIMBAL_MAX_STEP_RAD = 540°/s × 0.05 s ≈ 0.4712 rad/step`（`common\mdp\gimbal.py` 第 152–175 行；`constants.py` 第 76–77 行）。
- 云台最大转速：540 °/s（9.4248 rad/s）；仿真位置执行器 `kp=8.0`，力程 ±5（v4 XML 第 105–106 行）。
- 方向约定：正 yaw 转头向 +Y（左）；正 pitch 绕 +Y 使头**向下**，头前向单位向量 `f = (cos p·cos y, cos p·sin y, -sin p)`（`gimbal.py` 第 5–13、62–67 行）。

### 3.4 速度/加速度限制汇总（真机安全层默认值）

| 层级 | vx (m/s) | vy (m/s) | wz (rad/s) | 来源 |
|---|---|---|---|---|
| 首次上机/支架悬空包络 | ≤0.20 | ≤0.15 | ≤0.60 | `config_v2.json` 第 19–24 行；`REAL_ROBOT_PLAN.md` 第 119、136 行 |
| 标定通过后保守包络 | ≤0.50 | ≤0.40 | ≤1.50 | `config_v2.json` 第 25–30 行；`REAL_ROBOT_PLAN.md` 第 139 行 |
| 云台转速 | 540 °/s 上限；每步 ≤0.4712 rad | 同左 | 同左 | `constants.py` 第 76–77 行 |
| 加速度/加加速度 | 仿真未显式建模；真机安全层需限速变化率（每拍指令增量上限），标定后回填 | — | — | 设计项【待真机验证】 |

> 仿真底盘为平面滑动+偏航模型，无垂向/侧倾 DoF；真机打滑、溜车、侧滑属未建模项（见 §10）。

---

## 4. 观测编码器接口与时间同步 / 延迟补偿

### 4.1 仿真侧编码器接口（代码确认）

| 量 | 仿真读取路径 | 来源 |
|---|---|---|
| 底盘位置/速度 | 直接由 `base_x / base_y / base_yaw` 的 `qpos / qvel` 计算 body frame  twist（平面模型无 freejoint，根体 `cvel` 恒零，故不用框架自带 base 速度项） | `common\mdp\observations.py` 第 36–64 行 |
| 云台位置 | `asset.data.joint_pos` 的 `gimbal_yaw / gimbal_pitch` 两通道 | `gimbal_track.py` 第 254–262 行 |
| 云台速度 | `asset.data.joint_vel` 两通道 | `gimbal_track.py` 第 265–271 行 |
| 上一拍动作 | `mdp.last_action`（策略原始输出） | 各任务 `env_cfg.py` 观测项 |

### 4.2 真机侧编码器 / 传感器接口（待验证，禁止编造不存在的 SDK 方法）

| 量 | 拟用接口 | 状态 |
|---|---|---|
| 底盘角速度（ωz） | 路线 A 明文 SDK 的 IMU 陀螺读数（body frame）；路线 B 无回传，PC 读不到 | 【待真机验证】SDK 是否开放 IMU 回传、轴向/符号待核对 |
| 云台 yaw/pitch 角度 | 路线 A SDK 云台角度读数；若 SDK 只给位置指令不给反馈，则需从电机编码器读取 | 【待真机验证】 |
| 云台 yaw/pitch 速度 | 编码器速度反馈或由位置差分得到 | 【待真机验证】 |
| 里程计/位姿 | 路线 A 若开放底盘里程计则取用；否则视觉/定位模块重建 | 【待真机验证】 |
| 相机帧 | 内置相机流（直传待验证）或外接 USB 摄像头帧 | 【待真机验证】 |

> 路线 B（SBus+ESP32）**无回传**：电量、碰撞、实际速度 PC 均读不到，只能靠外部观察与标定记录（`deploy\robomaster\bridge\sbus_link.py` 第 17–18 行；`s1_bridge.py` 第 14–15 行）。

### 4.3 时间同步与延迟补偿

- **节拍基准**：桥接服务以 PC 单调时钟 `time.monotonic()` 为心跳与节拍基准，20 Hz 固定周期（`s1_bridge.py` 第 243–253 行；`is_stale` 见 `sbus_link.py` 第 167–172 行）。
- **延迟假设**：DR 保守档动作延迟 0–2 步、中位 2 步 ≈ 0.10 s；桥接按 2 步作为缓冲/看门狗保守假设（`config_v2.json` 第 12–13 行；`RISK_MATRIX.md` R9）。
- **真机待标定**：命令下发到机身开始动作的前/横/偏航延迟各测 3 次取中位；期望 50–150 ms，超过 150 ms 先查链路（`CALIBRATION.md` 第 41–45、70 行）。延迟补偿手段（设计项，真机标定后启用）：
  1. 观测时间戳打标，指令与帧按时间戳对齐；
  2. 对速度指令做与实测延迟匹配的前瞻/保持；
  3. 若延迟超阈值，降速并回退遥操作（`RISK_MATRIX.md` R9）。
- **时钟域**：路线 A Wi-Fi 链路需确认机身回传帧的时间戳口径；路线 B 无回传，延迟只在命令侧测量。真机时钟同步方式【待真机验证】。

---

## 5. 参数配置项清单

### 5.1 部署配置 JSON（`deploy\robomaster\bridge\config_v2.json`）

| 配置段 | 字段 | 当前值 | 含义 | 来源行 |
|---|---|---|---|---|
| 路由 | `route` | `"A"` | A=明文 SDK（主，默认禁用）；B=SBus+ESP32（备用）；C=CAN/ROS2（不推荐） | 第 4–5 行 |
| 阶段 | `stage` / `allow_real_hardware` | `offline_preparation` / `false` | 离线阶段禁止接真机 | 第 6–7 行 |
| 节拍 | `control_hz` / `control_dt` / `decimation` | 20.0 / 0.05 / 10 | 策略频率、周期、抽稀 | 第 9–11 行 |
| 延迟 | `action_delay_assumption_steps` | 2 | 保守延迟步数（≈0.10 s） | 第 12 行 |
| 心跳 | `heartbeat_timeout_s` / `estop_on_timeout` | 0.25 / true | 失联 250 ms 归零失能 | 第 15–16 行 |
| 包络 | `limits_first_upload` | vx 0.20 / vy 0.15 / wz 0.60 | 首步慢速包络 | 第 19–24 行 |
| 包络 | `limits_conservative` | vx 0.50 / vy 0.40 / wz 1.50 | 标定后保守包络 | 第 25–30 行 |
| 日志 | `log_dir` / `log_format` / `log_fields` | `logs/robomaster_s1/bridge` / jsonl / 九字段 | 复盘日志字段 | 第 32–34 行 |
| 策略 | `policy.mode` | `teleop` | teleop / lowdim_onnx / vision_onnx | 第 36–38 行 |
| 策略 | `policy.lowdim / policy.vision` | ONNX 与 layout 路径 | 4a / 4b 模型与契约 | 第 39–46 行 |
| 路线 A | `route_a.robot_ip` / `hotspot_password` / `conn_type` / `local_ip` / `sdk_port` | 192.168.2.1 / 12341234 / sta / 空串 / 40923 | STA 连接参数；40923 默认不通 | 第 49–56 行 |
| 路线 B | `route_b.transport` / `serial` / `udp` | null（dry-run）；串口 115200；UDP 4210 | 传输层 | 第 70–76 行 |
| 安全 | `safety.default_disarmed` / `soft_estop_latched` / `no_fire_command` | true / true / true | 默认失能、急停锁存、禁开火 | 第 78–83 行 |

### 5.2 仿真常量（`tasks\robomaster\common\constants.py`）

| 常量 | 值 | 用途 | 行 |
|---|---|---|---|
| `CHASSIS_JOINTS / CHASSIS_ACTUATORS` | `base_x,base_y,base_yaw` / `act_bx,act_by,act_byaw` | 底盘关节/执行器名 | 21–22 |
| `GIMBAL_JOINTS / GIMBAL_ACTUATORS` | `gimbal_yaw,gimbal_pitch` / `act_gyaw,act_gpitch` | 云台关节/执行器名 | 24–25 |
| `SIM_TIMESTEP_S / SIM_DECIMATION / CONTROL_DT_S` | 0.005 / 10 / 0.05 | 仿真节拍 | 31–33 |
| `MAX_LIN_VEL_MPS / BWD / LAT` | 0.50 / 0.36 / 0.40 | 底盘速度包络 | 41–43 |
| `MAX_ANG_VEL_RPS` | 1.50 | 偏航包络 | 44 |
| `LATERAL_EFFICIENCY / TRACTION / MOTOR_TAU` 区间与标称 | 见 §3.2 | 传动 DR | 51–57 |
| `IMU_ANG_VEL_NOISE` | 0.05 rad/s | 陀螺观测噪声 | 65 |
| `GIMBAL_YAW/PITCH_CONTROL/MECH_RAD`、`GIMBAL_MAX_SPEED_RPS` | 见 §3.3 | 云台限位与转速 | 72–77 |
| `CAMERA_*` | 见 §2.2 | 相机外参/FOV/画幅 | 94–100 |

### 5.3 环境变量

| 变量 | 取值 | 作用 | 来源 |
|---|---|---|---|
| `ROBOMASTER_MODEL` | `v1` / `v2` / `v3` / `v4`，默认 `v4` | 选择现役 S1 XML 资产，不改代码即可回滚 | `common\assets.py` 第 44–54 行；`vision_avoid_hard\constants.py` 第 30–31 行 |

### 5.4 标定记录参数（`deploy\robomaster\calibration_template.json`）

`meta`（日期/操作员/SN/固件/环境）、`axis_sign_check`（三轴与云台方向符号）、`speed_mapping`（前/横/偏航 命令-实测比值）、`latency`（三轴延迟 ms）、`floor_friction`（打滑/跑偏）、`estop`（制动距离/响应时间/超时 fail-safe 验证）、`battery`、`adopted_limits`（回填桥接限速）、`open_issues`、`operator_signoff`。

---

## 6. 安全停机 / 限位保护

### 6.1 安全状态机

```
                ┌──────────────┐  连接成功 + 自检通过 + 人工 ARM
                │  DISARMED    │ ───────────────────────────────▶ ┌──────────────┐
                │  (默认失能)  │                                  │   ARMED/RUN  │
                └──────────────┘                                  └──────┬───────┘
                   ▲   ▲   ▲                                            │  │  │
                   │   │   └────────────────────── 超时/越限/急停/断连 ─┘  │  │
                   │   └────────────── 人工清除急停且现场安全 ◀──────────────┘  │
                   └──────────────────────── 人工断电 / 回退安全状态 ◀─────────┘

触发任一保护条件 → 指令归零、ch7 失能、云台回中/保持中位 → 记录 JSONL → 必须人工确认后才能重新 ARM
```

状态定义（与 `s1_bridge.py` 第 207–215、260–264 行对应）：

| 状态 | 条件 | 输出 |
|---|---|---|
| `SAFE / DISARMED` | 未 ARM，或急停锁存，或超时，或未连接 | 零指令、失能；云台中位 |
| `ARMED / RUN` | 已 ARM、未急停、心跳新鲜、指令在包络内 | 策略/遥操作指令经安全层裁剪后下发 |
| `ESTOP` | 软急停触发（锁存）或心跳超时 | 归零失能；需人工按 `c` 清除 |

### 6.2 保护条件与处置

| 保护项 | 触发判据（默认） | 处置 | 来源 |
|---|---|---|---|
| 通信超时（看门狗） | 距上一有效指令 > `heartbeat_timeout_s = 0.25 s` | 归零失能，`reason=heartbeat_timeout` | `config_v2.json` 第 15–17 行；`s1_bridge.py` 第 211–212 行；`sbus_link.py` 第 167–172 行 |
| 软件急停 | 键盘 Space / 策略异常 / 人工触发 | 急停锁存，归零失能；按 `c` 且现场安全后清除 | `s1_bridge.py` 第 128–131、209–210 行 |
| 角度越限 | 云台目标超出控制限位（yaw ±250°；pitch -20°~+35°） | 裁剪到限位内；逼近机械限位（±270° / -24°~+41°）报警/停指令 | `gimbal.py` 第 152–175 行；`constants.py` 第 72–75 行 |
| 速度上限 | `vx/vy/wz` 超出当前包络（首步 / 保守两档） | 逐轴裁剪到包络；超界指令不进入传输层 | `config_v2.json` 第 19–30 行；`onnx_policy.py` 第 47–50 行 |
| 动作增量/加速度 | 每拍指令增量超设计阈值（标定后回填） | 限幅斜率；防抖 | 设计项【待真机验证】 |
| 断连回中 | 链路断开 / 进程退出 / 异常 | `_fail_safe()` 发送归零失能包；云台回中位 | `s1_bridge.py` 第 254–264 行 |
| 硬件急停 | 人手断电/拔电池；路线 B 另有 ESP32 按键 fail-safe | 立即断电，人员避让 | `REAL_ROBOT_PLAN.md` 第 33–36 行；`RISK_MATRIX.md` R11 |
| 禁开火 | 策略/桥接不生成任何发射通道 | 路线 B 无开火通道；路线 A 不发发射指令 | `config_v2.json` 第 81–82 行；`RISK_MATRIX.md` R14 |

### 6.3 三重急停路径

1. **软件急停**：桥接服务锁存急停位，指令归零失能（键盘 Space / 策略异常）。
2. **失联看门狗**：心跳超时 250 ms 一律归零失能。
3. **硬件急停/断电**：人手切断机身电源 / 拔电池；路线 B 另有 ESP32 按键 + 看门狗 fail-safe。
（来源：`REAL_ROBOT_PLAN.md` 第 33–36 行。）

### 6.4 日志复盘字段

每拍写 JSONL：`ts, source, reason, vx, vy, wz, enable, estop, channels`（`config_v2.json` 第 32–34 行；`s1_bridge.py` 第 225–231 行；日志统计工具 `tools\robomaster\calibrate_s1.py` 第 67–95 行）。

---

## 7. 仿真—真机统一适配层设计（设计稿，尚未实现为代码）

> 本节为**接口设计**：当前仓库内只有路线 B 桥接骨架与路线 A 骨架，尚无统一 `Adapter` 抽象。下列模块/伪代码是上机前要补的结构，不代表已存在实现；真机未接通前不落地编码。

### 7.1 模块图

```
                         ┌─────────────────────────────────────────────┐
                         │            策略层（PC 外置大脑）              │
                         │  Teleop / LowDimOnnxHook / VisionOnnxHook    │
                         └───────────────────────┬─────────────────────┘
                                                 │ canonical 观测字典 / 动作字典
                         ┌───────────────────────▼─────────────────────┐
                         │            SafetyGuard（安全层）             │
                         │  包络裁剪 · 越限检查 · 心跳看门狗 · 急停锁存  │
                         └───────────────────────┬─────────────────────┘
                                                 │ canonical Action
                 ┌──────────────────────────────┼──────────────────────────────┐
                 │                               │                              │
        ┌────────▼─────────┐          ┌─────────▼─────────┐          ┌────────▼─────────┐
        │   SimAdapter      │          │ RealSdkAdapter     │          │ RealSbusAdapter   │
        │  (MuJoCo 仿真)    │          │ (路线 A 明文 SDK)  │          │ (路线 B SBus+ESP) │
        │  读 qpos/qvel/渲染│          │ 读 SDK IMU/编码器/流│          │ 仅下发，无回传    │
        └───────────────────┘          └────────────────────┘          └───────────────────┘
```

### 7.2 同构接口契约（Python Protocol / 抽象基类）

```python
from typing import Protocol, Any

class RobotAdapter(Protocol):
    """仿真与真机共用的同构接口。所有观测/动作均为 canonical 字典，单位见 §1/§3。"""

    def connect(self) -> None:
        """建立链路；真机阶段未授权时必须抛错或 dry-run，不打开串口/网络/SDK。"""

    def read_observation(self) -> dict[str, Any]:
        """返回 canonical 观测字典，键与策略契约 layout 对齐：
        4a: {"base_ang_vel": (3,), "obstacles": (15,), "goal": (3,),
             "corridor": (3,), "actions": (3,)}
        4b: {"image": HxWx3 uint8 或 [0,1] float}
        gimbal_track: {"image": ..., "proprio": (proprio_dim,)}
        """

    def send_action(self, action: dict[str, float]) -> None:
        """下发 canonical 动作：底盘 {"vx","vy","wz"}；云台 {"gimbal_yaw","gimbal_pitch"}。
        安全层已完成裁剪；适配器只做单位/坐标系/通道映射。"""

    def is_healthy(self) -> bool:
        """链路/心跳是否新鲜；超时由安全层判定归零失能。"""

    def fail_safe(self) -> None:
        """归零失能、云台回中；退出/异常时必调。"""

    def close(self) -> None:
        """断开链路，释放资源。"""
```

### 7.3 三个实现的职责划分

| 实现 | 观测来源 | 动作下发 | 回传能力 | 现状 |
|---|---|---|---|---|
| `SimAdapter` | MuJoCo `qpos/qvel` + 渲染相机（`observations.py` / `vision_cfg.py`） | `set_joint_velocity_target` / `set_joint_position_target` | 全量状态 | 仿真链路已存在；适配器封装待补 |
| `RealSdkAdapter`（路线 A） | SDK IMU / 云台编码器 / 相机流（**接口待真机验证**） | SDK 底盘速度 / 云台位置指令 | 待验证 | 骨架 `adb_sdk_route\sdk_bridge.py`，`connect/get_image/get_odometry/send_body_command` 当前调用即抛 `SdkBridgeDisabled` |
| `RealSbusAdapter`（路线 B） | 无回传（占位零值/上一帧） | SBus 通道 ch1–ch7（`sbus_link.py` 映射） | 无 | 骨架 `bridge\s1_bridge.py` / `sbus_link.py` / `sbus_frame.py` |

### 7.4 canonical 观测/动作字典（可单测的固定结构）

```python
# canonical Observation（单位与范围见 §1）
OBSERVATION = {
    # 4a 低维
    "base_ang_vel":  [0.0, 0.0, 0.0],   # rad/s, body frame, [ωx, ωy, ωz]
    "obstacles":     [0.0] * 15,        # 归一化特权量
    "goal":          [0.0, 0.0, 0.0],   # 归一化
    "corridor":      [0.0, 0.0, 0.0],   # 归一化
    "actions":       [0.0, 0.0, 0.0],   # 上一拍原始输出，首拍 0
    # 4b / 云台视觉
    "image":         None,              # 54x96x3（4b）或 126x224x3（云台学生）
    # 云台 proprio（按 proprio_dim 取前导）
    "proprio":       [0.0, 0.0],        # [pos_yaw, pos_pitch]（2 维基线）
}

# canonical Action（物理单位，body frame）
ACTION = {
    "vx": 0.0,            # m/s, 前正
    "vy": 0.0,            # m/s, 左正
    "wz": 0.0,            # rad/s, CCW 正
    "gimbal_yaw": 0.0,   # rad（位置目标）；不用云台的策略填 0
    "gimbal_pitch": 0.0, # rad（位置目标）
    "enable": False,
    "estop": False,
}
```

### 7.5 适配层主循环伪代码

```python
def run_loop(adapter: RobotAdapter, policy: PolicyHook, guard: SafetyGuard, cfg):
    adapter.connect()
    last_action = [0.0, 0.0, 0.0]
    period = 1.0 / cfg.control_hz
    try:
        while not stopped:
            t0 = monotonic()
            obs = adapter.read_observation()
            obs["actions"] = last_action          # 回填上一拍原始输出
            raw = policy.infer(obs)               # -> BodyCommand / dict, raw ∈ [-1,1]
            cmd = guard.apply(raw, limits=guard.current_limits(),
                              healthy=adapter.is_healthy())
            if cmd.enable and not cmd.estop:
                adapter.send_action(canonical_action(cmd))
                last_action = list(raw[:3])
            else:
                adapter.fail_safe()
            log_record(obs, cmd, guard.reason)
            sleep_remaining(period, t0)
    finally:
        adapter.fail_safe()
        adapter.close()
```

### 7.6 适配器映射要点（路线 B 示例，代码确认）

- 底盘三轴先按包络归一化到 [-1,1]，再映射 SBus 脉宽 172–1811（中位 991）：ch1=vy，ch2=vx，ch3=pitch，ch4=yaw，ch5=速度，ch6=模式，ch7=使能（`sbus_link.py` 第 30–37、90–106 行）。
- 文本行协议：`C,ch1,...,ch7,estop\n`；25 字节 SBus 帧帧头 `0x0F`、前 24 字节求和低 8 位校验和（`sbus_link.py` 第 73–76 行；`sbus_frame.py` 第 26–41、43–62 行）。
- 路线 A 映射：`wz` 若 SDK 用 deg/s 需 ×57.2957795；底盘速度单位 m/s 按 SDK 接口口径转换（待真机确认）。

### 7.7 单测要点（离线，不接真机）

1. **契约一致性**：同一 canonical 观测分别喂 `SimAdapter` 与桩件 `RealSdkAdapter`，策略输出动作字典的键/维数/范围一致。
2. **映射可逆**：SBus 通道归一化 ↔ 脉宽往返一致（既有 `sbus_frame.py --self-test` 已覆盖 16 组随机通道 + 越界裁剪）。
3. **安全层**：超时、越限、急停、未 ARM 各用例均输出归零失能；`reason` 正确。
4. **延迟回填**：首拍 `actions=[0,0,0]`；后续拍回填上一拍原始输出，不混入 scale 后物理量。
5. **dry-run**：`NullTransport`/桩适配器不打开串口/网络/SDK，仅记录最后一包（既有 `s1_bridge.py` 第 158–168 行模式）。

---

## 8. 测试预案与逐级放行 Gate

### 8.1 离线一致性单测（上机前必须全绿）

| 编号 | 测试 | 方法 | 验收指标 | 来源/既有工具 |
|---|---|---|---|---|
| T1 | 语法/配置静态校验 | `py_compile`、JSON 可解析、SBus 帧自测、ONNX 结构与 CPU 前向 | 全通过；ONNX 输出有限且 ∈ [-1,1] | `tools\robomaster\validate_offline.py`；`validation_report.md` 第 20–27 行 |
| T2 | 4a ONNX 数值比对 | 32 组随机观测，ONNX vs torch 裁剪后最大差 | 最大差 0.00e+00（裁剪后），无超界值 | `export_onnx_avoid.py` 第 286–307 行；`validation_report.md` 第 32–34 行 |
| T3 | 4b ONNX 前向 | 32 组随机图像，CPU 前向 | 有限、∈ [-1,1]；输入 `[1,3,54,96]` | `validation_report.md` 第 36–40 行 |
| T4 | 阶跃响应（仿真） | 直线 vx / 偏航 wz / 云台 yaw / pitch 阶跃，记录稳态、超调、上升时间、峰值转速 | 底盘稳态比 ≈95% 量级；云台位置环无静差；峰值转速 ≤540 °/s | `tools\robomaster\response_tests_s1.py` 第 58–140 行；`MODEL_FIDELITY.md` 第 57–65 行 |
| T5 | 适配层契约单测 | §7.7 用例 | 键/维数/范围/安全分支全部通过 | 设计项（待上机前补） |

### 8.2 真机逐级放行 Gate（不跳级）

| 级别 | 条件 | 限速上限 | 必须通过的检查 | 放行判据 |
|---|---|---|---|---|
| G1 支架悬空 | 轮子离地，支架/夹具固定 | vx≤0.20, vy≤0.15, wz≤0.60 | 三轴方向/符号核对；云台正反转；急停锁存；超时归零；通道映射；断连回中 | 方向符号全部正确，响应无异常，急停与超时归零可复现 |
| G2 架空离地 | 低负载悬空或极低速地面 | 同上 | 命令-实测速度 mapping、延迟中位、云台限位、制动距离 | mapping 线性可接受；延迟在 0–3 步（中位 ≈0.10 s）假设内；制动距离安全 |
| G3 低速小场地 | 平整隔离地面，四周 ≥1 m 余量 | vx≤0.20, vy≤0.15, wz≤0.60 | 打滑/溜车/跑偏观察；相机取流稳定；日志复盘 | 连续多轮无碰撞、无越界、无失控；画质可用 |
| G4 正式小场地 | G3 标定通过后逐步提速 | 保守包络 vx≤0.50, vy≤0.40, wz≤1.50 | 保守 DR 包络内自主运行 | 多轮无碰撞/越界/失控；再考虑扩大场地与提速 |

来源：`REAL_ROBOT_PLAN.md` 第 114–139 行；`RISK_MATRIX.md` 第 131–135 行；`CALIBRATION.md` 第 7–15 行。

### 8.3 真机测量项与期望指标（参考值，非验收硬标准）

| 指标 | 期望范围 | 说明 |
|---|---|---|
| 前进 achieved/cmd | 0.85 – 1.00 | 低于 0.85 查打滑/电机/限速 |
| 横移 achieved/cmd | 0.80 – 1.00 | 麦轮横移天然偏弱 |
| 转向 achieved/cmd | 0.85 – 1.00 | 校核角度与方向 |
| 控制延迟 | 50 – 150 ms | 超 150 ms 先查链路 |
| 急停制动距离（0.20 m/s） | ≤0.10 m | 超距离必须降速 |
| 失联 fail-safe | 250 ms 内中位失能 | 超时不动作视为不合格 |
| 方向/符号 | 全部正确 | 任一相反先停，查通道映射与安装 |

来源：`CALIBRATION.md` 第 67–73 行；标定模板 `calibration_template.json`。

### 8.4 回滚到安全状态

- **配置回滚**：恢复上一版 `config_v2.json` / ONNX 契约；模型回滚用 `ROBOMASTER_MODEL=v3`（或 v2/v1）切换 XML（`common\assets.py` 第 44–54 行）。
- **链路回滚**：路线 A 不通则切路线 B 兜底；恢复官方固件后再评估（`RISK_MATRIX.md` R1、R3）。
- **操作回滚**：任何一级未通过不得进入下一级；更换/回滚后从 G1 支架悬空重新走全部级别（`RISK_MATRIX.md` R15）。
- **现场断电顺序**：① 软件急停/桥接退出 → ② 断开 SDK/串口/无线链路 → ③ 机身断电（切电源/拔电池）→ ④ 记录日志与现象（`RISK_MATRIX.md` 第 4 行）。

---

## 9. 真机 SDK 接入现状与不确定项逐条标注

> 标注口径：**【代码确认】**= 仓库代码/配置/产物已直接证实；**【待真机验证】**= 只能由官方公开资料或长期记录推断，需上机确认；本设计不假定 SDK 存在尚未证实的方法。

| # | 条目 | 现状 | 标注 |
|---|---|---|---|
| 1 | 现役 5 关节 / 5 执行器拓扑：`base_x,base_y,base_yaw`（速度）+ `gimbal_yaw,gimbal_pitch`（位置） | XML 与常量一致 | 【代码确认】v4 XML 第 60–62、78–79、86–87、102–106 行；`constants.py` 第 21–28 行 |
| 2 | 策略控制频率 20 Hz、`control_dt=0.05 s`、`decimation=10`、物理步长 0.005 s | 仿真与部署配置一致 | 【代码确认】`constants.py` 第 31–33 行；`config_v2.json` 第 9–11 行 |
| 3 | 4a 观测 27 维 / 动作 3 维契约与 scale/clip | ONNX layout 已固化 | 【代码确认】`layout.json` 第 18–103 行 |
| 4 | 4b 观测 `[1,3,54,96]`、/255 归一化、动作 3 维契约 | ONNX layout 已固化 | 【代码确认】`layout_vision.json` 第 15–61 行 |
| 5 | 云台 proprio 6 维顺序与位置/速度归一化口径 | 环境观测项已实现 | 【代码确认】`gimbal_track\env_cfg.py` 第 184–194 行；`gimbal_track.py` 第 254–285 行 |
| 6 | 云台控制/机械限位、540 °/s 转速上限 | 常量与 XML ctrlrange 对齐 | 【代码确认】`constants.py` 第 72–77 行；v4 XML 第 105–106 行 |
| 7 | 相机 120° 对角 FOV、16:9、96×54 输入、640×360 预览、占位外参 `(0.068,0,0.050)`、10° 下俯 | 仿真侧已登记 | 【代码确认】`constants.py` 第 94–100、103–135 行；`vision_cfg.py` 第 65–96 行 |
| 8 | 路线 B SBus 通道映射、脉宽 172/991/1811、25 字节帧与校验和 | PC 侧编解码与自测通过 | 【代码确认】`sbus_link.py` 第 30–37、90–106 行；`sbus_frame.py` 第 26–62 行 |
| 9 | 安全层：250 ms 心跳超时、默认失能、急停锁存、禁开火、退出 fail-safe | 桥接骨架已实现 | 【代码确认】`config_v2.json` 第 15–17、78–83 行；`s1_bridge.py` 第 207–215、260–264 行 |
| 10 | 路线 A 连接参数：STA、`LOCAL_IP_STR=""`、`ROBOT_IP_STR="192.168.2.1"`、`initialize(conn_type="sta")`、端口 40923、热点密码 `12341234` | 来自长期记录与骨架配置；40923 默认不通，破解后才可能监听 | 【待真机验证】`config_v2.json` 第 49–56 行；`sdk_bridge_stub.py` 第 21–24 行 |
| 11 | 路线 A 破解路径：Lab `root_me()` 开 adb → 推 `upload.sh` → 重启响两声 → 明文 SDK | 骨架为禁用占位；`connect/get_image/get_odometry/send_body_command` 调用即抛错 | 【待真机验证】`sdk_bridge.py` 第 35–63 行；`REAL_ROBOT_PLAN.md` 第 75–87 行 |
| 12 | 机身内置相机流能否直传电脑 | 未验证；备选外接 USB / ESP32 摄像头 | 【待真机验证】`README.md` 第 69 行；`REAL_ROBOT_PLAN.md` 第 97–104 行 |
| 13 | 真机 IMU 陀螺/加速度计回传接口与轴向符号 | 未验证；仿真噪声 ±0.05 rad/s 为占位 | 【待真机验证】`constants.py` 第 65 行 |
| 14 | 真机云台编码器角度/速度回传接口 | 未验证；SDK 是否开放待确认 | 【待真机验证】 |
| 15 | 底盘里程计/位姿回传 | 未验证 | 【待真机验证】`sdk_bridge.py` 第 41 行 |
| 16 | 真机命令-实测速度 mapping、打滑/溜车曲线、电机 τ/死区/摩擦 | 仿真为效率系数与一阶滞后占位；需支架/地面辨识 | 【待真机验证】`constants.py` 第 46–61 行；`MODEL_FIDELITY.md` 第 33–42 行 |
| 17 | 真机相机内参（fx/fy/cx/cy）、畸变系数、曝光/白平衡/噪点基线 | 仿真未建模；需棋盘格标定 | 【待真机验证】`MODEL_FIDELITY.md` 第 40、51 行 |
| 18 | 真机延迟实测值与补偿策略 | DR 假设 0–3 步、中位 2 步 ≈0.10 s；实测待标定 | 【待真机验证】`config_v2.json` 第 12–13 行；`CALIBRATION.md` 第 41–45 行 |
| 19 | 云台学生（gimbal_track）导出为可部署 ONNX | 当前仅蒸馏/评估产物，尚无 layout 契约与 ONNX | 【代码确认】`train_gimbal_track_distill.py`；exports `robomaster_gimbal_track\distill*`（无 ONNX/layout） |
| 20 | ESP32 固件编译/烧录与 SBus 电气规格（UART2 100000 baud、电平、8N1/8E2） | 本机无 PlatformIO，未编译未烧录；骨架配置待按真机电气复核 | 【待真机验证】`validation_report.md` 第 53–55 行 |
| 21 | 真机电池电量-压降/发热/温升降额行为 | 仿真仅张量级 sag 等效，未建模曲线 | 【待真机验证】`dr_profiles_v2.md` 第 87–91 行 |

---

## 10. 仿真 → 真机差距清单（未建模 / 占位项）

| 类别 | 差距 | 当前处理 | 上机后动作 |
|---|---|---|---|
| 底盘动力学 | 轮地摩擦、麦轮轮辊滑移非线性、四轮电机差异、打滑/溜车 | 牵引/侧移效率系数 + 一阶滞后等效（动作项内） | 支架/地面 mapping 辨识，回填效率区间 |
| 电机特性 | kv、位置 kp、电枢 armature、摩擦/回差、限扭、扭矩曲线 | XML 占位值；张量级等效 | 阶跃响应辨识 |
| 垂向/姿态 | 悬挂、侧倾/俯仰/垂向运动、爬坡越障台阶 | 平面模型无 DoF | 限制场地平整度；不越障 |
| 传感 | 编码器量化、电流环闭环、官方固件滤波；IMU 加计噪声/零偏 | 均匀噪声占位 | 静止/运动采集噪声谱 |
| 视觉 | 径向畸变、运动模糊、降帧、反光高光、材质颜色、光照方向/阴影 | 张量层 photometric + 图像空间几何 DR；部分 reserved | 支架阶段标定内外参与畸变；真机光度基线采集 |
| 电池/热 | 电压 sag、低电保护、电机发热温升降额 | 张量级缩放等效 | 记录起止电量与温度曲线 |
| 云台 | 执行器 kp/阻尼/力程/摩擦/滞后 | reserved 登记，策略不控云台 | 云台上机辨识 |
| 通信 | Wi-Fi 抖动/丢包、链路延迟 | 延迟步数 DR 假设 | 实测延迟与丢包率，看门狗兜底 |

来源：`MODEL_FIDELITY.md` 第 24–51 行；`dr_profiles_v2.md` 第 19–94 行。

---

## 11. 标定流程（方向符号 → 零偏 → 延迟 → 增益）

> 对应 `deploy\robomaster\CALIBRATION.md` 与 `calibration_template.json`；每级标定填一份记录，操作员签字后才进入自主运行。

1. **方向符号（G1 支架悬空）**：逐项下发小指令，核对正 `vx` 前进、正 `vy` 左移、正 `wz` 逆时针、云台 pitch/yaw 方向；任一相反先停，查通道映射与符号，不在地面试错。
2. **零偏**：静止记录 IMU 陀螺/云台编码器零偏；必要时在适配层减去标定零偏（真机零偏待采集）。
3. **速度增益/ mapping（G2 架空/低速）**：前/横/偏航分档命令速度，测位移/用时，算 `achieved/cmd` 比值；记录跑偏、滑移、发飘。
4. **延迟**：命令下发到开始动作，三轴各测 3 次取中位；超 150 ms 查链路。
5. **云台限位与转速**：小角度往复，确认不越控制限位、不撞机械限位、峰值转速 ≤540 °/s。
6. **急停与制动**：在 adopted 限速下测急停制动距离与响应时间；复测超时 fail-safe 250 ms 内中位失能。
7. **相机标定**：棋盘格求内参/畸变；核对挂载外参与下俯角；采集曝光/白平衡/噪点基线。
8. **回填**：实测比值/延迟/打滑现象回填 `tasks\robomaster\common\sim2real_v2.py` 对应区间（新训练档使用，不改正在训练的文件）；`adopted_limits` 写回桥接配置。

---

## 12. 引用文件绝对路径清单

### 12.1 仿真任务与常量（仓库内）

- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\constants.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\actions.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\assets.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\mdp\observations.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\mdp\gimbal.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\mdp\avoid.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\sim2real.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\sim2real_v2.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\avoid\env_cfg.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\gimbal\env_cfg.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\gimbal_track\env_cfg.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\gimbal_track\mdp\gimbal_track.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\vision_avoid\env_cfg.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\vision_avoid_hard\vision_cfg.py`
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\vision_avoid_hard\constants.py`

### 12.2 资产模型

- `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v4_cad.xml`（现役）
- `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v3.xml`（回滚）
- `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v2.xml`（回滚）
- `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1.xml`（v1 遗留）

### 12.3 部署骨架与桥接（仓库内）

- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\config_v2.json`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\config.example.json`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\onnx_policy.py`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\s1_bridge.py`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\sbus_link.py`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\sbus_frame.py`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\adb_sdk_route\sdk_bridge.py`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\adb_sdk_route\sdk_bridge_stub.py`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\esp32_sbus\src\main.cpp`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\esp32_sbus\platformio.ini`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\CALIBRATION.md`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\calibration_template.json`
- `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\README_v2.md`

### 12.4 工具脚本（仓库内）

- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\export_onnx_avoid.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\export_onnx_vision.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\response_tests_s1.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\response_tests.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\validate_offline.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\calibrate_s1.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\vision_models.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\train_gimbal_track_distill.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\eval_gimbal_track.py`

### 12.5 既有 sim2real 产物（exports，只读引用）

- `D:\robomaster project\exports\robomaster_sim2real\avoid_onnx\actor.onnx`
- `D:\robomaster project\exports\robomaster_sim2real\avoid_onnx\layout.json`
- `D:\robomaster project\exports\robomaster_sim2real\avoid_onnx\README.md`
- `D:\robomaster project\exports\robomaster_sim2real_v2\README.md`
- `D:\robomaster project\exports\robomaster_sim2real_v2\REAL_ROBOT_PLAN.md`
- `D:\robomaster project\exports\robomaster_sim2real_v2\RISK_MATRIX.md`
- `D:\robomaster project\exports\robomaster_sim2real_v2\MODEL_FIDELITY.md`
- `D:\robomaster project\exports\robomaster_sim2real_v2\dr_profiles_v2.md`
- `D:\robomaster project\exports\robomaster_sim2real_v2\validation_report.md`
- `D:\robomaster project\exports\robomaster_sim2real_v2\change_manifest.md`
- `D:\robomaster project\exports\robomaster_sim2real_v2\config\dr_profiles_v2.json`
- `D:\robomaster project\exports\robomaster_sim2real_v2\vision_onnx\actor_vision.onnx`
- `D:\robomaster project\exports\robomaster_sim2real_v2\vision_onnx\layout_vision.json`
- `D:\robomaster project\exports\robomaster_sim2real_v2\vision_onnx\validation.json`
- `D:\robomaster project\exports\robomaster_sim2real_v2\response_tests\response_summary.json`

### 12.6 项目规范

- `D:\robomaster project\GEMINI.md`

---

*本文档为离线设计与调研结论；所有标【待真机验证】的条目必须在真机阶段用户在场、逐级放行后实测确认，不得据本文档直接驱动机身。*
