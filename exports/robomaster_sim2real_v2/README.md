# RoboMaster S1 — Sim2Real v2：DR 完善 · 离线评估 · 部署链路（电脑外置大脑）

> ⚠️ **当前状态（务必先读）**：**真车未接、官方 SDK 未开通、无任何真机验证**。本目录全部产物为**离线仿真评估 + 静态/干跑校验**；未执行 adb / root / 串口 / 网络控制 / 固件烧录。真机阶段需用户在场，按 [REAL_ROBOT_PLAN.md](REAL_ROBOT_PLAN.md) 逐级放行。

## 1. 本批产物索引

| 路径 | 内容 |
|---|---|
| [`config/dr_profiles_v2.json`](config/dr_profiles_v2.json) | DR v2 三档机器可读配置（train / eval / robot_conservative） |
| [`dr_profiles_v2.md`](dr_profiles_v2.md) | 逐项 DR 实现位置、取值范围、三档取值、wired/tensor/reserved 状态 |
| [`dr_eval/avoid_summary.json`](dr_eval/avoid_summary.json) | 4a 低维教师 32 局/档 × 3 档对照评估 |
| [`dr_eval/vision_summary.json`](dr_eval/vision_summary.json) | 4b 视觉学生 16 局/档 × 2 档（名义 / 图像 DR）对照评估 |
| [`onnx/lowdim_validation.txt`](onnx/lowdim_validation.txt) | 4a 低维 ONNX 重新校验记录（含 torch 逐步比对） |
| [`vision_onnx/`](vision_onnx/) | 4b 学生 ONNX、契约 `layout_vision.json`、CPU 校验、原始 checkpoint |
| [`response_tests/`](response_tests/) | 直线/偏航/云台阶跃响应 CSV + PNG + JSON（v2 XML） |
| [`MODEL_FIDELITY.md`](MODEL_FIDELITY.md) | 官方参数对齐表、已建模/近似/未建模、辨识顺序 |
| [`REAL_ROBOT_PLAN.md`](REAL_ROBOT_PLAN.md) | 小白手把手真机计划（路线 A 主、B 备、C 不推荐）+ 逐级放行判据 |
| [`RISK_MATRIX.md`](RISK_MATRIX.md) | 故障预案矩阵：症状 → 立即处置 → 排查 → 回退 → 验证顺序 |
| [`validation_report.md`](validation_report.md) | 静态校验命令与输出摘要（py_compile / --help / dry-run / ONNX / 固件结构） |
| [`change_manifest.md`](change_manifest.md) | 全部新增/修改/删除文件绝对路径、类型与未改动来源 |

## 2. DR v2 档位（摘要，明细见 [`dr_profiles_v2.md`](dr_profiles_v2.md)）

| 维度 | 实现状态 | 要点 |
|---|---|---|
| 牵引 / 侧移效率 / 电机 τ / 动作延迟 / 死区 | wired（动作项） | 保守档 traction 0.88–0.98、侧移 0.85–0.97、τ 0.04–0.10 s、延迟 0–2 步 |
| 质量惯量 / 关节阻尼 | wired（启动事件） | 保守档 α ±0.05、阻尼 ×0.75–1.30 |
| 轮系摩擦 / 限扭 / 控制抖动 / 电池 sag | tensor_equiv | 张量级等效，未改 MuJoCo 物理 |
| 云台 kp/阻尼/力程/摩擦/滞后 | reserved | 策略不控云台；参数化登记，待执行器/XML 接入 |
| 视觉光度（亮度/对比/饱和/伽马/曝光/色偏/噪声） | tensor_equiv（观测张量） | 仅作用于送入学生前的图像张量 |
| 光照方向/阴影/材质颜色/畸变/运动模糊/降帧/反光 | reserved | 需渲染器层或真机标定 |
| IMU 陀螺噪声 | wired；加计/零偏 reserved | 保守档陀螺 σ 0.03 |
| 出生位姿 | wired；障碍布局 reserved | 障碍抖动/侧偏受 mdp 常量限制 |

## 3. 离线评估结果

### 3.1 4a 低维教师 `model_799.pt`（27→3，32 局/档，CPU，20 Hz）

| 档位 | success | collision | oob | timeout | mean_duration | max_abs_y |
|---|---|---|---|---|---|---|
| nominal（无 DR） | 1.000 | 0.000 | 0.000 | 0.000 | 11.242 s | 0.3647 m |
| eval（标称坍缩，sanity） | 1.000 | 0.000 | 0.000 | 0.000 | 11.242 s | 0.3647 m |
| robot_conservative | 1.000 | 0.000 | 0.000 | 0.000 | 11.466 s | 0.3797 m |

解读：三档 32 个随机布局全部到达终点；保守档仅时长略增、横向偏移略大，未出现碰撞/越界/超时。名义与 eval 数值一致，符合“eval 坍缩为标称”的设计，作为 sanity 对照。最小障碍间隙均值 ≈0.063 m，余量不大，真机打滑/误差下需低速验证。

### 3.2 4b 视觉学生 `student_best.pt`（3×54×96→3，16 局/档，CPU）

| 档位 | success | collision | oob | timeout | mean_duration | max_abs_y |
|---|---|---|---|---|---|---|
| nominal（原始渲染） | 1.000 | 0.000 | 0.000 | 0.000 | 11.228 s | 0.3541 m |
| vision_dr（光度 DR） | 1.000 | 0.000 | 0.000 | 0.000 | 11.275 s | 0.3486 m |

解读：施加亮度/对比/饱和/伽马/曝光/色偏/噪声后 16 局仍全成功。**限制**：本批视觉 DR 仅张量级、强度温和；径向畸变/运动模糊/降帧/光照方向/材质反光未进入评测。仿真渲染 RGB 与真机相机的曝光、白平衡、噪点、畸变差异仍需上机标定，不能据此判定真机鲁棒性。

### 3.3 ONNX 校验

- 4a `actor.onnx`：图 27→3，opset 18，固定 batch=1；CPU 32 组随机前向全部有限且在 [-1,1]；与 torch 确定性策略最大差 **0.00e+00**（裁剪后）。
- 4b `actor_vision.onnx`：图 3×54×96→3，CPU 32 组前向有限、在 [-1,1]；输出 batch 维为符号维（见 `vision_onnx/validation.json`），部署按 batch=1 单条推理。

## 4. 仿真相机 vs 真机相机对应

| 项 | 仿真（4b） | 真机 S1 | 对齐状态 |
|---|---|---|---|
| 输入分辨率 | 96×54（CNN 下采样后） | 1920×1080@30 / 拍照 2560×1440 | 需上机缩放/裁切到 96×54 |
| FOV | 120° 对角，16:9（占位） | 120° 对角，16:9 | FOV 数值对齐；畸变未建模 |
| 挂载 | 占位 (0.05, 0, 0.01) m、10° 下俯 | 机身前置镜头 | **未对齐，待标定内外参** |
| 色彩 | 渲染纯色/材质 | 自动曝光/白平衡/降噪/锐化 | **未对齐**；DR 仅张量近似 |
| 取流链路 | MuJoCo 渲染张量 | 内置 S1 相机流能否直传电脑 = **硬件待验证**；备选外接 USB 摄像头 / ESP32 摄像头 | 待真机阶段确认 |

## 5. 部署链路（电脑外置大脑，离线阶段不接通）

```
相机/感知 ──▶ 预处理(缩放/归一化) ──▶ ONNX 策略(4a 低维 | 4b 视觉)
        ──▶ 安全层(限幅/裁剪/看门狗/急停/超时归零) ──▶ 传输桥
                                                    ├─ 路线 A：Wi-Fi 明文 SDK（主路线，默认禁用）
                                                    └─ 路线 B：SBus + ESP32（回退备用）
```

- **路线 A（主）**：Lab `root_me()` 开 adb → 推 `upload.sh` → 重启响两声 → STA 连接（`LOCAL_IP_STR=""`、`ROBOT_IP_STR="192.168.2.1"`、`initialize(conn_type="sta")`）。详见 [REAL_ROBOT_PLAN.md](REAL_ROBOT_PLAN.md) 与风险矩阵。
- **路线 B（回退备用）**：官方 SBus 口 + ESP32 转发，不改机；无回传、不能开火。保留在 `deploy/robomaster/`。
- **路线 C（改 CAN / ROS2）**：改动最大、需额外总线硬件，暂不推荐。

逐级放行判据与步骤：支架悬空 → 架空离地 → 低速小场地 → 正式小场地；首步限速 vx≤0.20 m/s、vy≤0.15 m/s、wz≤0.60 rad/s。

## 6. 故障与回退

全部故障条目（SDK 未开通/连接失败、相机取流、通道方向符号、延迟掉线、Wi-Fi 不稳、失控碰撞翻车、云台越限堵转、电池过热、SBus 不能开火、硬件损坏回滚，以及路线 A 特有 adb/root/变砖/端口/防火墙/热点断网/固件兼容/明文安全）见 [`RISK_MATRIX.md`](RISK_MATRIX.md)。

## 7. 未完成 / 待办（如实声明）

- 真机相机流、里程计/IMU 回传、真机速度 mapping 与延迟：均**未验证**，待 Stage-D 上机。
- reserved 类 DR（云台执行器、光照/材质/畸变/模糊/降帧/反光）未进仿真，需后续渲染器或 XML 接入。
- 路线 A 脚本为离线占位骨架，`--connect` 在本阶段被禁用；未编译/烧录任何 ESP32 固件（本机无 PlatformIO）。
