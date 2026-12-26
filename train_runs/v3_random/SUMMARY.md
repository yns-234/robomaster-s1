# 第③步「5 个复杂场景 × 20 副本 × 20 台 S1 跟踪随机运动目标」阶段总结

日期：2026-12-22　执行环境：用户本地 Windows 桌面机（纯 CPU 数值验证；本阶段**未开窗、未渲染、未跑 GPU 策略评估**）

## 1. 阶段结论

CPU 可完成的部分已全部跑通并落盘：**5 个场景 × 20 份副本 × 20 台 S1 + 每副本 1 个随机外观/随机运动目标**
可以一次性编译、步进，100 条车道无 NaN、无发散。**闭环策略效果、可见桌面窗口、GPU 评估尚未运行**（按要求排到场地重建团队之后）。

## 2. 新建文件（全部在 `D:\robomaster project` 内；**未修改任何既有文件**）

| 绝对路径 | 作用 |
|---|---|
| `jumper-main\jumper-main\tools\robomaster\world_track_phys\phys_scenes_v3_random.py` | 5 个长距离多地形场景（sid 201~205） |
| `jumper-main\jumper-main\tools\robomaster\world_track_phys\targets_v3_random.py` | 随机目标：7 形状 × 5 纹理 × 6 运动模式 |
| `jumper-main\jumper-main\tools\robomaster\world_track_phys\phys_scenes_v3_env.py` | 环境层封装 V3Lane / V3VecEnv + 目标位姿/速度/特征读取接口 |
| `jumper-main\jumper-main\tools\robomaster\world_track_phys\validate_v3_random.py` | 场景几何 CPU 验证 |
| `jumper-main\jumper-main\tools\robomaster\world_track_phys\verify_v3_cpu.py` | 20 副本 CPU 验证（场景源可插拔） |
| `jumper-main\jumper-main\tools\robomaster\world_track_phys\verify_v3_env_cpu.py` | 环境层 20 副本 + 目标运动/多样性验证 |
| `jumper-main\jumper-main\tools\robomaster\world_track_phys\run_v3_visible.py` | 真实桌面窗口运行器（**仅写脚本，未执行**） |
| `train_runs\v3_random\scene_design.md` | 场景布局/路径长度/地形段落/接口对应 |
| `train_runs\v3_random\target_catalog.md` | 形状/纹理/运动参数范围 + 20 样本清单 |
| `train_runs\v3_random\v3_env_wiring.md` | 环境层接口与"先观察再追踪"对接点 |
| `train_runs\v3_random\validate_v3_report.json` / `verify_v3_cpu_report_v3.json` / `verify_v3_env_cpu_report.json` | 三份真实运行报告 |
| `train_runs\v3_random\verify_v3_cpu_README.md` | 验证脚本用法 |

## 3. 实测数字（真实运行）

### 3.1 五个场景（sid / 名称 / 路径长度 / 地形类数 / 最大坡度 / 最窄廊净余量）

| sid | 名称 | 路径长度 | 挑战地形类 | 最大坡度 | 最窄廊净余量 |
|---|---|---|---|---|---|
| 201 | rolling_hills_marathon | 48.34 m | 8 | 5.00° | 0.10 m |
| 202 | step_terrace_canyon | 53.59 m | 11 | 5.08° | 0.09 m |
| 203 | trench_gravel_endurance | 50.11 m | 8 | 0.00° | 0.09 m |
| 204 | highland_big_loop | 58.85 m | 11 | 5.08° | 0.08 m |
| 205 | all_terrain_boss | 55.99 m | 11 | 5.08° | 0.09 m |

### 3.2 20 副本规模与稳定性（两份独立验证脚本互相印证）

| 场景 | 单副本 nbody/ngeom | 合计 车体/关节/云台执行器/目标 | 单步均值 ms | RSS MiB |
|---|---|---|---|---|
| 201 | 10 / 99 | 140 / 140 / 40 / 20 | 0.036 | 479 |
| 202 | 11 / 127 | 140 / 140 / 40 / 20 | 0.022 | 484 |
| 203 | 11 / 114 | 140 / 140 / 40 / 20 | 0.039 | 485 |
| 204 | 12 / 131 | 140 / 140 / 40 / 20 | 0.032 | 518 |
| 205 | 13 / 132 | 140 / 140 / 40 / 20 | 0.047 | 520 |

- 5 场景 × 20 副本 = 100 车道，全部编译通过；`mj_forward` + 30 步 `mj_step` 全有限，0 NaN、0 发散。
- 整轮编译+步进墙钟 ≈ 3.4~3.6 s；环境层 ngeom 1986~2645。

### 3.3 随机目标确实多样且在动（100 个目标抽检）

- 形状：box 22 / sphere 22 / cone 16 / torus 13 / cylinder 12 / polyhedron 8 / composite 7（7 种全覆盖）
- 纹理：solid 36 / checker 27 / noise 15 / gradient 14 / stripe 8（5 种全覆盖）
- 运动：sine 28 / waypoint 18 / circle 15 / linear 15 / figure8 13 / pause_pulse 11（6 种全覆盖）
- 30 步（0.06 s）内 100 个目标位姿变化 0.011~0.141 m，无静止目标。

## 4. 未验证（如实标注，不得当作通过）

- **闭环策略跟踪表现**：误差/进度/碰障指标——未跑（需 GPU + 策略权重）。
- **真实桌面可见窗口**：运行器 `run_v3_visible.py` 已写好但**未执行**；本阶段禁止开窗。
- **RGB 观感 / 视线遮挡**：`stripe` 是用强调色环带 geom 近似、`noise` 退化为纯色（MuJoCo 3.11 原生 builtin 只有 flat/gradient/checker）；未做像素级确认。
- **长距离全程遍历**：验证只做了短时程（30 步）稳定性与 0.1 s 起步探针，未跑完整圈。
- **目标沿环线绕圈**：当前目标在世界系按各自运动模式推进，未自动沿环线绕圈。
- **真机部署**：未验证（本阶段不碰真机/ADB/串口）。

## 5. 下一步（待场地重建团队完成后按序执行）

1. 真实桌面窗口跑一轮（`run_v3_visible.py`），确认 20 副本 + 20 台 S1 在桌面上可见。
2. 接 `gimbal_tracker_learn.py` 的"先观察学习目标特征再追踪"策略，跑 5 场景 × 20 副本 × 固定 seed 的闭环评估。
3. 与学生权重 `train_runs\student_v9_latency\student_best.pt`、`ROBOMASTER_FOVY_OVERRIDE=80.6` 的口径对齐后出正式指标。
