![RoboMaster S1 平台链路](docs/media/海报_平台链路_1920x1080.png)

# RoboMaster S1 MJRL

[English](README.md) | **简体中文**

**基于 [`KingKongRobotics/jumper`](https://github.com/KingKongRobotics/jumper)（`mjrl-lab`）架构改造的 RoboMaster S1 强化学习、视觉蒸馏与真机部署工具集。**

本仓库保持与 `KingKongRobotics/jumper` 一致的目录结构与双后端训练框架（MuJoCo Warp / Native MuJoCo），移除了原仓库中与跳跳机器人（Jumper）相关的资产与动作任务，替换为 **DJI RoboMaster S1** 的 CAD/物理建模文件、6 个强化学习/视觉任务、RMUC 2025 场地建模、硬件抽象层（HAL），并**完整保留了已训练好的神经网络模型（ONNX / PyTorch）与评估成果**，拉取后即可开展离线验证、继续训练与真机接入测试。

## 效果与模型展示

| | | |
|:-:|:-:|:-:|
| ![RoboMaster S1 CAD 多视角](docs/media/模型_CAD多视角.png) | ![七场景总览](docs/media/场地_七场景总览.png) | ![官方战场 101](docs/media/场地_官方战场101_2560x1600.png) |
| **S1 CAD 与物理模型 (v1–v6)** | **多地形跟踪七场景** | **RMUC-2025 场地重建** |
| ![避障过程接触表](docs/media/避障_过程接触表.png) | ![云台指向指标](docs/media/指标_云台指向.png) | ![视觉避障指标](docs/media/指标_视觉避障.png) |
| **自动避障仿真** | **云台目标跟踪** | **视觉蒸馏避障** |

更多指标与报告见 [`docs/media/海报_指标一页纸_1920x1080.png`](docs/media/海报_指标一页纸_1920x1080.png)、[`docs/wiki/`](docs/wiki/README.md) 与 [`exports/`](exports/README.md)。

## 任务列表（`tasks/robomaster/`）

| 任务 ID | 说明 |
|---|---|
| `robomaster.flat` | 平地麦轮底盘速度跟踪基础任务 |
| `robomaster.avoid` | 低维观测自动避障任务 |
| `robomaster.vision_avoid` | 基于车载相机 RGB 的视觉避障蒸馏任务 |
| `robomaster.vision_avoid_hard` | 困难障碍布局视觉避障任务 |
| `robomaster.gimbal` | 两轴云台基础指向控制任务 |
| `robomaster.gimbal_track` | 基于相机 + 编码器的云台动态目标跟踪任务 |

模型资产支持通过环境变量 `ROBOMASTER_MODEL` 切换（`v1` / `v2` / `v3` / `v4` / `v5`，默认 `v4` CAD 外壳模型；`assets/robomaster/` 内同时保留 `robomaster_s1_v6_yawfix.xml`）。

## 已包含的预训练成果（开箱可测）

| 类别 | 路径 | 说明 |
|---|---|---|
| **低维避障 ONNX** | `exports/robomaster_sim2real/avoid_onnx/` | `actor.onnx` + `layout.json` + `model_799.pt` |
| **视觉避障 ONNX** | `exports/robomaster_sim2real_v2/vision_onnx/` | `actor_vision.onnx` + `layout_vision.json` + `student_best.pt` |
| **云台跟踪 ONNX (单帧/双帧)** | `exports/robomaster_sim2real_v3/gimbal_track_onnx_single/`、`gimbal_track_onnx_stack2/` | `actor.onnx` + `actor.onnx.data` + `layout.json` |
| **全物理多地形跟踪 ONNX** | `exports/robomaster_world_track_phys/student_v9/` | `actor.onnx` + `actor.onnx.data` + `layout.json` + 教师模型 `teacher_s1/` |
| **外观编码器** | `exports/robomaster_world_track/appearance_encoder/encoder.pt` | 视觉外观嵌入编码器 |
| **多阶段蒸馏与教师权重** | `exports/robomaster_gimbal_track/`、`exports/robomaster_vision_4*/`、`train_runs/student_*`、`train_runs/teacher_*` | 各阶段 `student_best.pt` / `teacher_best.pt` 及评估 JSON |
| **PPO 续训检查点** | `logs/robomaster_s1*/` | 各任务最新一次训练的最终 checkpoint 与 `params/` |

## 快速开始（零基础也能跑）

> 第一次接触强化学习或 MuJoCo？直接看 **[零基础保姆级指南 (`docs/BEGINNER_GUIDE.zh.md`)](docs/BEGINNER_GUIDE.zh.md)** 和 **[完整迭代档案与时间线 (`docs/ITERATION_TIMELINE.md`)](docs/ITERATION_TIMELINE.md)**。AI 编程助手入口见 **[`AGENTS.md`](AGENTS.md)**。

### 1. 一键搭建仿真与真机环境

```powershell
# 克隆仓库
git clone https://github.com/yns-234/robomaster-s1.git
cd robomaster-s1

# Windows 一键搭建仿真环境 (.venv-sim, Python 3.10-3.13)
powershell -ExecutionPolicy Bypass -File scripts\setup_sim.ps1

# Linux / macOS:
# bash scripts/setup_sim.sh

# （可选）路线 A 真机独立环境 (.venv-s1, 需 Python 3.8)
powershell -ExecutionPolicy Bypass -File scripts\setup_s1.ps1

# 查看已注册的 RoboMaster 任务
.\.venv-sim\Scripts\python.exe scripts/train.py --list
```

### 2. 训练 / 回放 / 导出

```bash
# 示例：启动平地速度跟踪训练（按需指定 --backend native/warp 与 --device cpu/cuda）
python scripts/train.py --task robomaster.flat --backend native --device cpu --num-envs 16

# 示例：回放已训练的检查点
python scripts/play.py --task robomaster.avoid --checkpoint logs/robomaster_s1/robomaster.avoid/2026-12-20_19-52-59/model_799.pt

# 示例：导出 ONNX
python scripts/export.py --task robomaster.avoid --checkpoint logs/robomaster_s1/robomaster.avoid/2026-12-20_19-52-59/model_799.pt
```

### 3. 真机部署与离线自检（默认安全失能）

本仓库保留完整真机接入链路，含默认安全门控（`allow_real_hardware=false`），未完成标定前不会驱动真机：

- **路线 A（推荐，主路线）**：`deploy/robomaster/` — 明文 SDK + Wi-Fi 控制/取流（支持遥控、视觉避障 ONNX、云台跟踪 ONNX）。
- **路线 B（备用，不改机）**：`deploy/route_b/` 与 `deploy/robomaster/esp32_sbus/` — ESP32 + SBUS 桥接固件与 PC 适配器。
- **硬件抽象层（HAL）**：`deploy/s1_hal/` — 统一 `sim` / `mock-real` / `real` 三后端与安全护栏。

```bash
# 1) 离线体检（不连接真机，验证配置/依赖/4 个 ONNX 模型前向与固件结构）
python deploy/robomaster/run_s1.py doctor --out exports/robomaster_sim2real_v3/doctor_report.json

# 2) 离线单元测试（安全层、盲区护栏、SBUS 协议与标定）
python -m pytest deploy/s1_hal/test_safety_layer.py deploy/s1_hal/test_blind_guard.py deploy/route_b/tests/ -q

# 3) 端到端干跑自检（不碰真机）
python deploy/robomaster/run_s1.py drive --dry-run --steps 60 --auto-arm --mode teleop
python deploy/robomaster/run_s1.py drive --dry-run --steps 60 --auto-arm --mode vision_onnx
python deploy/robomaster/run_s1.py drive --dry-run --steps 40 --auto-arm --mode gimbal_onnx
```

> [!WARNING]
> **真机安全提醒**：上真机前请务必先阅读 [`deploy/robomaster/CALIBRATION.md`](deploy/robomaster/CALIBRATION.md) 与 [`deploy/robomaster/README_v2.md`](deploy/robomaster/README_v2.md)，建议使用独立虚拟环境 `.venv-s1` 安装官方 SDK。在 `deploy/robomaster/bridge/config_v2.json` 中核对 `hotspot_password`、轴向符号与限速包络后再显式开启 `allow_real_hardware=true` 和 `--real`。启动后默认失能：`Enter` = ARM/失能，`Space` = 急停，`C` = 清急停，`X` = 退出。Windows 用户也可双击 `deploy/robomaster/s1_menu.bat` 使用交互菜单。

## 目录结构（对齐 `KingKongRobotics/jumper`）

```text
.
├── assets/robomaster/          # RoboMaster S1 MJCF XML (v1-v6) 与 STL/OBJ 网格
├── controller/                 # 手柄与控制词表模块
├── deploy/
│   ├── s1_hal/                 # 硬件抽象层（sim / mock-real / real）与安全测试
│   ├── robomaster/             # 真机运行时、SDK/SBUS 桥接、标定文档、一键菜单
│   ├── route_b/                # 路线 B：ESP32 SBUS 固件、PC 适配器与单元测试
│   └── convert/ dds/ fsm/      # 通用部署/转换框架（与上游结构对齐）
├── docs/
│   ├── media/                  # 效果展示图与指标海报
│   ├── wiki/                   # 完整中文工程 Wiki（架构、MDP、场地、训练、真机）
│   ├── robomaster/             # 设计文档与 MuJoCo 使用教程
│   └── reports/                # 训练结果报告
├── exports/                    # 已导出的 ONNX 模型、layout.json、评估报告与权重
├── logs/                       # 精选 PPO 最终检查点与 params/（用于续训）
├── rl/                         # mjrl / mjlab / rsl_rl 双后端强化学习框架
├── scenes/                     # 仿真场景包
├── scripts/                    # 统一 CLI：train.py / play.py / export.py / deploy.py
├── tasks/robomaster/           # 6 个 S1 任务与共享 MDP/物理模块
├── tests/                      # 通用框架与场景测试
├── tools/robomaster/           # S1 建模、蒸馏、评估、可视化与 RMUC 场地工具
├── train_runs/                 # RMUC-2025 重建场地核心与 v3-v10 教师/学生权重
├── LICENSE                     # Apache-2.0
├── NOTICE                      # 上游归属与衍生修改说明
└── pyproject.toml              # 项目依赖与包配置
```

## 文档导航

- [零基础保姆级指南（从零训练到上真机）](docs/BEGINNER_GUIDE.zh.md)
- [完整迭代档案与时间线（含失败复盘与全部权重索引）](docs/ITERATION_TIMELINE.md)
- [AI 助手工作规范（AGENTS.md）](AGENTS.md)
- [完整工程 Wiki](docs/wiki/README.md)
- [真机校准指南](deploy/robomaster/CALIBRATION.md)
- [真机部署 README v2](deploy/robomaster/README_v2.md)
- [路线 B（ESP32 SBUS）说明](deploy/route_b/README.md)
- [模型保真度说明](exports/MODEL_FIDELITY.md)
- [MuJoCo 使用与手动测试教程](docs/robomaster/MuJoCo使用与手动测试教程.md)

## 致谢与许可证

本项目基于开源项目 [`KingKongRobotics/jumper`](https://github.com/KingKongRobotics/jumper) 改造，训练框架依赖 [mjlab](https://github.com/mujocolab/mjlab)、[rsl_rl](https://github.com/leggedrobotics/rsl_rl)、[MuJoCo](https://github.com/google-deepmind/mujoco) 与 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)。

本仓库遵循 **Apache-2.0** 许可证，详见 [LICENSE](LICENSE) 与第三方归属说明 [NOTICE](NOTICE)。
