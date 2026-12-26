# AGENTS.md — RoboMaster S1 MJRL

本文件是面向 AI 编程助手（Gemini / Claude / Codex / Antigravity 等）的工作指南，结构与 `KingKongRobotics/jumper` 保持一致。

## 项目定位

- 机器人：**DJI RoboMaster S1**（全向麦轮底盘 + 2 轴云台 + 车载 RGB 相机，CAD 质量 3.30 kg）。
- 框架：基于 `KingKongRobotics/jumper`（`mjrl-lab`）的双后端 MuJoCo RL 框架（GPU `warp` / CPU `native`），集成 `rl/mjlab` 与 `rl/rsl_rl`。
- 任务注册：`tasks/robomaster/` 下 6 个任务：`robomaster.flat`、`robomaster.avoid`、`robomaster.vision_avoid`、`robomaster.vision_avoid_hard`、`robomaster.gimbal`、`robomaster.gimbal_track`。
- 真机链路：`deploy/s1_hal/`（硬件抽象层）、`deploy/robomaster/`（路线 A：明文 SDK/Wi-Fi）、`deploy/route_b/`（路线 B：ESP32 + SBUS）。

## 铁律（开发与真机安全）

1. **双环境严格隔离**：
   - `.venv-sim`（Python 3.10–3.13）：仿真、训练、评估、ONNX 导出与离线测试（`pip install -e ".[dev]"`）。
   - `.venv-s1`（Python 3.8）：官方 `robomaster==0.1.1.68` 真机 SDK（仅支持 cp36–cp38，严禁装进 `.venv-sim`）。
2. **真机默认安全失能**：
   - 未经用户明确在场确认并完成 `deploy/robomaster/CALIBRATION.md` 标定，禁止把 `deploy/robomaster/bridge/config_v2.json` 中的 `allow_real_hardware` 或 `route_a.enabled` 设为 `true`。
   - 离线验证一律使用 `--dry-run` 或 `mock-real` 后端。
3. **不破坏任务注册表分层**：
   - `tasks/robomaster/*/common/assets.py` 与 `__init__.py` 不得导入 `torch`、`mujoco`、`warp`、`mjlab`，保证 `python scripts/train.py --list` 秒开。
   - 路径一律相对仓库根目录解析，禁止硬编码本机盘符（如 `D:\...`）。
4. **不要把 `mjlab` / `rsl-rl-lib` 再 pip install 进环境**，避免与 `rl/` 内置副本冲突。
5. **保留 Apache-2.0 与 `NOTICE` 归属说明**。

## 常用命令

```bash
# 查看已注册任务与场景
python scripts/train.py --list

# 训练 / 回放 / 导出
python scripts/train.py --task robomaster.flat --backend native --device cpu --num-envs 16
python scripts/play.py --task robomaster.avoid --checkpoint logs/robomaster_s1/robomaster.avoid/2026-12-20_19-52-59/model_799.pt
python scripts/export.py --task robomaster.avoid --checkpoint logs/robomaster_s1/robomaster.avoid/2026-12-20_19-52-59/model_799.pt

# 离线体检与干跑
python deploy/robomaster/run_s1.py doctor
python deploy/robomaster/run_s1.py drive --dry-run --steps 60 --auto-arm --mode vision_onnx
python deploy/robomaster/run_s1.py drive --dry-run --steps 40 --auto-arm --mode gimbal_onnx

# 离线单元测试
python -m pytest deploy/s1_hal/test_safety_layer.py deploy/s1_hal/test_blind_guard.py deploy/route_b/tests/ -q
```

## 迭代档案与文档入口

- **零基础保姆教程**：[`docs/BEGINNER_GUIDE.zh.md`](docs/BEGINNER_GUIDE.zh.md)
- **完整迭代时间线**：[`docs/ITERATION_TIMELINE.md`](docs/ITERATION_TIMELINE.md)
- **工程 Wiki**：[`docs/wiki/README.md`](docs/wiki/README.md)
- **真机校准手册**：[`deploy/robomaster/CALIBRATION.md`](deploy/robomaster/CALIBRATION.md)
- **模型保真度与验收日志**：[`exports/MODEL_FIDELITY.md`](exports/MODEL_FIDELITY.md)、[`exports/robomaster_acceptance_log.md`](exports/robomaster_acceptance_log.md)
