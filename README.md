![RoboMaster S1 Pipeline](docs/media/海报_平台链路_1920x1080.png)

# RoboMaster S1 MJRL

**English** | [简体中文](README.zh.md)

**A RoboMaster S1 reinforcement learning, vision distillation, and sim2real deployment toolkit following the [`KingKongRobotics/jumper`](https://github.com/KingKongRobotics/jumper) (`mjrl-lab`) repository structure.**

This repository keeps the dual-backend MuJoCo RL architecture (MuJoCo Warp on GPU / native MuJoCo on CPU), removes Jumper-specific robot assets and tasks, and replaces them with **DJI RoboMaster S1** CAD/physics models, six RL/vision tasks, RMUC-2025 battlefield assets, a hardware abstraction layer (HAL), and **all pretrained ONNX / PyTorch checkpoints and evaluation reports**.

## Highlights

| | | |
|:-:|:-:|:-:|
| ![RoboMaster S1 CAD Multiview](docs/media/模型_CAD多视角.png) | ![Seven Scenes Overview](docs/media/场地_七场景总览.png) | ![Official Battlefield 101](docs/media/场地_官方战场101_2560x1600.png) |
| **S1 CAD & Physics Models (v1–v6)** | **Multi-Terrain Tracking Scenes** | **RMUC-2025 Field Rebuild** |
| ![Avoidance Contact Sheet](docs/media/避障_过程接触表.png) | ![Gimbal Tracking Metrics](docs/media/指标_云台指向.png) | ![Vision Avoidance Metrics](docs/media/指标_视觉避障.png) |
| **Obstacle Avoidance** | **Gimbal Target Tracking** | **Vision Distillation** |

## Tasks (`tasks/robomaster/`)

| Task ID | Description |
|---|---|
| `robomaster.flat` | Planar mecanum chassis velocity tracking |
| `robomaster.avoid` | Low-dimensional obstacle avoidance |
| `robomaster.vision_avoid` | RGB vision-based obstacle avoidance distillation |
| `robomaster.vision_avoid_hard` | Hard-layout vision obstacle avoidance |
| `robomaster.gimbal` | Two-axis gimbal pointing control |
| `robomaster.gimbal_track` | Camera + encoder gimbal target tracking |

Switch S1 model versions via `ROBOMASTER_MODEL` (`v1` | `v2` | `v3` | `v4` | `v5`, default `v4`). `assets/robomaster/robomaster_s1_v6_yawfix.xml` is also included.

## Included Pretrained Artifacts

- `exports/robomaster_sim2real/avoid_onnx/` — Low-dim avoidance `actor.onnx`, `layout.json`, `model_799.pt`
- `exports/robomaster_sim2real_v2/vision_onnx/` — Vision avoidance `actor_vision.onnx`, `layout_vision.json`, `student_best.pt`
- `exports/robomaster_sim2real_v3/gimbal_track_onnx_single/` & `gimbal_track_onnx_stack2/` — Gimbal tracking ONNX models + `layout.json`
- `exports/robomaster_world_track_phys/student_v9/` — Real-physics multi-terrain tracking ONNX + `teacher_s1/`
- `exports/robomaster_world_track/appearance_encoder/encoder.pt` — Visual appearance encoder
- `exports/robomaster_gimbal_track/`, `exports/robomaster_vision_4*/`, `train_runs/student_*`, `train_runs/teacher_*` — Best distilled checkpoints & reports
- `logs/robomaster_s1*/` — Final PPO checkpoints and `params/` for resuming training

## Quick Start

> New to RL or MuJoCo? Start with [`docs/BEGINNER_GUIDE.zh.md`](docs/BEGINNER_GUIDE.zh.md) and [`docs/ITERATION_TIMELINE.md`](docs/ITERATION_TIMELINE.md). AI coding assistants should read [`AGENTS.md`](AGENTS.md) first.

```powershell
git clone https://github.com/yns-234/robomaster-s1.git
cd robomaster-s1

# One-click simulation environment (.venv-sim, Python 3.10-3.13)
powershell -ExecutionPolicy Bypass -File scripts\setup_sim.ps1
# Linux / macOS: bash scripts/setup_sim.sh

# Optional: isolated real-robot SDK environment (.venv-s1, Python 3.8)
powershell -ExecutionPolicy Bypass -File scripts\setup_s1.ps1

.\.venv-sim\Scripts\python.exe scripts/train.py --list
```

### Offline Self-Check & Real-Robot Deployment (Safe by Default)

```bash
# Doctor check (read-only; probes config, dependencies, ONNX models and firmware)
python deploy/robomaster/run_s1.py doctor --out exports/robomaster_sim2real_v3/doctor_report.json

# Unit tests for HAL safety layer, blind guard, and Route-B SBUS bridge
python -m pytest deploy/s1_hal/test_safety_layer.py deploy/s1_hal/test_blind_guard.py deploy/route_b/tests/ -q

# Dry-run control loop (never touches hardware)
python deploy/robomaster/run_s1.py drive --dry-run --steps 60 --auto-arm --mode teleop
python deploy/robomaster/run_s1.py drive --dry-run --steps 60 --auto-arm --mode vision_onnx
python deploy/robomaster/run_s1.py drive --dry-run --steps 40 --auto-arm --mode gimbal_onnx
```

Before connecting to a real RoboMaster S1, follow [`deploy/robomaster/CALIBRATION.md`](deploy/robomaster/CALIBRATION.md) and [`deploy/robomaster/README_v2.md`](deploy/robomaster/README_v2.md). Hardware output stays disabled until you explicitly set `allow_real_hardware=true` in `deploy/robomaster/bridge/config_v2.json` and pass `--real`.

## Structure (Aligned with `KingKongRobotics/jumper`)

```text
assets/robomaster/    RoboMaster S1 MJCF XML (v1-v6) & STL/OBJ meshes
controller/           Gamepad & control vocabulary
deploy/               s1_hal/, robomaster/ (Route A), route_b/ (ESP32 SBUS), convert/, dds/, fsm/
docs/                 Media, Chinese engineering wiki, design docs & training reports
exports/              ONNX deployment models, layout.json, evaluation reports & checkpoints
logs/                 Final PPO checkpoints for resuming training
rl/                   mjrl / mjlab / rsl_rl dual-backend framework
scenes/               Simulation scenes
scripts/              CLI entry points: train.py / play.py / export.py / deploy.py
tasks/robomaster/     Six S1 tasks & shared MDP/physics modules
tests/                Framework & scene tests
tools/robomaster/     Modeling, distillation, evaluation, dashboard & RMUC tools
train_runs/           RMUC-2025 core field assets & v3-v10 teacher/student checkpoints
```

## Acknowledgements & License

Derived from [`KingKongRobotics/jumper`](https://github.com/KingKongRobotics/jumper) (Apache-2.0) and built on [mjlab](https://github.com/mujocolab/mjlab), [rsl_rl](https://github.com/leggedrobotics/rsl_rl), [MuJoCo](https://github.com/google-deepmind/mujoco), and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).

Licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
