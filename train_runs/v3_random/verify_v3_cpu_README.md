# verify_v3_cpu.py — 20 副本 + 20 台 S1 纯 CPU 数值验证说明

## 1. 目的

独立验证「每个场景同时开 **N 份场景副本 + N 台 S1**」这一硬要求能否在本机 CPU 上真实跑通。
脚本只做 **CPU 数值物理校验**：模型编译、部件计数、`mj_forward` / `mj_step` 有限值检查、
NaN / 发散检查、单步 CPU 耗时与进程内存统计。**不启动任何 MuJoCo 桌面窗口、不渲染、不截图、
不跑 GPU、不做策略/闭环评估。**

脚本本身不修改任何既有文件；被验证的场景构建器（`phys_scenes_v2.py`）等仅被只读 import。

## 2. 运行环境

- 系统：Windows（PowerShell）
- 解释器（固定）：
  `D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`
- MuJoCo 版本：3.11.0
- 运行方式：纯 CPU 串行；本机 8 GB 显存不在此验证中使用。

## 3. 用法

在任意目录下用上述解释器调用脚本即可：

```powershell
# 快速冒烟：2 份副本、20 步（先验证脚本本身正确）
& "D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe" `
  "D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\verify_v3_cpu.py" `
  --scene-source existing --num-envs 2 --steps 20

# 正式 20 副本验证：20 份副本、30 步
& "D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe" `
  "D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\verify_v3_cpu.py" `
  --scene-source existing --num-envs 20 --steps 30

# 接入并行子任务的随机场景模块（模块缺失时优雅跳过，见退出码 3）
& "D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe" `
  "D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\verify_v3_cpu.py" `
  --scene-source v3 --num-envs 20 --steps 30
```

报告默认输出到：
`D:\robomaster project\train_runs\v3_random\verify_v3_cpu_report.json`
（可用 `--report <path>` 改路径。）

## 4. 参数说明

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--scene-source` | `existing` | `existing`：用 `phys_scenes_v2.get_scene_v2` 现有目录做冒烟；`v3`：try/except 保护地 import 同目录 `phys_scenes_v3_random.build_random_scenes_v3()`。 |
| `--scene-ids` | 无（existing 默认场景 1） | 可选场景 id 过滤列表。 |
| `--num-envs` | `20` | 独立场景副本数量；每份副本带 1 台 S1。 |
| `--steps` | `30` | 每份副本在 `mj_forward` 之后执行的原始 `mj_step` 步数。 |
| `--seed` | `2026` | 种子（本次校验未依赖随机数，保留参数位）。 |
| `--report` | `…\v3_random\verify_v3_cpu_report.json` | JSON 报告输出路径。 |

## 5. 退出码含义

| 退出码 | 状态 | 含义 |
| --- | --- | --- |
| `0` | `passed` | 所有请求场景均编译通过，有限值 / 发散 / 部件计数检查全部通过。 |
| `2` | `failed` | 场景已运行，但至少一份副本检查失败（NaN、发散、部件数不符、目标缺失等）。 |
| `3` | `unverified_module_missing` | `--scene-source v3` 时并行模块缺失或无法导入；报告明确写「未验证：模块缺失」，**不伪造结果**。 |
| `1` | `error` | 未预期的致命错误（详见 JSON `notes`）。 |

## 6. 本次实跑结果摘要（真实数字，2026-12-22）

### 6.1 2 副本冒烟（`--num-envs 2 --steps 20`，existing 源）

- 编译总耗时：**0.136 s**
- 单步 CPU 物理耗时（批次均值）：**0.0527 ms**
- 内存 RSS：**56.48 MiB → 143.59 MiB**（构建后）
- 20 步后：`mj_forward` 有限值通过，**无 NaN、无发散**。

### 6.2 20 副本正式验证（`--num-envs 20 --steps 30`，existing 源，场景 sid=1
`phys_v2_s1_rolling_hills`）

- 20 份副本全部编译成功；编译总耗时 **0.728 s**，整轮墙钟 **0.80 s**。
- 单份副本模型规模：`nbody=10`、`ngeom=82`、`njnt=8`、`nu=7`、`nq=14`、`nv=13`。
- 部件计数（20 份合计）：
  - 机器人 body：**140**（每份 7）
  - 机器人 joint：**140**（每份 7）
  - 机器人 actuator：**40**（每份 2）
  - 目标体：**20**（每份 1，`target_marker` / `target_geom` 均存在）
  - 合计 `ngeom=1640`、`nbody=200`
- 物理稳定性：每份副本 30 步 `mj_step`，`forward_finite=true`，
  **`nan_detected=false`、`divergent=false`**。
- 单步 CPU 耗时：批次均值 **0.0455 ms**，批次最大 **0.0569 ms**；
  单份副本最大单步 **0.243 ms**。
- 内存 RSS：**56.64 MiB（起始）→ 477.22 MiB（构建后）→ 478.36 MiB（rollout 后）**。
- 检查问题数：**0**，`ok=true`。

### 6.3 v3 源复验（`--scene-source v3 --scene-ids 201..205 --num-envs 20 --steps 30`）

并行模块落地后已用本脚本完成独立复验，结果见第 9 节与
`verify_v3_cpu_report_v3.json`。早期模块缺失时的优雅退出记录见
`verify_v3_cpu_v3_missing.json`（退出码 3，状态 `unverified_module_missing`）。

> 完整逐项数字：existing 源见 `verify_v3_cpu_report.json`；v3 源见
> `verify_v3_cpu_report_v3.json`；`verify_v3_cpu_smoke2.json`、
> `verify_v3_cpu_smoke_v3_2env.json`、`verify_v3_cpu_v3_missing.json` 为辅助冒烟产物。

## 7. 已验证项 / 未验证项

### 已验证（本次真实运行）

- 20 份独立副本（每份 1 台 S1）可在 CPU 上一次性编译通过。
- 每份副本机器人 body/joint/actuator 计数与 S1 v5 模型一致；目标体存在。
- `mj_forward` 与 30 步 `mj_step` 后状态有限，无 NaN、无越界发散。
- 记录了单步 CPU 耗时（均值/最大值）与进程 RSS 内存。
- 场景源可插拔：existing 源真实跑通；v3 源在模块缺失时优雅退出并标记未验证。

### 未验证（本次未覆盖，不得视为通过）

- **v3 场景编译 / 短时程物理稳定性**：已复验通过（第 9 节）；但富目标外观
  （形状 / 纹理）与非正弦运动模式由 env 层渲染，本构建路径只发射球形标记，
  该部分**未验证**。
- 长距离（数十米级）多地形连续移动、运动目标外观/模式随机化下的追踪表现：
  本脚本只做短时程物理稳定性校验，**未验证**追踪/避障策略效果。
- 闭环策略评估、相机取流、可视化窗口：本验证**未运行**，不属于本脚本范围。
- 真机（RoboMaster S1）部署接口与行为：**未验证**，待真机阶段另行逐级验证。

## 8. 边界与约束

- 单次验证控制在 2 分钟内；20 副本构建/步进如过慢，可先用 `--num-envs 2` 冒烟，
  再按实际机器能力尝试 20，并在报告中如实记录耗时与内存。
- 本脚本不创建渲染器、不打开窗口、不调用 GPU；所有结论仅来自 CPU 数值仿真结果。
- 除上述新建文件外，未改动 `phys_scenes_v2.py`、`phys_rl_env.py`、
  `assets/robomaster/*.xml`、`eval_sweep_v2.py` 等任何既有文件。

## 9. v3 场景 20 副本 CPU 复验结果（2026-12-22 实跑）

命令：

```powershell
& "D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe" `
  "D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\verify_v3_cpu.py" `
  --scene-source v3 --scene-ids 201 202 203 204 205 --num-envs 20 --steps 30 `
  --seed 2026 --report "D:\robomaster project\train_runs\v3_random\verify_v3_cpu_report_v3.json"
```

整轮墙钟 **3.585 s**，退出码 **0**，状态 `passed`；5 个场景各 20 份副本、
每份 1 台 S1；30 步 `mj_step` 全部 `forward_finite=true`，**无 NaN、无发散**。

| 场景 | 路径长度 m | 编译 s | 单副本 nbody/ngeom | 合计 机器人 B/J/A | 合计 目标 | 单步均值 ms | 单步最大 ms | RSS 构建后 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 201 rolling_hills_marathon | 48.336 | 0.739 | 10 / 99 | 140 / 140 / 40 | 20 | 0.0363 | 0.0400 | 479.38 |
| 202 step_terrace_canyon | 53.593 | 0.732 | 11 / 127 | 140 / 140 / 40 | 20 | 0.0223 | 0.0254 | 484.19 |
| 203 trench_gravel_endurance | 50.106 | 0.720 | 11 / 114 | 140 / 140 / 40 | 20 | 0.0392 | 0.0414 | 484.89 |
| 204 highland_big_loop | 58.850 | 0.578 | 12 / 131 | 140 / 140 / 40 | 20 | 0.0323 | 0.0355 | 518.02 |
| 205 all_terrain_boss | 55.991 | 0.524 | 13 / 132 | 140 / 140 / 40 | 20 | 0.0472 | 0.0484 | 519.57 |

说明：

- 路径长度由模块 `scene_perimeter_m(cfg)` 读取（`2L + 2πR`）。
- 机器人 body/joint/actuator 每份副本为 7 / 7 / 2，20 份合计 140 / 140 / 40；
  目标体每份 1，合计 20。
- RSS 为整进程占用；各场景模型在进程内顺序构建，内存未在场景间释放。
- 本复验为纯 CPU 数值校验：未开窗、未渲染、未截图、未用 GPU、未做策略评估。
