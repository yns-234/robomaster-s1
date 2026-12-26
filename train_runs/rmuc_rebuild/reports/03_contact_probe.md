# 03 · 机器人-场地接触 / 穿透实测探针（headless）

## 1. 做了什么

在**不改动任何既有建模代码、不打开任何可视化窗口、不做任何渲染**的前提下，编写了一个纯
MuJoCo headless 探针，在整段 rollout 的每个物理步后遍历 `data.contact[0:data.ncon]`，
如实测量机器人 geom 与场地 geom 之间的接触距离（穿透/嵌入/穿模），并落盘 JSON。

- 工具：`D:\robomaster project\train_runs\rmuc_rebuild\tools\contact_probe\contact_probe.py`
- 本次实测结果：`D:\robomaster project\train_runs\rmuc_rebuild\tools\contact_probe\probe_s101.json`
- 场景入口（只读参考，未修改）：
  `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\phys_scenes_v2.py`
  的 `get_scene_v2(sid)` / `build_scene_v2_model(cfg)` / `SceneV2Lane`
- Python 解释器（契约指定唯一）：
  `D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`
- 运行环境：MuJoCo 3.11.0，NumPy 2.5.5；`option timestep=0.002 s`，控制分频 `DECIMATION=25`。

## 2. 工具用法

```powershell
# 内置 RMUC 场景（101 / 102 / 103）
& "D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe" `
  "D:\robomaster project\train_runs\rmuc_rebuild\tools\contact_probe\contact_probe.py" `
  --scene 101 --steps 300 --seed 0 --policy line --out probe_s101.json

# 后续集成后的独立 XML 场景
& "...\python.exe" contact_probe.py --model-xml path\to\scene.xml --steps 300 `
  --seed 0 --policy zero --out out.json
```

| 参数 | 含义 | 默认 |
|---|---|---|
| `--scene <sid>` | 内置场景编号（101/102/103）；与 `--model-xml` 二选一 | 无 |
| `--model-xml <path>` | 独立编译用 XML，供后续集成场景使用 | 无 |
| `--steps N` | 控制步数量（每控制步 = 25 个物理步） | 300 |
| `--seed S` | 随机策略 / 场景随机种子 | 0 |
| `--policy {zero,random,line}` | `zero` 零速静置；`random` 均匀随机车体速度；`line` 沿任务线 nominal 速度直行 | `zero` |
| `--embed-steps N` | 持续嵌入判定所需的连续物理步数 | 5 |
| `--out <json>` | 结果 JSON 落盘路径（必填） | — |
| `--jumper-root` | jumper-main 仓库根（仅用于只读 import） | `D:\robomaster project\jumper-main\jumper-main` |

headless 保证：工具内只使用 `mujoco.MjModel` / `mujoco.MjData` / `mujoco.mj_step`，
**不创建 `mujoco.viewer`、不创建 `mujoco.Renderer`、不生成任何窗口或图像**。

## 3. 判定口径（验收按此执行）

### 3.1 接触对筛选

- 机器人子树：模型中带 freejoint 的 body（本机为 `base_link`）及其全部后代 body；
  用 `model.geom_bodyid` 判定每个 geom 是否属于机器人。
- 场地 geom：机器人子树之外的全部 geom（地面、围挡、高地、静态障碍、可移动道具）。
- 只统计**机器人 ↔ 场地**接触对；机器人-机器人、场地-场地接触对跳过。
- `target_geom`（mocap 标记，`contype=0`）不参与判定。

### 3.2 距离符号与穿透深度

- 直接读取 MuJoCo 接触 `contact.dist`：**负值 = 两 geom 重叠（穿透）**，正值 = 间隙。
- 穿透深度报告为正值：`max_penetration_depth = -min(dist)`（仅当 min dist < 0）。
- 目标阈值：**最大穿透深度 < 1 mm（0.001 m）**；`dist < -0.005 m` 记为深穿透。

### 3.3 持续嵌入（persistent embedding）

- 口径：**同一 (机器人 geom, 场地 geom) 接触对连续 `N` 个物理步 `dist < 0`** 即判一次持续嵌入；
  任一步 `dist >= 0` 该对计数清零。
- `N = 5`（`--embed-steps 5`）。理由：物理步长 `dt = 2 ms`，5 步 = 10 ms；
  用于滤除单个求解步上的约束抖动，同时抓住持续卡入几何的接触。N 可按验收需要调整。
- 事件记录：机器人 geom 名、场地 geom 名、场地类别、起始控制步、触发控制步、
  连续步数、该段最小 `dist`。

### 3.4 穿围挡 / 穿高地 / 穿建筑（AABB  breach）

- 对每个静态场地 geom（排除地面、可移动道具、mocap 标记）计算世界 AABB：
  - box：`geom_xpos ± geom_size`；sphere/capsule：`xpos ± size[0]`；cylinder：按半径/半高近似；
    plane / hfield / ellipsoid / mesh 不做 AABB 判定（记为跳过，见局限）。
- 判定：机器人 root body 位置落入该 AABB（轴向容差 `1 cm`）**且** root 高度低于 geom 顶面
  `2 cm` 以上，记一次 breach；类别分为 `fence`（围挡）/ `high_ground`（高地）/ `obstacle`（建筑障碍）。
- 辅助口径：任一机器人↔障碍接触 `dist < -0.005 m` 另记为深穿透事件。

### 3.5 地面支撑接触单列

车轮与地面的静置接触在 MuJoCo 接触约束下通常带有亚毫米级轻微负重叠，属正常支撑求解结果，
**不计入穿透/嵌入/穿模失败判定**，单独统计在 `penetration_stats_floor_resting` 与
`max_penetration_depth_m_floor_resting` 中。失败判定只使用障碍流（围挡/高地/建筑/道具）。

### 3.6 失败汇总

`verdict = PASS` 当且仅当全部成立：障碍流最大穿透 < 1 mm；无持续嵌入；无静态 geom breach；
无深穿透；机器人未翻车（|roll| 或 |pitch| > 38°）或状态非有限。任一不满足记 `FAIL`，
`fail_reasons` 列出具体条目。

## 4. 本次实测结果（scene 101，如实记录）

### 4.1 运行配置

| 项 | 值 |
|---|---|
| 场景 | 101 · `rmuc_a_central_tunnel`（RMUC-A 中央高地隧道） |
| 策略 | `line`（沿任务线直行，vx = `cfg.v_nom = 0.42 m/s`，无航向保持） |
| 控制步 / 物理步 | 300 / 7500（仿真时长 15.0 s） |
| 种子 | 0 |
| 机器人初始位置 | (-5.900, 0.000, 0.0731) m |
| 机器人末位置 | (-2.168, -1.035, 0.0725) m |
| 总位移 | 3.873 m |

### 4.2 汇总指标

| 指标 | 实测值 | 阈值 / 判定 |
|---|---|---|
| 全场最小接触 `dist` | **-2.658 mm** | — |
| 障碍流最大穿透深度 | **2.658 mm** | 目标 < 1 mm → **不达标** |
| 地面静置最大重叠 | 0.606 mm | 单列，不计失败 |
| 持续嵌入事件 | **7 起** | 阈值 N=5 连续物理步 → **不达标** |
| 深穿透（< -5 mm） | 0 起 | — |
| AABB breach（围挡/高地/建筑） | 0 / 0 / 0 | — |
| 翻车 / 非有限状态 | 无（最大 \|roll\| 0.046°，最大 \|pitch\| 0.026°） | — |
| 出现障碍接触的控制步 | 127 / 300 | — |
| **总判定** | **FAIL** | `max_penetration_obstacle>=1mm`；`persistent_embedding_obstacle` |

障碍流负接触统计（`dist < 0` 的接触样本，共 8404 个）：

| 分位 | dist (m) | 折合穿透深度 |
|---|---|---|
| min | -2.658e-3 | 2.658 mm |
| mean | -9.865e-5 | 0.099 mm |
| p50 | -2.530e-5 | 0.025 mm |
| p90 | -3.934e-6 | 0.0039 mm |
| p99 | -4.089e-7 | 0.00041 mm |

说明：p90 以内的“负接触”普遍在 0.01 mm 量级，属接触约束求解的浅重叠；
**真正超标的是个别离群接触**（见 4.3），不能用“绝大多数接触很浅”掩盖 2.66 mm 的实测峰值。

### 4.3 持续嵌入事件明细（7 起）

| # | 机器人 geom | 场地 geom | 类别 | 起始步 | 触发步 | 连续步数 | 段内最小 dist |
|---|---|---|---|---|---|---|---|
| 1 | bumper_front_col | mover_0_g | mover | 79 | 83 | 5 | -1.372 mm |
| 2 | wheel_fr_col | mover_0_g | mover | 79 | 83 | 5 | -0.869 mm |
| 3 | wheel_rr_col | mover_0_g | mover | 140 | 144 | 5 | -1.388 mm |
| 4 | wheel_fr_col | wall_res_island_small | obstacle | 220 | 224 | 5 | -0.771 mm |
| 5 | wheel_fl_col | wall_high_central_R | high_ground | 239 | 243 | 5 | -1.127 mm |
| 6 | wheel_rr_col | wall_res_island_small | obstacle | 250 | 254 | 5 | -0.395 mm |
| 7 | bumper_front_col | wall_high_central_R | high_ground | 252 | 256 | 5 | -0.015 mm |

按场地 geom 的最差障碍接触深度：

| 场地 geom | 最差 dist | 折合穿透 |
|---|---|---|
| mover_0_g | -2.658 mm | 2.658 mm（出现在控制步 144） |
| wall_high_central_R | -1.983 mm | 1.983 mm |
| wall_res_island_small | -1.346 mm | 1.346 mm |

其余场地 geom（base_red / outpost_red / fort_red / radar_base / res_island_big /
high_trap / dart_station / high_central_L / 围挡四面 / mover_1_g）在本段 rollout 中
**未进入接触**，因此未出现在接触参数快照中。

### 4.4 接触参数快照（实际进入接触的场地 geom）

摘自 `probe_s101.json → contact_param_snapshot`：

| geom | 类别 | contype/conaffinity | margin (m) | solref | solimp | friction (滑/滚/扭) |
|---|---|---|---|---|---|---|
| floor | floor | 1 / 1 | 0.0 | [0.02, 1.0] | [0.9, 0.95, 0.001, 0.5, 2.0] | [1.0, 0.005, 0.0001] |
| wall_res_island_small | obstacle | 1 / 1 | 0.0 | [0.02, 1.0] | [0.9, 0.95, 0.001, 0.5, 2.0] | [0.6, 0.005, 0.0001] |
| wall_high_central_R | high_ground | 1 / 1 | 0.0 | [0.02, 1.0] | [0.9, 0.95, 0.001, 0.5, 2.0] | [0.6, 0.005, 0.0001] |
| mover_0_g | mover | 1 / 1 | 0.0 | [0.02, 1.0] | [0.9, 0.95, 0.001, 0.5, 2.0] | [0.45, 0.005, 0.0001] |

机器人侧进入接触的 geom：`bumper_front_col`、`wheel_fl_col`、`wheel_fr_col`、
`wheel_rl_col`、`wheel_rr_col`；其 `contype/conaffinity/margin/solref/solimp/friction`
见 JSON 同名字段。

### 4.5 轨迹包络

- x：-5.896 → -2.168 m；y：-1.040 → +0.294 m；z：0.0723 → 0.0726 m。
- 直行策略无航向/横向保持，后期 y 偏到 -1.03 m，擦到中央高地右侧与资源岛小块；
  本段只前进了约 3.73 m（x 方向），未跑完全线。

## 5. 已知局限（如实交代）

1. **策略朴素**：`line` 为开环直行，无航向保持、无避障，漂移后擦障不能代表训练后策略的
   接触水平；探针测的是“当前场景几何 + 该策略”下的真实接触，不是策略验收。
2. **AABB 为 root 位置启发式**：穿模判定用 root body 位置是否进入障碍 AABB，
   不是逐 geom 的穿透体积/穿透深度积分；mesh、ellipsoid 类型 geom 暂跳过 AABB 判定。
3. **快照覆盖有限**：参数快照只包含实际进入接触的 geom；未接触 geom 的碰撞属性需另查模型 XML。
4. **样本量**：本次仅 seed 0 一条 300 步 rollout；分位数与事件计数的统计置信有限，
   后续应补多种子 / 多策略 / 102、103 场景对照。
5. **纯数值口径**：未做任何离屏或桌面渲染，没有视觉复核；所有结论来自接触约束求解输出的
   `contact.dist` 与 body/geom 位置，未用“看起来没穿”替代实测数字。
6. **mover 为有限质量道具**：机器人推挤道具时的重叠可能包含道具被推动过程中的瞬态接触，
   与静态墙体的嵌入性质不完全相同，报告中已按类别分别列出。

## 6. 未修改声明

- 未修改 `phys_scenes_v2.py`、`chassis_guard.py`、`mecanum_physics.py`、
  `eval_sweep_v2.py` 及任何既有建模/训练代码；探针仅以只读方式 import 场景入口。
- 未打开 MuJoCo 可视窗口、未创建 Renderer、未安装新软件包、未触碰真机 / ADB / 串口。
- 本任务新增文件均位于 `train_runs\rmuc_rebuild\tools\contact_probe\` 与
  `train_runs\rmuc_rebuild\reports\` 内。

## 7. 交付清单

- `D:\robomaster project\train_runs\rmuc_rebuild\tools\contact_probe\contact_probe.py` — headless 接触探针 CLI
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\contact_probe\probe_s101.json` — scene 101 · 300 步实测结果
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\03_contact_probe.md` — 本报告
