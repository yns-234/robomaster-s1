# V3 长距离多地形随机跟踪场景 · 设计说明（scene 201–205）

> 配套模块：`tools/robomaster/world_track_phys/phys_scenes_v3_random.py`
> 配套验证：`tools/robomaster/world_track_phys/validate_v3_random.py`
> 验证报告：`train_runs/v3_random/validate_v3_report.json`
> 框架版本：MuJoCo 3.11.0 / Python 3.12 / numpy 2.5.5，venv `.venv-sim`。
> 本批场景**只复用 v2 公开 API**，未修改 `phys_scenes_v2.py`、`phys_rl_env.py`、
> `phys_terrain.py`、任何 `assets/robomaster/*.xml` 或 `eval_sweep_v2.py`。

---

## 1. 任务与设计目标

为「5 个复杂场景 × 20 副本 × 20 台 S1、长距离多地形连续移动中跟踪随机运动目标」
测试任务提供独立的新场景几何模块。硬性要求与落实情况：

| 要求 | 落实 |
|---|---|
| 路径总长数十米级（建议 40–80 m） | 5 个环线周长 48.3–58.9 m（见 §4） |
| 至少 3 种地形段落 | 每场景 8–11 类地形（平地不计入挑战类） |
| 支持 20 副本、每副本 1 台 S1 | 验证脚本每场景构建 20 条独立车道，各 1 台 S1、1 个目标体 |
| 场景号避开 101/102/103 与官方战场 | 使用 201–205 |
| 仅 CPU 几何/编译/步进验证，不开窗口、不渲染、不截图、不跑训练 | 验证全程 `render_camera=False`，未构造 Renderer/viewer |
| 单次验证 ≤ 2 分钟 | 全量 100 车道 + 步进合计 **8.25 s** |

## 2. 复用的 v2 公开 API（只读 import）

| v2 公开符号 | 在本模块的用途 |
|---|---|
| `PhysSceneV2Cfg` | 场景配置容器（同构对象，未子类化） |
| `MoverSpec` | 移动障碍物（有限质量盒体 + 单轴滑动副 + 位置伺服） |
| `TargetSpec` | v2 跟踪目标标记（mocap 球体）参数 |
| `build_scene_v2_model(cfg, attach_robot=True)` | 编译单场景模型（含 1 台 S1），返回 `(model, data, track, meta)` |
| `SceneV2Lane(cfg, seed, render_camera=False)` | 单车道环境，验证脚本据此批量构建 20 副本 |
| `PhysSeg`（来自 `phys_terrain`） | 地形段 `(kind, u0, u1, params)` |
| `StadiumTrack`（来自 `wt_common`） | 环线轨道：两段直道 + 两个半圆转弯；周长 `P = 2L + 2πR` |

**未使用**任何 v2 下划线私有函数；v2 中两个纯坐标小助手 `_pillars` / `_staggered`
（`phys_scenes_v2.py` 第 201–215 行）按任务要求原样复制进本模块，并在代码注释里注明
来源与行号。高度场生成 `_hfield_elev` 由 v2 构建器内部调用，本模块不直接引用，无需复制。

### 2.1 `PhysSceneV2Cfg` 字段对应

| 字段 | 本批取值 / 说明 |
|---|---|
| `sid` | 201, 202, 203, 204, 205 |
| `key` | `v3_s201_...` 等唯一标识 |
| `title` | 中文场景标题 |
| `L` / `R` / `width` | 环线直道半长 / 转弯半径 / 车道宽（m） |
| `v_nom` | 标称巡航速度 0.40–0.44 m/s（奖励归一化用，不参与几何） |
| `segments` | `{"bottom": [PhysSeg...], "top": [PhysSeg...]}`，u 为沿直道弧长 |
| `movers` | `MoverSpec` 列表，1–4 个 |
| `target` | 基线 `TargetSpec`；每回合由 v3 随机化层替换（见 §3） |
| `n_distractors` | 干扰物计数（与 movers 对齐） |
| `difficulty_note` | 难度备注 |
| `track_kind` | 缺省 `"stadium"`（闭合环线）；未使用 `rect` |
| `walls` | 缺省 `True`，发射环线外圈护墙 |
| `terminate_on_contact` | 缺省 `False`（本批不是官方战场硬碰障规则） |

### 2.2 地形段参数（沿用 v2 安全包络）

| 段类 | 关键参数 | 安全边界（本批取值） |
|---|---|---|
| `hfield` | `amp` 起伏幅值, `seed` | amp ≤ 0.020 m，边缘 taper 到平地 |
| `ramp_up/down` | `H` 抬升高度 | 坡度 ≤ 5.1°（v2 上限 10.5°） |
| `platform` | `H` 台面高度 | 与 ramp 配对，H ≤ 0.08 m |
| `stairs` | `n`, `rise`, `tread`, `plat` | 单级 rise 0.012 m，tread 0.07 m，台面 0.14 m |
| `trench` | `gap`, `lip` | gap 0.11–0.12 m（轮距 0.22 m 可跨越），lip 0.015 m |
| `gravel` | `mu`, `n_pebbles`, `seed` | 低附着 mu 0.30–0.36，半埋卵石 |
| `rough` | `A`, `n_rows` | 低肋条起伏 0.012–0.013 m |
| `ice` | — | 薄冰面 mu 0.08 |
| `narrow` | `width` | 廊宽 0.40–0.46 m，净宽余量 > 0.04 m |
| `pillars` | `pillars=[(u, d, r), ...]` | 圆柱桩，中心留可通行走廊 |
| `flat` | — | 出生区/过渡平地（不计挑战类） |

## 3. 目标 / 运动随机化接口（最终签名）

并行子任务 `targets_v3_random.py` 已落地于同目录。本模块对其采用**保护式导入**：
存在则委托，缺失则退回内置默认值，保证本模块可独立运行。

最终落地的公共签名（已读取对方文件核对，非假设）：

```python
# targets_v3_random.py
sample_target(rng: np.random.Generator) -> TargetV3
sample_motion(rng: np.random.Generator, length_m: float = 30.0) -> MotionV3
to_target_spec(t: TargetV3, motion: MotionV3 | None) -> TargetSpec
evaluate_motion(m: MotionV3, t: float, origin=(0,0,0)) -> np.ndarray
```

- `TargetV3` 字段：`shape, dims(dict), rgba, accent, texture, radius(bounding m), parts[list]`。
- `MotionV3` 字段：`mode(linear|sine|circle|figure8|waypoint|pause_pulse), v, amp,
  freq, phase, z_base, bob_amp, bob_freq, length_m, waypoints, duty, period`。

本模块暴露的桥接入口（供环境层在回合 reset 时调用）：

```python
sample_target_v3(rng) -> TargetV3            # 委托并行模块，否则本地默认
sample_motion_v3(rng, length_m) -> MotionV3  # 委托并行模块，否则本地默认
target_spec_from_v3(tgt, motion=None) -> TargetSpec  # 映射到 v2 TargetSpec
```

说明：v2 构建器只发射球体标记；非球形状/纹理/非正弦运动的富渲染由环境层
（`emit_target_xml`）负责，本模块只接配置侧。基线 `TargetSpec` 写在每个 cfg 里，
即使随机化层缺席也能编译出可跟踪的默认球体目标。

## 4. 场景总览

| sid | key | 直道 L (m) | 转弯 R (m) | 宽 (m) | 周长 P (m) | 挑战地形数 | movers | 最大坡度 (°) | 最窄廊净余量 (m) |
|---|---|---|---|---|---|---|---|---|---|
| 201 | v3_s201_rolling_hills_marathon | 16.0 | 2.6 | 1.6 | 48.34 | 8 | 1 | 5.00 | 0.10 |
| 202 | v3_s202_step_terrace_canyon | 18.0 | 2.8 | 1.5 | 53.59 | 11 | 2 | 5.08 | 0.09 |
| 203 | v3_s203_trench_gravel_endurance | 15.0 | 3.2 | 1.5 | 50.11 | 8 | 2 | 0.00 | 0.09 |
| 204 | v3_s204_highland_big_loop | 20.0 | 3.0 | 1.6 | 58.85 | 11 | 3 | 5.08 | 0.08 |
| 205 | v3_s205_all_terrain_boss | 17.0 | 3.5 | 1.6 | 55.99 | 11 | 4 | 5.08 | 0.09 |

平面布局：闭合环线。底部直道（y=−R，朝 +x）从出生区出发；右端半圆转弯；
顶部直道（y=+R，朝 −x）；左端半圆转弯回起点。地形段沿两条直道弧长 `u` 排布，
转弯段为普通平地。场地外接矩形 x∈[−L/2, L/2]、y∈[−R−w/2, R+w/2]，
落在 v2 构建器 25×25 m 地板平面之内。

## 5. 逐场景详述

### 5.1 场景 201 · 丘陵马拉松环线（入门长距）

- **定位**：最长距入门，连续起伏 + 附着混合，单个扫动道具。
- **周长** 48.34 m；**地形类**：hfield、ramp_up/down、gravel、rough、ice、pillars、narrow。
- **底部直道**（朝 +x）：

| 段 | u0–u1 (m) | 类 | 关键参数 |
|---|---|---|---|
| 1 | 0.00–1.20 | flat | 出生区 |
| 2 | 1.20–6.20 | hfield | amp 0.018, seed 201 |
| 3 | 6.20–7.00 | ramp_up | H 0.07 |
| 4 | 7.00–7.80 | ramp_down | H 0.07 |
| 5 | 7.80–11.00 | gravel | mu 0.35, 14 卵石, seed 202 |
| 6 | 11.00–14.00 | rough | A 0.012, 8 肋条 |
| 7 | 14.00–16.00 | flat | 过渡 |

- **顶部直道**（朝 −x）：flat 0.00–1.00 → ice 1.00–3.00 → pillars 3.00–6.50（双桩 ±0.26）
  → hfield 6.50–11.00（amp 0.016, seed 203）→ narrow 11.50–14.00（宽 0.44）→ flat 14.00–16.00。
- **Movers**：顶部 u=8.00 横向扫动，amp 0.20 m，0.35 Hz。
- **目标运动**：基线 `TargetSpec`（球体 r=0.10，领先 1.05 m，横摆 0.20 m/0.55 Hz，
  悬高 0.26 m，垂向 bob 0.05 m/0.45 Hz）；回合级形状/运动由 §3 随机化层替换。

### 5.2 场景 202 · 台阶峡谷环线

- **定位**：低台阶 terrace + 窄廊峡谷 + 爬坡台面，双道具。
- **周长** 53.59 m；**地形类**：stairs、narrow、hfield、ramp_up、platform、ramp_down、
  gravel、trench、rough、ice、pillars。
- **底部直道**：flat 0.00–1.20 → stairs 1.20–2.00（3 级, rise 0.012, tread 0.07, plat 0.14）
  → narrow 2.40–5.20（宽 0.42）→ hfield 5.20–9.50（amp 0.019, seed 211）
  → ramp_up 9.50–10.40（H 0.08）→ platform 10.40–11.20（H 0.08）
  → ramp_down 11.20–12.10（H 0.08）→ gravel 12.10–15.00（mu 0.34, 14 卵石, seed 212）
  → flat 15.00–18.00。
- **顶部直道**：flat 0.00–1.00 → trench 1.00–1.90（gap 0.12）→ rough 1.90–4.50
  → pillars 4.50–8.50（交错双门 5.00/7.00）→ ice 8.50–10.50 → gravel 10.50–13.50
 （mu 0.36, 12 卵石, seed 213）→ narrow 13.80–16.00（宽 0.44）→ flat 16.00–18.00。
- **Movers**：底部 u=3.80 横向（amp 0.18, 0.40 Hz）；顶部 u=11.00 横向（amp 0.16, 0.50 Hz, 相位 1.4）。

### 5.3 场景 203 · 沟渠碎石耐力环线

- **定位**：两处沟渠 + 长碎石低附着，台阶与起伏补充，双道具。
- **周长** 50.11 m；**地形类**：trench、gravel、hfield、stairs、rough、ice、pillars、narrow。
- **底部直道**：flat 0.00–1.20 → trench 1.20–2.10（gap 0.12）→ gravel 2.10–5.50
 （mu 0.32, 16 卵石, seed 221）→ hfield 5.50–9.00（amp 0.018, seed 222）
  → stairs 9.00–9.80（3 级）→ rough 9.80–12.50 → flat 12.50–15.00。
- **顶部直道**：flat 0.00–1.00 → ice 1.00–2.80 → pillars 2.80–6.80（三桩 ±0.25）
  → trench 6.80–7.70（gap 0.11）→ hfield 7.70–11.50（amp 0.017, seed 223）
  → narrow 11.80–14.00（宽 0.42）→ flat 14.00–15.00。
- **Movers**：底部 u=4.00（amp 0.18, 0.42 Hz, 相位 0.3）；顶部 u=9.00（amp 0.16, 0.48 Hz, 相位 1.8）。

### 5.4 场景 204 · 高地大环（最长直道）

- **定位**：20 m 直道最长环线，爬坡台面 + 台阶 + 长碎石肋条，三道具。
- **周长** 58.85 m；**地形类**：hfield、ramp_up、platform、ramp_down、stairs、gravel、
  rough、narrow、pillars、ice、trench。
- **底部直道**：flat 0.00–1.20 → hfield 1.20–6.00（amp 0.020, seed 231）
  → ramp_up 6.00–6.90（H 0.08）→ platform 6.90–7.70（H 0.08）→ ramp_down 7.70–8.60
 （H 0.08）→ stairs 8.60–9.40（3 级）→ gravel 9.40–13.00（mu 0.33, 16 卵石, seed 232）
  → rough 13.00–16.50（10 肋条）→ flat 16.50–20.00。
- **顶部直道**：flat 0.00–1.00 → narrow 1.00–3.80（宽 0.40）→ pillars 3.80–7.80
 （交错双门 4.50/6.30）→ ice 7.80–10.00 → trench 10.00–10.90（gap 0.12）
  → hfield 10.90–15.50（amp 0.018, seed 233）→ gravel 15.50–18.50（mu 0.35, 12 卵石, seed 234）
  → flat 18.50–20.00。
- **Movers**：底部 u=3.50 / 10.50；顶部 u=6.00（横向，amp 0.16–0.18，0.40–0.55 Hz）。

### 5.5 场景 205 · 全地形 Boss 环线

- **定位**：汇集全部 v2 地形类，4 个扫动道具，最重场景。
- **周长** 55.99 m；**地形类**：hfield、stairs、trench、gravel、ramp_up、platform、
  ramp_down、rough、narrow、pillars、ice。
- **底部直道**：flat 0.00–1.20 → hfield 1.20–4.80（amp 0.020, seed 241）
  → stairs 4.80–5.60（3 级）→ trench 5.60–6.50（gap 0.12）→ gravel 6.50–9.50
 （mu 0.30, 16 卵石, seed 242）→ ramp_up 9.50–10.40（H 0.08）→ platform 10.40–11.00
 （H 0.08）→ ramp_down 11.00–11.90（H 0.08）→ rough 11.90–14.50（9 肋条）
  → flat 14.50–17.00。
- **顶部直道**：flat 0.00–1.00 → narrow 1.00–3.40（宽 0.42）→ pillars 3.40–7.00
 （三桩 ±0.25）→ ice 7.00–9.00 → hfield 9.00–12.50（amp 0.018, seed 243）
  → gravel 12.50–15.00（mu 0.34, 12 卵石, seed 244）→ narrow 15.30–16.80（宽 0.44）
  → flat 16.80–17.00。
- **Movers**：底部 u=3.00 / 7.20 / 11.20；顶部 u=5.20（横向，amp 0.16，0.40–0.55 Hz）。

## 6. 验证结果（CPU 无渲染）

验证脚本：`validate_v3_random.py`；报告：`validate_v3_report.json`。
解释器：`.venv-sim\Scripts\python.exe`，mujoco 3.11.0。

### 6.1 已验证（真实运行测量）

**静态设计校验（5 场景全部通过）**
- sid ∈ 201–205；周长 48.34–58.85 m，均 ≥ 40 m；挑战地形类 8–11 类（≥3）。
- 段内 `0 ≤ u0 < u1 ≤ L`，同侧边段不重叠、顺序正确。
- 最大坡度 0.00–5.08°（≤ 10.5°）；最窄廊净余量 0.08–0.10 m（> 0.04）。
- 台阶所需长度 ≤ 段长；沟渠 gap ≤ 0.13 m、段长 ≥ 0.7 m。

**单场景编译 + 步进（每场景 1 台 S1）**

| sid | 编译 (s) | nbody | ngeom | nq | nu | 前向 Δx (m) | 车体 z (m) | 滚/俯仰 (°) |
|---|---|---|---|---|---|---|---|---|
| 201 | 0.084 | 10 | 99 | 14 | 7 | +0.01 | 0.0725 | ~0 / 0 |
| 202 | 0.036 | 11 | 127 | 15 | 8 | +0.01 | 0.0725 | ~0 / 0 |
| 203 | 0.034 | 11 | 114 | 15 | 8 | +0.01 | 0.0725 | ~0 / 0 |
| 204 | 0.037 | 12 | 131 | 16 | 9 | +0.01 | 0.0725 | ~0 / 0 |
| 205 | 0.037 | 13 | 132 | 17 | 10 | +0.01 | 0.0725 | ~0 / 0 |

- `mj_forward` 后 qpos/qvel 全部有限；`target_marker` 目标体存在；`base_link` 恰 1 台。
- 205 含 2 个 hfield 资产（`bottom_1_hfield_hf`、`top_4_hfield_hf`），高程缓冲已填充。
- 50 步驱动（0.25 m/s，0.1 s）后状态有限、未侧翻/俯仰超限。

**20 副本批处理（每场景 20 车道，各 1 台 S1 + 1 目标，每车道 5 步零动作步进）**

| sid | 20 车道构建 (s) | base_link 体 | 目标体 | 最差 \|滚\| (°) | 最差 \|俯仰\| (°) |
|---|---|---|---|---|---|
| 201 | 0.677 | 20 | 20 | 0.01 | 0.01 |
| 202 | 0.712 | 20 | 20 | 0.01 | 0.01 |
| 203 | 0.619 | 20 | 20 | 0.01 | 0.01 |
| 204 | 0.561 | 20 | 20 | 0.01 | 0.01 |
| 205 | 0.579 | 20 | 20 | 0.01 | 0.03 |

- 全量合计 **8.25 s**（含 5 单场景编译 + 100 车道构建与步进），无 NaN、无发散。
- 桥接层：并行模块在位时委托 `sample_target/sample_motion/to_target_spec`；
  屏蔽 `targets_v3_random` 后回退本地默认（sphere / linear，r=0.10, z=0.26），模块可独立运行。

### 6.2 未验证（如实标注）

- **闭环策略跟踪性能**：未加载任何策略/教师学生网络，未出跟踪误差、进度、碰障等指标。
- **渲染与视觉**：未创建 Renderer/桌面窗口，未出 RGB 帧、未见视感、未做相机视线 `mj_ray` 检查。
- **长距离全程遍历**：0.1 s 探针仅从出生平地起步；各坡道/台阶/沟渠/hfield 段的端到端
  爬坡与通行能力未做连续长 rollout 验证。
- **富目标渲染**：非球形状、纹理、circle/figure8/waypoint/pause_pulse 运动由环境层
  （`emit_target_xml` / `evaluate_motion`）负责，本批未在场景模型内实例化。
- **GPU 训练/评估**：未跑 PPO/蒸馏/评测 sweep；8 GB 显存下 20 车道稳态训练内存占用未测。
- **真机部署**：未接实体 S1；几何参数保持真机可部署接口与安全限位，但未上真机验证。
- **桩阵 BFS 走廊**：本批只做几何余量与坐标核对，未重跑 v1 的二维 BFS 可达性扫描。

## 7. 文件清单与改动清单

### 7.1 本次新建文件（绝对路径）

| 文件 | 类型 | 说明 |
|---|---|---|
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\phys_scenes_v3_random.py` | 新场景模块 | `build_random_scenes_v3()` / `get_scene_v3()` / 目标桥接 |
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\validate_v3_random.py` | 新验证脚本 | CPU 静态校验 + 单场景编译步进 + 20 车道批处理 |
| `D:\robomaster project\train_runs\v3_random\scene_design.md` | 本设计文档 | 布局/长度/地形/接口对应 |
| `D:\robomaster project\train_runs\v3_random\validate_v3_report.json` | 验证报告 | 脚本自动生成的测量结果 |

### 7.2 既有文件改动清单

**空。** 未编辑、未移动、未删除、未改名任何既有文件，包括
`phys_scenes_v2.py`、`phys_rl_env.py`、`phys_terrain.py`、
`assets/robomaster/*.xml`、`eval_sweep_v2.py` 以及并行子任务的
`targets_v3_random.py` / `verify_v3_cpu.py` / 其报告与目录。

## 8. 后续接入建议（不在本批验证范围）

1. 环境层在 reset 时调用 `sample_target_v3` / `sample_motion_v3` /
   `target_spec_from_v3`，用 `emit_target_xml` 替换默认球体目标。
2. 若需矢量环境直接按 sid 取场景，可在环境层用 `get_scene_v3(sid)` 替代
   `get_scene_v2(sid)`（`SceneV2Lane` 车道接口保持不变）。
3. 长 rollout 遍历与策略跟踪指标，待后续桌面可见训练/评测阶段补测，并按
   截止时间硬约束如实汇报已完成/未完成项。
