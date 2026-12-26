# V3 环境层接线说明（随机场景 × 随机目标 → 可运行 MuJoCo 车道）

> 配套模块：`tools/robomaster/world_track_phys/phys_scenes_v3_env.py`
> 配套验证：`tools/robomaster/world_track_phys/verify_v3_env_cpu.py`
> 验证报告：`train_runs/v3_random/verify_v3_env_cpu_report.json`
> 框架版本：MuJoCo 3.11.0 / Python 3.12 / numpy 2.5.5，venv `.venv-sim`。
> 本轮**只在 CPU 上做数值验证**：未启动任何 MuJoCo 桌面窗口、未渲染/截图、未跑 GPU
> 训练或策略评估。

---

## 1. 本轮做了什么

把已落地的两套模块在**环境层**接起来，形成可运行的模型构建与封装：

* **场景侧**：`phys_scenes_v3_random.build_random_scenes_v3()` 提供 5 个长距离多地形
  环线场景（sid 201–205，周长 48.3–58.9 m）。
* **目标侧**：`targets_v3_random` 提供随机形状/尺寸/颜色/纹理与 6 种运动模式。
* **环境层（本轮新增）**：每条副本独立编译一个 MuJoCo 模型 = 1 条 v3 环线地形 +
  1 台 S1 + **1 个富随机目标**（mocap 体，非碰撞）。目标位姿由 `evaluate_motion`
  按物理时间推进，真实非球形状/纹理/运动模式被发射进 XML 并可被 `mj_forward` /
  `mj_step` 驱动，**没有退化成球体 + 正弦**。

批次形态：**5 场景 × 20 副本 × 20 台 S1，每副本 1 个随机目标**（验证脚本实测
100 条车道，报告见 §6）。

## 2. 新建文件清单（绝对路径）

| 文件 | 类型 | 说明 |
|---|---|---|
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\phys_scenes_v3_env.py` | 新环境模块 | 模型构建 + `V3Lane` / `V3VecEnv` + 目标读取接口 |
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\verify_v3_env_cpu.py` | 新 CPU 验证脚本 | 编译/前向/步进、计数、耗时、RSS、目标运动与多样性抽检 |
| `D:\robomaster project\train_runs\v3_random\v3_env_wiring.md` | 本文档 | 接口、运行方式、限制、对接点 |
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\run_v3_visible.py` | 可选窗口运行器（**仅写脚本，本轮未启动**） | `mujoco.viewer.launch_passive` 桌面开窗 + 纯 Python/PIL 截图 |

### 2.1 既有文件改动清单

**空。** 未编辑、未移动、未删除、未改名任何既有文件，包括
`phys_scenes_v2.py`、`phys_rl_env.py`、`phys_terrain.py`、
`assets/robomaster/*.xml`、`eval_sweep_v2.py`，以及并行子任务的
`phys_scenes_v3_random.py`、`targets_v3_random.py`、`verify_v3_cpu.py`、
`validate_v3_random.py` 与其既有报告。

## 3. 复用方式与依赖边界

| 来源 | 用法 | 边界 |
|---|---|---|
| `phys_scenes_v3_random` | 只读 import：`build_random_scenes_v3` / `get_scene_v3` | 未修改 |
| `targets_v3_random` | 只读 import：`sample_target` / `sample_motion` / `evaluate_motion` / `emit_target_xml` / `target_to_dict` / `motion_to_dict` | 未修改 |
| `phys_scenes_v2` | 只读引用公开数据类 `PhysSceneV2Cfg` / `MoverSpec` / `TargetSpec`、S1 模板路径与仿真常数 | 未修改 |
| `phys_terrain` | 只读公开函数 `emit_outer_walls_xml` / `emit_segment_xml` | 未修改 |
| v2 地形/道具发射器 | `_hfield_elev` / `_pose` / `_emit_v2_segment` / `_emit_mover` 四个纯坐标/字符串助手**按 v2 源码逐字复制**进本模块并注明来源 | 复制自 v2，未回写 v2；若 v2 重构需同步该复制块 |

> 说明：v2 官方战场部分正在被场地团队重写，本层只复用稳定的环线地形/道具发射逻辑，
> 不依赖官方战场场景的内部结构。

## 4. 公共接口

### 4.1 工厂函数

```python
from phys_scenes_v3_env import build_v3_lane, build_v3_scene_lanes, V3Lane, V3VecEnv

# 单条车道
lane = build_v3_lane(cfg, seed=2026)

# 某场景 N 条副本
lanes = build_v3_scene_lanes(sid=201, num_envs=20, seed=2026)

# 批处理：每个场景 num_envs 份副本（drop-in 现有训练器契约）
venv = V3VecEnv(scene_ids=None, num_envs=20, seed=2026, render_camera=False)
# 总车道数 = num_envs × 场景数（默认 20 × 5 = 100）；venv.num_envs 为总车道数
obs   = venv.reset()                 # (N, 23) teacher obs, N = venv.num_envs
obs, rew, done, info = venv.step(actions)   # actions: (N, 5)
prop  = venv.proprio_obs()           # (N, 12)
venv.close()
```

`V3VecEnv` 暴露 `.lanes`、`.num_envs`（总车道数）、`.copies_per_scene`、
`.obs_dim=23`、`.proprio_dim=12`、`.action_dim=5`，与现有 `SceneV2VecEnv` /
`MixedSceneVecEnv` 契约一致（`num_envs == len(lanes)`）。

### 4.2 车道（`V3Lane`）动作/观测契约

* 动作：5 维归一化（vx, vy, wz, gyaw, gpitch），20 Hz（`CONTROL_DT=0.05 s`）。
* 教师观测：23 维；本体 proprio：12 维。接口与 `SceneV2Lane` 对齐。
* `reset(spawn_s=None)` / `step(action)` / `teacher_obs()` / `proprio_obs()` / `close()`。

### 4.3 目标读取接口（供“先观察学习目标特征，再追踪”的策略使用）

每条车道在 reset 后可直接读取当前目标的位姿、速度与外观/运动特征：

| 方法 | 返回 | 说明 |
|---|---|---|
| `lane.target_pose()` | `np.ndarray (3,)` | 目标世界坐标 XYZ（mocap 位姿） |
| `lane.target_quat()` | `np.ndarray (4,)` | 姿态四元数 `[w,x,y,z]`；本层 mocap 体无旋转通道，返回单位四元数 |
| `lane.target_velocity()` | `np.ndarray (3,)` | 世界系线速度（m/s），由世界位置有限差分得到 |
| `lane.target_feature()` | `dict` | 外观 + 运动描述（见下） |
| `lane.target_body_id()` | `int` | 目标 body id（`mjOBJ_BODY`） |
| `lane.target_geom_ids()` | `list[int]` | 目标全部 geom id（组合体/条纹环带为多 geom） |

`target_feature()` 结构：

```python
{
  "body_id": int,
  "geom_ids": [int, ...],
  "target": {          # 对应 targets_v3_random.TargetV3
      "shape":   "sphere|box|cylinder|cone|polyhedron|torus|composite",
      "dims":    {...},         # 按形状的度量尺寸（m）
      "rgba":    [r,g,b,a],
      "accent":  [r,g,b,a],
      "texture": "solid|checker|gradient|stripe|noise",
      "radius": float,         # 包围球半径（m）
      "parts":  [...],          # 组合体子部件（非组合体为空）
  },
  "motion": {          # 对应 MotionV3
      "mode": "linear|sine|circle|figure8|waypoint|pause_pulse",
      "v", "amp", "freq", "phase", "z_base", "bob_amp", "bob_freq", ...
  },
}
```

**对接建议（观察-再追踪策略）**：策略在前 K 步只读取 `target_feature()` 与
`target_pose()/target_velocity()` 建立目标外观/运动先验，再输出云台/底盘跟踪动作；
特征字典已包含形状、尺寸、主/强调色、纹理与运动模式，无需从像素反推。

### 4.4 目标运动坐标系

* 目标以出生点为运动模式原点（`target_origin`），按 `evaluate_motion(m, t, origin)`
  在世界系推进；垂向含 `bob` 起伏。
* 可用 `lane.set_target_origin((x, y))` 重置原点（后续如需让目标沿环线走向可在此对接）。
* mocap 体无关节速度，目标速度为位置有限差分；精度受控制周期影响，仅作跟踪反馈用。

## 5. 如何运行

### 5.1 CPU 数值验证（本轮已跑，不开窗不渲染）

```powershell
Set-Location "D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts"
# 快速冒烟（2 副本/场景，10 步）
.\python.exe "D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\verify_v3_env_cpu.py" --num-envs 2 --steps 10
# 全量：5 场景 × 20 副本 × 30 步
.\python.exe "D:\robomaster project\jumper-main\jumper-main\tools\robomaster\world_track_phys\verify_v3_env_cpu.py" --num-envs 20 --steps 30
```

参数：`--scene-ids`（默认 201..205）、`--num-envs`、`--steps`、`--seed`、`--report`。

### 5.2 桌面可见运行器（可选，本轮未启动）

`run_v3_visible.py` 仅写好脚本，**本轮没有执行、没有开窗**（当前桌面有其它任务
占用真实 MuJoCo 窗口）。待可见训练/评测阶段再手动运行：

```powershell
.\python.exe ...\world_track_phys\run_v3_visible.py --scene-ids 201 --num-envs 1 --steps 300 --seed 2026
```

脚本用 `mujoco.viewer.launch_passive` 开真实桌面窗口；截图走离屏 `Renderer` +
PIL 存 PNG（纯 Python），**不调用任何 PowerShell 窗口截图脚本**。

## 6. 本轮已验证（来自真实运行，报告 `verify_v3_env_cpu_report.json`）

* **规模**：5 场景 × 20 副本 = 100 条车道，每副本 1 台 S1 + 1 个随机目标，全部编译通过。
* **计数（每副本）**：S1 车体 7 body / 7 joint / 2 个云台 actuator；目标体 1 个；
  各场景 nbody/ngeom 与 v3 场景基线一致（201: 10/100 量级，205: 13/132 量级）。
* **数值稳定**：`mj_forward` + 30 次 `mj_step` 全部有限，0 NaN、0 发散；
  单步物理 0.024–0.048 ms（最差 ≤0.051 ms）；全量 wall ≈ 3.65 s（< 2 分钟）。
* **目标确实在动**：100 个目标前后位姿差 0.011–0.141 m（30 步 / 0.06 s 窗口），
  无静止目标。
* **多样性（100 个目标全局分布）**：
  - 形状：box 22 / composite 7 / cone 16 / cylinder 12 / polyhedron 8 / sphere 22 / torus 13；
  - 纹理：solid 36 / checker 27 / noise 15 / gradient 14 / stripe 8；
  - 运动：sine 28 / waypoint 18 / circle 15 / linear 15 / figure8 13 / pause_pulse 11。
* **纹理实现事实**（沿用前序实测）：MuJoCo 3.11 原生 `builtin` 仅 `flat/gradient/checker`；
  `stripe` 用强调色环带 geom 近似，`noise` 退化为纯色 rgba，非真实 shader 噪点。

## 7. 已知限制

1. **目标不自动绕环线**：当前目标在世界系内按 v3 运动模式推进，未沿体育场环线
   自主跟随；长距离追逐时可能驶出直道范围（目标为非碰撞 mocap 标记，不影响物理）。
2. **mocap 无姿态/速度通道**：目标姿态固定为单位四元数，线速度为有限差分；
   复合体自转、目标角速度本层未建模。
3. **闭loop 策略未接入**：本轮只做模型构建与数值验证，未加载策略/教师学生网络，
   未出跟踪误差、进度、碰障等指标。
4. **渲染/视觉未验证**：未创建桌面窗口或离屏 Renderer 出帧，未做相机视线 `mj_ray`。
5. **长距离遍历未验证**：短探针从出生平地起步，坡道/台阶/沟渠/hfield 段的端到端
   通行能力未做连续长 rollout。
6. **真机未验证**：几何参数保持真机可部署接口与安全限位，但未接实体 S1。
7. **内存口径**：报告 RSS 为进程累计值（场景内 20 条车道释放前采样），不等于
   单车道稳态占用；8 GB 显存/内存下稳态训练占用未测。

## 8. 未验证项（如实标注）

* 闭环跟踪性能（误差/进度/碰障/成功率）。
* RGB 观感、目标可见性、相机视线遮挡。
* 数十米级全程连续遍历与各地形段爬坡/越沟能力。
* GPU 训练 / 蒸馏 / 评测 sweep 与稳态显存占用。
* 实体 S1 部署与真机运动一致性。
* 目标沿环线自主跟随、复合体自转与目标角速度反馈。
