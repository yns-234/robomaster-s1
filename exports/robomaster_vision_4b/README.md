# Batch 4b · RoboMaster S1 摄像头视觉避障（`robomaster.vision_avoid`）

> 范围：只写代码 / 配置 / 入口 / 方案文档，**不启动长训练**。当前 GPU 被 4a 蛇形避障训练占用，
> 本轮只做了 py_compile、import、CPU 张量形状/教师 checkpoint 严格加载等静态验证；需要 GPU 或
> 真实渲染的冒烟命令见第 7 节，交由 Organizer 在 4a 训练结束后执行。

## 1. 背景与目标

在 Batch 4a v2.6 蛇形走廊环境（5 个交错障碍在 x = 0.90 / 1.85 / 2.80 / 3.75 / 4.70 m，
走廊 |y| ≤ 0.62 m，终点 x = 5.15 m）基础上，把 actor 的感知从 27 维特权低维向量替换为
S1 车载前视相机的 RGB 图像；critic 仍使用特权低维观测。4a 教师 checkpoint：
`logs\robomaster_s1\robomaster.avoid\2026-12-20_19-52-59`。

交付内容：

- 新任务包 `tasks\robomaster\vision_avoid\`（环境配置、视觉 DR、PPO 超参）；
- CNN 学生策略 + 教师/学生加载工具 `tools\robomaster\vision_models.py`；
- 教师→学生蒸馏入口 `tools\robomaster\train_vision_distill.py`（BC / DAgger）；
- 评估入口 `tools\robomaster\eval_vision_avoid.py`（标准布局 + 随机布局成功率、轨迹 JSON）；
- 本方案文档与静态检查报告。

## 2. 调研结论：mjlab 是否支持图像观测 / 相机渲染

调研了仓库内 vendored 的 `rl\mjlab\` 与 `rl\rsl_rl\`（只读，未改动）：

1. **相机传感器已存在**：`mjlab.sensor.CameraSensorCfg` / `CameraSensor`（`rl\mjlab\sensor\camera_sensor.py`）。
   相机可包裹 S1 XML 中已有相机，或按 `parent_body / pos / quat / fovy / width / height` 新建；
   渲染数据 `camera.data.rgb` 形状 `[N, H, W, 3]` uint8，另有 depth / segmentation。
   Batch-3 预览工具 `tools\robomaster\camera_preview.py` 已经走通了这条相机读取路径。
2. **观测管理器支持图像项**：`ObservationGroupCfg` 的每个 term 返回任意张量；单 term 组
   `concatenate_terms=True` 不会拼维度。rsl_rl 的 `CNNModel`（`rl\rsl_rl\models\cnn_model.py`）
   按张量维度识别 2D 观测（`B, C, H, W`，通道在前），CNN 编码器输出展平后接 MLP 头。
3. **渲染后端**：warp（mujoco_warp）离屏渲染到 GPU 张量；native 后端走 MuJoCo offscreen
   Renderer（CPU）。`mjlab.sensor.SensorContext` 统一管理相机缓冲，相机位姿跟随其父刚体。
4. **现成蒸馏算法**：rsl_rl 自带 `Distillation` / `DistillationRunner`，但其 teacher / student
   消费同一份 obs；本项目 teacher 是特权 MLP、student 是图像 CNN，观测分组不同。为避免改动
   `rl\rsl_rl\*`，蒸馏循环在自有脚本内实现（教师只推理、学生可训练），PPO 微调保留为可选
   阶段，走 stock runner + 4b `rl_cfg.py` 的 CNN actor 配置。

**选定路线**：mjlab 相机传感器 + 观测组接入（actor=RGB，teacher=4a 低维，critic=特权低维），
自有脚本做 BC/DAgger 蒸馏；不另写 warp 离屏渲染管线。

## 3. 任务包结构与观测分组

| 观测组 | 内容 | 用途 |
| --- | --- | --- |
| `actor` | 车载前视相机 RGB，`[N, 3, H, W]` float ∈ [0,1]，通道在前（默认 96×54，可选 64×64） | 学生策略输入 |
| `teacher` | 4a actor 低维 27 维：IMU 角速度(3) + 5 障碍相对位置/半径(15) + 目标方向/距离(3) + 走廊状态(3) + 上一步动作(3) | 蒸馏时给学生打标签；不上真机 |
| `critic` | teacher 27 维 + 机体线速度(3) = 30 维，与 4a critic 一致 | 价值函数特权观测 |

- 动作：与 4a 相同的 20 Hz 机体坐标系底盘速度指令（`BodyFrameVelocityActionCfg`），Batch-2
  机械写实参数（牵引/横移效率/电机滞后/0–3 步延迟），play 模式取名义值。
- 奖励 / 终止 / 重置：**直接复用** `common\mdp\avoid.py` 与 `common\scene_obstacles.py`，
  4b 包内只做接线，不改这些文件。奖励权重与 4a v2.6 一致（progress / time / clearance /
  lane_guidance / gate / action_rate / collision / out_of_bounds / goal）。
- 场景：`make_avoid_spec_fn()` 蛇形走廊 + 视觉护栏 + 终点线；相机挂在云台俯仰连杆上，
  位姿/俯仰/120° 对角 FOV 复用 Batch-3 占位常量。

## 4. 学生模型结构与参数量

`tools\robomaster\vision_models.py`

- 编码器 `VisionCNNEncoder`：
  - Conv 3→16，k5，s2，pad2，ELU
  - Conv 16→32，k3，s2，pad1，ELU
  - Conv 32→32，k3，s2，pad1，ELU
  - AdaptiveAvgPool 4×4 → 展平 32·4·4=512 → Linear 512→256，ELU
- 策略头 `VisionActor`：Linear 256→128 → ELU → Linear 128→3（动作均值）。
- 全局池化使编码器与输入分辨率解耦（96×54 / 64×64 均可）。
- **静态实测参数量：179,715（约 18 万，落在 5–20 万区间）**；两种分辨率参数量一致。
- 教师模型：按 4a `rl_cfg` 重建 MLP（隐藏 256/128/64，ELU，经验观测归一化，Gaussian scalar std，
  std 范围 0.35–1.5），从 4a checkpoint 的 `actor_state_dict` **严格加载**（strict=True）。

## 5. 域随机化：已实现 vs 预留

`tasks\robomaster\vision_avoid\vision_cfg.py` 的 `VisionDriftCfg`：

**已实现（观测张量级，无需改渲染器）**

- 亮度（brightness）、对比度（contrast）、饱和度（saturation）、gamma、加性高斯噪声；
  按环境逐帧采样，输出裁回 [0,255]；play/评估模式整体关闭。
- 相机分辨率、纹理/阴影、可见 geom 组在相机传感器配置里固定。

**预留 / 未接线（README 如实标注）**

- 相机安装位姿抖动（pos/rpy jitter）、FOV 抖动：mjlab warp 渲染上下文按模型编译一份相机，
  不暴露按环境逐份编辑相机位姿/FOV 的接口；参数已在 `VisionDriftCfg` 中保留，待后续通过
  warp 相机数据或 per-env geom 位姿路径实现。
- 障碍物颜色抖动、灯光/背景抖动：配置开关保留；当前未逐环境改写 `geom_rgba`。

## 6. 配置项

蒸馏脚本 `tools\robomaster\train_vision_distill.py` 主要参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--teacher-checkpoint` | 4a log root 最新 | 4a 教师 `model_*.pt` |
| `--mode` | `bc` | `bc` 专家滚录行为克隆；`dagger` 学生在策、教师打标 |
| `--image-width` / `--image-height` | 96 / 54 |  actor 图像分辨率（可改 64×64） |
| `--num-envs` | 64 | 并行环境数 |
| `--iterations` | 200 | 蒸馏迭代轮数 |
| `--rollout-steps` | 24 | 每轮采集步数 |
| `--batch-size` | 256 | 训练批大小 |
| `--epochs-per-iter` | 4 | 每轮训练 epoch 数 |
| `--lr` | 1e-3 | Adam 学习率 |
| `--buffer-size` | 20000 | 回放缓冲 FIFO 容量（条数） |
| `--eval-episodes` | 32 | 周期性评估随机布局条数 |
| `--eval-every` / `--save-interval` | 20 / 20 | 评估/存档间隔轮数（0 = 关） |
| `--resume` | 无 | 从已有学生 checkpoint 继续 |
| `--backend` / `--device` | auto | warp/cuda 或 native/cpu |
| `--ppo-iterations` | 0 | 预留：蒸馏后 stock PPO 微调（见第 9 节） |

学生 checkpoint 结构：`student_state_dict` + `config`（图像宽高、动作维、模型类名）+
`teacher_checkpoint` + `iter`；评估脚本据此重建网络。

## 7. 运行命令与已执行的静态验证

### 7.1 本轮已执行（CPU / 静态，未占 GPU）

解释器：`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`，工作目录仓库根。

1. 语法编译（7 个新文件）：`python -m py_compile ...` → **全部通过**。
2. 注册表：`tasks.list_ids()` 包含 `robomaster.vision_avoid` → **通过**。
3. 学生前向形状：96×54 与 64×64 输入 → 输出 `[N, 3]`；参数量 **179,715** → **通过**。
4. 教师严格加载：4a `model_150.pt` 的 `actor_state_dict` 载入重建 MLP，27 维输入 → 3 维输出
   → **通过**（strict=True，无缺键/多键）。
5. 环境配置构建：经 registry `load_env_cfg` 构建 4b cfg，观测组 `actor/critic/teacher`，
   相机传感器 96×54 → **通过**（未实例化仿真）。
6. 光度 DR：CPU dummy 图前向，形状不变、数值有限 → **通过**。
7. 学生 checkpoint 存取往返：保存→重建→前向，最大差 0.0 → **通过**。
8. 脚本 `--help` 参数解析 → **通过**。

详细输出见同目录 `static_check_report.json`。

### 7.2 待 GPU / 真实渲染冒烟（交由 Organizer 在 4a 训练结束后执行）

> 以下命令会启动仿真与相机渲染；GPU 被占用期间不要跑。

**A. 最小冒烟（1 环境，native CPU 也可试，速度慢）**：

```powershell
cd "D:\robomaster project\jumper-main\jumper-main"
.\.venv-sim\Scripts\python.exe tools\robomaster\train_vision_distill.py `
  --teacher-checkpoint "logs\robomaster_s1\robomaster.avoid\2026-12-20_19-52-59\model_150.pt" `
  --mode bc --num-envs 4 --iterations 2 --rollout-steps 8 --batch-size 16 `
  --eval-episodes 4 --eval-every 2 --save-interval 2 `
  --out "D:\robomaster project\exports\robomaster_vision_4b\distill_smoke"
```

预期：环境构建无报错；actor 观测为 `[N,3,54,96]`；教师动作标签形状 `[N,3]`；
两轮迭代后写出 `student_2.pt` 与 `distill_report.json`；评估段产出 canonical / random 记录。

**B. 评估入口（在 A 产出学生 checkpoint 后）**：

```powershell
.\.venv-sim\Scripts\python.exe tools\robomaster\eval_vision_avoid.py `
  --checkpoint "D:\robomaster project\exports\robomaster_vision_4b\distill_smoke\student_2.pt" `
  --out "D:\robomaster project\exports\robomaster_vision_4b\eval_smoke.json"
```

预期：canonical 1 条 + 随机布局 64 条；JSON 含 `random_layouts.success_rate`、轨迹
`trajectory_xy`、目标阈值与 `meets_target` 布尔。

**C. 正式蒸馏（GPU 空闲后，参数按资源调整）**：

```powershell
.\.venv-sim\Scripts\python.exe tools\robomaster\train_vision_distill.py `
  --teacher-checkpoint "logs\robomaster_s1\robomaster.avoid\2026-12-20_19-52-59\model_150.pt" `
  --mode bc --num-envs 64 --iterations 200 --rollout-steps 24 --batch-size 256 `
  --eval-episodes 32 --eval-every 20 --save-interval 20 `
  --out "D:\robomaster project\exports\robomaster_vision_4b\distill"
```

## 8. 验证标准（对齐 4a 评估口径）

- 随机布局成功率 `success_rate ≥ 0.80`；
- 碰撞率 `collision_rate ≤ 0.15`；
- 越界率 `out_of_bounds_rate ≤ 0.10`；
- canonical 布局不越界（`max_abs_y ≤ 0.62 m`）；
- 学生 checkpoint 可被 `eval_vision_avoid.py` 无错重建并滚出完整轨迹。

> 首轮蒸馏若成功率偏低，优先排查：相机图像是否过暗/过曝、学生是否只复制教师动作均值、
> DAgger 占比、图像分辨率与 CNN 容量；不要先改 4a 奖励/场景文件。

## 9. 风险与遗留

1. **几何 / 颜色 DR 未接线**：位姿、FOV、障碍颜色、灯光仍是预留参数；sim-to-real 时这部分
   泛化保证不足，需后续补 warp 相机/geom 编辑路径。
2. **渲染成本**：每环境每步渲染 RGB，并行环境数远低于 4a 的低维训练；96×54 已压缩分辨率，
   64×64 备用。GPU 占用期间未实测吞吐。
3. **教师标签分布**：BC 离线模仿存在分布漂移；脚本提供 DAgger 模式缓解，但闭环稳定性需
   真实 rollout 验证。
4. **PPO 微调未实测**：`rl_cfg.py` 已声明 CNN actor（`CNNModel` + cnn_cfg），stock runner
   后续可直接接；蒸馏脚本的 `--ppo-iterations` 当前为预留提示，未在本轮构建 runner 链路。
5. **真机标定**：S1 相机安装位姿、FOV、曝光/白平衡均为 sim 占位；上真机前需在 Stage-D 系统
   辨识中标定，视觉策略不能直接部署。
6. **圆盘近似**：障碍仍按外接圆盘做碰撞/间隙解析，偏保守；护栏为视觉 geom，越界由解析判定。
7. **未覆盖的仿真路径**：本轮没有实例化 MuJoCo/warp 环境、没有跑过真实相机渲染帧；观测项
   在仿真内的形状与数值以第 7.2 节冒烟为准。

## 10. 改动文件清单（本轮）

新增（全部在允许目录内）：

- `tasks\robomaster\vision_avoid\__init__.py` — 任务注册（id `robomaster.vision_avoid`）
- `tasks\robomaster\vision_avoid\vision_cfg.py` — 视觉 DR 配置、相机传感器构建、RGB 观测项
- `tasks\robomaster\vision_avoid\env_cfg.py` — 4b 环境配置（actor/teacher/critic 三组观测）
- `tasks\robomaster\vision_avoid\rl_cfg.py` — PPO 超参与 CNN actor 配置
- `tools\robomaster\vision_models.py` — 学生 CNN 策略、教师 MLP 重建/加载、checkpoint 读写
- `tools\robomaster\train_vision_distill.py` — BC/DAgger 蒸馏训练入口 + 周期性评估
- `tools\robomaster\eval_vision_avoid.py` — 学生策略评估入口（JSON 报告）
- `exports\robomaster_vision_4b\README.md` — 本方案文档
- `exports\robomaster_vision_4b\static_check_report.json` — 静态检查结果记录

修改（最小追加，一行注册）：

- `tasks\__init__.py` — 追加一行 `from .robomaster import vision_avoid as robomaster_vision_avoid`

**未改动**：`tasks\robomaster\avoid\*`、`common\mdp\avoid.py`、`common\scene_obstacles.py`、
`common\ppo.py`、`common\constants.py`、`scripts\*`、`rl\mjlab\*`、`rl\rsl_rl\*`、
`tools\robomaster\eval_avoid.py`、`make_avoid_report.py`、`avoid_live_dashboard.py`，以及任何真机相关文件。

---

## 11. 实际执行结果（GPU 冒烟 + 正式蒸馏 + 评估，2026-12-20 20:22–20:25）

在 4a v2.6 训练完成（GPU 空闲）后由 Organizer 执行，全部成功：

| 步骤 | 命令要点 | 结果 |
|---|---|---|
| A 最小冒烟 | `--teacher-checkpoint ...19-52-59\model_799.pt --mode bc --num-envs 4 --iterations 2 --rollout-steps 8 --batch-size 16 --eval-episodes 4 --out exports\robomaster_vision_4b\distill_smoke` | 通过；actor 观测 `(4,3,54,96)`、teacher `(4,27)`、critic `(4,30)`；loss 17.7→8.5；产出 `student_2.pt`、`distill_report.json` |
| 相机样例 | 4 环境 reset 后导出 actor 图像 | `camera_samples.png`：S1 前视相机清晰可见橙箱/蓝柱/绿箱/红柱/赛道线；像素范围 [0,0.969]，均值 0.193 |
| B 正式蒸馏 | `--num-envs 32 --iterations 150 --rollout-steps 24 --batch-size 256 --eval-episodes 32 --eval-every 25 --save-interval 25 --out exports\robomaster_vision_4b\distill` | 150 轮约 2 分钟；BC MSE loss 22.63→0.360；每个 25 轮存档；最终评估 32/32 成功（`student_best.pt`、`student_150.pt`） |
| C 独立评估 | `tools\robomaster\eval_vision_avoid.py --checkpoint ...\distill\student_best.pt --out ...\eval_vision.json` | **标准布局成功 11.55 s / 231 步（最小间隙 0.020 m）；随机布局 64/64 = 100.0% 成功，碰撞/出界/超时均 0%，平均 11.27 s**；对比 4a 低维教师 64/64、11.18 s |
| 可视化 | `tools\robomaster\make_vision_report.py` | `vision_eval_summary.png`：相机观测 + 蒸馏损失 + 标准布局轨迹 + 评估记分牌 |

修复记录（脚本级小修）：
- `tools\robomaster\eval_vision_avoid.py`：直接作为脚本运行时 `sys.path` 缺少仓库根导致
  `ModuleNotFoundError: No module named 'tools'`，已在文件头插入仓库根到 `sys.path`。

实际评估指标（`eval_vision.json`）：
- canonical：outcome=goal，success=true，11.55 s / 231 步，min_clearance=0.0198 m，max|y|=0.3847 m；
- random_layouts（64 局）：success_rate=1.0，collision=0，out_of_bounds=0，timeout=0，
  mean_final_x=5.136 m，mean_min_clearance=0.0401 m，mean_max_abs_y=0.358 m，mean_duration=11.27 s；
- 限制依旧成立：当前评估用的是确定性布局/无相机位姿与 FOV 抖动、无颜色/纹理逐环境随机化；
  相机图像 96×54、仿真占位相机参数；真机部署前仍需真实相机标定与更强视觉 DR。

产物清单（新增）：
- `exports\robomaster_vision_4b\camera_samples.png`
- `exports\robomaster_vision_4b\distill_smoke\`（冒烟产物）
- `exports\robomaster_vision_4b\distill\`（`student_25/50/75/100/125/150/best.pt`、`distill_report.json`）
- `exports\robomaster_vision_4b\eval_vision.json`
- `exports\robomaster_vision_4b\vision_eval_summary.png`
- `tools\robomaster\make_vision_report.py`（本次新增的汇总图脚本）
