# MuJoCo 使用与手动测试教程（RoboMaster S1 仿真项目）

> 面向对象：在本机 Windows 电脑上手动启动 / 查看 RoboMaster S1 MuJoCo 仿真窗口、加载已有 checkpoint 做评估、查看训练日志与指标的使用者。
> 编写依据：本仓库 `tools\robomaster\` 下实际脚本源码、各脚本 `--help` 输出、`exports\` 下已有报告/日志/JSON 产物。所有参数默认值与行号均来自当前源码；找不到的参数在文中如实标注。
> 约束：本教程**只读调研**产出，未修改任何训练脚本、`assets\robomaster\` 资产、`exports\` 与 `logs\` 训练产物。
> 运行环境：Windows 本机 `DESKTOP-B6NKE6G`（env_id `client:1044603:3999380787442392`，PowerShell）；仿真 Python 解释器为仓库内虚拟环境 `.venv-sim`。
> 最后核对时间：2026-12-21（本地 UTC+8）。

---

## 0. 环境与路径速查

| 项 | 值 | 出处 |
|---|---|---|
| 项目根 | `D:\robomaster project\` | — |
| 代码仓库根 | `D:\robomaster project\jumper-main\jumper-main` | 各脚本 `REPO_ROOT = Path(__file__).resolve().parents[2]` |
| 仿真 Python | `D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe` | 看门狗脚本 `watchdog_*.ps1` 内 `$PY` |
| 产物根 | `D:\robomaster project\exports\` | 各 eval/训练脚本 `DEFAULT_OUT` |
| MuJoCo 版本 | 3.11.0（venv 内 `mujoco` 包） | venv `site-packages\mujoco\viewer.py` |
| GPU | RTX 4060，8 GB（8188 MiB） | `nvidia-smi` |

**每次打开 PowerShell 后的通用准备（只读，不改环境）：**

```powershell
# 进入仓库根目录
Set-Location 'D:\robomaster project\jumper-main\jumper-main'
# 后续命令统一用这个解释器，避免调用到系统 Python
$PY = '.\.venv-sim\Scripts\python.exe'
```

**查看任意脚本的官方参数说明（安全，不启动环境、不占 GPU）：**

```powershell
& $PY tools\robomaster\eval_gimbal_track.py --help
```

> 说明：下面所有命令在仓库根目录下执行；路径含空格，PowerShell 中务必用引号包住。

---

## 1. 启动 / 查看 S1 仿真模型

### 1.1 v4 CAD 资产与版本切换（ROBOMASTER_MODEL）

当前默认资产为 **v4 真实 CAD 装配网格**（`robomaster_s1_v4_cad.xml`，116 个网格体、516,536 源三角面 → 降面到 101,220 面，15 个网格文件）。资产版本由环境变量 `ROBOMASTER_MODEL` 选择，**缺省 `v4`**，无需改代码即可回退：

| 取值 | XML | 说明 |
|---|---|---|
| `v4`（默认） | `assets\robomaster\robomaster_s1_v4_cad.xml` | 交付模型，真实 CATIA 装配网格 |
| `v3` | `assets\robomaster\robomaster_s1_v3.xml` | 被放弃的图元原型，仅作回滚对照 |
| `v2` | `assets\robomaster\robomaster_s1_v2.xml` | 精修图元，阶段 B 教师模型所用版本 |
| `v1` | `assets\robomaster\robomaster_s1.xml` | 最早视觉版本，保留对照 |

出处：`tasks\robomaster\common\assets.py`
- 取值映射：第 36–41 行 `_MODEL_CHOICES`；
- 默认值与读取：第 46 行 `os.environ.get("ROBOMASTER_MODEL", "v4")`；
- 非法取值会在第 49 行 `raise ValueError`；
- 对应 XML 缺失时按 v3 → v2 → v1 顺序回退（第 50–53 行）；
- 活动资产 `S1_XML`：第 58 行。

PowerShell 中切换版本（仅对本次启动的进程生效）：

```powershell
$env:ROBOMASTER_MODEL = 'v3'   # 回退旧版；想恢复默认就删掉这一行或设为 'v4'
& $PY tools\robomaster\live_view_v4.py
```

> 外观备注：v4 底盘前/后装甲的青色灯环已按真机修正为**装甲正中央单环**（侧面本就是居中单环；U 型臂两侧云台环、12 个 STL 桶未改）。详见 `exports\MODEL_FIDELITY.md` 第 3.5 / 6 节。本次未改动任何资产文件。

### 1.2 真实 MuJoCo 桌面窗口：`live_view_v4.py`

**用途**：在 `robomaster.vision_avoid_hard` 硬走廊环境里，用保存的低维教师 MLP 策略跑 rollout，打开一个**真实 MuJoCo 被动查看器（GLFW）桌面窗口**；同时每约 2 秒把离屏帧保存为 `window_latest.png`。脚本本身只做推理回放，不训练、不写 checkpoint。

脚本：`tools\robomaster\live_view_v4.py`
- 任务 ID：第 29 行 `robomaster.vision_avoid_hard`
- 默认教师权重：第 31–38 行 `logs\robomaster_s1_v2\robomaster.vision_avoid_hard\2026-12-20_20-55-06\model_799.pt`
- 默认输出目录：第 39–40 行 `exports\robomaster_model_cad\previews\live`
- 查看器构造：第 193–197 行 `LiveViewer(env.sim, env_index=None, fps=30.0, show_all_envs=True, env_origins=..., show_ui=False)`

**常用启动命令：**

```powershell
# 默认：2 台环境、CPU、真实 GLFW 窗口
& $PY tools\robomaster\live_view_v4.py

# 只看 1 台；窗口渲染离屏帧（不开 GLFW，适合窗口站不可交互的场景）
& $PY tools\robomaster\live_view_v4.py --num-envs 1 --headless

# 换教师权重 / 换输出目录
& $PY tools\robomaster\live_view_v4.py --teacher-ckpt '<权重.pt 路径>' --out-dir '<输出目录>'
```

参数表（出处：`live_view_v4.py` 第 79–88 行）：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--num-envs` | `2` | 并行环境台数（窗口内网格显示的 S1 数量） |
| `--device` | `cpu` | 推理设备；查看类脚本默认 CPU，不抢显存 |
| `--teacher-ckpt` | 见上 `model_799.pt` | 教师策略权重路径 |
| `--out-dir` | `exports\robomaster_model_cad\previews\live` | 帧/PID/运行状态输出目录 |
| `--save-every` | `2.0`（秒） | 离屏帧保存间隔 |
| `--width` / `--height` | `800` / `600` | 离屏帧分辨率 |
| `--headless` | 关（开关） | 加上后不创建 GLFW 窗口，仅离屏渲染 |
| `--max-minutes` | `0.0` | 运行上限分钟数；`0` = 一直运行直到手动停止 |

### 1.3 云台跟踪在线回放（离屏 + MJPEG 页面）：`live_view_gimbal_track.py`

**用途**：在 `robomaster.gimbal_track` 运动目标跟踪环境里，用最佳 v4-vel 学生权重做推理回放；**不开 GLFW 桌面窗口**，而是离屏渲染并叠加跟踪遥测与机载相机画面，写出 `scene_latest.png` / `status.json`，并在本机起一个 MJPEG 网页页面。脚本不训练、不写 checkpoint、不碰训练日志。

脚本：`tools\robomaster\live_view_gimbal_track.py`
- 默认学生权重：第 32 行 `exports\robomaster_gimbal_track\distill_v4_vel_round28\student_best.pt`
- 默认输出目录：第 33 行 `exports\robomaster_gimbal_track\live_view`
- 网页：第 7 行 `http://127.0.0.1:8766/`

**启动命令：**

```powershell
# 默认：加载 round28 学生，起 MJPEG 页面
& $PY tools\robomaster\live_view_gimbal_track.py

# 不启 HTTP 服务，只写本地 PNG / status.json
& $PY tools\robomaster\live_view_gimbal_track.py --no-server

# 换权重 / 换端口 / 换目录
& $PY tools\robomaster\live_view_gimbal_track.py `
  --checkpoint '<student_best.pt 路径>' --port 8767 --out-dir '<输出目录>'
```

参数表（出处：第 215–220 行）：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--checkpoint` | `distill_v4_vel_round28\student_best.pt` | 学生策略权重 |
| `--out-dir` | `exports\robomaster_gimbal_track\live_view` | 输出目录 |
| `--port` | `8766` | MJPEG 网页端口 |
| `--device` | `cpu` | 推理设备 |
| `--max-minutes` | `0.0` | 运行分钟上限；`0` = 持续运行 |
| `--no-server` | 关（开关） | 加上后不启 HTTP 服务 |

> 端口备注：历史巡检日志里出现的 **8765** 端口属于 CAD 网格提取工具 `extract_ysh3d_cad_meshes.py`（第 42 行 `HTTP_PORT = 8765`），不是运行时查看器；本跟踪回放页面用 8766。

### 1.4 评估时的真实窗口：`eval_gimbal_track.py`

跑阶段 C 教师 / 学生的正式评估时，脚本默认会打开**真实 MuJoCo 桌面窗口**（被动查看器），按网格显示最多 `--viewer-env-num` 台环境，相机跟踪第一台 `base_link`。窗口打开失败会直接报错退出，**不会偷偷退到无窗口模式**（第 148–161 行）。

查看器构造：第 140–147 行 `LiveViewer(env.sim, env_index=..., fps=..., env_origins=..., max_draw_envs=..., show_ui=False)`；相机跟踪 `base_link`：第 164–181 行。

```powershell
# 评估教师策略
& $PY tools\robomaster\eval_gimbal_track.py --role teacher `
  --checkpoint 'logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt'

# 评估学生策略（可加 --video 离线录制回放 mp4）
& $PY tools\robomaster\eval_gimbal_track.py --role student `
  --checkpoint 'exports\robomaster_gimbal_track\distill_v4_vel_round28\student_best.pt' --video
```

参数详见第 5 节参数表。

### 1.5 训练时的多台网格窗口：`train_gimbal_track_distill.py`

蒸馏训练进程本身也带一个真实 MuJoCo 查看器窗口，在分离网格里同时画多台 S1；**默认最多画 20 台**（`--viewer-env-num 20`，第 361–362 行），实际台数 = `min(viewer-env-num, num-envs)`（第 454 行）。查看器为 `OffsetDisplayLiveViewer`（第 68 行、第 466 行），`show_ui=False`（第 472 行）。

> 硬性约束：训练期间该窗口一旦被关闭，脚本会停止训练、拒绝在无窗口状态下后台跑（第 542–544 行）。这是项目既定的“必须真实桌面可见”要求，详见第 8 节安全注意。

### 1.6 窗口不可见时的两种真实渲染退路

- `live_view_v4.py`：主构建或 GLFW 窗口失败时，自动降级到 CPU / 1 台 / 仅离屏，并把事故写入 `exports\training_incident_log.md`（第 150–159、199–202 行）。
- 其他评估/训练脚本：真实窗口打不开通常直接报错退出，需按第 7 节排查。
- 历史记录：在非交互窗口站（服务会话/远程会话）下，GLFW 真窗口可能创建后 15 秒自行关闭、或 `EnumWindows` 查不到；此时离屏 `window_latest.png` / 看板 PNG 仍是真实 MuJoCo 渲染帧，可作为可见性替代（见 `training_incident_log.md` 02:06、03:07、07:54 条）。

---

## 2. MuJoCo 手动操作（查看器快捷键与鼠标）

> 本项目查看器基于 MuJoCo 内置 `Simulate` UI（`mujoco.viewer`，MuJoCo 3.11.0）。下列快捷键与鼠标操作对照 MuJoCo 官方文档与 venv 内 `viewer.py`；官方说明：https://mujoco.readthedocs.io/en/latest/programming/samples.html 。
> 注意：本项目查看器以 **passive（被动）模式**接入——物理步进由用户脚本驱动。官方明确：**暂停/单步这类驱动步进的快捷键在 passive 模式下不起作用**；鼠标视角、面板开关、截图等查看类操作仍可用。

### 2.1 鼠标视角

| 操作 | 功能 |
|---|---|
| 左键拖拽 | 旋转相机（绕目标点俯仰/偏航） |
| 右键拖拽 | 在竖直平面内平移相机 |
| `Shift` + 右键拖拽 | 在水平面内平移相机 |
| 滚轮 / 中键拖拽 | 缩放（推近/拉远） |
| 左键双击物体 | 选中该刚体（`Page Up` 选其父级） |
| `Ctrl` + 拖拽选中物体 | 对选中刚体施加外力/力矩扰动 |

### 2.2 键盘快捷键表

**仿真与相机**

| 按键 | 功能 | 备注 |
|---|---|---|
| `Space` | 播放 / 暂停 | passive 模式下通常无效（步进由脚本驱动） |
| `→` 右箭头 | 向前单步 | passive 模式下通常无效 |
| `←` 左箭头 | 沿历史缓冲向后单步 | passive 模式下通常无效 |
| `=` / `+` | 加速回放 | passive 模式下通常无效 |
| `-` | 减速回放 | passive 模式下通常无效 |
| `Backspace` | 重置仿真状态到参考位形 | passive 模式下通常无效 |
| `Ctrl+C` | 复制状态到剪贴板 | — |
| `Ctrl+L` | 重新加载模型 | — |
| `Ctrl+A` | 对齐自由相机到模型中心 | 仅自由相机有效 |
| `Esc` | 切回自由相机 | — |
| `[` / `]` | 在模型定义的固定相机之间向下 / 向上循环 | — |
| `Tab` / `Shift+Tab` | 切换左侧 / 右侧 UI 面板 | 本项目查看器默认 `show_ui=False`，面板隐藏，可用此键呼出 |
| `Page Up` | 选中当前刚体的父级 | — |

**面板与文件**

| 按键 | 功能 |
|---|---|
| `F1` | 帮助悬浮层 |
| `F2` | 信息悬浮层 |
| `F3` | 性能分析器（profiler） |
| `F4` | 传感器曲线 |
| `F5` | 全屏切换 |
| `F6` | 坐标系可视化循环 |
| `F7` | 标签可视化循环 |
| `Ctrl+M` | 模型打印到 `MJMODEL.TXT` |
| `Ctrl+D` | 数据打印到 `MJDATA.TXT` |
| `Ctrl+P` | 保存截图 |
| `Ctrl+Q` | 退出查看器 |
| `Alt+字母` | 展开/折叠面板分区：`F` 文件、`O` 选项、`S` 仿真、`W` 监视、`P` 物理、`R` 渲染、`V` 可视化、`G` 组启用、`L` 日志、`J` 关节、`C` 控制、`E` 等式 |

### 2.3 打开控制器面板改 `ctrl`

1. 按 `Tab` 或 `Shift+Tab` 呼出右侧（控制）面板；若面板分区折叠，按 `Alt+C` 展开 `Control` 段。
2. 面板列出模型全部执行器（actuator）及其 `ctrl` 滑条。拖动滑条即可在该查看器会话内修改对应执行器的控制量。
3. 本模型 5 个执行器：`act_bx`、`act_by`、`act_byaw`（底盘速度控制）；`act_gyaw`、`act_gpitch`（云台位置控制）。关节/执行器限位见 `exports\MODEL_FIDELITY.md` 第 3.3 节。
4. 改 `ctrl` 只影响查看器当前会话，不写回模型文件、不影响训练产物。

> 本项目训练/评估脚本在 `show_ui=False` 下启动查看器；手动查看时如需调面板，先用 `Tab` 呼出。

### 2.4 截图与录屏

- **截图**：查看器内按 `Ctrl+P` 保存截图（由 MuJoCo 内置查看器落盘）。
- **脚本自带离屏帧**：`live_view_v4.py` 按 `--save-every` 秒数自动写 `window_latest.png`；`live_view_gimbal_track.py` 自动写 `scene_latest.png`。
- **回放视频 mp4**：查看器内置 UI 没有独立录屏快捷键；项目用评估脚本的 `--video` 开关，经 `ReplayVideo` 离线录制（`eval_gimbal_track.py` 第 207–213 行：fps=20、640×360、跟随相机）。命令见 1.4 节。
- 桌面手动录屏：可用系统自带录屏（如 Xbox Game Bar `Win+G`），与本项目脚本无关。

---

## 3. 三阶段 Checkpoint：目录、命名、加载与日志指标

### 3.1 术语对照（先避免混淆）

项目报告里的“阶段 A/B/C”是**全局三任务**划分；云台跟踪（`gimbal_track`）任务内部又按 **教师 → BC 预热/教师示范 → 蒸馏学生** 三步推进。两套叫法对照如下：

| 全局阶段（报告口径） | 任务 | 云台跟踪任务内步骤 | 策略类型 |
|---|---|---|---|
| 阶段 A | `robomaster.gimbal` 静态目标指向 | — | 低维 PPO/教师 |
| 阶段 B | `robomaster.vision_avoid_hard` 硬走廊避障 | — | 低维教师 + 视觉学生 |
| 阶段 C | `robomaster.gimbal_track` 运动目标跟踪 | 步骤 A：teacher（PPO/教师策略） | 低维教师 MLP |
| 同上 | 同上 | 步骤 B：BC warmup / teacher demo（行为克隆预热、采教师示范） | 预热权重 |
| 同上 | 同上 | 步骤 C：distill student（视觉学生蒸馏，DAgger 续训） | 视觉学生 CNN |

### 3.2 阶段 A：教师权重（teacher）

**位置（云台跟踪教师）：**
- `D:\robomaster project\jumper-main\jumper-main\logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt`（219,571 B，已核对存在）

**位置（静态指向阶段 A 策略）：**
- `D:\robomaster project\exports\robomaster_gimbal\model\best.pt`（219,160 B）
- 对应评估：`exports\robomaster_gimbal\v4_eval\eval_gimbal.json`（64/64 成功，`meets_target=true`）

**PPO 运行时快照命名**：在 `logs\<日志根>\<YYYY-MM-DD_HH-MM-SS>\` 下为 `model_<step>.pt`（如 `model_799.pt`）；`newest_checkpoint()` 自动取最新。教师/学生加载入口：
- 教师 MLP：`eval_gimbal_track.py` 第 67–74 行 `_load_teacher`（读 `actor_state_dict`，10 维观测 → 2 动作）；
- 学生 CNN：`tools\robomaster\vision_models.py` 的 `load_student_checkpoint`（按 checkpoint 内 config 重建网络：图像尺寸、proprio 维度、是否残差/空间软max）。

**加载方式：**

```powershell
# 教师评估（阶段 C）
& $PY tools\robomaster\eval_gimbal_track.py --role teacher `
  --checkpoint 'logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt'

# 静态指向策略评估（阶段 A）
& $PY tools\robomaster\eval_gimbal.py --checkpoint 'exports\robomaster_gimbal\model\best.pt'
```

### 3.3 阶段 B：BC warmup / 教师示范

**脚本：**
- `tools\robomaster\bc_warmup_gimbal.py`（`robomaster.gimbal` 静态指向 BC 预热）
- `tools\robomaster\train_gimbal_track_teacher.py`（`robomaster.gimbal_track` 教师 BC 预热，带目标速度前馈）

**默认输出：**
- `bc_warmup_gimbal.py` 第 63–66 行：`logs\robomaster_s1\robomaster.gimbal\bc_warmup\model_0.pt`
- `train_gimbal_track_teacher.py`：同类 BC 预热输出（`--out`，第 66 行）

**参数（`bc_warmup_gimbal.py` 第 57–66 行；`train_gimbal_track_teacher.py` 第 60–66 行同构）：**

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--num_envs` | `128` | 并行环境数 |
| `--collect_steps` | `320`（track 教师脚本为 `400`） | 采集教师示范的步数 |
| `--epochs` | `80` | BC 训练轮数 |
| `--batch` | `2048` | 批大小 |
| `--lr` | `1e-3` | 学习率 |
| `--seed` | `7` | 随机种子 |
| `--out` | 见上默认路径 | 预热权重保存路径 |

> 这一步产出的是“教师示范/预热权重”，后续作为教师或初始化交给蒸馏脚本；正式交付的学生权重见 3.4。

### 3.4 阶段 C：蒸馏学生（distill student）

**脚本：** `tools\robomaster\train_gimbal_track_distill.py`（教师督导下的 BC / DAgger 视觉学生蒸馏）。

**产物根：** `D:\robomaster project\exports\robomaster_gimbal_track\`

**目录与文件命名规则（每个轮次一个子目录）：**

| 文件 | 命名 | 含义 | 出处 |
|---|---|---|---|
| 最佳权重 | `student_best.pt` | 轮内评估指标最优时保存；续训/对外评估优先选它 | 脚本 eval 改进分支保存 |
| 周期快照 | `student_<iter>.pt` | 按 `--save-interval` 周期落盘（如 `student_300.pt`） | 第 349 行 `--save-interval` |
| 训练日志 | `journal.jsonl` | 每行一条迭代记录：`iter / loss / buffer_size / elapsed_min / lr` | 脚本逐迭代追加 |
| 汇总报告 | `distill_report.json` | 配置、迭代历史、最近一次评估、最佳指标 | 脚本收尾写出 |

**现有代表性学生目录（已核对）：**

| 目录 | 说明 | 最佳指标 |
|---|---|---|
| `distill_v4_vel_round28\` | 截至 07:54 收盘的**全局最佳**学生 | `best_mean_composite_deg = 5.3762°`（24 集训练内评估，in-view 1.000，gate3° 0.241，越限 0） |
| `distill_v4_vel_round22\` | 速度前馈早期最佳 | 5.403° |
| `distill_v4_vel6_round1\` | 6 维 proprio 变体（config `proprio_dim: 6`，seed 91） | 目录内 `student_best.pt` |
| `distill_v4_ss_round1` … `round9` | 空间软max头早期轮次；其中 `ss_bc/ss_dagger/round1` 属坐标系 bug 期，结论作废 | 见 `training_incident_log.md` INC-16 |
| `distill_v4_224_res_bc` / `ss_bc` 等 | bug 期留档，仅作时间线记录，不作能力结论 | — |

**阶段 B 学生（避障）对照：**
- 权重：`exports\robomaster_vision_4c_hard\distill_v4_round1\student_best.pt`
- 正式评估：`exports\robomaster_vision_4c_hard\v4_eval_bc_round1\eval_hard.json`（64/64、0 碰撞、0 出界、`meets_target=true`）

**加载学生评估：**

```powershell
& $PY tools\robomaster\eval_gimbal_track.py --role student `
  --checkpoint 'exports\robomaster_gimbal_track\distill_v4_vel_round28\student_best.pt' --video
```

加载时 `load_student_checkpoint` 会按权重内 config 恢复图像尺寸、proprio 维度、残差结构、空间软max头；跨结构（如 4 维 proprio 载入 6 维）由脚本 `_expand_student_proprio` 零初始化新列兼容（第 366–389 行）。

### 3.5 怎么看训练日志与指标

#### 3.5.1 `journal.jsonl`（逐迭代训练曲线）

每行一条 JSON，字段示例：

```json
{"iter": 1, "loss": 0.002562, "buffer_size": 768, "elapsed_min": 0.05, "lr": 0.0001}
```

- `loss`：本轮监督/蒸馏损失；`buffer_size`：回放缓冲条数；`elapsed_min`：已用分钟；`lr`：当前学习率。
- 用文本编辑器、`Get-Content` 或看板脚本读取；趋势看 loss 是否下降、buffer 是否填满。

#### 3.5.2 `distill_report.json`（轮次汇总）

顶层字段（对照 `distill_v4_vel_round28\distill_report.json` 实测）：

| 字段 | 含义 |
|---|---|
| `schema` | 报告版本（如 `robomaster_gimbal_track_distill/2`） |
| `created` | 生成时间（UTC） |
| `task` / `asset` / `mode` | 任务 ID、所用 XML、`bc` 或 `dagger` |
| `teacher_checkpoint` | 教师权重路径 |
| `config` | 训练超参（图像宽高、proprio 维度、残差、空间软max、num_envs、迭代数、lr、buffer、seed、噪声等） |
| `iterations[]` | 逐迭代记录（同 journal 字段） |
| `last_eval` | 最近一次评估指标（见下表） |
| `best_mean_composite_deg` | 本目录历史最佳综合误差（度） |
| `stopped_early` | 是否提前停止 |

#### 3.5.3 评估指标口径

**阶段 C 跟踪（`last_eval` / `eval_track_*.json`）：**

| 指标 | 含义 |
|---|---|
| `mean_composite_deg` | 整段综合角误差均值（°，√(yaw²+pitch²)） |
| `median_composite_deg` / `p95_composite_deg` | 中位数 / 95 分位 |
| `mean_yaw_deg` / `mean_pitch_deg` | 偏航 / 俯仰平均绝对误差 |
| `tail_mean_composite_deg` | 尾段（最后 20%）综合误差 |
| `in_view_ratio` | 目标在机载相机视场内的步数比例（yaw≤40° 且 pitch≤25°） |
| `gate_3deg_ratio` | 进入 3° 门限内的步数比例 |
| `over_limit_rate` | 关节触/越限位比例 |
| `joint_range_deg` | 实测 yaw / pitch 可达范围 |

门槛参考：综合误差 ≤4°、in-view ≥95%、越限 <1%、gate3° 越高越好（教师实测 2.117° / in-view 1.000 / gate3° 0.777；学生最佳 5.376°，尚未到 ≤4°）。

**阶段 B 避障（`eval_hard.json`）：**

| 指标 | 含义 |
|---|---|
| `success_rate` | 到达终点成功率 |
| `collision_rate` / `out_of_bounds_rate` | 碰撞率 / 出界率 |
| `timeout_rate` / `stall_rate` | 超时率 / 停滞率 |
| `mean_final_x` | 平均终点 x（m） |
| `min_clearance` | 平均最小障碍间隙（m） |
| `max_abs_y` | 平均横向最大偏离（m） |
| `meets_target` | 是否满足验收门槛（success≥0.95、collision≤0.05、oob=0、timeout=0、无停滞） |

**阶段 A 指向（`eval_gimbal.json`）：** 成功率、mean/p95 yaw/pitch/composite 误差、越限率、动作平滑度、关节范围、`meets_target`；门槛 mean abs ≤2.5°、p95 ≤5°、越限 <1%。

---

## 4. 常用参数速查（参数名 / 默认值 / 推荐值 / 含义 / 出处）

> “推荐值”仅为手动查看 / 评估场景下的稳妥起点；训练超参以看门狗脚本与既有报告为准。出处格式：脚本名:行号。

### 4.1 环境数与窗口台数

| 参数 | 所属脚本 | 默认值 | 手动查看推荐 | 含义 | 出处 |
|---|---|---|---|---|---|
| `--num-envs` | `live_view_v4.py` | `2` | `1`–`2` | 并行环境台数 | `live_view_v4.py:79` |
| `--num-envs` | `train_gimbal_track_distill.py` | `64` | 训练按既有配置；查看别加大 | 蒸馏并行环境数 | `train_gimbal_track_distill.py:339` |
| `--num-envs` | `train_vision_distill_hard.py` | `64` | 同上 | 避障蒸馏并行环境数 | `train_vision_distill_hard.py:300` |
| `--viewer-env-num` | `train_gimbal_track_distill.py` | `20` | 保持 20；台数过多会拖慢窗口 | 窗口网格最多绘制的环境数（实际取 `min(20, num-envs)`） | `train_gimbal_track_distill.py:361-362`；计算见 `:454` |
| `--viewer-env-num` | `eval_gimbal_track.py` | `16` | `4`–`16` | 评估窗口网格最多绘制台数 | `eval_gimbal_track.py:102` |
| `--viewer-env` | 同上两个脚本 | `0` | `0` | 窗口优先跟踪的环境序号 | `eval_gimbal_track.py:101`；`train_gimbal_track_distill.py:360` |

### 4.2 帧率、步延时、停留

| 参数 | 所属脚本 | 默认值 | 手动查看推荐 | 含义 | 出处 |
|---|---|---|---|---|---|
| `--viewer-fps` | `eval_gimbal_track.py` / `train_gimbal_track_distill.py` | `30.0` | `15`–`30` | 查看器刷新帧率 | `eval_gimbal_track.py:100`；`train_gimbal_track_distill.py:359` |
| `--step-delay` | `eval_gimbal_track.py` | `0.08` 秒 | `0.05`–`0.15` | 每评估步额外停顿，让桌面窗口动作看得清 | `eval_gimbal_track.py:103-104` |
| `--hold-seconds` | `eval_gimbal_track.py` | `10.0` 秒 | `10`–`30` | rollout 结束后窗口保持打开时长 | `eval_gimbal_track.py:105-106` |
| `--save-every` | `live_view_v4.py` | `2.0` 秒 | `1`–`2` | 离屏帧保存间隔 | `live_view_v4.py:83` |
| `--max-minutes` | 查看/训练脚本 | `0.0` | 查看 `0`（持续）；训练看门狗用 `--max-minutes` 限轮次 | 运行分钟上限；`0` = 不限制 | `live_view_v4.py:88`；`live_view_gimbal_track.py:219`；`train_gimbal_track_distill.py:354` |

### 4.3 资产切换

| 环境变量 | 取值 | 默认 | 含义 | 出处 |
|---|---|---|---|---|
| `ROBOMASTER_MODEL` | `v1` / `v2` / `v3` / `v4` | `v4` | 选择 S1 外观 XML；非法值报错 | `tasks\robomaster\common\assets.py:36-49` |

PowerShell 设置：`$env:ROBOMASTER_MODEL = 'v3'`（仅当前进程会话有效）。

### 4.4 评估集 / 评估局数 / 种子

| 参数 | 所属脚本 | 默认值 | 推荐 | 含义 | 出处 |
|---|---|---|---|---|---|
| `--episodes` | `eval_gimbal_track.py` | `64` | `64` | 跟踪评估随机局数（环境数 = 局数） | `eval_gimbal_track.py:92` |
| `--seed` | `eval_gimbal_track.py` | `11` | 保持默认便于复现 | 评估随机种子 | `eval_gimbal_track.py:93` |
| `--episodes` | `eval_gimbal.py` | `128` | `64`–`128` | 静态指向评估局数 | `eval_gimbal.py:346` |
| `--seed` | `eval_gimbal.py` | `20261220` | 保持默认 | 评估种子 | `eval_gimbal.py:347` |
| `--episodes` | `eval_vision_avoid_hard.py` | `128` | `64`–`128` | 避障随机布局局数 | `eval_vision_avoid_hard.py:216` |
| `--seed` | `eval_vision_avoid_hard.py` | `9000`（`HELD_OUT_SEED_BASE`） | 保持默认 | 留出评估种子基址 | `eval_vision_avoid_hard.py:74,217` |
| `--eval-episodes` | `train_gimbal_track_distill.py` | `64` | 训练内评估局数（看门狗用 24） | 每轮评估局数 | `train_gimbal_track_distill.py:347` |
| `--eval-every` | 同上 | `20` | 15–20 | 每隔多少迭代做一次评估 | `train_gimbal_track_distill.py:348` |
| `--seed` | `train_gimbal_track_distill.py` | `42` | 续训按轮次递增 | 训练种子 | `train_gimbal_track_distill.py:355` |

### 4.5 蒸馏训练主要超参（`train_gimbal_track_distill.py`）

| 参数 | 默认值 | 含义 | 出处 |
|---|---|---|---|
| `--teacher-checkpoint` | 必填 | 教师权重路径 | `:326` |
| `--out` | `exports\robomaster_gimbal_track\distill` | 输出目录 | `:327`；常量 `:65` |
| `--mode` | `bc`（`bc` / `dagger`） | 蒸馏模式 | `:328` |
| `--image-width` / `--image-height` | `224` / `126` | 学生输入机载图像分辨率 | `:329-330` |
| `--kp-weight` | `0.0` | 空间软max关键点辅助 MSE 权重 | `:331-332` |
| `--spatial-softmax` | `1` | 是否启用空间软max关键点头 | `:333-334` |
| `--residual-proprio` | `1` | 是否在归一化编码器读数上预测残差 | `:335-336` |
| `--proprio-dim` | `2` | proprio 维度（0=仅图像；2=图像+编码器；vel 轮次用 4/6） | `:337-338` |
| `--iterations` | `120` | 总迭代数 | `:340` |
| `--rollout-steps` | `24` | 每轮采集步长 | `:341` |
| `--batch-size` | `256` | 训练批大小 | `:342` |
| `--epochs-per-iter` | `4` | 每迭代训练轮数 | `:343` |
| `--lr` | `1e-3` | 初始学习率 | `:344` |
| `--lr-min-frac` | `0.1` | 学习率退火下限比例 | `:345` |
| `--buffer-size` | `20000` | 回放缓冲容量（图像 uint8 存储） | `:346` |
| `--save-interval` | `20` | 周期快照间隔迭代 | `:349` |
| `--resume` | `None` | 续训权重路径 | `:350` |
| `--explore-std` | `0.0` | BC 执行动作高斯抖动（标签不变） | `:351-352` |
| `--dagger-noise` | `0.0` | DAgger 动作噪声 | `:353` |
| `--device` | `cuda:0` | 训练/评估设备 | `:356` |
| `--no-live-viewer` | 关（开关） | 加上后禁用真实桌面窗口（项目不推荐） | `:357-358` |

避障蒸馏脚本 `train_vision_distill_hard.py` 同构参数：`--image-width 96`、`--image-height 54`、`--num-envs 64`、`--iterations 250`、`--rollout-steps 24`、`--batch-size 256`、`--epochs-per-iter 4`、`--lr 1e-3`、`--buffer-size 30000`、`--eval-episodes 64`、`--eval-every 20`、`--save-interval 20`、`--seed 42`、`--backend auto`、`--device auto`、`--dagger-noise 0.0`、`--lr-min-frac 0.1`、`--max-minutes 0.0`（出处：`train_vision_distill_hard.py:295-318`）。

---

## 5. 启动 / 停止命令（PowerShell）

### 5.1 启动前检查（只读）

```powershell
# 1) 看是否已有 python 训练/评估进程在跑
Get-Process python -ErrorAction SilentlyContinue | Select-Object Id, StartTime, CPU

# 2) 看显存占用（8GB 卡，空闲基线约几百 MiB；训练时数 GB）
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv

# 3) 看 GPU 锁目录残留
Get-Content 'D:\robomaster project\.gpu_train.lock\owner.txt' -ErrorAction SilentlyContinue
```

> 核对结论（2026-12-21 08:00 任务停止后）：无 RoboMaster 相关 python 进程在跑；锁目录内 `owner.txt` 为历史残留记录（pid 15552，任务 `robomaster.vision_avoid_hard_distill_bc`，2026-12-20 21:45:50 获取）。

### 5.2 只读查看类命令（CPU，不占显存）

```powershell
Set-Location 'D:\robomaster project\jumper-main\jumper-main'
$PY = '.\.venv-sim\Scripts\python.exe'

# 跟踪回放（离屏 + 8766 网页）
& $PY tools\robomaster\live_view_gimbal_track.py

# 教师硬走廊回放（真实 GLFW 窗口）
& $PY tools\robomaster\live_view_v4.py
```

### 5.3 评估命令（会用 GPU，须串行）

```powershell
# 阶段 C：教师评估
& $PY tools\robomaster\eval_gimbal_track.py --role teacher `
  --checkpoint 'logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt'

# 阶段 C：学生评估（带 mp4 回放）
& $PY tools\robomaster\eval_gimbal_track.py --role student `
  --checkpoint 'exports\robomaster_gimbal_track\distill_v4_vel_round28\student_best.pt' --video

# 阶段 A：静态指向评估
& $PY tools\robomaster\eval_gimbal.py `
  --checkpoint 'exports\robomaster_gimbal\model\best.pt'

# 阶段 B：避障学生评估
& $PY tools\robomaster\eval_vision_avoid_hard.py `
  --checkpoint 'exports\robomaster_vision_4c_hard\distill_v4_round1\student_best.pt'
```

### 5.4 训练 / 看门狗命令（谨慎：8GB 卡一次只跑一个）

单轮蒸馏示例（参数按既有轮次口径）：

```powershell
& $PY tools\robomaster\train_gimbal_track_distill.py `
  --teacher-checkpoint 'logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt' `
  --out 'exports\robomaster_gimbal_track\distill_v4_vel_round36' `
  --mode dagger --resume 'exports\robomaster_gimbal_track\distill_v4_vel_round28\student_best.pt' `
  --num-envs 32 --iterations 400 --eval-every 15 --eval-episodes 24 --save-interval 15 `
  --dagger-noise 0.08 --lr 1e-4 --lr-min-frac 0.1 --max-minutes 40 --device cuda:0 `
  --image-width 224 --image-height 126 --residual-proprio 1 --spatial-softmax 1 `
  --kp-weight 1.0 --proprio-dim 4 --seed 78
```

看门狗（自动接力轮次，自身不杀进程）：

```powershell
# 阶段 C v4-vel 看门狗（续最佳学生，逐轮接力）
powershell -NoProfile -File 'tools\robomaster\watchdog_gimbal_vel.ps1' -Until 08:00

# 主看门狗（B/C 两路；参数见 watchdog_training.ps1）
powershell -NoProfile -File 'tools\robomaster\watchdog_training.ps1'
```

> 训练/看门狗属于会占显存、会写产物的操作；本次教程未启动任何训练或评估。

### 5.5 停止命令

```powershell
# 列出相关 python 进程（按命令行过滤）
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match 'robomaster|train_gimbal|eval_' } |
  Select-Object ProcessId, CommandLine

# 确认后结束指定 PID（替换 <PID>）
Stop-Process -Id <PID>

# 看门狗是 PowerShell 进程，按 PID 结束
Get-Process powershell | Where-Object { $_.MainWindowTitle -or $_.CommandLine -match 'watchdog' }
Stop-Process -Id <PID>
```

> 项目约定：看门狗**从不主动杀进程**；结束训练优先由用户确认后按 PID 停止。停完用 `nvidia-smi` 复核显存已释放。

---

## 6. 常见报错与排查

### 6.1 GPU 显存不足（Warp CUDA OOM）

- **现象**：`Warp CUDA error 2: out of memory`、`wp_cuda_graph_launch` / Graph launch error 后进程退出；或训练空转、工作集异常升高。
- **根因**：8GB 4060 上两路训练/评估并发，或并发 GPU 探针、看板渲染，把显存撑爆（事故记录 INC-17、INC-18）。
- **处置**：
  1. 一次只跑一个训练或评估进程；阶段 B、阶段 C 不要并发。
  2. 查看类脚本保持 `--device cpu`（默认即 CPU），不要给查看器加 GPU。
  3. 必要时减小 `--num-envs`、`--eval-episodes`、图像分辨率；关闭其他占显存的程序（浏览器硬件加速、其他 CUDA 程序）。
  4. `nvidia-smi` 复核显存；确认无残留进程后再重启。

### 6.2 GPU 锁文件 `.gpu_train.lock`

- **位置**：`D:\robomaster project\.gpu_train.lock`（目录锁，内含 `owner.txt` 记录持有 pid / 任务 / 获取时间）。
- **机制**：`tools\robomaster\eval_dr_avoid.py` 第 58 行 `GPU_LOCK_DIR`；超时 45 分钟（第 59 行 `GPU_LOCK_TIMEOUT_S`）；`_GpuLock` 第 79–108 行：目录已存在则每 10 秒重试，超时视为过期可接管；退出时删除锁目录。
- **排查**：先按 5.1 检查是否真有 python 进程持有锁；若进程已退出（崩溃/被结束）而锁残留，且 `owner.txt` 时间超过超时阈值，可由人工确认后删除该锁目录再启动新 GPU 任务。当前（08:00 停止后）为历史残留，无进程持有。

### 6.3 端口占用

- **8766**：`live_view_gimbal_track.py` MJPEG 页面端口（`--port`，第 217 行）。报端口被占用时：换 `--port 8767`，或结束占用 8766 的旧进程。
- **8765**：CAD 网格提取工具 `extract_ysh3d_cad_meshes.py` 的 HTTP 端口（第 42 行），与运行时查看器无关。

### 6.4 模型 / 权重加载失败

- **现象**：`checkpoint does not exist`、`no checkpoint under ...`、`RuntimeError: base_link body not found`、网络结构/维度不匹配报错。
- **排查**：
  1. 核对 `--checkpoint` 路径存在、文件名拼写正确；传目录时脚本会取目录内最新 `model_*.pt`。
  2. 教师权重必须用 `--role teacher`，学生权重必须用 `--role student`；教师是低维 MLP，学生是视觉 CNN，结构不可互换。
  3. 学生权重内 config 决定图像尺寸 / proprio 维度；跨维度续训由 `_expand_student_proprio` 兼容（零初始化新列），跨大结构不兼容时换对应权重。
  4. 资产 XML 缺失：脚本按 v3→v2→v1 回退；`ROBOMASTER_MODEL` 填了非法值会直接 `ValueError`（`assets.py:49`）。

### 6.5 窗口不可见 / 自行关闭 / 写帧失败

- **窗口起不来或 15 秒后关闭**：非交互窗口站（服务/远程会话）下 GLFW 真窗口可能无法创建或被关闭事件中止；历史见 `training_incident_log.md` 02:06、07:54 条。处置：交互式桌面会话内启动；或用 `--headless`（`live_view_v4.py`）走离屏帧，由看板/PNG 查看真实渲染。
- **窗口被关闭导致训练停住**：蒸馏脚本检测到查看器关闭会停止训练、拒绝后台隐藏运行（`train_gimbal_track_distill.py:542-544`）——这是项目既定要求；重新打开窗口并重启进程即可。
- **写帧 `PermissionError (13)` / `WinError 5 拒绝访问`**：看板/HTTP 读取与原子替换瞬时冲突。`live_view_v4.py` 的 `_atomic_write_png` 已做 15 次退避重试（第 66–72 行）；若仍反复报错，关闭占用 PNG 的读图程序后再试。
- **`TypeError: 'bool' object is not callable`**：02:06 `live_view_v4` 曾出现的查看器构建异常；先按事故记录核对脚本版本，重启进程观察是否复现。

### 6.6 其他已知问题（留档）

- **看板 `TypeError: unsupported format string passed to NoneType.__format__`**：`live_dashboard_guardian.py` 在读到空指标时格式化报错（INC-12 时段多次出现）；看板守护每轮 try/except 包裹，单轮失败不影响训练；指标文件补齐后自动恢复。
- **相机挂载检查 `IndexError: index 20 out of bounds`**：早期 warp 路径直接写 `qpos` 越界（INC-03），已改为独立原生 MuJoCo 离屏渲染；属已修复项。
- **bug 期结论作废提醒**：`distill_v4_224_res_bc / ss_bc / ss_dagger / ss_round1` 等目录的 38–41° 结果来自多环境靶球/相机坐标系错位 bug（INC-16），不能作为策略能力结论；有效数据以修复后轮次为准。

---

## 7. 安全注意事项

1. **8GB 单卡，训练 / 评估必须串行**：一次只允许一个占显存的进程；禁止两路训练、训练 + 评估、训练 + GPU 探针/渲染并发。查看回放用 CPU 默认值。
2. **训练期间不要抢桌面窗口**：不要关闭、最小化、遮挡或切换走 MuJoCo 查看器窗口；项目脚本在窗口关闭后会停止训练，且不允许后台无窗口运行。所有训练/评估画面必须是桌面上真实可见的 MuJoCo 窗口，不得用网页、动画、合成示意图替代。
3. **真机未授权，不得操作**：当前阶段仿真策略**不可直接上实体 S1**。未完成真机授权与标定前，不执行 adb / root / 串口 / SBus 任何指令；真机阶段须按“支架悬空核对方向符号 → 地面低速标定 → 限速 + 急停预案 → 小场地逐级验证”推进。
4. **仿真保真度边界**：模型无开火/弹丸执行器；无真实相机噪声、IMU、电机力矩回传；惯量为包围盒估计；相机挂点位置/偏置为占位标定，尚未按真机校准。仿真指标不等同真机表现。
5. **不改动资产与产物**：本教程只读；不要手改 `assets\robomaster\` 下 XML/网格、`exports\` 报告与 checkpoint、`logs\` 训练快照。资产版本切换只用 `ROBOMASTER_MODEL` 环境变量。
6. **停稳再离开**：结束训练/评估后，用 `Get-Process python` 与 `nvidia-smi` 复核进程退出、显存释放；看门狗若在跑，先停看门狗再停训练，避免它自动拉起新轮次。

---

## 8. 本文引用的脚本 / 文档清单（绝对路径）

### 8.1 脚本（仓库 `D:\robomaster project\jumper-main\jumper-main\`）

**查看 / 回放**
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\live_view_v4.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\live_view_gimbal_track.py`

**评估**
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\eval_gimbal_track.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\eval_gimbal.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\eval_vision_avoid_hard.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\eval_dr_avoid.py`（GPU 锁实现）

**训练 / 蒸馏 / 预热**
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\train_gimbal_track_distill.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\train_vision_distill_hard.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\train_gimbal_track_teacher.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\bc_warmup_gimbal.py`

**看门狗 / 看板**
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\watchdog_training.ps1`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\watchdog_gimbal_vel.ps1`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\live_dashboard_guardian.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\vision_models.py`（学生/教师权重加载）

**环境与资产**
- `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\assets.py`
- `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v4_cad.xml`
- `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v3.xml`
- `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v2.xml`
- `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1.xml`

**MuJoCo 查看器（venv）**
- `D:\robomaster project\jumper-main\jumper-main\.venv-sim\Lib\site-packages\mujoco\viewer.py`
- MuJoCo 官方快捷键文档：https://mujoco.readthedocs.io/en/latest/programming/samples.html

### 8.2 已有报告 / 日志 / 产物（`D:\robomaster project\exports\`）

- `D:\robomaster project\exports\robomaster_final_report_0750.md`
- `D:\robomaster project\exports\robomaster_acceptance_log.md`
- `D:\robomaster project\exports\training_incident_log.md`
- `D:\robomaster project\exports\MODEL_FIDELITY.md`
- `D:\robomaster project\exports\robomaster_gimbal\v4_eval\eval_gimbal.json`（阶段 A 评估）
- `D:\robomaster project\exports\robomaster_gimbal\model\best.pt`（阶段 A 策略）
- `D:\robomaster project\exports\robomaster_vision_4c_hard\v4_eval_bc_round1\eval_hard.json`（阶段 B 正式评估）
- `D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4_round1\student_best.pt`（阶段 B 学生）
- `D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_vel_round28\distill_report.json`（阶段 C 最佳轮次报告）
- `D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_vel_round28\student_best.pt`（阶段 C 最佳学生）
- `D:\robomaster project\jumper-main\jumper-main\logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt`（阶段 C 教师）

### 8.3 未验证 / 需上机确认项

- 本教程编写期间未实际启动 MuJoCo 窗口、未跑训练/评估（遵循只读与串行约束）；真实窗口在交互式桌面会话中的可见性、`Ctrl+P` 截图落盘位置、面板滑条手感需上机后确认。
- 各脚本 `--help` 已在 venv 内核对；若后续脚本改版，参数默认值与行号以源码为准。
