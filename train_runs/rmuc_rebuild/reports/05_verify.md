# 05 · 战场静态校验 + 离屏多角度渲染对比

## 1. 思路与边界

- **目的**：在不改动任何既有建模代码、不打开桌面窗口的前提下，对 compose 出来的战场做静态验收：可视几何与碰撞几何一致、无幽灵障碍、无悬空、无越界、无穿模，并出离屏多角度渲染图供与官方参考图对照。
- **做法**：复用既有场地合成器 `tools/integrate/compose_field.py` 的 `build_xml` 装配器（headless 编译 `MjModel` / `MjData`，`mj_forward` 后逐项校验），渲染只用 `mujoco.Renderer` 离屏上下文。
- **未触碰**：真机 / ADB / 串口；未安装新软件包；未修改 `spec/field_spec.json`、既有模块、`contact_probe`、`phys_params` 或 jumper-main 下任何代码。
- **范围说明**：本工具只校验**场地静态几何**；机器人 ↔ 场地的滚动穿透 / 嵌入 / breach 由 `03_contact_probe.md` 的探针负责，两者口径互补，不重复测量。

## 2. 环境探测（实测，非估算）

解释器（契约指定唯一）：`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`

| 库 | 版本 | 状态 |
|---|---|---|
| Python | 3.12.16 (MSC v.1944, 64 bit) | 可用 |
| mujoco | 3.11.0 | 可用 |
| numpy | 2.5.5 | 可用 |
| PIL | 13.0.0 | 可用 |
| 离屏 `mujoco.Renderer` | — | 可用，7 张视角图全部成功落盘，无桌面窗口 |

环境探测脚本：`tools/verify/probe_env.py` → `tools/verify/env_probe.json`。

## 3. 工具用法（CLI）

```powershell
& "D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe" `
  "D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\verify_field.py" `
  --spec "D:\robomaster project\train_runs\rmuc_rebuild\spec\field_spec.json" `
  --out-json "D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\verify_report.json" `
  --render-dir "D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\renders"
```

| 参数 | 含义 | 默认 |
|---|---|---|
| `--spec` | 场地 spec JSON | `spec/field_spec.json` |
| `--out-json` | 校验结果 JSON 落盘路径 | `tools/verify/verify_report.json` |
| `--render-dir` | 离屏渲染图目录 | `tools/verify/renders` |
| `--skip-render` | 跳过离屏渲染（仅跑静态校验） | 关闭 |

退出码：全部硬校验通过 = 0；任一硬校验 FAIL = 1（WARN 不改变退出码）。

## 4. 判定口径（验收按此执行）

### 4.1 校验项与判据

| 编号 | 校验项 | 通过判据 | 失败 / 违规记录 |
|---|---|---|---|
| a | 幽灵障碍（`ghost_obstacle`） | 每个非平面静态 geom 的 `contype ≥ 1` 且 `conaffinity ≥ 1`；地面涂装只能走 texture，不允许实体色块几何 | 列出 geom 名、`contype`/`conaffinity`、类型；名称含 paint/stripe/zone/line/red/blue/white/yellow 等涂装语义却建成实体的单列 `paint_as_geometry` |
| b | 可视 = 碰撞一致性（`vis_collision`） | 不存在"只画不撞"（可见但 contype/conaffinity=0）或"只撞不画"（rgba alpha≈0 但参与碰撞）；同一模块前缀下不出现碰撞/非碰撞混用 | 列出 geom 名、rgba、contype/conaffinity；模块级混用嫌疑单列 `module_split_suspects` |
| c | 悬空（`floating`） | 静态 geom 世界 AABB 最低点 `z_min ≤ 1e-6 m`，或其 AABB 与另一个静态 geom AABB 相交（有支撑） | 列出 geom 名、`z_min`、AABB |
| d | 越界（`out_of_bounds`） | AABB 落在 `x ∈ [-14, 14]`、`y ∈ [-7.5, 7.5]`；围挡类 geom（名称含 fence/wall/rail/barrier/guard）按外侧放宽 `0.30 m` | 列出 geom 名、是否围挡、AABB、放宽量 |
| e | 网格质量（`mesh_quality`） | mesh 顶点/面数 > 0；每条边恰好被 2 个面共享（闭合流形）；无零面积退化面；符号体积非零、法向方向一致 | 列出 mesh id、顶点/面数、边界边数、非流形边数、退化面数、符号体积、问题清单 |
| f | 接触参数合规（`contact_params`） | 对照 `tools/phys_params/contact_params.json`：friction/solref/solimp/margin/condim 落在推荐策略范围内；偏离列出，硬违规（margin>0 的静态面、solref timeconst < 2·dt=0.004 s）判 FAIL | 逐 geom 列类别、参数值、偏离项 `deviations`、硬违规 `hard_violations`、PASS/WARN/FAIL |
| g | 静态-静态穿透（`static_penetration`） | `mj_forward` 后静态 geom 之间无负距离接触；最大穿透深度 **< 1 mm** | 列出穿透对、`dist_m`、穿透毫米数 |

### 4.2 阈值（硬契约）

- 最大穿透深度目标：**< 1 mm（0.001 m）**；`dist < -0.005 m` 记深穿透。
- 持续嵌入 / 任何穿模一律判失败；本工具只做静态场景，不做"看起来没穿"的视觉替代判定。
- 战场范围：x `[-14, 14]`，y `[-7.5, 7.5]`；围挡外侧放宽 `0.30 m`。
- 悬空容差 `1e-6 m`；`solref` timeconst 下限 `2·dt = 0.004 s`（refsafe 钳制）。

### 4.3 分类与参数对照

按 geom 名归入接触参数类别：`ground_plane` / `steel_fence` / `high_ground` / `ramp_surface` / `building_shell` / `mover_prop` / `robot_wheel` / `robot_chassis`，分别取 `contact_params.json → surfaces` 中对应推荐值；friction 滑动系数容差 ±0.25，solref timeconst 相对容差 25%，solimp 阻抗容差 ±0.05。

## 5. 当前合成场地实测结果（PROVISIONAL，如实记录）

### 5.1 合成概况

| 项 | 值 |
|---|---|
| spec 状态 | PROVISIONAL —— 数值待规则核查子任务产出 official 值后由 Organizer 合并覆盖 |
| 已用模块 | `ground_paint` |
| 发现模块 | `ground_paint`（spec 中其余障碍模块尚无对应 `modules/<name>/module_<name>.py`） |
| geom 总数 | **1**（仅 `floor` 平面） |
| 结果 JSON | `tools/verify/verify_report.json` |

### 5.2 逐项判定

| 校验项 | 状态 | 检查数 | 违规 / 偏离 |
|---|---|---|---|
| a 幽灵障碍 | **PASS** | 1 | 无违规；无"涂装建成实体"的 geom |
| b 可视=碰撞一致性 | **PASS** | 1 | 无只画不撞 / 只撞不画；无模块混用嫌疑 |
| c 悬空 | **PASS** | 0（平面除外） | 无悬空 geom |
| d 越界 | **PASS** | 1 | 无越界 geom |
| e 网格质量 | **PASS** | 0 个 mesh | 当前场景无 mesh geom，未触发网格检查 |
| f 接触参数 | **WARN** | 1 | 硬违规 0；偏离 1 项（见 5.3） |
| g 静态-静态穿透 | **PASS** | 0 对接触 | 最小接触距离 0.0 m，最大穿透深度 0.0 mm，无穿透对 |
| **总判定** | **PASS**（无 FAIL） | — | 仅代表当前最小场景未检出硬违规；覆盖度见 5.5 |

### 5.3 接触参数偏离明细（WARN，非硬违规）

| geom | 类别 | friction (滑/滚/扭) | solref | solimp | margin | condim | 偏离项 |
|---|---|---|---|---|---|---|---|
| `floor` | ground_plane | [1.0, 0.005, 0.0001] | [0.02, 1.0] | [0.9, 0.95, 0.001, 0.5, 2.0] | 0.0 | 3 | solref timeconst 0.0200 ≠ 推荐 0.0080（MuJoCo 默认值，未采用 P_static_C6 策略）；margin/condim 合规 |

说明：floor 滑动摩擦 1.0 与推荐地胶 0.85 相差 0.15，在 ±0.25 容差内，未列偏离；solimp 在 ±0.05 阻抗容差内，未列偏离。

### 5.4 资产挂接检查（信息项）

| 项 | 结果 |
|---|---|
| 已声明 texture | `rmuc_floor_tex` |
| 已声明 material | `rmuc_floor_mat` |
| 被 geom 引用的 material | 无 |
| 未被引用 material | `rmuc_floor_mat` |

即：地面涂装贴图资产已随 `ground_paint` 模块进入合成 XML，但 **floor geom 尚未绑定 `material="rmuc_floor_mat"`**，离屏渲染里看不到红蓝分区与标线。此为集成接入事项，需 Organizer 在串行集成时复核（本工具未改动 `compose_field.py` 或模块代码）。

### 5.5 覆盖度与如实声明

- 当前 `spec/field_spec.json` 列出的 `central_high`、`trap_high_red/blue`、`base_red/blue`、`outpost_*`、`fort_*`、`resource_island`、`radar_base`、`dart_station_*`、`road_zone`、`fly_ramp`、`start_zone_*`、`sentry_rail` **均未建模**；因此悬空、越界、mesh 质量、静态穿透四项在当前场景下**几乎没有样本**，PASS 不等于"场地几何已验收完整"。障碍模块到位后必须重跑本工具复核。
- 静态穿透在单次 `mj_forward` 后测量，未做滚动步推演；车体压入/嵌入行为以 `03_contact_probe.md` 的 rollout 实测为准。

## 6. 离屏渲染与参考图对照

- 7 个视角图落盘于 `tools/verify/renders/`：俯视、正视、45° 轴测、红方端、蓝方端、中央近景、红方基地近景（文件名含方位角/仰角，清单见 `renders/render_compare.md`）。
- 参考图 `ref_images/` 已到位 4 张（2018/2019 俯视平面图、2022/2024 轴测渲染图）；对照说明与差距清单见 `tools/verify/render_compare.md`。
- 当前对照结论：**不可比**——参考图为含高地/坡道/岛屿/基地/轨道的完整场地，本次渲染为空地面平面；差距主要来自障碍模块未建模与贴图未绑定，而非渲染故障。

## 7. 已知局限

1. **场景覆盖薄**：除地面外无任何障碍 geom，c/d/e/g 四项检查样本趋近于零；结论只对当前最小场景成立。
2. **mesh 自交未做三角形-三角形相交检测**；网格质量以"闭合流形 + 退化面 + 符号体积/法向一致性"为简化代理（契约 §3 允许的简化口径），完整自交检测留待有 mesh 模型后补充。
3. **AABB 为保守近似**：box 按旋转半宽计算，sphere/capsule/cylinder 按半径/半高包络；ellipsoid/sdf 不做 AABB 判定（记为跳过）。
4. **空场景端视/近景偏黑**：无立体障碍遮挡与着色，正视与端视只见地面光照渐变，属空场景正常表现；不代表贴图或灯光损坏。
5. **参考图为历史赛季布局**：2018/2019/2022/2024 与当前 RMUC 2025/2026 图纸不同，只做形态参照，不做 1:1 尺寸比对。
6. **既有合成器路径推断备注（未改动）**：`tools/integrate/compose_field.py` 的默认 `--spec/--out` 路径基于其模块位置推断，独立命令行运行时指向 `tools/spec/...`（当前缺失）；本校验工具自行按正确重建根目录收集模块，仅复用其 `build_xml` 装配器。该路径推断问题留给 Organizer 复核，本任务未修改该文件。

## 8. 未修改声明

- 未修改 `spec/field_spec.json`、`modules/` 下任何模块、`tools/integrate/compose_field.py`、`tools/contact_probe/`、`tools/phys_params/` 及 jumper-main 下既有代码。
- 未打开 MuJoCo 可视窗口、未启动 viewer；离屏渲染仅使用 `mujoco.Renderer` 上下文。
- 未运行任何 `capture_*.ps1`；未触碰真机 / ADB / 串口；未安装新软件包。
- 本任务新增文件均位于 `train_runs\rmuc_rebuild\tools\verify\` 与 `train_runs\rmuc_rebuild\reports\05_verify.md`。

## 9. 交付清单（绝对路径）

- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\verify_field.py` — 静态校验 + 离屏渲染 CLI（`--spec` / `--out-json` / `--render-dir` / `--skip-render`）
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\verify_report.json` — 本轮校验结果（逐项 PASS/WARN/FAIL + 违规清单 + geom 快照 + 资产挂接 + 渲染记录）
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\probe_env.py` — sim venv 环境与离屏 Renderer 探测脚本
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\env_probe.json` — 环境探测结果
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\renders\view_topdown_az0_el-90.png` — 俯视离屏图
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\renders\view_front_el0_az0.png` — 正视离屏图
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\renders\view_iso_el35_az45.png` — 45° 轴测离屏图
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\renders\view_red_end_az180.png` — 红方端离屏图
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\renders\view_blue_end_az0.png` — 蓝方端离屏图
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\renders\view_closeup_center.png` — 中央近景离屏图
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\renders\view_closeup_redbase.png` — 红方基地近景离屏图
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\verify\render_compare.md` — 与 `ref_images/` 官方参考图的对照说明
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\05_verify.md` — 本报告
