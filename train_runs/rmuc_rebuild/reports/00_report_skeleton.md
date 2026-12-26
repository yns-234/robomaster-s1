# RMUC 官方战场重建 · 最终总报告（骨架）

> **报告状态**：骨架，尚未填入最终实测数字。
> 所有数字位一律标注 `【待 Organizer 实测填入】`；本骨架不编造、不估算任何未实测数值。
> 工作根目录：`D:\robomaster project\train_runs\rmuc_rebuild\`
> 契约文件：`D:\robomaster project\train_runs\rmuc_rebuild\CONTRACT.md`
> 生成本子任务：06 归档与骨架子任务（只写 `reports\` 与 `tools\archive\`，未改既有建模代码）。

---

## 0. 一句话结论

【待 Organizer 实测填入：集成场景在场景 101 / 102 / 103 复测完成后，给出一句话结论——是否通过 §1 全部验收口径；未通过则注明首要失败项。】

---

## 1. 任务目标与验收口径

### 1.1 任务目标

按 RMUC 规则手册官方数值，在 MuJoCo 3.11.0 中重建 RMUC 战场（围挡、高地、坡道、基地/前哨/堡垒、资源岛、雷达站、投弹站、车道、飞坡、启动区等），地面涂装以贴图实现；机器人为 RoboMaster S1（车体半宽 0.12 m，轮半径 0.05754 m，轴距 0.22 m，离地间隙 0.033 m）。坐标约定见 CONTRACT §2：原点=战场中心，`+x` 指向蓝方，`z` 向上，地面 z=0，单位米/弧度。

### 1.2 验收口径（全部满足才记 PASS）

| # | 口径 | 阈值 / 判定 | 依据 |
|---|---|---|---|
| A1 | 障碍流最大穿透深度 | **< 1 mm（0.001 m）**；`dist < -0.005 m` 记为深穿透事件 | `reports\03_contact_probe.md` §3.2 / §3.6 |
| A2 | 持续嵌入（persistent embedding） | **0 起**：同一 (机器人 geom, 场地 geom) 连续 N=5 个物理步 `dist < 0` 即计一次持续嵌入 | `reports\03_contact_probe.md` §3.3 |
| A3 | 穿围挡 / 穿高地 / 穿建筑 | **0 次 breach**（root 位置落入静态 geom AABB 且低于顶面 2 cm 以上） | `reports\03_contact_probe.md` §3.4 |
| A4 | 机器人姿态 | 无翻车（\|roll\| 或 \|pitch\| > 38°）、状态全有限 | `reports\03_contact_probe.md` §3.6 |
| A5 | 真实桌面窗口可见 | 训练 / 评估必须在用户本地 Windows 桌面实际打开可见的 MuJoCo 仿真窗口并持续显示；**严禁**后台静默、网页/HTML/MJPEG、AI 动画或合成示意图冒充训练画面 | 协作硬约束 / CONTRACT §0.5 |
| A6 | 文件改动范围 | 只允许在 `D:\robomaster project` 内写文件；不删除/移动/覆盖项目外既有文件；受保护代码（`phys_scenes_v2.py`、`chassis_guard.py`、`mecanum_physics.py`、`eval_sweep_v2.py`）只读不改 | CONTRACT §0.1–0.3 |
| A7 | 真机边界 | 不碰真机 / ADB / 串口；不运行 `capture_*.ps1`；不安装新软件包 | CONTRACT §0.4 |

> 口径备注：车轮与地面的静置亚毫米级轻微负重叠属正常支撑求解结果，单列统计，不计入 A1–A3 失败判定（`reports\03_contact_probe.md` §3.5）。

---

## 2. 官方数值 vs assumption 对照表

> 引用：规则核查子任务报告 `reports\01_rules_params.md`（**尚未落盘**，落盘后在此链接）。
> 当前 spec 为 PROVISIONAL 状态：`D:\robomaster project\train_runs\rmuc_rebuild\spec\field_spec.json`。
> 标注规则（CONTRACT §4）：`source` 只能是 `official` 或 `assumption`；手册未给出数值的项必须标 `assumption`，不得含糊。

| 参数 / 项 | 官方值（official） | 官方值出处（手册章节 / 图号 / 图纸） | assumption 取值 | assumption 说明 | 备注 |
|---|---|---|---|---|---|
| 战场长边（x 方向） | 【待 01 规则核查填入】 | 【待填入：RMUC 2025/2026 规则手册章节·图号】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入：估计依据 / 参考图比例】 | 见 `spec\field_spec.json → field.len_x` |
| 战场宽边（y 方向） | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `field.wid_y` |
| 围挡高度 / 厚度 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `field.fence_h` / `field.fence_t` |
| 中央高地尺寸 / 高度 / 隧道 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.central_high` |
| 红 / 蓝陷阱高地 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.trap_high_red/blue` |
| 红 / 蓝基地 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.base_red/blue` |
| 红 / 蓝前哨 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.outpost_red/blue` |
| 红 / 蓝堡垒 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.fort_red/blue` |
| 资源岛 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.resource_island` |
| 雷达站 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.radar_base` |
| 红 / 蓝投弹站 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.dart_station_red/blue` |
| 车道 / 减速带 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.road_zone` |
| 飞坡 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.fly_ramp` |
| 红 / 蓝启动区 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.start_zone_red/blue` |
| 哨兵轨 | 【待 01 规则核查填入】 | 【待填入】 | 【待 Organizer 实测填入】（spec PROVISIONAL） | 【待填入】 | 见 `modules.sentry_rail` |
| 各材料滑动摩擦 μ | 规则手册未给摩擦系数 | MuJoCo 官方文档不提供 RMUC 材质 μ | 【待 02 报告 / contact_params.json 核对】 | 工程经验估计（assumption），真机打滑优先标定滑动 μ | 见 `reports\02_contact_params.md` §8 |

---

## 3. 战场模块清单

> 尺寸来源：`spec\field_spec.json`（当前 PROVISIONAL，待 01 规则核查用 official 值覆盖）。
> 建模文件路径：对应建模子任务落盘后填入；每行必须能在 `modules\<name>\PARAMS_<name>.json` 查到全部几何数值与 source 标注。

| # | 模块名 | 尺寸（中心 / 平面尺寸 / 高度，m） | 官方值出处 | assumption 说明 | 建模文件绝对路径 |
|---|---|---|---|---|---|
| 1 | `central_high` 中央高地（含隧道） | 【待 Organizer 实测填入】 | 【待填入：手册章节/图号】 | 【待填入：provisional / assumption 依据】 | 【待对应建模子任务落盘后填入】 |
| 2 | `trap_high_red` 红方陷阱高地 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 3 | `trap_high_blue` 蓝方陷阱高地 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 4 | `base_red` 红方基地 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 5 | `base_blue` 蓝方基地 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 6 | `outpost_red` 红方前哨 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 7 | `outpost_blue` 蓝方前哨 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 8 | `fort_red` 红方堡垒 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 9 | `fort_blue` 蓝方堡垒 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 10 | `resource_island` 资源岛 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 11 | `radar_base` 雷达站 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 12 | `dart_station_red` 红方投弹站 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 13 | `dart_station_blue` 蓝方投弹站 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 14 | `road_zone` 车道（含减速带） | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 15 | `fly_ramp` 飞坡 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 16 | `start_zone_red` 红方启动区 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 17 | `start_zone_blue` 蓝方启动区 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 18 | `sentry_rail` 哨兵轨 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 19 | `ground_paint` 地面涂装（纯贴图，无实体几何） | 贴图 3584×1920 px（128 px/m，28 m×15 m） | 图案边界 / 色值 / 线宽均为 assumption（PROVISIONAL spec） | 【见 04 报告 §3】 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\module_ground_paint.py` |

> 建模接口约束（CONTRACT §3）：每个 `modules\<name>\module_<name>.py` 暴露 `emit(spec) -> {"geoms","bodies","assets","lights"}`；实体几何 `contype="1" conaffinity="1"`，可视几何与碰撞几何完全一致；静态 geom 不得悬空；地面涂装只用贴图，不允许色块 geom。

---

## 4. 碰撞与物理参数

> 引用：`reports\02_contact_params.md`（headless 微实验实测）；机读参数表：
> `D:\robomaster project\train_runs\rmuc_rebuild\tools\phys_params\contact_params.json`。
> 微实验脚本 / 结果：`tools\phys_params\penetration_microtest.py`、`tools\phys_params\microtest_results.json`。

### 4.1 推荐策略（引自 02 报告 §6，rest 场景微实验实测）

| 策略 ID | 适用对象 | friction（滑/滚/扭） | solref | solimp | margin | condim | 实测稳态穿透 |
|---|---|---|---|---|---|---|---|
| `P_static_C6` | 静态场地表面（地板/地胶/围挡/高地/坡道/建筑外壳/道具） | 0.9 0.005 0.0001（地板；其余表面见 02 §7） | 0.008 1 | 0.95 0.99 0.001 0.5 2 | 0 | 3 | 稳态 0.009–0.010 mm，峰值 0.061–0.063 mm（rest） |
| `P_wheel_C2` | 机器人麦轮（既有生产值） | 0.01 0.0005 0.0001 | 0.015 1 | 0.95 0.99 0.001 | 0 | 3（priority=2） | 稳态 0.000 mm |
| 车体包络 | 机器人车体 | 0.4 0.005 0.0001 | 0.015 1 | 0.95 0.99 0.001 0.5 2 | 0 | 3 | 见 02 报告 §6.1 |
| `B_soft_C5`（禁止） | — | — | 0.04 1 | 0.5 0.6 0.001 0.5 2 | 0 | — | 反例：稳态嵌入 1.57–1.82 mm 并下陷，**禁用** |

### 4.2 集成落地后复核参数快照

| 场景 | 实际进入接触的场地 geom 数 | 接触参数快照文件路径 | 与推荐策略一致性 |
|---|---|---|---|
| 101 | 【待 Organizer 实测填入】 | 【待填入：probe JSON 路径】 | 【待填入：一致 / 偏差项】 |
| 102 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 |
| 103 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 |

> 注意：`margin>0` 会把车体顶起形成悬空 standoff（02 实测 0.5 mm→0.97 mm、1 mm→1.99 mm），平地/行驶面 margin 必须取 0；solref 两侧统一正格式，不得正负混配。

---

## 5. 穿透实测验收表（场景 101 / 102 / 103）

> 判定口径见 §1.2（A1–A4）。探针工具：`tools\contact_probe\contact_probe.py`（headless，无窗口）。
> 下表为**集成后最终验收**口径；所有数字位待实测填入，严禁用基线或估算值顶替。

| 场景 | 最大穿透深度 (mm) | 持续嵌入事件数 | 穿围挡 | 穿高地 | 穿建筑 | 深穿透（<-5 mm） | 接触参数快照 | 机器人总位移 (m) | 翻车 / 非有限 | 总判定 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| 101 · `rmuc_a_central_tunnel` | 【待 Organizer 实测填入】 | 【待 Organizer 实测填入】 | 【待填入：次数】 | 【待填入：次数】 | 【待填入：次数】 | 【待填入：次数】 | 【待填入：probe JSON 路径】 | 【待填入】 | 【待填入：无 / 有】 | 【待填入：PASS / FAIL】 |
| 102 · 【待填入场景名】 | 【待 Organizer 实测填入】 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 103 · 【待填入场景名】 | 【待 Organizer 实测填入】 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 |

### 5.1 基线对照（集成前，仅供参考，不作为验收结论）

- 集成前基线（`reports\03_contact_probe.md` §4，scene 101，策略 `line`，seed 0，300 控制步）：障碍流最大穿透 2.658 mm，持续嵌入 7 起，AABB breach 0/0/0，总判定 **FAIL**；该结果对应未落地 02 推荐参数的旧场景，**不代表**集成后验收水平。
- 基线 probe JSON：`D:\robomaster project\train_runs\rmuc_rebuild\tools\contact_probe\probe_s101.json`。
- 集成后须按 §5 表重跑 101 / 102 / 103 并回填本表；基线数字不得誊抄进验收列。

### 5.2 复测要求（待执行）

- 多种子（≥3）、多策略对照；每条 rollout 的接触对、分位数、事件明细落盘 JSON。
- 【待 Organizer 实测填入：复测步数 / 策略 / 种子组合】。

---

## 6. 真实桌面 MuJoCo 窗口截图清单

> 硬约束：下表只收录**用户本地 Windows 桌面实际打开可见**的 MuJoCo 仿真窗口截图（含窗口标题栏 / 桌面背景等可辨识要素）。
> 离屏 `mujoco.Renderer`（EGL/OSMesa）渲染图不属于桌面窗口截图，不得填入本表。

| # | 截图绝对路径 | 场景 | 阶段（建模自检 / 集成 / 验收复测） | 采集时间 | 备注 |
|---|---|---|---|---|---|
| 1 | 【待 Organizer 实测填入】 | 【待填入：101 / 102 / 103】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 2 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 |
| 3 | 【待 Organizer 实测填入】 | 【待填入】 | 【待填入】 | 【待填入】 | 【待填入】 |

> 备注：`tools\ground_paint\render_topdown.png` 为 04 子任务离屏俯视验证图（headless Renderer），仅作贴图对齐参考，**不计入**本清单。

---

## 7. 未完成 / 未验证项与风险

### 7.1 未完成项（截至本骨架生成时）

| # | 事项 | 状态 | 责任子任务 |
|---|---|---|---|
| U1 | 规则手册 official 几何数值核查（01 报告 / spec 覆盖） | 【待填入：未开始 / 进行中】 | 01_rules_params |
| U2 | 各战场实体模块建模（高地/基地/前哨/堡垒/资源岛/雷达站/投弹站/车道/飞坡/哨兵轨） | 【待填入：未开始 / 进行中】 | 各建模子任务 |
| U3 | 推荐接触参数落地到集成场景 | 【待填入】 | 05_integrate |
| U4 | 101 / 102 / 103 集成后复测与验收表回填 | 【待填入】 | 03_contact_probe / Organizer |
| U5 | 真实桌面 MuJoCo 窗口截图采集与归档 | 【待填入】 | Organizer 串行独占 |
| U6 | 场景 102 / 103 探针基线 | 【待填入：03 目前仅 101 单条 seed 0】 | 03_contact_probe |

### 7.2 已知风险（引自 02 / 03 / 04 报告，如实交代）

1. **spec 数值为 PROVISIONAL**：official 数值未核查前，所有几何尺寸均为 assumption，存在返工可能。
2. **微实验模型简化**：02 微实验为单刚体 / 4 轮近似，未含真实麦轮滚子斜齿、挂臂、云台、IMU；曲面 mesh、hfield 起伏面接触参数本轮未覆盖。
3. **摩擦系数未标定**：各表面滑动 μ 为工程经验估计（assumption）；真机打滑或牵引过大时优先调滑动 μ，不要下调接触刚度/阻抗。
4. **基线不达标**：03 在旧场景 101 测到 2.658 mm 峰值与 7 起持续嵌入；参数落地后必须复测，不能把微实验推荐值当作验收结论。
5. **样本量有限**：现有基线仅 seed 0 一条 300 步 rollout；分位数与事件计数统计置信不足。
6. **策略朴素**：`line` 为开环直行，无航向保持/避障，漂移擦障不能代表训练后策略接触水平。
7. **AABB 判定为 root 位置启发式**：非逐 geom 穿透体积积分；mesh/ellipsoid 类型暂跳过 AABB 判定。
8. **高速冲击未压测**：更高速度 / 大质量道具碰撞下的穿透需专项探针。
9. **离屏与桌面边界**：本轮所有验证 headless；桌面窗口可见性须由 Organizer 在本地串行确认。
10. **真机边界**：真机部署 / SDK / ADB / 串口按契约后置，本重建不涉及。

---

## 8. 交付清单（绝对路径）

### 8.1 契约与规格

- `D:\robomaster project\train_runs\rmuc_rebuild\CONTRACT.md` — 多智能体协作契约
- `D:\robomaster project\train_runs\rmuc_rebuild\spec\field_spec.json` — 战场规格（PROVISIONAL，Organizer 独占）
- `D:\robomaster project\train_runs\rmuc_rebuild\docs\RMUC2025_rule_manual_V2.1.0.pdf`
- `D:\robomaster project\train_runs\rmuc_rebuild\docs\RMUC2026_rule_manual_V1.4.0.pdf`

### 8.2 规则核查子任务（01）

- `D:\robomaster project\train_runs\rmuc_rebuild\tools\01_rules_params\` — 手册提取 / 探图脚本与 `img_stage\` 参考图
- 报告：`reports\01_rules_params.md` — 【待落盘后填入】

### 8.3 接触物理标定子任务（02）

- `D:\robomaster project\train_runs\rmuc_rebuild\tools\phys_params\contact_params.json` — 分表面推荐参数表
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\phys_params\penetration_microtest.py` — headless 穿透微实验脚本
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\phys_params\microtest_results.json` — 微实验实测数字落盘
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\02_contact_params.md`

### 8.4 接触探针子任务（03）

- `D:\robomaster project\train_runs\rmuc_rebuild\tools\contact_probe\contact_probe.py` — headless 接触探针 CLI
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\contact_probe\probe_s101.json` — scene 101 基线实测结果
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\03_contact_probe.md`

### 8.5 地面涂装子任务（04）

- `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\module_ground_paint.py`
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\ground_rmuc.png`
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\PARAMS_ground_paint.json`
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\selfcheck_ground_paint.json`
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\ground_paint\selfcheck.py`
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\ground_paint\probe_env.py`
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\ground_paint\render_topdown.png`（离屏俯视参考图）
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\04_ground_paint.md`

### 8.6 集成子任务（05，待落盘）

- `D:\robomaster project\train_runs\rmuc_rebuild\tools\integrate\compose_field.py` — 既有组合脚本（只读参考）
- 集成场景 XML / 模型：【待 05 落盘后填入】
- 报告：`reports\05_integrate.md` — 【待落盘后填入】

### 8.7 骨架与归档子任务（06）

- `D:\robomaster project\train_runs\rmuc_rebuild\reports\00_report_skeleton.md` — 本骨架
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\archive\archive.py` — 归档脚本（只复制）
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\06_archive.md` — 归档说明报告
- 归档产物：`D:\robomaster project\train_runs\rmuc_rebuild\archive\<时间戳>\`（`MANIFEST.json` / `MANIFEST.md` 及复制件）

### 8.8 待补交付物（验收前必须落盘）

- 【待填入：集成场景 XML】
- 【待填入：101 / 102 / 103 验收 probe JSON】
- 【待填入：真实桌面窗口截图】
- 【待填入：各模块 PARAMS / selfcheck JSON】
