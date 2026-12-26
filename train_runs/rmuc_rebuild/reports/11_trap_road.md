# 11 · 梯形高地 / 公路区(起伏路段) / 飞坡（trap_road）报告

## 1. 思路与边界

- **做法**：按 RMUC 2025 官方尺寸，在独立模块目录 `modules\trap_road\` 内建模三类场地实体——两侧梯形高地（`trap_high_red/blue`）、公路区平台 + 6 处凸起（`road_zone`）、飞坡（`fly_ramp`）。
- **模块接口**：`module_trap_road.py` 暴露 `emit(spec) -> {"geoms","bodies","assets","lights"}`，geom 名前缀 `trap_red_` / `trap_blue_` / `road_` / `flyramp_`。
- **硬约束落实**：
  - 全部实体 `contype="1" conaffinity="1"`，可视几何与碰撞几何完全一致（mesh/box 同一 geom，无"只画不撞"或"只撞不画"）；
  - 接触参数取自 `tools\phys_params\contact_params.json` 推荐表面（P_static_C6），`margin="0"`；
  - 静态 geom 全部落地，不悬空；落在战场范围 `x∈[-14,14]`、`y∈[-7.5,7.5]` 内，不与中央高地（`x∈[-4.465,4.465]`、`y∈[-3.87,3.87]`）重叠；
  - 梯形台体、飞坡、公路凸起均为**闭合三角化 mesh**（顶点/面写入 `<asset><mesh/>`），网格闭合、边流形、法向一致；
  - **未打开任何 MuJoCo 桌面可视窗口**，未做 GPU 渲染；仅 headless 编译与数值自检。
- **未改动既有代码**：只新建 `modules\trap_road\` 与本报告；未修改 `spec\field_spec.json`、既有模块、既有物理/场景脚本。

## 2. 环境探测（实测）

解释器：`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`

| 库 | 版本 | 状态 |
|---|---|---|
| Python | 3.12.16 (MSC v.1944, 64 bit) | 可用 |
| mujoco | 3.11.0 | 可用（headless `MjModel.from_xml_string` + `mj_forward`） |
| numpy | 2.5.5 | 可用 |

## 3. 建模说明

### 3.1 两侧梯形高地 `trap_high_red` / `trap_high_blue`

- 占地 **5.201 × 2.500 m**（2025 图4-25，official）；高 **0.40 m**（assumption，手册区间 200–600 mm 未给定值）。
- 几何为**真闭合梯形台体 mesh**（8 顶点 / 12 三角面），顶面平整 z=0.40 m，底面落地。
- 坡角实现（2025 图4-25 断面 43°/10°/20°，图纸另注 125° 夹角）：
  - `-x` 后侧陡墙 **43°**，水平退距 0.429 m；
  - `+x` 前侧缓坡 **10°**，水平退距 2.269 m；
  - `±y` 侧翼 **20°**，水平退距 1.099 m（每侧）。
  - 退距 = h / tan(坡角)，h=0.40 m；三者均在占地半宽内可行，无需截断。
- 放置：红方中心 `(-9.5, 5.0)`，蓝方 `(9.5, -5.0)`（坐标 assumption，180° 旋转对称）。
- 接触表面：`high_ground`（friction 0.7 0.005 0.0001）。
- 自检 AABB：红方 `x[-12.1005,-6.8995]`、`y[3.75,6.25]`、`z[0,0.40]`；蓝方镜像。

### 3.2 公路区 `road_zone`

- 长 **10.125 m**（2025 图4-35，official）；宽 **3.63 m**（冲突取舍，见第 4.1 节）；平台高 **0.40 m**（assumption）。
- 平台 deck：落地 box，`x[-5.0625,5.0625]`、`y[-7.50,-3.87]`、`z[0,0.40]`。
- **6 处凸起（起伏路段）**：同一三角 hump mesh 复用，6 个 geom 沿 x 平移放置；中心 x = `-0.60,-0.36,-0.12,0.12,0.36,0.60`（间距 0.240 m）；凸起高 0.200 m，横跨路面 y 向 ±1.665 m（两侧各留 0.15 m 边距）；底面落在 deck 顶面 z=0.40 m，顶高 0.60 m。
- 凸起为对称双坡 hump：x 向底宽 0.240 m、升高 0.200 m，实测坡面角 `atan(0.200/0.120)≈59.0°`（assumption 造型，见第 4.2 节）。
- 接触表面：deck 行驶面 `field_floor_mat`（friction 0.85）；凸起 `high_ground`（friction 0.7）。
- 说明：S1 轮半径 0.0575 m，凸起 0.200 m 高地台 0.40 m 均不可攀爬，按真实尺寸建为实体障碍，任务线须绕开（与 CONTRACT §2 一致）。

### 3.3 飞坡 `fly_ramp`

- 占地 **1.143 × 1.145 m**（2025/2026 图4-37，official）；坡角 **17°**、坡长 **0.650 m**、平台高 **0.200 m**、顶高 **0.553 m**（official）。
- 闭合五棱柱 mesh（12 顶点 / 20 三角面）：前侧低平台 z=0.200 m；17° 斜坡长 0.650 m（水平投影 0.622 m、升高 0.190 m，lip 高 0.390 m）；后侧竖墙到顶高 0.553 m。
- 放置：中心 `(0.0, 5.7)`（坐标 assumption）；接触表面 `ramp_surface`（friction 0.8）。

## 4. 官方数值对照与冲突取舍

### 4.1 公路区宽度：官方 4.125 m vs 采用 3.63 m（冲突 0.495 m）

- 官方：2025 图4-35 公路区宽 **4.125 m**（official）。
- 约束：中央高地宽 7.74 m（半宽 3.87 m），战场宽 15 m（半宽 7.5 m）；中央高地两侧各剩 `7.5 − 3.87 = 3.63 m`。
- 取舍：官方宽 4.125 m 与不重叠原则冲突 **0.495 m**；本模块按 spec 取舍取 **3.63 m**（road deck `y[-7.50,-3.87]`，与中央高地 y 边界 -3.87 相接、零体积重叠）。**此为待手册图4-5 定位尺寸复核项**；若官方定位允许外伸，可在 spec 中恢复 4.125 m。

### 4.2 凸起造型：两版断面数值差异

- 采用 spec 取值：间距 **0.240 m**、高 **0.200 m**（count 6，official 数量）。
- 2025 断面另注：**166/40/10 mm、坡度 50°、高 11±2 mm**（两赛季凸起造型有差异，见 `reports\01_rules_params.md` §2.10）。本模块未采用 11±2 mm 矮断面；凸起 hump 造型（底宽/坡面角）为 assumption，待官方断面图复核。
- 公路平台高 0.40 m 为 assumption（手册未给公路平台标高）。

### 4.3 其它 assumption 项

- 全部模块**中心坐标**（手册为半场图纸，全场定位待图4-5 复核）；
- 梯形高地高度 0.40 m（手册区间 200–600 mm，未给定值）；
- 构件颜色 RGB（手册未给）；
- 凸起 y 向跨度、deck 两侧边距 0.15 m。

### 4.4 官方数值对照表

| 参数 | 取值 | 来源 | 出处 |
|---|---|---|---|
| 梯形高地占地 | 5.201 × 2.500 m | official | 2025 §4.3.1 图4-25 |
| 梯形高地高度 | 0.40 m | assumption | 2025 §4.3.1 区间 200–600 mm，未给定值 |
| 梯形高地坡角 | 43° / 10° / 20° | official | 2025 图4-25 断面（另注 125° 夹角） |
| 公路区长 | 10.125 m | official | 2025 §4.4 图4-35 |
| 公路区宽（官方） | 4.125 m | official | 2025 图4-35 |
| 公路区宽（采用） | 3.63 m | assumption | 不重叠取舍，冲突 0.495 m，待图4-5 复核 |
| 凸起数量 | 6 | official | 2025 §4.4.1 / 2026 §4.4.1 |
| 凸起间距 / 高度 | 0.240 m / 0.200 m | official（spec 取值） | 图4-36；2025 断面另注 11±2 mm 矮断面 |
| 飞坡 footprint | 1.143 × 1.145 m | official | 2025/2026 图4-37（深 0.860 m） |
| 飞坡坡角 / 坡长 | 17° / 0.650 m | official | 2025/2026 图4-37 |
| 飞坡平台高 / 顶高 | 0.200 / 0.553 m | official | 2025/2026 图4-37 |

## 5. 自检结果（`selfcheck_trap_road.json`，`pass = true`）

headless 最小场景（floor plane + 本模块 assets/geoms）编译成功，10 个实体 geom：

| 检查项 | 结果 |
|---|---|
| 编译 `MjModel.from_xml_string` + `mj_forward` | 通过（ngeom_total=11，含 floor） |
| 实体 geom 数量 | 10（2 梯形 + 1 deck + 6 凸起 + 1 飞坡） |
| contype / conaffinity | 全部 = 1 |
| margin | 全部 = 0 |
| 悬空检查 | 全部落地或落在 deck 上（凸起 rests_on:road_deck） |
| 战场范围 | 全部在 `x[-14,14]`、`y[-7.5,7.5]` 内 |
| 中央高地不重叠 | 2D AABB 无重叠 |
| mesh 闭合性 | 3 个 mesh 索引合法、体积为正、边流形（无坏边） |

mesh 体积自检：梯形台体 2.3565 m³；单凸起 0.0266 m³；飞坡 0.1514 m³。

集成复核：将本模块与既有 `ground_paint` 一并按 `compose_field` 相同方式拼装，headless 编译通过（无重复名/碰撞报错）。

## 6. 风险与未解决问题

1. **定位坐标均为 assumption**：手册为半场图纸，梯形高地/公路区/飞坡中心坐标待官方图4-5 定位尺寸复核；落地前需核对与基地、前哨、堡垒、能量机构的相对位置。
2. **公路宽度取舍**：3.63 m 为不重叠受限值，官方 4.125 m 未能完整复刻；若图4-5 显示公路可外伸，需放宽 y 向边界。
3. **凸起造型为近似**：采用 0.240 m 间距 / 0.200 m 高；2025 矮断面（11±2 mm、50°）未复刻；坡面角 59°、y 向跨度为 assumption。
4. **梯形台体为单级台体**：官方断面为分段坡角（43°/10°/20°），本模块按三向坡角合并为单个闭合台体，未逐段复刻多级坡面；顶平台面积较窄（约 2.50 × 0.30 m）。
5. **飞坡后侧为竖墙**：lip 高 0.390 m、后侧竖墙到 0.553 m；官方断面 151/203 mm 分段未逐条复刻。
6. **未做**：真机部署、ADB/串口、桌面可视窗口渲染、碰撞穿透动态压测（静态接触参数沿用 `contact_params.json` 实测标定值）。
7. **既有工具备注**：`tools\integrate\compose_field.py` 的静态报告辅助函数读取 `model.geom_xpos`（应为 `data.geom_xpos`），属既有代码问题，本模块未改动；不影响本模块 headless 编译自检。

## 7. 交付清单（绝对路径）

- `D:\robomaster project\train_runs\rmuc_rebuild\modules\trap_road\module_trap_road.py` — 建模模块（`emit(spec)->dict`，梯形台体 / 公路 deck + 6 凸起 / 飞坡 mesh）
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\trap_road\PARAMS_trap_road.json` — 参数来源对照表（official/assumption + 出处）
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\trap_road\selfcheck_trap_road.py` — headless 自检可重跑脚本
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\trap_road\selfcheck_trap_road.json` — 自检结果（`pass = true`）
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\11_trap_road.md` — 本报告
