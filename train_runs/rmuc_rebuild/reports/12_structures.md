# 12 · 静态建筑实体建模（structures）报告

## 1. 思路与边界

- **做法**：按 RMUC 2025 官方图纸尺寸，在 `modules\structures\` 实现 6 类、共 12 个静态场地结构（红/蓝各一）：基地、前哨站、堡垒、雷达基座、飞镖发射站、能量机关。所有实体几何均为真实碰撞体（`contype="1" conaffinity="1"`），可视几何与碰撞几何一致，未使用 `contype=0` 冒充障碍，未做"只画不撞"的幽灵几何。
- **接口**：`module_structures.py` 暴露 `emit(spec) -> {"geoms", "bodies", "assets", "lights"}`，geom 名前缀分别为 `base_` / `outpost_` / `fort_` / `radar_` / `dart_` / `energy_`。
- **硬约束落实**：
  - 接触参数取自 `tools\phys_params\contact_params.json` 的 `building_shell` 表面推荐值（friction 0.5/0.005/0.0001、solref 0.008/1、solimp 0.95/0.99/0.001/0.5/2、margin=0、condim=3）；
  - 高台（雷达 2.50 m 平台）由真实立柱（Ø0.15 m）从地面支撑到平台底面，不悬空；
  - 全部几何落在战场 `x∈[-14,14]`、`y∈[-7.5,7.5]` 内，且不与中央高地（`x∈[-4.465,4.465]`、`y∈[-3.87,3.87]`、`z∈[0,0.40]`）重叠；
  - 未打开任何 MuJoCo 可视窗口，未做 GPU 渲染；自检仅 headless 编译 + 数值 AABB 检查。
- **未改动既有代码**：只新建 `modules\structures\` 与本报告；未修改 `spec\field_spec.json`、既有模块、`tools\` 下既有脚本或任何物理/场景代码。

## 2. 环境探测（实测，非估算）

解释器：`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`

| 库 | 版本 | 状态 |
|---|---|---|
| mujoco | 3.11.0 | 可用（headless `MjModel.from_xml_string` 编译 + `mj_forward`，无窗口） |
| numpy | 随 venv | 可用（AABB 展开计算） |

自检脚本：`modules\structures\run_selfcheck_structures.py`；产物：`modules\structures\selfcheck_structures.json`。

## 3. 建模清单与官方尺寸对照

战场范围 `x∈[-14,14]`、`y∈[-7.5,7.5]`；坐标原点=战场中心，+x=蓝方，-x=红方，z 向上，地面 z=0。各模块中心坐标取自 `spec\field_spec.json`（均为 assumption，手册为半场图纸，待官方图4-5 定位尺寸复核）。

### 3.1 基地（base_red / base_blue）

| 参数 | 取值 | 来源 | 出处 |
|---|---|---|---|
| 顶宽 | 1.090 m | official | 2025 图4-9 顶宽 1090 mm |
| 总长 | 1.611 m | official | 2025 图4-9 总长 1611 mm（侧边 769 mm） |
| 护甲闭合最大高 | 1.181 m | official | 2025 图4-10 闭合最大高 1181 mm |
| 护甲闭合倾角 | 27.5° | official | 2025 图4-10/4-11（展开 90.0°） |
| 装甲板厚 | 0.13 m | official | 2025 图4-9 板厚 130 mm |

**几何实现**：落地底座台座（矩形 footprint 1.611×1.090 m，台座高 0.12 m 为 assumption）+ 四面闭合倾斜护甲板（±y 两块长板、±x 两块端板），板厚 0.13 m，绕水平轴内倾 27.5°，顶高 1.181 m。护甲板为 `box + euler` 真实碰撞体。底座六边形的斜切角在本简化模型中未复刻（footprint 取矩形）。

### 3.2 前哨站（outpost_red / outpost_blue）

| 参数 | 取值 | 来源 | 出处 |
|---|---|---|---|
| 底座直径 | Ø0.553 m | official | 2025 图4-33 Ø553 mm |
| 最大高 | 1.431 m | official | 2025 图4-33 最大高 1431 mm |
| 底板 | 0.650×0.300 m | official | 2025 图4-33 底板 650×300 mm |

**几何实现**：落地矩形底板（0.650×0.300 m，板厚 0.05 m 为 assumption）+ 竖直圆柱主体（半径 0.2765 m），柱顶高 1.431 m。

### 3.3 堡垒（fort_red / fort_blue）

| 参数 | 取值 | 来源 | 出处 |
|---|---|---|---|
| 顶宽 | 1.129 m | official | 2025 图4-24 顶宽 1129 mm |
| 内层宽 | 0.653 m | official | 2025 图4-24 / M26 图4-32 内层宽 653 mm |
| 总高 | 1.956 m | official | 2025 图4-24 总高 1956 mm |
| 上台高 | 1.131 m | official | 2025/M26 上台高 1131 mm |
| 坡角 | 20° | official | 2025/M26 坡角 20° |
| 板厚 | 0.15 m | official | 2025/M26 板厚 150 mm |

**几何实现**：落地底座（沿 x 长 1.20 m 为 assumption，宽 1.129 m，高 0.25 m 为 assumption）+ 两块上部护墙（内面间距 0.653 m，墙高 1.131 m，板厚 0.15 m）+ 两块外侧 20° 斜坡支墙（`box + euler`，从地面撑到护墙底部）。堡垒沿 x 长度手册未给，取 1.20 m。

### 3.4 雷达基座（radar_base_red / radar_base_blue）

| 参数 | 取值 | 来源 | 出处 |
|---|---|---|---|
| 平台尺寸 | 1.20×1.20 m | official | 2025 图4-15 平台 1.200×1.200 m |
| 平台距地 | 2.50 m | official | 2025 §4.2.6 平台距地约 2.5 m |
| 围栏高 | 1.10 m | official | 2025 §4.2.6 周边围栏高 1.1 m |
| 立柱直径 | Ø0.15 m | official | 2025 图4-15 立柱 Ø150 mm |

**几何实现**：单根立柱（半径 0.075 m）从地面直达平台底面（平台板厚 0.08 m 为 assumption）；高台平台 1.20×1.20 m；周边四块围栏板立于平台顶面（板厚 0.04 m 为 assumption，围栏以板栏简化，未做立柱栏杆）。立柱是真实支撑几何，平台不存在悬空。

### 3.5 飞镖发射站（dart_station_red / dart_station_blue）

| 参数 | 取值 | 来源 | 出处 |
|---|---|---|---|
| 滑台平台 | 1.000×0.600 m | official | 2025 图4-13 滑台 1.000×0.600 m |
| 高度 | 1.000 m | official | 2025 图4-13 高 1000 mm |

**几何实现**：落地台座（截面 0.40×0.30 m 为 assumption）+ 滑台平台（1.000×0.600 m，板厚 0.08 m 为 assumption），台面高 1.000 m。

### 3.6 能量机关（energy_mechanism_red / energy_mechanism_blue）

| 参数 | 取值 | 来源 | 出处 |
|---|---|---|---|
| 转盘直径 | Ø1.40 m | official | 2025 §4.3.4 转盘 Ø1.400 m |
| 总高 | 2.30 m | official | 2025 §4.3.4 机关高 2.300 m |
| 底座高 | 0.30 m | official | 2025 §4.3.4 底座高 300 mm |

**几何实现**：落地底座圆柱（Ø1.40 m，高 0.30 m）+ 立柱（半径 0.15 m 为 assumption）+ 顶部转盘圆柱（Ø1.40 m，厚 0.10 m 为 assumption）。72° 分度与 5 条机械臂的可动靶板本版本未建模（静态障碍简化）。

## 4. 接触物理参数（来自 contact_params.json）

全部 46 个实体 geom 统一采用 `building_shell` 表面推荐值：

| 项 | 值 |
|---|---|
| contype / conaffinity | 1 / 1 |
| condim | 3 |
| friction | 0.5 0.005 0.0001 |
| solref | 0.008 1 |
| solimp | 0.95 0.99 0.001 0.5 2 |
| margin | 0.0 |

## 5. Assumption 清单（手册未给数值，详见 `PARAMS_structures.json`）

| # | 参数 | 取值 | 理由 |
|---|---|---|---|
| A1 | 各模块全场中心坐标 | 见 spec | 手册为半场图纸，按 180° 旋转对称与相对位置估算，待图4-5 复核 |
| A2 | 基地台座高 | 0.12 m | 手册未给，作为护甲安放基座 |
| A3 | 前哨站底板厚 | 0.05 m | 手册未给 |
| A4 | 堡垒底座高 / 沿 x 长度 | 0.25 m / 1.20 m | 手册未给，按参考图比例取值 |
| A5 | 雷达平台板厚 / 围栏板厚 | 0.08 m / 0.04 m | 手册未给；围栏以四块板栏简化 |
| A6 | 飞镖站台座截面 / 滑台板厚 | 0.40×0.30 m / 0.08 m | 手册未给 |
| A7 | 能量机关立柱半径 / 转盘厚 | 0.15 m / 0.10 m | 手册未给 |
| A8 | 建筑配色 | 红 (0.72,0.24,0.20) / 蓝 (0.22,0.36,0.74) | 手册未给 RGB，仅可视区分，不影响碰撞 |
| A9 | 基地 footprint 矩形化 | 六边形斜切角未复刻 | 图纸为六边形，简化为矩形底座 |
| A10 | 堡垒外墙斜坡支墙形态 | 倾斜板 box | 图纸断面为坡角 20° 外墙，本版本以单块斜板简化 |

## 6. Headless 自检结果（`selfcheck_structures.json`，真实运行落盘）

| 检查项 | 结果 |
|---|---|
| 编译成功（`MjModel.from_xml_string` + `mj_forward`） | pass |
| geom 总数 | 46（基地 10 / 前哨站 4 / 堡垒 10 / 雷达 12 / 飞镖 4 / 能量 6） |
| 重名 geom | 无 |
| 碰撞属性（contype/conaffinity ≥ 1） | 全部通过，无幽灵障碍 |
| 接触参数（friction/solref/solimp/margin） | 全部与 building_shell 推荐值一致，margin=0 |
| 悬空检查 | 无悬空（高台由立柱落地，台座/平台/围栏相互贴合） |
| 战场范围 | 全部 AABB 落在 x∈[-14,14]、y∈[-7.5,7.5] |
| 中央高地重叠 | 无重叠 |
| 总判定 | **pass = true** |

自检 AABB 计算：box 按世界旋转矩阵展开半尺寸，cylinder 按半径/半高；悬空判定为 `z_min ≤ 1e-6` 或与另一静态 geom 的 AABB 相交/贴合。

## 7. 风险与未解决项

1. **外形简化度**：基地六边形切角、堡垒外墙断面、能量机关机械臂靶板、雷达围栏立柱栏杆等细节未复刻；当前几何为"真实尺寸的静态碰撞包络"，可视外形与官方实物有差距，后续可按图纸用闭合 mesh 细化。
2. **坐标定位待复核**：所有中心坐标为 assumption，落地前须以官方图4-5 定位尺寸图复核；本版本已确保当前坐标下不越界、不压中央高地。
3. **形态假设**：基地护甲内倾方向、堡垒斜坡支墙的上下衔接为简化建模，未对照实物照片校核；集成可视检查阶段需在 Organizer 独占的桌面窗口中复核外形。
4. **既有工具观察记录（未改动）**：`tools\integrate\compose_field.py` 在本环境 mujoco 3.11 下读取 `model.geom_xpos`（应为 `data.geom_xpos`）会在其 `static_report` 阶段抛 `AttributeError`；该脚本为 Organizer 既有代码，本任务未修改。本模块自身的 headless 编译与 AABB 自检已独立通过。
5. **未做离屏渲染**：按本任务约束未调用 `mujoco.Renderer`；几何正确性以数值 AABB 与编译结果为准。

## 8. 交付清单（绝对路径）

| 路径 | 类型 | 说明 |
|---|---|---|
| `D:\robomaster project\train_runs\rmuc_rebuild\modules\structures\module_structures.py` | 建模模块 | `emit(spec)` 标准接口，46 个静态实体 geom |
| `D:\robomaster project\train_runs\rmuc_rebuild\modules\structures\PARAMS_structures.json` | 参数台账 | 每个数值的 official/assumption、单位与出处 |
| `D:\robomaster project\train_runs\rmuc_rebuild\modules\structures\selfcheck_structures.json` | 自检产物 | 编译、geom 清单与世界 AABB、悬空、contype、越界、高地不重叠检查结果 |
| `D:\robomaster project\train_runs\rmuc_rebuild\modules\structures\run_selfcheck_structures.py` | 自检脚本 | headless 编译 + 数值 AABB 检查，可重复运行 |
| `D:\robomaster project\train_runs\rmuc_rebuild\reports\12_structures.md` | 本报告 | 建模说明、官方数值对照、assumption、风险、交付清单 |

### 未改动项

- 未修改 `spec\field_spec.json`、既有模块、`tools\` 下既有脚本及任何物理/场景代码；
- 未删除、移动、覆盖项目文件夹之外的任何既有文件；
- 未运行 PowerShell 截图脚本，未打开 MuJoCo 或任何桌面可视化窗口。
