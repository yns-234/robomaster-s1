# 13 · 战场骨架（围挡 / 灯带 / 灯光 / 启动区涂装占位）

## 1. 思路与范围

本子任务负责战场**静态骨架**：四面黑色钢制围挡、围挡内侧上沿红/蓝灯带、战场氛围灯光，以及启动区的涂装占位说明。

- 坐标系与全体模块一致：原点 = 战场中心，`+x` 指向蓝方、`-x` 为红方，`+y` 为宽边方向，`z` 向上，地面 `z=0`；单位米 / 弧度。
- 战场内部净空：`x ∈ (-14.0, 14.0)`、`y ∈ (-7.5, 7.5)`；围挡与灯条全部位于净空边界外侧或与边界共面，不侵入净空。
- 本模块只写自己的目录 `modules\field_skeleton\` 与本报告；未修改任何既有代码，未打开 MuJoCo 桌面窗口，未做 GPU 渲染（自检为 headless 编译 + AABB 实测）。
- 地面涂装（含启动区框线）由 `modules\ground_paint` 模块以贴图实现，本模块不重复实现。

## 2. 建模说明

### 2.1 四面围挡（4 个静态碰撞 box）

| geom 名 | 位置（中心） | 半尺寸 (x, y, z) | 内表面 |
|---|---|---|---|
| `fence_west`  （-x，红方端） | `(-14.025, 0, 1.20)` | `(0.025, 7.55, 1.20)` | `x_max = -14.0` |
| `fence_east`  （+x，蓝方端） | `(+14.025, 0, 1.20)` | `(0.025, 7.55, 1.20)` | `x_min = +14.0` |
| `fence_south` （-y 长边） | `(0, -7.525, 1.20)` | `(14.05, 0.025, 1.20)` | `y_max = -7.5` |
| `fence_north` （+y 长边） | `(0, +7.525, 1.20)` | `(14.05, 0.025, 1.20)` | `y_min = +7.5` |

- 壁厚 `t = 0.05 m` 向净空**外侧**延伸；端墙 y 向、长边墙 x 向各伸出 `2t` 封死外角，四角在净空外重叠闭合。
- 底部 `z_min = 0`（落地，不悬空），顶部 `z_max = 2.4 m`。
- 接触参数取 `contact_params.json → steel_fence`：`contype=1 conaffinity=1 condim=3`，`friction="0.5 0.005 0.0001"`，`solref="0.008 1"`，`solimp="0.95 0.99 0.001 0.5 2"`，`margin=0`。

### 2.2 灯带（6 个真实碰撞 box，非发光贴图）

- 规格：高 `0.06 m`（竖向 `z ∈ [2.34, 2.40]`），厚 `0.02 m`；径向厚度完全落在围挡壁厚带内，内侧与围挡内表面**共面**——不凸入净空、不留缝隙。
- 布置：
  - 端墙整段：西墙 `lightstrip_west_red`（红）、东墙 `lightstrip_east_blue`（蓝）；
  - 两条长边各沿 `x=0` 分半：`-x` 半红、`+x` 半蓝（`lightstrip_north_red/blue`、`lightstrip_south_red/blue`）。
- 色值取 spec `light_strip.red_rgba = [0.95, 0.35, 0.10, 1.0]`、`blue_rgba = [0.10, 0.75, 0.85, 1.0]`。
- 灯带同为实体碰撞几何：`contype=1 conaffinity=1 margin=0`，接触参数同围挡；与围挡 AABB 相交，自检判定非悬空。

### 2.3 战场灯光（仅 MuJoCo `<light>`，不参与碰撞）

共 3 盏，全部为 `<light/>` 行，不使用发光几何体冒充灯光：

| light 名 | pos | dir | diffuse | 用途 |
|---|---|---|---|---|
| `skeleton_light_main` | `0 0 12` | `0 0 -1` | `0.85 0.85 0.85` | 顶部中性主光 |
| `skeleton_light_red`  | `-12 0 5` | `1 0 -0.4` | `0.55 0.18 0.12` | 红端低色温补光 |
| `skeleton_light_blue` | `12 0 5` | `-1 0 -0.4` | `0.12 0.45 0.55` | 蓝端低色温补光 |

### 2.4 启动区（paint_only：不建几何体）

spec 中 `start_zone_red` / `start_zone_blue` 均为 `"paint_only": true`。本模块 **未 emit 任何启动区 geom / body**；启动区矩形框线与底纹由 `modules\ground_paint` 模块烘焙进地面贴图（`ground_rmuc.png`，挂到 floor plane 的 material）。官方尺寸备查：`4.185 × 3.906 m`（红方中心 `(-12.8, 0)`，蓝方中心 `(12.8, 0)`）。

## 3. 官方数值对照（official / assumption）

| 参数 | 数值 | 来源 | 出处 / 备注 |
|---|---|---|---|
| 战场长边 `len_x` | 28.0 m | official | spec `field.len_x`（RMUC 2025 规则手册） |
| 战场宽边 `wid_y` | 15.0 m | official | spec `field.wid_y` |
| 围挡高度 `fence_h` | 2.4 m | official | 规则手册：黑色钢制围挡上边沿距地面 2.4 m；spec `field.fence_h` |
| 围挡壁厚 `fence_t` | 0.05 m | **assumption** | 手册未给壁厚，按 spec `field.fence_t` 取值，向外延伸不侵净空 |
| 围挡色 `fence_rgba` | `[0.10, 0.10, 0.11, 1.0]` | assumption | 黑色钢材近黑；手册未给表面色值 |
| 灯带红色 | `[0.95, 0.35, 0.10, 1.0]` | assumption | spec `light_strip.red_rgba`，待手册官方色值复核 |
| 灯带蓝色 | `[0.10, 0.75, 0.85, 1.0]` | assumption | spec `light_strip.blue_rgba`，待复核 |
| 灯带高度 | 0.06 m | assumption | spec `light_strip.height`，待复核 |
| 灯带厚度 | 0.02 m | assumption | spec `light_strip.thickness`，嵌于围挡壁厚带内 |
| 灯带布置 | 端墙西红/东蓝；长边各半红蓝 | assumption | 任务约定；现场布置以手册图纸为准 |
| 启动区尺寸 | `4.185 × 3.906 m` | official | spec `modules.start_zone_red/blue.size_xy`；仅记录备查，不走几何体 |
| 围挡摩擦 | `0.5 0.005 0.0001` | assumption | `contact_params.json → steel_fence`（microtest C6 策略） |
| 围挡 solref / solimp | `[0.008, 1.0]` / `[0.95, 0.99, 0.001 0.5 2]` | assumption | 同上，硬接触防嵌入 |
| 接触 margin | 0.0 m | assumption | 同上；margin>0 实测会导致贴墙外推悬空 |
| 灯光位置 / 色温 | 见 2.3 表 | assumption | 氛围布置假设；仅 `<light>`，不参与碰撞 |

## 4. 自检结果（headless，已落盘 JSON）

自检脚本：`tools\field_skeleton\selfcheck.py`；结果：`modules\field_skeleton\selfcheck_field_skeleton.json`。
解释器：`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`（MuJoCo 3.11.0）；全程 headless，未创建桌面窗口。

- **编译**：最小场景（floor plane + 本模块 geoms + lights）`MjModel.from_xml_string` 编译成功，`mj_forward` 通过。
- **geom 数量**：实体 geom 10 个（4 围挡 + 6 灯带），与预期一致。
- **围挡内表面实测**（容差 1e-6 m）：
  - 西墙 `x_max = -14.0000`；东墙 `x_min = +14.0000`；
  - 南墙 `y_max = -7.5000`；北墙 `y_min = +7.5000`。
- **高度 / 落地**：四面围挡 `z_min = 0.0000`、`z_max = 2.4000`；灯带 `z ∈ [2.34, 2.40]`。
- **碰撞属性**：10 个实体 geom 全部 `contype=1`、`conaffinity=1`、`margin=0`。
- **悬空检查**：围挡 `z_min=0` 落地；灯带虽 `z_min=2.34`，但 AABB 与对应围挡相交，判定非悬空。
- **净空检查**：10 个 geom 的 AABB 均未进入开区间 `(-14,14)×(-7.5,7.5)`；与边界共面不算侵入。
- **灯光**：3 行均为 `<light>`，不含 `<geom>` / `<body>`。
- **启动区**：本模块 emit 中含 `start_zone` 的 geom 数量为 0。
- 自检汇总：**58 项检查全部通过（`pass: true`）**。

## 5. 风险与未解决项

1. **壁厚 / 灯带尺寸为 assumption**：手册未给围挡壁厚与灯条截面，现按 spec 的 `0.05 m` / `0.06 × 0.02 m` 取值；若后续官方图纸给出不同壁厚，需同步调整围挡径向位置与灯带嵌合位置。
2. **灯带色值与布置待复核**：红蓝色值、长边红蓝对半的布置为 spec/任务约定，RMUC 现场实际灯带颜色与分段应以规则手册图纸为准。
3. **外角重叠**：四角围挡在净空外 `2t` 范围内相互重叠闭合，不影响内部净空与碰撞语义；后续若做外观精修可切角处理。
4. **未做离屏渲染比对**：本子任务按红线要求未开窗口、未授权渲染；围挡/灯带的视觉效果待 Organizer 串行独占桌面窗口时统一核验。
5. **接触摩擦为工程经验值**：钢板围挡摩擦 `μ=0.5` 无官方手册数值，集成后如做真实材质标定可在 `contact_params.json` 统一更新。

## 6. 交付清单

- `D:\robomaster project\train_runs\rmuc_rebuild\modules\field_skeleton\module_field_skeleton.py` —— `emit(spec) -> {"geoms","bodies","assets","lights"}` 模块实现
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\field_skeleton\PARAMS_field_skeleton.json` —— official/assumption 参数与出处（18 项）
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\field_skeleton\selfcheck_field_skeleton.json` —— headless 自检结果（58 项检查全部通过）
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\field_skeleton\selfcheck.py` —— 自检脚本（编译 / AABB 实测 / 碰撞属性 / 悬空 / 净空 / 灯光 / 启动区）
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\13_field_skeleton.md` —— 本报告
