# 04 · 参数化地面涂装（ground_paint）报告

## 1. 思路与边界

- **做法**：把 RMUC 战场的红蓝分区、白色标线、引导线、启动区框等地面图案烘焙成一张整幅 2D 贴图（PNG），挂到 floor plane 的 `material` 上。
- **硬约束落实**：本模块 **不 emit 任何地面几何**（无 `geom` / `body`，无 `contype=0` 的色块 geom），地面碰撞仍是单一 plane；只产出 `<texture>` / `<material>` 资产行与贴图文件。
- **未改动既有代码**：只新建 `modules\ground_paint\`、`tools\ground_paint\` 与本报告；未修改 `spec\field_spec.json` 或任何既有建模/物理脚本。
- **无桌面窗口**：所有验证在 headless 环境完成；离屏渲染使用 `mujoco.Renderer`（EGL/离屏上下文），未创建 MuJoCo 可视窗口。

## 2. 环境探测（实测，非估算）

解释器：`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`

| 库 | 版本 | 状态 |
|---|---|---|
| Python | 3.12.16 (MSC v.1944, 64 bit) | 可用 |
| numpy | 2.5.5 | 可用 |
| mujoco | 3.11.0 | 可用 |
| PIL | 13.0.0 | 可用（贴图绘制与落盘走 PIL；numpy 做像素反查自检） |
| headless `mujoco.Renderer` | — | 可用，离屏渲染成功，无桌面窗口 |

## 3. 图案清单（世界坐标，原点=战场中心，单位米）

战场范围：`x ∈ [-14, 14]`，`y ∈ [-7.5, 7.5]`。颜色为 0~1 RGB；`source` 除特别注明外均为 **assumption**（spec 为 PROVISIONAL，待规则手册 official 值覆盖）。

| # | 图元 | 世界范围 / 端点 | 颜色 | 线宽 / 透明度 | 来源 |
|---|---|---|---|---|---|
| 1 | `red_half` 红方半场底纹 | x [-14, 0]，y [-7.5, 7.5] | 红 (0.80, 0.16, 0.16) | α=0.18 | assumption |
| 2 | `blue_half` 蓝方半场底纹 | x [0, 14]，y [-7.5, 7.5] | 蓝 (0.12, 0.32, 0.80) | α=0.18 | assumption |
| 3 | `base_red` 基地加强底纹 | 中心 [-12.6, 0]，尺寸 1.09×0.779 → x [-13.145, -12.055]，y [-0.3895, 0.3895] | 红 | α=0.35 | assumption（位置/尺寸来自 provisional spec） |
| 4 | `base_blue` 基地加强底纹 | 中心 [12.6, 0]，尺寸 1.09×0.779 → x [12.055, 13.145]，y [-0.3895, 0.3895] | 蓝 | α=0.35 | assumption（位置/尺寸来自 provisional spec） |
| 5 | `perimeter` 外围白色边界线 | x [-14, 14]，y [-7.5, 7.5] 矩形框 | 白 (0.95, 0.95, 0.95) | 线宽 0.15 m | assumption |
| 6 | `center_line` 中线 | (0, -7.5) → (0, 7.5) | 白 | 线宽 0.10 m | assumption |
| 7 | `start_zone_red` 红方启动区框 | 中心 [-12, -4]，尺寸 2×2 → x [-13, -11]，y [-5, -3] | 白 | 线宽 0.12 m | assumption（位置/尺寸来自 provisional spec） |
| 8 | `start_zone_blue` 蓝方启动区框 | 中心 [12, 4]，尺寸 2×2 → x [11, 13]，y [3, 5] | 白 | 线宽 0.12 m | assumption（位置/尺寸来自 provisional spec） |
| 9 | `task_line` 任务引导线 | (-6, 0) → (6, 0) | 黄 (0.95, 0.80, 0.10) | 线宽 0.15 m | assumption（端点来自 provisional spec `task`） |
| 10 | 地面底色 | 整幅战场 | 浅灰 (0.74, 0.77, 0.80) | 不透明 | assumption（来自 provisional spec `field.floor_rgba`） |

> 说明：红蓝半场关于 x=0 对称（红 -x / 蓝 +x）；启动区为对角对称（红左下、蓝右上），与 provisional spec 一致。

## 4. 像素 ↔ 米映射

贴图默认 `px_per_m = 128`，尺寸 `28×128 = 3584` px（宽）× `15×128 = 1920` px（高）。PNG 左上角为 `px=0, py=0`，**py 增大方向对应世界 -y**。

- 世界 → 像素：
  `px = (x + len_x/2) · px_per_m`；`py = (wid_y/2 - y) · px_per_m`
- 像素 → 世界（`build_texture` 返回的 `mapping` 字段）：
  **`x_m = (px - w/2)/px_per_m, y_m = (h/2 - py)/px_per_m`**

模块内 `world_to_pixel` / `pixel_to_world` 为上述换算的可调用实现。

## 5. 模块接口（`module_ground_paint.py`）

| 函数 | 签名 | 作用 |
|---|---|---|
| `paint_spec` | `(spec: dict) -> dict` | 把 spec 中的分区/标线/启动区/任务线整理成图元列表（含 `source`、`note`），官方数值到位后只改 spec 即可重跑 |
| `build_texture` | `(spec: dict, out_png: str, px_per_m: int = 128) -> dict` | 生成整幅贴图 PNG；返回 `{"png", "px_per_m", "size_px", "mapping"}` |
| `emit_assets` | `(spec: dict, png_path: str \| None = None) -> list[str]` | 返回 `<asset>` 下的 `<texture/>` 与 `<material/>` XML 行；**不含任何 geom/body**；`png_path` 缺省取模块目录 `ground_rmuc.png` |
| `emit` | `(spec: dict) -> dict` | 标准模块接口，返回 `{"geoms": [], "bodies": [], "assets": [], "lights": []}`；本模块为纯贴图，无实体几何，资产由 `emit_assets` 钩子提供（避免集成方重复登记同名 texture/material 触发 “repeated name” 编译错误） |

`emit_assets` 实际输出（本机绝对路径版本）：

```xml
<texture name="rmuc_floor_tex" type="2d" file="D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\ground_rmuc.png"/>
<material name="rmuc_floor_mat" texture="rmuc_floor_tex" texrepeat="1 1" reflectance="0.0"/>
```

## 6. 集成方式（供 Organizer 串行接入）

地面仍为单一 plane，仅把贴图 material 挂上去：

```xml
<asset>
  <texture name="rmuc_floor_tex" type="2d" file="modules/ground_paint/ground_rmuc.png"/>
  <material name="rmuc_floor_mat" texture="rmuc_floor_tex" texrepeat="1 1" reflectance="0.0"/>
</asset>
<worldbody>
  <!-- 单一地面 plane；size 为半宽半长：14 × 7.5 对应 28 m × 15 m -->
  <geom name="floor_plane" type="plane" size="14 7.5 0.01"
        material="rmuc_floor_mat"
        contype="1" conaffinity="1" friction="0.9 0.005 0.0001"/>
</worldbody>
```

集成注意：
- plane 半尺寸必须为 `14 × 7.5`，`texrepeat="1 1"`，贴图才 1:1 铺满整幅战场（已在离屏俯视渲染中验证对齐）。
- `<texture file=...>` 路径相对编译后 XML 解析；建议接入时改成与模型 XML 同级的相对路径，或沿用绝对路径。
- 本模块**不提供**地面 geom；plane 实体由集成方按既有地面模块/契约添加，碰撞属性沿用契约安全默认值。

## 7. 自检结果（`selfcheck_ground_paint.json`，`pass = true`）

像素反查（源贴图，0~255 RGB）：

| 检查点 | 世界坐标 | 实测 RGB | 判定 |
|---|---|---|---|
| 贴图尺寸 | — | 3584 × 1920 | 通过 |
| 长宽比 | — | 1.8667（=28/15） | 通过 |
| 红方半场偏红 | (-7, 0) | (192, 168, 175)，R > B | 通过 |
| 蓝方半场偏蓝 | (7, 0) | (160, 175, 204)，B > R | 通过 |
| 镜像对称 | (-7, 3) / (7, 3) | 红侧 R>B，蓝侧 B>R | 通过 |
| 中线白色 | (0, 3) | (242, 242, 242) | 通过 |
| 任务线黄色 | (3, 0) | (242, 204, 26) | 通过 |
| 外围白线 | (13.9, 7.4) | (242, 242, 242) | 通过 |
| 红启动区框边 | (-12, -3) | (242, 242, 242) | 通过 |
| 未 emit 几何 | — | 资产行无 `<geom`/`<body` | 通过 |
| `emit` 空几何 | — | `geoms/bodies/lights` 均为 `[]` | 通过 |
| `emit_assets` 默认路径 | — | 单参调用默认指向模块目录 `ground_rmuc.png` | 通过 |

离屏俯视验证（headless `mujoco.Renderer`，640×360，无桌面窗口）：

- 渲染图：`tools\ground_paint\render_topdown.png`
- 左半幅（-x）均值 (74.3, 65.4, 67.6)，R > B（偏红）；右半幅（+x）均值 (62.5, 67.9, 78.3)，B > R（偏蓝），判定通过。
- 俯视可见：外围白框、白色中线、黄色任务线、红/蓝启动区框与基地底纹位置正确；贴图 1:1 铺满 plane，无拉伸/翻转。
- 备注：渲染画面整体偏暗是场景头光着色所致，不代表贴图本身偏暗（源贴图像素自检为亮色）。

## 8. 2025 合并版重跑（RMUC 2025 V2.1.0，最新一轮）

### 8.1 背景与适配

spec 已由 PROVISIONAL 换成 **RMUC 2025 合并版**（`spec/field_spec.json`，来源对照见 `spec/field_spec_sources.json`）。复用同一模块重跑贴图与自检，未改既有代码。结构适配点：

- 模块键名改为 `base_red/blue`、`outpost_red/blue`、`fort_red/blue`、`trap_high_red/blue`、`radar_base_red/blue`、`dart_station_red/blue`、`energy_mechanism_red/blue`、`road_zone`、`fly_ramp`、`central_high`、`resource_island`。
- `paint_spec` 读取不到必要键时**不抛异常**，记入返回值 `skipped` 并跳过；`sentry_rail`（`enabled=false`）按要求不画。
- 占地尺寸按 `size_xy → platform_xy → base_plate → slide_xy → top_width → diameter` 顺序回退读取。
- 启动区 `paint_only: true`：只画白色描边框，不画实体几何；官方尺寸 4.185×3.906 m，中心 (∓12.8, 0)。
- 任务线改为 `task.candidate_lines`（3 条候选线），以黄色细线绘制；最终任务线由 Organizer 集成时确定。

### 8.2 图案清单（中心坐标均为 assumption；尺寸来源见列）

| 图案 | 中心 (m) | 占地尺寸 (m) | 尺寸来源 | 画法 / 颜色 |
|---|---|---|---|---|
| `red_half` 红方半场 | — | x [-14, 0]，y [-7.5, 7.5] | assumption | 红淡底纹 α0.18 |
| `blue_half` 蓝方半场 | — | x [0, 14]，y [-7.5, 7.5] | assumption | 蓝淡底纹 α0.18 |
| `central_high` 中央高地 | (0, 0) | 8.93 × 7.74 | **official**（2025 图4-29） | 中立灰描边 + 淡填充 |
| `trap_high_red` 红梯形高地 | (-9.5, 5.0) | 5.201 × 2.500 | **official**（2025 图4-25） | 红描边 + 淡填充 |
| `trap_high_blue` 蓝梯形高地 | (9.5, -5.0) | 5.201 × 2.500 | **official**（2025 图4-25） | 蓝描边 + 淡填充 |
| `base_red` 红基地 | (-12.8, 0.0) | 1.090 × 1.611 | **official**（2025 图4-9） | 红描边 + 淡填充 |
| `base_blue` 蓝基地 | (12.8, 0.0) | 1.090 × 1.611 | **official**（2025 图4-9） | 蓝描边 + 淡填充 |
| `outpost_red` 红前哨站 | (-8.0, -3.0) | 底板 0.650 × 0.300 | assumption（高度 1.431 m official，2025 图4-33） | 红描边 + 淡填充 |
| `outpost_blue` 蓝前哨站 | (8.0, 3.0) | 底板 0.650 × 0.300 | assumption（高度 official） | 蓝描边 + 淡填充 |
| `fort_red` 红堡垒 | (-8.0, 3.0) | 上台宽 1.129 方形占位 | assumption（高度 1.956 m official，2025 图4-24） | 红描边 + 淡填充 |
| `fort_blue` 蓝堡垒 | (8.0, -3.0) | 上台宽 1.129 方形占位 | assumption（高度 official） | 蓝描边 + 淡填充 |
| `resource_island` 资源岛 | (0, 0) | 2.775 × 0.800 | **official**（2025 图4-31） | 中立灰描边 + 淡填充 |
| `radar_base_red` 红雷达基座 | (-13.3, 6.4) | 平台 1.20 × 1.20 | assumption | 红描边 + 淡填充 |
| `radar_base_blue` 蓝雷达基座 | (13.3, -6.4) | 平台 1.20 × 1.20 | assumption | 蓝描边 + 淡填充 |
| `dart_station_red` 红飞镖站 | (-13.4, -6.5) | 滑道 1.000 × 0.600 | assumption（高度 1.000 m official，2025 图4-13） | 红描边 + 淡填充 |
| `dart_station_blue` 蓝飞镖站 | (13.4, 6.5) | 滑道 1.000 × 0.600 | assumption（高度 official） | 蓝描边 + 淡填充 |
| `road_zone` 公路区 | (0, -5.685) | 10.125 × 3.630 | 长 **official**（2025 图4-35）；宽官方 4.125 m，受不重叠限制取 3.63 m（待复核） | 中立灰描边 + 淡填充 |
| `fly_ramp` 飞坡 | (0, 5.7) | 1.143 × 1.145 | **official**（2025/2026 图4-37） | 中立灰描边 + 淡填充 |
| `energy_mechanism_red` 红能量机构 | (-11.0, -5.0) | 直径 1.40 方形占位 | assumption | 红描边 + 淡填充 |
| `energy_mechanism_blue` 蓝能量机构 | (11.0, 5.0) | 直径 1.40 方形占位 | assumption | 蓝描边 + 淡填充 |
| `start_zone_red` 红启动区 | (-12.8, 0.0) | 4.185 × 3.906 | **official**（2025/2026 图4-8） | 白色描边框（paint_only） |
| `start_zone_blue` 蓝启动区 | (12.8, 0.0) | 4.185 × 3.906 | **official**（2025/2026 图4-8） | 白色描边框（paint_only） |
| `perimeter` 外围边线 | — | 全场矩形 | assumption | 白，线宽 0.15 m |
| `center_line` 中线 | — | x = 0 | assumption | 白，线宽 0.10 m |
| `tunnel_y_pos` 候选线 | y = 2.2，x [-9, 9] | — | assumption | 黄细线 |
| `tunnel_y_neg` 候选线 | y = -2.2，x [-9, 9] | — | assumption | 黄细线 |
| `red_open` 候选线 | y = -1.0，x [-13, -5] | — | assumption | 黄细线 |
| `sentry_rail` 哨兵轨道 | — | — | **skipped**（`enabled=false`，手册无实体轨道） | 不画 |

### 8.3 official / assumption 汇总

- **official 占地尺寸**：中央高地、两侧梯形高地、两侧基地、资源岛、公路区长向、飞坡、两侧启动区（具体图号见 8.2 表与 `PARAMS_ground_paint.json`）。
- **assumption**：所有模块**中心坐标**（手册为半场图纸，全场定位待图4-5 复核）；前哨站/堡垒/雷达/飞镖站/能量机构的占地外形；全部分区与标线颜色；所有线宽；3 条候选任务线；公路区受限宽度 3.63 m。
- 战场总长 28 m、总宽 15 m 为 **official**（2025 §4.1）。

### 8.4 本轮自检结果

- 13 项像素/接口自检全部 `pass`：尺寸 3584×1920、比例 28/15、红蓝半场偏色、镜像对称、中线白、候选线黄、外围线白、红蓝启动区框白、未 emit 几何、`emit` 空几何、默认贴图路径正确。
- 离屏 headless `mujoco.Renderer` 640×360 俯视渲染成功（无桌面窗口）：左半幅偏红、右半幅偏蓝，贴图 1:1 铺满 plane；渲染图 `tools\ground_paint\render_topdown.png`。
- `skipped` 仅 `sentry_rail`；图元清单与跳过原因写入 `selfcheck_ground_paint.json`。

## 9. 风险与未解决问题

1. **数值均为 assumption**：分区边界、色值、线宽、启动区/基地位置来自 PROVISIONAL spec 或任务默认值；规则手册 official 数值到位后，改 spec 后重跑 `build_texture` 即可出新贴图，无需改绘图代码。
2. **官方场地标识未全覆盖**：2025 轮已绘制半场底纹、各设施/高地占地描边与填充、外围线、中线、启动区框、候选任务线；官方图纸上的符号标点、营区编号、方向箭头、圆形设施的圆形轮廓等待补充图元后加入 `paint_spec`。
3. **贴图对齐依赖 plane 尺寸与 texrepeat**：若集成时 plane 尺寸或 `texrepeat` 改动，需重新跑离屏俯视核对对齐。
4. **分辨率与显存**：当前 128 px/m（3584×1920，PNG 约 25 KB）；8 GB 单卡下余量可控，若显存紧张可把 `px_per_m` 降到 96。
5. **相机姿态经验（不影响集成）**：本机 MuJoCo 3.11 下，带 `euler`/`zaxis` 的自定义相机在离屏时渲染黑屏；俯视验证采用裸 `pos` + 身份姿态相机。集成阶段的场景相机由 Organizer 负责，本模块不涉及。
6. **未做**：真机部署、ADB/串口、任何官方规则手册数值核对（按契约后置）。
7. **启动区越界裁剪**：启动区长 4.185 m、中心 x=∓12.8，红方西侧 x≈-14.89 m 越出围挡 x=-14，贴图按战场边界裁剪；最终定位以手册图4-5 为准。
8. **候选任务线非最终**：3 条黄色线为 provisional candidate，最终任务线由 Organizer 集成时确定；公路区宽 3.63 m 为受限取值（官方 4.125 m），待图4-5 复核。

## 10. 交付清单（绝对路径）

- `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\module_ground_paint.py` — 模块代码（`paint_spec` / `build_texture` / `emit_assets` / `emit`）
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\ground_rmuc.png` — 整幅战场贴图（3584×1920）
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\selfcheck_ground_paint.json` — 自检结果（`pass = true`）
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\PARAMS_ground_paint.json` — 参数来源对照表（official/assumption）
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\ground_paint\selfcheck.py` — 自检/贴图生成可重跑脚本
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\ground_paint\probe_env.py` — 环境库探测脚本（记录用）
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\ground_paint\render_topdown.png` — 离屏俯视验证渲染图
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\04_ground_paint.md` — 本报告
