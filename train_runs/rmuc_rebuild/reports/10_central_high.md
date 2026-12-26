# 10 · 中央高地 + 高地隧道 + 大资源岛 建模报告

- 子任务：按 RMUC 2025 官方尺寸精细建模 `central_high`（平台/坡道/高地隧道）与 `resource_island`（大资源岛，坐落在中央高地平台顶面）。
- 执行日期：2026-12-22（CST, UTC+8）
- 目标赛季：RMUC 2025（规则手册 V2.1.0）；2026 已取消高地隧道与大小资源岛，本场地不采用。
- 执行方式：headless 编译 + 数值自检；**未打开任何 MuJoCo 桌面可视化窗口**，未做离屏渲染（本任务未授权），未安装新软件包。

## 1. 建模思路

1. 先读 `CONTRACT.md`、`spec/field_spec.json`、`spec/field_spec_sources.json`、`reports/01_rules_params.md`、`tools/phys_params/contact_params.json`，确认接口（`emit(spec)->{geoms,bodies,assets,lights}`）、坐标约定、接触参数红线（margin=0、contype=1/conaffinity=1、可视=碰撞）。
2. 从 spec 读取官方尺寸，派生几何分段（墙厚/板厚/坡道板厚等 assumption 量），把平台、隧道、坡道、资源岛拆成互不重叠（仅贴合）的真实碰撞 box。
3. 接触参数按 `contact_params.json` 标定策略分配：平台甲板 `high_ground`、坡道 `ramp_surface`、隧道墙/顶板/资源岛 `building_shell`；全部 `condim=3`、`margin=0`。
4. headless 自检：最小场景（floor + 本模块 geoms）编译、AABB、悬空、碰撞属性、战场范围、自有 geom 穿透、隧道净空探测盒实测，结果落盘 `selfcheck_central_high.json`。
5. 接入 `tools/integrate/compose_field.py` 做整体编译核验（83 geom，本模块 16 geom，无重名）。

## 2. 几何分解（16 个静态实体 geom）

平台 footprint：x ∈ [-4.465, 4.465]（长 8.930 m），y ∈ [-3.870, 3.870]（宽 7.740 m），甲板顶面 z = 0.400 m。

| 部件 | geom 名 | 尺寸 (m) | 位置/姿态 | 表面策略 |
|---|---|---|---|---|
| 中央条带甲板 | `central_deck_center` | 8.930 × 2.500 × 0.400 | y ∈ [-1.250, 1.250]，z ∈ [0, 0.400] | high_ground |
| +y 外侧条带甲板 | `central_deck_outer_pos` | 8.930 × 0.720 × 0.400 | y ∈ [3.150, 3.870]，z ∈ [0, 0.400] | high_ground |
| −y 外侧条带甲板 | `central_deck_outer_neg` | 8.930 × 0.720 × 0.400 | y ∈ [-3.870, -3.150]，z ∈ [0, 0.400] | high_ground |
| +y 隧道内侧墙 | `central_tunnel_pos_wall_inner` | 8.930 × 0.150 × 1.079 | y ∈ [1.250, 1.400]，z ∈ [0, 1.079] | building_shell |
| +y 隧道外侧墙 | `central_tunnel_pos_wall_outer` | 8.930 × 0.150 × 1.079 | y ∈ [3.000, 3.150]，z ∈ [0, 1.079] | building_shell |
| +y 隧道顶板 | `central_tunnel_pos_roof` | 8.930 × 1.900 × 0.150 | y ∈ [1.250, 3.150]，z ∈ [1.079, 1.229] | building_shell |
| −y 隧道内侧墙 | `central_tunnel_neg_wall_inner` | 8.930 × 0.150 × 1.079 | y ∈ [-1.400, -1.250]，z ∈ [0, 1.079] | building_shell |
| −y 隧道外侧墙 | `central_tunnel_neg_wall_outer` | 8.930 × 0.150 × 1.079 | y ∈ [-3.150, -3.000]，z ∈ [0, 1.079] | building_shell |
| −y 隧道顶板 | `central_tunnel_neg_roof` | 8.930 × 1.900 × 0.150 | y ∈ [-3.150, -1.250]，z ∈ [1.079, 1.229] | building_shell |
| +y 坡道 | `central_ramp_pos` | 宽 1.600 × 斜面长 2.195 × 厚 0.080 | 坡顶 y=3.870/z=0.400，坡底 y≈6.028/z=0；euler 绕 x −10.5° | ramp_surface |
| −y 坡道 | `central_ramp_neg` | 宽 1.600 × 斜面长 2.195 × 厚 0.080 | 坡顶 y=-3.870/z=0.400，坡底 y≈-6.028/z=0；euler 绕 x +10.5° | ramp_surface |
| 资源岛主体 | `resisland_body` | 2.775 × 0.800 × 0.530 | 中心 (0,0)，z ∈ [0.400, 0.930] | building_shell |
| 矿石槽长沿 ×2 | `resisland_slot_side_pos/neg` | 0.640 × 0.030 × 0.080 | 槽 y=±0.110，z ∈ [0.930, 1.010] | building_shell |
| 矿石槽短沿 ×2 | `resisland_slot_end_pos/neg` | 0.030 × 0.220 × 0.080 | 槽 x=±0.320，z ∈ [0.930, 1.010] | building_shell |

- 隧道走廊（每条）：净宽 1.600 m（y 向 [1.400, 3.000] / [-3.000, -1.400]），净高 1.079 m（z 向 [0, 1.079]），沿 x 贯通平台全长。
- 坡道派生量：坡角 10.5°，高差 0.400 m → 水平投影 2.158 m，斜面长 2.195 m；坡底 y≈±6.028 m，在战场 y ∈ [-7.5, 7.5] 内。
- 资源岛底座落在甲板顶面 z=0.400 上；矿石槽底即资源岛顶面，沿口为 4 道薄壁（真实碰撞实体）。

## 3. 官方数值对照（official / assumption）

完整逐项出处见 `modules/central_high/PARAMS_central_high.json`。摘要：

| 参数 | 取值 | 来源 | 出处 |
|---|---|---|---|
| 平台长 × 宽 | 8.930 × 7.740 m | official | 2025 图4-29（2026 为 9.939 × 7.700，不采用） |
| 平台高度 | 0.400 m | official | 2025 图4-29 断面 350–400 mm，取 400 mm |
| 隧道净宽 | 1.600 m | official | 2025 图4-29 高地隧道宽 1600 mm |
| 隧道净高 | 1.079 m | official | 2025 图4-29 高地隧道高 1079 mm |
| 资源岛底座 | 2.775 × 0.800 m | official | 2025 图4-31（内部 2.060 m） |
| 资源岛高度 | 0.530 m | official | 2025 图4-31 分段 530/290/300/350/250 mm，取最大 530 mm |
| 矿石槽 | 0.640 × 0.220 m | official | 2025 图4-31 大资源岛矿石槽 640×220 mm（108° 夹角） |
| 坡角 | 10.5° | assumption | spec 合并值；手册断面坡角未在 JSON 逐条复刻，待图4-29 复核 |
| 坡道宽 1.600 m、两侧布置 | 1.600 m | assumption | 手册未给坡道逐段尺寸，按隧道净宽/平台比例取 |
| 隧道中心 y=±2.200 m | ±2.200 m | assumption | 手册未给全场定位，按平台半宽与走廊净宽居中布置 |
| 隧道墙厚/顶板厚 | 0.150 m | assumption | 手册未给，工程经验取值；不影响净宽/净高 |
| 坡道板厚 0.080 m | 0.080 m | assumption | 手册未给 |
| 矿石槽沿口高 0.080 m / 壁厚 0.030 m | — | assumption | 手册未给 |
| 资源岛中心 (0,0)、底座 z=0.400 | — | assumption | 位于平台上；全场定位按对称约定 |

## 4. 官方数值冲突与取舍（重点）

### 4.1 冲突

官方手册同时给出：平台高 **0.400 m**、隧道净高 **1.079 m**。0.40 m 高的平台块体底下不可能放下 1.079 m 高的隧道——两者不可能是“同一混凝土块上的上下叠层”。

### 4.2 手册解析尝试（如实记录）

- 按任务要求尝试解析 `docs/RMUC2025_rule_manual_V2.1.0.pdf`：检测到 `/Encrypt`（Standard/AESV2），过滤器含 DCTDecode/FlateDecode/Standard；363 个流中无可直接 zlib 解压的文本流。
- 环境未安装 pypdf/PyPDF2/pdfminer/PyMuPDF/pdfplumber，按红线不安装新包；`reports/01_rules_params.md` 第 6 节已记录此前 AESV2 解密与图片流提取均未通过校验。图 4-29 断面本次未能读取。

### 4.3 取舍（标 assumption）

- **隧道按地面层真实贯通走廊建模**：走廊底面即战场地面 z=0，顶板下沿 z=1.079 m；两道侧墙从地面 z=0 砌到顶板下沿，顶板由这两道墙**真实支撑**（无悬空板，自检无悬空 geom）。
- **0.400 m 平台甲板**只铺在走廊外侧条带与中央条带上（顶面 z=0.400）；资源岛落在中央条带甲板顶面。走廊正上方的高架层由隧道顶板承担，不再叠一块 0.40 m 甲板，以免封死空腔。
- 隧道始终是**真实几何空腔**（侧墙 + 顶板围出的可通行空间），未用 `contype=0`、未用贴图/“看起来像洞”的方式冒充。
- 该层高关系判断为 **assumption**：待官方图 4-29 断面图可解析后复核；若真实断面是“高架桥面 + 桥下净空”，本模型与之一致；若为其它结构（如隧道侧壁随甲板加高），需按断面调整墙高/顶板标高。

## 5. 自检结果（headless，落盘 `selfcheck_central_high.json`）

| 检查项 | 结果 |
|---|---|
| 编译（`MjModel.from_xml_string`） | 通过（16 geom，无报错） |
| 悬空检查 | 无悬空 geom（平台/墙/坡道落地或与相邻静态 geom 贴合；资源岛贴合甲板顶面） |
| 碰撞属性 | 全部 `contype=1 conaffinity=1`；无非碰撞幽灵障碍；`margin=0` |
| 战场范围 | 全部 AABB 落在 x∈[-14,14]、y∈[-7.5,7.5] 内 |
| 自有 geom 穿透 | 无穿透对（仅贴合） |
| 隧道净空实测 | 探测盒 0.30(x) × 0.24(y) × 0.30(z) m（S1 车宽 0.24、高约 0.30 包络），放入每条隧道中心沿 x 扫描 15 个样本 |

隧道净空实测（两条对称）：

| 隧道 | 中心 y | 最近障碍间隙（侧壁） | 顶板间隙 | 沿 x 可通行范围 | 结论 |
|---|---|---|---|---|---|
| +y 隧道 | +2.200 m | 0.680 m | 0.779 m | [-4.465, 4.465] m | 通过，探测盒无重叠/无接触 |
| −y 隧道 | -2.200 m | 0.680 m | 0.779 m | [-4.465, 4.465] m | 通过，探测盒无重叠/无接触 |

- 侧壁间隙 = 走廊半宽 0.800 − 探测盒半宽 0.120 = 0.680 m；顶板间隙 = 净高 1.079 − 探测盒高 0.300 = 0.779 m，与几何一致。
- 探测盒在平台全长 x 范围内均可通行；隧道两端 x=±4.465 为平台开口端面。
- 净空判定采用解析 AABB 盒间间隙/穿透计算（本模块隧道内障碍均为轴向 box；旋转坡道位于隧道外 y 范围，不参与隧道净空判定）。`mj_geomDistance` 在本 MuJoCo 3.11.0 构建下对 box-box 返回值不可靠（见自检脚本注释），未作为判定依据。

## 6. 风险与未决项

1. **断面图未复核**：平台/隧道层高关系为 assumption；图 4-29 可解析后需核对隧道净空、墙高与顶板标高。
2. **坡道逐段尺寸**：坡角 10.5°、坡道宽 1.600 m 为 assumption；真实坡道数量/宽度/衔接位置以手册断面为准。
3. **隧道中心 y 坐标** ±2.200 m 为 assumption；与公路区/梯形高地的间距需在 Organizer 集成定位阶段复核（spec `_meta.width_budget_note` 已记录 7.74 m 平台与公路区宽 4.125 m 的 0.495 m 待核冲突）。
4. **资源岛内部造型**：手册分段高度 290/300/350/250 mm 与 108° 槽夹角未逐条复刻；本模块取最大高 530 mm，矿石槽为矩形 4 沿口，内部阶梯/夹角为简化。
5. **S1 不可越上高地**：按 CONTRACT §2，0.4 m 级高地/坡道一律按真实尺寸建为障碍，任务线须绕开；隧道是 spec 标注的可通行通道。
6. **既有工具备注（未改动）**：`tools/integrate/compose_field.py` 的 `static_report` 使用 `model.geom_xpos`（应为 `data.geom_xpos`），在 MuJoCo 3.11.0 下抛 AttributeError；该问题为既有代码，按红线未修改。整体 XML 编译已用等价方式核验通过。

## 7. 未改动项

- 未修改 `spec/field_spec.json` 及任何既有模块/工具/物理代码；
- 未删除、移动、覆盖项目文件夹之外的任何既有文件；
- 未运行 PowerShell 截图脚本；未打开 MuJoCo 可视窗口；未做离屏渲染；未安装新包。

## 交付清单（绝对路径）

| 路径 | 类型 | 说明 |
|---|---|---|
| `D:\robomaster project\train_runs\rmuc_rebuild\modules\central_high\module_central_high.py` | 模块代码 | `emit(spec)->{geoms,bodies,assets,lights}`，16 个实体碰撞 geom |
| `D:\robomaster project\train_runs\rmuc_rebuild\modules\central_high\PARAMS_central_high.json` | 参数出处表 | 每个几何数值 official/assumption + 出处 |
| `D:\robomaster project\train_runs\rmuc_rebuild\modules\central_high\selfcheck_central_high.json` | 自检结果 | 编译/AABB/悬空/碰撞/范围/隧道净空实测落盘 |
| `D:\robomaster project\train_runs\rmuc_rebuild\tools\central_high\selfcheck_central_high.py` | 自检脚本 | headless 复现自检（无窗口） |
| `D:\robomaster project\train_runs\rmuc_rebuild\reports\10_central_high.md` | 本报告 | 建模说明、官方对照、冲突取舍、风险、交付清单 |
