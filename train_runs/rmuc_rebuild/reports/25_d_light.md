# 25 · 灯光与自发光增量细化（Wave-3 子任务 A5）

## 1. 思路与范围

本子任务在既有场地骨架之上做**增量**灯光 / 自发光细化，不重建任何既有模块：

- 新增 **3 盏** MuJoCo `<light>` 高位柔和补光（不参与碰撞，不用发光几何体冒充灯光）；
- 新增 **6 个**自发光实体 geom：4 条贴装在南/北长边围挡内表面的红/蓝第二排装饰灯带，
  2 个贴装在飞镖站平台顶面的绿色发光目标；
- 自发光挂接本模块自有的 3 枚材质（`dlight_mat_red / blue / green`）；
  **未改名、未新增**既有 `rmuc_floor_mat`，也**未引入第二张地面贴图**。

坐标约定与全体模块一致：原点 = 战场中心，`+x` 蓝方 / `-x` 红方，`+y` 宽边，`z` 向上，
地面 `z=0`，单位米。本模块只写自己的目录 `modules\d_light\` 与本报告；未修改任何既有代码、
`spec/field_spec.json`、合成器 / 校验器 / 探针 / 验证脚本；未打开桌面窗口，未做 GPU / 离屏渲染。

## 2. 建模说明

### 2.1 自发光条带（4 条长边灯带，真实碰撞 box）

贴装在南、北长边围挡内表面，径向凸出 **2 mm**（≤2 mm 上限），与围挡共面贴合、重叠 0 mm；
竖向高 **0.06 m**，带区 `z ∈ [1.05, 1.11]`，最低点 `1.05 m ≥ 1.00 m`（高于机器人包络
高约 0.30 m，机器人够不到）。截面细（径向 2 mm × 竖向 60 mm），贴墙高位，不遮挡机器人相机视野。

| geom 名 | 中心 (x, y, z) | 半尺寸 (x, y, z) | AABB | 材质 | 色序 |
|---|---|---|---|---|---|
| `dlight_north_red`  | `(-7.0,  7.499, 1.08)` | `(7.0, 0.001, 0.03)` | x[-14, 0]  y[7.498, 7.5]  z[1.05, 1.11] | `dlight_mat_red` | 北墙 -x 半 · 红 |
| `dlight_north_blue` | `( 7.0,  7.499, 1.08)` | `(7.0, 0.001, 0.03)` | x[0, 14]  y[7.498, 7.5]  z[1.05, 1.11] | `dlight_mat_blue` | 北墙 +x 半 · 蓝 |
| `dlight_south_red`  | `(-7.0, -7.499, 1.08)` | `(7.0, 0.001, 0.03)` | x[-14, 0]  y[-7.5, -7.498] z[1.05, 1.11] | `dlight_mat_red` | 南墙 -x 半 · 红 |
| `dlight_south_blue`  | `( 7.0, -7.499, 1.08)` | `(7.0, 0.001, 0.03)` | x[0, 14]  y[-7.5, -7.498] z[1.05, 1.11] | `dlight_mat_blue` | 南墙 +x 半 · 蓝 |

- 色序沿用既有 `field_skeleton` 上沿灯带：长边沿 `x=0` 分半，`-x` 半红、`+x` 半蓝。
- 条带 `x` 跨度 `[-14.0, 14.0]`，与端墙内表面在 `x=±14.0` 共面贴合，不伸入端墙壁厚带，
  避免四角 AABB 重叠（首版曾因端墙整段条带跨 `y ±7.55` 与南北墙 0.05 m 角重叠，已在 staging 剔除）。
- **未在东/西端墙设整段条带**：首版探针显示端墙条带与红/蓝基地外侧装甲之间净距约 0.205 m
  （<0.30 m 窄缝阈值），C6 判失败；故端墙方向不另设条带，只保留长边灯带。

### 2.2 飞镖站绿色发光目标（2 个，真实碰撞 box）

官方飞镖检测引导灯为 **520 nm 绿色可见光、发光直径约 55 mm**（M25 §4.2.2 / M26 §4.2.2）。
目标块贴装在既有 `dart_red/blue_platform` 顶面（`z=1.00`），底 `z=1.00`、顶 `z=1.04`，
与平台顶面共面贴合，不悬空；最低点 `1.00 m ≥ 1.00 m`。

| geom 名 | 中心 (x, y, z) | 半尺寸 (x, y, z) | AABB | 材质 | 贴装面 |
|---|---|---|---|---|---|
| `dlight_dart_red_lamp`  | `(-13.4, -6.5, 1.02)` | `(0.0275, 0.0275, 0.02)` | x[-13.4275, -13.3725] y[-6.5275, -6.4725] z[1.00, 1.04] | `dlight_mat_green` | `dart_red_platform` 顶面 |
| `dlight_dart_blue_lamp` | `( 13.4,  6.5, 1.02)` | `(0.0275, 0.0275, 0.02)` | x[13.3725, 13.4275] y[6.4725, 6.5275] z[1.00, 1.04] | `dlight_mat_green` | `dart_blue_platform` 顶面 |

### 2.3 自有材质资产（3 枚，`<asset>` 内）

```
<material name="dlight_mat_red"   rgba="0.95 0.35 0.10 1" metallic="0.0" roughness="0.35" emission="0.55"/>
<material name="dlight_mat_blue"  rgba="0.10 0.75 0.85 1" metallic="0.0" roughness="0.35" emission="0.55"/>
<material name="dlight_mat_green" rgba="0.10 0.85 0.35 1" metallic="0.0" roughness="0.30" emission="0.60"/>
```

- 不引用任何 `<texture>`，不触碰 `rmuc_floor_mat` / `rmuc_floor_tex` / `ground_rmuc.png`；
- 红/蓝色值取自 spec `light_strip.red/blue_rgba`；绿色为 520 nm 近似 RGB。

### 2.4 高位补光（3 盏，仅 `<light>`）

| light 名 | pos | dir | diffuse | 用途 |
|---|---|---|---|---|
| `dlight_light_north`  | `(0,  6.8, 3.2)` | `(0, -1, -0.6)` | `0.30 0.30 0.32` | 北线场地高位柔和补光 |
| `dlight_light_south`  | `(0, -6.8, 3.2)` | `(0,  1, -0.6)` | `0.30 0.30 0.32` | 南线场地高位柔和补光 |
| `dlight_light_center` | `(0,  0.0, 4.0)` | `(0,  0, -1)`   | `0.25 0.25 0.25` | 中央高地顶补光 |

- 强度均低于既有主光 diffuse `0.85`，避免过曝；方向向量朝下覆盖场地。
- 场景总灯数 `n_lights=7`（合成器内置 1 + 既有骨架 3 + 本模块 3）。

### 2.5 接触参数

条带 / 目标均取 `contact_params.json → building_shell`：
`contype=1 conaffinity=1 condim=3`，`friction="0.5 0.005 0.0001"`，
`solref="0.008 1"`，`solimp="0.95 0.99 0.001 0.5 2"`，`margin="0"`。

## 3. 官方数值对照（official / assumption / derived）

合计 **21** 项：official **4**、derived **5**、assumption **12**。

| 参数 | 数值 | 来源 | 出处 / 备注 |
|---|---|---|---|
| 战场长边 `len_x` | 28.0 m | official | `spec/field_spec.json field.len_x` |
| 战场宽边 `wid_y` | 15.0 m | official | `spec/field_spec.json field.wid_y` |
| 飞镖灯发光直径 | 0.055 m | official | `reports/01_rules_params.md §2.13`（M25 §4.2.2 / M26 §4.2.2，直径约 55 mm） |
| 飞镖灯波长 | 520 nm | official | 同上（520 nm 绿色可见光） |
| 端墙贴装面 x=±14.0 | m | derived | 由 `len_x=28.0` 半长派生 |
| 长边贴装面 y=±7.5 | m | derived | 由 `wid_y=15.0` 半宽派生 |
| 飞镖灯半径 | 0.0275 m | derived | 直径 0.055 / 2 |
| 飞镖灯贴装高度 z=1.00 | m | derived | 既有 `dart_red/blue_platform` AABB `z_max=1.00`（`compose_report.json`） |
| 飞镖灯中心 xy | 红 `(-13.4,-6.5)` / 蓝 `(13.4,6.5)` | derived | 既有飞镖站平台中心（`compose_report.json`） |
| 条带径向厚度 | 0.002 m | assumption | 任务约束凸出 ≤2 mm；手册无灯条截面 |
| 条带竖向高度 | 0.06 m | assumption | 沿用 spec `light_strip.height` |
| 条带带底标高 z=1.05 | m | assumption | 满足最低 z≥1.00 m；高位标高手册未给 |
| 条带红 RGBA | `[0.95,0.35,0.10,1]` | assumption | spec `light_strip.red_rgba`，待官方色值复核 |
| 条带蓝 RGBA | `[0.10,0.75,0.85,1]` | assumption | spec `light_strip.blue_rgba`，待复核 |
| 条带色序布置 | 长边各半红蓝 | assumption | 沿用既有骨架色序；现场以手册图纸为准 |
| 飞镖灯体厚度 | 0.04 m | assumption | 手册只给发光直径，未给灯体厚度 |
| 接触 friction | `0.5 0.005 0.0001` | assumption | `contact_params.json → building_shell` |
| 接触 solref | `[0.008, 1.0]` | assumption | 同上（P_static_C6 标定） |
| 接触 solimp | `[0.95,0.99,0.001,0.5,2]` | assumption | 同上（高阻抗硬约束） |
| 接触 margin | 0.0 m | assumption | 同上（margin>0 实测会导致贴墙外推悬空） |
| 补光位置/方向/强度 | 见 2.4 表 | assumption | 布置假设；仅 `<light>`，不参与碰撞 |

## 4. 自检结果（headless，已落盘 JSON）

校验器：`tools\detail_check\detail_check.py`；解释器
`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`（MuJoCo 3.11.0）；
全程 headless，未创建桌面窗口、未做 GPU 渲染。结果文件：
`modules\d_light\selfcheck_d_light.json`。

- **verdict：PASS**（9 项检查全部通过）。
- 新增 geom **6** 个；既有 geom 74 个；场景总 geom 80；总灯数 7。

| 检查 | 结果 | 实测 |
|---|---|---|
| C1 碰撞属性 | PASS | 6 个新 geom 全部 `contype=1 conaffinity=1 margin=0`；solref/solimp/friction 见 2.5 |
| C2 包络 | PASS | 全部在 `|x|≤14.17、|y|≤7.67、z∈[0,4.0]` 内，无越界 |
| C3 支撑 | PASS | `floating=[]`：4 条灯带贴装南北长边围挡，2 个目标贴装飞镖平台顶面，均非悬空 |
| C4 走廊净空 | PASS | `hits=[]`：未进入 Z1（北 `y[6.55,7.45] z[0,0.60]`）/ Z2（南 `y[-7.45,-6.55] z[0,0.60]`）；条带 z≥1.05、目标 z≥1.00，与走廊 z 区间不重叠 |
| C5 无重叠 | PASS | `overlaps=[]`；与既有几何重叠 0 mm（共面贴合），无需 `attach_declarations.json` |
| C6 无窄缝 | PASS | `fail_pairs=[]`；`warn_pairs=[]` |
| C7 命名前缀 | PASS | 6 个新 geom 全部 `dlight_` 前缀，无重名 |
| C8 网格闭合流形 | PASS | 无 mesh geom（全部 box），`meshes=[]` |
| C9 既有场地未改动 | PASS | `changed=[]`：既有 74 个 geom 名称与世界 AABB 均未变 |

### C6 warn_pairs 逐条说明

本模块 `C6.warn_pairs` 为**空**（`fail_pairs=[]`、`warn_pairs=[]`），无需逐条豁免说明。

补充事实：4 条长边灯带与各自贴合的南北围挡为**共面接触**（距离 0，≤1 mm 接触容差），
C5/C6 对接触对跳过窄缝判定；2 个飞镖目标与所在平台顶面共面接触。灯带 `z_min=1.05 m`、
目标 `z_min=1.00 m`，均高于 0.45 m 机器人可达上限，不属于可卡机器人的低位陷阱对。

### 跨模块复核（--also）

交付时 `modules\` 下除本模块外**不存在其它已落地的 `d_*` 细节模块**（仅有 Wave-1/2 的
`central_high / field_skeleton / ground_paint / structures / trap_road`），因此没有可作为
基线传入 `--also` 的其它 `d_*` 模块，跨模块复核按约定**跳过**；本模块与既有 5 模块之间的
重叠 / 窄缝已由校验器 C5 / C6 对 `others` 全量扫描覆盖（结果见上）。待 A1–A4 的 `d_fence /
d_structures / d_ground / d_highland` 落地后，Organizer 集成阶段应再带 `--also` 复跑一次。

## 5. 风险与未验证项

1. **灯带截面 / 标高为 assumption**：手册未给装饰灯条截面与高位标高，现按 2 mm × 60 mm、
   带底 1.05 m 取值；若官方图纸给出不同截面或安装高度，需同步调整贴装位置。
2. **红/蓝色值与色序待复核**：色值取自 spec 既有 `light_strip`，长边红蓝对半为沿用既有骨架
   约定；RMUC 现场实际灯色与分段以规则手册图纸为准。
3. **飞镖灯为盒体近似**：官方仅给发光直径 55 mm 与 520 nm，灯体厚度 0.04 m、盒形截面为
   assumption；绿色 RGB 为波长近似换算，非官方色值。
4. **未做离屏 / 桌面视觉核验**：按红线未开窗口、未授权渲染；灯带/目标的实际发光亮度、
   反光与相机可见效果，待 Organizer 串行独占桌面窗口时统一核验。本模块未引入大面积发光体，
   条带截面细且贴墙/贴高处。
5. **端墙未设条带**：为避开端墙基地装甲与端墙之间约 0.205 m 的窄缝（C6），端墙方向留白；
   若官方图纸要求端墙灯带，需在基地装甲布置复核后另行设计不形成窄缝的贴装方案。
6. **接触摩擦为工程经验值**：`building_shell μ=0.5` 无官方手册数值，集成后如做真实材质标定
   在 `contact_params.json` 统一更新。
7. **未触及真机 / ADB / 串口**：本轮纯仿真静态细化，未触碰真机。

## 6. 交付清单

- `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_light\module_d_light.py` —— `emit(spec) -> {"geoms","bodies","assets","lights"}` 模块实现（6 geom / 3 material / 3 light）
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_light\PARAMS_d_light.json` —— official/assumption/derived 参数与出处（21 项）
- `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_light\selfcheck_d_light.json` —— detail_check 自检结果（verdict=PASS，9 项全过）
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\25_d_light.md` —— 本报告
- 开发留档：`D:\robomaster project\train_runs\rmuc_rebuild\modules_staging\d_light\`（staging 副本，校验 PASS 后复制到 `modules\d_light\`）
