# 离屏渲染 vs 官方参考图 · 对照说明

> 工具：`tools/verify/verify_field.py`（headless，`mujoco.Renderer` 离屏，无桌面窗口）
> 渲染时间：见 `verify_report.json → meta.timestamp`
> 渲染规格：640 × 360（宽 × 高），7 个视角，PNG 落盘于 `renders/`。

## 1. 参考图清单（`ref_images/`，已到位 4 张）

| 文件 | 类型 | 内容（据图面判读） |
|---|---|---|
| `RMUC2018_season_topview_plan_labeled.jpg` | 俯视平面图（英文标注） | 红/蓝半场、Base Area、Starting Area、Sentry Rail、Resource Island、Side Passage、Bridge、Apron、Bunker、Supplier、Penalty Area、Regeneration/Restoration Area 等分区与障碍布局 |
| `RMUC2019_season_topview_plan_labeled.jpg` | 俯视平面图（中文标注） | 停机坪、补给区、空中机器人安全绳、公路、斜坡、资源岛、碉堡、桥头、基地区、启动区、哨兵轨道、资源岛禁区、关口、上岛立柱等 |
| `RMUC2022_season_render_axonometric.jpg` | 轴测 3D 渲染 | 2022 赛季场地：中央高台、双侧坡道、资源岛、基地、哨兵轨道等立体布局与黑灰配色 |
| `RMUC2024_season_render_axonometric.jpg` | 轴测 3D 渲染 | 2024 赛季场地：坡道、资源岛、六边形基座、基地、轨道与橙/青色标线的立体布局 |

> 说明：四张参考图分属 2018 / 2019 / 2022 / 2024 不同赛季，与当前重建目标（RMUC 2025/2026，见 `docs/` 规则手册）**不是同一张图纸**，仅作布局形态、分区关系、障碍类型与配色量级的参照，不作为 1:1 尺寸比对依据。

## 2. 本次离屏渲染视角（`renders/`）

| 文件 | 视角 | 相机参数（lookat / distance / elevation / azimuth） |
|---|---|---|
| `renders/view_topdown_az0_el-90.png` | 俯视 | (0,0,0) / 34 m / el=-90° / az=0° |
| `renders/view_front_el0_az0.png` | 正视（+x 端水平看向中心） | (0,0,0) / 32 m / el=0° / az=0° |
| `renders/view_iso_el35_az45.png` | 45° 轴测 | (0,0,0) / 30 m / el=35.3° / az=45° |
| `renders/view_red_end_az180.png` | 红方端（-x 看向中心） | (0,0,0) / 32 m / el=8° / az=180° |
| `renders/view_blue_end_az0.png` | 蓝方端（+x 看向中心） | (0,0,0) / 32 m / el=8° / az=0° |
| `renders/view_closeup_center.png` | 近景·中央任务线 | (0,0,0.2) / 9 m / el=30° / az=45° |
| `renders/view_closeup_redbase.png` | 近景·红方基地 | (-12.6,0,0.2) / 6 m / el=20° / az=180° |

## 3. 对照结论（如实记录，当前 PROVISIONAL 合成场地）

### 3.1 总体判定：**不可比 —— 当前合成场地仅含单一地面 plane，参考图中的障碍与分区尚未建模**

| 对照维度 | 官方参考图 | 本次离屏渲染 | 差距 |
|---|---|---|---|
| 半场分区配色 | 红 -x / 蓝 +x 半场底纹、基地加强色 | 画面为统一浅灰地面（见 3.2） | 贴图资产已声明但未挂到 floor，分区色未显示 |
| 标线 / 引导线 | 白色边界线、中线、启动区框、任务引导线 | 未见标线 | 同上，贴图未绑定 |
| 中央高地 / 隧道 | 参考图中央有高台、隧道或立柱 | 无 | `central_high` 等障碍模块尚未 emit |
| 双侧陷阱高地 / 资源岛 | 多个圆形 / 六边形 / 矩形岛台 | 无 | 模块未建模 |
| 基地 / 前哨 / 堡垒 / 雷达 / 飞镖站 | 两端建筑实体 | 无 | 模块未建模 |
| 坡道 / 飞坡 | 多条斜向坡道 | 无 | 模块未建模 |
| 哨兵轨道 | 边界长条轨道 | 无 | 模块未建模 |
| 围挡 | 四周围栏 | 无 | 模块未建模 |
| 立体层次（轴测） | 高低错落的 3D 障碍 | 近乎空平面，轴测图只见地面边缘与光照渐变 | 障碍几何缺失 |

### 3.2 已发现的集成问题（供 Organizer 串行接入时复核，本工具未改动既有代码）

- **地面贴图未绑定**：合成 XML 中已声明 `texture="rmuc_floor_tex"`、`material="rmuc_floor_mat"`，但 floor geom 未设置 `material="rmuc_floor_mat"`，因此离屏渲染里看不到红蓝分区与标线（详见 `verify_report.json → asset_usage.unreferenced_materials`）。
- **障碍模块为空**：`spec/field_spec.json` 中 `central_high`、`trap_high_red/blue`、`base_red/blue`、`outpost_*`、`fort_*`、`resource_island`、`radar_base`、`dart_station_*`、`road_zone`、`fly_ramp`、`start_zone_*`、`sentry_rail` 目前**均无对应 `modules/<name>/module_<name>.py`**，合成结果 `ngeom_total = 1`（仅 floor）。

### 3.3 渲染可用性记录

- 离屏 `mujoco.Renderer` 在本机 sim venv（MuJoCo 3.11.0）可用：7 张图全部成功落盘，未创建 MuJoCo 可视窗口、未启动 viewer。
- 空场地场景下，正视/端视/近景视角背景为黑、仅见地面光照渐变，属空场景正常表现；不代表着色或贴图损坏。

## 4. 障碍模块到位后应做的对照（待办）

1. 重跑 `verify_field.py` 生成新一轮多角度渲染；
2. 俯视对照：半场配色、边界线、中线、启动区框、任务线位置与参考图分区是否一致；岛台/基地/轨道的数量与左右、红蓝对称关系是否与图纸吻合；
3. 轴测对照：高地/坡道/岛屿的立体层次、高度量级、相对位置是否与参考图同类布局对应；
4. 配色与材质：红/蓝分区、障碍灰阶、标线颜色是否在合理量级；
5. 凡参考图与 `spec/field_spec.json` 不一致处，以规则手册 official 数值为准，并在 `reports/05_verify.md` 记录差异。

## 5. 局限

- 当前参考图为历史赛季布局，不是 2025/2026 官方图纸；赛季间场地结构差异较大，本对照只做形态核查。
- 离屏渲染相机为工具内 `MjvCamera`（lookat/distance/elevation/azimuth），未使用 XML 自定义相机；既有记录表明本 MuJoCo 版本带 `euler`/`zaxis` 的 XML 相机离屏可能黑屏（见 `reports/04_ground_paint.md` 第 8 节）。
- 本对照不测量几何尺寸/碰撞；几何与穿透验收见 `verify_report.json` 与 `reports/03_contact_probe.md`。
