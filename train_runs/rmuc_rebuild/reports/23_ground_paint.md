# 23 · 地面标识（纹理）增量细化（Wave-3 子任务 A3）

> 说明：本子任务的代码由上一轮会话写入 `modules/ground_paint/`（唯一被授权修改的既有模块）；
> 本轮（2026-12-23）只做 **重跑校验 + 自证 (a)(b)(c) + 补本报告**，未改动模块代码、参数与贴图。

## 1. 思路与范围

纯贴图增量：**不新增任何 geom**，`emit()` 返回空几何，贴图资产由 `emit_assets()` 钩子提供
（进程级单例登记，避免校验器把本模块既当基线又当待检模块时重复输出同名 texture/material）。

Wave-3 新增的地面图元（全部画在 `ground_rmuc.png` 上）：

- 启动区六边形与编号；
- 红蓝分区边界色带；
- 白色箭头 / 引导虚线；
- 兑换区 / 补给区标记；
- 资源岛凹槽标识；
- 公路区地面标识（含 6 处凸起提示圈）；
- 停机坪标记；
- 启动区中心修正为 ±11.9075 m（外侧边界恰好贴围挡 x=±14.0）。

既有图元（半场底纹、占地描边/填充、外围线、中线、候选黄线、启动区矩形框）全部保留，未删除、未移动。

## 2. 校验结果

```
D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe ^
  tools\detail_check\detail_check.py --module modules\ground_paint\module_ground_paint.py ^
  --prefix "" --allow-no-geoms --out modules\ground_paint\selfcheck_ground_paint_wave3.json
```

| 项 | 结果 |
|---|---|
| verdict | **PASS**（`[detail_check] ground_paint: no geoms, verdict=PASS`） |
| 新增 geom | **0** |
| C9 既有场地未被改动 | PASS |

> 输出写入 `selfcheck_ground_paint_wave3.json`，**未覆盖** Wave-2 的 `selfcheck_ground_paint.json`。

## 3. 自证 (a)(b)(c)

| 项 | 结果 |
|---|---|
| (a) `rmuc_floor_mat` 与 `ground_rmuc.png` 仍被合成器使用 | ✅ 合成 XML 含 `<material name="rmuc_floor_mat">`、`<texture name="rmuc_floor_tex" ... file="...\modules\ground_paint\ground_rmuc.png"/>`，且 `floor` geom 挂 `material="rmuc_floor_mat"` |
| (b) 贴图尺寸 / px_per_m / 坐标映射不变 | ✅ on-disk PNG **3584×1920** RGB；`PARAMS px_per_m=128`、`texture_size_px=[3584,1920]`；`build_texture()` 返回 `px_per_m=128`、`size_px=[3584,1920]`、`mapping="x_m = (px - w/2)/px_per_m, y_m = (h/2 - py)/px_per_m"`（与 Wave-2 一致）；**用当前代码重算到临时目录后与 on-disk PNG 逐像素完全一致** |
| (c) 改动前已备份 | ✅ `modules/ground_paint/module_ground_paint.py.bak_wave2`（15 353 B，2026-12-22 18:47） |

**额外自证：几何零改动。** 用当前 5 个 Wave-1/2 模块重新合成，与 A3 之前的合成快照
（`tools/integrate/compose_report.json`，2026-12-22 19:12，已备份为 `compose_report.json.bak_pre_wave3`）比对：

| 项 | 结果 |
|---|---|
| geom 数量 | 74 / 74 |
| 新增 geom | 0 |
| 消失 geom | 0 |
| type / pos / contype / conaffinity / margin / friction / solref / solimp 差异条数 | **0** |

## 4. 官方数值对照表

| 类别 | 条数 |
|---|---|
| official | 4 |
| assumption | 26 |
| derived | 0 |

逐条数值与出处见 `modules/ground_paint/PARAMS_ground_paint.json`（含 `wave3_increment` 段）。
线宽、颜色、箭头尺寸、编号字号等**手册未给数值，全部为 assumption**；`skipped` 列表里如实记录了
`sentry_rail`（`enabled=false`，不建模）。

## 5. 冲突取舍

1. **启动区中心**：官方围挡半长 14.0 m（2025 §4.1）、启动区官方长 4.185 m（2025/2026 图 4-8），
   中心取 14.0 − 4.185/2 = 11.9075 m，使外侧边界恰好贴围挡。旧值 ±12.8 会越出围挡 0.89 m。
   `spec/field_spec.json` 已同步为 ±11.9075，因此当前 `_start_zone_center()` 的修正是 **no-op**
   （`spec_center == corrected_center`），保留该逻辑作为 spec 被改回旧值时的兜底。
2. **贴图 vs 几何**：地面标识一律走贴图，不新增 geom，因此不触发 C1–C6 任何一条；
   代价是标识**没有碰撞**（本来也不需要）。

## 6. 风险

1. 官方 2025 截图（`ref_images/RMUC2025_user_screenshot_20261222.png`）里地面有白色分区描边、
   编号、箭头/人字纹、红蓝边界线——本模块的图元**类别**与之一致，但**线宽、颜色、字号均为
   assumption**，未与截图逐项比对（截图是透视视频帧，无法量取）。
2. 截图显示**高地顶面有六边形描边 + R 标志**，本模块的贴图只覆盖 `floor` 平面，
   **高地顶面（`trap_*_frustum` 等 geom）没有贴图**，因此这部分外观未建模。
3. 文字标注使用 `ImageFont`，找不到 TTF 时回退 `load_default()`，字形与字号会与预期不同
   （本次重算与 on-disk 一致，说明当前环境走的是同一分支）。
4. 贴图 3584×1920 @128 px/m，单张约 38 KB；`build_texture()` 每次调用都会重写 PNG，
   集成时只应由合成器触发一次。

## 7. 未验证 / 未做

- 未做离屏渲染 / GPU 比对（契约禁止）。
- 真实桌面 MuJoCo 窗口实跑**已做**（固定口径：seed 2026、8 env × 300 步、全 DR）：最终场地
  **0 撞墙 / 0 翻车 / 0 失败 / 0 失败环境**，说明新贴图与新几何在真实窗口下可正常运行。数字见 LOG 轮14。
- 未把贴图与官方截图做逐项视觉比对（只核对了图元类别与整体样式）。
- 未验证不同机器 / 不同字体环境下 `build_texture()` 的输出是否一致。

## 8. 交付清单

| 文件 | 绝对路径 |
|---|---|
| 模块（既有模块，本轮未改） | `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\module_ground_paint.py` |
| 参数 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\PARAMS_ground_paint.json` |
| 贴图 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\ground_rmuc.png` |
| 校验输出 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\selfcheck_ground_paint_wave3.json` |
| 本报告 | `D:\robomaster project\train_runs\rmuc_rebuild\reports\23_ground_paint.md` |
| Wave-2 备份 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\ground_paint\module_ground_paint.py.bak_wave2` |
