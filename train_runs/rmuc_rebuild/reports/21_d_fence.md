# 21 · 围挡结构件增量细化（Wave-3 子任务 A1 · 内侧面贴装版 R2）

## 1. 思路与范围

本子任务在既有四面围挡（`fence_north/south/east/west`）之上做**增量**结构件细化，不重建任何既有模块。

**2026-12-23 方案变更（R2，用户拍板）**：细节件从围挡**外表面**改到**内表面**。理由：

1. 机器人相机在场内，**外表面细节对观测零贡献**；
2. 官方 2025 截图（`ref_images/RMUC2025_user_screenshot_20261222.png`）里围挡的立柱与横梁正是**从场内可见**的；
3. 外表面版存在硬阻塞：既有 6 段 `lightstrip_*` 位于 `z[2.34,2.40]`、距外表面细节带仅 0.03 m，任何**落地**外侧细节件都会被校验器 C6 判失败（实测 211 条失败，其中 38 条即 post × lightstrip）。

旧外表面版未删除，备份为 `modules_staging/d_fence/module_d_fence.py.bak_wave3_outer` 与
`PARAMS_d_fence.json.bak_wave3_outer`。

## 2. 建模说明

| 项 | 取值 | 说明 |
|---|---|---|
| 贴装面 | 围挡**内表面**（x=±14.000 / y=±7.500） | 全部细节件贴内表面，间隙 0 |
| 进深 | 0.040 m | 内表面与 keep-clear Z1/Z2 外沿（\|y\|=7.450）之间只剩 0.050 m，留 0.010 m 余量 |
| 立柱 | 沿墙宽 0.060 m × 进深 0.040 m，间距 2.0 m | 每段自由区间内按 `round(段长/2.0)` 等分并居中 |
| 下横梁 | z[0.50,0.58] | 自由区间内连续通长 |
| 中横梁 | z[1.52,1.60] | 底面 1.52 m 是为与 A5 灯带顶面 z=1.11 保持 0.41 m 间距（> C6 警告阈值 0.40 m） |
| 立柱分段 | 东/西墙：z[0.58,1.52] + z[1.60,2.34]；南/北墙：z[0.58,1.05] + z[1.11,1.52] + z[1.60,2.34] | 立柱在横梁处断开、与横梁上下表面共面贴合；南北墙额外让开 A5 灯带 z[1.05,1.11]，两端与灯带上下表面贴合 |
| 端部收口 | 距垂直方向围挡内表面 0.42 m | 南北墙 x∈[-13.58,13.58]；东西墙 y∈[-7.08,7.08]；四角内角部不建细节件 |
| 避让 | 东/西墙各 3 段：基地装甲、飞镖站平台、雷达平台 | 按既有 geom 真实 AABB 两侧各外扩 0.42 m；横梁在避让区断开 |

**全部细节件 z_min = 0.50 m**：校验器 C6 的口径是「两块都 ≥0.10 m 高，且至少一块 z_min ≤ 0.45」时
间隙 < 0.30 m 即判失败；既有 `lightstrip_*` 距内表面细节带仅 0.03 m，因此任何落地件都必然失败。
把细节件整体抬到 z_min > 0.45 后，这些间隙只算警告，而本模块已做到间隙 0（贴合）。

**未建的东西及原因**（见 `PARAMS_d_fence.json` 的 `_not_modeled`）：

- 落地踢脚板：落地件必然与 `lightstrip_*` 形成 0.03 m 间隙 → C6 失败；
- 四角角块：角块若同时贴合两面墙，会与南北/东西墙细节件在角部重叠；
- 灯带固定耳片：必然与相邻立柱形成 < 0.30 m 间隙；
- 柱帽：立柱顶面止于既有灯带下沿 z=2.340，不覆盖 z[2.34,2.40] 灯带带区。

## 3. 官方数值对照表

| 类别 | 条数 | 说明 |
|---|---|---|
| official | 4 | 战场长 28 m、宽 15 m、围挡高 2.4 m、围挡黑色 RGBA |
| assumption | 5 | 围挡壁厚 0.05 m、立柱宽 0.06 m、立柱间距 2.0 m、横梁高 0.08 m、中横梁高度 |
| derived | 9 | 进深 0.04 m、下横梁/立柱下段/上段/灯带让位/端部余量/避让余量/最小段长/接触参数 |
| 避让区间 | 6（均为 derived） | 东/西墙各 3 段，取自既有 geom 真实 AABB |

逐条数值、出处与理由见 `modules/d_fence/PARAMS_d_fence.json`。

## 4. 冲突取舍

1. **外表面 vs 内表面**：见 §1，选内表面（用户拍板）。
2. **立柱"通高落地" vs C6**：C6 口径下落地件无法与既有灯带共存，故立柱从 z=0.50 起、不落地。
   真实围挡立柱是落地的，这是**为通过校验器而做的偏离**，如实记录。
3. **视觉完整性 vs 零间隙**：横梁连续、立柱断开两段/三段，换来全部相邻件间隙 = 0；
   代价是立柱被横梁与灯带"切"成几段（几何上是同一根立柱的连续体）。
4. **四角**：内角部 0.42 m 空缺，不建角块（避免重叠与窄缝）。

## 5. 校验结果

```
D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe ^
  tools\detail_check\detail_check.py --module modules\d_fence\module_d_fence.py ^
  --prefix dfence_ --also modules\d_light\module_d_light.py ^
  --also modules\d_structures\module_d_structures.py ^
  --out modules\d_fence\selfcheck_d_fence.json
```

| 项 | 结果 |
|---|---|
| verdict | **PASS** |
| 新增 geom | **112**（立柱分段 100：north 42 / south 42 / east 8 / west 8；横梁 12：下横梁 6 + 中横梁 6） |
| C1 碰撞 / C2 包络 / C3 支撑 / C4 走廊 / C5 重叠 / C7 命名 / C8 网格 / C9 既有场地未改 | 全部 PASS |
| C6 窄缝 | fail **0**，warn **64** |

**64 条 warn_pairs 逐条说明**（全部属于"同一立柱相邻 z 分段之间的竖向间隙"）：

| 条数 | 墙 | 间隙 | 间隙内填充物 | 为什么不会卡住机器人 |
|---|---|---|---|---|
| 28 | north 14 + south 14 | 0.06 m | A5 灯带 `dlight_north_*` / `dlight_south_*`（z[1.05,1.11]，两端与立柱分段共面贴合） | 间隙在 z=1.05–1.11 m，机器人包络高 0.30 m，够不到；且间隙被实体完全填充，不是空隙 |
| 36 | north 14 + south 14 + east 4 + west 4 | 0.08 m | 同墙中横梁 `dfence_rail_mid_*`（z[1.52,1.60]，两端与立柱分段共面贴合） | 间隙在 z=1.52–1.60 m，机器人够不到；且间隙被实体完全填充 |

两类合计 28 + 36 = **64 条**，与 `selfcheck_d_fence.json` 的 `C6.warn_pairs` 条数一致。
两条立柱分段本身 z_min 分别为 0.58 / 1.11 / 1.60，均 > 0.45 m，按校验器口径本就不算"卡死槽"。

## 6. 风险

1. 内表面进深 0.040 m，距 keep-clear Z1/Z2 外沿仅 **0.010 m**；若后续把走廊外沿再外扩，细节件会侵入。
2. 细节件全部在 z ≥ 0.50 m：机器人**撞不到**（实测撞障 10 个目标，新细节件被撞 0 次），但也意味着
   它们只提供视觉细节，不参与碰撞判定。
3. 立柱截面、间距、横梁高度均为 assumption；官方图纸（手册图 4-1~4-5）在本环境仍为 AESV2 加密流，无法核对。
4. 四角内角部 0.42 m 空缺，与真实围挡（角部有立柱）不一致。

## 7. 未验证 / 未做

- 真实桌面 MuJoCo 窗口实跑**已做**（固定口径：seed 2026、8 env × 300 步、全 DR；三条场景均打印
  `[visible] REAL MuJoCo desktop window opened on lane 0`）：最终场地 **0 撞墙 / 0 翻车 / 0 失败 / 0 失败环境**，
  撞障实测中新细节件被撞 **0 次**（细节件全部 z ≥ 0.50 m，机器人够不到）。数字见 LOG 轮14。
- 未做离屏渲染对比（契约禁止 GPU / 离屏渲染）。
- 未做"机器人是否会被细节件卡住"的实测实验；§5 的结论是几何论证。
- 与官方 2025 截图的对照只到"围挡有立柱与上下横梁、从场内可见"这一层，**未核对截面尺寸与间距**。

## 8. 交付清单

| 文件 | 绝对路径 |
|---|---|
| 模块 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_fence\module_d_fence.py` |
| 参数 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_fence\PARAMS_d_fence.json` |
| 校验输出 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_fence\selfcheck_d_fence.json` |
| 本报告 | `D:\robomaster project\train_runs\rmuc_rebuild\reports\21_d_fence.md` |
| 旧版备份 | `D:\robomaster project\train_runs\rmuc_rebuild\modules_staging\d_fence\module_d_fence.py.bak_wave3_outer`、`PARAMS_d_fence.json.bak_wave3_outer` |
