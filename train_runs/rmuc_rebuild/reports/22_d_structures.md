# 22 · 建筑细节增量细化（Wave-3 子任务 A2）

> 说明：本模块由上一轮会话在 `modules_staging/d_structures/` 完成；本轮（2026-12-23）只做
> **提升到 `modules/` + 带 `d_light` 基线复检 + 补本报告**，未改动模块代码与参数。

## 1. 思路与范围

在既有 `modules/structures` 产出的 46 个建筑静态 geom（基地 / 前哨站 / 堡垒 / 雷达基座 /
飞镖发射站 / 能量机关，红蓝各一套）之上，**只做贴装增量**：落地锚座、护墙压顶条、平台周向肋条、
底座周向螺栓座、转盘分度指示块。全部为真实碰撞实体。

模块自述的窄缝规避设计（`module_d_structures.py` 文件头）：校验器把"两块均 ≥0.10 m 高、
且至少一块落地（z_min ≤ 0.45 m）的实体"之间 < 0.30 m 的间隙判为卡死槽，因此本模块
**(a)** 只保留落地低矮件（高 < 0.10 m，不构成卡高）；**(b)** 压顶/肋条只建在承托墙/柱本身落地、
且与其它落地实体水平间距 ≥ 0.30 m 的位置；**(c)** 高台上不落地围栏之间的肋条（双方 z_min > 0.45 m）。

## 2. 建模说明（实测几何）

| 细节件 | 数量 | z 范围 | 高度 | 贴装对象 |
|---|---|---|---|---|
| `dstruct_base_*_foot_*` | 4 | [0.000, 0.060] | 0.060 | 基地基座（落地） |
| `dstruct_outpost_*_pad_*` | 4 | [0.000, 0.040] | 0.040 | 前哨站底板（落地） |
| `dstruct_radar_*_anchor_*` | 8 | [0.000, 0.060] | 0.060 | 雷达立柱脚下（落地） |
| `dstruct_energy_*_boss_*` | 12 | [0.300, 0.360] | 0.060 | 能量机关立柱（z=0.30 台阶） |
| `dstruct_energy_*_rim_*` | 10 | [2.300, 2.360] | 0.060 | 能量机关立柱顶段 |
| `dstruct_fort_*_cap_*` | 4 | [1.956, 2.016] | 0.060 | 堡垒墙顶 |
| **合计** | **42** | — | — | — |

## 3. 官方数值对照表

| 类别 | 条数 |
|---|---|
| official | 26 |
| assumption | 19 |
| derived | 4 |

逐条数值与出处见 `modules/d_structures/PARAMS_d_structures.json`（含 `_reused_official`、
`_not_modeled`、`module_centers`、`team_rgba`）。接触参数统一取
`tools/phys_params/contact_params.json → surfaces.building_shell`。

## 4. 冲突取舍

1. **细节密度 vs C6 窄缝**：凡"贴装在悬挑平台/高台边缘、下方有落地实体"的细节件，其水平间隙必然
   < 0.30 m，本模块一律不建（见 §1 的 (a)(b)(c) 三条规则）。
2. **官方尺寸优先**：主体尺寸沿用 `PARAMS_structures.json` 的 official 值，本模块只加贴装件，
   不改主体尺寸、不改既有 geom。

## 5. 校验结果

```
D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe ^
  tools\detail_check\detail_check.py --module modules\d_structures\module_d_structures.py ^
  --prefix dstruct_ --also modules\d_light\module_d_light.py ^
  --out modules\d_structures\selfcheck_d_structures.json
```

| 项 | 结果 |
|---|---|
| verdict | **PASS** |
| 新增 geom | **42** |
| C1–C5、C7–C9 | 全部 PASS（`declared_surface_mounts` 0 条） |
| C6 窄缝 | fail **0**，warn **52** |

> 注：上一轮 staging 自检（未把 `d_light` 纳入基线）同样 PASS；本轮把 `d_light` 纳入基线后复检
> 仍 PASS，说明 A2 与 A5 之间无跨模块重叠 / 窄缝。

**52 条 warn_pairs 逐类说明**：

| 条数 | 配对 | 间隙 | 为什么不会卡住机器人 |
|---|---|---|---|
| 12 | `radar_anchor` × `radar_anchor` | 0.2600–0.3677 m | 两侧锚座高均 0.06 m（< 校验器 `TRAP_ZMAX` 0.10 m），不构成卡高；间隙 ≥0.26 m，且锚座位于 keep-clear 走廊之外（C4 PASS） |
| 12 | `energy_boss` × `energy_*_column` | 0.3320–0.3500 m | 间隙 ≥0.332 m，高于 0.30 m 失败阈值；且缝隙竖向只有 0.06 m（z 0.30–0.36），0.30 m 高的车体进不去 |
| 10 | `energy_rim` × `energy_*_column` | 0.3485–0.3833 m | 位于 z=2.30–2.36 m，机器人够不到 |
| 8 | `radar_anchor` × `radar_*_column` | 0.1088 m | 锚座高 0.06 m < 0.10 m，不构成卡高；间隙在雷达立柱（既有障碍）脚下，机器人会先碰立柱 |
| 4 | `outpost_pad` × `outpost_*_body` | 0.0495 m | 垫块高 0.04 m < 0.10 m；间隙在前哨站本体脚下，机器人会先碰本体 |
| 2 | `base_foot` × `fence_east` / `fence_west` | 0.2945 m | 锚座高 0.06 m < 0.10 m，不构成卡高 |
| 4 | `base_foot` × `base_*_armor_y_pos/neg` | 0.2363 m | 锚座高 0.06 m < 0.10 m；间隙在基地装甲板脚下，机器人会先碰装甲板 |

合计 12 + 12 + 10 + 8 + 4 + 2 + 4 = **52 条**，与 `selfcheck_d_structures.json` 一致。

## 6. 风险

1. 落地低矮件（锚座 / 垫块，高 0.04–0.06 m）虽然不构成"卡死槽"，但**会被底盘碰到**：
   机器人离地间隙约 25–33 mm（见 `train_runs/LOG.md` 轮12 E 项），0.06 m 高的锚座高于离地间隙。
   场景规则是"碰任何场地几何即失败"，因此这些锚座**扩大了机器人的失败面**。它们都在既有建筑
   本体的贴装范围内（基地基座 / 前哨站底板 / 雷达立柱脚下），机器人本来进这些区域就会先碰本体。
2. 官方 2025 截图（`ref_images/RMUC2025_user_screenshot_20261222.png`）里建筑细节的分辨率不足以
   核对锚座 / 压顶条的具体尺寸，本模块细节件尺寸仍为 assumption。

## 7. 未验证 / 未做

- 真实桌面 MuJoCo 窗口实跑**已做**（固定口径：seed 2026、8 env × 300 步、全 DR）：最终场地
  **0 撞墙 / 0 翻车 / 0 失败 / 0 失败环境**；撞障实测 10 个目标中**新细节件被撞 0 次**。数字见 LOG 轮14。
- 未做离屏渲染对比（契约禁止 GPU / 离屏渲染）。
- 未做"机器人是否会被细节件卡住 / 顶起"的实测实验；§5 的结论是几何论证。
- 集成后已重跑三条任务线探针与撞障实测（见 `reports/15` §6.1 与本轮 LOG）：**新细节件被撞 0 次**。

## 8. 交付清单

| 文件 | 绝对路径 |
|---|---|
| 模块 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_structures\module_d_structures.py` |
| 参数 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_structures\PARAMS_d_structures.json` |
| 贴装声明 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_structures\attach_declarations.json`（空 pairs） |
| 校验输出 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_structures\selfcheck_d_structures.json` |
| 本报告 | `D:\robomaster project\train_runs\rmuc_rebuild\reports\22_d_structures.md` |
