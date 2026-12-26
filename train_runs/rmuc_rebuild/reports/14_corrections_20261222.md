# 14 · 2026-12-22 用户硬性纠正：改掉的错误判断清单

> 触发：用户指出"不要建隧道！你再仔细看参考图——那不是隧道。"
> 本文件列出**被推翻的旧判断**、**改后的口径**、**改动落盘位置**、**实测复核结果**，
> 以及**仍无法验证的部分**。所有旧产物都保留了 `.bak_wave2_*` 备份，未删除任何既有文件。

## 1. 被推翻的错误判断

| # | 旧判断（错误） | 依据来源 | 纠正后口径 | 改动落盘 |
|---|---|---|---|---|
| 1 | 中央高地下方有两条沿 x 贯通的"高地隧道"（净宽 1.600 m、净高 1.079 m），用"地面层穿廊 + 两道侧墙 + 顶板"实现 | 规则手册**文字**数值（2025 §高地隧道） | **不建隧道**。中央高地是**实心抬升平台**（上面有机器人），不存在穿过它的走廊；通行一律从高地外侧地面绕行 | `modules/central_high/module_central_high.py`（重写，备份 `.bak_wave2_tunnel`）；`spec/field_spec.json` 的 `central_high.tunnel.enabled=false / modeled=false` |
| 2 | 场景 101 任务线 = "穿 +y 高地隧道中线" | 我自己的场景设计 | 101 改为**北侧地面绕行线**（y=6.95，x∈[-6,12]，18 m） | `phys_scenes_v2.build_rmuc_scenes()` |
| 3 | 场景 103 任务线 = "全场穿隧长廊（-y 隧道贴壁，净空 0.12 m）" | 我自己的场景设计 | 103 改为**全场北线**（y=6.95，x∈[-12,12]，24 m） | 同上 |
| 4 | 公路区是 0.40 m 抬升平台（`road_deck` box）+ 6 处 0.200 m 高凸起 | 0.40 m 是我自己标的 **assumption**（手册未给公路平台标高）；0.200 m 是**误读** | 公路区是**地面层**（`height=0`，无 deck）；6 处凸起高 **11±2 mm**（2025 断面官方）、坡度 50°、底宽 0.0185 m（derived），直接落在地面 z=0 | `modules/trap_road/module_trap_road.py`（备份 `.bak_wave2_deck`）；`spec/field_spec.json` 的 `road_zone` |
| 5 | "平台 0.40 m 高 vs 隧道净高 1.079 m 无法叠放"这一冲突取舍 | 由错误判断 1 派生 | 冲突不存在，条目作废 | `reports/10_central_high.md` 需按本文件更新 |
| 6 | keep-clear 区含"隧道内部 / 隧道进出带" | 由错误判断 1 派生 | keep-clear 改为**北侧地面走廊 Z1** 与**南侧公路区地面走廊 Z2** | `tools/detail_check/detail_check.py`、`WAVE3_CONTRACT.md` |
| 7 | 撞障实测目标含 `tunnel_wall_outer / tunnel_wall_inner / road_deck` | 由 1、4 派生 | 改为 `central_platform / central_ramp_pos / flyramp / road_bumps` 等真实存在的几何 | `tools/contact_probe/ram_test.py` |

## 2. 改后的场地事实（已落盘）

- 中央高地：1 块实心 box `central_platform` 8.930×7.740×0.400 m（official 尺寸）+ 2 条坡道
  `central_ramp_pos/neg`（坡角 10.5° official，宽 1.600 m assumption，所在侧 ±y assumption）。
  **几何中不再有任何 tunnel / through-corridor / roof slab / tunnel wall**。
- 资源岛 `resisland_*` 仍在平台顶面 z=0.400（official 2.775×0.800×0.530 m）。
- 公路区：地面层，6 处 11 mm 凸起 `road_bump_00..05`（间距 0.240 m official），无 `road_deck`。
- 合成结果：`ngeom` 83 → **74**；`non_colliding_statics=0`；`verify_field` verdict **PASS**
  （`fail_reasons=[]`，7 张离屏校验图重新生成）。

## 3. 纠正后的实测复核（headless，数字如实）

| 项目 | 结果 |
|---|---|
| 三条任务线穿透探针（line 策略，300 步，seed 0） | 101 **PASS**（障碍穿透 0.000 mm，地面静置 0.184 mm）；102 **PASS**（障碍穿透 **0.463 mm**，地面 0.606 mm，压过 6 处凸起，22 起亚毫米持续接触，**超过 1 mm 的持续嵌入 0 起**）；103 **PASS**（障碍 0.000 mm，地面 0.184 mm） |
| 穿围挡 / 穿高地 / 穿建筑 | 三条线均为 **0** |
| 撞障实测（全速 0.5 m/s 撞 10 个目标） | verdict **PASS**，最差障碍穿透 **0.942 mm**（`central_ramp_pos`），深穿透（>5 mm）0 起，穿墙 0 起 |
| 撞障逐项 | fence_north 0.217 / fence_east 0.389 / central_platform 0.880 / central_ramp_pos 0.942 / flyramp 0.261 / trap_high_red 0.745 / road_bumps 0.532 / fort_red 0.460 / base_red 0.154 / radar_column_red 0.344 mm |

判定口径（已在工具里写明）：**同一 geom 对连续 ≥5 个物理步穿透深度 > 1 mm** 才判"持续嵌入"失败；
亚毫米持续接触（如车轮滚过 11 mm 凸起）全部如实计数并报告，但不算嵌入。
若用户要"任何持续负距离都判失败"的最严口径，102 场景会被判失败——该口径下的数字已完整保留
（`persistent_embedding_count=22`，最大深度 0.463 mm）。

## 4. 仍无法验证 / 必须如实说明的部分

1. **用户附的 RMUC 2025 官方战场截图我拿不到**：ClipboardTemp 已被系统清理，会话附件里只有机器人
   贴墙截图；全盘搜索（Temp / 项目 / Downloads / Pictures / Desktop）未找到战场图。
   因此"逐模块对照参考图"只能基于 `ref_images/` 里 **2018/2019/2022/2024 旧赛季图** +
   用户的文字纠正，**不是 2025 手册原图**。用户若重发该截图，应再做一次逐模块复核。
2. 规则手册 PDF 为 AESV2 加密流，图 4-1~4-5 无法导出；手册**文字**里确有高地隧道数值，
   与用户"参考图里没有隧道"的判断冲突。按用户口径（手册写了**且**图里能看到才建）**不建模**。
3. 坡道所在侧（±y）、公路区宽度 3.63 m（官方 4.125 m 与高地 7.74 m + 战场 15 m 冲突）、
   各模块全场中心坐标、颜色 RGB 均为 assumption，待手册图 4-5 / 用户截图复核。
4. 本轮**未**做真实桌面 MuJoCo 窗口实跑（GPU 评估已停，等待纠正后的场景重跑）。
