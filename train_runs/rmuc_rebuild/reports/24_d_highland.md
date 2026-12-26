# 24 · 高地 / 公路细节增量细化（Wave-3 子任务 A4 · 边缘 LED 灯带版 R2）

## 1. 思路与范围

本子任务在既有中央高地平台与两侧梯形高地顶面做**贴装增量**，不重建任何既有模块。

**2026-12-23 方案变更（R2，用户拍板）**：旧版（平台边缘护栏 / 顶面防滑条 / 边缘压条 / 公路区端头件）
全部**不建**，改为**边缘 LED 灯带**。依据：

1. 官方 2025 截图（`ref_images/RMUC2025_user_screenshot_20261222.png`）显示平台与高地顶面
   **没有任何护栏或立柱**，边缘只有贴边的红/蓝 LED 灯带（`reports/16_screenshot_check_20261223.md` §1.1-4）；
2. 用户 2026-12-23 确认：截图中那两条带灯带的长条结构**就是中央高地的边 / 坡道**
   （不是公路区护栏），因此中央高地的东西两条边正是灯带所在；
3. 旧版 staging 自检 C3 / C5 / C6 三项失败（9 件悬空、5 处重叠、大量窄缝），返工方向需重定。

旧版未删除，备份为 `modules_staging/d_highland/module_d_highland.py.bak_wave3_v1` 与
`PARAMS_d_highland.json.bak_wave3_v1`。

## 2. 建模说明

| geom | 贴装位置 | x 范围 | y 范围 | z 范围 | 材质 |
|---|---|---|---|---|---|
| `dhigh_central_west` | 中央平台顶面西边（红方） | [-4.445, -4.405] | [-3.850, 3.850] | [0.400, 0.420] | `dhigh_mat_red` |
| `dhigh_central_east` | 中央平台顶面东边（蓝方） | [4.405, 4.445] | [-3.850, 3.850] | [0.400, 0.420] | `dhigh_mat_blue` |
| `dhigh_central_north_w` | 中央平台顶面北边西段 | [-4.405, -1.200] | [3.810, 3.850] | [0.400, 0.420] | `dhigh_mat_red` |
| `dhigh_central_north_e` | 中央平台顶面北边东段 | [1.200, 4.405] | [3.810, 3.850] | [0.400, 0.420] | `dhigh_mat_blue` |
| `dhigh_central_south_w` | 中央平台顶面南边西段 | [-4.405, -1.200] | [-3.850, -3.810] | [0.400, 0.420] | `dhigh_mat_red` |
| `dhigh_central_south_e` | 中央平台顶面南边东段 | [1.200, 4.405] | [-3.850, -3.810] | [0.400, 0.420] | `dhigh_mat_blue` |
| `dhigh_trap_red_ridge` | 红方梯形高地顶面中线 | [-11.652, -9.188] | [4.980, 5.020] | [0.400, 0.420] | `dhigh_mat_red` |
| `dhigh_trap_blue_ridge` | 蓝方梯形高地顶面中线 | [7.348, 9.812] | [-5.020, -4.980] | [0.400, 0.420] | `dhigh_mat_blue` |

- 截面：贴装面内宽 0.040 m × 高 0.020 m；底面与平台/高地顶面（z=0.400）共面贴合，间隙 0。
- 南北两边在两条中央坡道（x∈[-0.800, 0.800]）两侧各断开 0.400 m：坡道是倾斜 box，
  其顶端 AABB 角点伸到 y=±3.863、z=0.439，与贴装在 y≤3.850 的南北灯带三维间距仅 0.013 m。
- 梯形高地顶面实测只有 **2.504 × 0.302 m**（底面 5.202 × 2.500 m，斜面 43°/10°/20°），
  两条长边灯带会相距 < 0.30 m 触发 C6 失败，故**只沿顶面中线建一条灯带**，不建四边描边。
- 颜色按半场分色：-x 半红、+x 半蓝（沿用 `spec.field.light_strip.*_rgba`）。
- 自有材质 2 枚（`dhigh_mat_red` / `dhigh_mat_blue`，`emission=0.55`），**未改名、未新增**
  既有 `rmuc_floor_mat`，也未引用 A5 的 `dlight_mat_*`。

**未建的东西及原因**（见 `PARAMS_d_highland.json` 的 `_not_modeled`）：护栏、顶面防滑条、
边缘压条、坡道侧缘灯带、飞坡边缘灯带、公路区实体护栏、梯形高地顶面四边描边。

## 3. 官方数值对照表

| 类别 | 条数 | 说明 |
|---|---|---|
| official | 4 | 中央高地 8930×7740 mm、平台高 400 mm、红/蓝灯带 RGBA |
| assumption | 4 | 坡道宽 1.600 m、灯带宽 0.040 m、灯带高 0.020 m、发光强度 0.55 |
| derived | 5 | 边缘内缩 0.020 m、坡道断开 0.400 m、红/蓝梯形高地顶面范围（网格顶点实测）、接触参数 |

逐条数值、出处与理由见 `modules/d_highland/PARAMS_d_highland.json`。

## 4. 冲突取舍

1. **灯带 vs 真实场地观感**：截图里平台与高地边缘的灯带是**贴边**的，本模块内缩 0.020 m，
   避免与既有 geom 侧面共面导致 `mj_geomDistance` 判定语义不清。
2. **梯形高地四边描边 vs C6**：顶面仅 0.302 m 宽，两条长边灯带相距 < 0.30 m 必然失败 →
   只建中线一条（**与截图里高地顶面"六边形描边"的观感不一致**，如实记录）。
3. **坡道侧缘灯带**：坡道是倾斜 box，需复刻其姿态才能保证贴合，偏差会触发 C3 悬空或 C5 重叠；
   本轮**不做**（截图中那两条长条结构的灯带已由中央平台东西两边覆盖）。
4. **公路区**：用户确认截图中那两条带灯带的长条结构是中央高地的边/坡道，**不是**公路区护栏，
   因此公路区仍按"地面层 + 6 处 11 mm 凸起"口径，不新增任何实体。

## 5. 校验结果

```
D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe ^
  tools\detail_check\detail_check.py --module modules\d_highland\module_d_highland.py ^
  --prefix dhigh_ --also modules\d_light\module_d_light.py ^
  --also modules\d_structures\module_d_structures.py --also modules\d_fence\module_d_fence.py ^
  --out modules\d_highland\selfcheck_d_highland.json
```

| 项 | 结果 |
|---|---|
| verdict | **PASS** |
| 新增 geom | **8** |
| C1 碰撞 / C2 包络 / C3 支撑 / C4 走廊 / C5 重叠 / C7 命名 / C8 网格 / C9 既有场地未改 | 全部 PASS |
| C6 窄缝 | fail **0**，warn **0** |

C6 无警告：南北灯带与坡道的实测间隙为 0.4006 m（> 0.40 m 警告阈值）；
其余相邻关系全部为贴合（间隙 0）或 > 0.40 m。

## 6. 风险

1. 灯带高 0.020 m、贴装在平台顶面：机器人若开上中央高地，会压过灯带；场景规则是
   "碰任何场地几何即失败"，因此**灯带扩大了平台顶面的失败面**。当前三条任务线都在地面
   （101/103 北侧地面走廊、102 南侧公路区），不经过平台顶面。
2. 梯形高地顶面只建中线灯带，与截图里高地顶面的六边形描边观感不一致。
3. 灯带截面尺寸、发光强度为 assumption；官方图纸（手册图 4-1~4-5）在本环境仍为 AESV2 加密流。

## 7. 未验证 / 未做

- 未做离屏渲染比对（契约禁止 GPU）。
- 真实桌面 MuJoCo 窗口实跑**已做**（固定口径：seed 2026、8 env × 300 步、全 DR）：最终场地
  **0 撞墙 / 0 翻车 / 0 失败 / 0 失败环境**；撞障实测中新细节件被撞 **0 次**。数字见 LOG 轮14。
- 未验证机器人开上平台顶面时与灯带的接触行为（当前任务线不经过）。
- 坡道侧缘灯带、飞坡边缘灯带、梯形高地顶面四边描边**未建模**。
- 与官方截图的对照只到"边缘有红/蓝灯带、顶面无护栏"这一层，**未核对灯带截面尺寸与位置**。

## 8. 交付清单

| 文件 | 绝对路径 |
|---|---|
| 模块 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_highland\module_d_highland.py` |
| 参数 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_highland\PARAMS_d_highland.json` |
| 贴装声明 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_highland\attach_declarations.json`（空 pairs，R2 无斜面贴装件） |
| 校验输出 | `D:\robomaster project\train_runs\rmuc_rebuild\modules\d_highland\selfcheck_d_highland.json` |
| 本报告 | `D:\robomaster project\train_runs\rmuc_rebuild\reports\24_d_highland.md` |
| 旧版备份 | `D:\robomaster project\train_runs\rmuc_rebuild\modules_staging\d_highland\module_d_highland.py.bak_wave3_v1`、`PARAMS_d_highland.json.bak_wave3_v1` |
