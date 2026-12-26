# 云台 yaw 轴「绕自身中心旋转」建模修正报告

生成时间：2026-12-22（本地 Windows 实机实测，MuJoCo 3.11.0，纯 CPU 数值 + 真实桌面窗口截图）

---

## 1. 结论（先看这段）

1. **实测确认偏心**：v5 的 yaw 轴在底盘系 `(0, 0, 0.035)`，而云台本体并不以它为中心——
   云台底部 U 形臂（yaw 连杆自身几何）的包围盒中心偏后 **20.797 mm**，
   云台（yaw+pitch）合质心偏后 **20.613 mm**，云台头壳体中心偏后 **34.26 mm**，
   俯仰轴偏后 **28.102 mm**。旋转时云台本体绕轴"公转"，不是原地自转。
2. **已修正**：新建变体文件 `robomaster_s1_v6_yawfix.xml`，唯一改动是给 `gimbal_yaw` 关节加
   `pos="-0.020797 0 0"`，把轴心移到云台底部几何中心（与云台质心只差 0.18 mm）。
   修正后 U 形臂几何中心的公转半径 **20.797 mm → 0.001 mm**。
3. **零位几何完全不变**：所有 geom 的零位包围盒最大偏差 **0.0 m**；质量/惯量/关节限位/执行器/传感器逐项一致；
   唯一差异是 `gimbal_yaw` 的关节锚点（20.797 mm）。
4. **穿模判定（按"穿模一律判失败"的口径）= 失败，但这是预存问题，不是本次引入**：
   云台底座与底盘壳体在 **零位（yaw=0）就已相互嵌入 1.369 mm**（v5 原样如此）。
   修正后最大嵌入深度 **1.715 mm**（v5 为 **2.135 mm**），嵌入采样点数从 30~33 降到 8~31，**未新增穿模**。
   要消除这 1.4 mm 预存嵌入必须移动云台或底盘，属于"改其他部件"，本次按要求未动，需你决定是否另开一轮。
5. **副作用（必须知情）**：原来正好坐在轴心上的底部座圈，修正后绕新轴公转 **20.935 mm**；
   云台 360° 扫掠包络由 **0.266×0.266×0.233 m** 变为 **0.308×0.308×0.233 m**。
   这是"轴心选谁"的必然代价：CAD 里座圈中心与云台头中心相差 28~34 mm，一根轴无法同时满足两者。
6. **v5 未被修改**，场地团队可继续用它跑评估；切换方式见第 6 节（脚本默认空跑，不写文件）。

---

## 2. 实测：修正前（v5）偏心证据

测量脚本 `measure_yaw_axis.py` / `analyze_seat_slices.py` / `plot_seat_footprint.py`，
数据 `measure_v5_before.json`、`seat_slices_v5.json`、`seat_footprint_v5.png`。
所有数值由编译后的 MuJoCo 模型顶点实测得到，不是从注释推的。

| 量（yaw 连杆系，轴心在原点） | 实测值 |
|---|---|
| yaw 轴锚点（底盘系） | (0.000, 0.000, 0.035) m |
| U 形臂（云台底部）包围盒 x 范围 / 中心 | −66.6 ~ +25.0 mm / **−20.797 mm** |
| 云台头壳体 turret_shell 包围盒 x 范围 / 中心 | −107.4 ~ +38.9 mm / **−34.26 mm** |
| 俯仰轴锚点 | x = −28.102 mm |
| yaw 连杆质心 / 云台合质心 | x = −26.304 mm / **−20.613 mm** |
| 底部座圈（z 6~16 mm 圆柱段）圆拟合中心 | x ≈ +0.2 mm（半径 ≈ 26 mm，拟合残差 ≤ 2.7 mm） |

→ 轴心与"云台底部几何中心/质心"偏心 **20.6~20.8 mm**，判定为**偏心**，按要求修正。

---

## 3. 修正内容与文件清单

**新建（唯一模型改动）**

- `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v6_yawfix.xml`
  由 v5 复制而来，只改两处：① `<mujoco model=...>` 名称与文件头注释；② `gimbal_yaw` 关节新增
  `pos="-0.020797 0 0"`。**v5 文件本身未被触碰。**

**新建（工具与产物，均在 `D:\robomaster project\train_runs\yaw_fix\`）**

- `measure_yaw_axis.py` / `measure_v5_before.json` / `measure_v6_after.json`
- `analyze_seat_slices.py` / `seat_slices_v5.json`
- `plot_seat_footprint.py` / `seat_footprint_v5.png`
- `yaw_sweep_metrics.py` / `sweep_v5_before.json` / `sweep_v6_after.json`
- `penetration_test.py` + `tri_grid.py` / `pen_v5_before.json` / `pen_v6_after.json`
- `physics_sanity.py` / `sanity_v5.json` / `sanity_v6.json`
- `compare_v5_v6.py` / `compare_v5_v6.json`
- `yaw_window_shots.py` / `make_contact_sheets.py` / `shots\*.png` / `shots\compare_*_before_after.png`
- `switch_s1_xml.py`（切换脚本，默认空跑）
- `REPORT.md`（本文件）

**改动既有文件：无。** 项目目录 `D:\robomaster project` 之外未做任何写操作。

**修正后零位复测**（`measure_v6_after.json`）：yaw 轴锚点（底盘系）= (−0.020797, 0, 0.035) m；
U 形臂包围盒中心相对新轴心的偏移 = **0.000 mm**（修正前为 20.797 mm）。

---

## 4. 修正后实测指标（360° 扫掠，步长 2°，共 181 个角度）

扫掠为运动学扫掠（直接设定 qpos），因此覆盖完整 360°；关节自身限位是 ±270°（`range=-4.712389 4.712389`），
限位内的 ±270° 全部包含在扫掠内。

### 4.1 关键点公转半径（mm，越小越接近"原地自转"）

| 材料点 | v5（修正前） | v6（修正后） |
|---|---|---|
| 云台底部 U 形臂几何中心 | **20.797** | **0.001** |
| yaw 连杆质心 | 26.304 | **5.507** |
| 俯仰轴 | 28.102 | **7.305** |
| 云台头壳体中心 | 34.260 | **13.463** |
| 底部座圈中心 | 0.175 | **20.935**（副作用） |

补充：云台（yaw+pitch）合质心只在零位测得，v5 为偏离轴心 **20.613 mm**；v6 轴心就落在该质心旁 0.18 mm 处。

### 4.2 间隙 / 穿模 / 包络

| 指标 | v5（修正前） | v6（修正后） |
|---|---|---|
| 真实网格穿模：云台采样点落入底盘壳体内部的数量 | 30~33（每个角度） | 8~31 |
| 真实网格穿模：最大嵌入深度 | **2.135 mm**（yaw 345°） | **1.715 mm**（yaw 315°） |
| 零位（yaw 0°）嵌入 | 31 点 / 1.369 mm | 31 点 / 1.318 mm |
| 云台↔底盘表面最小间隙（密集表面点云，分辨率 0.37 mm） | 0.028 mm | 0.017 mm |
| 凸包距离（`mj_geomDistance`，仅供对照，含座圈凹槽造成的假重叠） | −8.687 mm（yaw 56°） | −9.006 mm（yaw 216°） |
| 碰撞体间隙（`turret_col` ↔ `base_col`，物理上真正会碰撞的体） | 35.258 mm（恒定） | 35.258 mm（恒定） |
| 云台 360° 扫掠包络（底盘系） | 0.266 × 0.266 × 0.233 m | **0.308 × 0.308 × 0.233 m** |

说明：
- 碰撞体只有 `turret_col` 一个云台碰撞体，它与底盘碰撞盒的 z 向间距不随 yaw 改变，恒为 35.258 mm；
  `mj_geomDistance` 在个别角度对这对 box-box 返回 0.0，是该例程的数值假象（同一对几何在相邻角度均为 35.258 mm）。
- 凸包距离为负是因为 MuJoCo 把网格当凸包处理，底盘壳体的座圈凹槽被凸包填平；因此穿模判定采用**真实三角网格**的射线奇偶内外测试
  （`penetration_test.py`，自检通过：底盘中心点判为内部、上方与远处判为外部），并同时给出密集表面点云间隙。
- 穿模按用户标准判失败，但两版都有、且零位即存在，属预存问题；v6 未新增穿模（最大深度反而更小）。

### 4.3 物理冒烟（带地面，纯 CPU）

| 项 | v5 | v6 |
|---|---|---|
| 静置 600 步后底盘高度 / 倾角 | 0.072543 m / 0.000° | 0.072543 m / 0.000° |
| 接触点数 | 8 | 8 |
| 状态有限（无 NaN） | 是 | 是 |
| yaw 位置执行器跟踪 60° 目标，900 步后误差 | 0.000° | 0.000° |
| yaw 是否在关节限位内 | 是 | 是 |

---

## 5. 真实桌面窗口前后对比图

均为 `mujoco.viewer.launch_passive` 在你本地 Windows 桌面真实打开的窗口，
截图用纯 Python（ctypes 枚举窗口 + PIL `ImageGrab`）按窗口矩形抓取，未运行任何 `capture_*.ps1`。
俯视图相机正对 yaw 轴，洋红十字即轴心。

- `D:\robomaster project\train_runs\yaw_fix\shots\compare_top_before_after.png`（俯视，4 个 yaw 角）
- `D:\robomaster project\train_runs\yaw_fix\shots\compare_front_before_after.png`（前视）
- `D:\robomaster project\train_runs\yaw_fix\shots\compare_iso_before_after.png`（斜视）
- 单张原图：`shots\{top,front,iso}_yaw_{m90,p0,p60,p180}_{before,after}.png`（共 24 张）
- 窗口清单：`shots\manifest_before.json` / `shots\manifest_after.json`（含窗口标题与屏幕矩形）

---

## 6. 切换方式（等场地团队跑完再执行）

`v5` 未被修改，场地团队可继续使用。切换脚本：

```
python D:\robomaster project\train_runs\yaw_fix\switch_s1_xml.py            # 空跑，只打印将改动什么
python D:\robomaster project\train_runs\yaw_fix\switch_s1_xml.py --apply    # 备份 + 改写
python D:\robomaster project\train_runs\yaw_fix\switch_s1_xml.py --revert --apply   # 回滚
```

`--apply` 会先把每个被改文件复制成 `*.YYYYmmdd_HHMMSS.bak` 再替换字符串 `robomaster_s1_v5_phys.xml` → `robomaster_s1_v6_yawfix.xml`。
空跑结果显示将改动 5 个文件（各 1~2 处）：

- `jumper-main\jumper-main\tasks\robomaster\common\assets.py`
- `jumper-main\jumper-main\tools\robomaster\world_track_phys\phys_scenes_v2.py` ← **场地团队正在重写此文件，务必等他们完成**
- `jumper-main\jumper-main\tools\robomaster\world_track_phys\phys_rl_env.py`
- `jumper-main\jumper-main\tools\robomaster\world_track_phys\verify_phys_scenes.py`
- `jumper-main\jumper-main\tools\robomaster\verify_s1_v5_phys.py`

---

## 7. 其他可选轴心（改一个数即可）

| 定义 | 轴心 x（yaw 连杆系） | 修正后云台头中心公转半径 |
|---|---|---|
| **本次采用**：云台底部 U 形臂几何中心（≈云台质心） | −20.797 mm | 13.5 mm |
| 云台头壳体几何中心 | −34.26 mm | 0 mm（但底部座圈公转 34.3 mm） |
| 底部座圈中心（= v5 现状） | 0 mm | 34.3 mm |
| 整个旋转组件包围盒中心（含枪管） | +12.74 mm | 47.0 mm |

如果你要的是"云台头完全原地自转"（轴心 −34.26 mm），告诉我，改 `pos` 一个数即可重跑全部实测与对比图。

---

## 8. 未验证 / 风险

- **未验证**：v6 在 `phys_scenes_v2` / `phys_rl_env` 训练与评估流程中的实际表现（按隔离要求未改动、也未运行场地团队的口径）。
- **未验证**：v6 下的策略指标（学生权重 `student_v9_latency` 的评估结果），因为这会占用 GPU 且与场地团队冲突。
- **未验证**：真机接口（本次不碰真机/ADB/串口）。
- **风险**：修正后云台扫掠包络增大 4.2 cm，底部座圈在底盘顶面上滑动；若后续给云台加碰撞体或做视觉遮挡判断，需重新核对。
- **风险**：云台相机位姿在非零 yaw 下与 v5 不同（这是修正的目的），已训练策略若依赖旧相机轨迹，切换后需要重新评估。
