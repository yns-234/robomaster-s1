# 02 · 机器人 ↔ RMUC 战场 接触物理标定参数（headless 微实验实测）

## 1. 任务与边界

本子任务只做**接触参数研究与数值微实验**，为后续建模子任务提供可直接粘贴的 geom 接触属性。

- 工作根目录：`D:\robomaster project\train_runs\rmuc_rebuild\`
- 指定 Python（唯一）：`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`（MuJoCo 3.11.0，Python 3.12.16）
- 红线遵守（CONTRACT §0）：
  - 未修改任何既有建模代码；只读参照 `robomaster_s1_v5_phys.xml`、`phys_scenes_v2.py`、`mecanum_physics.py`。
  - **全程 headless**：只 `MjModel.from_xml_string` + `MjData` + `mj_step`；未创建 viewer、未创建 `Renderer`、未开桌面窗口、未做 GPU 渲染。
  - 未触碰真机 / ADB / 串口；未安装新软件包。
- 目标：机器人-场地接触**稳态最大穿透深度 < 1 mm**，无持续嵌入；**不得靠把接触调软让车陷地**取巧。

## 2. MuJoCo 接触参数如何影响穿透（机制说明，附官方文档）

> 官方文档：
> - XML Reference · geom 属性：https://mujoco.readthedocs.io/en/stable/XMLreference.html#geom
> - Modeling · Solver parameters（solref / solimp / 阻抗模型）：https://mujoco.readthedocs.io/en/stable/modeling.html
> - margin / gap 定义：https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom-margin

MuJoCo 接触是**软接触弹簧-阻尼约束**，穿透深度由接触刚度、阻尼与约束阻抗共同决定。

### 2.1 `friction`（滑动 / 滚动 / 扭转三系数）
- 第 1 系数 `sliding`：库仑滑动摩擦系数（切平面两轴）；第 2 `rolling`：滚动阻力；第 3 `torsional`：绕法向的扭转摩擦。顺序与项目既有代码一致。
- 摩擦系数只决定**切向牵引力/滑动阻力**，不改变法向穿透深度；法向穿透由 solref/solimp 决定。
- 麦轮 geom 滑动摩擦刻意取极低（0.01），真实牵引由 `MecanumMuJoCoDriver` 按接触法向力在滚子方向施加（见 `mecanum_physics.py`）。

### 2.2 `solref`（参考刚度/阻尼，正格式 `[timeconst, dampratio]`）
- 正格式（两数皆正）：时间常数 `timeconst` 与阻尼比 `dampratio`，等价一个质量-弹簧-阻尼谐振子。
- 约束空间刚度 `k ∝ 1/(timeconst²·dampratio²)`，阻尼 `b ∝ 1/timeconst`。
- **静止穿透深度近似**（阻抗 d 为常数时）：
  `r = a_u · (1 − d) · timeconst² · dampratio²`
  其中 `a_u` 为未约束加速度（≈ g = 9.81 m/s²）。即：**timeconst 越大 → 弹簧越软 → 稳态穿透越深；dampratio=1 为临界阻尼**。
- 稳定性约束：`timeconst ≥ 2·dt`（refsafe 钳制）；本仿真 `dt=0.002 s`，故 `timeconst ≥ 0.004 s`。推荐 `0.008 s` 留有余量。
- 负格式（`-stiffness, -damping`）直接指定刚度/阻尼，主要用于恢复系数辨识；成对 geom 混格式会触发回退默认，本方案统一正格式。

### 2.3 `solimp`（阻抗函数，5 元素 `[d0, dw, width, midpoint, power]`）
- 阻抗 `d ∈ (0,1)` 表示约束“产生力的能力”：`d` 大 = 强约束，`d` 弱 = 弱约束。
- `d0`：零穿透时阻抗；`dw`：最大穿透处阻抗；`width`：阻抗从 d0 过渡到 dw 的穿透区间；`midpoint/power`：sigmoid 形状。
- 由静止穿透公式，`dw` 越接近 1，`(1−d)` 越小，稳态穿透越浅。推荐 `dw=0.99`。

### 2.4 `margin` / `gap`
- `margin`：接触检测距离阈值。两 geom 间距 ≤ margin 即纳入 `data.contact`；约束残差 `r = dist − margin`。
- **margin>0 会让接触提前激活**：实测在平面上 margin=1 mm 时车体被“托举”悬空约 1.99 mm，margin=0.5 mm 悬空约 0.97 mm（见 §5 C3/C7）。平地/行驶面 margin 必须取 0。
- `gap`：生成“非激活接触”仅供自定义计算，不参与求解；本场景不用。

### 2.5 `condim`（接触维数）
- 1 = 仅法向；3 = 法向 + 两切向摩擦；4 = 加扭转；6 = 再加两滚动维。
- 麦轮平面牵引由驱动层处理，`condim=3` 足够且最省求解成本；与既有 S1 模型一致。

### 2.6 `contype` / `conaffinity`
- 位掩码：接触成立当且仅当 `contype(g1) & conaffinity(g2)` 与反向均非零。
- 所有实体 geom 取 `1/1`（CONTRACT §3）；纯可视几何取 `0/0`。

## 3. 既有模型接触参数盘点（只读）

| 位置 | geom | friction（滑/滚/扭） | solref | solimp | margin | condim |
|---|---|---|---|---|---|---|
| `robomaster_s1_v5_phys.xml` | `wheel_*_col`（4 麦轮） | 0.01 / 0.0005 / 0.0001 | 0.015 1 | 0.95 0.99 0.001 | 0 | 3，priority=2 |
| 同上 | `base_col` / `bumper_*_col` | 0.4 / 0.005 / 0.0001 | 未覆盖（走默认 0.02 1） | 未覆盖（默认） | 0 | 3 |
| `phys_scenes_v2.py` | `floor` plane | 1.0 / 0.005 / 0.0001 | 默认 0.02 1 | 默认 0.9 0.95 0.001 0.5 2 | 0 | 3 |
| 同上 | 围挡 / 障碍 / mover | 0.45–0.6 / 0.005 / 0.0001 | 默认 | 默认 | 0 | 3 |

现状：场地静态面走 MuJoCo 默认软接触（`timeconst=0.02, dw=0.95`）。`03_contact_probe.md` 在 scene 101 实测障碍流峰值 2.658 mm、7 起持续嵌入，与“默认接触偏软、个别离群接触穿透偏大”一致。

## 4. 微实验设置

脚本：`tools/phys_params/penetration_microtest.py`；结果：`tools/phys_params/microtest_results.json`。

- 仿真：`dt=0.002 s`，重力 `0 0 -9.81`，积分器 `implicitfast`，共 1500 步（3.0 s）；前 600 步（1.2 s）为静置暖机，不计入稳态统计。
- 被测体（两类）：
  - **rigid**：单 freejoint 方块，质量 3.30 kg（S1 总质量），半尺寸 0.120 × 0.094 × 0.065 m。
  - **chassis4**：base_link 2.16 kg + 4 个铰链轮各 0.14 kg，轮半径 0.057543 m、轮半宽 0.01931 m，轮位与既有 S1 XML 一致。
- 两种出生场景：
  - `drop`：从 10–13 cm 自由释放，测最坏落地冲击尖峰 + 静置后稳态。
  - `rest`：按标称静止高度零速出生，测正常 episode 出生真正看到的稳态。
- 每步遍历 `data.contact`，筛出“地面 ↔ 被测体”接触对，读取 `contact.dist`（正=间隙，负=穿透）。
- 统计量：稳态 `dist` 均值/标准差/最小/最大、静止 COM 高度、下陷量（期望高度 − 实测高度）、稳态垂直速度标准差（抖动代理）、整段最大穿透、>1 mm 嵌入步数、持续嵌入标志。
- 7 组 solref/solimp/margin 组合（地面与被测体两侧同策略，等优先级按 solmix 加权平均）。

## 5. 实测结果（headless，数字落盘于 `microtest_results.json`）

### 5.1 `rest` 场景（标称零速出生，正常 episode 口径）

| 组合 | 策略 | 体 | 峰值穿透 mm | 稳态穿透 mm | 下陷/悬空 mm | 稳态 dist std mm | 持续嵌入 |
|---|---|---|---|---|---|---|---|
| C1_default | solref 0.02 1 · solimp 0.9 0.95 0.001 0.5 2 · mg0 | rigid | 0.175 | 0.108 | +0.108 下陷 | 0.000 | 否 |
| C1_default | 同上 | chassis4 | 0.180 | 0.124 | +0.127 下陷 | 0.000 | 否 |
| C2_s1_wheel | solref 0.015 1 · solimp 0.95 0.99 0.001 · mg0 | rigid | 0.111 | 0.000 | 0.000 | 0.000 | 否 |
| C2_s1_wheel | 同上 | chassis4 | 0.111 | 0.000 | +0.003 下陷 | 0.000 | 否 |
| C3_stiff_margin1mm | solref 0.008 1 · solimp 0.95 0.99 … · **mg 0.001** | rigid | 0.000 | 0.000 | **−1.991 悬空** | 0.000 | 否 |
| C3_stiff_margin1mm | 同上 | chassis4 | 0.000 | 0.000 | **−1.987 悬空** | 0.000 | 否 |
| **C6_stiff_margin0** | **solref 0.008 1 · solimp 0.95 0.99 0.001 0.5 2 · mg0** | rigid | **0.063** | **0.009** | +0.009 下陷 | 0.000 | 否 |
| **C6_stiff_margin0** | 同上 | chassis4 | **0.061** | **0.010** | +0.013 下陷 | 0.000 | 否 |
| C7_s1wheel_margin0.5mm | solref 0.015 1 · solimp 0.95 0.99 … · **mg 0.0005** | rigid | 0.000 | 0.000 | **−0.970 悬空** | 0.000 | 否 |
| C7_s1wheel_margin0.5mm | 同上 | chassis4 | 0.000 | 0.000 | **−0.962 悬空** | 0.000 | 否 |
| C4_hard_direct | solref -600 30（直接格式探针）· mg0 | rigid | 0.162 | 0.053 | +0.053 下陷 | 0.000 | 否 |
| C4_hard_direct | 同上 | chassis4 | 0.162 | 0.061 | +0.064 下陷 | 0.000 | 否 |
| C5_soft（反例） | solref 0.04 1 · solimp 0.5 0.6 … · mg0 | rigid | **1.570** | **1.570** | **+1.570 下陷** | 0.000 | **是** |
| C5_soft（反例） | 同上 | chassis4 | **1.817** | **1.817** | **+1.820 下陷** | 0.000 | **是** |

### 5.2 `drop` 场景（自由释放冲击尖峰；暖机后稳态与 §5.1 一致）

| 组合 | rigid 峰值 mm | chassis4 峰值 mm | 备注 |
|---|---|---|---|
| C1_default | 8.180 | 4.319 | 冲击尖峰，暖机后回落至 0.11–0.12 mm |
| C2_s1_wheel | 6.304 | 3.074 | 暖机后 0.000 mm |
| C3_stiff_margin1mm | 1.169 | 0.000 | 含 1 mm 接触壳 |
| C6_stiff_margin0 | 3.431 | 1.233 | 暖机后 0.009–0.010 mm |
| C7_s1wheel_margin0.5mm | 4.248 | 2.842 | 含 0.5 mm 接触壳 |
| C4_hard_direct | 8.379 | 4.434 | 直接格式探针 |
| C5_soft | 12.751 | 7.632 | 反例，持续嵌入 |

### 5.3 读数结论
- **所有推荐组合稳态窗口内 `dist` 标准差与垂直速度标准差均为 0**，未观察到接触抖动 / chatter。
- 稳态穿透随 `timeconst²` 与 `(1−dw)` 增大而增大，与 §2.2 公式趋势一致；C5 软接触稳态嵌入 1.57–1.82 mm 并下陷，**证实“调软取巧”不达标**。
- `margin>0` 不减小真实穿透，而是把车体顶起形成 0.97–1.99 mm 悬空（standoff），平地表面不应使用。
- 落地冲击尖峰（drop 前几百步）是软接触弹簧的正常瞬态；正常 `rest` 出生口径下，推荐组合峰值 ≤ 0.063 mm、稳态 ≤ 0.010 mm。

## 6. 推荐配置（最小穿透）及其代价

### 6.1 推荐策略
- **静态场地表面**（大地板 / 地胶 / 围挡 / 高地 / 坡道 / 建筑外壳 / 可移动道具）：**P_static_C6**
  - `solref="0.008 1"`，`solimp="0.95 0.99 0.001 0.5 2"`，`margin="0"`，`condim="3"`，`contype="1" conaffinity="1"`。
  - 实测（rest）：稳态穿透 0.009–0.010 mm，峰值 0.061–0.063 mm，下陷 ≤ 0.013 mm，无悬空、无嵌入、无抖动。
- **机器人麦轮**：保留既有生产值 **P_wheel_C2**
  - `friction="0.01 0.0005 0.0001"`，`solref="0.015 1"`，`solimp="0.95 0.99 0.001"`，`margin="0"`，`condim="3"`，`priority="2"`。
  - 实测稳态穿透 0.000 mm；牵引由驱动层按接触力施加，不依赖 geom 滑动摩擦。
- **机器人车体包络**：C2 档 `solref="0.015 1"`，`solimp="0.95 0.99 0.001 0.5 2"`，`margin="0"`，`condim="3"`，摩擦 0.4。
- **禁止** C5 式软接触（长 timeconst + 低阻抗）。

### 6.2 代价与权衡（如实交代）
- 接触偏硬（`timeconst=0.008`、`dw=0.99`）会让碰撞 impulse 更直接：高速撞障时反弹与车体冲击略大于默认软接触；S1 实测速度 ≤ 0.5 m/s，该代价可接受。
- 若集成后出现接触抖动 / 高频震荡，**优先把 `timeconst` 放宽到 0.015**（C2 档，已实测 0 稳态穿透），不要下调 `dw` 或加大 margin。
- `margin=0` 意味着不预留 speculative-contact 壳；高速移动件若出现漏检接触，可单独试 `margin=0.0005`，但必须复核是否产生悬空（参照 C7 的 0.97 mm standoff）。
- 本微实验未复现真实麦轮滚子几何与挂臂，斜碰、高速颠簸下的最终穿透需在集成场景用 `03_contact_probe` 复核。

## 7. 分表面参数表（可直接粘贴）

完整机读表（含每项 `value / rationale / source`）：`tools/phys_params/contact_params.json`。
下表 `friction` 顺序 = [滑动, 滚动, 扭转]。

| 表面 | friction | solref | solimp | margin | condim | contype/affinity |
|---|---|---|---|---|---|---|
| 大地板 plane | 0.9 0.005 0.0001 | 0.008 1 | 0.95 0.99 0.001 0.5 2 | 0 | 3 | 1 / 1 |
| 官方地胶 | 0.85 0.005 0.0001 | 0.008 1 | 0.95 0.99 0.001 0.5 2 | 0 | 3 | 1 / 1 |
| 钢板围挡 | 0.5 0.005 0.0001 | 0.008 1 | 0.95 0.99 0.001 0.5 2 | 0 | 3 | 1 / 1 |
| 高地表面 | 0.7 0.005 0.0001 | 0.008 1 | 0.95 0.99 0.001 0.5 2 | 0 | 3 | 1 / 1 |
| 坡道面 | 0.8 0.005 0.0001 | 0.008 1 | 0.95 0.99 0.001 0.5 2 | 0 | 3 | 1 / 1 |
| 建筑外壳 | 0.5 0.005 0.0001 | 0.008 1 | 0.95 0.99 0.001 0.5 2 | 0 | 3 | 1 / 1 |
| 可移动道具 | 0.45 0.005 0.0001 | 0.008 1 | 0.95 0.99 0.001 0.5 2 | 0 | 3 | 1 / 1 |
| 机器人麦轮 | 0.01 0.0005 0.0001 | 0.015 1 | 0.95 0.99 0.001 | 0 | 3 | 1 / 1（priority=2）|
| 机器人车体 | 0.4 0.005 0.0001 | 0.015 1 | 0.95 0.99 0.001 0.5 2 | 0 | 3 | 1 / 1 |

可粘贴 geom 属性串（静态表面示例，以大地板为例）：

```xml
<geom name="floor" type="plane" size="25 25 0.1"
      contype="1" conaffinity="1" condim="3"
      friction="0.9 0.005 0.0001"
      solref="0.008 1" solimp="0.95 0.99 0.001 0.5 2" margin="0"/>
```

麦轮示例：

```xml
<geom name="wheel_fl_col" type="cylinder" size="0.057543 0.019310" euler="1.5707963 0 0"
      priority="2" contype="1" conaffinity="1" condim="3"
      friction="0.01 0.0005 0.0001"
      solref="0.015 1" solimp="0.95 0.99 0.001" margin="0"/>
```

## 8. official / assumption 对照

| 项 | 取值依据 | 标注 |
|---|---|---|
| solref / solimp / margin / condim 推荐值 | 本目录 headless 微实验实测 + MuJoCo 官方文档 | `microtest` + `official` |
| 既有麦轮摩擦 0.01、车体摩擦 0.4、道具摩擦 0.45 | 既有 S1 XML / 场景代码（只读） | `existing_code` |
| 各材料滑动 μ（地胶 0.85、钢板 0.5、高地 0.7、坡道 0.8、建筑 0.5、地板 0.9） | 规则手册未给摩擦系数，按材料工程经验估计 | `assumption` |
| 车体/障碍几何质量、尺寸 | 既有 S1 XML 与 `spec/field_spec.json` | `existing_code` / `official`（spec） |

> 说明：MuJoCo 官方手册不提供“RMUC 材质摩擦系数”；上表滑动 μ 均为工程估计，真机牵引若有偏差应优先标定滑动 μ，不要改动接触刚度/阻抗。

## 9. 风险与未解决问题

1. **微实验为简化模型**：单刚体 / 4 轮近似，未含真实麦轮滚子斜齿、挂臂、云台与 IMU；曲面 mesh、hfield 起伏面的接触参数未在本轮覆盖。
2. **集成后未复测**：本任务未改场景代码，未把推荐参数写进集成场景；`03_contact_probe` 观测到的 2.658 mm 障碍流峰值 / 7 起嵌入，需在参数落地后复跑探针验证是否降到 < 1 mm。
3. **摩擦系数未真机标定**：各表面 μ 为 assumption；若真机打滑或牵引过大，优先调 sliding μ。
4. **直接格式 solref 混配风险**：成对 geom 若一侧正格式、一侧负格式会回退默认；本方案统一正格式，新增 geom 不得混用 `-stiffness` 写法。
5. **高速冲击未压测**：drop 尖峰最高 12.75 mm（反例），推荐组合 drop 尖峰 1.2–3.4 mm；更高速度或大质量道具碰撞下的穿透需专项探针。
6. **警告观测**：探索性运行中 MuJoCo 默认 stderr 出现过 solref 格式相关警告；最终方案两侧统一正格式、同策略，不触发混格式回退。稳态指标（穿透/下陷/抖动）不受该警告影响。

## 10. 交付清单

- `D:\robomaster project\train_runs\rmuc_rebuild\tools\phys_params\contact_params.json` — 分表面推荐参数表（value + rationale + source + 可粘贴属性串）
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\phys_params\penetration_microtest.py` — headless 穿透微实验脚本（7 组合 × 2 被测体 × 2 出生场景）
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\phys_params\microtest_results.json` — 微实验实测数字落盘
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\02_contact_params.md` — 本报告
