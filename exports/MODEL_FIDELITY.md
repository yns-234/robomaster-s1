# RoboMaster S1 v4 仿真模型说明（MODEL_FIDELITY）

> 文档生成时间：2026-12-21 01:50（本地时间）。所有数字均对照真实文件核对；标注“待产出”的产物截至本版尚未落盘。
> 仓库：`D:\robomaster project\jumper-main\jumper-main`；产物根：`D:\robomaster project\exports\`。
> 本文件只描述 v4 模型本体；训练/评估指标见 `robomaster_final_report_0750.md`。

## 1. 版本定位（重要）

- **当前交付模型：v4（真实 CAD 装配网格）**，XML：`D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v4_cad.xml`，`meshdir=meshes_v4`（15 个网格文件：12 个 STL 桶 + 3 个程序化装饰 OBJ）。
- **v3 为被放弃原型，不再交付。** v3（`robomaster_s1_v3.xml`）是按公开预览图/零件清单手工重建的 MuJoCo 图元模型，未导入 CATIA 网格；经 v4 真实网格方案替代后，v3 仅作为可回滚资产保留（环境变量 `ROBOMASTER_MODEL=v3` 可回退），不作为对外交付模型。v1（`robomaster_s1.xml`）、v2（`robomaster_s1_v2.xml`）同理保留用于回滚对照。
- 资产默认值：`ROBOMASTER_MODEL` 缺省 `v4`，可回退 `v1` / `v2` / `v3`（见 `tasks\robomaster\common\assets.py`）。

## 2. 几何来源（如实说明）

- **站点来源**：屿双网（ysh3d.com）项目 542976，标题《DJI机甲大师Robomaster S1_CATIA》；内嵌公开 eDrawings Web 预览器：
  `https://oss.ysh3d.com:8443/apifiles/2024-01/20/k2rlmljotnvk8xw4/index.html`（记录于 `robomaster_model_cad\v4_build_manifest.json`）。
- **提取方式**：从该站点**公开预览器**中提取到完整 CATIA 装配几何——**116 个真实网格体、516,536 个三角面**；在 Blender 中降面到 **101,220 个三角面**，分入 12 个 STL 桶；另有 3 个程序化装饰 OBJ（4 块底盘装甲：前/后/左/右每面 1 块玻璃板 + 正中央 1 个青色灯环；另加 U 型臂两侧 2 个青色云台环）。*（2026-12-21 修正：底盘前/后装甲的青色灯环由“左右各 1 个”改为“装甲正中央唯一 1 个”，与真机一致；侧面本来即为居中单环、未动。）*
- **原始 CATIA 压缩包未获取**：原站 CATIA 文件下载 API 返回 401（需登录），压缩包未下载；本模型几何来自站点公开预览器抽取的真实 CATIA 装配网格（经降面处理），不是手工图元近似，也不是“未导入 CATIA 网格”。
- 各 STL 桶源面数 / 目标面数 / 输出面数 / 包围盒误差（mm）见 `v4_build_manifest.json` 的 `buckets` 段；总输出三角面 `total_out_tris = 101,220`。

## 3. 模型结构与接口（对照 `robomaster_s1_v4_cad.xml`）

### 3.1 规模

| 项 | 值 | 说明 |
|---|---|---|
| 网格 mesh 数 | 15 | 12 STL（`meshes_v4\*.stl`）+ 3 OBJ（`armor_ring.obj`、`armor_plate.obj`、`turret_ring.obj`） |
| 几何体 geom 数 | 22 | base_link 12、gimbal_yaw_link 3、gimbal_pitch_link 7（修正前为 26 / base_link 16） |
| 刚体 body 数 | 4（含世界根节点；实体链接 3 个） | `base_link`、`gimbal_yaw_link`、`gimbal_pitch_link` |
| 关节 joint 数 | 5 | `base_x`、`base_y`、`base_yaw`、`gimbal_yaw`、`gimbal_pitch` |
| 执行器 actuator 数 | 5 | `act_bx`、`act_by`、`act_byaw`（速度控制）；`act_gyaw`、`act_gpitch`（位置控制） |
| compile 时间 | 约 0.06 s | MainAgent 提供；六任务零动作冒烟见 `smoke_v4_report.txt` |

### 3.2 质量与惯量

| 链接 | 质量 (kg) | 惯量说明 |
|---|---|---|
| base_link | 2.72 | 包围盒估计（显式 `<inertial>`，diaginertia 给定） |
| gimbal_yaw_link | 0.33 | 包围盒估计 |
| gimbal_pitch_link | 0.25 | 包围盒估计 |
| **合计** | **3.30** | 与官方约 3.3 kg 量级一致；惯量为包围盒估计，非实测 CAD 惯量 |

### 3.3 关节 / 限位 / 执行器接口

- 关节命名、限位、执行器命名与 **v2 / v3 完全一致**，既有策略、域随机化、评估代码可直接复用。
- `gimbal_yaw`：hinge，+Z 轴，限位 ±4.712389 rad（±270°）。
- `gimbal_pitch`：hinge，+Y 轴，限位 −0.418879 ~ 0.715585 rad（−24° ~ +41°）。
- 执行器控制范围：`act_gyaw` ±4.363323 rad；`act_gpitch` −0.349066 ~ 0.610865 rad；底盘 `act_bx/by/byaw` 为速度控制（参数见 XML `<actuator>` 段）。

### 3.4 关键位姿（m）

| 量 | 值 | 来源 |
|---|---|---|
| base_link 落地高度 z | 0.073610 | XML `<body name="base_link" pos="0 0 0.073610">` |
| yaw pivot（base_link 系） | (−0.027303848, 0, 0.035) | XML `gimbal_yaw_link` pos |
| pitch 相对 yaw 偏移 | (−0.000797886, 0, 0.084258286) | XML `gimbal_pitch_link` pos |
| 整机高度 | 约 0.268 m（天线顶端 0.342 m） | CAD 实测（MainAgent 提供） |
| 底盘占地 | 0.337 × 0.229 m | CAD 实测（MainAgent 提供） |

### 3.5 相机挂点

- 挂点链接：`robot/gimbal_pitch_link`（相机随机载俯仰一起转动），常量 `CAMERA_PARENT_BODY`（`tasks\robomaster\common\constants.py`）。
- 挂点位置 `CAMERA_POS_IN_HEAD = (0.068, 0.0, 0.050)`（pitch_link 系，m）。
- CAD 镜片实测中心 (0.061, 0, 0.0375)，镜片前端 x=0.067；相机挂点相对镜片前端前移 1 mm、相对镜圈顶部抬高约 1 mm，使 CAD 炮管只留在 10° 视场底部、不遮挡前方障碍。

## 4. 冒烟结果（六任务零动作）

报告：`D:\robomaster project\exports\robomaster_model_cad\smoke_v4_report.txt`（六任务 2 env 零动作，全部 SMOKE_OK）：

| 任务 | 结果 | 观测形状（actor / teacher / critic 等） |
|---|---|---|
| `robomaster.gimbal` | SMOKE_OK | actor (2,10)、critic (2,10) |
| `robomaster.gimbal_track` | SMOKE_OK | actor (2,10)、teacher (2,10)、critic (2,10)、proprio (2,2) |
| `robomaster.avoid` | SMOKE_OK | actor (2,27)、critic (2,30) |
| `robomaster.vision_avoid` | SMOKE_OK | actor (2,3,54,96)、teacher (2,27)、critic (2,30) |
| `robomaster.vision_avoid_hard` | SMOKE_OK | actor (2,33)、teacher (2,33)、critic (2,36) |
| `robomaster.flat` | SMOKE_OK | actor (2,9)、critic (2,12) |

## 5. 已知限制与未验证项

1. **不能开火**：模型无射击/弹丸执行器，不模拟发射与命中。
2. **无物理传感器**：仿真内无真实相机噪声建模、无 IMU、无电机电流/力矩反馈；观测噪声/偏置仅来自域随机化预设，未按真机标定。
3. **惯量为包围盒估计**：质量分配与转动惯量由显式 `<inertial>` 给定，非 CAD 实测惯量；动力学仿真结果与真机会有偏差。
4. **轮子未做独立滚子铰链**：麦轮在模型中为刚性轮，未建模独立滚子转动/侧滑滚压细节。
5. **网格来自公开预览器抽取并降面**：516,536 → 101,220 三角面；小特征、薄壁、细节缝隙在降面后可能简化；各桶包围盒误差（mm）见 manifest。
6. **原始 CATIA 压缩包未获取**：下载 API 401 需登录，未拿到原始 CATPart/CATProduct 文件；当前几何基于公开预览器提取的装配网格。
7. **真机未验证**：adb / root / 串口均未执行；模型尚未在实体 S1 上闭环验证。真机阶段前需完成支架悬空核对方向符号、地面低速标定、限速与急停预案。

## 6. 相关工程改动（与总报告“问题与修复”对应）

以下改动同时记录在 `robomaster_final_report_0750.md` 第 4 节：

- **(a) `gimbal_track` 目标球摆放修复**：原目标球放在 z=0.08，算出来为负高度、埋在地板下，机载相机完全看不到目标球（旧视觉学生 BC 长期卡在约 40°）；现改为沿云台俯仰轴 pivot 从模型动态读取 body 链（v2/v3 pivot (0.02, 0, 0.215)，v4 CAD ≈ (−0.0281, 0, 0.1929)），沿视线方向放置目标球；pitch 包络改为 [−15°, 0°]（mid −6°，amp 9–11°），球半径 0.09 → 0.14 m。
- **(b) 关闭镜像 DR**：`gimbal_track` 训练 `mirror_prob=0.0`（镜像会翻转目标左右而 yaw 标签不变 → 约 12% 错样本），并减小几何 DR（translate 2 px、rotate 1.5°、radial ±0.10、noise 6.0）。
- **(c) 学生网络加 proprio 与 residual-proprio**：输入 224×126；2 维 proprio（云台编码器角度，真实 S1 有）；输出 = proprio + 残差（residual-proprio 结构）。
- **(d) 回放缓冲 uint8 存图**：20k × 3 × 126 × 224 若用 float32 约 6.8 GB，会撑爆 8 GB 卡；缓冲内图像以 uint8 存储。
- **(e) 资产默认 v4**：`ROBOMASTER_MODEL=v4`（缺省），可回退 v2/v3/v1。
- **(f) 装甲灯环修正（2026-12-21）**：原 v4 把底盘前/后装甲各做成左右 2 套“玻璃板+圆角矩形灯环”（y=±0.071），共 6 套装甲装饰；真机为 4 块底盘装甲、每块装甲只有正中央 1 个灯环（S1 用户手册：“底盘主体的四个装甲……每个装甲均有 1 圈由多个 LED 组成的灯条”）。现 `armor_geoms()` 前/后各只保留 1 套，位置 y=0.00000、z=-0.00200（即 CAD 前/后装甲板正中央）；灯环/玻璃板网格 `armor_ring.obj`、`armor_plate.obj` 尺寸不变（外轮廓 64×38 mm、环带宽 4.5 mm）；侧面（原本居中单环）与 U 型臂云台环、其余 12 个 STL 桶全部未改。改动文件：`assets\robomaster\robomaster_s1_v4_cad.xml`（修改）、`tools\robomaster\build_s1_v4_cad.py`（修改，复现用）、`tools\robomaster\render_s1_v4_preview.py`（新增，预览渲染）。修改前后对比图：`exports\robomaster_model_cad\previews\armor_center_ring\compare_front_before_after.png`、`compare_rear_hero_before_after.png`。
- **(g) 云台底部 yaw 轴心修正（2026-12-21）**：原 `gimbal_yaw_link` 原点取 CATIA 零件放置矩阵原点 `(-27.3038, 0, 35) mm`，旋转时绕整车中心画圈；真实转轴为 U 型臂底圈几何中心 `(0, 0, 35) mm`（原始 CAD 底圈 z=35 mm 切片中点 (0,0) 核实）。现 body 轴心改为 `(0,0,0.035)`，并对 uarm/rings/惯量/pitch 子体加 `(-0.027303848,0,0)` 局部补偿，使**零位全部 22 个 geom 世界 AABB 最大差仅 3.47e-15 mm**、质量/关节/执行器/网格全不变；座圈中心轨迹半径 27.3038 mm → **0.0000 mm**，最大偏离 54.6077 mm → 0。仅改 `assets\robomaster\robomaster_s1_v4_cad.xml`、`tools\robomaster\build_s1_v4_cad.py`，新增 `tools\robomaster\verify_yaw_axis_fix.py`；对比图与 JSON 在 `exports\robomaster_model_cad\previews\yaw_axis_center_fix\`（`compare_top_before_after.png`、`compare_front_before_after.png`、`yaw_axis_validation.json`）。

## 7. 产物与对照文件清单（绝对路径）

- XML：`D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v4_cad.xml`
- 网格：`D:\robomaster project\jumper-main\jumper-main\assets\robomaster\meshes_v4\`（15 个文件）
- 构建清单：`D:\robomaster project\exports\robomaster_model_cad\v4_build_manifest.json`
- 网格元数据：`D:\robomaster project\exports\robomaster_model_cad\meshes_meta.json`
- 冒烟报告：`D:\robomaster project\exports\robomaster_model_cad\smoke_v4_report.txt`
- 预览/对比图：`D:\robomaster project\exports\robomaster_model_cad\previews\`（实际文件：`front.png`、`rear.png`、`top.png`、`side_left.png`、`close_turret.png`、`hero_frontleft.png`、`hero_frontright.png`、`v4_contact_sheet.png`、`cam_neutral.png`、`cam_pitch_up.png`、`cam_yaw_left.png`、`cam_raised.png`、`v4_vision_hard_obs.png`）
- v3 原型（已放弃，仅回滚对照）：`D:\robomaster project\exports\robomaster_model_v3\`
