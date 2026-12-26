# RoboMaster S1 v3 精细外观模型（2026-12-21）

## 结论
- 已生成并通过 MuJoCo 加载与阶段 A/B/C 环境冒烟：`assets/robomaster/robomaster_s1_v3.xml`（26972 字节）。
- 参考来源：屿双网 DJI RoboMaster S1 CATIA 模型公开预览（https://ysh3d.com/project/542976）；原站 CATIA 文件需登录下载，本机无 CATIA/FreeCAD，因此本模型为**按公开预览手工重建的高细节 MuJoCo 图元模型**，不是 CATIA 网格导入。
- 旧 `robomaster_s1.xml`（v1）与 `robomaster_s1_v2.xml`（v2）原封不动保留，可随时回滚。

## 外观升级
- 分层斜切底盘、前鼻/后斜坡、侧裙、挡泥板、侧/正面青色装甲灯框。
- 后部铜色电池仓与散热条。
- 四麦轮：轮毂、橙色装饰环、内轮辋、中心盖、轴，每轮 12 条斜向滚筒（共 48 条）。
- 云台：yaw 基座/底座环、U 型底梁+左右立臂+枢轴青色环+端盖、炮塔核心/下颚/后散热板/侧板/顶盖/黑色散热栅。
- 炮塔：左侧相机盒与镜片、右侧传感器盒、炮管护套、深色炮管、橙色炮口双孔。
- 后上方两根带 4 圈弹簧底座的倾斜天线。

## 保留的功能接口（与 v2 完全一致）
- 5 个关节：`base_x`, `base_y`, `base_yaw`, `gimbal_yaw`, `gimbal_pitch`。
- 5 个执行器：`act_bx`, `act_by`, `act_byaw`（速度控制）；`act_gyaw`, `act_gpitch`（位置控制）。
- 机械限位：yaw ±270°（±4.712389 rad），pitch −24°~+41°（−0.418879~0.715585 rad）；控制限位同上不变。
- 总质量 3.30 kg（base_link 2.72 kg / gimbal_yaw_link 0.33 kg / gimbal_pitch_link 0.25 kg，显式 `<inertial>`）；对应官方约 3.3 kg。
- 刚体命名保持 `base_link`、`gimbal_yaw_link`、`gimbal_pitch_link`，相机由任务场景按既有挂点挂到 `robot/gimbal_pitch_link`。
- 166 个几何体（v2 为 9 个）；均为视觉/接触图元，质量与惯量仍由显式 inertial 决定。

## 冒烟结果（2026-12-21 01:10）
| 检查 | 结果 |
|---|---|
| `MjModel.from_xml_path` | OK；nbody=4, ngeom=166, njoint=5, nu=5, mass=3.30 kg |
| 关节/执行器名称 | 与 v2 完全一致 |
| `robomaster.vision_avoid_hard`（2 env，cuda:0） | cfg 4.34s / env 1.19s / reset+3 step OK（SMOKE_OK） |
| `robomaster.gimbal`（1 env） | 5.02s build/reset/step OK |
| `robomaster.gimbal_track`（1 env） | 0.23s build/reset/step OK |
| `robomaster.avoid`（1 env） | 0.39s build/reset/step OK |

## 仍未完成 / 限制
- 尚未把 v3 设为任务默认模型（待 Organizer 在阶段 A/B/C 复验后切换；旧 v2 保留回滚）。
- 未导入 CATIA 的 CATPart 网格；外观为程序化图元近似，细节密度低于原 CATIA 装配体。
- 平面 5-DoF 简化底盘（轮子不单独转动、无射击执行器）沿用 v1/v2 架构，未新增物理自由度，以保证既有策略/域随机化/评估完全兼容。

## 产物
- `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v3.xml`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\build_s1_v3_model.py`
- `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\render_s1_v3_preview.py`
- `D:\robomaster project\exports\robomaster_model_v3\compare_v2_v3_hero.png`
- `D:\robomaster project\exports\robomaster_model_v3\v3_multiview.png`
- 单视角：`v2_hero/side/front/top.png`、`v3_hero/side/front/top.png`