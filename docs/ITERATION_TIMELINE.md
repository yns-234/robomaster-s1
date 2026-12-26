# RoboMaster S1 MJRL · 完整迭代档案与时间线

本文件把仓库内保留的**建模文件、场景建模数据、物理参数、训练权重、失败复盘证据、评估报告与真机部署链路**按迭代顺序完整串联起来，方便初学者、评审或接手开发的 AI 助手快速看懂“为什么从 v1 进化到现在的样子”。

> **诚实口径说明**：所有指标均来自本仓库实际落盘的 JSON / Markdown 报告与日志，不作夸大。真机部分目前**代码、配置与离线测试就绪，实车尚未验证**（详见 `exports/sim2real_v3/` 与 `docs/wiki/11_阶段性收尾报告.md`）。

---

## 一、机器人建模迭代（`assets/robomaster/`）

| 版本 | 文件 | 关键特征与改动原因 | 相关报告/脚本 |
|---|---|---|---|
| **v1** | `robomaster_s1.xml` | 初始简化几何体，5 自由度等价平面模型（底盘 + 2 轴云台） | `tasks/robomaster/common/assets.py` |
| **v2** | `robomaster_s1_v2.xml` | 优化外观与尺寸比例，作为早期 Stage-B 教师模型（可回滚资产） | `exports/robomaster_flat_v2/` |
| **v3** | `robomaster_s1_v3.xml` | 基于公开 CATIA 预览重构的原始几何体（`ngeom=166`，已标记为被替代原型） | `exports/robomaster_model_v3/`、`tools/robomaster/build_s1_v3_model.py` |
| **v4 (默认)** | `robomaster_s1_v4_cad.xml` | **真实 CAD 外壳降面**：从公开 CATIA 装配体提取 116 体 / 516,536 面 → 降面为 101,220 面（`meshes_v4/`），质量 `3.30 kg`，保持与 v2 相同的 5 关节接口 | `exports/MODEL_FIDELITY.md`、`docs/media/模型_CAD多视角.png` |
| **v5** | `robomaster_s1_v5_phys.xml` | **全物理 6 自由度底盘**：引入 `freejoint` + 4 个独立滚动麦轮（`meshes_v5/`）+ 简化碰撞 + IMU，复用 v4 CAD 外观 | `exports/robomaster_model_v5/phys_verify_report.json`、`tools/robomaster/verify_s1_v5_phys.py` |
| **v6** | `robomaster_s1_v6_yawfix.xml` | 修复偏航轴定义，与真机坐标系/麦轮驱动方向进一步对齐 | `tools/robomaster/verify_yaw_axis_fix.py`、`train_runs/yaw_fix/` |

---

## 二、训练与算法迭代顺序

### 阶段 1：平地麦轮速度跟踪（`robomaster.flat`）
验证底层仿真与 PPO 管线是否跑通。完整保留 3 轮迭代的 `params/` 与最终权重：
1. `logs/robomaster_s1/robomaster.flat/2026-12-20_16-44-12/model_299.pt`
2. `logs/robomaster_s1/robomaster.flat/2026-12-20_17-16-53/model_399.pt`
3. `logs/robomaster_s1/robomaster.flat/2026-12-20_17-41-54/model_599.pt`
- 评估输出：`exports/robomaster_flat_v1/`、`exports/robomaster_flat_v2/`
- v4 CAD 冒烟续训记录：`logs/robomaster_s1_v4_cad/robomaster.flat/2026-12-24_14-23-54/model_0.pt`

### 阶段 2：低维蛇形走廊避障（`robomaster.avoid`，从 3 次失败到成功）
完整保留**失败证据与成功权重**，非常适合学习 RL 排错：
1. **早期 599 轮探索**：`logs/robomaster_s1/robomaster.avoid/2026-12-20_18-39-41/model_599.pt`、`exports/robomaster_avoid_v1/`
2. **v2.3（探索塌缩）**：`logs/robomaster_s1/robomaster.avoid/2026-12-20_19-21-58/model_250.pt` — 加“下一车道中心”引导后 std 迅速塌缩。
3. **v2.4（塌缩复盘）**：`logs/robomaster_s1/robomaster.avoid/2026-12-20_19-34-08/model_200.pt` — 几何排查发现原站距 `0.70 m` 时相邻障碍膨胀圆间距仅 `0~1.4 cm`，1.4% 布局无解；**复盘截图与日志保留在 `exports/robomaster_avoid_v2/live_v24_collapse_evidence/`**。
4. **v2.5（换道悬崖）**：`logs/robomaster_s1/robomaster.avoid/2026-12-20_19-43-49/model_200.pt` — 站距放宽到 `0.95 m` 后仍停在换道点：车道目标阈值跳变造成惩罚悬崖；**证据保留在 `exports/robomaster_avoid_v2/live_v25_switch_stall_evidence/`**。
5. **v2.6（成功收敛）**：`logs/robomaster_s1/robomaster.avoid/2026-12-20_19-52-59/model_799.pt` — 改为连续分段线性蛇形赛车线 `y_ref(x)` + std 下限 `0.35` + 过障奖励 `+2`。标准布局 `11.30 s` 到达，随机 64 局 **64/64（100%）** 成功、0 碰撞/出界/超时。
- 详情报告：`exports/robomaster_avoid_v2/README.md`、`docs/reports/自动避障_训练结果报告_20261224.md`

### 阶段 3：车载相机视觉避障蒸馏（`robomaster.vision_avoid` / `vision_avoid_hard`）
1. **Batch 4b（标准走廊 CNN 学生）**：`exports/robomaster_vision_4b/`
   - 仅用前视相机 `96×54 RGB` 输入（179,715 参数 CNN 学生），从 4a 教师蒸馏。随机 64 局 **64/64（100%）** 成功，平均 `11.27 s`。
2. **Stage B 硬走廊（`robomaster.vision_avoid_hard`）**：`logs/robomaster_s1_v2/robomaster.vision_avoid_hard/2026-12-20_20-55-06/model_799.pt` 与 `exports/robomaster_vision_4c_hard/`
   - 保留 `distill/`、`distill_bc_v1_underfit/`、`distill_v4/`、`distill_v4_dagger/`、`distill_v4_round1..3/` 的全部 `student_best.pt` 与诊断 JSON，可完整对比欠拟合 → BC → DAgger → 增强 DR 的迭代效果。

### 阶段 4：两轴云台指向与动态目标跟踪（`robomaster.gimbal` / `gimbal_track`）
1. **静态目标指向**：保留完整演进 runs
   - `2026-12-20_20-44-32/model_250.pt` → `21-06-31/model_50.pt` → `21-10-56/model_50.pt` → `21-16-07/model_399.pt`（含 `bc_warmup/model_0.pt`）
   - 报告与汇总图：`exports/robomaster_gimbal/`、`docs/media/指标_云台指向.png`
2. **动态目标跟踪（视觉学生蒸馏多轮迭代）**：`exports/robomaster_gimbal_track/`
   - 完整保留 `distill_v4_ss_*`、`distill_v4_vel_round1..38`、`distill_v4_vel6_round1..4`、`distill_v4_vel6_stack2_round1` 全部轮次的 `student_best.pt` 与评估报告 JSON，以及 `eval_round28_64ep/`、`gain_calib/`、`eval_track_teacher.json`。
   - 报告：`docs/reports/云台跟踪_训练结果报告_20261224.md`

### 阶段 5：多地形长距离视觉跟踪与 RMUC-2025 官方场地重建
1. **七大地形场景建模与验证档案（`exports/robomaster_world_track/`）**：
   - `probe/`（初始探针）
   - `scene1_ramps_loop/`（坡道环线）
   - `scene2_stairs_pyramid/`（台阶金字塔）
   - `scene3_ice_scree/`（低摩擦冰面碎石）
   - `scene4_narrow_pillar_maze/`（窄柱迷宫）
   - `scene5_all_terrain_boss/`（全地形综合）
   - `scene6_extreme_gauntlet/`（极限障碍）
   - `scene6v2_staggered_gauntlet/`（交错极限障碍 v2）
   - 外观编码器：`appearance_encoder/encoder.pt`
   - *说明：以上每个场景均保留 `world_scene*.xml`、`report.json`、`run_summary.txt`、`run.log`、`prototypes.npz`、`metrics_series.npz` 及关键阶段截图。*
2. **真物理 v5 多阶段课程迭代（`train_runs/`）**：
   - 教师迭代：`teacher_s1` → `teacher_v2` → `teacher_v3_complex` → `teacher_v4_mixed` → `teacher_v6_spawn`
   - 学生迭代：`student_s1` → `student_realdr` → `student_v3_complex` → `student_v3_hard` → `student_v4_mixed` → `student_v4_hard` → `student_v5_focus` → `student_v6_spawn` → `student_v6_focus` → `student_v7_curve` → `student_v8_long` → `student_v9_latency` → `student_v10_curri1..3`
   - 导出部署成品：`exports/robomaster_world_track_phys/student_v9/`（`actor.onnx` + `actor.onnx.data` + `layout.json`）
3. **RMUC-2025 官方战场重建（`train_runs/rmuc_rebuild/`）**：
   - 保留运行核心 `spec/`、`modules/`、`modules_staging/`、`tools/`、`reports/`、`ref_images/` 及三轮迭代截图 `shots/` → `shots_wave3/` → `shots_final/`。
   - *注：官方赛事规则手册 PDF 属第三方版权文档，未随仓库分发；如需对照请自行前往 RoboMaster 官网下载。*

### 阶段 6：Sim2Real 与真机物理标定 / 部署迭代
| 版本 | 目录 | 核心内容 |
|---|---|---|
| **Sim2Real v1** | `exports/robomaster_sim2real/` | 三档 DR 预设、低维避障 `avoid_onnx/actor.onnx`（最大导出误差 0）、校验报告 |
| **Sim2Real v2** | `exports/robomaster_sim2real_v2/` | 视觉避障 `vision_onnx/actor_vision.onnx`、`config/dr_profiles_v2.json`、四项阶跃响应 CSV（直行/偏航/云台 yaw/云台 pitch）与曲线图、`dr_eval/`、`REAL_ROBOT_PLAN.md`、`RISK_MATRIX.md` |
| **Sim2Real v3** | `exports/robomaster_sim2real_v3/` | 云台跟踪单帧 & 双帧 ONNX（`gimbal_track_onnx_single` / `stack2`）、`REAL_ROBOT_READINESS_AUDIT.md`、离线 29 项测试与 SDK 契约检查 |
| **HAL 与双路线** | `deploy/s1_hal/`、`deploy/robomaster/`、`deploy/route_b/` | `sim`/`mock-real`/`real` 三后端硬件抽象层、三重急停安全状态机、路线 A（官方 SDK/Wi-Fi）、路线 B（ESP32 + SBUS 固件与 PC 适配器） |

---

## 三、开发过程技术文档索引（`train_runs/docs/`）

00. `00_核心指令与总体计划.md`
01. `01_拟真度审计与改进方案.md`
02. `02_调试与建模教学手册.md`
03. `03_本轮训练结果与下一步.md`
04. `04_真机接入与SDK预案.md`
05. `05_拟真栈与真机参数标定.md`
06. `06_真机接入保姆级教程.md`
07. `07_台架标定手册.md`
08. `08_本轮总结与真机路线图.md`
09. `09_感知链路审计与鲁棒性.md`
10. `10_真机接入风险与本轮优化.md`
11. `11_官方场地重建与自修正层.md`
