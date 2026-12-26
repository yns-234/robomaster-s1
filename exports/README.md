# RoboMaster S1 具身智能全路线 · 阶段总结（2026-12-20）

> 本轮按“4a 蛇形避障训练 → 评估/视频/汇总图 → Batch 4b 摄像头视觉 → Sim2Real + 真机部署准备”四阶段连续推进并全部落盘。
> 仓库：`D:\robomaster project\jumper-main\jumper-main`；产物根目录：`D:\robomaster project\exports\`。

## 一、总览

| 阶段 | 状态 | 核心结果 | 交付目录 |
|---|---|---|---|
| 1. 4a-v2.6 蛇形避障 | **完成** | 标准布局 11.30 s 到达终点；随机 64 局 **100% 成功**、0 碰撞/出界/超时；799 轮训练收敛 | `exports\robomaster_avoid_v2\` |
| 2. Batch 4b 摄像头视觉 | **完成** | S1 前视相机 96×54 RGB 观测 + 179,715 参数 CNN 学生；150 轮 BC 蒸馏；随机 64 局同样 **100% 成功**（11.27 s） | `exports\robomaster_vision_4b\` |
| 3. Sim2Real + 真机部署准备 | **完成（仅准备，不碰真机）** | 三档 DR 预设、ONNX 导出+校验全过（max diff 0）、PC↔ESP32 SBus 桥接骨架、安全急停与标定清单 | `exports\robomaster_sim2real\` |

## 二、各阶段思路与流程

### 阶段 1：4a 蛇形走廊避障（从 3 次失败到第 4 次成功）
- 任务：5 个左右交错障碍（x=0.90/1.85/2.80/3.75/4.70 m，走廊 |y|≤0.62 m），到达 x=5.15 m 终点线。
- 迭代记录：
  1. **v2.3（19-29-57）**：加“下一车道中心”引导 + 熵 0.02 → 130 轮探索 std 0.93→0.31，塌缩。
  2. **v2.4（19-34-08）**：探索 std 下限 0.35 + 引导 -4 → 仍停在 x≈0.99；几何排查发现**原站距 0.70 m 时相邻障碍膨胀圆间距仅 0~1.4 cm，1.4% 布局无解**。
  3. **v2.5（19-43-49）**：站距改为 0.95 m、侧偏 0.30、加过障 +2 → 仍停在换道点：车道目标阈值跳变造成**惩罚悬崖**。
  4. **v2.6（19-52-59，成功）**：改为**连续分段线性蛇形赛车线** y_ref(x) + std 下限 0.35 + 过障 +2 → 第 137 轮首次到达终点，272 轮 ~96%，799 轮稳定（mean reward 65.86）。
- 训练全程可视化：实时 MuJoCo 窗口（64 台小车）+ 每 8 s 训练看板 + 50/100 轮里程碑；跑完自动评估、录视频、出汇总图和流程时间线。
- 详情：`exports\robomaster_avoid_v2\README.md`；可视化：`training_process.png`、`summary.png`、`contact_sheet.png`、`avoid_demo.mp4`。

### 阶段 2：Batch 4b 摄像头视觉
- 任务包 `robomaster.vision_avoid`：`actor`=前视相机 RGB [N,3,54,96]；`teacher`=4a 低维 27 维；`critic`=30 维特权；奖励/终止/重置直接复用 4a，未改动 4a 文件。
- 教师→学生蒸馏：`tools\robomaster\train_vision_distill.py`（BC/DAgger）；学生 CNN 参数量 179,715；光度域随机化（亮度/对比度/饱和度/gamma/噪声）已实现并接线。
- 实测：冒烟通过；正式 32 环境×150 轮 BC（约 2 分钟），loss 22.63→0.360；`student_best.pt` 评估：
  canonical 11.55 s 成功（min clearance 0.020 m）；随机 64 局 **100% 成功**、0 碰撞/出界/超时、平均 11.27 s。
- 详情：`exports\robomaster_vision_4b\README.md`；可视化：`vision_eval_summary.png`、`camera_samples.png`；评估：`eval_vision.json`。

### 阶段 3：Sim2Real + 真机部署准备
- DR 三档预设 `tasks\robomaster\common\sim2real.py`（train/eval/robot_conservative）：质量惯量、阻尼摩擦、牵引、麦轮侧移效率、电机时间常数、动作延迟 0–3 步、IMU 噪声/偏置、出生位姿/障碍布局、观测噪声、速度包络。
- ONNX：`export_onnx_avoid.py` 从 `model_799.pt` 导出 `actor.onnx`（[1,27]→[1,3]，opset 18，观测归一化烘入、动作裁剪 [-1,1]）；`validate_onnx_avoid.py` 静态图 + CPU 32 组随机输入 + 与 torch 逐步比对全通过（最大差 ≤1e-4，导出误差 0.00）。
- 真机桥接（路线 B，不改机）：`deploy\robomaster\bridge\s1_bridge.py`（20 Hz 控制、限速/急停/超时、JSONL 日志、4b 推理接口预留）、`sbus_link.py`、`esp32_sbus\src\main.cpp`（SBus 帧、失联 250 ms 归零、看门狗、按键急停）；通道映射 ch1 左右 / ch2 前后 / ch5 速度 / ch7 使能等。
- 安全与标定：`deploy\robomaster\CALIBRATION.md`、`calibration_template.json`、`tools\robomaster\calibrate_s1.py`；路线 A（adb/破解）只写步骤与占位脚本，默认禁用、未执行任何真机/adb 操作。
- 详情：`exports\robomaster_sim2real\README.md`；ONNX 产物与校验：`exports\robomaster_sim2real\avoid_onnx\`；DR 摘要：`dr_profiles.md`。

## 三、关键指标汇总

| 指标 | 4a 低维教师 model_799 | 4b 相机 CNN 学生 student_best |
|---|---|---|
| 标准布局到达终点 | 11.30 s / 226 步，最小间隙 0.05 m | 11.55 s / 231 步，最小间隙 0.020 m |
| 随机布局成功率（64 局） | 100.0%（64/64） | 100.0%（64/64） |
| 碰撞 / 出界 / 超时 | 0% / 0% / 0% | 0% / 0% / 0% |
| 平均耗时 | 11.18 s | 11.27 s |
| 平均最小间隙 | 0.062 m | 0.040 m |
| 参数量 | ~10 万级 MLP（27 维特权输入） | 179,715（仅 96×54 相机输入） |

## 四、产物索引

- `exports\robomaster_avoid_v2\`：`README.md`、`avoid_demo.mp4`、`contact_sheet.png`、`summary.png`、`training_process.png`、`eval.json`、`frames\`、`live\`（含 milestones）、`live_v24_collapse_evidence\`、`live_v25_switch_stall_evidence\`。
- `exports\robomaster_vision_4b\`：`README.md`、`vision_eval_summary.png`、`camera_samples.png`、`eval_vision.json`、`static_check_report.json`、`distill_smoke\`、`distill\`。
- `exports\robomaster_sim2real\`：`README.md`、`dr_profiles.md`、`avoid_onnx\`（`actor.onnx`、`layout.json`、`README.md`、`validation.txt`、`model_799.pt` 副本）。
- 仓库新增/修改代码：见各阶段 README 的“改动文件清单”。

## 五、风险与未完成项（如实说明）

1. **世界/视觉域随机化仍偏弱**：4b 只接线了光度抖动；相机位姿/FOV/障碍颜色/灯光抖动为预留参数，真实相机标定前视觉策略不可直接上真机。
2. **4b 蒸馏只有 BC**：顺序离线 BC 依赖教师状态分布；未跑 DAgger 闭环迭代与 PPO 微调；随机布局分布与训练一致，泛化到更复杂布局需继续加强 DR 后重训。
3. **4a 仍是特权观测**：真机无法测量障碍精确坐标，真实自主避障必须以 4b 视觉模型为准。
4. **真机未验证**：ESP32 固件仅语法级自查（本机无 PlatformIO 工具链），未编译烧录；串口/UDP 桥接、标定、实机限速未验证；路线 A（adb/破解）默认禁用、未执行。
5. **训练数据小瑕疵**：v2.6 第 403 轮单次异常回合（mean reward -610），下一轮恢复；不影响最终结果，后续可加异常回合过滤/梯度裁剪。
6. **视觉学生最小间隙 0.040 m 略小**：贴近障碍，部署前建议在加强视觉 DR 下重训或加保守限速。

## 六、下一步建议

1. 为 4b 接入真正的几何域随机化（相机位姿/FOV、障碍颜色/材质/灯光）后重跑蒸馏与评估，并尝试 DAgger + PPO 微调。
2. 在有 PlatformIO 的机器上编译 ESP32 SBus 固件，按 `CALIBRATION.md` 先支架悬空核对方向符号，再地面低速标定。
3. 拿到真机相机参数后重标定 4b 相机外参/FOV，再评估视觉策略真机闭环；全程保持三重急停与首次慢速限速（vx≤0.20、vy≤0.15、wz≤0.60）。