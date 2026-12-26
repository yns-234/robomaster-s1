# Batch 4a-v2.6 · RoboMaster S1 蛇形走廊避障 — 阶段记录与交付

> 本文件记录阶段 1（4a 蛇形避障）从失败到成功的完整思路、流程、指标与产物清单。
> 解释器：`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`，工作目录仓库根。
> 最终模型：`logs\robomaster_s1\robomaster.avoid\2026-12-20_19-52-59\model_799.pt`

## 1. 任务思路

- **场景**：长走廊（机器人中心 |y| ≤ 0.62 m，视觉护栏在 y=±0.84 m），5 个左右交错障碍
  （橙箱左 / 蓝柱右 / 绿箱左 / 红柱右 / 黄柱左），站距 x = 0.90 / 1.85 / 2.80 / 3.75 / 4.70 m，
  终点绿色线 x = 5.15 m；机器人半径 0.22 m，训练回合 20 s，控制 20 Hz，动作是机体坐标速度 (vx, vy, wz)。
- **观测（教师/4a）**：27 维低维特权量 = IMU 角速度(3) + 5 障碍相对位置/半径(15) + 目标方向/距离(3)
  + 走廊状态(3) + 上一步动作(3)。**不是相机像素**，属于“特权教师”，用于后续 4b 视觉蒸馏。
- **奖励设计**（权重按 dt=0.05 s 缩放，日志里的 `Episode_Reward/*` 为每秒平均）：
  - `progress`：+8.0 × 世界系前进速度（m/s）——鼓励向前；
  - `time`：-0.25 /s；`action_rate_l2`：-0.05 × ‖Δa‖²；
  - `lane_guidance`：-4.0 × ((y − y_ref(x)) / 0.25)²（上限 4）——**连续分段线性蛇形赛车线**引导，
    y_ref 为各障碍“空位车道中心”的连线，换道连续无跳变；
  - `gate_bonus`：+2.0（一次性）/ 每个完全越过的障碍（x > x_obs + r + R）；
  - `clearance_penalty`：-2.0 × 贴障余量平方和（余量 0.07 m）；
  - `collision` / `out_of_bounds`：-6.0（一次性终止）；`goal`：+30.0（到达终点线）。

## 2. 完整流程（4 次版本迭代）

| 版本 / run | 改动 | 结果与诊断 |
|---|---|---|
| v2.3 `19-29-57` | 首次加“下一障碍空位车道中心”引导(权重 -2)、熵系数 0.01→0.02、车道偏差尺度 0.25 m | 第 134 轮 std 0.93→0.31，goal=0、全 timeout；确定性评估停在第 1 障碍空位 x≈0.99，**探索塌缩** |
| v2.4 `19-34-08` | 探索标准差硬下限 `std_range=(0.35,1.5)`、引导 -4、前进 8、过障余量 0.10 m、熵 0.03 | 第 130 轮 std 0.63 但 goal=0、全 timeout；评估停在 x≈0.985。排查几何发现：**站距 0.70 m 时相邻障碍机器人膨胀圆间距仅 0.000–0.014 m，1.4% 随机布局膨胀圆重叠=物理无解** → 根因是赛道几何而非只是策略 |
| v2.5 `19-43-49` | 站距 0.70→0.95 m、侧偏 0.28→0.30（随机 0.30–0.33）、x 抖动 ±0.04、回合 18→20 s、加过障奖励 +2、余量 0.07 m；几何重采样 5000 局最小通道 0.238 m（0 重叠） | 第 154 轮 std 0.60 仍全 timeout、gate=0；评估停在 x≈0.956、y≈-0.36（第 1 车道中心）。**诊断：目标车道在阈值处跳变，越过阈值瞬间偏差惩罚从 0 跳到 -16/s，形成“惩罚悬崖”，策略理性选择停在崖前** |
| **v2.6 `19-52-59`（成功）** | 车道引导改为**连续分段线性蛇形赛车线** y_ref(x)（障碍处取空位车道中心，障碍间线性插值，首尾水平延伸），其余保留（std 下限 0.35、引导 -4、前进 8、过障 +2、goal +30） | 第 137 轮首次出现到达终点（goal 项 >0）；第 272 轮 mean reward 61.2、约 96% 完赛回合为 goal；第 439 轮 99%；799 轮收敛 |

训练过程中的可视化证据（实时，不是事后补拍）：
- 训练全程开启了 MuJoCo 实时窗口（显示 64 台小车各自蛇形场地）与每 8 s 刷新的训练看板
  （`live/progress.png`、`live/window_latest.png`、`live/status.json`）；
- 每 50 轮保存看板里程碑、每 100 轮保存窗口里程碑到 `live/milestones/`；
- 4 次失败/成功版本的关键截图保留在 `live_v24_collapse_evidence/`、`live_v25_switch_stall_evidence/`，
  以及各次 logs 目录。

## 3. 最终指标（model_799.pt，确定性策略）

- 训练末轮（799）：Mean reward **65.86**，均值回合步数 234.45，Mean action std 1.50，
  goal 终止 17.92、collision 0、out_of_bounds 0、time_out 0；
  `progress` 2.10/s、`gate_bonus` 0.50/s、`goal_bonus` 1.50/s、`lane_guidance` -0.35/s。
- 训练曲线：`summary.png`（(a) 回报与 std；(b) 终止方式占比；(c) 奖励分项；(d) 标准布局轨迹与评分）。
- 训练期备注：第 403 轮出现单次异常回合（mean reward -610、value loss 4.2e4），下一轮立即恢复
  （第 404 轮回到 ~65），未影响最终策略；必要时可在后续训练中加梯度裁剪/异常回合剔除。

### 评估（`tools\robomaster\eval_avoid.py --episodes 64` → `eval.json`）

| 指标 | 数值 |
|---|---|
| 标准布局（canonical） | **成功** 到达终点，11.30 s / 226 步，最小间隙 0.05 m，max\|y\|=0.364 m |
| 随机布局 64 局 | 成功率 **100.0%（64/64）**，碰撞 0%，出界 0%，超时 0% |
| 平均前进距离 / 终点 | 5.138 m / 5.15 m（终点线前一步终止） |
| 平均耗时 / 步数 | 11.18 s / 223.6 步 |
| 成功局最小间隙 / 最大\|y\| | 均值 0.062 m / 最大 0.370 m |
| 是否达标 `meets_target` | **true** |

## 4. 产物清单

目录：`D:\robomaster project\exports\robomaster_avoid_v2\`

| 文件 | 说明 |
|---|---|
| `avoid_demo.mp4` | 标准布局演示视频，1280×720，30 fps，338 帧（约 11.3 s） |
| `contact_sheet.png` | 5 帧关键画面（起点 / 刚绕第 1 障碍 / 中段 / 冲最后空位 / 到达终点）+ 评估摘要 |
| `summary.png` | 训练曲线（回报+std、终止占比、奖励分项）+ 标准布局轨迹/评分图 |
| `training_process.png` | **完整训练过程时间线**：任务思路 + 4 版流程 + 6 个里程碑（实时窗口截图 + 实时看板）+ 最终评估 |
| `eval.json` | 标准+64 随机布局评估原始数据（含轨迹坐标、障碍、走廊定义） |
| `frames/frame_*.png` | 关键帧原图（5 张） |
| `live/`（`progress.png`、`window_latest.png`、`status.json`、`milestones/`） | 训练期实时看板/窗口截图与 50/100 轮里程碑 |
| `live_v24_collapse_evidence/`、`live_v25_switch_stall_evidence/` | 失败版本（塌缩/换道停顿）的可视化留证 |
| `training_live_viewer.png` | 早期（19:18）实时窗口截图的旧留档（v2.6 之前版本，保留未删） |

## 5. 本次代码改动（v2.3→v2.6 累计，均在仓库 `jumper-main\jumper-main`）

**修改**
- `tasks\robomaster\common\mdp\avoid.py`：新增 `avoid_lane_guidance_penalty`（v2.6 为连续蛇形赛车线偏差）、
  `avoid_gate_bonus`、`_avoid_gate_passed` 缓冲及重置；随机化抖动/侧偏范围收窄；常量化。
- `tasks\robomaster\common\scene_obstacles.py`：终点 4.10→5.15 m；站点 (0.90,1.85,2.80,3.75,4.70)；
  侧偏基准 0.28→0.30。
- `tasks\robomaster\common\ppo.py`：`s1_ppo_baseline` 增加 `std_range` 参数并写入 `distribution_cfg`。
- `tasks\robomaster\avoid\env_cfg.py`：奖励权重 `W_PROGRESS 6→8`、`W_TIME -0.2→-0.25`、
  `W_LANE_GUIDANCE -2→-4`、新增 `W_GATE=40`(+2/过障)、`CLEARANCE_MARGIN_M 0.12→0.07`、
  训练回合 18→20 s、注册 `lane_guidance` 与 `gate_bonus` 奖励项。
- `tasks\robomaster\avoid\rl_cfg.py`：`entropy_coef 0.01→0.03`、`std_range=(0.35,1.5)`。
- `tools\robomaster\eval_avoid.py`：`TRAIN_EPISODE_LENGTH_S 18→20`。
- `tools\robomaster\make_avoid_report.py`、`tools\robomaster\avoid_live_dashboard.py`：看板与汇总图加入
  gate_bonus；报告脚本修复关键帧选取（按轨迹 x 定位）与文字重叠。

**新增**
- `tools\robomaster\avoid_live_dashboard.py`：训练中实时看板（每 8 s 读 tfevents 重绘）+ 窗口截图 + 里程碑。
- `tools\robomaster\make_avoid_report.py`：生成 `contact_sheet.png` 与 `summary.png`。
- `tools\robomaster\make_training_process.py`：生成 `training_process.png` 流程图。

## 6. 局限与风险

- 4a 使用**特权低维观测**（障碍精确坐标/半径、目标方向、走廊状态），真机无法直接测量；
  上真机需要 Batch 4b 的摄像头视觉策略（见 `exports\robomaster_vision_4b\README.md`）。
- 仿真里障碍按外接圆盘做碰撞/间隙解析（偏保守，实际箱体角部略近）；护栏为视觉件，越界为解析判定。
- 训练中 std 保持在 1.50（熵系数 0.03 + 下限 0.35 推高），探索噪声大但确定性策略（取均值）评估 100%，
  对部署无影响；若后续微调追求更高平稳性可降低 entropy_coef 做短程退火。
- 随机布局成功率 100% 但成功局平均最小间隙仅 0.062 m，贴障较近；真机需借助 4b 域随机化与限速保守部署。