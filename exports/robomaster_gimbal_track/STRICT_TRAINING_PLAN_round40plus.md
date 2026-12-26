# RoboMaster S1 云台跟踪 · 严苛训练计划（阶段 C 强化 → 阶段 D 更严苛测试）

> 2026-12-21 · 项目根 `D:\robomaster project` · 环境 env_id=`client:1044603:3999380787442392`（DESKTOP-B6NKE6G，RTX 4060 Laptop 8GB 单卡，所有训练/评估串行）
> 所有训练/评估必须在用户桌面真实 MuJoCo 窗口（`MuJoCo : mjlab scene`，同时显示 20 台分开放置的 S1）下进行，禁止后台/网页/动画替代。

## 0. 硬约束（每轮执行前自查）

1. 一次只跑一个 GPU 进程（训练或评估串行）；启动前检查 `Get-CimInstance Win32_Process -Filter "name like 'python%'"` 与 `.gpu_train.lock` 目录未残留。
2. 真实 MuJoCo 窗口：`train_gimbal_track_distill.py` / `eval_gimbal_track.py` 默认开启 `--viewer-env-num 20`（训练）/`16`（评估）真实被动查看器；窗口打不开则脚本自己报错退出，不存在静默后门。
3. 每阶段（开始 / 运行中 / 评估 / 结束）必须截真图，存到该轮目录：
   - `tools\robomaster\capture_window_shot.ps1 -Out <png>`：DPI 感知的 `PrintWindow(PW_RENDERFULLCONTENT)` 整窗截图（1732×1137，20 台 S1 全部可见），适合验证“20 台分开放置”。
   - `tools\robomaster\capture_desktop_shot.ps1 -Out <png>`：整屏桌面截图（1280×800 逻辑坐标，能看到桌面 + 窗口标题），适合证明“在真实桌面上”。
   - 命名：`desktop_live_train_start.png`、`desktop_live_train_mid.png`、`desktop_live_train_end.png`（评估用 `desktop_live_eval_*.png`）。
4. 模型资产：`ROBOMASTER_MODEL=v4`（`assets\robomaster\robomaster_s1_v4_cad.xml`，2026-12-21 已修正底盘前/后装甲为正中唯一灯环）。
5. 任何文件改动前先列清单；改动后列绝对路径 + 新增/修改/删除类型 + 未改动来源。
6. 每轮汇报：思路 → 流程 → 当前状态 → 指标/产物 → 下一步 → 风险。

## 1. 已固化的标准流程（循环 1→6，直到阶段 C 达标）

| 步骤 | 内容 | 判据/产物 |
|---|---|---|
| ① 选源 | 从所有 `distill_v4_*` 的 `distill_report.json` 选 `best_mean_composite_deg` 最小的 `student_best.pt` 作为 resume | 记录 src 轮次 + metric |
| ② 启动 | `train_gimbal_track_distill.py --mode dagger --resume <best> --num-envs 32 --iterations 400 --eval-every 20 --eval-episodes 24 --save-interval 20 --dagger-noise 0.08 --lr 1e-4 --lr-min-frac 0.1 --kp-weight 1.0 --image-width 224 --image-height 126 --proprio-dim 6 --residual-proprio 1 --spatial-softmax 1 --seed <42+n> --device cuda:0`，重定向到 `<out>\train_live.log/.err`，pid 存 `train_live.pid` | 日志出现 `[distill-live] REAL MuJoCo training window opened ... drawn=20/32 grid=4x5` |
| ③ 跑中 | 启动 25 s 后截 `desktop_live_train_start.png`；iter≈150–250 截 `desktop_live_train_mid.png`；结束截 `desktop_live_train_end.png`（`capture_window_shot.ps1`） | 3 张真图 + 日志 |
| ④ 选优 | 读 `distill_report.json`：`best_mean_composite_deg` 与全局最佳比较，严格更小才替换全局最佳 | best ≤4.0° 才算阶段 C 达标（24 集训练内评估） |
| ⑤ 正式评估 | `eval_gimbal_track.py --role student --checkpoint <student_best.pt> --episodes 64 --export-dir exports\robomaster_gimbal_track\v4_eval_round40`（真实窗口，默认 `--hold-seconds 10`），截 `desktop_live_eval_*.png` | 64 集：`error_deg.whole.composite.mean ≤4.0`、`tail ≤4.0`、`gate_3deg_ratio ≥0.60`、`in_view_ratio=1.0`、`over_limit_rate=0`、`meets_target=true` 才允许进入阶段 D |
| ⑥ 下一轮 | 未达标 → n+1，回到 ①；连续 3 轮无改进 → 换配方（见 §3） | 每轮目录下写 `round_summary.md` |

## 2. 当前状态（2026-12-21 11:30）

- 阶段 A（PPO teacher，v2 观测）：`logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt`，特权观测，24 集 mean≈2.1°。
- 阶段 B（BC warmup，v4 资产）：`distill_v4_round1\student_best.pt`，24/24 达标。
- 阶段 C（视觉+proprio 学生蒸馏，v4-vel 系列 round1→33，proprio 4 维）：全局最佳 `distill_v4_vel_round28\student_best.pt`，训练内 24 集 best=5.376°；正式 64 集评估（`v4_eval_round28\eval_track_student.json`）：composite mean 5.542° / tail 5.661° / gate3 0.427 / in_view 1.0 / over_limit 0 / meets_target=false。
- `distill_v4_vel6_round1`（proprio 4→6：加 last_action 2 维）：400 iter，best=5.3466°@iter20（24 集）。→ 新的全局最佳（微弱）。
- `distill_v4_vel6_round2`（=round40，seed 92，resume vel6_round1 best，noise 0.08）：**已完成 400 iter**（11:23:34–11:37:20，13.7 min）；best=5.5188°@iter80（24 集），末评 5.7219° → **未超过全局最佳**。真图：`desktop_live_train_start.png`（11:24:03，1732×1137，20 台）、`desktop_live_train_mid.png`（11:30:11，iter≈189）、`desktop_live_train_end.png`（11:37:01，iter≈395）；另有 `*_screen.png` 整屏桌面截图。
- 正式评估（64 集，seed 11，`--viewer-env-num 20`，真实 MuJoCo 窗口 11:38:28–11:39:34）→ `v4_eval_vel6_round1\eval_track_student.json`（对 vel6_round1 best）：**composite mean 5.341° / tail 5.345° / yaw 4.904° / pitch 1.259° / gate3 0.436 / in_view 1.0 / over_limit 0 / meets_target=false**（比 round28 的 5.542° / gate 0.427 略好；p95 13.56° 仍是长尾瓶颈）。截图：`desktop_live_eval.png`（整屏 1280×800）、`desktop_live_eval_window.png`（整窗 1732×1137）。→ **全局最佳正式指标 = 5.341°**。
- `distill_v4_vel6_round3`（=round41，seed 93，dagger-noise 0.12）：**已中止（失败试验）**——eval 从 iter20 的 8.08° 一路恶化到 iter120 的 9.25°，远差于 5.35° 平台；iter≈152（11:45）主动 kill 省 GPU；日志 `train_live_aborted_noise012.log`，记录见该目录 `round_summary.md`。→ **dagger-noise 0.12 不可用，回 0.08**。
- `distill_v4_vel6_round4`（=round42，seed 94，resume vel6_round1 best，**lr 5e-5**，noise 0.08）：**进行中**（11:46:21 启动，pid 11792，窗口 pid 36708）；start 真图 `desktop_live_train_start.png`（11:46:51）。
- 所有已确认：模型修正（装甲居中单灯环）已完成并通过 mujoco 加载校验（22 geom / 15 mesh / 6 cyan）。
- 未达标原因认知（沿用 round28–35 诊断）：学生 yaw 相位滞后主导（yaw≈5.1°，pitch≈1.2°）；残差幅度/等效增益偏低；DAgger 只在 24 集内评估，方差 ±0.2°。

## 3. 阶段 C 强化配方针（vel6 系列，round40 起）

按顺序尝试；每轮 400 iter ≈10 min，达标即停：

| 轮次（目录） | 变更 | 预期 | 回滚 |
|---|---|---|---|
| vel6_round2（round40） | 同 vel6_round1 配方，seed 92 | **已跑完：best 5.5188°，未改进** | 不影响 round1 best |
| vel6_round3（round41） | dagger-noise 0.12，seed 93 | **已中止：8.08→9.25° 发散，噪声过大** | 删除 ckpt，日志留档 |
| vel6_round4（round42） | lr 5e-5，noise 0.08，seed 94 | **已跑完：best 5.4547°，未改进** | 同上 |
| 后续（待确认） | 换结构/观测：相机延迟随机化、加速度前馈观测、yaw 加权、更大 rollout/buffer、recurrent 记忆；或 kp_weight 1.5 | — | 需先列改动清单再动任务代码 |

## 4. 阶段 D：阶段 C 达标（64 集正式评估 meets_target=true）后的更严苛测试矩阵

每个子项都：真实 MuJoCo 窗口显示 20 台 S1 → 截图 → 指标 JSON 落盘 → 汇总对比阶段 C 基线。

| 编号 | 测试 | 目的 | 通过门槛（建议） |
|---|---|---|---|
| D1 | 未见种子评估（seeds 101/202/303，各 64 集） | 排除对 eval seed 过拟合 | 每 seed composite mean ≤4.0°，方差 ≤0.3° |
| D2 | 高动态目标：目标速度×1.5、方向反转频率×2 | 检验滞后与加速度能力 | ≤4.5°，in_view≥0.99，over_limit=0 |
| D3 | 目标丢失/再捕获：遮挡 0.5–1.5 s 后重现 | 检验丢失搜索策略 | 再捕获 ≤1.0 s，尾段误差 ≤4.0° |
| D4 | 相机退化：加噪/轻微亮度对比扰动（若有域随机化接口） | 真机图传鲁棒性 | 误差增幅 ≤15%，in_view≥0.99 |
| D5 | 长时程：400→800/1600 步 | 漂移、累积误差 | tail ≤4.0°，over_limit=0 |
| D6 | 动作平滑/抖振审计（da 均值、P95） | 真机安全 | da P95 不高于阶段 C 基线 1.3× |
| D7 | 20 台并行全量评估（viewer 20 台 + 全 env 评估） | 多实例一致性 | 每台达标率 ≥0.9 |
| D8 | 真机适配离线一致性（与《真机适配层设计_RoboMasterS1_v1.md》T1–T5） | 上线前最后一道 | 全部通过 |

## 5. 阶段 E：上真机前 Gate（只做设计，不操作真机）

见 `D:\robomaster project\docs\真机适配层设计_RoboMasterS1_v1.md`：G1 支架悬空 → G2 架空 → G3 低速小场地 → G4 小场地，每级给出验收指标、安全停机（250 ms 心跳超时、急停锁存、限位保护）与回滚路径。真机 adb/串口 当前一律不动。

## 6. 截图/产物路径规范（每轮 `<out>` = `exports\robomaster_gimbal_track\<轮次目录>`）

- `train_live.log` / `train_live.err` / `train_live.pid`
- `student_20.pt … student_400.pt`、`student_best.pt`、`journal.jsonl`、`distill_report.json`
- `desktop_live_train_start.png` / `_mid.png` / `_end.png`（整窗 1732×1137，20 台 S1）
- `desktop_live_train_start_screen.png`（整屏 1280×800 桌面）
- 正式评估目录（如 `v4_eval_round40`）：`eval_track_student.json`、`summary_student.png`、`desktop_live_eval_*.png`、`live_eval.log/.err/.pid`
- 模型修正对比：`exports\robomaster_model_cad\previews\armor_center_ring\`（README.md 索引）
- 教程与设计：`docs\MuJoCo使用与手动测试教程.md`、`docs\真机适配层设计_RoboMasterS1_v1.md`

## 7. 风险

- 显存 8GB：任何并发训练/评估会 Warp CUDA OOM（历史事故 00:28）；一轮一进程。
- 桌面窗口被其它窗口遮挡不影响训练，但影响“真图”可读性 → 截图用整窗 PrintWindow；不要对窗口做最大化/缩放（会改变 20 台取景），只可原尺寸放置。
- 若训练中途进程退出 → 看 `train_live.err`；不要偷偷 `--no-live-viewer` 重跑。
- 轮次 too many files（每轮 ~20 个 ckpt，60MB… 实际 600KB/个）可接受；不要删 `student_best.pt` 与 `distill_report.json`。