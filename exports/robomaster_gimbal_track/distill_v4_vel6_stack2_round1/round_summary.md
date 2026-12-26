# round43 / v7-stack2（学生输入 2 帧堆叠）结果记录

日期：2026-12-21（12:08:24 启动，12:22:47 结束，约 14.3 分钟）
目录：`D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_vel6_stack2_round1\`

## 配置
- 结构改动：`VisionActor(frame_stack=2)`，输入 6 通道 [当前帧, 上一帧]；resume 自 `distill_v4_vel6_round1\student_best.pt` 并用 `_expand_student_frames` 热启动（旧卷积前 3 通道权重保留，历史 3 通道零初始化；离线验证输出差 0.0）。
- 其余同基线：dagger 模式，num_envs=32，iterations=400，rollout 24，batch 256，epochs 4，lr 1e-4，buffer 20000，eval-every 20 / 24 集，dagger-noise 0.08，kp-weight 1.0，image 224×126，proprio 6，seed 95，cuda:0；真实窗口 20 台（4×5 网格，`[distill-live] REAL MuJoCo training window opened ... drawn=20/32 grid=4x5`）。

## 训练内 24 集评估（每 20 iter）
| iter | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 | 220 | 240 | 260 | 280 | 300 | 320 | 340 | 360 | 380 | 400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean_comp (°) | **5.516** | 5.711 | 5.731 | 5.684 | 5.524 | 5.685 | 5.558 | 5.636 | 5.588 | 5.770 | 5.939 | 5.712 | 5.516 | 5.801 | 5.901 | 5.778 | 5.636 | 5.703 | 5.615 | 5.608 |

- best = **5.5155° @ iter 20 / 260**；末评 5.608°（tail 5.630）。
- 对照：基线 round1 训练内 24 集 best = **5.3466°**。

## 正式 64 集评估（seed 11，真实窗口 20 台 4×5 网格，20-view）
`v4_eval_vel6_stack2_round1_20view\eval_track_student.json`（与 `v4_eval_vel6_stack2_round1\eval_track_student.json` 数值一致）
| 指标 | round43 stack2 | 基线 round1 | 差 |
|---|---|---|---|
| composite mean | **5.302°** | 5.341° | −0.039° |
| tail mean | 5.258° | 5.345° | −0.087° |
| yaw mean | 4.822° | 4.904° | −0.082° |
| pitch mean | 1.385° | 1.259° | +0.126° |
| p95 | 12.83° | 13.56° | −0.73° |
| gate3 | 0.4125 | 0.436 | −0.023 |
| in_view | 1.000 | 1.000 | 0 |
| over_limit | 0 | 0 | 0 |
| meets_target (≤4°) | **false** | false | — |

## 结论
- 未达成功标准（≤4.0°）；训练内 24 集 best 5.516 未超过基线 5.347；正式 64 集 5.302 vs 5.341 仅 −0.04°（gate3 反而 −0.023、pitch 略差），属噪声级差异。
- 按预注册淘汰标准（400 iter 后 best 仍 >5.3° → 判非瓶颈并回滚）：**v7-stack2 判为未突破 5.35° 平台**；全局最佳 ckpt 仍为 `distill_v4_vel6_round1\student_best.pt`（64 集 5.341°）。
- 结构性诊断的复盘：单帧→两帧没有带来 yaw 滞后改善，可能原因：(1) 20Hz 下相邻两帧目标方位变化仅 ~1.5–2.6°，且历史通道零初始化后梯度弱、容易被 CNN 第一层忽略；(2) DAgger 的 label 仍是 teacher 的绝对位置动作，学生单步回归目标的方差（方差来自 teacher 的 lead 与噪声）未被压下来；(3) 瓶颈也可能不在“看不到速度”而在“回归到绝对位置动作 + 单步 MSE 损失”的监督方式（后续若再试：预测目标中心 heatmap 的位置监督/增量式速度前馈头/把 teacher 动作替换成带 lead 的速度目标等）。
- 截图：`distill_v4_vel6_stack2_round1\desktop_live_train_start.png`（12:09:21，20 台）、`desktop_live_train_start_screen.png`、`desktop_live_train_mid.png`（12:13:02，20 台）；评估：`v4_eval_vel6_stack2_round1_20view\desktop_live_eval_window.png`、`desktop_live_eval_20view_screen.png`（20 台 4×5 网格）。注：训练进程结束时窗口随进程退出，无独立 end 截图，以 20-view 评估窗口图作为训练后评估阶段证据。
- 附：`eval_gimbal_track.py` 的评估窗口已由 MainAgent 改为 `OffsetDisplayLiveViewer` 20 台网格 + 自由相机（`--viewer-env-num` 默认 20），后续所有评估必须保持 20 台可见。

## 本轮产物（新增/修改）
- 修改：`jumper-main\tools\robomaster\vision_models.py`（VisionActor frame_stack）、`train_gimbal_track_distill.py`（--frame-stack、堆叠辅助、_expand_student_frames、buffer 图像移 CPU）、`eval_gimbal_track.py`（堆叠输入；另由 MainAgent 改 20 台网格视图）。
- 新增：`distill_v4_vel6_stack2_round1\`（v7_stack2_EXPERIMENT.md、train_live.log/.err/.pid、journal.jsonl、student_20..400.pt、student_best.pt、distill_report.json、3 张训练截图、round_summary.md=本文件）、`v4_eval_vel6_stack2_round1\`、`v4_eval_vel6_stack2_round1_20view\`（eval_track_student.json、summary_student.png、live_eval.log/.err/.pid、desktop_live_eval_window.png、desktop_live_eval_20view_screen.png）。
- 未改动：v4 XML/网格、teacher ckpt、round1 及更早 ckpt、任务 env/mdp、docs 两份文档。