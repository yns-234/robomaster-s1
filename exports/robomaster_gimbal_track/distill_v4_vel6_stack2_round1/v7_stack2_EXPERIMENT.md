# v7-stack2 结构性改造实验（round43）记录

日期：2026-12-21
阶段：C（视觉蒸馏学生，云台跟踪）

## 1. 背景与诊断（为什么不是继续调 lr/noise）
- 全局最佳（round1 / vel6_round1）：训练内 24 集 best=5.3466°，正式 64 集评估 composite=5.341°（yaw 4.904°、pitch 1.259°、p95 13.56°、gate3 0.436、in_view 1.0、over_limit 0）。
- 历史 40+ 轮中 noise 0.08 + lr 1e-4 稳定平台 ~5.35–5.55°；noise 0.12（round3）发散到 8–9°；lr 2e-4/3e-4 也更差（6.3°/8.4°）→ 瓶颈不在优化超参。
- 诊断：学生是**单帧无记忆**策略（单帧图像 + 编码器角度/角速度/上一动作），无法从一帧估计目标的方位角速度（bearing rate），只能做带 1 步延迟的 P 式跟踪 → yaw 滞后主导（yaw≈4.9° vs pitch≈1.26°）。teacher 有特权观测 target_angles/velocity，可提前 lead。

## 2. 假设
给学生输入 2 帧堆叠（6 通道 = [当前帧, 上一帧]），CNN 可从两帧差分估计 bearing rate → 学 teacher 的 lead → yaw 滞后下降，composite 逼近 ≤4°。

## 3. 成功 / 淘汰标准
- 成功：训练内 24 集 best ≤ 4.0°（显著优于 5.35° 平台），且随后正式 64 集评估 composite ≤ 4.0°、gate3 ≥ 0.60、in_view 1.0、over_limit 0 → 进入 D1–D8 严苛测试矩阵。
- 淘汰：400 iter 结束 best 仍 > 5.3°（无改进）→ 判非瓶颈、回滚旧 ckpt；或 iter 100 时 eval 恶化 > 6.5° → 中止。

## 4. 改动清单（全部为源代码修改，未动资产/旧 ckpt/文档）
### 修改
1. `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\vision_models.py`
   - `VisionActor.__init__` 新增 `frame_stack: int = 1`，`VisionCNNEncoder(in_channels=3*frame_stack)`；checkpoint 存/读 `frame_stack`。
2. `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\train_gimbal_track_distill.py`
   - 新增 `--frame-stack`（默认 1）；`_frame_stack_input` / `_push_history` 辅助（[cur, prev,…]，历史不足用当前帧补）；rollout 与 `run_eval` 用堆叠帧调 student 并以堆叠帧入 buffer；fresh VisionActor 传 `frame_stack`；resume 时 `if args.frame_stack > student.frame_stack: _expand_student_frames(...)`（新增该函数：新 conv0 旧权重放前 3 通道、历史通道零初始化，其余同名同形张量照抄）；report config 写 `frame_stack`；`TransitionBuffer` 图像改常驻 CPU（uint8，20k×6×126×224≈3.4GB RAM），`sample()` 时 `.to(self.device)`（避免 8GB 卡 OOM）。
3. `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\eval_gimbal_track.py`
   - 新增 `_frame_stack_input`，eval 循环维护历史并按 `policy.frame_stack` 堆叠输入（teacher 不受影响）。
### 未改动来源
- 资产 `assets\robomaster\**`（含 v4 模型/网格）、任务 `tasks\robomaster\**`、teacher ckpt、旧 student ckpt、历史 export/报告、docs 两份文档、所有其他脚本。
### 离线验证（CPU，已完成）
- 加载 `distill_v4_vel6_round1\student_best.pt`（frame_stack=1，conv0 [16,3,5,5]）→ 扩为 frame_stack=2（conv0 [16,6,5,5]，历史通道 max|w|=0）。
- 历史通道=当前帧时，扩展模型输出与原模型输出 max diff = 0.0（结构等价、零破坏热启动）；堆叠张量形状 [N,6,126,224]。

## 5. 本轮配置（round43）
- out：`D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_vel6_stack2_round1`
- resume：`distill_v4_vel6_round1\student_best.pt`；`--frame-stack 2`；mode dagger；num-envs 32；iterations 400；rollout 24；batch 256；epochs 4；lr 1e-4；buffer 20000；eval-every 20 / 24 集；save-interval 20；dagger-noise 0.08；kp-weight 1.0；image 224×126；proprio 6；seed 95；cuda:0；真实 viewer 20 台（4×5 网格）。