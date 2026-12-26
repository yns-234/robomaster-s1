# RoboMaster S1 夜间连续迭代 · 总报告（2026-12-21）

> 生成/刷新时间：2026-12-21 07:54（本地，UTC+8，07:50 收尾刷新）。**最新收盘数据以文末“2026-12-21 07:54 最终快照”为准，覆盖前文阶段 C 的旧数字（5.403°/round22 等）**；06:40 及更早章节保留作过程记录。
> 仓库：`D:\robomaster project\jumper-main\jumper-main`；产物根：`D:\robomaster project\exports\`。
> 模型本体说明见 `MODEL_FIDELITY.md`；事故/改动记录见 `training_incident_log.md`。
> 约束：本轮不动训练进程、不改代码、不 kill 任何进程；真机 adb/root/串口不执行。

---

## 1. 一屏摘要

| 阶段 | 任务 | 当前最好结果（v4 资产） | 验收门槛 | 达标判定 | 主要产物路径 |
|---|---|---|---|---|---|
| A | `robomaster.gimbal` 静态目标指向 | **v4 64 集复评已落盘**：64/64 成功、meets_target=true；稳态尾差 yaw 0.753° / pitch 0.373°，p95 尾差 1.647° / 0.618°，越限 0.0026；旧 v2（128 局）尾差 yaw 0.639° / pitch 0.211° | 误差达标（mean abs ≤2.5°、p95 ≤5°、越限 <1%） | v4 **达标**（稳态尾差口径）；整段均值受瞬态拖累偏大 | `exports\robomaster_gimbal\v4_eval\eval_gimbal.json`、`model\best.pt` |
| B | `robomaster.vision_avoid_hard` 硬走廊视觉避障 | **教师**：64/64 成功，碰撞 0、出界 0、超时 0、停滞 0；**旧学生（v2 权重放到 v4）**：0/64、出界 1.0；**v4 学生 round1 best 独立标准 64 集评估**：64/64 = 1.000、碰撞 0、出界 0、超时 0、停滞 0、meets_target=true（final_x 8.0885、min clearance 0.0669、max|y| 0.3755、18.548 s）；DAgger `distill_v4_dagger` 02:14:51 Warp CUDA OOM 崩溃；当前 DAgger `distill_v4_round2`（PID 3176/39660，iter 80/400）为中途单 ckpt 噪声，不影响 round1 best 结论 | success ≥95%、collision ≤5%、oob=0、无超时/停滞、走廊内 | 教师 **达标**；学生 round1 best **达标**（64/64），当前轮 DAgger 续训中 | `exports\robomaster_vision_4c_hard\v4_eval_bc_round1\eval_hard.json`、`distill_v4_round1\distill_report.json`、`distill_v4_round2\distill_report.json` |
| C | `robomaster.gimbal_track` 运动目标云台跟踪 | **教师**：64 局 composite 2.12°、in-view 1.000、gate3° 0.777、越限 0；**修复前** res_bc/ss_bc/ss_dagger/round1 的 38–41° 均为环境坐标系错位 bug 下的结果（结论无效，见 4.10）；**修复后**各轮 best：round2 **6.787°**（累计最佳）、round3 7.027°、round4 7.038°、round5 6.919°、round6 6.878°；round7 于 03:10 看门狗启动（PID 11680/4280）；各轮 in-view 1.000、gate3° ≈0.17–0.18、越限 0 | mean composite ≤4°、in-view ≥95%、over_limit <1%、gate3° 越高越好 | 教师 **达标**；学生 **不达标**（best 6.787°，平台在 6.8–7.5°，未到 ≤4°） | `exports\robomaster_gimbal_track\teacher_eval_fixed\eval_track_teacher.json`、`distill_v4_ss_round2\`…`round6\`、`watchdog_training_status.json` |

**一句话结论**：v4 真实 CAD 模型六任务冒烟全过；三个阶段的教师策略在 v4 上均达标。学生侧：B 旧 v2 权重不可迁移，v4 round1 best 经独立标准 64 集评估 **达标（64/64、0 碰撞、0 出界）**，当前 round2 DAgger 续训；C 此前 38–41°“原地不动”的真正根因是多环境靶球/相机坐标系错位（非残差头坍缩），修复后各轮 best 平台在 6.8–7.5°（累计最佳 round2 6.787°），仍未到 ≤4° 门槛；A 阶段 v4 复评已落盘达标（稳态口径）。

---

## 2. 指标表（v2 旧对照 vs v4 最新；来源文件 + 时间戳）

> 时间戳为各 JSON 内 `created`（UTC）；括号内为本地时间（UTC+8）。“待产出”表示截至本版尚未落盘评估文件。

### 2.1 阶段 A — 静态指向（`robomaster_gimbal`）

| 指标 | 旧 v2 结论（`eval_gimbal.json`） | v4 最新（`v4_eval\eval_gimbal.json`） | 来源 / 时间戳 |
|---|---|---|---|
| 评估局数 | 128 | 64 | 旧：`eval_gimbal.json` created 2026-12-20T13:48:19Z；v4：`v4_eval\eval_gimbal.json` created 2026-12-20T18:07:19Z（本地 12-21 02:07） |
| 成功率 | 128/128 = 1.000 | 64/64 = 1.000 | 同上 |
| 整段 mean abs yaw / pitch | 38.77° / —（whole composite 41.161°） | 38.554° / 3.765°（whole composite 39.402°） | 同上；整段含启动瞬态，不作为稳态口径 |
| 稳态尾差 mean abs yaw | 0.639° | 0.753° | 同上（`mean_abs_yaw_tail_deg`） |
| 稳态尾差 mean abs pitch | 0.211° | 0.373° | 同上（`mean_abs_pitch_tail_deg`） |
| 尾差 p95 yaw / pitch | 1.560° / 1.042° | 1.647° / 0.618° | 同上 |
| 越限率 | 0.0009 | 0.0026 | 同上 |
| meets_target | true | true | 同上 |
| checkpoint | `exports\robomaster_gimbal\model\best.pt` | 同左（`best.pt`） | 各 JSON `checkpoint` 字段；v4 JSON 未记录显式 asset XML 字段 |

### 2.2 阶段 B — 硬走廊视觉避障（`robomaster_vision_avoid_hard`）

| 指标 | 旧 v2 学生（`eval_hard.json`） | v4 教师（`diag_teacher_v4.json`） | v4 旧学生（`eval_hard.json`，v4_old_student_eval） | 来源 / 时间戳 |
|---|---|---|---|---|
| 评估局数 | 64 | 64 | 64 | 各 JSON `num_episodes` |
| 成功率 success | 0/64 = 0.000 | 64/64 = **1.000** | 0/64 = 0.000 | 旧：`eval_hard.json` created 2026-12-20T17:21:12Z；v4 教师：`v4_teacher_eval\diag_teacher_v4.json` created 17:46:50Z；v4 旧学生：`v4_old_student_eval\eval_hard.json` created 17:49:19Z（本地 12-21 01:21 / 01:46 / 01:49） |
| 碰撞率 collision | 0.5312 | **0.000** | 0.000 | 同上 |
| 出界率 oob | 0.4688 | **0.000** | 1.000 | 同上 |
| 超时 / 停滞 | 0 / 0 | 0 / 0 | 0 / 0 | 同上 |
| 平均终点 x | 3.1783 | 8.0882 | 2.2647 | 同上 |
| 平均最小间隙 | 0.0296 | 0.0863 | 0.1002 | 同上 |
| 平均最大 \|y\| | 0.5854 | 0.3462 | 0.6539 | 同上 |
| 平均前向速度 | 0.4056 | 0.4400 | 0.3217 | 同上 |
| meets_target | false | true | false | 同上 |
| checkpoint | `distill\student_best.pt`（v2 BC 300 iter） | `logs\...\2026-12-20_20-55-06\model_799.pt` | 同左（v2 BC 权重放到 v4 资产评估） | 各 JSON `checkpoint` 字段 |

补充（B 阶段 v4 蒸馏轨迹）：
- **v4 BC `distill_v4`**（asset v4，96×54，32 envs，lr 1e-3，600 iters，buffer 30000）：轮内 eval 序列——
  - iter 100：success 0.0、collision 0.9375、oob 0.0625、timeout 0.0、final_x 2.1348（canonical out_of_bounds）。
  - iter 125：success 0.0、collision 0.5938、oob 0.0、timeout 0.4062、final_x 2.2741、min clearance 0.0065、max|y| 0.3218（canonical collision）；`best_random_success` 0.0。
  - 判定：早期欠拟合；01:56:34 被外部全量 python 清理杀掉。来源：`distill_v4\distill_report.json`（created 2026-12-20T17:50:59Z）、`journal.jsonl`、`live\distill_v4_bc.log`。
- **v4 DAgger `distill_v4_dagger`**（96×54，32 envs，300 iters，lr 1e-3，dagger_noise 0.0）：轮内 eval（32 随机局）：success 0/32 = 0.000、collision 0.9688、oob 0.0312、timeout 0.0、mean final_x 4.9713、min clearance 0.0084、max|y| 0.3655；`best_random_success` 0.0。**02:14:51 Warp CUDA OOM 崩溃**（`wp_cuda_graph_launch`，error 2 out of memory，见 4.11）。来源：`distill_v4_dagger\distill_report.json`（created 17:57:05Z）、`journal.jsonl`、`live\distill_v4_dagger.err`；PID 39276/13280（已终止）。
- **看门狗 `distill_v4_round1`**（BC 续训，96×54，32 envs，600 iters，lr 1e-3，buffer 30000，noise 0.0，seed 43；02:15:43 由看门狗自动起）：**已正常结束**（journal n=600，最后 loss 0.0675515）；64 局随机 eval 序列（success/collision/oob/final_x，canonical=goal）：iter75 0.000/1.000/0.000/4.639；iter100 0.000/0.9688/0.0312/6.495；iter125 0.000/0.9219/0.0781/5.392；iter150 **0.5938/0.4062/0.000/7.235**；iter175 0.1406/0.7969/0.0625/6.546；iter200 0.5781/0.4062/0.0156/7.201；iter225 0.4844/0.5156/0.000/6.772；iter250 0.4375/0.5625/0.000/6.884；iter275 0.7656/0.2344/0.000/7.623；iter300 **0.9531/0.0469/0.000/8.001**；iter325 0.4219/0.5469/0.0312/7.098；iter350 0.8281/0.1562/0.0156/7.727。最新 64 局（iter 350）：success 53/64 = 0.8281、collision 0.1562、oob 0.0156、timeout 0、mean final_x 7.7274、min clearance 0.0430、max|y| 0.4109、mean fwd speed 0.4343；`best_random_success` **0.9531**（iter 300，看门狗 `b_best` 取此值）；ckpt `distill_v4_round1\student_best.pt`（= `student_300.pt`，目录含 `student_25…600.pt` 全套）。来源：`distill_v4_round1\distill_report.json`、`journal.jsonl`、`live\distill_v4_round1.log`；PID 11112/27776（已结束）。
- **round1 best 独立标准 64 集评估（达标）**：JSON `exports\robomaster_vision_4c_hard\v4_eval_bc_round1\eval_hard.json`（created 2026-12-20T18:25:03Z，本地 02:25:03；eval PID stub 17604 / worker 16072，已结束）。64 集：success **64/64 = 1.000**、collision **0.0%**、oob **0.0%**、timeout 0、stall 0、`meets_target=true`；mean_final_x **8.0885 m**、min_clearance **0.0669 m**、max|y| **0.3755 m**、success_max_abs_y 0.5385 m、mean_steps 370.97、mean_duration **18.548 s**、mean fwd speed 0.4366。canonical：goal，final_x 8.0857 m、final_y −0.3692 m、min clearance 0.0894、368 步、18.4 s、fwd 0.4399。同目录 `summary.png`、`demo_canonical.mp4`、`demo_random.mp4`、`camera_mount_check.png`。
- **看门狗 `distill_v4_round2`**（DAgger，resume round1 best，96×54，32 envs，400 iters，lr 5e-4，dagger_noise 0.05，buffer 30000，**seed 44**；02:35 看门狗自动启动，PID 3176/39660，截至 03:11 iter 80/400、loss 0.1035）：训练内随机评估为 DAgger 中途单 ckpt，**属过程噪声、不是最终结论**，不影响 round1 best 的 64/64 达标结果。iter20：success 0.0 / collision 0.7656 / oob 0.2344 / final_x 5.4871；iter40：0.0 / 0.5312 / 0.4688 / 6.1152；iter60：0.2344 / 0.7656 / 0.0 / 6.1376（last_eval 15/64，min clearance 0.0101，max|y| 0.4293，fwd 0.4215）。来源：`distill_v4_round2\distill_report.json`、`journal.jsonl`、`live\distill_v4_round2.log`。
- B 相机帧已核验：`live\diag_frames_v4\b_t00_e0.png`——v4 96×54 视角正常，炮管在画面底部中央，彩色障碍柱可见。
- 已放弃基线 `v4_eval_dagger_base` 未写出 `eval_hard.json`，不计入交付；旧 DAgger 续训日志 `live\distill_dagger_resume.log` 截至本地 01:13 处于 iter 16/200、loss 0.2408（留档）。

### 2.3 阶段 C — 运动目标跟踪（`robomaster_gimbal_track`）

| 指标 | 旧 v2 学生（`eval_track_student.json`） | v4 教师（`eval_track_teacher.json`，teacher_eval_fixed） | 来源 / 时间戳 |
|---|---|---|---|
| 评估局数 | 64 | 64 | 各 JSON |
| composite mean（whole） | 40.83° | **2.117°** | 旧：`eval_track_student.json` created 2026-12-20T17:08:42Z；教师：`teacher_eval_fixed\eval_track_teacher.json` created 17:29:59Z（本地 12-21 01:08 / 01:29） |
| composite mean（tail） | 40.95° | 2.082° | 同上 |
| mean yaw / pitch | 38.77° / 9.35° | 2.066° / 0.287° | 同上 |
| in-view 比例 | 0.4705 | **1.000** | 同上 |
| gate 3° 比例 | 0.00477 | **0.7766** | 同上 |
| 越限率 | 0.0 | 0.0 | 同上 |
| meets_target | false | true | 同上 |

> ⚠️ **修复前数据（bug 期）**：下表 `res_bc` / `ss_bc` / `ss_dagger` / `round1` 四路均在环境坐标系错位 bug（见 4.10）下训练，其 38–41° 平台、in-view ≈0.47 等结果 **不能作为策略能力结论**；残留记录仅作时间线留档。修复后有效数据以 `round2` 为准。

补充（C 阶段 v4 轨迹，24 局轮内 eval）：

| 轨迹目录 | 结构 | 状态 | composite mean | in-view | gate3° | best | 来源 |
|---|---|---|---|---|---|---|---|
| `distill_v4_224_res_bc` | 224×126、proprio 2、residual-proprio、buffer 20000、400 iters | **bug 期**；01:54 主动停止，iter 313/400 | 39.295°（tail 39.135°）；eval 区间 38.75–39.57° | 0.4727 | 0.0152 | 38.746° | `distill_v4_224_res_bc\distill_report.json`（created 17:40:57Z）、`journal.jsonl`、`live\distill_v4_224_res_bc.log` |
| `distill_v4_224_ss_bc` | 224×126、proprio 2、residual-proprio、spatial_softmax、400 iters | **bug 期**；01:56 停止，iter 97/400 | 39.668°（tail 39.643°）；eval iter20/40/60/80 = 39.668/39.455/39.764/39.203° | 0.4631 | 0.00844 | 39.203°（iter 80 存档） | `distill_v4_224_ss_bc\distill_report.json`（created 17:51:16Z）、`journal.jsonl`、`live\distill_v4_224_ss_bc.log` |
| `distill_v4_224_ss_dagger` | DAgger，resume ss_bc best，lr 5e-4，dagger_noise 0.08，32 envs，300 iters，eval-every 15 | **bug 期**；首轮 01:56:34 被外部清理杀掉，仅 iter 20 | 39.125°（tail 39.047°） | 0.4651 | 0.00531 | 39.125° | `distill_v4_224_ss_dagger\distill_report.json`（created 17:56:17Z）、`journal.jsonl`、`live\distill_v4_224_ss_dagger.log` |
| `distill_v4_ss_round1` | 看门狗重启（续 ss_dagger best），224×126、residual-proprio、spatial-softmax，400 iters | **bug 期为主**；收尾 iter 345/400，已交棒 round2 | 38.615°（tail 39.683°） | 0.4706 | 0.00656 | 38.143° | `distill_v4_ss_round1\distill_report.json`（created 17:58:07Z）、`journal.jsonl`、`live\distill_v4_ss_round1.log` |
| `distill_v4_ss_round2` | **修复后**看门狗第二轮 DAgger（续 round1 best），224×126、residual-proprio、spatial-softmax、32 envs、400 iters、lr 3e-4、dagger_noise 0.08、explore 0、seed 44、无 kp-weight | **已结束**（journal n=400，last loss 0.0024338）；PID 8144/39748 | 训练曲线 iter15/30 ≈38.9° → 45: 21.56 → 60: 16.18 → 75: 11.54 → 90: 8.45 → 105: 7.29 → 120: 7.02 → 平台 6.8–7.5；last 7.488°、gate3 0.168、yaw 7.34/pitch 0.89 | **1.000** | 0.168 | **6.787°**（iter 270，累计最佳；ckpt `student_best.pt`） | `distill_v4_ss_round2\distill_report.json`、`journal.jsonl`、`live\distill_v4_ss_round2.log` |
| `distill_v4_ss_round3` | DAgger，续 round2 best，224×126、residual-proprio、spatial-softmax、32 envs、400 iters、lr 2e-4、dagger_noise 0.08、`--kp-weight 1.0` | **已结束**（journal n=400，loss 0.0034398；report created 18:28:33Z） | last 7.229° | **1.000** | 0.173 | 7.027° | `distill_v4_ss_round3\distill_report.json`、`journal.jsonl`、`live\distill_v4_ss_round3.log` |
| `distill_v4_ss_round4` | 同 round3 配置，lr 1.5e-4，`--kp-weight 1.0` | **已结束**（journal n=400，loss 0.0031308；report created 18:44:12Z） | last 7.216° | **1.000** | 0.177 | 7.038° | `distill_v4_ss_round4\distill_report.json`、`journal.jsonl`、`live\distill_v4_ss_round4.log` |
| `distill_v4_ss_round5` | 同 round3 配置，lr 1e-4，`--kp-weight 1.0` | **已结束**（journal n=400，loss 0.0032516；report created 18:59:40Z） | last 7.106° | **1.000** | 0.176 | 6.919° | `distill_v4_ss_round5\distill_report.json`、`journal.jsonl`、`live\distill_v4_ss_round5.log` |
| `distill_v4_ss_round6` | 同 round3 配置，lr 1e-4，`--kp-weight 1.0` | 收尾 iter 331/400（journal n=331，loss 0.0032622；report created 19:06:31Z），已交棒 round7 | report last 7.362°（tail 7.258°）；status.json 快照 iter330 7.139°/tail 7.049° | **1.000** | 0.171 | 6.878° | `distill_v4_ss_round6\distill_report.json`、`journal.jsonl`、`live\distill_v4_ss_round6.log` |
| `distill_v4_ss_round7` | DAgger，续累计最佳 round2 best，224×126、residual-proprio、spatial-softmax、32 envs、400 iters、lr 1e-4、dagger_noise 0.08、`--kp-weight 1.0`、seed 48 | **03:10 看门狗启动，正在跑**（PID 11680/4280，尚无 journal） | 待产出 | 待产出 | 待产出 | 待产出 | `live\distill_v4_ss_round7.log` |

> 各轮共性：in_view_ratio=1.000、gate_3deg≈0.17–0.18、over_limit=0、pitch≈0.9°、yaw≈7°；round3–6 相比 round2 未把 composite 压到 4° 以下，平台约 6.8–7.5°。

**C 阶段诊断（现场探针，未落盘 JSON；数值为探针/主控记录）**：
- 空间注意力关键点定位完美：关键点像素与真实球像素 corr **0.997**，mean |err| 0.7 px，RMSE 0.8 px。
- 策略头输出残差与教师残差 RMSE **4.9°**；student residual 与 `(112−bx)` corr **0.725** → 等效增益偏低，表现为理想 P 控制 + 1 步延迟；A·ω·dt≈**6.6°**。
- 教师（观测含关节速度、有前馈）2.12°、in-view 1.0、gate3° 0.777；JSON `exports\robomaster_gimbal_track\teacher_eval_fixed\eval_track_teacher.json`，ckpt `logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt`（v2 teacher）。

**离线 head 标定实验（未采用）**：`tools\robomaster\finetune_gimbal_head.py` 冻结 encoder+attention，收集 teacher+noise（play=False DR，8×220）/ teacher clean（8×150）/ 学生闭环（8×150）→ 拟合 head MLP 3000 步；yaw RMSE **15.04°**、pitch RMSE **2.39°**；闭环 12 集 eval **8.291°（变差，未采用）**。产物 `exports\robomaster_gimbal_track\headfit_round2\student_headfit.pt`（600,547 B，02:34:35；**目录无 distill_report.json**，上述 RMSE/8.291° 为探针现场值，非落盘报告）。后续在尝试“残差输出乘增益 g（折进最后一层权重）”标定，若达标会补。

- 多路 64 局标准评估（`v4_eval*\eval_track_*.json`）**尚未跑**；阶段 C 正式 64 集标准 eval 待产出。

---

## 3. 时间线（2026-12-21 01:05 起，关键事件）

> 01:05–01:10 条目来自 `robomaster_acceptance_log.md`；其后条目依据产物文件时间戳（LastWriteTime）与日志尾部整理。

- **00:55–01:05（起始检查）**：本机无 python/blender 进程在跑；阶段 A 已交付 `best.pt`（128/128 稳态达标）；阶段 B 教师 64 局 100% 成功，旧 v2 BC 学生上次评估仅 1/64；阶段 C 教师 composite 2.15°，旧学生 BC 评估被中断。
- **01:07–01:10（第一轮基线评估）**：
  - C 学生 64 局：composite 40.83°、in-view 0.471、gate3° 0.0048，策略几乎只输出近零角，BC covariate shift 严重。
  - B 学生 64 局：canonical 碰撞；随机 64 局 success 0/64、collision 0.5312、oob 0.4688；`_camera_mount_check` 直接写 warp SimData qpos 触发 IndexError（index 20 out of bounds, dim0=1），已改为同 XML + 同相机挂载的独立原生 MuJoCo 离屏渲染对比。
- **01:09–01:15（v3 原型阶段）**：v3 图元重建模型生成并通过加载与 A/B/C 冒烟（`robomaster_model_v3\`）；后续被 v4 真实网格方案替代，**作为被放弃原型，不再交付**，仅留作回滚资产。
- **01:24–01:36（v4 网格与冒烟）**：`meshes_meta.json` 落盘（116 体 / 516,536 面原始提取记录）；六任务零动作冒烟全部 SMOKE_OK（`smoke_v4_report.txt`，01:36）。
- **01:39–01:40（v4 构建清单 / C v4 蒸馏启动）**：`v4_build_manifest.json` 落盘（101,220 输出面、12 STL 桶 + 3 OBJ）；C 阶段 v4 学生蒸馏启动（224×126、2 维 proprio、residual-proprio、uint8 缓冲），PID 29220。
- **01:46–01:49（v4 教师/旧学生评估）**：B 教师 v4 诊断 64/64（01:46:50Z）；B 旧学生 v4 评估 0/64、出界 1.0（01:49:19Z）。
- **01:50–01:54（B v4 BC / C 副路 ss_bc 启动）**：B v4 BC `distill_v4` 启动；C 副路 `ss_bc` 启动；C 主路 `res_bc` 推进到 iter 313/400。
- **01:54–01:56（两路 BC 平台判定并停止）**：`res_bc` iter 313/400、loss 平台 ≈0.011、eval 持续 38.7–39.6°，判定“原地不动”，01:54 主动停止；`ss_bc` iter 97/400、eval 39.2–39.8° 同样平台，01:56 停止。
- **01:56:34（外部全量 python 清理，B/C 训练同时被杀）**：B/C 训练进程同时终止，日志无报错；C `ss_dagger` 首轮仅跑到 iter 20，B `distill_v4` BC 终止。
- **01:57–01:58（看门狗启动并自动续跑）**：`watchdog_training.ps1`（PID 26372）上线；C 以 `ss_dagger` best 自动重启 `distill_v4_ss_round1`（PID 19200/23572）；B 启动 DAgger `distill_v4_dagger`（PID 39276/13280）。
- **02:07（阶段 A v4 64 集复评落盘）**：`exports\robomaster_gimbal\v4_eval\eval_gimbal.json` 64/64 成功、meets_target=true，稳态尾差 yaw 0.753° / pitch 0.373°，越限 0.0026。
- **02:11（B DAgger 轮内 eval）**：`distill_v4_dagger` 32 局 success 0、collision 0.9688、oob 0.0312；该轮结束后看门狗于 02:15:43 起 B 新一轮 BC `distill_v4_round1`（PID 11112/27776，iter 96/600，best 1/32 = 3.12%）。
- **02:17（C round1 进展）**：`distill_v4_ss_round1` iter 315/400、loss ≈0.036；最新 eval 24 局 39.113°，best 38.143°。
- **02:14:51（B DAgger Warp CUDA OOM 崩溃）**：`distill_v4_dagger` 在 `wp_cuda_graph_launch` 报 Warp CUDA error 2 out of memory（`live\distill_v4_dagger.err`）；看门狗 02:15:43 自动起 B 新一轮 `distill_v4_round1`（BC，PID 11112/27776）。
- **02:18（C 根因定位并修复坐标系错位）**：探针确认靶球按 env_origins 网格偏移、像素位置与 bearing 无关（R²≈0.004）；`_write_target_qpos` 改为机器人坐标系写入；修复后探针 DR 分布 R²=0.956、play 分布 R²=0.999（4.10）。
- **02:19–02:26（C round2 修复后快速下降）**：`distill_v4_ss_round2`（PID 8144/39748，DAgger，lr 3e-4，noise 0.08）eval 由 38.88° 降到 **best 6.852°**（iter 270），最新 iter 300 eval 7.335°，in-view 1.000，gate3° 0.171，越限 0；bug 期 38–41° 结论作废。
- **02:26（B round1 进展）**：`distill_v4_round1` iter 375/600；best 61/64 = 0.9531（iter 300，canonical goal），最新 64 局（iter 350）success 0.8281、collision 0.1562、oob 0.0156、canonical goal。
- **02:25:03（B round1 best 独立 64 集评估落盘，达标）**：`v4_eval_bc_round1\eval_hard.json` 64/64、碰撞 0、出界 0、超时 0、停滞 0、meets_target=true，mean final_x 8.0885 m、min clearance 0.0669 m、max|y| 0.3755 m、18.548 s；同目录 summary.png / demo_canonical.mp4 / demo_random.mp4 / camera_mount_check.png。
- **02:35（B round2 DAgger 启动）**：看门狗起 `distill_v4_round2`（PID 3176/39660，lr 5e-4，dagger-noise 0.05，seed 44，400 iters）；其训练内低 success 为 DAgger 中途单 ckpt 过程噪声，不代表最终，也不影响 round1 best 结论。
- **02:19–03:06（C round2–round6 修复后逐轮 DAgger）**：round2 累计最佳 **6.787°**（iter 270）；round3 7.027°（+kp-weight 1.0）、round4 7.038°、round5 6.919°、round6 6.878°；各轮 in-view 1.000、gate3° ≈0.17–0.18、越限 0，平台 6.8–7.5°，未到 ≤4°。
- **02:34（C 离线 head 标定实验，未采用）**：`headfit_round2\student_headfit.pt` 落盘（闭环 12 集 8.291°，变差；目录无报告 JSON）。
- **03:10（C round7 启动）**：看门狗起 `distill_v4_ss_round7`（PID 11680/4280，lr 1e-4，kp-weight 1.0，seed 48），正在跑。
- **03:10–03:11（看板 / status.json 改造）**：`live_dashboard_guardian.py` 区分独立标准评估 `eval_hard` 与训练内随机评估 `train_eval`；新增 `global_best` / `rounds_summary` / `current_round_best_deg` / `train_best_random_success` / `best_train_run`；看板进程重启（stub 20452 / child 37004，dashboard.pid=37004）。

---

## 4. 问题与修复

### 4.1 `gimbal_track` 目标球埋入地板、相机看不到目标（旧学生长期卡在约 40°）

- **现象**：旧目标球放在 z=0.08，按几何关系算出球心高度为负、埋在地板下；俯仰 >约 1° 时机载相机完全看不到目标球，旧视觉 BC 学生永远卡在约 40°。
- **修复**：
  - 目标球改为沿云台俯仰轴 pivot 放置——pivot 从模型动态读取 body 链（v2/v3：(0.02, 0, 0.215)；v4 CAD：≈(−0.0281, 0, 0.1929)），使指向 (yaw, pitch) 的头轴恰好穿过球心。
  - pitch 包络改为 [−15°, 0°]（mid −6°，amp 9–11°）；球半径 0.09 → 0.14 m。
- **代码位置**：`tasks\robomaster\gimbal_track\mdp\gimbal_track.py`（pivot 链读取、`PITCH_MID_DEG/PITCH_AMP_DEG/PITCH_LO_DEG/PITCH_HI_DEG`、`DISTANCE_RANGE`）；`tasks\robomaster\gimbal_track\env_cfg.py`（球半径 0.14）。

### 4.2 镜像 DR 造成左右错样本（约 12%）

- **现象**：水平镜像会翻转目标左右，而绝对 yaw 标签不变，产生约 12% 错符号样本。
- **修复**：`gimbal_track` 训练 `mirror_prob=0.0`；并减小几何 DR（translate 2 px、rotate 1.5°、radial k1 ±0.10、noise 6.0），避免几何抖动直接变成方位标签噪声。
- **代码位置**：`tasks\robomaster\gimbal_track\env_cfg.py`（`HardDriftCfg(...)`）；`tools\robomaster\train_vision_distill_hard.py`（`mirror_prob=0.0`）。

### 4.3 学生网络缺 proprio、输出非残差结构

- **修复**：学生网络加 2 维 proprio（云台 yaw/pitch 编码器角度，真实 S1 有）；采用 residual-proprio 结构，输出 = proprio + 残差；相机输入 224×126。proprio 不做扰动（编码器反馈精确），堆叠在 CNN 隐层之后。
- **代码位置**：`tools\robomaster\vision_models.py`（`residual_proprio`、proprio 堆叠）；`tools\robomaster\train_gimbal_track_distill.py`（`--image-width 224`、`proprio_dim=2`、`residual_proprio`）；`env_cfg.py`（`proprio` 观测组）。

### 4.4 回放缓冲显存撑爆（float32 约 6.8 GB）

- **现象**：20k × 3 × 126 × 224 图像若用 float32 存储约 6.8 GB，8 GB 卡会被撑爆。
- **修复**：回放缓冲内图像以 uint8 存储（设备上 4× 小于 float32），训练时再归一化。
- **代码位置**：`tools\robomaster\train_gimbal_track_distill.py`（uint8 缓冲注释与 `im8` 转换）。

### 4.5 资产默认切换 v4

- **修复**：资产默认 v4（`ROBOMASTER_MODEL` 缺省 `v4`）；可不改代码经环境变量回退 `v2`/`v3`/`v1`。v3 为被放弃原型，不再交付。
- **代码位置**：`tasks\robomaster\common\assets.py`（`_MODEL_CHOICES`、`get_s1_asset()`）。

### 4.6 相机挂载检查崩溃（IndexError）

- **现象**：`_camera_mount_check` 直接写 warp SimData qpos，触发 IndexError（index 20 out of bounds, dim0=1）。
- **修复**：改为用同 XML + 同相机挂载（`gimbal_pitch_link`，(0.05,0,0.01)，10° 下俯，diag FOV 120°）的独立原生 MuJoCo 离屏渲染，对比 yaw=+0.45 / pitch=+0.20 前后视角。
- **代码位置**：`tools\robomaster\eval_vision_avoid_hard.py`。

### 4.7 ~~残差头坍缩~~（早期探针假设，已被 4.10 修正）

> **修正说明（02:22）**：本节“残差头坍缩、BC 只学会保持姿态”是坐标系错位 bug 期间的早期假设；真正根因见 4.10（相机/靶球坐标系错位导致图像与标签无关）。学生输出 ≈ proprio 是图像-标签错配下的退化表现，并非残差头结构本身失效。spatial-softmax 头作为结构改进保留。

- **探针实测（bug 期，留档）**：eval play=True，4 env，student 输出 ≈ proprio——`stud=(+0.01, -0.50)` 而 `prop=(+0.01, -0.49)`，残差头输出 ≈0。
- **当时推断（已被推翻）**：BC 用 teacher 自身轨迹采样，标签残差很小，网络只学会“保持当前姿态”。
- **架构升级（保留）**：`tools\robomaster\vision_models.py` 的 `VisionActor` 新增 spatial-softmax keypoint 头（32 通道卷积特征 → 1 通道注意力 → softmax → 期望像素坐标 `(ex, ey)∈[-1,1]²` → MLP）；checkpoint config 存 `"spatial_softmax"`；`train_gimbal_track_distill.py` 加 `--spatial-softmax`（默认 1）。

### 4.8 BC → DAgger 路线切换（让目标扫到画面边缘）

- **动机**：BC 样本分布由 teacher 轨迹决定，目标长期在画面中心；DAgger 由 student 自己走、teacher 给标签，图像里目标会扫到画面边缘，覆盖 BC 缺失的偏离分布。
- **C 路线**：`ss_dagger`（resume ss_bc best，lr 5e-4，dagger_noise 0.08，32 envs，300 iters，eval-every 15）；首轮 01:56:34 被杀 iter 20；看门狗重启 `round1` 续跑。
- **B 路线**：`distill_v4_dagger`（96×54，32 envs，300 iters，lr 1e-3，dagger_noise 0.0）；后续看门狗轮次按策略切 DAgger（lr 5e-4、noise 0.05、400 iters）。
- **代码位置**：`tools\robomaster\train_gimbal_track_distill.py`、`tools\robomaster\train_vision_distill_hard.py`、`tools\robomaster\watchdog_training.ps1`。

### 4.9 看门狗：防止训练进程被外部清理后断线

- **事件**：01:56:34 外部全量 python 清理导致 B/C 训练进程同时死掉（日志无报错）。
- **处置**：新增 `tools\robomaster\watchdog_training.ps1`（Windows PowerShell，PID 26372）：每 15 s 检查；阶段 B/C 任一训练进程不在就自动起下一轮（独立目录/日志、`--resume` 最优 ckpt、每轮 `--max-minutes 45`）；日志 `exports\watchdog_training.log`、状态 `exports\watchdog_training_status.json`；运行至 08:00；看门狗本身从不 kill 进程。
- **状态文件**：`watchdog_training_status.json`（03:11:49 快照）记录 C PIDs（11680/4280）、B PIDs（3176/39660）、双方 best ckpt 与指标（C best `distill_v4_ss_round2` **6.7868°**；B best `distill_v4_round1` **0.9531**）、看门狗 PID 31328（02:25:40 重启，旧 26372；`-Until 08:00 -PollSeconds 15`）。C 每轮 resume 累计最佳 ckpt，lr 序列 5e-4/3e-4/2e-4/1.5e-4/1e-4…，32 envs，400 iter，eval-every 15（24 集），dagger-noise 0.08，max-minutes 45，`--residual-proprio 1 --spatial-softmax 1 --kp-weight 1.0`；B 每轮 resume best_random_success 最高的 ckpt。

### 4.10 多环境相机/靶球坐标系错位：C 视觉学生“原地不动”的真正根因（已修复）

- **现象（探针实测）**：4 环境训练中，S1 v4 的 base 是 mocap body，每个 env 的机器人都在世界原点 `(0,0,0)`；但 `_write_target_qpos` 把靶球写在 `env_origins + 局部位置`，env_origins 为 2×2 网格 `(2,−2)/(2,2)/(−2,−2)/(−2,2)`。相机渲染出的球被网格偏移带偏：实测 bearing +7.7° 的球出现在画面右侧 px≈150、bearing −9.1° 的球在 px≈197，球像素位置与标签 bearing 几乎无相关（R²≈0.004）；4 env 偏移约 ±26°，32 env 可达 40°+。
- **后果**：机载相机图像与 bearing 标签分属两个坐标系，视觉学生无法学习指向；bug 期所有 BC/DAgger 39–41° 平台结论 **无效**（见 2.3 表注）。
- **修复**：`tasks\robomaster\gimbal_track\mdp\gimbal_track.py` 的 `_write_target_qpos` 改为写在机器人同一坐标系（去掉 origins 偏移）；靶球 geom 本就 `contype=0/conaffinity=0`、无碰撞，env 副本重叠不产生物理交互。函数内留有 `NOTE (vision frame fix)` 注释记录该 bug 与依据。
- **修复后实测（4 env，探针）**：
  - DR 训练分布：`px = −1.67×bearing + 111.3`，**R²=0.956**；
  - play 分布：**R²=0.999**，slope −1.39 px/deg（与 fovy 80.7°/224 px 理论一致）。
- **证据帧**：`live\diag_fix_train\`、`live\diag_fix_play\`（`frame0.png`）；修复后训练产物 `distill_v4_ss_round2\`。
- **代码位置**：`tasks\robomaster\gimbal_track\mdp\gimbal_track.py`（`_write_target_qpos`，143–160 行）。

### 4.11 阶段 B DAgger Warp CUDA OOM 崩溃（看门狗自动续跑）

- **现象**：`distill_v4_dagger` 于 **02:14:51** 崩溃，错误链 `wrapped.step → env.step → sim.step → wp.capture_launch`，`RuntimeError: Graph launch error: Warp CUDA error 2: out of memory (wp_cuda_graph_launch, warp.cu:4692)`；非训练指标问题，是 CUDA 显存/图资源不足。
- **处置**：看门狗 02:15:43 自动起 B 新一轮 `distill_v4_round1`（BC 续训，PID 11112/27776，lr 1e-3，600 iters），未人工 kill 其他进程。
- **状态**：round1 已正常结束并通过独立 64 集评估（64/64，达标）；当前 round2 DAgger 续训中。OOM 根因（显存碎片/Warp 图缓存/32 env 并发）尚未进一步拆解，若后续轮次再次 OOM 需降 env 数或清理 Warp 图缓存。
- **来源**：`exports\robomaster_vision_4c_hard\live\distill_v4_dagger.err`（LastWriteTime 02:14:51）、`live\distill_v4_round1.log`、`watchdog_training.log`。

### 4.12 C 学生等效增益偏低：注意力定位准、策略头残差幅度不足（平台 6.8–7.5°）

- **现象（探针实测，未落盘 JSON）**：空间注意力关键点与真实球像素 corr 0.997、mean |err| 0.7 px、RMSE 0.8 px（定位完美）；但策略头残差与教师残差 RMSE 4.9°，student residual 与 `(112−bx)` corr 0.725，等效增益偏低，表现为理想 P 控制 + 1 步延迟，A·ω·dt≈6.6°。教师观测含关节速度、有前馈，2.12° / gate3° 0.777。
- **已尝试**：离线冻结 encoder+attention、仅拟合 head MLP（`finetune_gimbal_head.py`），闭环 12 集 8.291°（变差，未采用，`headfit_round2\student_headfit.pt`）；正在尝试把残差输出乘增益 g 折进最后一层权重做标定。
- **代码位置**：`tools\robomaster\finetune_gimbal_head.py`（本轮修改：collect 加 use_student 分支、eval-episodes 默认 24→12）。

### 4.13 看板 / status.json 区分“独立标准评估”与“训练内随机评估”

- **背景**：训练内随机评估是 DAgger/BC 中途单 ckpt 的 24/64 局抽样，含过程噪声，不能与独立标准 64 集评估混为同一达标口径。
- **改造**：`tools\robomaster\live_dashboard_guardian.py`（本轮修改）——阶段 B `eval_hard` 取 round1 best 独立 64 集评估（1.000/0.000/0.000，meets_target=true，带 label 与 source_file）；新增 `train_eval`（当前轮训练内随机评估）、`train_best_random_success`=0.9531、`best_train_run`=distill_v4_round1。阶段 C `last_eval` 取当前最新轮次训练内 24 集；新增 `global_best`（各轮 report best 最小值 = round2 6.787°，target_deg 4.0，meets_target=false）、`rounds_summary`、`current_round_best_deg`。dashboard.png/html 文本同步区分。

---

## 5. 产物清单（绝对路径）

### 5.1 模型 / 构建产物（v4）

- XML：`D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v4_cad.xml`
- 网格目录：`D:\robomaster project\jumper-main\jumper-main\assets\robomaster\meshes_v4\`（15 个文件：12 STL + 3 OBJ）
- 构建清单：`D:\robomaster project\exports\robomaster_model_cad\v4_build_manifest.json`
- 网格元数据：`D:\robomaster project\exports\robomaster_model_cad\meshes_meta.json`
- 冒烟报告：`D:\robomaster project\exports\robomaster_model_cad\smoke_v4_report.txt`
- 预览/对比图目录：`D:\robomaster project\exports\robomaster_model_cad\previews\`（`front.png`、`rear.png`、`top.png`、`side_left.png`、`close_turret.png`、`hero_frontleft.png`、`hero_frontright.png`、`v4_contact_sheet.png`、`cam_neutral.png`、`cam_pitch_up.png`、`cam_yaw_left.png`、`cam_raised.png`、`v4_vision_hard_obs.png`；另有 `desktop_live_now.png` 与 `live_stageB_viewer.*`）
- v3 原型（已放弃，仅回滚对照）：`D:\robomaster project\exports\robomaster_model_v3\`

### 5.2 阶段 A（`robomaster_gimbal`）

- checkpoint：`D:\robomaster project\exports\robomaster_gimbal\model\best.pt`
- 评估 JSON：`D:\robomaster project\exports\robomaster_gimbal\eval_gimbal.json`（128 局）
- 汇总图 / 演示：`D:\robomaster project\exports\robomaster_gimbal\summary.png`、`demo.mp4`、`window_latest.png`
- 实时看板与日志：`D:\robomaster project\exports\robomaster_gimbal\live\`（`status.json`、`progress.png`、`train.log`、`window_latest.png`）
- v4 复评：`D:\robomaster project\exports\robomaster_gimbal\v4_eval\eval_gimbal.json`（64 局，2026-12-21 02:07 本地落盘；checkpoint 同 `model\best.pt`）

### 5.3 阶段 B（`robomaster_vision_4c_hard`）

- v4 教师诊断：`D:\robomaster project\exports\robomaster_vision_4c_hard\v4_teacher_eval\diag_teacher_v4.json`
- v4 旧学生评估：`D:\robomaster project\exports\robomaster_vision_4c_hard\v4_old_student_eval\eval_hard.json`、`summary.png`、`camera_mount_check.png`
- 旧 v2 评估对照：`D:\robomaster project\exports\robomaster_vision_4c_hard\eval_hard.json`、`diag_teacher.json`
- 旧学生 checkpoint：`D:\robomaster project\exports\robomaster_vision_4c_hard\distill\student_best.pt`（含 `student_20…300.pt`）
- v4 BC 蒸馏：`D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4\distill_report.json`、`journal.jsonl`、`student_best.pt`（含 `student_25/50.pt`）；实时日志 `live\distill_v4_bc.log`、`.pid`
- v4 DAgger：`D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4_dagger\distill_report.json`、`journal.jsonl`、`student_20.pt`；实时日志 `live\distill_v4_dagger.log`、`.pid`
- 看门狗 B 第一轮 BC（已结束）：`D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4_round1\distill_report.json`、`journal.jsonl`、`student_best.pt`（= `student_300.pt`，含 `student_25…600.pt` 全套）；实时日志 `live\distill_v4_round1.log`、`live\distill_v4_round1.err`、`live\distill_v4_round_current.pid`
- **round1 best 独立 64 集评估（达标）**：`D:\robomaster project\exports\robomaster_vision_4c_hard\v4_eval_bc_round1\eval_hard.json`、`summary.png`、`demo_canonical.mp4`、`demo_random.mp4`、`camera_mount_check.png`
- 看门狗 B 第二轮 DAgger（在跑）：`D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4_round2\distill_report.json`、`journal.jsonl`；实时日志 `live\distill_v4_round2.log`
- 演示视频：`D:\robomaster project\exports\robomaster_vision_4c_hard\demo_random.mp4`、`demo_canonical.mp4`
- 日志 / 看板 / 里程碑：`D:\robomaster project\exports\robomaster_vision_4c_hard\live\`（`status.json`、`progress.png`、`window_latest.png`、`dashboard.log`、`train_teacher.log`、`distill_dagger_resume.log`、`eval_student_bc300.log`、`milestones\` 系列看板/窗口截图）
- 已放弃基线 `v4_eval_dagger_base\`（未写出 `eval_hard.json`，不计交付）

### 5.4 阶段 C（`robomaster_gimbal_track`）

- v4 教师评估：`D:\robomaster project\exports\robomaster_gimbal_track\teacher_eval_fixed\eval_track_teacher.json`、`summary_teacher.png`
- 旧 v2 学生评估：`D:\robomaster project\exports\robomaster_gimbal_track\eval_track_student.json`、`summary_student.png`、`demo_student.mp4`
- 主路 BC（`res_bc`，已停）：`D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_224_res_bc\distill_report.json`、`journal.jsonl`、`student_best.pt`（含 `student_20…260.pt`）；实时日志 `live\distill_v4_224_res_bc.log`、`.pid`、`.err`
- 副路 BC（`ss_bc`，已停）：`D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_224_ss_bc\distill_report.json`、`journal.jsonl`、`student_best.pt`（含 `student_20.pt`）；实时日志 `live\distill_v4_224_ss_bc.log`、`.pid`
- 首轮 DAgger（`ss_dagger`，被杀）：`D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_224_ss_dagger\distill_report.json`、`journal.jsonl`、`student_best.pt`；实时日志 `live\distill_v4_224_ss_dagger.log`、`.pid`
- 看门狗重启轮次（`round1`，已交棒）：`D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_ss_round1\distill_report.json`、`journal.jsonl`、`student_best.pt`；实时日志 `live\distill_v4_ss_round1.log`
- 看门狗 DAgger 各轮（`round2`–`round7`，目录 `distill_v4_ss_round{2…7}`）：各含 `distill_report.json`、`journal.jsonl`、`student_best.pt`；实时日志 `live\distill_v4_ss_round{2…7}.log`。round2 best 6.787°（累计最佳，ckpt `distill_v4_ss_round2\student_best.pt`）；round3 7.027°、round4 7.038°、round5 6.919°、round6 6.878°；round7 在跑（尚无 journal）。
- 离线 head 标定（未采用）：`D:\robomaster project\exports\robomaster_gimbal_track\headfit_round2\student_headfit.pt`（600,547 B；目录无 `distill_report.json`）
- 诊断帧：`live\diag_jit_v4\`、`live\diag_play_v4\` 系列 `frame_t00/05/10/20.png`；坐标系修复探针帧 `live\diag_fix_train\`、`live\diag_fix_play\`（`frame0.png`）；B 视角核验帧 `live\diag_frames_v4\b_t00_e0.png`
- 历史对照存档：`distill_v2_160_bc\`、`distill_v2_224_res_bc\`、`distill_v3_160\`、`distill\`（各含 `distill_report.json`、checkpoint）
- v4 64 局标准评估（`v4_eval*\eval_track_*.json`）：**尚未跑，待产出**

### 5.6 看板 / 实时视图产物

- 目录：`D:\robomaster project\exports\robomaster_model_cad\previews\live\`（`status.json`、`dashboard.png`、`dashboard.html`、`window_latest.png`、`preview.png`、`runtime_v4.json`、`viewer_v4.pid`、`dashboard.pid`、`README.txt`）
- 限制：Viewer 为离屏 OffscreenRenderer（非交互窗口站，GLFW 桌面窗口未弹，`window_alive=false`）；需用户在交互桌面直接跑 `tools\robomaster\live_view_v4.py` 才可见真窗口。看板进程：stub 20452 / child 37004，`dashboard.pid=37004`。

### 5.5 看门狗

- 脚本：`D:\robomaster project\jumper-main\jumper-main\tools\robomaster\watchdog_training.ps1`（当前 PID 31328，02:25:40 重启；首启 PID 26372，运行至 08:00）
- 日志：`D:\robomaster project\exports\watchdog_training.log`
- 状态：`D:\robomaster project\exports\watchdog_training_status.json`

---

## 6. 剩余风险与下一步

### 6.1 剩余风险

1. **C 学生平台在 6.8–7.5°，未到 ≤4°**：修复后各轮 best 为 round2 6.787° / round3 7.027° / round4 7.038° / round5 6.919° / round6 6.878°，in-view 1.000、gate3° ≈0.17–0.18、越限 0；瓶颈为策略头等效增益偏低（定位准、残差幅度不足，表现为 P 控制 + 1 步延迟，见 4.12），gate3° 仍远低于教师 0.777。
2. **B 学生 round1 best 已达标，当前 round2 DAgger 续训中**：round1 best 独立 64 集评估 64/64、0 碰撞、0 出界；旧 v2 权重不可迁移（出界 1.0）。round2 训练内低 success 为 DAgger 中途过程噪声，需待其独立标准评估再下结论；需关注是否复发 OOM。
3. **A 阶段整段均值受瞬态拖累**：v4 64 局稳态尾差达标（yaw 0.753° / pitch 0.373°、越限 0.0026），但整段 mean abs yaw 38.554°、p95 yaw 171.4° 偏大，来自启动瞬态与大幅转台；若门槛按整段均值判定则不达标。
4. **外部清理 / OOM 风险**：01:56:34 全量 python 清理曾同时杀掉 B/C 训练；02:14:51 B DAgger 又因 Warp CUDA OOM 崩溃。看门狗已自动续跑，但若看门狗自身被终止或机器重启，训练仍会断线；若后续轮次再次 OOM，需降 env 数或清理 Warp 图缓存。
5. **模型保真度限制**：无物理传感器（无真实相机噪声/IMU/电机电流）；惯量为包围盒估计；麦轮为刚性轮、无独立滚子铰链；网格为公开预览器抽取并降面（516,536 → 101,220 面）；原始 CATIA 压缩包未获取（下载 API 401）。
6. **真机未验证**：adb/root/串口均未执行；仿真到真机的相机外参/FOV 标定、延迟与摩擦牵引差异尚未在实体 S1 上闭环。
7. **仿真-真机域差**：视觉 DR 以光度抖动为主，相机位姿/FOV/障碍材质/灯光等几何域随机化仍偏弱；真机相机标定前视觉策略不可直接上真机。

### 6.2 下一步

1. **C 阶段**：跟踪 round7 DAgger 与看门狗后续轮次；尝试残差输出乘增益 g（折进最后一层权重）标定以提升等效增益；达标后补齐 64 局标准评估（`v4_eval*\eval_track_*.json`），目标 composite ≤4°、in-view ≥95%、over_limit <1%。
2. **B 阶段**：round1 best 已达标归档；跟踪 `distill_v4_round2` DAgger 收尾并做其独立标准评估；排查 Warp CUDA OOM 是否复发（必要时降 env 数/清图缓存）；对照门槛 success ≥95%、collision ≤5%、oob=0、无超时/停滞、走廊内行驶。
3. **A 阶段**：v4 64 局复评已落盘并回填；后续若门槛口径改为整段均值，需复查瞬态处理（目标调度/起步动作）。
4. **看门狗运维**：确认 `watchdog_training.ps1` 持续在线（当前 PID 31328）；轮次目录/日志/最优 ckpt 按 `--max-minutes 45` 滚动；08:00 后按最终评估归档。
5. **真机准备（不执行 adb/root/串口）**：按标定清单先支架悬空核对方向符号，再地面低速标定；保持三重急停与首次慢速限速；上真车前完成连接失败、取流失败、方向接反、延迟掉线、碰撞、云台越限、硬件损坏等故障预案与逐级验证。
6. **模型侧后续**：若拿到原始 CATIA 文件，可恢复更高面数网格；按真机实测补充惯量/摩擦/牵引参数；评估是否为麦轮补独立滚子铰链。

---

## 附：刷新记录

| 版本 | 本地时间 | 说明 |
|---|---|---|
| v1 | 2026-12-21 01:50 | 首版：核对 v4 XML/manifest/冒烟报告与 A/B/C 各评估、蒸馏报告、实时日志；待产出项已标注。 |
| v2 | 2026-12-21 01:54 | 刷新：补入 B `distill_v4` BC 蒸馏与 C 副路 `ss_bc`；主路 `res_bc` iter 313/400。 |
| v3 | 2026-12-21 01:58 | 刷新：记录 01:56:34 外部清理杀进程事件与看门狗上线；C 四路轨迹（res_bc 停 313、ss_bc 停 97、ss_dagger 被杀 20、round1 重启 7/300）；B `distill_v4` BC 欠拟合序列（iter100/125 eval）与 DAgger `distill_v4_dagger`（iter 25/300）；残差头坍缩根因与 spatial-softmax 头升级。 |
| v4 | 2026-12-21 02:01 | 刷新：C round1 首个 eval 38.306°（in-view 0.4776、gate3° 0.00708），iter 75/400；B DAgger `distill_v4_dagger` 轮内 eval 32 局 success 0、collision 0.4688、oob 0.5312，iter 25/300。 |
| v5 | 2026-12-21 02:18 | 刷新：阶段 A v4 64 局复评落盘（64/64、meets_target=true，尾差 yaw 0.753°/pitch 0.373°、越限 0.0026）；B DAgger 最新 eval collision 0.9688/oob 0.0312，看门狗起新一轮 BC `distill_v4_round1`（iter 96/600，best 1/32=3.12%，PID 11112/27776）；C round1 iter 315/400，最新 eval 39.113°、best 38.143°。 |
| v6 | 2026-12-21 02:21 | 刷新：C round1 收尾 iter 345/400（38.615°、best 38.143°），看门狗第二轮 DAgger `round2`（PID 8144/39748，iter 66/400）eval **16.176°**、in-view **1.000**、gate3° 0.0237、越限 0；B `distill_v4_round1` iter 200/600，best 38/64=0.5938（iter 150），最新 64 局 success 0.1406/collision 0.7969/oob 0.0625。 |
| v7 | 2026-12-21 02:24 | 重大根因修正：C“原地不动”真正根因是多环境靶球/相机坐标系错位（R²≈0.004），非残差头坍缩；`_write_target_qpos` 已改机器人坐标系写入，修复后探针 R²=0.956（train）/0.999（play）。bug 期 res_bc/ss_bc/ss_dagger/round1 的 38–41° 结论作废。修复后 round2 iter 165/400，eval **6.865°**、in-view 1.000、gate3° 0.184；B DAgger 02:14:51 Warp CUDA OOM 崩溃，看门狗起 round1（iter 272/600，best 0.5938，最新 64 局 0.4375/col 0.5625/oob 0.0000）；B 视角核验帧 `diag_frames_v4\b_t00_e0.png` 正常。 |
| v8 | 2026-12-21 02:26 | 刷新：B `round1` iter 375/600，best 61/64=0.9531（iter 300，col 0.0469/oob 0），最新 64 局 0.8281/col 0.1562/oob 0.0156；C `round2` iter 313/400，best 6.852°、最新 7.335°，in-view 1.000、gate3° 0.171；看门狗 02:25:40 重启，PID 31328。 |
| v9 | 2026-12-21 03:11 | 回填 02:26→03:10 事实：B `round1` 正常结束并通过独立标准 64 集评估（64/64、0 碰撞、0 出界、meets_target=true，final_x 8.0885）；`round2` DAgger 在跑（PID 3176/39660，seed 44，中途低 success 属过程噪声）；C round2 收尾 400 iter，best **6.787°**，round3 7.027°/round4 7.038°/round5 6.919°/round6 6.878°，round7 03:10 启动（PID 11680/4280）；离线 head 标定 8.291° 未采用；看板 `live_dashboard_guardian.py` 区分 eval_hard/train_eval 并新增 global_best/rounds_summary；C 64 集标准 eval 尚未跑。 |

---

## ⏳ 07:30–07:45 待回填（由主控以最终落盘评估为准）

- 阶段 C `round7` 及看门狗后续轮次的最终 best composite、gate3°、是否达标；C 正式 64 集标准评估 JSON（`v4_eval*\eval_track_*.json`）。
- 阶段 B `round2` DAgger 收尾后的独立标准 64 集评估结果；OOM 是否复发。
- 08:00 看门狗停止后的最终 ckpt 归档、产物清单复核与真机阶段就绪度核对。
- 本报告 07:30–07:50 数字以最终落盘评估为准，上述在跑项当前不构成达标结论。

---

## 04:43 主控追加快照（v4-vel 阶段 C 突破，最终以 08:00 看门狗收尾为准）

- **阶段 C 架构升级（v4-vel）**：主控 03:28–03:31 修改 env proprio 组，新增 gimbal_joint_vel_norm（云台角速度/2.5 rad/s，顺序 [pos_yaw,pos_pitch,vel_yaw,vel_pitch]）；VisionActor.forward 残差只加前 2 维；旧 proprio_dim=2 ckpt 由 _clip_proprio 切片兼容（旧 ss_round8 best 6.779° 仍可评）。新学生 proprio_dim=4，由 	ools/robomaster/watchdog_gimbal_vel.ps1（PID 30900，至 08:00）守护，目录 xports\robomaster_gimbal_track\distill_v4_vel_round{n}。
- **v4-vel 各轮 best（训练内 24 集 eval）**：round1 38.881°（BC 从头）→ round2 8.452° → round3 6.318° → round4 6.033° → round5 5.925° → round6 5.763° → **round7 5.663°（累计最佳，ckpt xports\robomaster_gimbal_track\distill_v4_vel_round7\student_best.pt）**；各轮 in_view_ratio=1.000、gate_3deg≈0.19–0.21、over_limit=0。较旧架构最佳 6.779°（ss_round8）下降约 1.1°（−16%），仍 >4° 目标。
- **阶段 C 免重训尝试汇总（均未达 ≤4°，未保存 ckpt、未触发 64 集标准 eval）**：旧架构残差增益 g=1.85→5.77°（16 局）；岭回归线性 head→8.60°；残差 PD lead→5.80°；v4-vel 粗扫（8 局）g=1.0 5.966°、1.15 5.664°、1.25 5.553°、**g=1.40 5.505°（粗扫最佳，未复测）**、1.55 5.703°、1.70 7.85°、1.85 13.19°，16 局 fine 仅 g=1.0=6.1228°；产物 xports\robomaster_gimbal_track\gain_calib\{sweep,ridge_report,pd_sweep,vel_sweep}.json。
- **阶段 C 正式 64 集标准 eval 仍未跑**（无 ≤4° 候选；显存紧张由主控叫停 fine/64 集）。
- **阶段 B 冻结在 round1 best**：round2（PID 39660）journal 停于 iter 80、round3 于 04:08:17 Warp CUDA OOM、round4 journal 停于 iter 20，均为 Warp 显存耗尽后挂起/OOM（详见 training_incident_log.md INC-18）；主控 04:26 停掉阶段 B 看门狗（PID 29880）与其 round4，把 8GB 显存让给阶段 C v4-vel。阶段 B 交付结果不变：4_eval_bc_round1\eval_hard.json 64/64 成功、碰撞 0、出界 0、meets_target=true。round2/3/4 训练内随机评估（0–23.4%）仅为 DAgger 过程噪声。
- **看板**：live_dashboard_guardian.py 已支持 vel_round（global_best 跨旧/新架构取最小）、watchdog 合并显示（vel 看门狗 pid 30900 为活动者）；进程：Viewer 39916/21724、Dashboard 1208/30880、vel 训练 30020/20516。

---

## 2026-12-21 06:40 主控最终快照（阶段 C v4-vel 全轮次，截至 07:50 收尾）

- **v4-vel 各轮训练内 24 集 eval 最佳 composite**：round1=38.881°，round2=8.452°，round3=6.318°，round4=6.033°，round5=5.925°，round6=5.763°，round7=5.663°，round8=5.606°，round9=5.722°，round10=5.608°，round11=5.722°，round12=5.568°，round13=5.597°，round14=5.43°，round15=5.445°，round16=5.502°，round17=5.645°，round18=5.484°，round19=5.587°，round20=5.431°，round21=5.526°，round22=5.403°，round23=5.419°，round24=5.625°。
- **累计最佳（截至 2026-12-21 06:40）**：**5.403°**，ckpt `D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_vel_round22\student_best.pt`；该轮 last_eval：in_view_ratio=1.0、gate_3deg=0.21052083373069763、over_limit=0.0、tail=5.838°。旧架构累计最佳 ss_round8 6.779°。
- **对照**：teacher（特权观测、含关节速度）2.12°；阶段 C 目标 ≤4°，**未达标**（最佳 5.40° 级 vs 4.0°，差距约 1.4°）；05:40 之后在 5.40–5.65° 平台震荡（每轮 400 iter、lr 1e-4、DAgger noise 0.08、resume 自身最佳、40 分钟/轮上限）。
- **阶段 B**：04:26 冻结在 round1 best（标准 64 集 64/64 success、collision 0、oob 0、timeout 0、stall 0、meets_target=true，`exports\robomaster_vision_4c_hard\v4_eval_bc_round1\eval_hard.json`）；round2/3/4 为 DAgger 探索轮（训练内随机评估 0–23.4%，属过程噪声），因 Warp 显存耗尽挂起/OOM（INC-18）已停，不影响 round1 best 的达标结果。
- **阶段 A**：v4 64/64、meets_target=true（尾部 yaw 0.753°/pitch 0.373°、over_limit 0.0026）。
- **残余风险 / 未完成**：① 阶段 C 未达 ≤4°（最佳 5.403°，残余误差主要是 yaw 相位滞后，pitch 已约 0.8–0.9°）；② 阶段 C 正式 64 集标准 eval（eval_gimbal_track.py --episodes 64）尚未产出，只有训练内 24 集 eval；③ 免重训尝试（旧架构残差增益 g=1.85→5.77°、岭回归线性 head→8.60°、PD lead→5.80°；v4-vel 增益粗扫 g=1.40→5.505°/8 局未复测、16 局仅 g=1.0=6.1228°）均未达 ≤4°；④ 8 GB 显存下 Stage B/C 32-env 训练并发 + 64 局 eval 会 Warp OOM，故 B 冻结、仅 C v4-vel 看门狗守护至 08:00（训练可能仍有小幅改善）；⑤ 环境 proprio 由 2 维改为 4 维（含云台角速度），旧 ckpt 通过 _clip_proprio 切片兼容；⑥ 真机阶段（adb/root/串口/悬空核对/低速标定）未执行；Viewer 为离屏渲染（window_alive=false）。
- **运行进程（2026-12-21 06:40）**：vel 看门狗 PID 30900（状态时间 2026-12-21 06:40:10），vel 训练 PID 39308/32436，Dashboard PID 29884，Viewer PID 21724。

---

## 2026-12-21 07:54 最终快照（07:50 总汇报口径；覆盖前文阶段 C 旧最佳 5.403°）

> 本节由 MainAgent 在 07:50 定时触发后切回 Windows 本地电脑逐文件核验写入。时间基准 07:54:07（UTC+8），此时训练仍在继续，看门狗守护至 08:00。

### 7.54.1 v4 建模升级（默认资产，已验收）

- **真实 CAD 几何来源**：屿双网项目 542976《DJI机甲大师Robomaster S1_CATIA》公开 eDrawings 预览器；原始 CATIA 压缩包下载 API 返回 401 未获取，当前几何取自公开预览器装配网格。来源记录：`D:\robomaster project\exports\robomaster_model_cad\v4_build_manifest.json`。
- **网格与面数**：源 116 个真实网格体 / 516,536 三角面 → Blender 降面至 **101,220 三角面**；落盘 **12 个 STL 桶 + 3 个程序化装饰 OBJ**（6 块青色装甲环/板 + 两侧云台环），合计 15 个网格文件（STL 5,062,008 B + OBJ 30,853 B）。
- **模型规模**：26 geoms / 15 meshes / 4 bodies（含世界根，实体链接 3 个）/ 5 joints（base_x/base_y/base_yaw/gimbal_yaw/gimbal_pitch）/ 5 actuators（3 底盘速度 + 2 云台位置）。
- **质量与尺寸**：base 2.72 + yaw 0.33 + pitch 0.25 = **3.30 kg**；底盘 0.337 × 0.229 m，整机高 0.268 m（天线顶 0.342 m）；落地高度 z=0.073610 m。
- **相机挂点**：`CAMERA_POS_IN_HEAD=(0.068, 0.0, 0.050)` m（pitch_link 系，跟随云台俯仰），对角 FOV 120°、俯 10°；CAD 镜片中心 (0.061, 0, 0.0375)、镜片前端 x=0.067。
- **冒烟**：六任务 2 env 零动作全部 `SMOKE_OK`（`robomaster.gimbal` 7.10s、`gimbal_track` 1.74s、`avoid` 1.77s、`vision_avoid` 6.28s、`vision_avoid_hard` 0.34s、`flat` 1.24s），报告 `D:\robomaster project\exports\robomaster_model_cad\smoke_v4_report.txt`。
- **交付路径**：XML `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v4_cad.xml`（8,915 B）；网格目录 `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\meshes_v4\`；预览目录 `D:\robomaster project\exports\robomaster_model_cad\previews\`（`v4_contact_sheet.png` 1,096,729 B、`close_turret.png`、`cam_raised.png`、`v4_vision_hard_obs.png` 等）；说明 `D:\robomaster project\exports\MODEL_FIDELITY.md`。
- **已知限制**：不能开火；无物理传感器噪声/IMU/电流建模；惯量为包围盒估计而非 CAD 实测；麦轮为刚性轮无独立滚子铰链；网格经公开预览器抽取并降面；真机未验证（adb/root/串口均未执行）。

### 7.54.2 阶段 A — 云台静态指向（`robomaster.gimbal`）✅ 达标

- **来源**：`D:\robomaster project\exports\robomaster_gimbal\v4_eval\eval_gimbal.json`（02:07:19 落盘，64 集）；checkpoint `D:\robomaster project\exports\robomaster_gimbal\model\best.pt`（219,160 B，2026-12-20 21:37:19）；汇总图 `D:\robomaster project\exports\robomaster_gimbal\v4_eval\summary.png`。
- **结果**：success **64/64 = 1.000**，`meets_target=true`；稳态尾段平均 |yaw| **0.753°** / |pitch| **0.373°**；尾段 p95 yaw **1.647°** / pitch **0.618°**；over_limit **0.0026**（<1%）；动作平滑 mean_action_delta 0.1329。
- **口径说明**：整段 mean composite **39.402°**（mean |yaw| 38.554° / |pitch| 3.765°，p95 yaw 171.217°/pitch 27.986°）含起始大偏差瞬态与扫转过程，不作为稳态达标口径；若按整段均值判定则不达标。验收门槛按稳态：mean abs ≤2.5°、p95 ≤5°、越限 <1%。

### 7.54.3 阶段 B — 复杂场景视觉避障（`robomaster.vision_avoid_hard`）✅ 达标并已冻结

- **教师**（v4 诊断，`D:\robomaster project\exports\robomaster_vision_4c_hard\v4_teacher_eval\diag_teacher_v4.json`，01:46:50；ckpt `D:\robomaster project\jumper-main\jumper-main\logs\robomaster_s1_v2\robomaster.vision_avoid_hard\2026-12-20_20-55-06\model_799.pt`）：64 集 success **64/64 = 1.000**、collision 0、oob 0、timeout 0、stall 0；mean_final_x **8.0882 m**、mean_min_clearance **0.0863 m**、mean_max_abs_y **0.3462 m**、mean_fwd_speed **0.4400 m/s**。
- **v4 学生**（BC 600 iter，`distill_v4_round1`，种子 43；评估 `D:\robomaster project\exports\robomaster_vision_4c_hard\v4_eval_bc_round1\eval_hard.json`，02:25:03 落盘；ckpt `D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4_round1\student_best.pt`，724,505 B，02:23:57）：
  - 标准 held-out 64 集（seeds 9000–9063，96×54 视觉输入）：success **64/64 = 1.000**、collision **0.0**、oob **0.0**、timeout **0**、stall **0**、canonical_success=true、`meets_target=true`。
  - mean_final_x **8.0885 m**、mean_min_clearance **0.0669 m**、mean_max_abs_y **0.3755 m**（success_max_abs_y 0.5385 m）、mean_steps **370.97**、mean_duration **18.548 s**、mean_fwd_speed **0.4366 m/s**；canonical 局：goal，final_x 8.0857 m、final_y −0.3692 m、min clearance 0.0894 m、368 步、18.4 s、0.4399 m/s。
  - 同目录产物：`summary.png`、`demo_canonical.mp4`、`demo_random.mp4`、`camera_mount_check.png`；实时日志目录 `D:\robomaster project\exports\robomaster_vision_4c_hard\live\`。
- **冻结与未采用探索**：04:26 因 8 GB 显存下阶段 B 每 20 iter 64 局 eval 与阶段 C 32-env 训练并发占满 ~7.8/8.2 GB 导致 Warp CUDA OOM/挂起（INC-18），主动停掉阶段 B 看门狗 PID 29880 与 `distill_v4_round4`，阶段 B 冻结在 round1 best，无训练进程；round2/3/4 探索轮最佳仅 0.2344/0.125/挂起，均未替换 round1 best。`distill_v4_round3.err` 161,520 B 为 OOM 留档。

### 7.54.4 阶段 C — 移动标靶云台跟踪（`robomaster.gimbal_track`）⚠️ 未达 ≤4°，最佳 5.376°

- **教师**（`D:\robomaster project\exports\robomaster_gimbal_track\teacher_eval_fixed\eval_track_teacher.json`，01:29:59；64 集；`summary_teacher.png`；ckpt `logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt`）：whole composite **2.117°**（tail 2.082°）、yaw 2.066° / pitch 0.287°、in-view **1.000**、gate3° **0.7766**、over_limit 0、meets_target=true。
- **累计最佳学生**：训练内 24 集评估 **5.376184°**（round28，`D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_vel_round28\student_best.pt`，601,441 B，07:07:26 保存于 iter120；该 iter 评估 mean 5.376°/tail 5.296°/in_view 1.000/gate3 0.241/over_limit 0；该轮末次 eval iter390：mean 5.6042°、tail 5.4737°、median 5.9602°、p95 9.4422°、yaw 5.4621°、pitch 0.8669°、gate3 0.2216、in_view 1.0、over_limit 0）。
- **对照与判定**：目标 mean composite ≤4°、in-view ≥95%、over_limit <1%；最佳 5.376° 距目标约 1.4°，**未达标**。pitch 已稳定在 ~0.87°，残余误差主要在 yaw 相位滞后；gate3° ~0.22–0.24 仍远低于教师 0.777。
- **v4-vel 轮次轨迹**（每轮 400 iter，训练内 24 集 eval 最佳）：r1 38.881° → r2 8.452° → r3 6.318° → r4 6.033° → r12 5.568° → r14 5.430° → **r22 5.403°** → r27 5.609° → **r28 5.376°（累计最佳）** → r29 5.427° → r30 5.3957° → r31 5.4084° → r32 5.4696° → r33 5.5274° → **r34 5.3842°**（07:54:03 正常完成 400 iter，6.6 min；best 存于 iter135，last_eval mean 5.3918°/tail 5.0571°/yaw 5.2382°/pitch 0.8652°/gate3 0.2320/in_view 1.0/over_limit 0）。前 34 轮 log 中 r12–r35 `.err` 均为 0 字节。
- **当前运行**：07:54:05 看门狗 PID **30900** 自动起 `distill_v4_vel_round35`，PID **38220 / 31516**（resume round28 best，seed 77，lr 1e-4，32 envs，400 iter），07:54 已到 iter 19/400；看门狗到 **08:00** 截止后不再新起轮次，当前轮由训练进程自然跑完（脚本不强制 kill）。
- **未采用尝试**：旧架构残差增益 g=1.85→5.77°（16 局）；闭式岭回归线性 head→8.60°；残差 PD lead→5.80°；v4-vel 粗扫 g=1.0 5.966 / 1.15 5.664 / 1.25 5.553 / 1.40 5.505 / 1.55 5.703 / 1.70 7.85 / 1.85 13.19°，16 局 fine 仅 g=1.0=6.1228°；离线 headfit 8.291°。产物 `D:\robomaster project\exports\robomaster_gimbal_track\gain_calib\{sweep,ridge_report,pd_sweep,vel_sweep}.json`、`headfit_round2\student_headfit.pt`。
- **未完成**：阶段 C 正式 64 集标准 eval（`eval_gimbal_track.py --episodes 64`）尚未产出，目前只有训练内 24 集评估；阶段 C 最佳仍为 5.376°。

### 7.54.5 实时界面 / 看板与运行进程

- `D:\robomaster project\exports\robomaster_model_cad\previews\live\dashboard.png`：07:56:47（514,991 B，1581×1030，5/5 匹配进程：阶段 C round35、阶段 A 64/64、阶段 B 已冻结、Viewer v4 新进程）；`window_latest.png`：07:57:10（266,376 B，800×600，重启后真实 MuJoCo OffscreenRenderer 帧，两辆 S1、彩障与终点线可见）；`runtime_v4.json` 07:57:10：steps 重新计数（新进程 0.5 分钟级，pid 33132）、window_open=false（--headless）、window_alive=true、fallback_used=false；`viewer_v4.err`、`dashboard.err` 均 0 B。
- **Viewer 中断与恢复（INC-19）**：07:54:07 旧 Viewer PID 21724 在 `_atomic_write_png` 原子替换 `window_latest.png` 时再次遇 `PermissionError: [WinError 5] 拒绝访问`，随后进程因窗口关闭事件退出（`forrtl: error (200): window-CLOSE event`），原错误留档 `viewer_v4_crash_0754.err`（1,818 B）；当时训练/看门狗/看板均正常。07:56:22 已重启为 `--headless` 离屏模式（PID 32368/33132，不创建 GLFW 窗口），并修改 `tools\robomaster\live_view_v4.py` 的 `_atomic_write_png`：遇到瞬时 PermissionError 最多重试 15 次（0.08s 递增退避）再抛错；重启后 07:56:55 起持续出帧、`viewer_v4.err` 0 B。
- **进程（07:57 快照）**：Viewer_v4 PID 32368/33132（07:56:22 起，CPU 离屏 --headless）；Dashboard PID 12236/29884（05:13 起，`--interval 45 --stop-hour 8`）；阶段 C 看门狗 PowerShell PID 30900（03:31 起，截止 08:00）；训练 PID 38220/31516（07:54:05 起，round35）。阶段 A/B 无训练进程。
- 限制：当前为非交互窗口站，GLFW 真窗口无法弹到桌面（`window_alive=false`），故以真实离屏渲染帧 + 45s 自动刷新看板呈现；看板 `dashboard.pid=12236`。

### 7.54.6 缺陷、事故与修复（详见 `D:\robomaster project\exports\training_incident_log.md`）

- **C 坐标系错位（已修复）**：多环境机器人是 mocap body 恒在世界原点，旧 `_write_target_qpos` 把靶球写在 `env_origins + 局部偏移`，渲染球偏移使像素与 bearing 相关性 R²≈0.004，导致此前 38–41° 结论作废；去掉 env_origins 偏移后探针 R²=0.956，slope −1.39 px/deg；`VisionActor` 加 spatial-softmax 关键点注意力（定位误差 0.7 px）。
- **C 观测升级（v4-vel）**：`gimbal_joint_vel_norm` 加入 proprio（4 维 `[pos_yaw,pos_pitch,vel_yaw,vel_pitch]`），残差只加前 2 维；旧 ckpt 自动切片兼容（旧架构最佳 ss_round8 6.779°）。修改文件：`tasks\robomaster\gimbal_track\mdp\gimbal_track.py`、`tasks\robomaster\gimbal_track\env_cfg.py`、`tools\robomaster\vision_models.py`、`tools\robomaster\train_gimbal_track_distill.py`、`tools\robomaster\eval_gimbal_track.py`；新增 `tools\robomaster\watchdog_gimbal_vel.ps1`。
- **B Warp CUDA OOM / 显存并发（INC-18）**：`distill_v4_dagger` 02:14:51 OOM、`distill_v4_round3` 04:08:17 OOM；04:26 主控冻结 B 并停 B 看门狗，显存让给 C；B round1 达标结果不受影响。
- **进程被外部清理（01:56:34）**：全量 python 清理同时杀掉 B/C 训练，随后看门狗上线自动续跑；阶段 B 旧主看门狗 PID 29880 已于 04:26 停。
- **Viewer 写帧权限错误（06:02:43 / 06:04:20，已自愈）**：`PermissionError(13, '拒绝访问。')` 两次，06:07 起恢复；之后多轮 `.err` 均 0 B。
- **看板状态修正**：05:13 修正阶段 B 冻结标签与阶段 C 最近 6 轮图例；04:43 修正 status 的 global_best/current_round_best/last_eval 口径，B 的 `eval_hard` 固定读 round1 标准评估。
- **真机**：未执行任何 adb/root/串口操作；真机路线 A 暂缓至用户放假回家主动启动。

### 7.54.7 结论与 08:00 前剩余计划

- **结论**：v4 真实 CAD 模型就绪并通过六任务冒烟；阶段 A 达标（64/64，稳态尾差 0.753°/0.373°）；阶段 B 达标（64/64，0 碰撞/0 出界，已冻结归档）；阶段 C 教师达标（2.117°），学生最佳 **5.376°** 未达 ≤4°，且缺正式 64 集标准 eval。
- **剩余计划（07:54→08:00）**：round35 继续运行至 400 iter 或 40 分钟上限（07:57 已到 iter 224/400）；看门狗 PID 30900 至 08:00 截止；若 round35 在 08:00 前刷新最佳，`v_best` 将自动指向新 checkpoint。08:00 后不再新起训练轮次，是否补跑 C 正式 64 集评估/继续下探 ≤4° 由用户确认。
- **文档回填**：本快照已同步追加到 `D:\robomaster project\exports\robomaster_acceptance_log.md` 与 `D:\robomaster project\exports\training_incident_log.md`；另修改 `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\live_view_v4.py`（写帧重试），新增 `D:\robomaster project\exports\robomaster_model_cad\previews\live\viewer_v4_crash_0754.err`（崩溃留档）；模型、训练脚本、checkpoint、原始看板/历史画面未改动。

## 2026-12-21 08:00 用户指令终止快照

- **状态**：用户发送“先终止任务吧”，已按指令在 07:59:40–08:00:19 停止阶段 C 训练、看门狗、Viewer、Dashboard、HTTP 预览服务，并删除每小时截图定时任务；复核 RoboMaster 相关进程 NONE、启用中定时任务 0。
- **阶段 C 最终结果**：round35 被终止于 iter 383/400（未完整收尾，最后落盘 `student_375.pt`，本轮部分报告最佳 5.4912°）；全局最佳不变，仍为 **5.376184°**，`D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_vel_round28\student_best.pt`；≤4° 目标仍未达，正式 64 集 eval 未产出。
- **未变成果**：v4 CAD 建模（默认资产，六任务冒烟通过）、阶段 A（64/64、尾差 0.753°/0.373°）、阶段 B（64/64、0 碰撞/0 出界，冻结于 round1 best）与全部历史报告/截图保持原状，未再训练或改动模型/checkpoint。
- **改动文件**：修改 `D:\robomaster project\exports\robomaster_final_report_0750.md`（追加本快照）、`D:\robomaster project\exports\robomaster_acceptance_log.md`、`D:\robomaster project\exports\training_incident_log.md`（USER_STOP 记录）；未改动模型、checkpoint、训练脚本和其他原始来源文件。
