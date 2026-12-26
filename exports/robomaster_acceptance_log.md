# RoboMaster S1 夜间连续迭代 · 验收与进度日志（2026-12-21 01:05 → 08:00）

> 本文件由 OrganizerAgent 维护：每 10–15 分钟追加一条进度；问题/原因/解决动作/结果都记在这里。
> **最新收盘状态以文末“2026-12-21 07:54 最终快照”为准（阶段 C 最佳 5.376°；07:54 时训练仍在跑，看门狗至 08:00）；06:40 及更早条目保留作过程记录。**
> 产物根：`D:\robomaster project\exports\`；仓库：`D:\robomaster project\jumper-main\jumper-main`；
> Python：`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`（PowerShell 用 Start-Process 带引号参数启动，避免空格路径被拆）。
> 约束：真机 adb/root/串口不执行；模型外观 v3 由 MainAgent 落盘，本 agent 负责 v3 落盘后的切换复验。

## 0. 起始状态（00:55–01:05 检查）

- 本机无任何 python/blender 进程在跑（训练/评估在用户睡前中断）。
- 阶段 A：`exports\robomaster_gimbal\model\best.pt` 已交付，128/128 稳态达标（旧结论沿用）。
- 阶段 B (4c_hard)：teacher `logs\robomaster_s1_v2\robomaster.vision_avoid_hard\2026-12-20_20-55-06\model_799.64 → model_799.pt`，diag 64 局 100% 成功、0 碰撞/出界；
  student BC v2 300 iter（96×54）`exports\robomaster_vision_4c_hard\distill\student_best.pt`，上次 eval 仅 1/64 成功；DAgger 在 iter 13/200 被中断。
- 阶段 C (gimbal_track)：teacher `logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt` 64 局：composite 2.15°、in-view 99.86%、gate 0.82、越限 0、meets=True；
  student BC 120 iter（96×54）在 `D:\robomaster project\jumper-main\exports\robomaster_gimbal_track\distill\student_best.pt`（已复制到主 exports\robomaster_gimbal_track\distill\），上次 eval 被中断。
- 文件改动（本次）：
  - `tools\robomaster\eval_vision_avoid_hard.py`（修改）：修复 `_camera_mount_check` 直接写 warp SimData qpos 的 IndexError（index 20 out of bounds, dim0=1）→ 改为用同 XML + 同相机挂载（gimbal_pitch_link, (0.05,0,0.01), 10° 下俯, diag FOV 120°）的独立原生 MuJoCo 离屏渲染，对比 gimbal_yaw=+0.45/pitch=+0.20 前后视角；顶部 `import numpy as np`。
  - 复制（新增到主 exports，不删原件）：`jumper-main\exports\robomaster_gimbal_track\{eval_track_teacher.json,summary_teacher.png,distill\*}` → `exports\robomaster_gimbal_track\`；`jumper-main\exports\robomaster_vision_4c_hard\diag_teacher.json` → `exports\robomaster_vision_4c_hard\`。

## 1. 01:07–01:10 第一轮基线评估（已有 student 立即可跑）

| 项 | 进程/产物 | 结果 |
|---|---|---|
| 阶段 C student 64 局 eval+video | PID 39740（子进程）；日志 `exports\robomaster_gimbal_track\live\eval_student.log`；JSON `exports\robomaster_gimbal_track\eval_track_student.json`；`summary_student.png`；`demo_student.mp4`（81,582 B） | **不达标**：composite mean 40.83°（whole）/40.95°（tail），in-view **0.471**，gate3° 0.0048，越限 0；关节范围 yaw [-21.4°,19.6°]、pitch [0°,8.2°] → 策略几乎只输出近零角（BC 只在“目标居中”的 teacher 轨迹上训练，covariate shift 严重）→ 需 DAgger + 分辨率提升 |
| 阶段 B student 64 局 eval（第一次） | 日志 `exports\robomaster_vision_4c_hard\live\eval_student_bc300.log` | canonical **collision**（x=1.71, min_clear 0.0007, 87 步）；random 64 局：success **0/64=0.0**，collision 34/64=0.5312，oob 30/64=0.4688，timeout 0，mean final_x 3.18，mean min_clear 0.0296，mean max|y| 0.585 → 写报告前在 `_camera_mount_check` 崩（已修，01:10 重跑 PID 30304） |

## 2. 01:15–01:56 v4 教师/旧学生评估、v4 蒸馏启动与平台判定

- **01:46:50Z（本地 01:46:50）B v4 教师诊断**：`v4_teacher_eval\diag_teacher_v4.json` 64/64 success、0 碰撞、0 出界、mean_final_x 8.0882、min_clearance 0.0863、max|y| 0.3462；ckpt `logs\robomaster_s1_v2\robomaster.vision_avoid_hard\2026-12-20_20-55-06\model_799.pt`。
- **01:49:19Z B 旧 v2 学生放 v4 复评**：`v4_old_student_eval\eval_hard.json` 64 集 success 0/64、oob 100%、mean_final_x 2.2647、max|y| 0.6539、meets_target=false → 旧 v2 权重不可迁移，确认作废。
- **B v4 BC `distill_v4`**：iter97–100 eval 0%、collision 0.94/0.59，早期欠拟合；01:56:34 被外部全量 python 清理杀掉（INC-14）。
- **C bug 期三路**：`res_bc` 停于 iter 313/400、`ss_bc` 停于 iter 97/400、`ss_dagger` 首轮被杀 iter 20；其 38–41° 平台均为坐标系错位 bug（INC-16）下结果，结论作废。

## 3. 01:57–02:15 看门狗上线、B DAgger OOM 与 round1 续跑

- **01:57 看门狗上线**：`tools\robomaster\watchdog_training.ps1`（首启 PID 26372），每 15 s 检查 B/C 训练进程，不在即自动起下一轮（独立目录/日志、`--resume` 最优 ckpt、`--max-minutes 45`）；状态 `exports\watchdog_training_status.json`，日志 `exports\watchdog_training.log`；看门狗从不 kill 进程。
- **02:14:51 B DAgger OOM（INC-17）**：`distill_v4_dagger` iter83 于 `wp_cuda_graph_launch` 报 Warp CUDA error 2 out of memory（traceback `exports\robomaster_vision_4c_hard\live\distill_v4_dagger.err`）；非指标问题，是 CUDA 显存/图资源不足。看门狗 02:15:43 自动起 B 新一轮 BC `distill_v4_round1`（PID 11112/27776，lr 1e-3，600 iters）。
- **02:25:40 看门狗重启**：PID 31328（旧 26372），`-Until 08:00 -PollSeconds 15`。

## 4. 02:18–02:26 C 坐标系错位根因修复与 round2 快速下降

- **INC-16 根因定位**：4 env 机器人都在世界原点，但 `_write_target_qpos` 把靶球写在 `env_origins + 局部位置`（2×2 网格 ±2 m），相机渲染球被网格偏移；探针实测 bearing +7.7° 的球在 px≈150、bearing −9.1° 在 px≈197，像素位置与 bearing 几乎无相关（R²≈0.004）。修复：`tasks\robomaster\gimbal_track\mdp\gimbal_track.py::_write_target_qpos` 改为机器人同一坐标系写入（靶球 geom contype=0/conaffinity=0，无碰撞）。
- **修复后探针**：DR 训练分布 `px = −1.67×bearing + 111.3`，R²=0.956；play 分布 R²=0.999，slope −1.39 px/deg，mean|px−112|=3.1。
- **round2（PID 8144/39748，DAgger，lr 3e-4，noise 0.08）**：eval iter15/30 ≈38.9° → 45: 21.56 → 60: 16.18 → 75: 11.54 → 90: 8.45 → 105: 7.29 → 120: 7.02 → 平台 6.8–7.5。

## 5. 02:25 B round1 best 独立标准 64 集评估（达标）

- `distill_v4_round1` BC 续训正常结束（journal n=600，最后 loss 0.0675515）；训练内 best_random_success **0.9531**（iter 300，ckpt `distill_v4_round1\student_best.pt` = `student_300.pt`）。
- **独立标准 64 集评估**：`v4_eval_bc_round1\eval_hard.json`（created 2026-12-20T18:25:03Z，本地 02:25:03；eval PID stub 17604 / worker 16072，已结束）。success **64/64=1.000**、collision **0.0%**、oob **0.0%**、timeout 0、stall 0、`meets_target=true`；mean_final_x **8.0885 m**、min_clearance **0.0669 m**、max|y| **0.3755 m**、success_max_abs_y 0.5385 m、mean_steps 370.97、mean_duration **18.548 s**、fwd 0.4366。canonical：goal，final_x 8.0857 m、final_y −0.3692 m、min clearance 0.0894、368 步、18.4 s、fwd 0.4399。同目录 `summary.png`、`demo_canonical.mp4`、`demo_random.mp4`、`camera_mount_check.png`。

## 6. 02:35–03:11 B round2 DAgger、C round3–round7、headfit 实验与看板改造

- **B `distill_v4_round2`（DAgger，在跑，PID 3176/39660）**：resume round1 best，96×54，32 envs，400 iters，lr 5e-4，dagger_noise 0.05，buffer 30000，**seed 44**（真实文件核对）；03:11 iter 80/400、loss 0.1035。训练内随机评估为 DAgger 中途单 ckpt，**属过程噪声、不是最终结论**：iter20 0.0/0.7656/0.2344；iter40 0.0/0.5312/0.4688；iter60 0.2344/0.7656/0.0（final_x 6.1376，min clearance 0.0101，max|y| 0.4293，fwd 0.4215）。
- **C round2–round6（修复后各轮，24 集训练内 eval）**：
  - round2：已结束（journal n=400，last loss 0.0024338），best **6.787°**（iter 270，累计最佳，ckpt `distill_v4_ss_round2\student_best.pt`），last 7.488°、gate3 0.168、yaw 7.34/pitch 0.89，lr 3e-4，无 kp-weight，seed 44。
  - round3：7.027°（last 7.229，gate3 0.173，kp-weight 1.0，lr 2e-4）；round4：7.038°（last 7.216，gate3 0.177，lr 1.5e-4）；round5：6.919°（last 7.106，gate3 0.176，lr 1e-4）；round6：6.878°（report last 7.362/tail 7.258，gate3 0.171；status.json 快照 iter330 7.139/tail 7.049，journal n=331）。
  - 共性：in_view=1.000、gate3° ≈0.17–0.18、over_limit=0、pitch≈0.9°、yaw≈7°；平台 6.8–7.5°，未到 ≤4° 门槛。
- **C round7**：03:10 看门狗启动（PID 11680/4280，lr 1e-4，kp-weight 1.0，seed 48），正在跑，尚无 journal。
- **C 诊断（现场探针，未落盘 JSON）**：attention 关键点与真实球像素 corr 0.997、mean|err| 0.7 px、RMSE 0.8 px；head 残差与教师残差 RMSE 4.9°，student residual 与 (112−bx) corr 0.725 → 等效增益偏低，表现为 P 控制 + 1 步延迟，A·ω·dt≈6.6°。教师 2.12°、in-view 1.0、gate3 0.777（`teacher_eval_fixed\eval_track_teacher.json`，ckpt `logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt`）。
- **离线 head 标定（未采用）**：`tools\robomaster\finetune_gimbal_head.py` 冻结 encoder+attention，收集 teacher+noise（8×220）/ teacher clean（8×150）/ 学生闭环（8×150），拟合 head MLP 3000 步；yaw RMSE 15.04°、pitch RMSE 2.39°；闭环 12 集 **8.291°（变差）**。产物 `headfit_round2\student_headfit.pt`（600,547 B，02:34:35；**目录无 distill_report.json**，上述 RMSE/8.291° 为探针现场值）。
- **看板 / status.json 改造**：`tools\robomaster\live_dashboard_guardian.py`（主控修改）区分独立标准评估 `eval_hard` 与训练内 `train_eval`；B 新增 `train_best_random_success`=0.9531、`best_train_run`=distill_v4_round1；C 新增 `global_best`（round2 6.787°，target 4.0，meets_target=false）、`rounds_summary`、`current_round_best_deg`。看板进程重启（stub 20452 / child 37004，dashboard.pid=37004）。看板产物 `previews\live\`（status.json、dashboard.png/html、window_latest.png、runtime_v4.json、pid 文件）；Viewer 为离屏 OffscreenRenderer，`window_alive=false`，需交互桌面跑 `tools\robomaster\live_view_v4.py` 才可见真窗口。

## 7. 事故 / 清理 / 放弃基线清单

- **被外部清理杀掉的训练进程 PID（日志无报错，INC-14）**：30480/2344、17224/27232、3684、29220/34540、21864/17444、19200。
- **INC 编号**：INC-14 外部清理杀进程；INC-16 多环境相机/靶球坐标系错位根因（已修复）；INC-17 阶段 B DAgger Warp CUDA OOM（02:14:51）。其余见 `training_incident_log.md`。
- **已放弃、不计交付**：`v4_eval_dagger_base` 未写出 `eval_hard.json`；旧 v2 学生权重（v4 复评 0/64、oob 1.0）；v3 图元原型（被 v4 真实网格替代，仅回滚对照）。
- **阶段 C 正式 64 集标准 eval 尚未跑**；`round7` 与 B `round2` 独立评估待 08:00 看门狗收尾后落盘。

## ⏳ 07:30–07:45 待回填（由主控以最终落盘评估为准）

- C round7 及后续轮次最终 best composite / gate3° / 是否达标；C 64 集标准评估 JSON。
- B round2 DAgger 收尾后的独立标准 64 集评估；OOM 是否复发。
- 08:00 看门狗停止后的最终 ckpt 归档与产物清单复核。在跑项当前不构成达标结论。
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

## 2026-12-21 07:54 最终快照（MainAgent，07:50 总汇报口径）

- **环境**：07:50 定时任务在云电脑触发，已 `manage_environment switch` 回 Windows 本地 `DESKTOP-B6NKE6G` 逐文件核验；仅做读取、上传截图与文档回填，未执行真机 adb/root/串口。
- **v4 模型**：就绪且为默认资产。`assets\robomaster\robomaster_s1_v4_cad.xml`（26 geoms / 15 meshes / 4 bodies / 5 joints / 5 actuators；15 网格文件 = 12 STL + 3 OBJ）；来源屿双网 542976 公开 eDrawings 预览器 116 个真实网格 / 516,536 三角面 → 降面 101,220；质量 3.30 kg；底盘 0.337×0.229 m、高 0.268 m（天线 0.342 m）；相机挂点 (0.068,0,0.050) m、120° FOV、俯 10°；六任务冒烟全部 `SMOKE_OK`。
- **阶段 A**：保持 `exports\robomaster_gimbal\model\best.pt`；v4 复评 `v4_eval\eval_gimbal.json`（02:07:19）64/64=1.0、`meets_target=true`，尾段 |yaw| 0.753° / |pitch| 0.373°，p95 1.647°/0.618°，over_limit 0.0026；整段 mean 39.402° 含启动瞬态，不作稳态口径。
- **阶段 B**：保持冻结于 `exports\robomaster_vision_4c_hard\distill_v4_round1\student_best.pt`（02:23:57，724,505 B）；标准 held-out 64 集 `v4_eval_bc_round1\eval_hard.json`（02:25:03）success 64/64、collision 0、oob 0、timeout 0、stall 0、`meets_target=true`，final_x 8.0885 m、clearance 0.0669 m、max|y| 0.3755 m、duration 18.548 s、speed 0.4366 m/s；教师诊断 64/64（`v4_teacher_eval\diag_teacher_v4.json`）；04:26 因显存 OOM 冻结，无训练进程，round2/3/4 未替换最佳。
- **阶段 C**：累计最佳 **5.376184°**，`D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_vel_round28\student_best.pt`（07:07:26 保存于 iter120；训练内 24 集 mean 5.376°/tail 5.296°/in_view 1.000/gate3 0.241/over_limit 0；该轮 last_eval mean 5.6042°/tail 5.4737°/yaw 5.4621°/pitch 0.8669°/gate3 0.2216）；教师 64 集 mean 2.117°、in_view 1.0、gate3 0.7766。**仍 >4° 未达标**。round29 5.427°、r30 5.3957°、r31 5.4084°、r32 5.4696°、r33 5.5274°、r34 5.3842°（07:54:03 完成 400 iter，last_eval 5.3918°/tail 5.0571°/pitch 0.8652°/gate3 0.2320/over_limit 0）；r12–r35 的 `.err` 均 0 B。
- **运行中（07:57 快照）**：round35（PID **38220 / 31516**，07:54:05 起，resume round28 best，seed 77，lr 1e-4，32 envs，400 iter）已到 iter 224/400；Viewer 旧进程 07:54:07 写帧 `PermissionError` 后因窗口关闭事件退出（原错误留档 `viewer_v4_crash_0754.err`），07:56:22 已重启为 `--headless` 离屏模式 PID **32368/33132**，`window_latest.png` 07:57:10（266,376 B）持续刷新、`viewer_v4.err` 0 B；Dashboard PID 12236/29884 正常，`dashboard.png` 07:56:47（514,991 B，5/5 进程）；看门狗 PID 30900 至 08:00 截止后不再起新轮，当前轮自然跑完。
- **未完成/风险**：C 未达 ≤4°（最佳 5.376°，差约 1.4°，残余为 yaw 相位滞后，pitch ~0.87°）；C 正式 64 集标准 eval 未产出；B 因 8 GB 显存并发 OOM 冻结；Viewer 采用离屏渲染（非交互窗口站无法弹出 GLFW 真窗口）；真机未验证。
- **回填/改动产物**：修改 `robomaster_final_report_0750.md`（顶部指引 + 07:54 快照 + Viewer 恢复记录）、本文件（顶部指引 + 07:54 快照）、`training_incident_log.md`（07:50 巡检 + INC-19）、`tools\robomaster\live_view_v4.py`（`_atomic_write_png` 增加 PermissionError 重试最多 15 次）；新增 `previews\live\viewer_v4_crash_0754.err` 留档；`viewer_v4.pid/.log/.err` 由新 Viewer 进程重写；模型、训练脚本、checkpoint、原始看板与历史截图未改动。

## 2026-12-21 08:00 用户指令终止快照

- **已停止**：阶段 C round35 训练（PID 38220/31516，停于 iter 383/400）、看门狗（PID 30900）、Viewer（PID 32368/33132）、Dashboard（PID 12236/29884）、HTTP 预览（PID 32656/37860）；复核相关进程 NONE，GPU 占用已释放；删除每小时截图定时任务，启用中任务数为 0。
- **最终指标不变**：v4 建模就绪；阶段 A 64/64、稳态尾差 0.753°/0.373°；阶段 B 64/64、0 碰撞/0 出界（冻结于 round1 best）；阶段 C 最佳仍为 **5.376184°**（round28 `student_best.pt`），未达 ≤4°，round35 部分最佳 5.4912° 未刷新全局最佳。
- **文件改动**：修改 `robomaster_final_report_0750.md`、本文件、`training_incident_log.md`（追加 USER_STOP 终止记录）；未改动模型、checkpoint、训练脚本与历史产物。
