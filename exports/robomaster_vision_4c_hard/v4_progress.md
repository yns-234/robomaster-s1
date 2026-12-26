# v4 CAD 模型复评与重训进度（Stage B vision_avoid_hard / Stage A gimbal）

- 基准模型：ROBOMASTER_MODEL=v4（robomaster_s1_v4_cad.xml），默认即 v4。
- 解释器：`D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe`
- 仓库：`D:\robomaster project\jumper-main\jumper-main`
- 启动时间：2026-12-21（Asia/Shanghai）
- 受保护进程（不得 kill）：阶段 C 训练 PID 29220/34540；play.py 窗口 PID 29864/35064；teacher diag PID 39036/32120。

## 1. Stage B teacher（低维 RL）v4 复评

- checkpoint：`D:\robomaster project\jumper-main\jumper-main\logs\robomaster_s1_v2\robomaster.vision_avoid_hard\2026-12-20_20-55-06\model_799.pt`
- 命令：`tools\robomaster\diag_teacher_hard.py --checkpoint "<ckpt>" --episodes 64 --device cuda:0 --asset active --out "D:\robomaster project\exports\robomaster_vision_4c_hard\v4_teacher_eval\diag_teacher_v4.json"`
- 结果 JSON：`D:\robomaster project\exports\robomaster_vision_4c_hard\v4_teacher_eval\diag_teacher_v4.json`
- 指标（64 集，v4）：

| 指标 | 数值 |
|---|---|
| success | 64 / 64（100%） |
| collision | 0（0%） |
| out_of_bounds | 0（0%） |
| timeout | 0 |
| stall | 0 |
| mean_final_x | 8.0882 m |
| mean_fwd_dist | 8.0973 m |
| mean_fwd_speed | 0.44 m/s |
| mean_min_clearance | 0.0863 m |
| mean_max_abs_y | 0.3462 m |

结论：teacher 在 v4 CAD 上依然满分可用，可作为 v4 蒸馏的行为/标签来源。

## 2. 旧 vision student v4 复评（旧权重，预期不可用）

- checkpoint：`D:\robomaster project\exports\robomaster_vision_4c_hard\distill\student_best.pt`（96×54，v2 上 0/64）
- 输出目录：`D:\robomaster project\exports\robomaster_vision_4c_hard\v4_old_student_eval`
- 日志：`D:\robomaster project\exports\robomaster_vision_4c_hard\live\v4_old_student_eval.log` / `.err`
- PID：13876（`live\v4_old_student_eval.pid`），已结束。
- 指标（64 集，v4）：success **0/64（0.0%）**，collision **0.0%**，out_of_bounds **100.0%**，timeout 0，stall 0，mean_final_x 2.2647 m，mean_max_abs_y 0.6539 m，meets_target=false。旧权重在 v4 相机视角下完全失效，确认需从头重训。

## 3. v4 student 重训（BC → DAgger）

### 3a. BC 从头训（PID 15092，已停止）

- 命令：`train_vision_distill_hard.py --mode bc --out ...\distill_v4 --teacher-checkpoint ...\model_799.pt --num-envs 32 --iterations 600 --eval-every 25 --eval-episodes 32 --save-interval 25 --max-minutes 30 --device cuda:0`
- 日志：`live\distill_v4_bc.log` / `.err`；PID 文件 `live\distill_v4_bc.pid`
- 输出目录：`D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4`
- 历次 eval（32 集随机布局）：

| iter | success | collision | oob | timeout | final_x | canonical |
|---|---|---|---|---|---|---|
| 25 | 0.0 | 0.5938 | 0.4062 | 0.0 | 1.0527 | collision |
| 50 | 0.0 | 1.0 | 0.0 | 0.0 | 2.9546 | collision |
| 75 | 0.0 | 0.5 | 0.5 | 0.0 | 2.3483 | out_of_bounds |
| 100 | 0.0 | 0.9375 | 0.0625 | 0.0 | 2.1348 | out_of_bounds |

BC 四次 eval 成功率一直为 0、无上升趋势（loss 0.298→0.157 但行为未达标），按预案停止 BC，转 DAgger 续训。

### 3b. DAgger 续训（PID 39276/13280，已于 02:14:51 OOM 崩溃）

- 命令：`train_vision_distill_hard.py --mode dagger --resume ...\distill_v4\student_best.pt --out ...\distill_v4_dagger --num-envs 32 --iterations 300 --eval-every 25 --eval-episodes 32 --max-minutes 30 --device cuda:0`
- 日志：`live\distill_v4_dagger.log` / `.err`；PID 文件 `live\distill_v4_dagger.pid`
- 输出目录：`D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4_dagger`
- 历次 eval（32 随机局）：

| iter | success | collision | oob | timeout | final_x | canonical |
|---|---|---|---|---|---|---|
| 25 | 0.0 | 0.4688 | 0.5312 | 0.0 | 3.5792 | out_of_bounds |
| 50 | 0.0 | 0.9688 | 0.0312 | 0.0 | 2.7091 | collision |
| 75 | 0.0 | 0.9688 | 0.0312 | 0.0 | 4.9713 | collision |

- 崩溃：02:14:51 并发 GPU 探针 + 看板渲染下 Warp CUDA error 2 out of memory / Graph launch error（INC-14）。

### 3c. 看门狗接力 round1（PID 11112/27776，BC 续训，运行中）

- 看门狗 `tools\robomaster\watchdog_training.ps1`（每 15s 巡检；当前 PID 见 `exports\watchdog_training_status.json`，本轮快照 31328）检测到无 B 训练进程后，02:15:13 自动启动 `distill_v4_round1`（BC 续训，lr 1e-3，600 iter，32 envs，eval-episodes 64）。后续训练轮次一律由看门狗接力（本轮结束自动下一轮 DAgger noise 0.05），本人不再自行起训练。
- 日志：`live\distill_v4_round1.log` / `.err`；输出目录：`D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4_round1`
- 轮内 eval 轨迹（64 随机局）：

| iter | success | collision | oob | timeout | final_x | canonical |
|---|---|---|---|---|---|---|
| 150 | 0.5938 | 0.4062 | 0.0 | 0.0 | 7.235 | goal |
| 175 | 0.1406 | 0.7969 | 0.0625 | 0.0 | 6.5461 | collision |
| 200 | 0.5781 | 0.4062 | 0.0156 | 0.0 | 7.2005 | goal |
| 225 | 0.4844 | 0.5156 | 0.0 | 0.0 | 6.7717 | goal |
| 250 | 0.4375 | 0.5625 | 0.0 | 0.0 | 6.8842 | goal |
| 275 | 0.7656 | 0.2344 | 0.0 | 0.0 | 7.6233 | goal |

- 后续 eval：iter300 success **0.9531**、collision 0.0469、oob 0、final_x 8.0012（新 best，`student_best.pt` = `student_300.pt`）；iter325 0.4219；iter350 0.8281。
- 当前 best：`distill_v4_round1\student_best.pt`（best_random_success=**0.9531**，iter300）。round1 仍在训练，看门狗结束本轮后自动接力下一轮 DAgger。

## 4. 最佳 checkpoint 标准评估（带视频，64 集）

- 评估对象：`D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4_round1\student_best.pt`
- 命令：`tools\robomaster\eval_vision_avoid_hard.py --checkpoint "<ckpt>" --episodes 64 --out "D:\robomaster project\exports\robomaster_vision_4c_hard\v4_eval_bc_round1" --device cuda:0`
- 输出目录：`D:\robomaster project\exports\robomaster_vision_4c_hard\v4_eval_bc_round1`（`eval_hard.json`、`summary.png`、`demo_canonical.mp4`、`demo_random.mp4`、`camera_mount_check.png`）
- 日志：`live\v4_eval_bc_round1.log` / `.err`；eval stub PID 17604 / worker 16072（`live\v4_eval_bc_round1.pid`），已结束。
- 指标（64  Held-out 随机局，v4）：**success 64/64（1.000），collision 0.0%，oob 0.0%，timeout 0，stall 0，meets_target=true**。
  - mean_final_x 8.0885 m，mean_min_clearance 0.0669 m，mean_max_abs_y 0.3755 m，success_max_abs_y 0.5385 m，mean_steps 370.97，mean_duration 18.548 s，mean_fwd_speed 0.4366 m/s。
  - canonical：goal，final_x 8.0857，final_y -0.3692，min_clearance 0.0894，max_abs_y 0.3692，368 步。
- 结论：阶段 B v4 视觉学生在 round1 best 上通过验收（成功 ≥95%、碰撞 ≤5%、出界 0、无超时/停滞、走廊内）。
- 备注：另有一条已放弃的基线 eval `v4_eval_dagger_base`（对象为崩溃的 distill_v4_dagger 旧 best），因目标 ckpt 已被 round1 取代且受显存/CPU 竞争拖累，中途由本人停止，未写出 eval_hard.json；不计入交付。

## 5. Stage A gimbal v4 快速复评

- checkpoint：`D:\robomaster project\exports\robomaster_gimbal\model\best.pt`（旧 v2 上 128/128 达标）
- 命令：`tools\robomaster\eval_gimbal.py --checkpoint "<ckpt>" --out-dir "D:\robomaster project\exports\robomaster_gimbal\v4_eval" --episodes 64 --device cuda:0`
- 输出目录：`D:\robomaster project\exports\robomaster_gimbal\v4_eval`（`eval_gimbal.json`、`summary.png`、`demo.mp4`）
- 日志：`D:\robomaster project\exports\robomaster_gimbal\live\eval_gimbal_v4.log` / `.err`；PID 32392（`live\eval_gimbal_v4.pid`），已结束。
- 指标（64 集，v4）：**success 64/64（1.000），meets_target=True**。
  - mean |yaw| 38.554°，mean |pitch| 3.765°，mean composite 39.402°（含转向瞬态）。
  - 尾部（收敛后）|yaw| 0.753°、|pitch| 0.373°；p95 尾部 yaw 1.647°、pitch 0.618°。
  - over_limit_rate 0.0026，mean_action_delta 0.1329。
  - yaw 全局范围 [-231.08°, 226.05°]，pitch [-19.65°, 35.35°]。
- 结论：阶段 A 云台指向策略在 v4 CAD 上仍达标（64/64 命中 2° 保持 3 步标准，尾部误差 <2°），可迁移。

## 6. 未完成 / 风险

- 阶段 B round1 训练仍在进行（看门狗接力，本轮结束自动下一轮 DAgger noise 0.05）；若后续出现更高 best 的 student_best.pt，可在 GPU 空闲时再跑一次标准 64 集 eval 覆盖/新增 `v4_eval_<tag>`。
- 本轮独立标准 eval 基于 iter300 best（轮内 eval 0.9531）；独立 held-out 64 集为 64/64、0 碰撞、0 出界。
- 风险：8GB 显存紧张，并发探针/看板渲染曾触发 Warp CUDA OOM（INC-14）；eval 串行、单次一个，遇 OOM 等 60s 重试。
- 真机阶段未执行（adb/root/串口）；待用户放假回家后按悬空核对方向 → 地面低速标定 → 限速逐级验证推进。
- 阶段 C（gimbal_track）视觉学生不在本轮范围；其靶球坐标偏移根因已修，重训由看门狗/另一路跟进。

## 7. Stage C gimbal_track 增益标定尝试（round2 best 为基础，seed 11）

背景：学生 spatial-softmax VisionActor 关键点定位 corr 0.997 / mean|err| 0.7px，但等效控制增益偏低、呈“P 律 +1 步延迟”，闭环 composite 6.8–7.5°（教师 2.12°）；目标 ≤4°，且 in_view ≥0.95、over_limit <0.01。基础 ckpt `exports\robomaster_gimbal_track\distill_v4_ss_round2\student_best.pt`。全程串行单 eval、未改训练脚本、未 kill 看门狗/训练进程。

### 7.1 残差增益缩放（烘焙进最后一层 Linear：head.2.weight/bias × g）
脚本：`tools\robomaster\gain_sweep_gimbal.py`；结果 `exports\robomaster_gimbal_track\gain_calib\sweep.json`。

| g | 局数 | composite° | tail° | p95° | in_view | gate3° | over | mean_yaw° | mean_pitch° |
|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 8 | 6.9805 | 6.9884 | 11.9422 | 1.000 | 0.1809 | 0 | 6.8342 | 0.8571 |
| 1.10 | 8 | 6.6285 | 6.6426 | 11.2771 | 1.000 | 0.1922 | 0 | 6.4850 | 0.8261 |
| 1.25 | 8 | 6.3028 | 6.3249 | 10.7395 | 1.000 | 0.2056 | 0 | 6.1623 | 0.7950 |
| 1.40 | 8 | 6.0826 | 6.0991 | 10.4866 | 1.000 | 0.2184 | 0 | 5.9454 | 0.7721 |
| 1.55 | 8 | 5.9199 | 5.9299 | 10.3213 | 1.000 | 0.2278 | 0 | 5.7855 | 0.7579 |
| 1.70 | 8 | 5.7893 | 5.7905 | 10.1911 | 1.000 | 0.2334 | 0 | 5.6565 | 0.7475 |
| 1.85 | 8 | 5.6815 | 5.6777 | 10.0874 | 1.000 | 0.2387 | 0 | 5.5497 | 0.7403 |
| 1.00 | 16 | 7.1866 | 7.2268 | 12.5754 | 1.000 | 0.1770 | 0 | 7.0440 | 0.8610 |
| 1.85 | 16 | **5.7713** | 5.7910 | 10.2308 | 1.000 | 0.2338 | 0 | 5.6426 | 0.7464 |

结论：随 g 增大 composite 下降但在 ~5.7° 趋平；g=1.85 已接近稳定域 0<k<2 上限。**未达 ≤4°**，未保存增益 ckpt（saved_checkpoints=[]）。误差主要是 yaw 滞后（pitch 已 ~0.75°）。

### 7.2 闭式岭回归线性 head（wrapper 替换 forward）
脚本：`tools\robomaster\ridge_head_gimbal.py`；样本 4224（teacher+noise / teacher clean / student 闭环），X=[ex,ey,prop_yaw,prop_pitch,1]，Y=teacher residual；结果 `exports\robomaster_gimbal_track\gain_calib\ridge_report.json`。

| λ | 局数 | composite° | tail° | p95° | in_view | gate3° | over | mean_yaw° | mean_pitch° | 离线 yaw corr / rmse |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 16 | 8.6104 | 8.6186 | 15.2906 | 1.000 | 0.1484 | 0 | 8.4067 | 1.1760 | 0.8092 / 0.0572 |
| 1e-3 | 16 | 8.6101 | 8.6180 | 15.2880 | 1.000 | 0.1483 | 0 | 8.4063 | 1.1764 | 0.8092 / 0.0572 |
| 1e-2 | 16 | 8.6100 | 8.6182 | 15.2862 | 1.000 | 0.1481 | 0 | 8.4062 | 1.1762 | 0.8092 / 0.0572 |
| 1e-1 | 16 | 8.6090 | 8.6176 | 15.2895 | 1.000 | 0.1480 | 0 | 8.4046 | 1.1795 | 0.8092 / 0.0572 |
| 1.0 | 16 | 8.6045 | 8.6142 | 15.2848 | 1.000 | 0.1486 | 0 | 8.3931 | 1.2102 | 0.8092 / 0.0572 |
| 10.0 | 16 | 8.5882 | 8.5982 | 15.2538 | 1.000 | 0.1370 | 0 | 8.3064 | 1.4852 | 0.8091 / 0.0573 |

结论：静态线性映射离线 yaw corr 仅 0.809，闭环 composite ~8.6°，反而比原 MLP（7.19°）更差。**未达标**，未保存 wrapper ckpt（saved_checkpoints=[]）。

### 7.3 结论与下一步建议
- 两条免训练/免重训路线都到不了 ≤4°：纯增益缩放极限 ~5.77°，静态线性 head 更差。
- 根因判断：教师轨迹含**速度前馈**（根据靶标/云台运动方向提前给 lead），而学生观测只有当前 bearing + 2 维 proprio，无速度项；纯 P 律带 1 步延迟，仅靠提增益受稳定域上限约束，静态回归又缺 lead 项。
- 建议（需训练侧改动，本轮未执行）：把**观测速度**（靶标 bearing 变化率、云台角速度）加入 proprio，proprio_dim 2→4，重训学生；或在动作层叠加观测速度前馈项。这是把闭环压到 ≤4° 的主要预期路径。

## 8. Stage C 残差 PD / 相位超前 wrapper（lead/derivative 补偿，seed 11）

思路：在冻结学生残差上叠加一阶差分（超前）项，状态化 wrapper，不重训：
`res_t = student(img_t, prop_t) − prop_t`；`act_t = prop_t + g·res_t + c·(res_t − res_{t−1})`，t=0 差分项取 0，新 wrapper 每次清零缓存。脚本 `tools\robomaster\pd_wrap_gimbal.py`（主扫）、`tools\robomaster\pd_extra_c.py`（补 c=2.5/3.0）；结果 `gain_calib\pd_sweep.json`。

### 8.1 粗扫（8 局/个）

| g | c | composite° | tail° | p95° | in_view | gate3 | over | mean_yaw° | mean_pitch° |
|---|---|---|---|---|---|---|---|---|---|
| 1.40 | 0.5 | 6.1291 | 6.1502 | 10.5289 | 1.000 | 0.2144 | 0 | 5.9929 | 0.7757 |
| 1.40 | 1.0 | 6.1719 | 6.1984 | 10.6396 | 1.000 | 0.2128 | 0 | 6.0327 | 0.7827 |
| 1.40 | 1.5 | 6.2258 | 6.2573 | 10.9107 | 1.000 | 0.2075 | 0 | 6.0823 | 0.7993 |
| 1.40 | 2.0 | 6.2981 | 6.3369 | 11.4210 | 1.000 | 0.2041 | 0 | 6.1538 | 0.8152 |
| 1.70 | 0.5 | 5.8214 | 5.8302 | 10.2187 | 1.000 | 0.2291 | 0 | 5.6892 | 0.7473 |
| 1.70 | 1.0 | 5.8574 | 5.8698 | 10.2971 | 1.000 | 0.2294 | 0 | 5.7217 | 0.7547 |
| 1.70 | 1.5 | 5.9088 | 5.9170 | 10.5905 | 1.000 | 0.2247 | 0 | 5.7713 | 0.7713 |
| 1.70 | 2.0 | 5.9752 | 5.9742 | 10.9638 | 1.000 | 0.2225 | 0 | 5.8349 | 0.7938 |
| 1.85 | 0.5 | 5.7105 | 5.7137 | 10.1206 | 1.000 | 0.2381 | 0 | 5.5790 | 0.7398 |
| 1.85 | 1.0 | 5.7457 | 5.7507 | 10.1284 | 1.000 | 0.2384 | 0 | 5.6117 | 0.7458 |
| 1.85 | 1.5 | 5.8013 | 5.8122 | 10.3629 | 1.000 | 0.2334 | 0 | 5.6645 | 0.7657 |
| 1.85 | 2.0 | 5.8535 | 5.8646 | 10.7913 | 1.000 | 0.2278 | 0 | 5.7128 | 0.7921 |
| 1.85 | 2.5 | 5.9400 | 5.9500 | 11.2400 | 1.000 | 0.2200 | 0 | 5.7700 | — |
| 1.85 | 3.0 | 6.1848 | 6.2000 | 12.1197 | 1.000 | 0.2200 | 0 | 5.9100 | — |

### 8.2 复测（16 局/个，粗扫前二）

| g | c | composite° | tail° | p95° | in_view | gate3 | over | mean_yaw° | mean_pitch° |
|---|---|---|---|---|---|---|---|---|---|
| 1.85 | 0.5 | **5.8031** | 5.8289 | 10.2750 | 1.000 | 0.2328 | 0 | 5.6748 | 0.7463 |
| 1.85 | 1.0 | 5.8403 | 5.8668 | 10.3292 | 1.000 | 0.2316 | 0 | 5.7103 | 0.7522 |

### 8.3 结论与物理解释
- 最佳 PD 点 g=1.85、c=0.5：16 局 composite **5.80°**，仍 >4°，`saved=[]`，未存 wrapper ckpt，未触发 64 集标准 eval。
- 差分（lead）项**单调有害**：c 从 0.5 增到 3.0，composite 与 p95 持续上升，未见提前给 lead 的收益；也没有出现 over-limit/振荡。原因：`res_t` 本身是“目标 − 当前 bearing”的 P 型残差，其一阶差分主要反映残差自身抖动与目标换向，而不是平滑的速度前馈；用残差差分做相位超前，会把噪声/反向变化放大，闭环相位余量未改善。
- 与 §7 一致：瓶颈是学生缺**观测速度**，而不是残差后处理能补的相位。免重训三条路线（增益缩放 5.77°、线性 head 8.6°、PD lead 5.80°）均未达标。
- 下一步仍指向训练侧：把 bearing 变化率 / 云台角速度加入 proprio（2→4 维）重训；在动作层叠加基于观测速度的前馈。本轮未改训练脚本。
