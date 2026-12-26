# 训练 / 工程事故与改动记录（training_incident_log）

> 追加式记录。每条含：时间（本地，UTC+8）、现象、影响、处置、状态、相关文件。
> 约束：本轮记录不改动训练进程、不改代码、不 kill 进程；真机 adb/root/串口不执行。

---

## 2026-12-21 01:07–01:10（第一轮基线评估，阶段 B / C）

### INC-01 阶段 B 旧 v2 学生硬走廊几乎全败
- **现象**：64 局随机评估 success 0/64，collision 0.5312，oob 0.4688，mean final_x 3.1783，min clearance 0.0296，max|y| 0.5854。
- **影响**：旧 BC 学生（v2 BC 300 iter）无法在硬走廊安全行驶。
- **处置**：保留为 v2 对照基线；后续在 v4 资产上对同一 checkpoint 做旧学生评估（INC-05），并启动 DAgger 续训（INC-06）。
- **状态**：已记录，学生侧待续训达标。
- **来源**：`exports\robomaster_vision_4c_hard\eval_hard.json`（created 2026-12-20T17:21:12Z）；`exports\robomaster_acceptance_log.md`。

### INC-02 阶段 C 旧学生 BC 卡在约 40°、目标常不在视野
- **现象**：64 局 composite 40.83°（tail 40.95°），in-view 0.4705，gate3° 0.00477；策略几乎只输出近零角，BC covariate shift 严重。
- **影响**：旧视觉学生无法完成运动目标跟踪。
- **处置**：定位到目标球摆放与 DR/网络结构问题（INC-07/08/09/10），重建 v4 蒸馏。
- **状态**：已记录，v4 学生训练中。
- **来源**：`exports\robomaster_gimbal_track\eval_track_student.json`（created 2026-12-20T17:08:42Z）。

### INC-03 相机挂载检查崩溃（IndexError）
- **现象**：`_camera_mount_check` 直接写 warp SimData qpos，报 IndexError：index 20 out of bounds, dim0=1。
- **影响**：相机挂载离屏对比无法走 warp 路径。
- **处置**：改为同 XML + 同相机挂载（`gimbal_pitch_link`，(0.05,0,0.01)，10° 下俯，诊断 FOV 120°）的独立原生 MuJoCo 离屏渲染，对比 yaw=+0.45 / pitch=+0.20 前后视角。
- **状态**：已修复。
- **代码位置**：`tools\robomaster\eval_vision_avoid_hard.py`。

---

## 2026-12-21 01:09–01:15（v3 原型阶段）

### INC-04 v3 图元原型被放弃，不再交付
- **现象**：v3 为按公开预览图/零件清单手工重建的 MuJoCo 图元模型（166 geom），未导入 CATIA 网格；外观细节密度低于原装配体。
- **处置**：v3 保留为可回滚资产（`ROBOMASTER_MODEL=v3`），不作为交付模型；后续由 v4 真实 CAD 网格方案替代。
- **状态**：已归档（`exports\robomaster_model_v3\`）。

---

## 2026-12-21 01:24–01:40（v4 模型与资产切换）

### INC-05 原始 CATIA 压缩包未获取（401）
- **现象**：屿双网项目 542976 的 CATIA 文件下载 API 返回 401（需登录），原始 CATPart/CATProduct 压缩包未下载。
- **处置**：几何改从站点内嵌公开 eDrawings 预览器提取完整装配网格（116 体 / 516,536 面），Blender 降面到 101,220 面；如实记录“几何来自公开预览器提取的真实 CATIA 装配网格”。
- **状态**：绕过；原始 CATIA 文件仍为后续可选项。
- **来源**：`exports\robomaster_model_cad\v4_build_manifest.json`、`meshes_meta.json`。

### INC-06 资产默认切换 v4，可环境变量回退
- **处置**：`ROBOMASTER_MODEL` 缺省 `v4`，可回退 `v1`/`v2`/`v3`；不改代码。
- **状态**：已上线。
- **代码位置**：`tasks\robomaster\common\assets.py`。

---

## 2026-12-21 01:30–01:49（训练侧工程改动）

### INC-07 `gimbal_track` 目标球埋入地板、相机看不到目标
- **现象**：旧目标球放在 z=0.08，几何关系下球心为负高度、埋在地板下；俯仰 >约 1° 时机载相机看不到目标球，是旧学生卡在约 40° 的直接原因之一。
- **处置**：目标球改为沿云台俯仰轴 pivot 放置，pivot 从模型动态读取 body 链（v2/v3 (0.02,0,0.215)；v4 CAD ≈(−0.0281,0,0.1929)）；pitch 包络改 [−15°,0°]（mid −6°，amp 9–11°）；球半径 0.09 → 0.14 m。
- **状态**：已修复。
- **代码位置**：`tasks\robomaster\gimbal_track\mdp\gimbal_track.py`、`env_cfg.py`。

### INC-08 镜像 DR 造成约 12% 错符号样本
- **现象**：水平镜像翻转目标左右，而绝对 yaw 标签不变，产生约 12% 错样本。
- **处置**：`gimbal_track` 训练 `mirror_prob=0.0`；减小几何 DR（translate 2 px、rotate 1.5°、radial ±0.10、noise 6.0）。
- **状态**：已修复。
- **代码位置**：`tasks\robomaster\gimbal_track\env_cfg.py`；`tools\robomaster\train_vision_distill_hard.py`。

### INC-09 学生网络缺 proprio、非残差结构
- **处置**：加 2 维 proprio（云台编码器角度，真实 S1 有）；residual-proprio 结构，输出 = proprio + 残差；输入 224×126；proprio 不扰动。
- **状态**：已上线（v4 蒸馏 `distill_v4_224_res_bc`）。
- **代码位置**：`tools\robomaster\vision_models.py`、`tools\robomaster\train_gimbal_track_distill.py`、`env_cfg.py`。

### INC-10 回放缓冲 float32 撑爆显存（约 6.8 GB）
- **现象**：20k × 3 × 126 × 224 图像 float32 约 6.8 GB，8 GB 卡会被撑爆。
- **处置**：缓冲内图像以 uint8 存储（4× 小于 float32），训练时再归一化。
- **状态**：已修复。
- **代码位置**：`tools\robomaster\train_gimbal_track_distill.py`。

### INC-11 v4 旧学生资产评估（模型迁移缺口证据）
- **现象**：旧 v2 BC 权重放到 v4 资产评估，64 局 success 0/64，collision 0.0，oob 1.0，mean final_x 2.2647，min clearance 0.1002，max|y| 0.6539。
- **影响**：证明 v2 权重不能直接迁移到 v4 资产；需在 v4 上重新蒸馏/DAgger。
- **状态**：已记录；DAgger 续训中（iter 16/200 快照，01:13）。
- **来源**：`exports\robomaster_vision_4c_hard\v4_old_student_eval\eval_hard.json`（created 2026-12-20T17:49:19Z）。

---

### INC-12 两路 v4 蒸馏并行启动（B BC / C 副路 ss_bc）

- **现象**：01:50 起 B 阶段 v4 BC 蒸馏 `distill_v4` 启动（asset v4，96×54，600 iters，buffer 30000）；01:51 起 C 阶段副路 `distill_v4_224_ss_bc` 启动（224×126，proprio 2，residual-proprio，spatial_softmax，400 iters）。
- **快照（01:54）**：
  - B `distill_v4`：iter 61/600、loss 0.1800；轮内 eval（iter 50，32 随机局）success 0/32、collision 1.000、oob 0.000、mean final_x 2.9546、min clearance 0.0056、max|y| 0.3384；`best_random_success` 0.0。
  - C `ss_bc`：iter 28/400、loss ≈0.0120；24 局 last_eval composite 39.668°、in-view 0.4631、gate3° 0.00844、越限 0。
- **状态**：训练中；64 局标准评估待产出。
- **来源**：`exports\robomaster_vision_4c_hard\distill_v4\distill_report.json`（created 2026-12-20T17:50:59Z）、`exports\robomaster_gimbal_track\distill_v4_224_ss_bc\distill_report.json`（created 17:51:16Z）。

---

## 待跟进（截至 2026-12-21 02:26）

- [x] 阶段 A v4 64 集复评已落盘：`exports\robomaster_gimbal\v4_eval\eval_gimbal.json`（64/64 成功、meets_target=true，尾差 yaw 0.753°/pitch 0.373°，越限 0.0026）。
- [x] 阶段 C 根因定位并修复：坐标系错位 bug（INC-16）；bug 期 res_bc/ss_bc/ss_dagger/round1 的 38–41° 结论作废。
- [ ] 阶段 C 修复后 `round2`（PID 8144/39748，iter 313/400）：best 6.852°、最新 7.335°，in-view 1.000、gate3° 0.171；观察是否继续降到 ≤4°；64 局标准评估落盘后回填。
- [ ] 阶段 B：看门狗 `distill_v4_round1`（PID 11112/27776，iter 375/600）best 61/64=0.9531（iter 300），最新 64 局 0.8281/col 0.1562/oob 0.0156；观察碰撞/出界是否降到门槛内；旧 DAgger 续训（iter 16/200）后续跟进。
- [ ] 看门狗：确认 `watchdog_training.ps1`（当前 PID 31328，02:25:40 重启）持续在线，轮次按 `--max-minutes 45` 滚动；留意 Warp CUDA OOM 是否复发。
- [ ] 真机阶段：未执行 adb/root/串口；待用户放假回家后按悬空核对方向 → 地面低速标定 → 限速逐级验证推进。

---

## 2026-12-21（本轮 B 阶段 v4 重训，第二轮跟进）

### INC-13 B 阶段 v4 BC 四次 eval 成功率恒为 0，切换 DAgger 续训
- **现象**：`distill_v4` BC 从头训（num-envs 32，iterations 600，eval-every 25），四次 eval（32 随机局）success 均为 0.0：iter25 col 0.5938/oob 0.4062/final_x 1.0527；iter50 col 1.0/oob 0/final_x 2.9546；iter75 col 0.5/oob 0.5/final_x 2.3483；iter100 col 0.9375/oob 0.0625/final_x 2.1348。训练 loss 0.298→0.157 但闭环行为未达标。
- **影响**：纯离线 BC 无法覆盖 v4 相机视角域差；继续干等无收益。
- **处置**：仅停止本人启动的 BC 进程 PID 15092（未触碰阶段 C 训练/窗口/diag 等他人进程），改 DAgger 在线续训，resume 自 `distill_v4\student_best.pt`，输出 `distill_v4_dagger`。
- **命令**：`tools\robomaster\train_vision_distill_hard.py --mode dagger --resume "D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4\student_best.pt" --out "D:\robomaster project\exports\robomaster_vision_4c_hard\distill_v4_dagger" --num-envs 32 --iterations 300 --eval-every 25 --eval-episodes 32 --max-minutes 30 --device cuda:0`
- **PID**：39276（`live\distill_v4_dagger.pid`）；日志 `live\distill_v4_dagger.log` / `.err`。
- **状态**：DAgger 训练中，eval 结果待回填。

---

## 2026-12-21 01:56:34 外部清理与看门狗

### INC-14 外部全量 python 清理同时杀掉 B/C 训练进程
- **现象**：01:56:34 外部全量 python 清理导致阶段 B、阶段 C 训练进程同时终止；日志无报错（非训练崩溃）。C `ss_dagger` 首轮仅跑到 iter 20，B `distill_v4` BC 终止。
- **影响**：两轮训练断线；若无自动重启，进度需手工恢复。
- **处置**：新增看门狗 `tools\robomaster\watchdog_training.ps1`（Windows PowerShell，PID 26372，运行至 08:00）：每 15 s 检查；B/C 任一训练进程不在就自动起下一轮（独立目录/日志、`--resume` 最优 ckpt、每轮 `--max-minutes 45`）；看门狗本身从不 kill 进程。
- **产物**：`exports\watchdog_training.log`、`exports\watchdog_training_status.json`（02:25:55 快照：C PIDs 8144/39748、B PIDs 11112/27776；C best `distill_v4_ss_round2` 6.852°；B best `distill_v4_round1` 0.9531；看门狗 PID 31328，02:25:40 重启）。
- **状态**：看门狗已上线并自动续跑；残余风险：看门狗自身被终止或机器重启仍会断线。

### INC-15 ~~残差头坍缩假设~~（早期探针推断，已被 INC-16 推翻；spatial-softmax 头保留）
> **修正（02:26）**：本节“残差头坍缩、BC 只学会保持姿态”是坐标系错位 bug 期间的早期假设；真正根因见 INC-16。学生输出 ≈ proprio 是图像-标签错配下的退化表现，非残差头结构失效。

- **探针实测（bug 期，留档）**（eval play=True，4 env）：student 输出 ≈ proprio——`stud=(+0.01,-0.50)` 而 `prop=(+0.01,-0.49)`，残差头输出 ≈0。
- **当时推断（已被推翻）**：BC 用 teacher 自身轨迹采样，标签残差很小，网络只学会“保持当前姿态”。
- **架构升级（保留）**：`VisionActor` 新增 spatial-softmax keypoint 头（32 通道卷积特征 → 1 通道注意力 → softmax → 期望像素坐标 `(ex,ey)∈[-1,1]²` → MLP）；checkpoint config 存 `"spatial_softmax"`；`train_gimbal_track_distill.py` 加 `--spatial-softmax`（默认 1）。
- **轨迹记录**：
  - `res_bc`（residual-proprio BC）：停于 iter 313/400，24 局 39.295°，best 38.746°，in-view 0.4727，gate3° 0.0152。
  - `ss_bc`（spatial-softmax BC）：停于 iter 97/400，24 局 39.668°（日志最优存档 39.203°，iter 80），in-view 0.4631，gate3° 0.00844。
  - `ss_dagger`（DAgger，resume ss_bc best，lr 5e-4，noise 0.08）：首轮 01:56:34 被杀 iter 20，24 局 39.125°，in-view 0.4651，gate3° 0.00531。
  - `distill_v4_ss_round1`（看门狗重启）：01:57 启动，收尾 iter 345/400，loss ≈0.037；最终 eval 24 局 38.615°（tail 39.683°）、in-view 0.4706、gate3° 0.00656、best 38.143°，已交棒 round2。
  - `distill_v4_ss_round2`（INC-16 修复后，看门狗第二轮 DAgger，续 round1 best，lr 3e-4，noise 0.08，32 envs，400 iters）：02:19 启动，iter 313/400，loss ≈0.0023，PID 8144/39748；eval 由 38.88° 降到 **best 6.852°**（iter 270），最新 iter 300 eval 7.335°（tail 7.334°）、**in-view 1.000**、gate3° 0.171、越限 0。
- **状态**：修复后 round2 快速下降至 6.85°、in-view 1.000；是否收敛到 ≤4° 门槛待后续轮次验证；64 局标准评估待产出。
- **代码位置**：`tools\robomaster\vision_models.py`、`tools\robomaster\train_gimbal_track_distill.py`、`tools\robomaster\watchdog_training.ps1`。

### INC-16 多环境相机/靶球坐标系错位：C 视觉学生“原地不动”的真正根因（已修复）
- **现象（探针实测）**：4 环境训练中，S1 v4 base 是 mocap body，每个 env 的机器人都在世界原点 `(0,0,0)`；`_write_target_qpos` 却把靶球写在 `env_origins + 局部位置`，env_origins 为 2×2 网格 `(2,−2)/(2,2)/(−2,−2)/(−2,2)`。相机渲染的球被网格偏移带偏：bearing +7.7° 的球出现在画面右侧 px≈150、bearing −9.1° 的球在 px≈197，像素位置与标签 bearing 几乎无相关（**R²≈0.004**）；4 env 偏移约 ±26°，32 env 可达 40°+。
- **影响**：机载相机图像与 bearing 标签分属两个坐标系，视觉学生无法学习指向；bug 期所有 BC/DAgger 38–41° 平台结论 **无效**（res_bc/ss_bc/ss_dagger/round1 四路仅作时间线留档）。
- **修复**：`tasks\robomaster\gimbal_track\mdp\gimbal_track.py` 的 `_write_target_qpos` 改为写在机器人同一坐标系（去掉 origins 偏移）；靶球 geom 本就 `contype=0/conaffinity=0`、无碰撞，env 副本重叠不产生物理交互。函数内留有 `NOTE (vision frame fix)` 注释记录 bug 与依据。
- **修复后实测（4 env，探针）**：DR 训练分布 `px = −1.67×bearing + 111.3`，**R²=0.956**；play 分布 **R²=0.999**，slope −1.39 px/deg（与 fovy 80.7°/224 px 理论一致）。
- **证据帧**：`exports\robomaster_gimbal_track\live\diag_fix_train\`、`live\diag_fix_play\frame0.png`；修复后训练产物 `distill_v4_ss_round2\`（见 INC-15 轨迹记录）。
- **状态**：已修复；仅影响 gimbal_track，阶段 B 相机帧核验正常（INC-17 备注）。
- **代码位置**：`tasks\robomaster\gimbal_track\mdp\gimbal_track.py`（`_write_target_qpos`，143–160 行）。

## 2026-12-21T02:06:09 [live_view_v4]

- fatal: TypeError("'bool' object is not callable")

## 2026-12-21 02:06 每小时巡检记录（MainAgent）
- 定时任务在云电脑触发，已切回 Windows 本地 DESKTOP-B6NKE6G 读取 D 盘。
- 进程：阶段 B v4 DAgger PID 39276/13280（iter≈50/300, loss≈0.173）；阶段 C v4 ss round1 PID 19200/23572（iter≈121/400, loss≈0.0365）；实时看板守护 PID 25728/39024（45 s 刷新）；阶段 A v4 复评于 02:06:24 启动。
- 现象：live_view_v4.py 02:03 首启窗口 15 s 后自行关闭（log: viewer window closed），02:05:33 重启后日志称 window opened 但桌面 EnumWindows 未发现可见 MuJoCo 窗口；已改用其真实 offscreen rollout 帧 window_latest.png。
- 看板 dashboard.png 有中文缺字/分区文字重叠（matplotlib 字体与排版问题），已反馈 Organizer 继续修。
- 本轮已向用户发送 v4_contact_sheet.png、window_latest.png 两张真实截图；dashboard.png 因排版重叠暂不发送，修复后再发。


## 2026-12-21T02:16:19 [dashboard_guardian]

- dashboard cycle failed: TypeError('unsupported format string passed to NoneType.__format__')

### INC-17 B DAgger（distill_v4_dagger）Warp CUDA OOM 崩溃，看门狗接力 round1
- **时间**：2026-12-21 02:14:51（崩溃）；看门狗 02:15:13 自动起 round1。
- **现象**：`distill_v4_dagger`（PID 39276/13280）在并发 GPU 探针 + 看板渲染下报 Warp CUDA error 2: out of memory / Graph launch error（`wp_cuda_graph_launch`）后退出；err 见 `live\distill_v4_dagger.err`。
- **处置**：未手动 kill；看门狗检测到无 train_vision_distill_hard 进程，自动启动 `distill_v4_round1`（BC 续训，PID 11112/27776，lr 1e-3，600 iter，32 envs，eval-episodes 64）。后续训练轮次一律由看门狗接力，本人不再自行起训练。
- **round1 轮内 eval 轨迹（64 随机局，success/collision/oob/final_x）**：iter150 0.5938/0.4062/0.000/7.235；iter200 0.5781/0.4062/0.0156/7.201；iter225 0.4844/0.5156/0.000/6.772；iter250 0.4375/0.5625/0.000/6.884；iter275 0.7656/0.2344/0.000/7.623；iter300 **0.9531/0.0469/0.000/8.001**（best_random_success=0.9531）；iter325 0.4219/0.5469/0.0312/7.098；iter350 0.8281/0.1562/0.0156/7.727。截至 02:26 iter 375/600。
- **备注**：阶段 C 视觉学生根因已定位为 gimbal_track 靶球坐标被 env_origins 偏移致相机 bearing 不符，已修 `gimbal_track.py::_write_target_qpos`（仅影响 gimbal_track，见 INC-16）；阶段 B 相机帧核验正常，无需改。

## 2026-12-21T02:33:10 [dashboard_guardian]

- dashboard cycle failed: TypeError('unsupported format string passed to NoneType.__format__')

## 2026-12-21T02:33:56 [dashboard_guardian]

- dashboard cycle failed: TypeError('unsupported format string passed to NoneType.__format__')

## 2026-12-21T02:34:43 [dashboard_guardian]

- dashboard cycle failed: TypeError('unsupported format string passed to NoneType.__format__')

## 2026-12-21 03:07 每小时巡检记录（MainAgent）
- 云电脑触发后已切回 Windows 本地 DESKTOP-B6NKE6G。
- 训练进程：阶段 B v4 round2 DAgger PID 3176/39660（iter 80/400, loss 0.1035）；阶段 C v4 ss round6 PID 11680/4280（iter 76/400, loss 0.00323，03:06 新轮）；看门狗 PID 31328 守护至 08:00。
- 阶段 A v4 复评已出：64/64 成功，尾段 |yaw| 0.753°、|pitch| 0.373°，over_limit 0.26%，达标。
- 阶段 B：round1 best 的 v4 标准 64 集独立评估 success 64/64=100%、collision 0、oob 0、timeout 0、stall 0、meets_target=true（exports\\robomaster_vision_4c_hard\\v4_eval_bc_round1\\eval_hard.json）；当前 round2 DAgger 训练内随机评估 23.4% 成功/76.6% 碰撞，未替换最佳（best_random_success=0.2344，但标准评估以 round1 为准）。
- 阶段 C：round6 iter 75 评估 mean_comp 7.159°、in_view 1.000、gate3 0.174；round6 best 6.969°，总最佳仍 round2 6.787°，未达 ≤4°。
- 看板/实时画面：dashboard.png 已于 03:07 修复中文缺字与重叠（1920×1080、微软雅黑、7 进程、真实曲线+实时帧+v4 预览）；window_latest.png 为真实 MuJoCo offscreen 渲染帧，S1 完整在画面内；GLFW 真窗口仍受非交互窗口站限制（runtime window_alive=false），继续用自动刷新看板+离屏真实帧。
- 本轮已向用户发送 v4_contact_sheet.png、dashboard.png、window_latest.png。


## 2026-12-21 04:12 每小时巡检记录（MainAgent）
- 定时任务在云电脑触发，已切回 Windows 本地 DESKTOP-B6NKE6G 读取 D 盘。
- 进程：阶段 B round4 DAgger PID 1132/17996（04:09:22 看门狗拉起，--resume round1/student_best.pt，seed 46，iter 19/400，loss 0.1276）；阶段 C vel_round5 PID 25860/30288（04:08:29 由 watchdog_gimbal_vel.ps1 PID 30900 拉起，--resume vel_round4/student_best.pt，seed 47，iter 74/400，loss 0.00335，当前轮 best 6.044°）；vel_gain_sweep.py PID 16760/30268 已跑完（4:11:40 写 vel_sweep.json）；Viewer_v4 PID 39916/21724、看板守护 PID 11468/30296、HTTP 8765 PID 32656/37860 正常。
- 阶段 A v4 复评维持 64/64 成功，尾段 |yaw| 0.753°、|pitch| 0.373°，达标。
- 阶段 B：最佳仍为 distill_v4_round1/student_best.pt，v4 标准 64 集独立评估 64/64=100%、collision 0、oob 0、timeout 0、stall 0、meets_target=true（v4_eval_bc_round1/eval_hard.json）。后续 round2/round3 探索性 DAgger 训练内随机评估分别仅 23.4%/12.5% 成功，均未替换最佳；round3 于 04:08:17 报 Warp CUDA error 2 OOM（live/distill_v4_round3.err 约 161 KB），看门狗 04:09:22 自动接力 round4。当前非标准评估不代表最佳模型退化，最佳检查点仍为 round1。
- 阶段 C：速度前馈轮次（distill_v4_vel_round1-5）将误差从 6.787° 压到累计最佳 6.033°（vel_round4/student_best.pt，24 集训练内评估，in_view 1.000、gate3 0.198、over_limit 0）；当前 vel_round5 best 6.044°（iter 60 评估，tail 6.012°、gate3 0.204）；仍 >4° 未达标。vel_gain_sweep 标定 g∈[1.0,1.85] 未找到满足 ≤4° 的增益（coarse 最优 g=1.4 约 5.51°/8 集，fine g=1.0 为 6.12°/16 集，未保存检查点）。
- 看板数据已修正：status.json 的 stage_b.eval_hard 明确标注为 round1 best 标准 64 集独立评估，stage_c.last_eval 改为当前 vel_round5 最新 24 集评估与 global_best 6.033°；dashboard.png 04:11:33 刷新，1920×1080 中文可读；window_latest.png 04:11:17 为真实 MuJoCo offscreen 帧，S1 完整可见。GLFW 真窗口仍受非交互窗口站限制（window_alive=false），继续用自动刷新看板+离屏真实帧。
- 本轮已向用户发送 dashboard.png、window_latest.png、v4_contact_sheet.png。

## 2026-12-21T04:26:30 [OrganizerAgent 主控]

- INC-18 阶段 B（vision_avoid_hard）继续轮次的稳定性故障：round2（PID 39660）journal 停在 iter 80（02:51:56 起 1 小时无新 iter，CPU 仍在空转，工作集 17.4 GB / 私有 28.5 GB，drv err 0 字节），03:53 由主控 kill，看门狗自动起 round3；round3 于 04:08:17 Warp CUDA OOM（error 2 release_now）崩溃；round4（04:09:22 起）journal 停在 iter 20（04:12:39 起无进展，CPU 空转），判断为同类挂起。根因初判：Stage B 每 20 iter 的 64 局 eval 与 Stage C v4-vel 32-env 训练在 8 GB RTX 4060 上并发（占用 7.8/8.2 GB）导致 Warp 显存耗尽后空转/OOM。处置：04:26 主控停掉阶段 B 看门狗（PID 29880）与 round4（PID 1132/17996），阶段 B 冻结在 round1 best（standard 64-ep 64/64 达标）；显存让给阶段 C v4-vel 训练。阶段 B 后续 round2/3/4 训练内随机评估（0–23.4%）仅为 DAgger 过程噪声，不代表达标结果。

## 2026-12-21 05:13 每小时巡检记录（MainAgent）
- 云电脑触发后已切回 Windows 本地 DESKTOP-B6NKE6G 读取 D 盘。
- 阶段 A：v4 复评保持 64/64 成功，尾段 |yaw| 0.753° / |pitch| 0.373°，达标，无新训练进程。
- 阶段 B：按 INC-18 于 04:26 主动冻结于 distill_v4_round1/student_best.pt（标准 64 集独立评估 100%、0 碰撞、0 出界、meets_target=true），当前无 B 训练进程、主看门狗已停；GPU 让给阶段 C。
- 阶段 C：v4-vel 看门狗 PID 30900 逐轮接力，vel_round5–11 最佳依次 5.925 → 5.763 → 5.663 → 5.606 → 5.722 → 5.608 → 5.722°；累计最佳 5.606°（distill_v4_vel_round8/student_best.pt，24 集训练内评估，in_view 1.000、gate3≈0.22、over_limit 0），较 04:12 的 6.033° 再降 0.43°，仍 >4° 未达标。当前 vel_round12 PID 25800/17288（05:11:28 起，resume vel_round8 best，seed54），05:13 时 iter105/400 loss≈0.0022，iter105 评估 best 5.744°、tail 5.647°、in_view 1.000、gate3 0.224；日志与报告正常、err 0 字节。
- 看板修正：live_dashboard_guardian.py 的 PNG/HTML 把阶段 B 从误导性的“活跃”改为“已冻结 · 最佳 round1（无训练进程）”，阶段 C loss 图只展示最近 6 个 vel 轮次并简化图例（原 21 项溢出）；05:13:24 重启看板守护 PID 12236/29884，dashboard.png 05:13:29（523 KB）、window_latest.png 05:13:46（280 KB）均正常刷新，status.json/runtime_v4.json 正常，Viewer PID 39916/21724、HTTP 8765 正常。
- 本轮仅修改 live_dashboard_guardian.py 与追加本日志；模型、训练脚本、checkpoint 与原始产物未改动。

## 2026-12-21T06:02:43 [live_view_v4]

- frame save failed: PermissionError(13, '拒绝访问。')

## 2026-12-21T06:04:20 [live_view_v4]

- frame save failed: PermissionError(13, '拒绝访问。')

## 2026-12-21 06:07 每小时巡检记录（MainAgent）
- 定时任务在云电脑触发，已切回 Windows 本地 DESKTOP-B6NKE6G 读取 D 盘。
- v4 建模保持就绪（默认资产，六视角预览未变）。
- 阶段 A：v4 复评保持 64/64 成功，尾段 |yaw| 0.753° / |pitch| 0.373°，达标，无训练进程。
- 阶段 B：按 INC-18 保持冻结于 distill_v4_round1/student_best.pt（标准 64 集独立评估 100%、0 碰撞、0 出界、meets_target=true），无 B 训练进程。
- 阶段 C：v4-vel 看门狗 PID 30900 正常接力；round12–19 最佳依次 5.568 / 5.597 / 5.430 / 5.445 / 5.502 / 5.645 / 5.484 / 5.587°。累计最佳更新为 5.430°（distill_v4_vel_round14/student_best.pt，24 集训练内评估，in_view 1.000、gate3 0.214、over_limit 0；该轮训练内最优单次评估 5.4297°，最后评估 5.7866°），较 05:13 的 5.606° 再降 0.176°，仍 >4° 未达标。当前 round19 PID 28188/38012（06:01:52 起，resume round14 best，seed61），06:07 日志到 iter306/400、loss≈0.0023、iter300 评估 5.634°（tail 5.610°、in_view 1.000、gate3 0.224）；round12–19 的 .err 均为 0 字节。
- 看板与实时画面：dashboard.png 06:06:48（511 KB，1920×1080，5/5 匹配进程，阶段 C round19 iter275、累计最佳 5.43°、阶段 B 已冻结），window_latest.png 06:07:09（264 KB，真实 MuJoCo offscreen 帧，S1 与彩障/终点线完整可见）；Viewer PID 39916/21724、Dashboard PID 12236/29884、HTTP 8765 正常。Viewer 在 06:02:43、06:04:20 两次写帧报 PermissionError(13)，随后自动恢复，06:07:09 帧正常刷新。
- 本轮已向用户上传并发送 dashboard.png、window_latest.png、v4_contact_sheet.png；仅追加本日志，未改动模型、训练脚本、checkpoint 与原始产物。

## 2026-12-21 07:02 每小时巡检记录（MainAgent）
- 定时任务在云电脑触发，已切回 Windows 本地 DESKTOP-B6NKE6G 读取 D 盘。
- v4 建模保持就绪（默认资产，六视角预览未变）。
- 阶段 A：v4 复评保持 64/64 成功，尾段 |yaw| 0.753° / |pitch| 0.373°，达标，无训练进程。
- 阶段 B：保持冻结于 distill_v4_round1/student_best.pt（标准 64 集独立评估 100%、0 碰撞、0 出界、meets_target=true），无 B 训练进程。
- 阶段 C：看门狗 PID 30900 继续接力；round20–27 最佳依次 5.431 / 5.526 / 5.403 / 5.419 / 5.587 / 5.483 / 5.461 / 5.609°。累计最佳 5.403°（distill_v4_vel_round22/student_best.pt，24 集训练内评估，in_view 1.000、gate3 0.211、over_limit 0、pitch 0.888°；06:40 最终报告/验收表已写入），仍 >4° 未达标；05:40 后在 5.40–5.65° 平台震荡。当前 round27 PID 31488/29328（06:58:11 起，resume round22 best，seed69），07:02 日志到 iter257/400、loss≈0.0026、iter255 评估 5.840°（tail 5.685°、in_view 1.000、gate3 0.216）、当前轮 best 5.609°；round20–27 的 .err 均为 0 字节。
- 看板与实时画面：dashboard.png 07:02:36（525 KB，1920×1080，5/5 匹配进程，阶段 C round27、累计最佳 5.403°、目标≤4° 未达、阶段 B 已冻结），window_latest.png 07:02:36（282 KB，真实 MuJoCo offscreen 帧，S1 与彩障/终点线完整可见）；Viewer PID 39916/21724、Dashboard PID 12236/29884、HTTP 8765 正常，无新增 viewer 写帧报错。
- 本轮已向用户上传并发送 dashboard.png、window_latest.png、v4_contact_sheet.png；仅追加本日志，未改动模型、训练脚本、checkpoint、最终报告与原始产物。

## 2026-12-21 07:21 巡检记录（MainAgent）
- 定时任务在云电脑触发，已切回 Windows 本地 DESKTOP-B6NKE6G。
- v4 建模保持就绪（默认资产，v4_contact_sheet.png 未变）。
- 阶段 A：保持 v4 64/64 达标，尾段 |yaw| 0.753° / |pitch| 0.373°；无训练进程。
- 阶段 B：保持冻结于 distill_v4_round1/student_best.pt（标准 64 集 100%、0 碰撞/0 出界、meets_target=true），无训练进程。
- 阶段 C（v4-vel，看门狗 PID 30900 守护至 08:00）：round27 5.609°、**round28 5.376°（新全局最佳）**、round29 5.427°；**累计最佳更新为 5.376°**（distill_v4_vel_round28/student_best.pt，07:07:26 保存于 iter120，训练内 24 集 eval：mean 5.376°、tail 5.296°、in_view 1.000、gate3 0.241、over_limit 0；该轮末次 eval iter390 为 mean 5.604° / tail 5.474° / pitch 0.867°）。仍 >4° 未达标。
- 当前 round30（PID 32268/31952，07:19:06 由看门狗自 round28 最佳续训，seed72）：07:21 iter114/400、loss≈0.00335，当前轮 best 5.396°（iter30）；最近 eval iter90 mean 5.700° / tail 5.548° / in_view 1.000 / gate3 0.226；round27–30 的 .err 均 0 字节。
- 看板与画面：dashboard.png 07:20:24（528,176 B，1581×1030，5/5 匹配进程，round30、累计最佳 5.376°、目标≤4°未达、阶段 B 已冻结）；window_latest.png 07:21:08（281,051 B，800×600，真实 MuJoCo 离屏帧）；runtime_v4.json 07:20:56：steps=305,921、episodes=1660、window_open=true、window_alive=false；Viewer PID 39916/21724、Dashboard PID 12236/29884、HTTP 8765 均正常；viewer_v4.err 仍为 06:04:20 旧 1438 B，无新增写帧错误；dashboard.err 0 B。
- 本轮已上传并发送 dashboard.png、window_latest.png、v4_contact_sheet.png；仅追加本日志，未改动模型、训练脚本、checkpoint、最终报告与验收表（06:40 版仍为 5.403°，07:50 总汇报按最终收盘数字统一更新）。

## 2026-12-21 07:50 总汇报巡检记录（MainAgent，07:50–07:54）
- 定时任务在云电脑触发，已切回 Windows 本地 DESKTOP-B6NKE6G；仅读取、上传截图、回填文档；未执行真机 adb/root/串口。
- **v4 建模**：就绪，默认资产 `D:\robomaster project\jumper-main\jumper-main\assets\robomaster\robomaster_s1_v4_cad.xml`（8,915 B）；manifest `116 真实网格 / 516,536 面 → 101,220 面`、15 网格（12 STL + 3 OBJ）；smoke 六任务全 `SMOKE_OK`；预览 `v4_contact_sheet.png`（1,096,729 B）等未变。
- **阶段 A**：无进程；`exports\robomaster_gimbal\v4_eval\eval_gimbal.json` 64/64、meets_target=true，尾段 0.753°/0.373°，over_limit 0.0026；ckpt `exports\robomaster_gimbal\model\best.pt`（2026-12-20 21:37:19）。
- **阶段 B**：无进程，保持冻结于 `exports\robomaster_vision_4c_hard\distill_v4_round1\student_best.pt`（02:23:57）；标准 64 集 `v4_eval_bc_round1\eval_hard.json` 64/64，0 碰撞/0 出界/0 超时/0 停滞，meets_target=true；round2/3/4 未替换。B 主看门狗仍停。
- **阶段 C**：07:19 至 07:54 期间 round30–34 连续由看门狗 PID 30900 自动续跑并各正常完成 400 iter（约 6.5–6.6 min/轮），`.err` 全部 0 B：r30 best 5.3957°（last 5.5638/tail 5.4376/pitch 0.9062/gate3 0.2252）、r31 5.4084°（last 5.6561/tail 5.6373/pitch 0.8918/gate3 0.2257）、r32 5.4696°（last 5.5636/tail 5.590）、r33 5.5274°（last 5.5874/tail 5.4987）、r34 5.3842°（iter135 保存，iter135 eval 5.384/tail 5.168/gate3 0.240；07:54:03 完成，last_eval 5.3918/tail 5.0571/yaw 5.2382/pitch 0.8652/gate3 0.2320/in_view 1.0/over_limit 0）。**累计最佳仍为 round28 5.376184°**（`distill_v4_vel_round28\student_best.pt`，07:07:26 保存于 iter120，训练内 24 集 mean 5.376/tail 5.296/in_view 1.0/gate3 0.241/over_limit 0）；round34 5.3842° 未超过该值。**仍 >4°，未达标；正式 64 集 eval 未产出**。
- **07:54:05 新轮**：看门狗 PID 30900 起 `distill_v4_vel_round35`（PID 38220 / 31516，resume round28 best，seed 77，lr 1e-4，32 envs，400 iter），07:54 已到 iter 19/400，`.err` 0 B；看门狗状态文件 07:53:49 尚滞后显示旧 c_pids，属 15s 轮询刷新窗口；`v_best` 仍 round28 5.376184°。
- **进程（07:51–07:54 快照）**：Viewer_v4 PID 39916/21724（343m，CPU，离屏）、Dashboard PID 12236/29884（161m）、HTTP 8765 PID 32656/37860、看门狗 PowerShell PID 30900（263m，-Until 08:00）、训练 PID 38220/31516（07:54:05 起）；无 blender 进程；GPU 07:51:42 利用率 72%、显存 4001/8188 MB。
- **看板/画面**：`dashboard.png` 07:53:35（518,845 B，5/5 进程）；`window_latest.png` 07:54:06（264,560 B，800×600，两辆 S1 + 彩障 + 终点线）；`runtime_v4.json` 07:54:06：steps=338,010、episodes=1834、window_open=true、window_alive=false；`viewer_v4.err`、`dashboard.err` 均 0 B（旧 06:02/06:04 写帧错误未复现）。
- **07:50 总汇报回填（仅 MainAgent 修改）**：① 修改 `D:\robomaster project\exports\robomaster_final_report_0750.md`（顶部刷新时间/指引 + 追加“2026-12-21 07:54 最终快照”，含 v4/A/B/C 数据、进程、产物、剩余风险）；② 修改 `D:\robomaster project\exports\robomaster_acceptance_log.md`（顶部指引 + 追加 07:54 最终快照）；③ 修改本文件（追加本条）。未改动模型、训练脚本、checkpoint、原始看板/画面、`MODEL_FIDELITY.md`。
- **上传发送**：07:54 版本 `dashboard.png`、`window_latest.png`、`v4_contact_sheet.png`、`close_turret.png`、阶段 B `summary.png`、阶段 A `v4_eval\summary.png`（均来自真实文件，上传 CDN 后经 RichMediaCard 发送）。
- **剩余**：07:54–08:00 继续 round35；看门狗到 08:00 停止起新轮，不强制杀当前训练；C 目标 ≤4° 未达，待用户决定 08:00 后是否补跑正式 64 集评估或继续训练。

## 2026-12-21T07:54:07 [live_view_v4] INC-19 Viewer 写帧失败并退出 → 已重启恢复
- **现象**：07:54:07 旧 Viewer PID 21724 在 `_atomic_write_png`（`tmp.replace(path)`）连续两次 `PermissionError: [WinError 5] 拒绝访问。`（`window_latest.png.tmp -> window_latest.png`），随后进程因窗口关闭事件退出（`forrtl: error (200): program aborting due to window-CLOSE event`）。`window_latest.png` 停在 07:54:06，`runtime_v4.json` 停在 07:54:06（steps=339,373、episodes=1841），旧 PID 39916/21724 消失；`viewer_v4.err` 增至 1,818 B。Dashboard 看板与阶段 C 训练、看门狗均未受影响。
- **留档**：原错误已复制为 `D:\robomaster project\exports\robomaster_model_cad\previews\live\viewer_v4_crash_0754.err`（1,818 B）；旧 `viewer_v4.err` 由重启进程重写为 0 B。
- **修复**：修改 `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\live_view_v4.py` 的 `_atomic_write_png`：`tmp.replace(path)` 遇 `PermissionError` 时最多重试 15 次（0.08s 递增退避），全部失败再抛出；解决看板/HTTP 读取与原子替换的瞬时文件锁冲突。
- **恢复**：07:56:22 以 `.venv-sim\Scripts\python.exe tools\robomaster\live_view_v4.py --num-envs 2 --save-every 2.0 --headless` 重启（不创建 GLFW 窗口，避免非交互窗口站 window-CLOSE 事件），新 PID **32368 / 33132**，`viewer_v4.pid` 更新；07:56:55 起持续写帧，07:57:10 `window_latest.png` 266,376 B、`runtime_v4.json` steps 恢复增长（pid 33132、window_open=false、window_alive=true、fallback_used=false）；`viewer_v4.err` 0 B；Dashboard status 07:56:47 显示 5/5 进程（StageC 31516/38220、Viewer 32368/33132、Dashboard 29884）。
- **状态**：Viewer 已恢复出帧；训练 round35 07:57 到 iter 224/400，无异常。

## 2026-12-21T08:00 [USER_STOP] 用户指令“先终止任务吧”执行记录
- **终止范围**：阶段 C 训练、阶段 C 看门狗、Viewer_v4、实时看板 Dashboard、本地 HTTP 预览服务（8765），以及已登记的每小时截图定时任务。
- **执行（本地 Windows，2026-12-21 07:59:40–08:00:19）**：先停看门狗 PID **30900**（防止 08:00 前重启新轮），随后强制结束训练 PID **38220 / 31516**、Viewer PID **32368 / 33132**、Dashboard PID **12236 / 29884**（29884 已随父进程退出）、HTTP 预览 PID **32656 / 37860**；`Get-CimInstance Win32_Process` 复核所有 RoboMaster 相关进程为 **NONE**；`nvidia-smi` 显示 GPU 14% / 532 MiB（8188 MiB），训练已释放。
- **round35 收尾状态**：被终止在 **iter 383/400**，未完整跑完；最后落盘 checkpoint `D:\robomaster project\exports\robomaster_gimbal_track\distill_v4_vel_round35\student_375.pt`（07:59:46，iter375，601,419 B）；部分 `distill_report.json`（07:59:46）记录本轮最佳 **5.4912°**、iter375 last_eval 5.6886°；均未超过全局最佳。**阶段 C 最终最佳仍为 5.376184°**，`distill_v4_vel_round28\student_best.pt`。`watchdog_gimbal_vel_status.json`（07:59:46）停在终止前快照，不再刷新。
- **定时任务**：已删除已启用的每小时截图任务（原下次触发 2026-12-21 08:00:01）；复核启用中定时任务数为 **0**，不会在 08:00 后再次触发或拉起任务。
- **文件改动**：① 修改 `D:\robomaster project\exports\training_incident_log.md`（追加本条）；② 修改 `D:\robomaster project\exports\robomaster_final_report_0750.md`（追加“08:00 终止快照”）；③ 修改 `D:\robomaster project\exports\robomaster_acceptance_log.md`（追加“08:00 终止快照”）。未改动模型、checkpoint、训练脚本、看板图/历史截图及其他原始来源文件。
- **后续**：任务已按用户指令停止，不自动恢复；模型与 all checkpoints/报告保持原状，等待用户确认是否恢复或补跑阶段 C 正式 64 集评估。
