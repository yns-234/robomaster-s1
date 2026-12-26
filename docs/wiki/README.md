# RoboMaster S1 具身智能工程 · Code Wiki

> 本目录是这套工程的**结构化代码文档**。它回答五个问题：整体怎么搭的、每个模块干什么、关键类/函数在哪、模块之间怎么依赖、怎么把东西跑起来。
>
> 另外单独有一篇 [10_参赛提交指南.md](10_参赛提交指南.md)，把工程翻译成「TRAE AI 全国大学生创造力大赛」的作品材料。

---

## 0. 一句话读懂这个工程

在一台 **8 GB 显存的单卡 Windows 电脑**上，为 **DJI RoboMaster S1** 搭了一条从「真实 CAD 建模 → MuJoCo 真物理仿真 → 特权教师 PPO → 视觉学生 DAgger 蒸馏 → 域随机化 → ONNX → 真机 HAL/安全层」的完整具身智能训练与部署链路，并把训练场从自建跑道推进到**按赛事规则重建的 RMUC 战场**。

关键事实（都可以在仓库里指到出处）：

| 项目 | 事实 | 出处 |
|---|---|---|
| 机器人模型 | 由官方公开 CAD 预览网格降面：116 体 / 516,536 面 → 101,220 面；3.30 kg；底盘 0.337×0.229 m | [MODEL_FIDELITY.md](../exports/MODEL_FIDELITY.md) |
| 控制频率 | 20 Hz（0.05 s / tick），与真机 EP 推送频率对齐 | [constants.py](../jumper-main/jumper-main/tasks/robomaster/common/constants.py) |
| 仿真栈 | MuJoCo 3.11 + MuJoCo Warp + mjlab 1.6 + rsl_rl 5.4（后两者 vendored 在 `rl/`） | [pyproject.toml](../jumper-main/jumper-main/pyproject.toml) |
| 训练范式 | 特权低维教师 PPO → 车载 RGB 学生 BC/DAgger | [vision_models.py](../jumper-main/jumper-main/tools/robomaster/vision_models.py) |
| 已达标能力 | 云台静态指向 64/64；硬走廊视觉避障 64/64（学生、0 碰撞 0 出界） | [robomaster_final_report_0750.md](../exports/robomaster_final_report_0750.md) |
| 未达标能力 | 运动目标云台跟踪学生 5.376°（门槛 ≤4°）；新场地策略未重训 | 同上 + [11_官方场地重建与自修正层.md](../train_runs/docs/11_官方场地重建与自修正层.md) |
| 真机 | 路线 A（官方 `robomaster==0.1.1.68`）+ 路线 B（SBus/ESP32）代码与离线测试就绪，**实车未验证** | [README_v2.md](../jumper-main/jumper-main/deploy/robomaster/README_v2.md) |

> **诚实口径声明**：本 wiki 严格区分三类信息——
> ① **实测**（有 JSON/日志/截图落盘，注明文件）；
> ② **设计/契约**（文档里写了、代码有骨架，但未在真机或完整规模上验证）；
> ③ **假设/占位**（几何尺寸、电机参数、频响等官方未公布项）。
> 任何"看起来很强"的数字，都能在下一层找到它的评估协议与局限。

---

## 1. 文档索引（建议按顺序读）

| 文档 | 内容 | 适合谁 |
|---|---|---|
| [01_整体架构.md](01_整体架构.md) | 五层架构、代码地图、三条数据流、依赖关系图 | 所有人，先读这篇 |
| [02_仿真与资产层.md](02_仿真与资产层.md) | Jumper/mjlab 框架、S1 模型 v2→v6、相机挂载、物理口径 | 想改模型/物理的人 |
| [03_任务与环境_MDP.md](03_任务与环境_MDP.md) | 6 个 `robomaster.*` 任务的观测/动作/奖励/终止 | 想改任务/奖励的人 |
| [04_场景与场地建模.md](04_场景与场地建模.md) | 7 个 v2 地形场景、目标库、RMUC 战场重建管线 | 想加场景/改场地的人 |
| [05_模型与训练管线.md](05_模型与训练管线.md) | 网络结构、教师/学生训练、DR、评估、ONNX | 想复现/继续训练的人 |
| [06_真机适配与安全链路.md](06_真机适配与安全链路.md) | s1_hal 三后端、安全状态机、路线 A/B、标定 | 想接真机的人 |
| [07_运行与复现.md](07_运行与复现.md) | 双 venv、可复制命令、已知坑、验证清单 | 想跑起来的人 |
| [08_关键类与函数索引.md](08_关键类与函数索引.md) | 按文件列出关键类/函数、签名、职责 | 查代码的人 |
| [09_实验结论与未完成计划.md](09_实验结论与未完成计划.md) | 指标总表、7 条根因教训、待办路线图 | 写报告/答辩的人 |
| [10_参赛提交指南.md](10_参赛提交指南.md) | 赛事要求、材料清单、作品帖模板、展示策略 | 提交作品的人 |
| [11_阶段性收尾报告.md](11_阶段性收尾报告.md) | 封箱结论、已验证/未验证、交接顺序 | 想快速了解现状的人 |
| [12_代码审查与缺陷清单.md](12_代码审查与缺陷清单.md) | 已跑测试、3 个待修隐患（含补丁）、修复顺序 | 要动代码的人 |

---

## 2. 目录地图（顶层）

```
D:\robomaster project\
├─ jumper-main\jumper-main\        # 代码仓库（Jumper 框架 + 本项目全部 S1 代码）
│  ├─ tasks\robomaster\            # ★ 6 个 RL 任务（mjlab manager-based MDP）
│  ├─ tools\robomaster\            # ★ 建模/训练/评估/导出/看板 脚本
│  │  └─ world_track_phys\         # ★ 真物理 v5 场景族 + 教师/学生训练 + 场地
│  ├─ assets\robomaster\           # ★ S1 模型 XML v2/v3/v4/v5/v6 + 网格
│  ├─ deploy\s1_hal\               # ★ 硬件抽象层（sim / mock / real 三后端）
│  ├─ deploy\robomaster\           # ★ 真机入口 run_s1.py、路线 A/B、标定
│  ├─ rl\                          # 框架核心：mjrl + vendored mjlab / rsl_rl
│  ├─ .venv-sim\  .venv-s1\        # 双环境（严禁混装）
│  └─ scripts\                     # 上游四条命令：train/play/export/deploy
├─ train_runs\                     # ★ 工作区：训练产物、脚本、12 篇中文技术文档、LOG.md
│  └─ rmuc_rebuild\                # ★ RMUC 官方战场重建（模块/契约/校验/报告/截图）
├─ exports\                        # ★ 交付区：各阶段 README、指标 JSON、视频、图、总报告
├─ docs\                           # 设计与真机适配长文（3 篇）
├─ deploy_route_b\                 # 路线 B 独立工程（ESP32 固件 + PC 桥 + 单测）
├─ wiki\                           # ← 本目录（12 篇文档）
├─ submission\                     # ← 参赛包（作品帖 / 体验页 / 视频脚本 / 清单）
└─ GEMINI.md                       # 长期协作规范（中文、改前先方案、真机需授权）
```

更细的逐目录说明见 [01_整体架构.md](01_整体架构.md) 第 3 节。

---

## 3. 三分钟跑通（最小验证）

```powershell
# 工作目录：D:\robomaster project
$py = "D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe"

# ① 环境自检（本机实测：Python 3.12.16 / mujoco 3.11.0 / torch 2.11.0+cu128 / CUDA True）
& $py -c "import sys,mujoco,torch;print(sys.version);print(mujoco.__version__,torch.__version__,torch.cuda.is_available())"

# ② 列出所有任务（不需要 GPU）
& $py jumper-main\jumper-main\scripts\train.py --list

# ③ HAL 闭环自检（mock + sim + 安全层，写 train_runs\hal_selftest.json）
& $py jumper-main\jumper-main\deploy\s1_hal\selftest.py

# ④ 真机链路纯离线测试（不碰真机/串口/adb，29 项）
& $py jumper-main\jumper-main\tools\robomaster\test_real_robot_offline.py --out train_runs\offline_tests.json

# ⑤ 路线 B 纯 CPU 单测（SBus 帧/限幅/failsafe/急停）
$env:CUDA_VISIBLE_DEVICES=""
& $py -m unittest discover -s deploy_route_b\tests -v
```

完整命令（训练、七场景评估、ONNX 导出、看板）见 [07_运行与复现.md](07_运行与复现.md)。

---

## 4. 这个工程最难的部分在哪（给评审/新人的三个提示）

1. **不是"跑了个 demo"，而是把"可部署性"写进了契约**：学生网络只能看真机拿得到的东西（相机 + 云台编码器 + IMU + 上一动作），地形/目标真值只进教师；观测/动作/限位/频率四处对齐，ONNX 导出后与 torch 动作一致性 2.4e-07。
2. **每次"看起来对"都被实测打回**：相机链路曾经完全没进策略、多环境靶球坐标系错位导致 38~41° 的"假收敛"、20 台同时训练把 8 GB 显存挤爆、官方场地建好后旧策略直接不可用。这些失败都留了证据与报告（[training_incident_log.md](../exports/training_incident_log.md)、[LOG.md](../train_runs/LOG.md)）。
3. **没有任何真实数据被编造**：官方未公布的量（电机扭矩、底盘加速度、S1 轮径实测、场地模块高度）一律标 `assumption` / `estimated`，不会写成"官方值"。

---

## 5. 文档维护约定

- 本 wiki 描述的是**磁盘现状**（代码仓库 HEAD `f7e4258`，工作区干净），与 `exports/`、`train_runs/` 的落盘产物一致。
- 若代码改动，请同步更新对应章节，并在 [09_实验结论与未完成计划.md](09_实验结论与未完成计划.md) 的"状态表"里改状态，不要只改结论。
- 数字必须带出处文件；新增数字若来自一次性探针，请在正文写明"探针现场值，未落盘 JSON"。
