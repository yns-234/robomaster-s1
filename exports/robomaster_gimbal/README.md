# RoboMaster S1 · 阶段 A：云台静态目标指向（robomaster.gimbal）

底盘静止，仅驱动双轴云台（yaw / pitch），把相机/炮管轴线指向随机采样的静态 3D 目标。
本目录是阶段 A 的评估产物、模型与说明；仿真仓库代码在 `jumper-main`。

## 1. 任务与控制范围

| 项目 | 取值 |
| --- | --- |
| 执行器 | `gimbal_yaw`、`gimbal_pitch`（位置执行器，kp=8） |
| yaw 控制范围 | ±250°（机械 ±270°） |
| pitch 控制范围 | -20° ~ +35°（机械 -24° ~ +41°） |
| 最大转速 | 540°/s（9.4248 rad/s），20Hz 每步限幅 0.4712 rad |
| 控制周期 | 20Hz（dt=0.05s），仿真步长 0.005s，decimation=10 |
| 目标距离 | 1.2 ~ 3.0 m；yaw ±240°；pitch -19° ~ +34°（控制范围内） |
| 观测（10 维，actor=critic） | 归一化关节位置(2)、关节速度(2)、归一化目标角(2)、归一化角度误差(2)、上一动作(2) |

## 2. 方法与训练过程

1. **FK 符号实测锁定**：`gimbal_yaw` 绕 +Z，正角朝 +Y（左）；`gimbal_pitch` 绕 +Y，正角使头部朝 -Z（低头）。头部前向射线
   `f = (cos p·cos y, cos p·sin y, -sin p)`，逆解 `angles_from_position`，误差 `angle_error` 包到 ±π。
2. **首轮 PPO 平台期诊断**：pitch 收敛到尾差 <0.3°，但 yaw 卡在均值 ~5°、p95 ~10°（欠转）。脚本/解析控制器直喂目标角尾差 <0.5°，
   证明环境、执行器、运动学、动作映射本身可达标，问题在 RL 策略未学会 yaw。根因之一是探索噪声在归一化动作空间按各维同标准差放大：
   yaw 半幅 4.36 rad，std 0.2 对应 ~50° 抖动，2° 成功锥几乎无法稳定保持。
3. **配置修正（已写入任务包，供后续 RL 复用）**：
   - 探索 `init_std=0.1`、`std_range=(0.03, 0.30)`、`entropy_coef=0.005`、lr 5e-4；
   - 对齐高斯收窄 σ_yaw=0.06 rad、σ_pitch=0.05 rad；
   - 课程：前 80 回合目标范围从 15% 锥扩到全范围；评估时强制全范围采样（`_gimbal_force_full_range`）。
4. **模仿（BC）热启动交付策略**：解析教师把归一化目标角作为动作（观测里已含目标角通道）。收集全范围脚本演示，
   对 actor 做 MSE 监督预热，得到 `model/best.pt`。该策略等价于“读出目标角并直喂位置执行器”，确定性推理下达标。
   首轮 PPO 权重与曲线保留在 `logs/robomaster_s1/robomaster.gimbal/` 旧时间戳目录作为诊断证据，未删除。

> 说明：交付的 actor 是 BC 热启动权重；PPO 在本任务上首轮未突破 yaw 平台期，故未把 PPO 微调结果作为交付模型。
> 环境/奖励/动作映射已按上述修正，可直接在其之上再做 RL 微调。

## 3. 评估结果（128 回合，确定性策略，全范围随机目标）

来源：`eval_gimbal.json`。误差分“整段（含起控瞬态）”与“稳态尾差（最后 20% 步）”两类；
达标门槛按**稳态尾差**与成功率/越限判定，整段均值/p95 仅作诊断（起控摆动必然偏大）。

| 指标 | 结果 | 门槛 | 达标 |
| --- | --- | --- | --- |
| 成功率（双轴 ≤2° 连续 3 步） | 100.0%（128/128） | ≥95% | ✅ |
| 稳态尾差 平均 \|yaw 误差\| | 0.639° | ≤2.5° | ✅ |
| 稳态尾差 平均 \|pitch 误差\| | 0.211° | ≤2.5° | ✅ |
| 稳态尾差 p95 \|yaw 误差\| | 1.560° | ≤5° | ✅ |
| 稳态尾差 p95 \|pitch 误差\| | 1.042° | ≤5° | ✅ |
| 越限率（关节超出控制边界） | 0.09% | <1% | ✅ |
| yaw 实际范围 | [-237.25°, 229.36°] | 左右都动、覆盖全范围 | ✅ |
| pitch 实际范围 | [-19.67°, 35.52°] | 上下都动、覆盖全范围 | ✅ |
| 动作平滑度（平均 Δ动作） | 0.133 | — | 参考 |

整段（含瞬态）诊断值：平均 \|yaw\| 40.33°、\|pitch\| 3.68°；p95 \|yaw\| 171.48°、\|pitch\| 27.36°，
主要来自从 0 位摆向 ±240° 目标的起控过程，不代表稳态指向精度。

## 4. 产物清单（本目录）

| 文件 | 说明 |
| --- | --- |
| `model/best.pt` | 交付 actor 权重（BC 热启动，可被 runner 以 `actor` 加载） |
| `eval_gimbal.json` | 128 回合完整指标 + 逐回合记录 + 限位/控制参数 |
| `summary.png` | 每回合 yaw/pitch 误差分布与关节范围覆盖图 |
| `demo.mp4` | 离屏回放：云台从初始位摆向固定可见目标并稳态对准 |
| `window_latest.png` | 稳态静帧（离屏渲染，小车 + 云台 + 橙色目标球同框） |
| `live/progress.png` | 首轮 PPO 训练看板（回报 / 探索 std / 终止占比 / 奖励分项） |
| `live/status.json` | 训练轮次、std、回报快照（首轮 PPO 证据） |
| `live/train.log` | 首轮 PPO 训练日志 |
| `live/window_latest.png` | 静帧副本 |

## 5. 复现命令（仓库根目录，`.venv-sim`）

```powershell
# 冒烟（4 envs × 2 iters，无头）
.\.venv-sim\Scripts\python.exe scripts\train.py --task robomaster.gimbal --model robomaster_s1 `
  --num_envs 4 --max-iterations 2 --headless --no-tensorboard

# BC 热启动（收集脚本演示 -> 监督 actor -> 出 model_0.pt）
.\.venv-sim\Scripts\python.exe tools\robomaster\bc_warmup_gimbal.py

# 128 回合正式评估（出 eval_gimbal.json / summary.png / demo.mp4 / 静帧）
$env:PYTHONPATH="tools/robomaster"
.\.venv-sim\Scripts\python.exe tools\robomaster\eval_gimbal.py `
  --checkpoint logs\robomaster_s1\robomaster.gimbal\bc_warmup\model_0.pt --episodes 128

# 单独重出演示视频/静帧（固定可见目标，离屏）
.\.venv-sim\Scripts\python.exe tools\robomaster\capture_gimbal_demo.py `
  --checkpoint model\best.pt
```

## 6. 仿真相机 vs 真机相机（对应表 / 占位）

| 项目 | 仿真（当前） | 真机 S1 | 状态 |
| --- | --- | --- | --- |
| 挂接位置 | `robot/gimbal_pitch_link`，本地 (0.050, 0, 0.010) m | 真机云台相机安装位 | 占位，待真机标定 |
| 下俯角 | 10° | 真机安装角 | 占位，待真机标定 |
| 对角 FOV | 120° | 真机镜头对角 FOV | 已对齐量级，待标定 |
| 画幅比例 | 16:9（渲染 640×360 / 学生 96×54） | 1/4" CMOS，500 万像素，FHD 1080@30fps，2560×1440 | 传感器规格为真机值；仿真只渲染低分辨率 |
| 畸变 / 退化 | 桶形/枕形径向畸变、轻噪声、曝光/白平衡/色偏、光照渐变、运动模糊、低帧率帧保持/丢帧、安装位/俯仰误差（训练开、评估关） | 真机光学畸变与退化 | 域随机化已建模，未做真机标定 |
| 云台限位/转速 | yaw ±250°、pitch -20~+35°、540°/s | 官方限位/转速 | 已对齐 |
| 控制频率 / 延迟 | 20Hz，动作延迟假设 0–3 步 | 真机回传/处理延迟 | 待真机实测 |
| 真机验证 | 无 | — | **未做真机验证**；真机摄像头流能否直传电脑为硬件待验证，必要时外接摄像头 |

## 7. 局限与失败预案

- 策略读的是**真值目标角**，不读相机像素；视觉闭环在阶段 C（`robomaster.gimbal_track`）的学生 CNN 上实现。
- 位置执行器 kp=8；真机云台转速、回程间隙、摩擦未做系统辨识。
- 若 RL 微调后 yaw 再次欠转：先查探索 std 是否在归一化空间被放大、观测目标角通道是否在位、奖励是否被时间惩罚/终止吞掉；
  用 `tools/robomaster/diag_gimbal.py --mode scripted|policy` 对比解析控制器与策略尾差。
- 越限临界（pitch 偶发触 +35° 附近）：评估越限率 0.09%，在 1% 门槛内；若真机余量更小，可收窄 pitch 目标上界到 +33°。
