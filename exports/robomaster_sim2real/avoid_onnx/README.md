# RoboMaster S1 蛇形避障部署包：robomaster.avoid

来源 checkpoint：`logs\robomaster_s1\robomaster.avoid\2026-12-20_19-52-59\model_799.pt`（model_799）
由 `tools/robomaster/export_onnx_avoid.py` 从活的仿真环境自动生成，**不要手改**。

## 文件

| 文件 | 内容 |
|---|---|
| `actor.onnx` | 输入 `[1, 27]` 原始观测 → 输出 `[1, 3]` 裁剪后平均动作；观测归一化已烘进图里 |
| `layout.json` | 机读契约（真机 PC 端部署脚本只读它，不抄数） |
| `README.md` | 本文件 |
| `model_799.pt` | 这份策略对应的 checkpoint 副本 |

## 怎么拼观测（27 维 float32，按顺序拼接）

| 区间 | 项 | 维数 | 真机上从哪来 |
|---|---|---|---|
| `[0:3]` | `base_ang_vel` | 3 | S1 IMU 陀螺角速度 (rad/s)，body frame；上机前核对轴向与符号 |
| `[3:18]` | `obstacles` | 15 | 5 个障碍在 body frame 的相对 (dx/4, dy/4, r/0.3)；4a 为教师特权量，真机视觉模型（4b）需自行输出等价量 |
| `[18:21]` | `goal` | 3 | 目标方向单位向量 + 归一化距离 (goal_x, 0) |
| `[21:24]` | `corridor` | 3 | 走廊状态 (y/half_width, sin yaw, cos yaw) |
| `[24:27]` | `actions` | 3 | 上一拍策略原始输出 a_{t-1}；第一拍填 [0, 0, 0] |

- ONNX 已经包含观测归一化，**直接喂原始值，不要再归一化一次**。
- `actions` 项是上一拍策略的**原始输出**（3 维），第一拍填 `[0, 0, 0]`。

## 怎么把动作变成真机指令

```
raw = actor.onnx(obs)                      # 已裁剪到 [-1, 1]
body_cmd = clip(raw * scale, low, high)    # 逐轴，见 layout.json
# S1 速度接口（路线 B：SBus + ESP32 桥接）：ch1 左右 / ch2 前后 / ch3 云台上下 /
# ch4 云台左右 / ch5 速度 / ch6 模式 / ch7 底盘使能；wz 若用 deg/s 需 ×57.2958。
```

- 控制频率：**20 Hz**（每拍 50 ms）
- 缩放 scale：{"vx": 0.5, "vy": 0.5, "wz": 1.5}
- 裁剪 clip_after_scale：{"vx": [-0.36, 0.5], "vy": [-0.4, 0.4], "wz": [-1.5, 1.5]}
- 动作单位：`vx, vy` 米/秒，`wz` 弧度/秒。

## 真机前必读

- 直接喂**原始观测**给 actor.onnx：观测归一化已烘进图里，不要再归一化一次。
- 观测顺序：['base_ang_vel', 'obstacles', 'goal', 'corridor', 'actions']。
- ONNX 输出为裁剪到 [-1, 1] 的平均动作；再按 action.scale / action.clip_after_scale 映射成 body-frame 速度。
- wz 训练单位为 rad/s；S1 速度接口若用 deg/s，需 ×57.2957795。
- 轴向与符号（前 +x、左 +y、逆时针 +yaw）必须先在支架/空转测试中核对，再上地面。
- 云台关节不由本策略控制；4a 不含相机渲染，真机视觉（4b）接口在 PC 桥接服务里预留。
- 本契约仅用于 S1 蛇形避障速度任务；定位导航/视觉任务是后续独立契约。
