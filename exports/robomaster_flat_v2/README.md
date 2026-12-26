# RoboMaster S1 速度跟踪部署包：robomaster.flat

来源 checkpoint：`logs\robomaster_s1\robomaster.flat\2026-12-20_17-41-54\model_599.pt`（model_599）
由 `tools/robomaster/export_flat.py` 从活的仿真环境自动生成，**不要手改**。

## 文件

| 文件 | 内容 |
|---|---|
| `actor.onnx` | 输入 `[1, 9]` 原始观测 → 输出 `[1, 3]` 平均动作；观测归一化已烘进图里 |
| `layout.json` | 机读契约（真机 PC 端部署脚本只读它，不抄数） |
| `README.md` | 本文件 |
| `model_599.pt` | 这份策略对应的 checkpoint 副本 |

## 怎么拼观测（9 维 float32，按顺序拼接）

| 区间 | 项 | 维数 | 真机上从哪来 |
|---|---|---|---|
| `[0:3]` | `base_ang_vel` | 3 | S1 IMU gyro angular velocity (rad/s), body frame; verify axis mapping and sign on hardware |
| `[3:6]` | `command` | 3 | PC operator command [vx m/s, vy m/s, wz rad/s], body frame |
| `[6:9]` | `actions` | 3 | previous raw policy output a_{t-1}; zeros at t=0 |

- ONNX 已经包含观测归一化（`obs_normalization`），**直接喂原始值，不要再归一化一次**。
- `actions` 项是上一拍策略的**原始输出**（3 维），第一拍填 `[0, 0, 0]`。

## 怎么把动作变成真机指令

```
body_cmd = clip(raw_action * scale, low, high)   # 逐轴，见 layout.json
chassis.drive_speed(body_cmd[0], body_cmd[1], body_cmd[2] * 57.2957795, timeout=0.1~0.2)
```

- 控制频率：**20 Hz**（每拍 50 ms）
- 缩放 scale：{"vx": 0.5, "vy": 0.5, "wz": 1.5}
- 裁剪 clip_after_scale：{"vx": [-0.36, 0.5], "vy": [-0.4, 0.4], "wz": [-1.5, 1.5]}
- 动作单位：`vx, vy` 米/秒，`wz` 弧度/秒；SDK 的 z 是**度/秒**，要 ×57.2958。
- 指令范围（训练时用的）：{"vx": [-0.3, 0.3], "vy": [-0.3, 0.3], "wz": [-1.0, 1.0]}

## 真机前必读

- Feed RAW observations to actor.onnx: observation normalisation is baked in.
- Observation order: [base_ang_vel(3), command(3), actions(3)].
- Actions are raw policy outputs (float32[3]); map to body-frame velocity with action.scale and action.clip_after_scale, then call chassis.drive_speed(vx, vy, deg(wz), timeout).
- wz is trained in rad/s; chassis.drive_speed takes deg/s.
- Axis mapping and signs (forward +x, left +y, CCW +yaw) must be verified on the real robot in a cradle/airborne test before any ground test.
- Gimbal joints are locked, not controlled by this policy.
- This contract is for the S1 velocity-tracking task only; position-level navigation and visual tasks are separate future contracts.
