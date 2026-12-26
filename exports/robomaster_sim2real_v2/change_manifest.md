# 变更清单（change manifest）

> 阶段：离线准备。未连接真机、未执行 adb/root/串口/网络控制/烧录。
> 仓库根：`D:\robomaster project\jumper-main\jumper-main\`；产物根：`D:\robomaster project\exports\robomaster_sim2real_v2\`。

## 1. 仓库内新增文件

| 绝对路径 | 类型 | 说明 |
|---|---|---|
| `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\sim2real_v2.py` | 新增 | DR v2 档位模块，后向兼容 v1 `sim2real.py`；含 `apply_to_env_cfg` 接线与 wired/tensor/reserved 清单 |
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\eval_dr_avoid.py` | 新增 | 4a 低维策略 DR 对照评估（nominal/eval/robot_conservative），支持 `--dry-inspect` |
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\eval_dr_vision.py` | 新增 | 4b 视觉学生图像 DR 对照评估（名义 / vision_dr），张量层 photometric 退化 |
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\export_onnx_vision.py` | 新增 | 4b 学生 ONNX 导出 + CPU 校验；输入 [1,3,54,96]，输出 [1,3]，动作裁剪烘入 |
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\response_tests.py` | 新增 | MuJoCo 直连阶跃响应测试（直线/偏航/云台 yaw/pitch），输出 CSV/PNG/JSON |
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\validate_offline.py` | 新增 | 离线静态校验汇总脚本（py_compile/JSON/SBus/ONNX/固件结构/路线A dry-run） |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\config_v2.json` | 新增 | 20 Hz 部署配置：包络、超时 250 ms、急停、延迟假设、日志、路线 A/B 参数 |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\onnx_policy.py` | 新增 | 4a/4b ONNX CPU 推理钩子，按 layout 契约映射物理速度；`--self-test` |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\sbus_frame.py` | 新增 | 25 字节 SBus 帧编解码 + 8 位校验和 + 越界裁剪；`--self-test` |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\adb_sdk_route\sdk_bridge.py` | 新增 | 路线 A 桥接骨架；`--dry-run` 可用，`--connect` 本阶段禁用 |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\README_v2.md` | 新增 | 部署链路 v2 说明（路线分工/文件/自检命令/安全底线） |

## 2. 仓库内修改文件

| 绝对路径 | 类型 | 改动 | 备份/来源 |
|---|---|---|---|
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\esp32_sbus\src\main.cpp` | 修改 | 补齐帧尾 8 位校验和（原占位 `frame[24]=0x00` → 前 24 字节求和取低 8 位），与 PC 侧 `sbus_frame.py` 对齐 | 改动前备份：`D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\esp32_sbus\src\main.cpp.bak`（新增） |

## 3. 仓库内生成产物（可再生成，非手工源码）

- 各新增 Python 文件旁的 `__pycache__\`（`py_compile` 生成）。
- 评估/导出中间缓存：无写入仓库；评估结果落在 exports v2。

## 4. 产物目录 `D:\robomaster project\exports\robomaster_sim2real_v2\`（全部新增）

| 绝对路径 | 类型 | 说明 |
|---|---|---|
| `...\README.md` | 新增 | 总入口：状态横幅、产物索引、DR 表、评估表、相机对照、链路、链接 |
| `...\dr_profiles_v2.md` | 新增 | DR 逐项实现位置/范围/三档取值/状态 |
| `...\MODEL_FIDELITY.md` | 新增 | 官方参数对齐、已建模/近似/未建模、辨识顺序、B 合并预留 |
| `...\REAL_ROBOT_PLAN.md` | 新增 | 小白手把手真机计划（路线 A 主、B 备、C 不推荐）+ 逐级放行判据 |
| `...\RISK_MATRIX.md` | 新增 | 故障预案矩阵（症状→处置→排查→回退→验证顺序，含路线 A 特有风险） |
| `...\validation_report.md` / `validation_report.json` | 新增 | 静态校验命令与结果汇总 |
| `...\change_manifest.md` | 新增 | 本清单 |
| `...\config\dr_profiles_v2.json` | 新增 | DR v2 机器可读配置 |
| `...\dr_eval\avoid_nominal.json` / `avoid_eval.json` / `avoid_robot_conservative.json` / `avoid_summary.json` | 新增 | 4a 32 局/档 DR 评估结果 |
| `...\dr_eval\vision_nominal.json` / `vision_vision_dr.json` / `vision_summary.json` | 新增 | 4b 16 局/档图像 DR 评估结果 |
| `...\dr_eval\run.log` / `vision_run.log` | 新增 | 评估运行日志 |
| `...\onnx\lowdim_validation.txt` | 新增 | 4a 低维 ONNX 重跑校验日志（含 torch 比对最大差 0.00e+00） |
| `...\response_tests\A_straight_vx_step.csv` / `B_yaw_wz_step.csv` / `C_gimbal_yaw_step.csv` / `D_gimbal_pitch_step.csv` | 新增 | 阶跃响应逐点数据 |
| `...\response_tests\response_curves.png` | 新增 | 阶跃响应曲线 2×2 图 |
| `...\response_tests\response_summary.json` | 新增 | 阶跃响应指标（v2 XML） |
| `...\vision_onnx\actor_vision.onnx` | 新增 | 4b 学生 ONNX |
| `...\vision_onnx\layout_vision.json` | 新增 | 视觉策略观测/动作契约 |
| `...\vision_onnx\validation.json` | 新增 | 视觉 ONNX CPU 校验记录 |
| `...\vision_onnx\student_best.pt` | 新增（只读副本） | 源：`D:\robomaster project\exports\robomaster_vision_4b\distill\student_best.pt`，未改动源文件 |

## 5. 未改动的来源（只读引用）

- 旧产物目录（未覆盖、未删除）：
  - `D:\robomaster project\exports\robomaster_sim2real\`（4a ONNX/layout/校验只读复用）
  - `D:\robomaster project\exports\robomaster_avoid_v2\`
  - `D:\robomaster project\exports\robomaster_vision_4b\`
  - `D:\robomaster project\exports\robomaster_vision_4c_hard\`（阶段 B 领地，未改）
- 框架/训练代码（硬约束未改）：`rl\mjlab\`、`rl\rsl_rl\`、`scripts\`。
- 任务代码未改：`tasks\robomaster\vision_avoid_hard\`、`assets\robomaster\robomaster_s1.xml`、`assets\robomaster\robomaster_s1_v2.xml`（B 领地）。
- 既有部署文件未改：`deploy\robomaster\bridge\s1_bridge.py`、`sbus_link.py`、`config.example.json`、`deploy\robomaster\adb_sdk_route\sdk_bridge_stub.py`、`deploy\robomaster\CALIBRATION.md`、`calibration_template.json`、`esp32_sbus\platformio.ini`、`esp32_sbus\README.md`。
- 既有工具/任务模块未改：`common\sim2real.py`、`common\constants.py`、`common\actions.py`、`vision_models.py`、`train_vision_distill.py`、`eval_avoid.py`、`eval_vision_avoid.py`、`export_onnx_avoid.py`、`validate_onnx_avoid.py`。
- 训练 checkpoint 只读：`logs\robomaster_s1\robomaster.avoid\2026-12-20_19-52-59\model_799.pt`。

## 6. 约束遵守声明

- 未执行任何真机 adb / root / 串口 / 网络连接 / 控制下发 / 固件烧录。
- 未覆盖旧 exports 产物；新版本全部写入 `robomaster_sim2real_v2`。
- 未修改 `rl\mjlab`、`rl\rsl_rl`、`scripts`、`vision_avoid_hard`、`robomaster_s1_v2.xml`。
- 本机无 PlatformIO，ESP32 固件仅做文本/结构自查，未编译未烧录。
