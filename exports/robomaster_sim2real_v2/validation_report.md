# 离线校验报告

> 阶段：**离线准备**；未连接真机、未执行 adb/root/串口/网络控制/固件烧录。
> 机器可读结果：[`validation_report.json`](validation_report.json)；可复现脚本：`tools/robomaster/validate_offline.py`。

## 1. 环境

- 解释器：仓库 `.venv-sim`（Python 3.11）；评估设备 CPU（GPU 被训练任务占用，避让未抢锁）。
- 依赖：torch、onnx、onnxruntime、mujoco 3.11、numpy、matplotlib 3.11。
- 复现命令（仓库根目录）：

```
python tools/robomaster/validate_offline.py --out "D:\robomaster project\exports\robomaster_sim2real_v2\validation_report.json"
```

## 2. 校验结果汇总

| 类别 | 检查项 | 结果 |
|---|---|---|
| 语法编译 | 9 个新增/修改 Python 文件 `py_compile` | ✅ 全部通过 |
| 配置解析 | `config_v2.json` / `dr_profiles_v2.json` / `layout_vision.json` JSON 可解析 | ✅ 通过 |
| SBus 帧 | 25 字节编解码往返 + 8 位校验和 + 越界裁剪 | ✅ 通过（`sbus_frame.py --self-test`） |
| 4a 低维 ONNX | 图 27→3，opset 18，固定 batch=1；CPU 16 组随机前向有限、在 [-1,1] | ✅ 通过 |
| 4b 视觉 ONNX | 图 3×54×96→3；CPU 16 组前向有限、在 [-1,1] | ✅ 通过 |
| 固件结构 | 25 字节帧 / 0x0F 头 / 8 位校验和 / 超时 fail-safe / 急停 / 看门狗 | ✅ 结构通过 |
| 固件编译 | PlatformIO 构建 | ⚠️ **未编译未烧录**（本机无 PlatformIO；结构通过不代表固件已构建） |
| 路线 A 骨架 | `sdk_bridge.py --dry-run` 不连接、不 import SDK/adb | ✅ exit=0 |

## 3. ONNX 数值校验

### 3.1 4a 低维 `actor.onnx`（旧产物重跑校验，未覆盖）

- 命令：`python tools/robomaster/validate_onnx_avoid.py --onnx ...\avoid_onnx\actor.onnx --layout ...\layout.json --checkpoint ...\model_799.pt --device cpu --n 32`
- 结果：契约 OK（obs=27, act=3, 20 Hz）；ONNX 形状 [1,27]→[1,3]，opset 18；CPU 32 组前向全部有限且在 [-1,1]；**与 torch 确定性策略最大差 0.00e+00（裁剪后）**。完整日志：[`onnx/lowdim_validation.txt`](onnx/lowdim_validation.txt)。

### 3.2 4b 视觉 `actor_vision.onnx`（本批新导出）

- 命令：`python tools/robomaster/export_onnx_vision.py --checkpoint student_best.pt --out ...\vision_onnx`
- 结果：CPU 32 组随机图像前向有限、在 [-1,1]（min -1.0 / max 1.0）；图输入 [1,3,54,96]→输出 [1,3]。
- 说明：静态导出时把不可整除的 `AdaptiveAvgPool2d(7×12→4×4)` 替换为「零填充 H 7→8 + 固定 AvgPool(2,3)/(2,3)」，扁平维 512 与 fc 输入一致；训练侧 `vision_models.py` 未改动。输出 batch 维为符号维，部署按 batch=1 单条推理。记录：[`vision_onnx/validation.json`](vision_onnx/validation.json)。

## 4. 离线评估复现

| 评估 | 命令要点 | 结果位置 |
|---|---|---|
| 4a DR 对照 | `eval_dr_avoid.py --episodes 32 --profiles nominal eval robot_conservative --device cpu` | [`dr_eval/avoid_summary.json`](dr_eval/avoid_summary.json) |
| 4b 图像 DR 对照 | `eval_dr_vision.py --episodes 16 --device cpu` | [`dr_eval/vision_summary.json`](dr_eval/vision_summary.json) |
| 阶跃响应 | `response_tests.py --xml assets/robomaster/robomaster_s1_v2.xml --out response_tests` | [`response_tests/`](response_tests/) |
| DR 接线自查 | `eval_dr_avoid.py --dry-inspect` | 终端 wired/tensor/reserved 清单 |

## 5. 固件自查说明

- 已补齐：`esp32_sbus/src/main.cpp` 的帧尾 8 位校验和（原占位 `frame[24]=0x00`），现按前 24 字节求和取低 8 位，与 PC 侧 `sbus_frame.py` 一致；改动前备份为 `main.cpp.bak`。
- 未做：PlatformIO 编译、上传烧录、上电联调；UART2 100000 baud、反转电平、8N1 为当前骨架配置，真机阶段需按 S1 SBus 口实际电气规格复核（标准 SBus 常为 8E2）。
- 固件不产生任何开火指令；SBus 无回传。

## 6. 未通过 / 受限项（如实声明）

- 固件未编译：环境无 PlatformIO，不能声称固件已构建或可上机。
-  reserved 类 DR（云台执行器、光照/材质/畸变/运动模糊/降帧/反光）未进入仿真与评测。
- 真机取流、里程计/IMU 回传、速度 mapping 与延迟均未验证。
