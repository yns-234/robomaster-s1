# 路线 A：破解 adb / 官方明文 SDK（**风险高，门控默认关闭**）

> 本目录记录上机步骤、风险边界与 PC 端桥接包装。**真车阶段尚未开始、SDK 尚未开通、以下任何真机操作均未执行**；必须等操作者在场逐项确认后，按 `../CALIBRATION.md` 进行。
> 用户已确认主路线为路线 A；路线 B（官方 SBus+ESP32，不改机）保留为回滚/备用方案，见 `../esp32_sbus/README.md`。

## 背景（来自真机长期记录）

- RoboMaster S1 官方仅支持 App 内 RoboMaster Lab，外部 SDK 端口 **40923 默认不通**。
- S1 热点：密码 `12341234`，默认 IP `192.168.2.1`。
- 已知破解路径（资料源：OpenCSG `csg-robomaster`、EET-China 文章 a74632）：
  1. 在 RoboMaster Lab 的 Python 环境里调用 `root_me()` 取得 root / 开启 adb；
  2. 推送 `upload.sh` 等脚本到机身；
  3. 重启，机身响两声表示补丁生效；
  4. 电脑端按 STA 模式连接：`LOCAL_IP_STR=""`、`ROBOT_IP_STR="192.168.2.1"`、
     `initialize(conn_type="sta")`。

## 风险

- 唯一一台 S1：操作不当可能变砖、失去官方保修、无法回滚。
- 破解后系统升级 / 恢复出厂可能覆盖补丁；行为与官方固件不一致。
- 未经官方授权的外部控制存在撞机、伤人风险；必须先支架悬空、低速验证。
- 本路线涉及机身 shell 与 adb；**当前代码与离线测试没有执行任何 adb / 真机命令**，只有操作者显式打开门控并传 CLI 参数后才会连接。

## 已实现的 PC 端能力（离线验证通过，真机待验证）

- `sdk_bridge.py`：
  - `--dry-run`：只打印连接参数与上机步骤，不 import SDK、不打开网络/串口；
  - `--connect --allow-real-hardware`：需要同时满足配置文件 `allow_real_hardware=true`、`route_a.enabled=true`，只读探测（连接→0.5s→读遥测→可选取一帧→零速断开，不 ARM、不发运动）；
  - `SdkBridgeSkeleton` 内部委托 `runtime.adapters.RealSdkAdapter`，保留旧类名兼容；完整控制请用 `../run_s1.py`。
- `../runtime/adapters.py` 的 `RealSdkAdapter`：真正实现 SDK 配置（`LOCAL_IP_STR`/`ROBOT_IP_STR`）、`initialize(conn_type)`、`set_robot_mode(FREE)`、`chassis.sub_attitude` / `gimbal.sub_angle` 遥测订阅、`camera.start_video_stream/read_cv2_image`、`chassis.drive_speed`、`gimbal.moveto`/`drive_speed`、零速/急停/关闭；不调用任何开火接口。
- `sdk_bridge_stub.py`：早期占位桩（保留，不用于真机）。

## 启用前必须确认

- [ ] 已有可接受变砖风险的确认（用户本人）；
- [ ] 真机隔离环境 `.venv-s1` 已安装官方 `robomaster` SDK 并通过 `run_s1.py doctor --real --network` 的门控/端口检查（在显式打开门控之后）；
- [ ] 备份原厂固件 / 记录可回滚步骤（如条件允许）；
- [ ] 完成 `CALIBRATION.md` 的只读 live-check、云台符号/零位、相机颜色、架空/低速方向与急停标定；
- [ ] 准备急停与隔离场地，首步只空转不动地；全程不发送开火指令。

## 备选路线 C（改 CAN，ROS2 全栈）

参考 `proroklab/cambridge-robomaster`：绕开 S1 上层固件，直接 CAN 控底盘。
改动最大、需要额外总线硬件，不在本次范围。