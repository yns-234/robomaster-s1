"""机器人适配器：路线 A 明文 SDK（完整实现）、路线 B SBus+ESP32、干跑适配器。

安全门控：
  * ``RealSdkAdapter.connect`` 必须同时满足 ``route_a.enabled=true`` 与
    显式 ``allow_real_hardware=true``（CLI 还需 ``--real``），否则抛
    ``HardwareDisabled``，不会 import SDK、不会打开任何网络连接。
  * 任何适配器都不发送开火/发射指令；失能/急停统一走零速/停止云台。
"""

from __future__ import annotations

import importlib
import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from .protocols import RobotAction, Telemetry

_ROOT = Path(__file__).resolve().parents[1]
_BRIDGE = _ROOT / "bridge"
if str(_BRIDGE) not in sys.path:
    sys.path.insert(0, str(_BRIDGE))
import sbus_link  # noqa: E402


class HardwareDisabled(RuntimeError):
    """真机连接未获显式许可（默认安全门控）。"""


class BaseAdapter:
    kind: str = "base"
    supports_camera: bool = False
    supports_telemetry: bool = False
    supports_gimbal_target: bool = False

    def connect(self) -> None: ...
    def close(self) -> None: ...
    def send_action(self, action: RobotAction) -> None: ...
    def safe_zero(self) -> None: ...
    def emergency_stop(self) -> None: ...
    def read_telemetry(self) -> Telemetry:
        return Telemetry(connected=True, valid=False)
    def get_image(self) -> np.ndarray:
        raise RuntimeError(f"{self.kind} 适配器不支持相机图像")
    def info(self) -> dict[str, Any]:
        return {"kind": self.kind}


class DryRunAdapter(BaseAdapter):
    """不碰任何硬件的干跑适配器，用于端到端状态机/策略/日志自检。"""

    kind = "dry_run"
    supports_camera = True
    supports_telemetry = True
    supports_gimbal_target = True

    def __init__(self) -> None:
        self.connected = False
        self.sent = 0
        self.safe_zeros = 0
        self.emergency_stops = 0
        self.last_action: RobotAction | None = None
        self._yaw = 0.0
        self._pitch = 0.0
        self._frame = 0
        self._t0 = time.monotonic()

    def connect(self) -> None:
        self.connected = True
        self._t0 = time.monotonic()

    def close(self) -> None:
        self.safe_zero()
        self.connected = False

    def read_telemetry(self) -> Telemetry:
        return Telemetry(connected=self.connected, valid=self.connected,
                         gimbal_yaw_rad=self._yaw, gimbal_pitch_rad=self._pitch,
                         age_s=0.0, chassis_x_m=0.0, chassis_y_m=0.0)

    def get_image(self) -> np.ndarray:
        # 简单合成测试图（仅干跑自检；绝不作为仿真/真机画面交付）
        h, w = 360, 640
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, 0] = 30
        img[:, :, 1] = 45
        img[:, :, 2] = 60
        self._frame += 1
        cx = int((w * 0.5) + 120 * math.sin(self._frame * 0.05))
        cy = int(h * 0.5)
        img[cy - 20:cy + 20, max(0, cx - 20):min(w, cx + 20)] = (255, 140, 20)
        return img

    def send_action(self, action: RobotAction) -> None:
        if not action.armed:
            self.safe_zero()
            return
        self.sent += 1
        self.last_action = action
        if action.gimbal_yaw_rad is not None and action.gimbal_pitch_rad is not None:
            self._yaw = float(action.gimbal_yaw_rad)
            self._pitch = float(action.gimbal_pitch_rad)

    def safe_zero(self) -> None:
        self.safe_zeros += 1
        # 干跑模式不模拟位置回零：保持当前遥测位置，避免安全层误判跳变

    def emergency_stop(self) -> None:
        self.emergency_stops += 1

    def info(self) -> dict[str, Any]:
        return {"kind": self.kind, "sent": self.sent, "safe_zeros": self.safe_zeros,
                "emergency_stops": self.emergency_stops}


class SbusEsp32Adapter(BaseAdapter):
    """路线 B：PC -> 串口/UDP -> ESP32 -> SBus；无内置回传、无内置相机。"""

    kind = "sbus_esp32"
    supports_camera = False
    supports_telemetry = False
    supports_gimbal_target = False

    def __init__(self, cfg: dict[str, Any], limits: dict[str, float],
                 *, transport: Any | None = None, dry_run: bool = False):
        self.cfg = dict(cfg)
        self.limits = dict(limits)
        self.dry_run = bool(dry_run)
        self._transport = transport
        self.mapper = sbus_link.ChannelMapper(limits, strict_yaw=not self.dry_run)
        self.connected = False
        self.usb_camera_index = int(self.cfg.get("usb_camera_index", -1))
        self.camera_color_order = str(self.cfg.get("camera_color_order", "bgr")).lower()
        self._cap = None
        self._last_packet = None

    def connect(self) -> None:
        if self._transport is None:
            if self.dry_run or self.cfg.get("transport", "null") == "null":
                self._transport = _NullSbusTransport()
            else:
                self._transport = sbus_link.build_transport(self.cfg)
        self.connected = True
        self.safe_zero()

    def close(self) -> None:
        try:
            if self.connected:
                self.safe_zero()
        finally:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            if self._transport is not None:
                try:
                    self._transport.close()
                except Exception:
                    pass
            self.connected = False

    def read_telemetry(self) -> Telemetry:
        return Telemetry(connected=self.connected, valid=False)

    def get_image(self) -> np.ndarray:
        if self.usb_camera_index < 0:
            raise RuntimeError("路线 B（SBus）无内置相机回传；请在 route_b.usb_camera_index 配置外接 USB 摄像头，或使用路线 A")
        if self._cap is None:
            import cv2

            cap = cv2.VideoCapture(self.usb_camera_index)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"无法打开 USB 摄像头 index={self.usb_camera_index}")
            self._cap = cap
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise TimeoutError("USB 摄像头读帧失败")
        if self.camera_color_order == "bgr":
            frame = frame[:, :, ::-1]
        return np.ascontiguousarray(frame)

    def send_action(self, action: RobotAction) -> None:
        if self._transport is None:
            raise RuntimeError("SbusEsp32Adapter 尚未 connect()")
        if action.gimbal_yaw_rad is not None or action.gimbal_pitch_rad is not None:
            raise ValueError("路线 B SBus 不支持绝对云台目标（无回传/未标定）；请使用 teleop 归一化通道或路线 A")
        if not action.armed or action.estop:
            if action.estop:
                self.emergency_stop()
            else:
                self.safe_zero()
            return
        cmd = sbus_link.BodyCommand(
            vx=float(action.vx), vy=float(action.vy), wz=float(action.wz),
            gimbal_pitch=float(action.gimbal_pitch_norm),
            gimbal_yaw=float(action.gimbal_yaw_norm),
            speed=float(action.speed_norm), mode=int(action.mode),
            enable=True, estop=False,
        )
        packet = self.mapper.map(cmd)
        self._transport.send(packet)
        self._last_packet = packet

    def _send_disarmed(self, estop: bool) -> None:
        if self._transport is None:
            raise RuntimeError("SbusEsp32Adapter 尚未 connect()")
        cmd = sbus_link.BodyCommand(vx=0.0, vy=0.0, wz=0.0, speed=0.5, mode=0,
                                    enable=False, estop=bool(estop))
        packet = self.mapper.map(cmd)
        self._transport.send(packet)
        self._last_packet = packet

    def safe_zero(self) -> None:
        self._send_disarmed(estop=False)

    def emergency_stop(self) -> None:
        self._send_disarmed(estop=True)

    def info(self) -> dict[str, Any]:
        return {"kind": self.kind, "connected": self.connected, "dry_run": self.dry_run}


class _NullSbusTransport:
    def __init__(self) -> None:
        self.packets: list[Any] = []

    def send(self, packet: Any) -> None:
        self.packets.append(packet)

    def close(self) -> None:
        pass


def _load_real_sdk() -> Any:
    """延迟导入官方 robomaster SDK；未安装时给出可操作提示。"""
    try:
        robomaster = importlib.import_module("robomaster")
        rm_robot = importlib.import_module("robomaster.robot")
        rm_camera = importlib.import_module("robomaster.camera")
        rm_conn = importlib.import_module("robomaster.conn")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "官方 robomaster Python SDK 未安装或不可导入。请在与真机隔离的 .venv-s1 中 "
            "安装官方 `robomaster` SDK（本机 .venv-s1 已按 Python 3.8 + robomaster==0.1.1.68 准备好），"
            f"不要在 .venv-sim 里混装；原始错误：{type(exc).__name__}: {exc}"
        ) from exc
    return SimpleNamespace(robomaster=robomaster, robot=rm_robot, camera=rm_camera, conn=rm_conn)


class RealSdkAdapter(BaseAdapter):
    """路线 A：官方明文 SDK 真机适配器（连接/取流/遥测/底盘/云台/急停）。

    说明：
      * 仅在 ``allow_real_hardware=True`` 且 ``route_a.enabled=True`` 且调用方显式
        传入真机开关时才连接；单元测试可注入 ``sdk_loader`` 假 SDK 做离线验证。
      * 官方 SDK 实测参数（来自公开文档/项目记录，未在真机验证）：
        ``initialize(conn_type="sta")``、``chassis.drive_speed(x,y,z,timeout)``
        （z 为 deg/s）、``gimbal.moveto(pitch,yaw,pitch_speed,yaw_speed)``、
        ``camera.start_video_stream(display=False)``、``read_cv2_image()``（BGR）。
      * ``gimbal_pitch_sdk_sign`` / ``gimbal_yaw_sdk_sign`` 用于对齐真机云台正方向与
        仿真约定（仿真 pitch 正=向下），**必须按 CALIBRATION.md 实测标定后填写**。
    """

    kind = "real_sdk"
    supports_camera = True
    supports_telemetry = True
    supports_gimbal_target = True

    def __init__(self, route_cfg: dict[str, Any], *, allow_real_hardware: bool = False,
                 sdk_loader: Callable[[], Any] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.cfg = dict(route_cfg)
        self.allow_real_hardware = bool(allow_real_hardware)
        self.sdk_loader = sdk_loader or _load_real_sdk
        self._clock = clock
        self.connected = False
        self._sdk = None
        self._robot = None
        self._chassis = None
        self._gimbal = None
        self._camera = None
        self._video_started = False
        self._version: str | None = None
        self._lock = threading.Lock()
        self._last_angle_ts: float | None = None
        self._last_attitude_ts: float | None = None
        self._last_pos_ts: float | None = None
        self._g_yaw = 0.0
        self._g_pitch = 0.0
        self._g_vyaw = 0.0
        self._g_vpitch = 0.0
        self._chassis_yaw = 0.0
        self._chassis_pitch = 0.0
        self._chassis_roll = 0.0
        self._chassis_x = 0.0
        self._chassis_y = 0.0
        self._cmd_timeout_s = float(self.cfg.get("cmd_timeout_s", 0.30))
        self._telemetry_timeout_s = float(self.cfg.get("telemetry_timeout_s", 0.50))
        self._pitch_sign = float(self.cfg.get("gimbal_pitch_sdk_sign", 1.0))
        self._yaw_sign = float(self.cfg.get("gimbal_yaw_sdk_sign", 1.0))
        self._vx_sign = float(self.cfg.get("chassis_vx_sdk_sign", 1.0))
        self._vy_sign = float(self.cfg.get("chassis_vy_sdk_sign", 1.0))
        self._wz_sign = float(self.cfg.get("chassis_wz_sdk_sign", 1.0))
        self._color_order = str(self.cfg.get("camera_color_order", "bgr")).lower()
        self._gimbal_mode = str(self.cfg.get("gimbal_command_mode", "position")).lower()
        # 与具体配置一致：关闭相机时策略构造阶段就能明确拒绝，而不是运行中反复报错
        self.supports_camera = bool(self.cfg.get("enable_camera", True))
        self._last_moveto: tuple[int, int] | None = None
        self._last_moveto_ts = 0.0
        self._last_moveto_action: Any = None
        self._last_gimbal_zero_ts = 0.0
        self._gimbal_kp = float(self.cfg.get("gimbal_position_kp", 8.0))
        self._gimbal_deadband_rad = math.radians(float(self.cfg.get("gimbal_position_deadband_deg", 0.5)))
        self._gimbal_pos_max_dps = min(float(self.cfg.get("gimbal_position_max_speed_dps", 180.0)), 360.0)
        self._camera_read_timeout_s = float(self.cfg.get("camera_read_timeout_s", 0.10))
        self._camera_read_strategy = str(self.cfg.get("camera_read_strategy", "newest"))

    # ── 连接/断开 ──────────────────────────────────────────────────────────
    def connect(self) -> None:
        if not self.allow_real_hardware:
            raise HardwareDisabled("RealSdkAdapter 需要 allow_real_hardware=True（CLI 需 --real）")
        if not self.cfg.get("enabled", False):
            raise HardwareDisabled("route_a.enabled=false：请先按 CALIBRATION.md 完成风险确认并显式启用")
        if self.connected:
            return
        self._sdk = self.sdk_loader()
        rm = self._sdk.robomaster
        cfg_mod = getattr(rm, "config", None)
        if cfg_mod is not None:
            try:
                if hasattr(cfg_mod, "LOCAL_IP_STR"):
                    cfg_mod.LOCAL_IP_STR = str(self.cfg.get("local_ip", ""))
                if hasattr(cfg_mod, "ROBOT_IP_STR"):
                    cfg_mod.ROBOT_IP_STR = str(self.cfg.get("robot_ip", "192.168.2.1"))
            except Exception:
                pass
        robot = self._sdk.robot.Robot()
        self._robot = robot
        # 官方 SDK 0.1.1.68 的 conn.request_connection 用 `is` 比较连接类型常量；
        # 配置读出的 str 与模块常量不是同一对象，必须替换为 SDK 自带常量对象，否则无法进入 sta 分支。
        raw_conn_type = str(self.cfg.get("conn_type", "sta"))
        conn_type: Any = raw_conn_type
        conn_mod = getattr(rm, "conn", None) or getattr(self._sdk, "conn", None)
        if conn_mod is not None:
            for attr in ("CONNECTION_WIFI_AP", "CONNECTION_WIFI_STA", "CONNECTION_USB_RNDIS"):
                val = getattr(conn_mod, attr, None)
                if val is not None and val == raw_conn_type:
                    conn_type = val
                    break
        try:
            initialized = robot.initialize(conn_type=conn_type)
            if initialized is False:
                raise RuntimeError(
                    f"robot.initialize 返回 False：连接失败（conn_type={raw_conn_type}, "
                    f"robot_ip={self.cfg.get('robot_ip')}, local_ip={self.cfg.get('local_ip')!r}）；"
                    "检查 S1 热点/网络与明文 SDK 是否已开启"
                )
        except Exception:
            try:
                if hasattr(robot, "close"):
                    robot.close()
            except Exception:
                pass
            self._robot = None
            raise
        try:
            try:
                self._version = str(robot.get_version())
            except Exception:
                self._version = None
            free_mode = getattr(self._sdk.robot, "FREE", None)
            if free_mode is not None and hasattr(robot, "set_robot_mode"):
                try:
                    mode_ok = robot.set_robot_mode(mode=free_mode)
                except TypeError:
                    try:
                        mode_ok = robot.set_robot_mode(free_mode)
                    except Exception as exc:  # noqa: BLE001
                        mode_ok = None
                        print(f"[sdk] 警告：set_robot_mode 失败（继续）：{type(exc).__name__}: {exc}")
                except Exception as exc:  # noqa: BLE001
                    mode_ok = None
                    print(f"[sdk] 警告：set_robot_mode 失败（继续）：{type(exc).__name__}: {exc}")
                if mode_ok is False:
                    print("[sdk] 警告：set_robot_mode 返回 False（继续，上机时需核对自由模式是否生效）")
            self._chassis = robot.chassis
            self._gimbal = robot.gimbal
            self._camera = robot.camera
            self._subscribe_telemetry()
            if bool(self.cfg.get("enable_camera", True)):
                self._start_camera()
            self.connected = True
        except Exception:
            try:
                self.close()
            except Exception:
                pass
            self._robot = None
            raise

    def _subscribe_telemetry(self) -> None:
        freq = int(self.cfg.get("telemetry_freq_hz", 20))
        if freq not in (1, 5, 10, 20, 50):
            freq = 20
        try:
            self._chassis.sub_attitude(freq, self._on_attitude)
        except Exception as exc:  # noqa: BLE001
            print(f"[sdk] 警告：sub_attitude 订阅失败（继续）：{type(exc).__name__}: {exc}")
        try:
            self._gimbal.sub_angle(freq, self._on_angle)
        except Exception as exc:  # noqa: BLE001
            print(f"[sdk] 警告：sub_angle 订阅失败（云台遥测将不可用）：{type(exc).__name__}: {exc}")
        if bool(self.cfg.get("subscribe_position", False)):
            try:
                if hasattr(self._chassis, "sub_position"):
                    self._chassis.sub_position(min(freq, 10), self._on_position)
            except Exception:
                pass

    def _start_camera(self) -> None:
        if self._camera is None:
            return
        res = getattr(self._sdk.camera, "STREAM_360P", None) if self._sdk is not None else None
        try:
            if res is not None:
                started = self._camera.start_video_stream(display=False, resolution=res)
            else:
                started = self._camera.start_video_stream(display=False)
        except TypeError:
            started = self._camera.start_video_stream(display=False)
        if started is False:
            raise RuntimeError(
                "camera.start_video_stream 返回 False：图传启动失败（检查 S1 相机/图传连接，"
                "保持 enable_camera=false 可仅用遥测/底盘，但视觉与云台跟踪不可用）"
            )
        self._video_started = True

    def close(self) -> None:
        self.emergency_stop()
        if self._video_started and self._camera is not None:
            try:
                self._camera.stop_video_stream()
            except Exception:
                pass
            self._video_started = False
        for mod, name in ((self._gimbal, "unsub_angle"), (self._chassis, "unsub_attitude")):
            if mod is not None and hasattr(mod, name):
                try:
                    getattr(mod, name)()
                except Exception:
                    pass
        if self._robot is not None:
            try:
                self._robot.close()
            except Exception:
                pass
        self._last_moveto = None
        self._last_moveto_action = None
        self._last_moveto_ts = 0.0
        self._last_gimbal_zero_ts = 0.0
        self._video_started = False
        self.connected = False

    # ── 遥测回调 ──────────────────────────────────────────────────────────
    @staticmethod
    def _cb_values(args: tuple[Any, ...]) -> list[Any]:
        """兼容 SDK 版本差异：回调可能传多个位置参数，也可能传单个 tuple/list。"""
        if len(args) == 1 and isinstance(args[0], (tuple, list, np.ndarray)):
            return list(args[0])
        return list(args)

    def _on_attitude(self, *args: Any, **kwargs: Any) -> None:
        # 官方文档：chassis.sub_attitude callback 返回 (yaw, pitch, roll)，单位 deg
        vals = self._cb_values(args)
        if len(vals) < 3:
            return
        yaw, pitch, roll = float(vals[0]), float(vals[1]), float(vals[2])
        with self._lock:
            self._chassis_yaw = math.radians(yaw)
            self._chassis_pitch = math.radians(pitch)
            self._chassis_roll = math.radians(roll)
            self._last_attitude_ts = self._clock()

    def _on_angle(self, *args: Any, **kwargs: Any) -> None:
        # 官方文档：gimbal.sub_angle callback 返回 (pitch_angle, yaw_angle, pitch_ground, yaw_ground)，deg
        vals = self._cb_values(args)
        if len(vals) < 2:
            return
        pitch_raw, yaw_raw = float(vals[0]), float(vals[1])
        now = self._clock()
        with self._lock:
            new_pitch = math.radians(pitch_raw) * self._pitch_sign
            new_yaw = math.radians(yaw_raw) * self._yaw_sign
            if self._last_angle_ts is not None:
                dt = max(now - self._last_angle_ts, 1e-4)
                if dt < 1.0:
                    vy = (new_yaw - self._g_yaw) / dt
                    vp = (new_pitch - self._g_pitch) / dt
                    alpha = float(self.cfg.get("telemetry_vel_alpha", 0.6))
                    self._g_vyaw = (1.0 - alpha) * vy + alpha * self._g_vyaw
                    self._g_vpitch = (1.0 - alpha) * vp + alpha * self._g_vpitch
            self._g_pitch = new_pitch
            self._g_yaw = new_yaw
            self._last_angle_ts = now

    def _on_position(self, *args: Any, **kwargs: Any) -> None:
        # chassis.sub_position 在不同 SDK 版本可能返回 (x,y,z,yaw) 或 (x,y,yaw) 等
        vals = self._cb_values(args)
        if len(vals) < 3:
            return
        vals = [float(a) for a in vals]
        with self._lock:
            self._chassis_x = vals[0]
            self._chassis_y = vals[1]
            if len(vals) >= 4:
                self._chassis_yaw = math.radians(vals[3])
            elif len(vals) == 3:
                self._chassis_yaw = math.radians(vals[2])
            self._last_pos_ts = self._clock()

    def read_telemetry(self) -> Telemetry:
        now = self._clock()
        with self._lock:
            last = self._last_angle_ts
            age = float("inf") if last is None else max(0.0, now - last)
            valid = bool(self.connected and last is not None and age <= self._telemetry_timeout_s)
            return Telemetry(
                connected=self.connected,
                valid=valid,
                gimbal_yaw_rad=self._g_yaw,
                gimbal_pitch_rad=self._g_pitch,
                gimbal_yaw_vel_rad_s=self._g_vyaw,
                gimbal_pitch_vel_rad_s=self._g_vpitch,
                chassis_x_m=self._chassis_x,
                chassis_y_m=self._chassis_y,
                chassis_yaw_rad=self._chassis_yaw,
                chassis_pitch_rad=self._chassis_pitch,
                chassis_roll_rad=self._chassis_roll,
                age_s=age,
            )

    # ── 相机 ──────────────────────────────────────────────────────────────
    def get_image(self) -> np.ndarray:
        if not self.connected or not self._video_started:
            raise RuntimeError("路线 A 相机流未启动（检查 route_a.enable_camera / start_video_stream 是否成功）")
        img = None
        try:
            img = self._camera.read_cv2_image(
                timeout=self._camera_read_timeout_s, strategy=self._camera_read_strategy
            )
        except TypeError:
            # 兼容仅接受无参 read_cv2_image() 的旧 SDK/假 SDK（真机 SDK 0.1.1.68 接受 timeout/strategy）
            img = self._camera.read_cv2_image()
        if img is None:
            raise TimeoutError(
                f"S1 相机 read_cv2_image() 在 {self._camera_read_timeout_s:.2f}s 内返回 None（图传未就绪/断流）"
            )
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"相机帧形状异常：{arr.shape}")
        arr = arr[:, :, :3]
        if self._color_order == "bgr":
            arr = arr[:, :, ::-1]
        return np.ascontiguousarray(arr.astype(np.uint8))

    # ── 下发 ──────────────────────────────────────────────────────────────
    def send_action(self, action: RobotAction) -> None:
        if not self.connected:
            raise RuntimeError("RealSdkAdapter 尚未 connect()")
        if not action.armed or action.estop:
            if action.estop:
                self.emergency_stop()
            else:
                self.safe_zero()
            return
        try:
            self._chassis.drive_speed(
                x=self._vx_sign * float(action.vx),
                y=self._vy_sign * float(action.vy),
                z=self._wz_sign * float(math.degrees(action.wz)),
                timeout=float(self._cmd_timeout_s),
            )
            if action.gimbal_use_rate:
                yaw_dps = self._yaw_sign * math.degrees(float(action.gimbal_yaw_rate_rad_s))
                pitch_dps = self._pitch_sign * math.degrees(float(action.gimbal_pitch_rate_rad_s))
                self._gimbal.drive_speed(pitch_speed=float(pitch_dps), yaw_speed=float(yaw_dps))
            elif action.gimbal_yaw_rad is not None and action.gimbal_pitch_rad is not None:
                if self._gimbal_mode in ("position_closed_loop", "closed_loop"):
                    self._send_gimbal_position_closed_loop(
                        float(action.gimbal_yaw_rad), float(action.gimbal_pitch_rad)
                    )
                else:
                    yaw_dps = self._yaw_sign * math.degrees(float(action.gimbal_yaw_rad))
                    pitch_dps = self._pitch_sign * math.degrees(float(action.gimbal_pitch_rad))
                    if self._gimbal_mode == "velocity":
                        # 位置目标当速度模式近似不安全；这里只允许显式 rate 模式走 drive_speed
                        raise ValueError("gimbal_command_mode=velocity 需要 action.gimbal_use_rate=True")
                    yaw_dps = min(max(yaw_dps, -250.0), 250.0)
                    p_lo = float(self.cfg.get("sdk_pitch_min_deg", -25.0))
                    p_hi = float(self.cfg.get("sdk_pitch_max_deg", 30.0))
                    pitch_dps = min(max(pitch_dps, p_lo), p_hi)
                    max_spd = min(float(self.cfg.get("gimbal_max_speed_dps", 540.0)), 540.0)
                    target = (int(round(pitch_dps)), int(round(yaw_dps)))
                    now = self._clock()
                    # API 0.1.1.68 的 moveto 是 Action 队列：上一条未完成时再次 send_action 会抛
                    # "Robot is already performing action(s)"。这里仅在无在途 action 时提交，并做
                    # 目标未变且 <0.20s 不重发；连续跟踪推荐 config 默认 closed_loop。
                    prev_action = self._last_moveto_action
                    action_busy = bool(
                        prev_action is not None
                        and hasattr(prev_action, "is_completed")
                        and not bool(prev_action.is_completed)
                    )
                    if not action_busy and (target != self._last_moveto or (now - self._last_moveto_ts) >= 0.20):
                        self._last_moveto_action = self._gimbal.moveto(
                            pitch=target[0], yaw=target[1],
                            pitch_speed=int(round(max_spd)), yaw_speed=int(round(max_spd)),
                        )
                        self._last_moveto = target
                        self._last_moveto_ts = now
            else:
                now = self._clock()
                if (now - self._last_gimbal_zero_ts) >= 0.25 and (
                        self._last_moveto is not None or self._last_gimbal_zero_ts > 0.0):
                    self._gimbal.drive_speed(pitch_speed=0.0, yaw_speed=0.0)
                    self._last_gimbal_zero_ts = now
                    self._last_moveto = None
        except Exception:
            self.safe_zero()
            raise

    def _send_gimbal_position_closed_loop(self, yaw_target_rad: float, pitch_target_rad: float) -> None:
        """用 drive_speed + sub_angle 遥测做 20Hz 位置闭环（避开 moveto Action 队列冲突）。

        ``_g_yaw`` / ``_g_pitch`` 已按 gimbal_*_sdk_sign 变换到控制框架；误差在控制框架算，
        下发速度再乘回 sign 得到 SDK 原始方向。
        """
        now = self._clock()
        with self._lock:
            last = self._last_angle_ts
            g_yaw = float(self._g_yaw)
            g_pitch = float(self._g_pitch)
        if last is None or (now - last) > self._telemetry_timeout_s:
            raise RuntimeError("云台遥测无效或过期，拒绝闭环位置控制（先检查 sub_angle 订阅/连接）")
        yaw_err = yaw_target_rad - g_yaw
        pitch_err = pitch_target_rad - g_pitch
        # 限位/步长已由 SafetyGuard 处理；这里只做误差 -> 角速度的比例控制与死区
        if abs(yaw_err) <= self._gimbal_deadband_rad:
            yaw_speed_ctrl = 0.0
        else:
            yaw_speed_ctrl = max(-self._gimbal_pos_max_dps,
                                 min(self._gimbal_pos_max_dps, self._gimbal_kp * math.degrees(yaw_err)))
        if abs(pitch_err) <= self._gimbal_deadband_rad:
            pitch_speed_ctrl = 0.0
        else:
            pitch_speed_ctrl = max(-self._gimbal_pos_max_dps,
                                   min(self._gimbal_pos_max_dps, self._gimbal_kp * math.degrees(pitch_err)))
        yaw_cmd = self._yaw_sign * yaw_speed_ctrl
        pitch_cmd = self._pitch_sign * pitch_speed_ctrl
        self._gimbal.drive_speed(pitch_speed=float(pitch_cmd), yaw_speed=float(yaw_cmd))
        self._last_moveto_action = None
        self._last_moveto = (0, 0)
        self._last_moveto_ts = now

    def safe_zero(self) -> None:
        self._last_moveto = None
        self._last_moveto_action = None
        try:
            if self._chassis is not None:
                self._chassis.drive_speed(x=0.0, y=0.0, z=0.0, timeout=0.25)
        except Exception:
            pass
        try:
            if self._gimbal is not None:
                self._gimbal.drive_speed(pitch_speed=0.0, yaw_speed=0.0)
        except Exception:
            pass

    def emergency_stop(self) -> None:
        self.safe_zero()

    def info(self) -> dict[str, Any]:
        return {"kind": self.kind, "connected": self.connected, "version": self._version,
                "robot_ip": self.cfg.get("robot_ip"), "conn_type": self.cfg.get("conn_type"),
                "video_started": self._video_started}