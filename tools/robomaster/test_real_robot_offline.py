#!/usr/bin/env python3
"""真机部署代码离线单元/集成测试（不连接真实硬件、不打开真实串口）。

覆盖：
  * SafetyGuard：首拍不死锁、卡死超时、急停锁存/清除后需重 ARM、限速/限位/云台步长、
    遥测失效/NaN 保护；
  * Windows 键盘轮询（注入假按键状态）：按下/松开/边沿不重复；
  * TeleopPolicy：按键→速度/云台目标、失能/急停/重新 ARM；
  * RealSdkAdapter：门控、STA 初始化、相机 BGR→RGB、遥测订阅/符号/速度、底盘/云台下发、
    失能/急停/关闭；假 SDK 全程记录调用，断言没有任何发射器调用；
  * SbusEsp32Adapter：通道映射、失能/急停包、绝对云台拒绝、无相机明确报错；
  * 三个 ONNX 策略：4a/4b/云台 single+stack2（真实 exported ONNX）CPU 推理与安全层闭环；
  * 路线/策略组合的错误提示（路线 B 不能跑云台跟踪等）；
  * ESP32 固件关键安全结构静态检查；
  * 子进程端到端干跑（run_s1.py drive 三种模式、doctor、sdk_bridge --dry-run/拒连）。

用法：
  python tools/robomaster/test_real_robot_offline.py \
      --out "exports/robomaster_sim2real_v3/offline_tests.json"
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY = REPO_ROOT / "deploy" / "robomaster"
TOOLS = REPO_ROOT / "tools" / "robomaster"
for p in (str(DEPLOY), str(DEPLOY / "bridge"), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from runtime.adapters import DryRunAdapter, HardwareDisabled, RealSdkAdapter, SbusEsp32Adapter  # noqa: E402
from runtime.keyboard import KeyEvents, ScriptedKeyboard, WindowsAsyncKeyboard  # noqa: E402
from runtime.policies import (  # noqa: E402
    GimbalTrackPolicy, LowDimExternalPolicy, TeleopPolicy, VisionAvoidPolicy, build_policy,
)
from runtime.protocols import RobotAction, Telemetry  # noqa: E402
from runtime.safety import SafetyConfig, SafetyGuard  # noqa: E402
import onnx_policy  # noqa: E402

EXPORTS = (Path(__file__).resolve().parents[2] / 'exports')
GIMBAL_SINGLE = EXPORTS / "robomaster_sim2real_v3" / "gimbal_track_onnx_single"
GIMBAL_STACK2 = EXPORTS / "robomaster_sim2real_v3" / "gimbal_track_onnx_stack2"
VISION_ONNX = EXPORTS / "robomaster_sim2real_v2" / "vision_onnx" / "actor_vision.onnx"
VISION_LAYOUT = EXPORTS / "robomaster_sim2real_v2" / "vision_onnx" / "layout_vision.json"
LOWDIM_ONNX = EXPORTS / "robomaster_sim2real" / "avoid_onnx" / "actor.onnx"
LOWDIM_LAYOUT = EXPORTS / "robomaster_sim2real" / "avoid_onnx" / "layout.json"
CONFIG = DEPLOY / "bridge" / "config_v2.json"


class FakeChassis:
    def __init__(self):
        self.calls = []
        self.att_cb = None
        self.sub_freq = None
        self.unsub = False

    def sub_attitude(self, freq=5, callback=None, *a, **k):
        self.sub_freq = freq
        self.att_cb = callback
        return True

    def unsub_attitude(self):
        self.unsub = True
        return True

    def drive_speed(self, x=0.0, y=0.0, z=0.0, timeout=5.0, **kw):
        self.calls.append(("drive_speed", float(x), float(y), float(z), float(timeout), tuple(sorted(kw.items()))))
        return True


class FakeGimbal:
    def __init__(self):
        self.calls = []
        self.angle_cb = None
        self.unsub = False

    def sub_angle(self, freq=5, callback=None, *a, **k):
        self.angle_cb = callback
        return True

    def unsub_angle(self):
        self.unsub = True
        return True

    def drive_speed(self, pitch_speed=0.0, yaw_speed=0.0):
        self.calls.append(("drive_speed", float(pitch_speed), float(yaw_speed)))
        return True

    def moveto(self, pitch=0, yaw=0, pitch_speed=30, yaw_speed=30):
        self.calls.append(("moveto", pitch, yaw, pitch_speed, yaw_speed))
        return object()


class FakeCamera:
    def __init__(self):
        self.started = []
        self.stopped = 0
        self.frame = np.zeros((4, 5, 3), dtype=np.uint8)
        self.read_calls = []
        self.start_result = True
        self.frame[:, :, 0] = 10   # B
        self.frame[:, :, 1] = 20   # G
        self.frame[:, :, 2] = 30   # R

    def start_video_stream(self, display=False, resolution=None):
        self.started.append((display, resolution))
        return self.start_result

    def stop_video_stream(self):
        self.stopped += 1
        return True

    def read_cv2_image(self, timeout=None, strategy=None):
        self.read_calls.append((timeout, strategy))
        return self.frame


class FakeRobot:
    def __init__(self):
        self.chassis = FakeChassis()
        self.gimbal = FakeGimbal()
        self.camera = FakeCamera()
        self.calls = []
        self.closed = False

    def initialize(self, conn_type="sta"):
        self.calls.append(("initialize", conn_type))
        return getattr(self, "init_result", True)

    def get_version(self):
        return "01.02.03.04"

    def set_robot_mode(self, mode=None):
        self.calls.append(("set_robot_mode", mode))
        return True

    def close(self):
        self.closed = True
        self.calls.append(("close",))


class FakeSdk:
    def __init__(self):
        self.robomaster = SimpleNamespace(config=SimpleNamespace(LOCAL_IP_STR=None, ROBOT_IP_STR=None))
        self.robot_obj = FakeRobot()
        outer = self

        class _RobotModule:
            FREE = "FREE"

            def Robot(self):
                return outer.robot_obj

        self.robot = _RobotModule()
        self.camera = SimpleNamespace(STREAM_360P="360P")


def fake_loader_counter():
    state = {"calls": 0}

    def loader():
        state["calls"] += 1
        return FakeSdk()

    return loader, state


class SafetyTests(unittest.TestCase):
    def test_first_step_no_heartbeat_deadlock(self):
        g = SafetyGuard(SafetyConfig())
        ok, _ = g.arm()
        self.assertTrue(ok)
        out = g.evaluate(RobotAction(vx=0.1, vy=0.0, wz=0.0, source="t"), now=100.0)
        self.assertEqual(out.reason, "ok")
        self.assertTrue(out.armed)
        self.assertAlmostEqual(out.action.vx, 0.1)
        out2 = g.evaluate(RobotAction(vx=0.1, source="t"), now=100.05)
        self.assertEqual(out2.reason, "ok")

    def test_disarmed_by_default(self):
        g = SafetyGuard(SafetyConfig())
        out = g.evaluate(RobotAction(vx=1.0, vy=1.0, wz=1.0), now=0.0)
        self.assertEqual(out.reason, "disarmed")
        self.assertFalse(out.action.armed)
        self.assertEqual((out.action.vx, out.action.vy, out.action.wz), (0.0, 0.0, 0.0))

    def test_loop_stall_latches_and_requires_rearm(self):
        g = SafetyGuard(SafetyConfig(heartbeat_timeout_s=0.25))
        g.arm()
        self.assertEqual(g.evaluate(RobotAction(vx=0.1), now=1.0).reason, "ok")
        out = g.evaluate(RobotAction(vx=0.1), now=1.4)
        self.assertTrue(out.estop_latched)
        self.assertFalse(out.action.armed)
        self.assertIn("loop_stalled", out.reason)
        self.assertFalse(g.arm()[0])
        ok, msg = g.clear_estop()
        self.assertTrue(ok)
        self.assertFalse(g.armed)
        self.assertIn("rearm", msg)
        ok, _ = g.arm()
        self.assertTrue(ok)
        out2 = g.evaluate(RobotAction(vx=0.05), now=1.45)
        self.assertEqual(out2.reason, "ok")
        self.assertTrue(out2.action.armed)

    def test_operator_estop_latch(self):
        g = SafetyGuard(SafetyConfig())
        g.arm()
        out = g.evaluate(RobotAction(estop=True), now=1.0)
        self.assertTrue(out.estop_latched)
        out = g.evaluate(RobotAction(vx=0.1), now=1.05)
        self.assertTrue(out.estop_latched)
        self.assertFalse(out.action.armed)
        g.clear_estop()
        self.assertFalse(g.armed)
        g.arm()
        self.assertTrue(g.evaluate(RobotAction(vx=0.1), now=1.1).action.armed)

    def test_clamp_and_gimbal_step_limit(self):
        cfg = SafetyConfig(vx_limit=0.2, vy_limit=0.15, wz_limit=0.6, control_hz=20.0)
        g = SafetyGuard(cfg)
        g.arm()
        tel = Telemetry(connected=True, valid=True, gimbal_yaw_rad=0.0, gimbal_pitch_rad=0.0)
        raw = RobotAction(vx=9.0, vy=-9.0, wz=9.0, gimbal_yaw_rad=math.radians(250),
                          gimbal_pitch_rad=math.radians(30))
        out = g.evaluate(raw, tel, now=1.0)
        self.assertEqual(out.reason, "ok")
        self.assertAlmostEqual(out.action.vx, 0.2)
        self.assertAlmostEqual(out.action.vy, -0.15)
        self.assertAlmostEqual(out.action.wz, 0.6)
        step = math.radians(540.0 / 20.0)
        self.assertAlmostEqual(out.action.gimbal_yaw_rad, step, places=6)
        self.assertAlmostEqual(out.action.gimbal_pitch_rad, step, places=6)
        out2 = g.evaluate(raw, tel, now=1.05)
        self.assertAlmostEqual(out2.action.gimbal_yaw_rad, 2 * step, places=6)

    def test_telemetry_invalid_latches(self):
        g = SafetyGuard(SafetyConfig())
        g.arm()
        out = g.evaluate(RobotAction(vx=0.1), Telemetry(valid=False, age_s=9.0), now=1.0,
                         telemetry_required=True)
        self.assertTrue(out.estop_latched)
        self.assertIn("telemetry_invalid", out.reason)

    def test_non_finite_latches(self):
        g = SafetyGuard(SafetyConfig())
        g.arm()
        out = g.evaluate(RobotAction(vx=float("nan")), now=1.0)
        self.assertTrue(out.estop_latched)
        self.assertIn("non_finite", out.reason)


class KeyboardAndTeleopTests(unittest.TestCase):
    def test_keyboard_release_and_edge_once(self):
        state = {"W": False, "SPACE": False, "ENTER": False}

        def down(vk):
            if vk == 0x57:
                return state["W"]
            if vk == 0x20:
                return state["SPACE"]
            if vk == 0x0D:
                return state["ENTER"]
            return False

        kb = WindowsAsyncKeyboard(poll_interval_s=0.0, down_fn=down)
        ev = kb.poll()
        self.assertEqual(ev.held, frozenset())
        state["W"] = True
        ev = kb.poll()
        self.assertIn("W", ev.held)
        ev = kb.poll()
        self.assertIn("W", ev.held)
        state["W"] = False
        ev = kb.poll()
        self.assertNotIn("W", ev.held)
        state["SPACE"] = True
        self.assertTrue(kb.poll().estop)
        self.assertFalse(kb.poll().estop)  # 按住不重复触发
        state["SPACE"] = False
        kb.poll()
        state["SPACE"] = True
        self.assertTrue(kb.poll().estop)
        self.assertFalse(kb.poll().estop)

    def test_teleop_policy_maps_keys(self):
        ev = KeyEvents(held=frozenset({"W", "A", "Q", "J", "K"}), supported=True)
        tel = Telemetry(valid=True, gimbal_yaw_rad=0.0, gimbal_pitch_rad=0.0)
        p = TeleopPolicy(None, limits={"vx": 0.2, "vy": 0.15, "wz": 0.6}, absolute_gimbal=True,
                         control_hz=20.0, gimbal_rate_dps=60.0)
        act = p.act({"keys": ev, "telemetry": tel})
        self.assertAlmostEqual(act.vx, 0.2)
        self.assertAlmostEqual(act.vy, 0.15)
        self.assertAlmostEqual(act.wz, 0.6)
        self.assertAlmostEqual(act.gimbal_yaw_rad, math.radians(3.0), places=6)
        self.assertAlmostEqual(act.gimbal_pitch_rad, math.radians(3.0), places=6)
        act_none = p.act({"keys": KeyEvents(held=frozenset()), "telemetry": tel})
        self.assertIsNone(act_none.gimbal_yaw_rad)
        p2 = TeleopPolicy(None, limits={"vx": 0.2, "vy": 0.15, "wz": 0.6}, absolute_gimbal=False)
        a2 = p2.act({"keys": ev, "telemetry": tel})
        self.assertAlmostEqual(a2.gimbal_yaw_norm, 1.0)
        self.assertAlmostEqual(a2.gimbal_pitch_norm, 1.0)
        # 路线 A 无有效编码器回传：禁止盲发绝对云台目标，但底盘遥操作保留
        a3 = p.act({"keys": ev, "telemetry": Telemetry(valid=False)})
        self.assertIsNone(a3.gimbal_yaw_rad)
        self.assertIsNone(a3.gimbal_pitch_rad)
        self.assertAlmostEqual(a3.vx, 0.2)

    def test_teleop_arm_estop_cycle(self):
        g = SafetyGuard(SafetyConfig())
        tel = Telemetry(connected=True, valid=True)
        kb = WindowsAsyncKeyboard(poll_interval_s=0.0, down_fn=lambda vk: vk == 0x57)
        arms = [False]
        events = kb.poll()
        self.assertIn("W", events.held)
        g.arm()
        out = g.evaluate(RobotAction(vx=0.2), tel, now=1.0)
        self.assertTrue(out.action.armed)
        g.trigger_estop("operator_estop")
        out = g.evaluate(RobotAction(vx=0.2), tel, now=1.05)
        self.assertFalse(out.action.armed)
        self.assertTrue(out.estop_latched)


class AdapterTests(unittest.TestCase):
    def test_real_sdk_gate(self):
        loader, state = fake_loader_counter()
        a = RealSdkAdapter({"enabled": True, "conn_type": "sta"}, allow_real_hardware=False, sdk_loader=loader)
        with self.assertRaises(HardwareDisabled):
            a.connect()
        self.assertEqual(state["calls"], 0)
        a2 = RealSdkAdapter({"enabled": False, "conn_type": "sta"}, allow_real_hardware=True, sdk_loader=loader)
        with self.assertRaises(HardwareDisabled):
            a2.connect()
        self.assertEqual(state["calls"], 0)

    def test_real_sdk_connect_telemetry_camera_control(self):
        sdk = FakeSdk()
        cfg = {
            "enabled": True, "robot_ip": "192.168.2.1", "local_ip": "", "conn_type": "sta",
            "enable_camera": True, "telemetry_freq_hz": 20, "cmd_timeout_s": 0.3,
            "gimbal_pitch_sdk_sign": -1.0, "gimbal_yaw_sdk_sign": -1.0,
            "sdk_pitch_min_deg": -25.0, "sdk_pitch_max_deg": 30.0,
        }
        a = RealSdkAdapter(cfg, allow_real_hardware=True, sdk_loader=lambda: sdk, clock=lambda: 10.0)
        a.connect()
        self.assertEqual(sdk.robomaster.config.ROBOT_IP_STR, "192.168.2.1")
        self.assertEqual(sdk.robomaster.config.LOCAL_IP_STR, "")
        self.assertIn(("initialize", "sta"), sdk.robot_obj.calls)
        self.assertIn(("set_robot_mode", "FREE"), sdk.robot_obj.calls)
        self.assertEqual(sdk.robot_obj.chassis.sub_freq, 20)
        self.assertEqual(sdk.robot_obj.camera.started, [(False, "360P")])
        self.assertFalse(a.read_telemetry().valid)

        # 遥测回调：sub_angle(pitch, yaw, ...) deg；sign=-1 对齐仿真约定
        sdk.robot_obj.gimbal.angle_cb(10.0, 20.0, 0.0, 0.0)
        tel = a.read_telemetry()
        self.assertTrue(tel.valid)
        self.assertAlmostEqual(tel.gimbal_yaw_rad, math.radians(-20.0), places=6)
        self.assertAlmostEqual(tel.gimbal_pitch_rad, math.radians(-10.0), places=6)
        sdk.robot_obj.chassis.att_cb(5.0, 6.0, 7.0)
        tel = a.read_telemetry()
        self.assertAlmostEqual(tel.chassis_yaw_rad, math.radians(5.0), places=6)
        # 单参数 tuple 回调形式也兼容
        sdk.robot_obj.gimbal.angle_cb((12.0, 8.0, 0.0, 0.0))
        self.assertAlmostEqual(a.read_telemetry().gimbal_pitch_rad, math.radians(-12.0), places=6)

        # 相机 BGR -> RGB
        img = a.get_image()
        self.assertEqual(img.shape, (4, 5, 3))
        self.assertEqual(tuple(img[0, 0]), (30, 20, 10))
        self.assertEqual(sdk.robot_obj.camera.read_calls[-1], (0.10, "newest"))

        # 武装动作：底盘 drive_speed z 为 deg/s；云台 moveto int，符号/限位生效
        act = RobotAction(vx=0.1, vy=-0.05, wz=math.radians(30.0),
                          gimbal_yaw_rad=math.radians(20.0), gimbal_pitch_rad=math.radians(10.0),
                          armed=True, source="test")
        a.send_action(act)
        c = sdk.robot_obj.chassis.calls[-1]
        self.assertEqual(c[0], "drive_speed")
        self.assertAlmostEqual(c[1], 0.1)
        self.assertAlmostEqual(c[2], -0.05)
        self.assertAlmostEqual(c[3], 30.0)
        g = sdk.robot_obj.gimbal.calls[-1]
        self.assertEqual(g[0], "moveto")
        self.assertEqual(g[1], -10)  # pitch 10deg * sign -1 -> int
        self.assertEqual(g[2], -20)
        self.assertEqual(g[3], 540)
        self.assertEqual(g[4], 540)

        # 失能动作 -> 零速 + 停止云台，不调用 moveto
        n_moveto = len(sdk.robot_obj.gimbal.calls)
        a.send_action(RobotAction(vx=0.2, armed=False))
        self.assertEqual(sdk.robot_obj.chassis.calls[-1][1:4], (0.0, 0.0, 0.0))
        self.assertEqual(sdk.robot_obj.gimbal.calls[-1], ("drive_speed", 0.0, 0.0))
        self.assertEqual(len(sdk.robot_obj.gimbal.calls), n_moveto + 1)

        # 急停/关闭
        a.emergency_stop()
        a.close()
        self.assertTrue(sdk.robot_obj.closed)
        self.assertTrue(sdk.robot_obj.chassis.unsub)
        self.assertTrue(sdk.robot_obj.gimbal.unsub)
        self.assertEqual(sdk.robot_obj.camera.stopped, 1)
        # 永不触碰发射器（假 SDK 根本没有 blaster 对象也能全程工作）
        self.assertFalse(hasattr(sdk.robot_obj, "blaster"))

    def test_real_sdk_moveto_dedup_and_camera_disabled(self):
        now = {"t": 100.0}
        sdk = FakeSdk()
        cfg = {"enabled": True, "enable_camera": False, "gimbal_pitch_sdk_sign": 1.0,
               "gimbal_yaw_sdk_sign": 1.0}
        a = RealSdkAdapter(cfg, allow_real_hardware=True, sdk_loader=lambda: sdk, clock=lambda: now["t"])
        self.assertFalse(a.supports_camera)
        a.connect()
        self.assertEqual(sdk.robot_obj.camera.started, [])
        act = RobotAction(gimbal_yaw_rad=0.1, gimbal_pitch_rad=0.1, armed=True)
        a.send_action(act)
        a.send_action(act)
        self.assertEqual(len(sdk.robot_obj.gimbal.calls), 1)
        now["t"] += 0.25
        a.send_action(act)
        self.assertEqual(len(sdk.robot_obj.gimbal.calls), 2)
        # 未开相机时视觉策略必须在构造阶段拒绝
        with self.assertRaises(ValueError):
            build_policy("vision_onnx", json.loads(CONFIG.read_text(encoding="utf-8"))["policy"],
                         adapter=a, keyboard=None, limits={"vx": 0.2, "vy": 0.15, "wz": 0.6},
                         control_hz=20.0, safety_cfg=SafetyConfig())
        a.close()

    def test_real_sdk_chassis_signs_configurable(self):
        sdk = FakeSdk()
        cfg = {"enabled": True, "enable_camera": False,
               "chassis_vx_sdk_sign": -1.0, "chassis_vy_sdk_sign": -1.0, "chassis_wz_sdk_sign": -1.0}
        a = RealSdkAdapter(cfg, allow_real_hardware=True, sdk_loader=lambda: sdk)
        a.connect()
        a.send_action(RobotAction(vx=0.1, vy=0.05, wz=math.radians(30.0), armed=True))
        c = sdk.robot_obj.chassis.calls[-1]
        self.assertAlmostEqual(c[1], -0.1)
        self.assertAlmostEqual(c[2], -0.05)
        self.assertAlmostEqual(c[3], -30.0)
        a.close()

    def test_real_sdk_conn_type_normalized_to_sdk_constant_and_init_false(self):
        # 实测官方 0.1.1.68 的 conn.request_connection 对连接类型用 `is` 比较；
        # 普通 str 必须替换成 SDK 常量对象，否则 sta 分支不会命中。
        marker = "".join(["s", "t", "a"])
        self.assertIsNot(marker, "sta")
        sdk = FakeSdk()
        sdk.conn = SimpleNamespace(CONNECTION_WIFI_AP="ap", CONNECTION_WIFI_STA=marker,
                                   CONNECTION_USB_RNDIS="rndis")
        cfg = {"enabled": True, "enable_camera": False, "conn_type": "sta"}
        a = RealSdkAdapter(cfg, allow_real_hardware=True, sdk_loader=lambda: sdk)
        a.connect()
        init_calls = [c for c in sdk.robot_obj.calls if c[0] == "initialize"]
        self.assertEqual(len(init_calls), 1)
        self.assertIs(init_calls[0][1], marker)
        a.close()

        sdk2 = FakeSdk()
        sdk2.robot_obj.init_result = False
        a2 = RealSdkAdapter(cfg, allow_real_hardware=True, sdk_loader=lambda: sdk2)
        with self.assertRaises(RuntimeError):
            a2.connect()
        self.assertFalse(a2.connected)
        self.assertTrue(sdk2.robot_obj.closed)

        sdk3 = FakeSdk()
        sdk3.robot_obj.camera.start_result = False
        cfg_cam = {"enabled": True, "enable_camera": True, "conn_type": "sta"}
        a3 = RealSdkAdapter(cfg_cam, allow_real_hardware=True, sdk_loader=lambda: sdk3)
        with self.assertRaises(RuntimeError):
            a3.connect()
        self.assertFalse(a3.connected)
        self.assertTrue(sdk3.robot_obj.closed)

    def test_real_sdk_closed_loop_gimbal_position(self):
        now = {"t": 100.0}
        sdk = FakeSdk()
        cfg = {"enabled": True, "enable_camera": False, "gimbal_command_mode": "position_closed_loop",
               "gimbal_yaw_sdk_sign": 1.0, "gimbal_pitch_sdk_sign": 1.0,
               "gimbal_position_kp": 8.0, "gimbal_position_deadband_deg": 0.5}
        a = RealSdkAdapter(cfg, allow_real_hardware=True, sdk_loader=lambda: sdk, clock=lambda: now["t"])
        a.connect()
        # 无遥测时拒绝闭环位置控制并零速回退
        with self.assertRaises(RuntimeError):
            a.send_action(RobotAction(gimbal_yaw_rad=0.1, gimbal_pitch_rad=0.0, armed=True))
        self.assertEqual(sdk.robot_obj.gimbal.calls[-1], ("drive_speed", 0.0, 0.0))
        # 当前 yaw=5deg, pitch=2deg；目标 yaw=20deg, pitch=10deg
        sdk.robot_obj.gimbal.angle_cb(2.0, 5.0, 0.0, 0.0)
        a.send_action(RobotAction(gimbal_yaw_rad=math.radians(20.0),
                                  gimbal_pitch_rad=math.radians(10.0), armed=True))
        g = sdk.robot_obj.gimbal.calls[-1]
        self.assertEqual(g[0], "drive_speed")
        self.assertAlmostEqual(g[1], 64.0, places=5)   # kp8 * 8deg
        self.assertAlmostEqual(g[2], 120.0, places=5)  # kp8 * 15deg
        # 误差进入 0.5deg 死区 -> 下发 0 速
        sdk.robot_obj.gimbal.angle_cb(9.8, 19.8, 0.0, 0.0)
        a.send_action(RobotAction(gimbal_yaw_rad=math.radians(20.0),
                                  gimbal_pitch_rad=math.radians(10.0), armed=True))
        self.assertEqual(sdk.robot_obj.gimbal.calls[-1], ("drive_speed", 0.0, 0.0))
        # 松开云台目标 -> 立即下发零速（不等待刷新周期）
        a.send_action(RobotAction(vx=0.0, armed=True))
        self.assertEqual(sdk.robot_obj.gimbal.calls[-1], ("drive_speed", 0.0, 0.0))
        a.close()

    def test_real_sdk_closed_loop_gimbal_sign_and_stale(self):
        now = {"t": 200.0}
        sdk = FakeSdk()
        cfg = {"enabled": True, "enable_camera": False, "gimbal_command_mode": "position_closed_loop",
               "gimbal_yaw_sdk_sign": -1.0, "gimbal_pitch_sdk_sign": -1.0,
               "telemetry_timeout_s": 0.5}
        a = RealSdkAdapter(cfg, allow_real_hardware=True, sdk_loader=lambda: sdk, clock=lambda: now["t"])
        a.connect()
        # SDK 原始 yaw=5, pitch=2 -> 控制框架 -5, -2；目标控制 +20,+10 -> 控制误差 +25,+12
        sdk.robot_obj.gimbal.angle_cb(2.0, 5.0, 0.0, 0.0)
        a.send_action(RobotAction(gimbal_yaw_rad=math.radians(20.0),
                                  gimbal_pitch_rad=math.radians(10.0), armed=True))
        g = sdk.robot_obj.gimbal.calls[-1]
        self.assertAlmostEqual(g[1], -8.0 * 12.0, places=5)
        self.assertAlmostEqual(g[2], -180.0, places=5)  # kp*25=200 被速度上限 180 限幅
        now["t"] += 0.6
        with self.assertRaises(RuntimeError):
            a.send_action(RobotAction(gimbal_yaw_rad=math.radians(20.0),
                                      gimbal_pitch_rad=math.radians(10.0), armed=True))
        a.close()

    def test_sbus_adapter_packets(self):
        limits = {"vx": 0.2, "vy": 0.15, "wz": 0.6}
        a = SbusEsp32Adapter({"transport": "null"}, limits, dry_run=True)
        a.connect()
        tr = a._transport
        self.assertEqual(tr.packets[-1].channels[6], 172)  # 连接即失能
        self.assertFalse(tr.packets[-1].estop)
        act = RobotAction(vx=0.2, vy=-0.15, wz=0.6, gimbal_yaw_norm=1.0, gimbal_pitch_norm=-1.0,
                          speed_norm=0.5, armed=True)
        a.send_action(act)
        p = tr.packets[-1]
        self.assertEqual(len(p.channels), 7)
        self.assertEqual(p.channels[6], 1811)
        self.assertEqual(p.channels[0], 172)   # vy=-max -> min
        self.assertEqual(p.channels[1], 1811)  # vx=+max -> max
        self.assertEqual(p.channels[3], 1811)  # gimbal_yaw_norm +1
        self.assertEqual(p.channels[2], 172)   # gimbal_pitch_norm -1
        a.safe_zero()
        self.assertEqual(tr.packets[-1].channels[6], 172)
        self.assertFalse(tr.packets[-1].estop)
        a.emergency_stop()
        self.assertTrue(tr.packets[-1].estop)
        self.assertEqual(tr.packets[-1].channels[6], 172)
        with self.assertRaises(ValueError):
            a.send_action(RobotAction(gimbal_yaw_rad=0.1, gimbal_pitch_rad=0.0, armed=True))
        with self.assertRaises(RuntimeError):
            a.get_image()
        a.close()

    def test_dry_run_adapter(self):
        a = DryRunAdapter()
        a.connect()
        self.assertTrue(a.read_telemetry().valid)
        img = a.get_image()
        self.assertEqual(img.ndim, 3)
        a.send_action(RobotAction(vx=0.1, armed=True))
        self.assertEqual(a.sent, 1)
        a.close()


class PolicyAndOnnxTests(unittest.TestCase):
    def test_export_reports_parity(self):
        for d in (GIMBAL_SINGLE, GIMBAL_STACK2):
            rep = json.loads((d / "export_report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["checks"]["parity_ok"], d)
            self.assertLess(rep["parity"]["max_abs_diff_torch_vs_ort"], 1e-4)
            self.assertTrue((d / "layout.json").is_file())

    def test_gimbal_onnx_hooks_single_and_stack2(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
        for d, ch in ((GIMBAL_SINGLE, 3), (GIMBAL_STACK2, 6)):
            hook = onnx_policy.GimbalOnnxHook(str(d / "actor.onnx"), str(d / "layout.json"))
            self.assertEqual(hook.frame_stack, ch // 3)
            t = hook.infer({"image": img, "gimbal_yaw_rad": 0.0, "gimbal_pitch_rad": 0.0,
                            "gimbal_yaw_vel_rad_s": 0.0, "gimbal_pitch_vel_rad_s": 0.0})
            self.assertTrue(math.isfinite(t.yaw_rad) and math.isfinite(t.pitch_rad))
            self.assertLessEqual(abs(t.yaw_rad), hook.max_step_rad + 1e-6)
            self.assertGreaterEqual(t.pitch_rad, hook._pitch_lo - 1e-9)
            self.assertLessEqual(t.pitch_rad, hook._pitch_hi + 1e-9)

    def test_vision_policy_with_real_onnx(self):
        hook = onnx_policy.VisionOnnxHook(str(VISION_ONNX), str(VISION_LAYOUT))
        pol = VisionAvoidPolicy(hook)
        img = np.random.default_rng(2).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        a = pol.act({"image": img})
        self.assertTrue(all(math.isfinite(v) for v in (a.vx, a.vy, a.wz)))
        g = SafetyGuard(SafetyConfig())
        g.arm()
        out = g.evaluate(a, now=1.0)
        self.assertEqual(out.reason, "ok")
        self.assertLessEqual(abs(out.action.vx), 0.2)

    def test_gimbal_policy_requires_telemetry_and_step_limit(self):
        hook = onnx_policy.GimbalOnnxHook(str(GIMBAL_SINGLE / "actor.onnx"), str(GIMBAL_SINGLE / "layout.json"))
        pol = GimbalTrackPolicy(hook)
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        with self.assertRaises(RuntimeError):
            pol.act({"image": img, "telemetry": Telemetry(valid=False)})
        tel = Telemetry(connected=True, valid=True, gimbal_yaw_rad=0.0, gimbal_pitch_rad=0.0)
        g = SafetyGuard(SafetyConfig())
        g.arm()
        for i in range(4):
            act = pol.act({"image": img, "telemetry": tel})
            out = g.evaluate(act, tel, now=1.0 + 0.05 * i, telemetry_required=True)
            self.assertEqual(out.reason, "ok")
            self.assertLessEqual(abs(out.action.gimbal_yaw_rad), math.radians(250.0))
            self.assertLessEqual(out.action.gimbal_pitch_rad, math.radians(30.0))
            tel = Telemetry(connected=True, valid=True, gimbal_yaw_rad=out.action.gimbal_yaw_rad,
                            gimbal_pitch_rad=out.action.gimbal_pitch_rad)

    def test_lowdim_policy_external_file(self):
        import tempfile

        hook = onnx_policy.LowDimOnnxHook(str(LOWDIM_ONNX), str(LOWDIM_LAYOUT))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "obs.json"
            p.write_text(json.dumps({"base_ang_vel": [0, 0, 0], "obstacles": [0] * 15,
                                     "goal": [1, 0, 0], "corridor": [0, 0, 0]}), encoding="utf-8")
            pol = LowDimExternalPolicy(hook, p, max_age_s=5.0)
            a = pol.act({})
            self.assertEqual(a.source, "lowdim_onnx")
            self.assertTrue(math.isfinite(a.vx))
            p.unlink()
            with self.assertRaises(RuntimeError):
                pol.act({})

    def test_build_policy_route_errors(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        scfg = SafetyConfig()
        sb = SbusEsp32Adapter({"transport": "null"}, {"vx": 0.2, "vy": 0.15, "wz": 0.6}, dry_run=True)
        sb.connect()
        with self.assertRaises(ValueError):
            build_policy("gimbal_onnx", cfg["policy"], adapter=sb, keyboard=None,
                         limits={"vx": 0.2, "vy": 0.15, "wz": 0.6}, control_hz=20.0, safety_cfg=scfg)
        with self.assertRaises(ValueError):
            build_policy("vision_onnx", cfg["policy"], adapter=sb, keyboard=None,
                         limits={"vx": 0.2, "vy": 0.15, "wz": 0.6}, control_hz=20.0, safety_cfg=scfg)
        tp = build_policy("teleop", cfg["policy"], adapter=sb, keyboard=None,
                          limits={"vx": 0.2, "vy": 0.15, "wz": 0.6}, control_hz=20.0, safety_cfg=scfg)
        self.assertEqual(tp.name, "teleop")
        sb.close()


class FirmwareStaticTests(unittest.TestCase):
    def test_main_cpp_safety_features(self):
        text = (DEPLOY / "esp32_sbus" / "src" / "main.cpp").read_text(encoding="utf-8", errors="ignore")
        for needle in ("SERIAL_8E2", "0x0F", "frame[24] = 0x00", "estopLatched",
                       "lastPacketDisarmed", "REARM_HOLD_MS", "while (Serial.available() > 0)",
                       "esp_task_wdt_reconfigure", "channels[6] = CH_MIN"):
            self.assertIn(needle, text, needle)
        self.assertNotIn("readStringUntil", text)
        self.assertNotIn("SERIAL_8N1", text)


class EndToEndDryRunTests(unittest.TestCase):
    def _run(self, args, timeout=90):
        return subprocess.run([sys.executable, *args], cwd=str(REPO_ROOT), capture_output=True,
                              text=True, timeout=timeout)

    def test_run_s1_drive_modes_and_doctor(self):
        for mode, steps in (("teleop", 30), ("vision_onnx", 30), ("gimbal_onnx", 24)):
            r = self._run([str(DEPLOY / "run_s1.py"), "drive", "--dry-run", "--steps", str(steps),
                           "--auto-arm", "--mode", mode], timeout=120)
            self.assertEqual(r.returncode, 0, f"{mode}: {r.stdout[-500:]}\n{r.stderr[-500:]}")
            m = re.search(r"summary=(.+\.summary\.json)", r.stdout)
            self.assertIsNotNone(m, r.stdout[-500:])
            summary = json.loads(Path(m.group(1)).read_text(encoding="utf-8"))
            self.assertEqual(summary["steps"], steps)
            self.assertEqual(summary["policy_errors"], 0, mode)
            self.assertEqual(summary["send_errors"], 0, mode)
            self.assertGreaterEqual(summary["armed_steps"], steps - 1, mode)
            self.assertEqual(summary["dry_run"], True)
        # doctor
        r = self._run([str(DEPLOY / "run_s1.py"), "doctor"])
        self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-400:])
        self.assertIn("FAIL=0", r.stdout)
        # live-check 干跑（只读，不 ARM）
        out = REPO_ROOT / "logs" / "robomaster_s1" / "bridge" / "_offline_live_check.json"
        r = self._run([str(DEPLOY / "run_s1.py"), "live-check", "--seconds", "0.25", "--out", str(out)])
        self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-400:])
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(rep["ready"])
        self.assertFalse(rep["armed"])
        self.assertGreater(rep["camera_frames"], 0)
        out.unlink()

    def test_real_session_prearm_warmup_then_arm_and_estop_on_fault(self):
        """真实会话级回归：预热期相机/遥测未就绪不锁急停；ARM 后正常；ARM 中相机故障锁存急停。"""
        import argparse
        import tempfile
        from unittest import mock

        import runtime.app as app_module

        class WarmupAdapter:
            kind = "fake_real"
            supports_camera = True
            supports_telemetry = True
            supports_gimbal_target = True

            def __init__(self):
                self.connected = False
                self.cam_calls = 0
                self.tel_calls = 0
                self.sent = 0
                self.fail_camera_after = 6

            def connect(self):
                self.connected = True

            def close(self):
                self.connected = False

            def info(self):
                return {"kind": self.kind, "sent": self.sent}

            def read_telemetry(self):
                self.tel_calls += 1
                valid = self.connected and self.tel_calls >= 4
                return Telemetry(connected=self.connected, valid=valid, age_s=0.0 if valid else 9.0,
                                 gimbal_yaw_rad=0.0, gimbal_pitch_rad=0.0)

            def get_image(self):
                self.cam_calls += 1
                if self.cam_calls <= 3 or self.cam_calls > self.fail_camera_after:
                    raise TimeoutError("first frames not ready")
                return np.zeros((360, 640, 3), dtype=np.uint8)

            def send_action(self, action):
                self.sent += 1

            def safe_zero(self):
                pass

            def emergency_stop(self):
                pass

        adapter = WarmupAdapter()
        # 第 1-3 拍预热（相机/遥测均未就绪），第 4 拍按 Enter ARM；第 5-6 拍正常；第 7 拍相机故障
        script = [KeyEvents(held=frozenset(), supported=True) for _ in range(3)]
        script.append(KeyEvents(held=frozenset(), arm_toggle=True, supported=True))
        script.extend([KeyEvents(held=frozenset(), supported=True) for _ in range(3)])

        with tempfile.TemporaryDirectory() as td:
            cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
            cfg["log_dir"] = str(Path(td) / "logs")
            cfg["allow_real_hardware"] = True
            cfg["route_a"]["enabled"] = True
            cfg_path = Path(td) / "cfg.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            args = argparse.Namespace(config=cfg_path, route="a", real=True, dry_run=False,
                                      steps=9, auto_arm=False, mode="gimbal_onnx",
                                      no_keyboard=False, limits_stage="first")
            with mock.patch.object(app_module, "build_adapter", return_value=adapter), \
                 mock.patch.object(app_module, "WindowsAsyncKeyboard",
                                   return_value=ScriptedKeyboard(script)):
                rc = app_module.drive_session(args)
            self.assertEqual(rc, 0)
            logs = list((Path(td) / "logs").glob("runtime_*.jsonl"))
            self.assertEqual(len(logs), 1)
            recs = [json.loads(x) for x in logs[0].read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(recs), 9)
            states = [r["state"] for r in recs]
            # 预热 3 拍保持 SAFE 且不锁急停
            self.assertEqual(states[:3], ["SAFE", "SAFE", "SAFE"])
            self.assertFalse(any(r["estop_latched"] for r in recs[:3]))
            # 第 4-6 拍 ARM
            self.assertEqual(states[3:6], ["ARM", "ARM", "ARM"])
            # 第 7 拍已 ARM 时相机故障 -> 立即锁存 ESTOP，持续到结束
            self.assertEqual(states[6:], ["ESTOP", "ESTOP", "ESTOP"])
            self.assertTrue(recs[6]["estop_latched"])
            self.assertTrue(str(recs[6]["policy_error"]).startswith("camera_error"))
            self.assertEqual(sum(1 for r in recs if r["state"] == "ARM"), 3)
            self.assertGreaterEqual(adapter.sent, 3)

    def test_sdk_bridge_cli_and_s1_bridge_compat(self):
        r = self._run([str(DEPLOY / "adb_sdk_route" / "sdk_bridge.py"), "--dry-run", "--config", str(CONFIG)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("未 import SDK/adb", r.stdout)
        r = self._run([str(DEPLOY / "adb_sdk_route" / "sdk_bridge.py"), "--connect", "--config", str(CONFIG)])
        self.assertNotEqual(r.returncode, 0)
        r = self._run([str(DEPLOY / "bridge" / "s1_bridge.py"), "--dry-run", "--steps", "20", "--auto-arm"])
        self.assertEqual(r.returncode, 0, r.stdout[-400:] + r.stderr[-400:])
        # 强制真机但配置门控关闭 -> 必须拒绝且非 0
        r = self._run([str(DEPLOY / "run_s1.py"), "drive", "--real", "--steps", "3"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("拒绝", r.stdout + r.stderr)
        # 路线 B transport=null 不允许用于 --real
        import tempfile

        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cfg["route_b"]["enabled"] = True
        cfg["route_b"]["transport"] = "null"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            r = self._run([str(DEPLOY / "run_s1.py"), "drive", "--real", "--route", "b",
                           "--config", str(p), "--steps", "3"])
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("transport=null", r.stdout + r.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args, rest = ap.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    t0 = time.monotonic()
    res = runner.run(suite)
    elapsed = time.monotonic() - t0
    report = {
        "schema": "robomaster_real_robot_offline_tests/1",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "skipped": len(res.skipped),
        "passed": res.wasSuccessful(),
        "elapsed_s": round(elapsed, 2),
        "failure_details": [str(t) for t, _ in res.failures] + [str(t) for t, _ in res.errors],
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[tests] run={res.testsRun} failures={len(res.failures)} errors={len(res.errors)} "
          f"passed={res.wasSuccessful()} elapsed={elapsed:.1f}s")
    sys.exit(0 if res.wasSuccessful() else 1)


if __name__ == "__main__":
    main()