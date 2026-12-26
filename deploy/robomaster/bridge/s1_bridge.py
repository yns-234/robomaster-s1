#!/usr/bin/env python3
"""S1 桥接入口（兼容旧命令；内部统一转调 runtime/drive_session）。

历史问题已在本入口的统一运行时里修复：
  * 心跳死锁：首拍不再因 last_ts=0 被判超时；改为控制循环相邻拍间隔 >250ms 才锁存急停；
  * 键盘卡键：改为 Windows 全局按键按下/松开状态轮询（msvcrt 集合永不移除已废弃）；
  * 策略路由：policy.mode=teleop / vision_onnx / gimbal_onnx / lowdim_onnx 均真正生效；
  * 云台控制：遥操作 J/L/I/K 与云台跟踪 ONNX 输出均可下发（路线 A）；路线 B 归一化通道；
  * 路线 A SDK 真机适配器已实现（连接/取流/遥测/底盘/云台/急停），需显式门控。
  * 路线 B 无内置相机/回传的限制保留并在启动时明确报错，不再假装视觉模式可用。

推荐直接使用统一入口：``python deploy/robomaster/run_s1.py``（详见该文件 --help）。
默认永远安全：不给 --real 就是干跑；真机需配置 allow_real_hardware=true +
route_a.enabled=true + --real，启动后仍默认失能，Enter 才 ARM、Space 急停。

用法：
  # 干跑（不打开串口/网络/SDK）
  python deploy/robomaster/bridge/s1_bridge.py --dry-run --steps 40 --auto-arm
  # 干跑跑视觉避障 / 云台跟踪（CPU 推理，全链路）
  python deploy/robomaster/bridge/s1_bridge.py --dry-run --steps 40 --auto-arm --mode vision_onnx
  python deploy/robomaster/bridge/s1_bridge.py --dry-run --steps 40 --auto-arm --mode gimbal_onnx
  # 真机（先读 CALIBRATION.md 并配置门控）
  python deploy/robomaster/bridge/s1_bridge.py --real --mode teleop
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_BRIDGE_DIR = Path(__file__).resolve().parent
_DEPLOY_DIR = _BRIDGE_DIR.parent
if str(_DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_DIR))

from runtime.app import drive_session  # noqa: E402


def _default_config() -> Path:
    local = _BRIDGE_DIR / "config.json"
    return local if local.is_file() else _BRIDGE_DIR / "config_v2.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=_default_config(), help="配置 JSON 路径")
    ap.add_argument("--route", choices=("a", "b"), default=None, help="覆盖配置 route")
    ap.add_argument("--mode", choices=("teleop", "vision_onnx", "gimbal_onnx", "lowdim_onnx"), default=None)
    ap.add_argument("--dry-run", action="store_true", help="不打开串口/网络/SDK（默认行为）")
    ap.add_argument("--real", action="store_true", help="连接真机（需配置门控通过；默认失能）")
    ap.add_argument("--steps", type=int, default=0, help="干跑步数（0=交互直到退出；自动化自检建议 40）")
    ap.add_argument("--auto-arm", action="store_true", help="仅干跑：自动 ARM 以验证完整链路")
    ap.add_argument("--no-keyboard", action="store_true", help="不读键盘（干跑/策略调试）")
    ap.add_argument("--limits-stage", choices=("first", "conservative"), default=None)
    args = ap.parse_args()
    if args.dry_run:
        args.real = False
    rc = drive_session(args)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()