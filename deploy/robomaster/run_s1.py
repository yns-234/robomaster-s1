#!/usr/bin/env python3
"""RoboMaster S1 真机一键入口：体检 / 只读连通检查 / 驾驶（默认干跑，真机需 --real）。

示例（仓库根目录）：
  # 1) 离线/真机上线前体检（不碰真机）
  python deploy/robomaster/run_s1.py doctor --out "exports/robomaster_sim2real_v3/doctor_report.json"

  # 2) 端到端干跑自检（不碰硬件；验证安全层/键盘映射/模型推理/日志）
  python deploy/robomaster/run_s1.py drive --dry-run --steps 60 --auto-arm
  python deploy/robomaster/run_s1.py drive --dry-run --steps 60 --auto-arm --mode vision_onnx
  python deploy/robomaster/run_s1.py drive --dry-run --steps 40 --auto-arm --mode gimbal_onnx

  # 3) 真机（先完成 CALIBRATION.md 与 config_v2.json 门控设置）
  python deploy/robomaster/run_s1.py doctor --real --network
  python deploy/robomaster/run_s1.py live-check --real --seconds 8 --snapshot "exports/robomaster_sim2real_v3/live_cam.png"
  python deploy/robomaster/run_s1.py drive --real --mode teleop
  python deploy/robomaster/run_s1.py drive --real --mode vision_onnx
  python deploy/robomaster/run_s1.py drive --real --mode gimbal_onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from runtime.app import DEFAULT_CONFIG, drive_session, live_check_session  # noqa: E402
from runtime.doctor import run_doctor  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # doctor
    d = sub.add_parser("doctor", help="体检：配置/依赖/ONNX/固件结构（默认不碰真机）")
    d.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    d.add_argument("--out", type=Path, default=None)
    d.add_argument("--real", action="store_true", help="真机上线前严格模式：缺 robomaster/门控未开将 FAIL")
    d.add_argument("--network", action="store_true", help="额外探测 192.168.2.1:40923 TCP 是否可连（只 connect 即关）")
    d.add_argument("--limits-stage", choices=("first", "conservative"), default=None)
    d.set_defaults(func=run_doctor)

    # live-check
    lc = sub.add_parser("live-check", help="只读连通检查：连接/取流/遥测，不 ARM 不发运动指令，结束零速断开")
    lc.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    lc.add_argument("--route", choices=("a", "b"), default=None)
    lc.add_argument("--real", action="store_true", help="连接真机（不加则干跑自检）")
    lc.add_argument("--seconds", type=float, default=8.0)
    lc.add_argument("--snapshot", type=Path, default=None, help="保存最后一帧相机原图 PNG")
    lc.add_argument("--out", type=Path, default=None)
    lc.add_argument("--limits-stage", choices=("first", "conservative"), default=None)
    lc.set_defaults(func=live_check_session)

    # drive
    dr = sub.add_parser("drive", help="控制主循环（默认 --dry-run；真机必须显式 --real）")
    dr.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    dr.add_argument("--route", choices=("a", "b"), default=None)
    dr.add_argument("--mode", choices=("teleop", "vision_onnx", "gimbal_onnx", "lowdim_onnx"), default=None,
                    help="覆盖配置 policy.mode")
    dr.add_argument("--dry-run", action="store_true", help="强制干跑（不打开串口/网络/SDK）")
    dr.add_argument("--real", action="store_true", help="连接真机（需配置门控通过；启动后仍默认失能）")
    dr.add_argument("--steps", type=int, default=0, help="干跑/测试步数（真机不填=一直运行到 X/Ctrl+C）")
    dr.add_argument("--auto-arm", action="store_true", help="仅干跑：启动即 ARM 以验证完整链路")
    dr.add_argument("--no-keyboard", action="store_true", help="不读键盘（仅干跑或策略模式调试）")
    dr.add_argument("--limits-stage", choices=("first", "conservative"), default=None)
    dr.set_defaults(func=drive_session)
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    rc = int(args.func(args) or 0)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()